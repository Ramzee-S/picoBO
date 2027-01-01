"""Tests for the batch-acquisition v2 machinery and baselines.

Covers:
  * O(N^2) gp_truncate (fantasy rollback without refactorization) — exactness
  * gp_predict_full_cov — consistency with gp_predict, PSD, correlations
  * gp_optimize_lcb — C-level LCB optimizer
  * gp_optimize_ei — regression guard after the acq_opt refactor
  * OptimizerV2.tell_batch — equivalence with sequential tell_one
  * OptimizerV2.suggest(pending=...) — async fantasies with exact rollback
  * suggest_batch strategies: kb / bucb / ts / ts_joint / ts_rff / lp
  * mini batch-BO loops on 2-4D synthetic functions (fast, <=200 evals)
"""
import numpy as np
import pytest

from picobo import GP, Optimizer, OptimizerV2, seed_rng


# ── Synthetic test functions on [0,1]^d ──────────────────────────────

def rosenbrock(x):
    z = 4.0 * np.asarray(x) - 2.0            # [-2, 2]^d
    return float(np.sum(100.0 * (z[1:] - z[:-1] ** 2) ** 2
                        + (1.0 - z[:-1]) ** 2))


def sphere(x):
    z = 4.0 * np.asarray(x) - 2.0
    return float(np.sum(z ** 2))


def ackley(x):
    z = 4.0 * np.asarray(x) - 2.0
    d = len(z)
    return float(-20.0 * np.exp(-0.2 * np.sqrt(np.sum(z ** 2) / d))
                 - np.exp(np.sum(np.cos(2.0 * np.pi * z)) / d)
                 + 20.0 + np.e)


def styblinski_tang(x):
    z = 10.0 * np.asarray(x) - 5.0           # [-5, 5]^d
    return float(0.5 * np.sum(z ** 4 - 16.0 * z ** 2 + 5.0 * z))


def _fit_gp(n=40, d=2, seed=0, **kw):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    y = np.array([rosenbrock(x) for x in X])
    y = (y - y.mean()) / max(y.std(), 1e-12)
    gp = GP(d, kernel="matern52", noise=1e-6, **kw)
    gp.fit(X, y, n_restarts=2)
    return gp, X, y


# ── gp_truncate ──────────────────────────────────────────────────────

def test_truncate_exactly_restores_state():
    gp, X, y = _fit_gp(n=40, d=2)
    grid = np.random.default_rng(1).random((50, 2))
    mu0, sd0 = gp.predict(grid)
    n0 = gp.n_train

    rng = np.random.default_rng(2)
    for k in range(6):                       # fantasy points
        gp.update(rng.random(2), float(rng.standard_normal()))
    assert gp.n_train == n0 + 6

    gp.truncate(n0)
    assert gp.n_train == n0
    mu1, sd1 = gp.predict(grid)
    np.testing.assert_allclose(mu1, mu0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(sd1, sd0, rtol=0, atol=1e-10)


def test_truncate_repeated_cycles_stay_exact():
    """Many fantasize/rollback cycles must not accumulate drift."""
    gp, X, y = _fit_gp(n=30, d=3, seed=3)
    grid = np.random.default_rng(4).random((20, 3))
    mu0, sd0 = gp.predict(grid)
    n0 = gp.n_train
    rng = np.random.default_rng(5)
    for cycle in range(10):
        for _ in range(4):
            gp.update(rng.random(3), float(rng.standard_normal()))
        gp.truncate(n0)
    mu1, sd1 = gp.predict(grid)
    np.testing.assert_allclose(mu1, mu0, rtol=0, atol=1e-9)
    np.testing.assert_allclose(sd1, sd0, rtol=0, atol=1e-9)


def test_truncate_to_zero_and_refit():
    gp, X, y = _fit_gp(n=20, d=2, seed=6)
    gp.truncate(0)
    assert gp.n_train == 0
    gp.fit(X, y, n_restarts=1)               # must be usable again
    assert gp.n_train == 20


# ── gp_predict_full_cov ──────────────────────────────────────────────

def test_full_cov_diag_matches_predict():
    gp, X, y = _fit_gp(n=35, d=2, seed=7)
    Xt = np.random.default_rng(8).random((30, 2))
    mu_p, sd_p = gp.predict(Xt)
    mu_c, cov = gp.predict_full_cov(Xt)
    np.testing.assert_allclose(mu_c, mu_p, rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.maximum(np.diag(cov), 0.0)),
                               sd_p, rtol=0, atol=1e-8)


def test_full_cov_symmetric_and_psd():
    gp, X, y = _fit_gp(n=35, d=3, seed=9)
    Xt = np.random.default_rng(10).random((25, 3))
    _, cov = gp.predict_full_cov(Xt)
    np.testing.assert_allclose(cov, cov.T, rtol=0, atol=1e-12)
    eig = np.linalg.eigvalsh(cov)
    assert eig.min() > -1e-8 * max(eig.max(), 1e-12)


def test_full_cov_correlations_make_sense():
    gp, X, y = _fit_gp(n=35, d=2, seed=11)
    a = np.array([0.31, 0.62])
    Xt = np.vstack([a, a + 1e-4, a + 0.9 * np.array([1.0, -0.5])])
    Xt = np.clip(Xt, 0.0, 1.0)
    _, cov = gp.predict_full_cov(Xt)
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-30))
    corr_near = cov[0, 1] / (sd[0] * sd[1])
    corr_far = cov[0, 2] / (sd[0] * sd[2])
    assert corr_near > 0.99
    assert abs(corr_far) < abs(corr_near)


# ── C-level acquisition optimizers ───────────────────────────────────

def test_optimize_lcb_beats_screening():
    gp, X, y = _fit_gp(n=40, d=2, seed=12)
    lb, ub = np.zeros(2), np.ones(2)
    x_best, lcb_best = gp.optimize_lcb(lb, ub, kappa=2.0,
                                       n_candidates=1024,
                                       n_local_starts=5, max_lbfgs_iter=20)
    assert np.all(x_best >= lb - 1e-12) and np.all(x_best <= ub + 1e-12)
    # The optimizer must be at least as good as dense screening.
    grid = np.random.default_rng(13).random((4096, 2))
    lcb_grid = gp.acquisition_lcb(grid, kappa=2.0).min()
    assert lcb_best <= lcb_grid + 1e-2 * abs(lcb_grid) + 1e-8
    # And consistent with a direct evaluation at the returned point.
    # Value/point consistency (loose: L-BFGS-B may report f from its last
    # iterate, and the batch vs analytic variance paths differ in rounding).
    lcb_at = gp.acquisition_lcb(x_best.reshape(1, -1), kappa=2.0)[0]
    np.testing.assert_allclose(lcb_at, lcb_best, rtol=1e-4, atol=1e-8)


def test_optimize_ei_regression_guard():
    """After the acq_opt refactor, EI optimization must still beat screening."""
    gp, X, y = _fit_gp(n=40, d=2, seed=14)
    lb, ub = np.zeros(2), np.ones(2)
    f_best = float(y.min())
    x_best, ei_best = gp.optimize_ei(lb, ub, f_best, n_candidates=1024,
                                     n_local_starts=5, max_lbfgs_iter=20)
    assert np.all(x_best >= lb - 1e-12) and np.all(x_best <= ub + 1e-12)
    # Must essentially match the best of an independent dense screening
    # (small slack: the optimizer's own candidate set differs from the grid).
    grid = np.random.default_rng(15).random((4096, 2))
    ei_grid = gp.acquisition_ei(grid, f_best).max()
    assert ei_best >= ei_grid * (1.0 - 1e-2)
    ei_at = gp.acquisition_ei(x_best.reshape(1, -1), f_best)[0]
    np.testing.assert_allclose(ei_at, ei_best, rtol=1e-4, atol=1e-8)


def test_optimize_ei_screen_only_no_local_starts():
    """n_local_starts=0 (screen-only, no refinement) must not crash and must
    return the screening argmin. Regression: K=0 used to read past a 0-byte
    top_idx allocation and segfault."""
    gp, X, y = _fit_gp(n=40, d=2, seed=14)
    lb, ub = np.zeros(2), np.ones(2)
    f_best = float(y.min())
    x_scr, ei_scr = gp.optimize_ei(lb, ub, f_best, n_candidates=1024,
                                   n_local_starts=0)
    assert np.all(x_scr >= lb - 1e-12) and np.all(x_scr <= ub + 1e-12)
    # Returned value must equal EI evaluated at the returned point (small
    # slack: blocked M-candidate variance solve vs single-point solve).
    ei_at = gp.acquisition_ei(x_scr.reshape(1, -1), f_best)[0]
    np.testing.assert_allclose(ei_at, ei_scr, rtol=1e-6, atol=1e-12)
    # ... and refinement can only improve on screen-only.
    _, ei_ref = gp.optimize_ei(lb, ub, f_best, n_candidates=1024,
                               n_local_starts=5, max_lbfgs_iter=20)
    assert ei_ref >= ei_scr - 1e-14


def test_ei_value_grad_still_matches_fd():
    gp, X, y = _fit_gp(n=30, d=2, seed=16)
    f_best = float(y.min())
    x0 = np.array([0.4, 0.7])
    ei, grad = gp.ei_value_grad(x0, f_best)
    # EI is O(1e-3) here; central differences below h=1e-5 are dominated by
    # cancellation noise, so compare at moderate h and tolerance.
    h = 1e-5
    for j in range(2):
        xp, xm = x0.copy(), x0.copy()
        xp[j] += h
        xm[j] -= h
        fd = (gp.ei_value_grad(xp, f_best)[0]
              - gp.ei_value_grad(xm, f_best)[0]) / (2 * h)
        np.testing.assert_allclose(grad[j], fd, rtol=1e-3, atol=1e-8)


# ── RNG seeding ──────────────────────────────────────────────────────

def test_seed_rng_makes_fits_reproducible():
    rng = np.random.default_rng(17)
    X = rng.random((25, 3))
    y = rng.standard_normal(25)

    seed_rng(1234)
    g1 = GP(3, kernel="matern52")
    g1.fit(X, y, n_restarts=3)
    seed_rng(1234)
    g2 = GP(3, kernel="matern52")
    g2.fit(X, y, n_restarts=3)
    np.testing.assert_array_equal(g1.get_theta(), g2.get_theta())


# ── Block gp_update_batch ────────────────────────────────────────────

def test_update_batch_block_matches_sequential():
    rng = np.random.default_rng(18)
    X = rng.random((25, 3))
    y = rng.standard_normal(25)
    Xb = rng.random((6, 3))
    yb = rng.standard_normal(6)

    g1 = GP(3, kernel="matern52", noise=1e-6)
    g1.fit(X, y, n_restarts=2)
    g2 = GP(3, kernel="matern52", noise=1e-6)
    g2.fit(X, y, n_restarts=2)
    g2.set_theta(g1.get_theta())
    g2.recompute()

    for x, v in zip(Xb, yb):
        g1.update(x, v)          # sequential rank-1
    g2.update_batch(Xb, yb)      # block extension

    grid = rng.random((40, 3))
    m1, s1 = g1.predict(grid)
    m2, s2 = g2.predict(grid)
    np.testing.assert_allclose(m2, m1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(s2, s1, rtol=0, atol=1e-10)

    # truncate must roll back the block extension exactly, too
    g2.truncate(25)
    g3 = GP(3, kernel="matern52", noise=1e-6)
    g3.fit(X, y, n_restarts=1)
    g3.set_theta(g1.get_theta())
    g3.recompute()
    m2, s2 = g2.predict(grid)
    m3, s3 = g3.predict(grid)
    np.testing.assert_allclose(m2, m3, rtol=0, atol=1e-9)
    np.testing.assert_allclose(s2, s3, rtol=0, atol=1e-9)


def test_update_batch_near_duplicates_falls_back():
    """Near-duplicate batch rows must not corrupt the model (fallback path)."""
    rng = np.random.default_rng(19)
    X = rng.random((20, 2))
    y = rng.standard_normal(20)
    g = GP(2, kernel="matern52", noise=1e-6)
    g.fit(X, y, n_restarts=1)

    x0 = rng.random(2)
    Xb = np.vstack([x0, x0 + 1e-13, x0 + 2e-13])   # essentially identical
    g.update_batch(Xb, np.array([0.1, 0.1, 0.1]))
    assert g.n_train == 23
    mu, sd = g.predict(rng.random((10, 2)))
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(sd))


# ── OptimizerV2.tell_batch ───────────────────────────────────────────

def _seeded_data(n, d, seed, fn=rosenbrock):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    y = np.array([fn(x) for x in X])
    return X, y


def test_tell_batch_matches_sequential_tell_one():
    d = 3
    X0, y0 = _seeded_data(15, d, 20)
    Xb, yb = _seeded_data(8, d, 21)

    def make():
        opt = OptimizerV2(d, refit_strategy="none", n_restarts=2,
                          optimize_noise=False)
        opt.tell(X0, y0)
        return opt

    opt_seq, opt_bat = make(), make()
    # The C hyperopt draws restarts from a global RNG, so two fits on the
    # same data can land on slightly different theta. Align them so the
    # comparison isolates tell_batch vs sequential tell_one.
    opt_bat._gp.set_theta(opt_seq._gp.get_theta())
    opt_bat._gp.recompute()
    for x, v in zip(Xb, yb):
        opt_seq.tell_one(x, v)
    opt_bat.tell_batch(Xb, yb)

    grid = np.random.default_rng(22).random((40, d))
    mu_s, sd_s = opt_seq.predict(grid)
    mu_b, sd_b = opt_bat.predict(grid)
    np.testing.assert_allclose(mu_b, mu_s, rtol=0, atol=1e-10)
    np.testing.assert_allclose(sd_b, sd_s, rtol=0, atol=1e-10)
    assert opt_bat.n_train == opt_seq.n_train == 23


def test_tell_batch_periodic_refits_once():
    d = 2
    X0, y0 = _seeded_data(12, d, 23)
    opt = OptimizerV2(d, refit_strategy="periodic", refit_interval=5,
                      n_restarts=2)
    opt.tell(X0, y0)
    Xb, yb = _seeded_data(7, d, 24)          # crosses one interval boundary
    opt.tell_batch(Xb, yb)
    assert opt.n_train == 19
    # model must remain usable for suggestions
    x = opt.suggest()
    assert x.shape == (d,) and np.all(x >= 0) and np.all(x <= 1)


def test_tell_batch_on_empty_optimizer():
    d = 2
    Xb, yb = _seeded_data(10, d, 25)
    opt = OptimizerV2(d, n_restarts=2)
    opt.tell_batch(Xb, yb)
    assert opt.n_train == 10


# ── suggest(pending=...) ─────────────────────────────────────────────

def test_suggest_with_pending_restores_state_and_avoids_pending():
    d = 2
    X0, y0 = _seeded_data(25, d, 26)
    opt = OptimizerV2(d, refit_strategy="none", n_restarts=2)
    opt.tell(X0, y0)

    grid = np.random.default_rng(27).random((30, d))
    mu0, sd0 = opt.predict(grid)
    n0 = opt.n_train

    pending = np.atleast_2d(opt.suggest())
    x_next = opt.suggest(pending=pending)

    assert opt.n_train == n0                     # fantasies rolled back
    mu1, sd1 = opt.predict(grid)
    np.testing.assert_allclose(mu1, mu0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(sd1, sd0, rtol=0, atol=1e-10)
    assert np.all(x_next >= 0) and np.all(x_next <= 1)
    # The hallucinated pending point must repel the next suggestion.
    assert np.linalg.norm(x_next - pending[0]) > 1e-3


def test_pending_block_injection_matches_sequential_rank1():
    """The blocked mean-liar injection (one update_batch) must be numerically
    identical to the sequential predict-one/update-one loop it replaced.

    Justification (GP-BUCB variance-only hallucination): conditioning on a
    fantasy equal to the posterior mean leaves the posterior mean elsewhere
    unchanged, so all pending means can be computed from the base GP and
    injected in one block.
    """
    d = 3
    X0, y0 = _seeded_data(30, d, 40)
    rng = np.random.default_rng(41)
    pending = rng.random((4, d))
    probes = rng.random((25, d))

    def fresh_gp():
        # Same library-global RNG stream for every fit (hyperopt restarts
        # draw from it), so the three GPs share their hyperparameters.
        seed_rng(40)
        gp = GP(d, kernel="matern52", noise=1e-6)
        gp.fit(X0, y0, n_restarts=2)
        return gp

    # Base posterior at the probes (for the variance-only property check).
    gp = fresh_gp()
    mu_base, sd_base = gp.predict(probes)

    # Path A — sequential: predict each pending point from the current
    # (fantasy-augmented) GP, inject via rank-1 update.
    gp_a = fresh_gp()
    for x_p in pending:
        m, _ = gp_a.predict(x_p.reshape(1, -1))
        gp_a.update(x_p, m[0])
    mu_a, sd_a = gp_a.predict(probes)

    # Path B — blocked: all means from the base GP, one block update.
    gp_b = fresh_gp()
    mu_p, _ = gp_b.predict(pending)
    gp_b.update_batch(pending, mu_p)
    mu_b, sd_b = gp_b.predict(probes)

    np.testing.assert_allclose(mu_b, mu_a, rtol=0, atol=1e-8)
    np.testing.assert_allclose(sd_b, sd_a, rtol=0, atol=1e-8)
    # Variance-only property: means unchanged vs base, stds shrunk.
    np.testing.assert_allclose(mu_b, mu_base, rtol=0, atol=1e-8)
    assert np.all(sd_b <= sd_base + 1e-12)


def test_optimizer_v3_pending_restores_state_and_avoids_pending():
    """Same rollback/repulsion guarantees for the v3 Optimizer pending path
    (which now also uses the blocked injection)."""
    d = 2
    X0, y0 = _seeded_data(25, d, 42)
    opt = Optimizer(d, refit_strategy="none", n_restarts=2)
    opt.tell(X0, y0)

    grid = np.random.default_rng(43).random((30, d))
    mu0, sd0 = opt.predict(grid)
    n0 = opt.n_train

    pending = np.atleast_2d(opt.suggest())
    x_next = opt.suggest(pending=pending)

    assert opt.n_train == n0                     # fantasies rolled back
    mu1, sd1 = opt.predict(grid)
    np.testing.assert_allclose(mu1, mu0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(sd1, sd0, rtol=0, atol=1e-10)
    assert np.all(x_next >= 0) and np.all(x_next <= 1)
    assert np.linalg.norm(x_next - pending[0]) > 1e-3


# ── suggest_batch strategies ─────────────────────────────────────────

STRATEGIES = ["kb", "bucb", "ts", "ts_joint", "ts_rff", "lp", "qei"]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_suggest_batch_valid_and_diverse(strategy):
    d = 3
    X0, y0 = _seeded_data(20, d, 30)
    opt = OptimizerV2(d, refit_strategy="none", n_restarts=2,
                      n_sobol_candidates=512, n_local_starts=3,
                      max_local_iters=10)
    opt.tell(X0, y0)

    grid = np.random.default_rng(31).random((25, d))
    mu0, sd0 = opt.predict(grid)
    n0 = opt.n_train

    q = 4
    batch = opt.suggest_batch(q, strategy=strategy, seed=7)
    assert len(batch) == q
    B = np.asarray(batch)
    assert B.shape == (q, d)
    assert np.all(B >= -1e-12) and np.all(B <= 1 + 1e-12)
    # pairwise distinct
    for i in range(q):
        for j in range(i + 1, q):
            assert np.linalg.norm(B[i] - B[j]) > 1e-5, \
                f"{strategy}: points {i},{j} coincide"
    # GP state untouched
    assert opt.n_train == n0
    mu1, sd1 = opt.predict(grid)
    np.testing.assert_allclose(mu1, mu0, rtol=0, atol=1e-10)
    np.testing.assert_allclose(sd1, sd0, rtol=0, atol=1e-10)


def test_bucb_kappa_schedule():
    d = 2
    X0, y0 = _seeded_data(15, d, 33)
    opt = OptimizerV2(d, refit_strategy="none", n_restarts=1,
                      n_sobol_candidates=256, n_local_starts=2,
                      max_local_iters=5)
    opt.tell(X0, y0)
    batch = opt.suggest_batch(3, strategy="bucb", kappa=None)  # GP-UCB schedule
    assert len(batch) == 3
    assert opt.n_train == 15


# ── Optimizer (transform-rich class) batch support ──────────────────

def test_optimizer_tell_batch_and_suggest_batch():
    d = 3
    X0, y0 = _seeded_data(15, d, 34)
    Xb, yb = _seeded_data(6, d, 35)
    opt = Optimizer(d, refit_strategy="periodic", refit_interval=5,
                    n_restarts=2, n_sobol_candidates=256,
                    n_local_starts=2, max_local_iters=5)
    opt.tell(X0, y0)
    opt.tell_batch(Xb, yb)
    assert opt.n_train == 21

    grid = np.random.default_rng(36).random((20, d))
    mu0, sd0 = opt.predict(grid)
    n0 = opt.n_train

    for strategy in ("kb", "ts_rff"):
        batch = opt.suggest_batch(4, strategy=strategy, seed=3)
        B = np.asarray(batch)
        assert B.shape == (4, d)
        assert np.all(B >= -1e-12) and np.all(B <= 1 + 1e-12)
        for i in range(4):
            for j in range(i + 1, 4):
                assert np.linalg.norm(B[i] - B[j]) > 1e-5
        # state restored
        assert opt.n_train == n0
        mu1, sd1 = opt.predict(grid)
        np.testing.assert_allclose(mu1, mu0, rtol=0, atol=1e-10)
        np.testing.assert_allclose(sd1, sd0, rtol=0, atol=1e-10)


def test_optimizer_suggest_with_pending():
    d = 2
    X0, y0 = _seeded_data(20, d, 37)
    opt = Optimizer(d, refit_strategy="none", n_restarts=2,
                    n_sobol_candidates=256, n_local_starts=2,
                    max_local_iters=5)
    opt.tell(X0, y0)
    n0 = opt.n_train
    pending = np.atleast_2d(opt.suggest())
    x_next = opt.suggest(pending=pending)
    assert opt.n_train == n0
    assert np.all(x_next >= 0) and np.all(x_next <= 1)
    assert np.linalg.norm(x_next - pending[0]) > 1e-3


def test_optimizer_suggest_batch_with_input_warping():
    """ts_rff must map results back through the inverse warp."""
    d = 2
    X0, y0 = _seeded_data(25, d, 38)
    opt = Optimizer(d, refit_strategy="none", n_restarts=1,
                    input_warping=True, n_sobol_candidates=256,
                    n_local_starts=2, max_local_iters=5)
    opt.tell(X0, y0)
    batch = opt.suggest_batch(3, strategy="ts_rff", seed=5)
    B = np.asarray(batch)
    assert B.shape == (3, d)
    assert np.all(B >= -1e-12) and np.all(B <= 1 + 1e-12)


def test_batch_seed_reproducible_and_decorrelated():
    """Default seeds: same state reproduces; different data/salt decorrelates.

    Guards against the old n_train-derived default, where every repetition
    with the same evaluation schedule shared identical candidate pools and
    posterior draws, collapsing ts/ts_joint/lp/qei onto identical picks.
    """
    d = 3
    X0, y0 = _seeded_data(20, d, 40)
    Xb, yb = _seeded_data(20, d, 41)      # a different "repetition"

    def make(X, y, salt=None):
        opt = OptimizerV2(d, refit_strategy="none", n_restarts=1,
                          n_sobol_candidates=512, seed=salt)
        opt.tell(X, y)
        return opt

    for strategy in ("ts", "ts_joint", "qei", "lp"):
        # 1) reproducible: same data, same salt -> identical batch
        b1 = np.asarray(make(X0, y0).suggest_batch(4, strategy=strategy))
        b2 = np.asarray(make(X0, y0).suggest_batch(4, strategy=strategy))
        # (fits share theta only approximately due to the global hyperopt RNG,
        # so compare pools via an explicitly aligned model)
        o1, o2 = make(X0, y0), make(X0, y0)
        o2._gp.set_theta(o1._gp.get_theta())
        o2._gp.recompute()
        b1 = np.asarray(o1.suggest_batch(4, strategy=strategy))
        b2 = np.asarray(o2.suggest_batch(4, strategy=strategy))
        np.testing.assert_allclose(b1, b2, rtol=0, atol=0,
                                   err_msg=f"{strategy}: not reproducible")

        # 2) different repetition (different init data) -> different picks
        b3 = np.asarray(make(Xb, yb).suggest_batch(4, strategy=strategy))
        assert not np.allclose(b1, b3), \
            f"{strategy}: repetitions collapsed onto identical picks"

        # 3) same data, different constructor salt -> different pools
        o4 = make(X0, y0, salt=99)
        o4._gp.set_theta(o1._gp.get_theta())
        o4._gp.recompute()
        b4 = np.asarray(o4.suggest_batch(4, strategy=strategy))
        assert not np.allclose(b1, b4), \
            f"{strategy}: constructor seed salt has no effect"


def test_suggest_batch_unknown_strategy_raises():
    d = 2
    X0, y0 = _seeded_data(10, d, 32)
    opt = OptimizerV2(d, n_restarts=1)
    opt.tell(X0, y0)
    with pytest.raises(ValueError):
        opt.suggest_batch(2, strategy="nope")


# ── mini batch-BO integration (fast: <=200 evals, d in 2..4) ─────────

def _run_batch_bo(fn, d, strategy, n_init=12, n_batches=12, q=4, seed=0):
    seed_rng(seed)        # independent of the global RNG state earlier tests left
    rng = np.random.default_rng(seed)
    opt = OptimizerV2(d, refit_strategy="periodic", refit_interval=5,
                      n_restarts=2, n_sobol_candidates=512,
                      n_local_starts=3, max_local_iters=10)
    X = rng.random((n_init, d))
    y = np.array([fn(x) for x in X])
    opt.tell(X, y)
    for _ in range(n_batches):
        batch = opt.suggest_batch(q, strategy=strategy)
        vals = [fn(x) for x in batch]
        opt.tell_batch(np.asarray(batch), np.asarray(vals))
        y = np.append(y, vals)
    return float(y.min()), n_init + n_batches * q


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_batch_bo_beats_random_rosenbrock2d(strategy):
    best, n_evals = _run_batch_bo(rosenbrock, 2, strategy, seed=42)
    assert n_evals <= 200
    rng = np.random.default_rng(42)
    X_rand = rng.random((n_evals, 2))
    rand_best = min(rosenbrock(x) for x in X_rand)
    assert best < rand_best, \
        f"{strategy}: BO best {best:.3f} not better than random {rand_best:.3f}"


@pytest.mark.parametrize("fn,d", [(ackley, 3), (styblinski_tang, 4),
                                  (sphere, 4)])
def test_batch_bo_beats_random_other_functions(fn, d):
    # One representative cheap strategy and one fantasy strategy.
    for strategy in ("lp", "bucb"):
        best, n_evals = _run_batch_bo(fn, d, strategy, seed=1)
        assert n_evals <= 200
        rng = np.random.default_rng(1)
        X_rand = rng.random((n_evals, d))
        rand_best = min(fn(x) for x in X_rand)
        assert best < rand_best, \
            f"{fn.__name__}/{strategy}: {best:.3f} vs random {rand_best:.3f}"
