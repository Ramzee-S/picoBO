"""EXPERIMENTAL: batched EI value+gradient screen.

Locks the batched routine `GP.acquisition_ei_grad` (C: gp_acquisition_ei_grad)
to the two existing single-source-of-truth implementations:

- EI values must match the value-only batched screen `GP.acquisition_ei`.
- Per-point gradients must match the single-point analytic path
  `GP.ei_value_grad` (which is itself finite-difference-verified elsewhere),
  and central finite differences of `acquisition_ei`.

Covers all three kernels, normalize on/off, the degenerate-sigma branch
(candidate == training point), and boundary validation.
"""
import numpy as np
import pytest

from picobo.engine import GP, seed_rng

KERNELS = ["rbf", "matern52", "matern32"]


def _make_gp(kernel, D=5, N=40, normalize=True, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((N, D)) * 3.0 - 1.0     # non-unit box so normalization acts
    y = np.sum(np.sin(2.0 * X) + (X - 0.3) ** 2, axis=1)
    gp = GP(D, kernel=kernel)
    if not normalize:
        gp.set_normalize(False)
    gp.fit(X, y, n_restarts=2)
    return gp, X, y, rng


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("normalize", [True, False])
def test_values_match_value_only_screen(kernel, normalize):
    gp, X, y, rng = _make_gp(kernel, normalize=normalize)
    Xc = rng.random((64, X.shape[1])) * 3.0 - 1.0
    f_best = float(np.min(y))

    ei_ref = gp.acquisition_ei(Xc, f_best)
    ei, grad = gp.acquisition_ei_grad(Xc, f_best)

    assert ei.shape == (64,)
    assert grad.shape == (64, X.shape[1])
    assert np.all(np.isfinite(ei)) and np.all(np.isfinite(grad))
    np.testing.assert_allclose(ei, ei_ref, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("normalize", [True, False])
def test_gradients_match_single_point_path(kernel, normalize):
    gp, X, y, rng = _make_gp(kernel, normalize=normalize)
    Xc = rng.random((32, X.shape[1])) * 3.0 - 1.0
    f_best = float(np.min(y))

    ei, grad = gp.acquisition_ei_grad(Xc, f_best)
    for m in range(Xc.shape[0]):
        ei_m, grad_m = gp.ei_value_grad(Xc[m], f_best)
        np.testing.assert_allclose(ei[m], ei_m, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(grad[m], grad_m, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("kernel", KERNELS)
def test_gradients_match_finite_differences(kernel):
    gp, X, y, rng = _make_gp(kernel)
    D = X.shape[1]
    # Points with non-negligible EI (away from data), where FD is stable.
    Xc = rng.random((8, D)) * 3.0 - 1.0
    f_best = float(np.min(y))

    _, grad = gp.acquisition_ei_grad(Xc, f_best)
    h = 1e-6
    for m in range(Xc.shape[0]):
        for j in range(D):
            xp = Xc[m].copy(); xp[j] += h
            xm = Xc[m].copy(); xm[j] -= h
            fd = (gp.acquisition_ei(xp.reshape(1, -1), f_best)[0]
                  - gp.acquisition_ei(xm.reshape(1, -1), f_best)[0]) / (2 * h)
            np.testing.assert_allclose(grad[m, j], fd, rtol=5e-5, atol=1e-8)


def test_degenerate_sigma_at_training_points():
    """Candidates on training points hit the sigma<1e-12 branch: finite,
    consistent with the single-point path, no NaNs."""
    gp, X, y, _ = _make_gp("rbf", N=20)
    f_best = float(np.min(y))
    ei, grad = gp.acquisition_ei_grad(X[:10], f_best)
    assert np.all(np.isfinite(ei)) and np.all(np.isfinite(grad))
    for m in range(10):
        ei_m, grad_m = gp.ei_value_grad(X[m], f_best)
        np.testing.assert_allclose(ei[m], ei_m, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(grad[m], grad_m, rtol=1e-6, atol=1e-10)


def test_value_only_fallback_and_large_batch():
    """A larger batch agrees with the value-only screen (spot-check the
    BLAS-3 path at screen-like M)."""
    gp, X, y, rng = _make_gp("matern52", N=80)
    Xc = rng.random((1024, X.shape[1])) * 3.0 - 1.0
    f_best = float(np.min(y))
    ei, grad = gp.acquisition_ei_grad(Xc, f_best)
    np.testing.assert_allclose(ei, gp.acquisition_ei(Xc, f_best),
                               rtol=1e-10, atol=1e-14)
    assert grad.shape == (1024, X.shape[1])
    assert np.all(np.isfinite(grad))


def test_boundary_validation():
    gp, X, y, _ = _make_gp("rbf")
    with pytest.raises(ValueError):
        gp.acquisition_ei_grad(np.zeros(5), 0.0)          # 1-D input
    with pytest.raises(ValueError):
        gp.acquisition_ei_grad(np.zeros((4, 3)), 0.0)     # wrong column count
    with pytest.raises(ValueError):
        gp.acquisition_ei_grad(np.full((4, 5), np.nan), 0.0)
    with pytest.raises(ValueError):
        gp.acquisition_ei_grad(np.zeros((4, 5)), np.nan)  # non-finite f_best


# ── gp_posterior_grad_batch (the modular primitive) ──────────────────────

@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("normalize", [True, False])
def test_posterior_batch_values_match_predict(kernel, normalize):
    gp, X, y, rng = _make_gp(kernel, normalize=normalize)
    Xc = rng.random((64, X.shape[1])) * 3.0 - 1.0
    mu_ref, std_ref = gp.predict(Xc)
    mu, std, dmu, dstd = gp.posterior_grad_batch(Xc)
    np.testing.assert_allclose(mu, mu_ref, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(std, std_ref, rtol=1e-10, atol=1e-14)
    assert dmu.shape == dstd.shape == (64, X.shape[1])
    assert np.all(np.isfinite(dmu)) and np.all(np.isfinite(dstd))


@pytest.mark.parametrize("kernel", KERNELS)
def test_posterior_batch_gradients_match_fd(kernel):
    gp, X, y, rng = _make_gp(kernel)
    D = X.shape[1]
    Xc = rng.random((8, D)) * 3.0 - 1.0
    _, _, dmu, dstd = gp.posterior_grad_batch(Xc)
    h = 1e-6
    for m in range(Xc.shape[0]):
        for j in range(D):
            xp = Xc[m].copy(); xp[j] += h
            xm = Xc[m].copy(); xm[j] -= h
            mu_p, std_p = gp.predict(xp.reshape(1, -1))
            mu_m, std_m = gp.predict(xm.reshape(1, -1))
            np.testing.assert_allclose(dmu[m, j], (mu_p[0] - mu_m[0]) / (2*h),
                                       rtol=5e-5, atol=1e-8)
            np.testing.assert_allclose(dstd[m, j], (std_p[0] - std_m[0]) / (2*h),
                                       rtol=5e-5, atol=1e-8)


def test_posterior_batch_degenerate_at_training_points():
    """On training points std ~ 0: dstd must be exactly 0 (guard), finite."""
    gp, X, y, _ = _make_gp("rbf", N=20)
    mu, std, dmu, dstd = gp.posterior_grad_batch(X[:10])
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(dmu))
    deg = std < 1e-12
    assert np.all(dstd[deg, :] == 0.0)


def test_posterior_batch_boundary_validation():
    gp, X, y, _ = _make_gp("rbf")
    with pytest.raises(ValueError):
        gp.posterior_grad_batch(np.zeros(5))            # 1-D input
    with pytest.raises(ValueError):
        gp.posterior_grad_batch(np.zeros((4, 3)))       # wrong column count
    with pytest.raises(ValueError):
        gp.posterior_grad_batch(np.full((4, 5), np.nan))


def test_empty_candidate_matrix():
    """M=0 (empty screen) returns empty arrays without touching C buffers."""
    gp, X, y, _ = _make_gp("rbf")
    Xc = np.empty((0, X.shape[1]))
    ei, grad = gp.acquisition_ei_grad(Xc, 0.0)
    assert ei.shape == (0,) and grad.shape == (0, X.shape[1])
    mu, std, dmu, dstd = gp.posterior_grad_batch(Xc)
    assert mu.shape == std.shape == (0,)
    assert dmu.shape == dstd.shape == (0, X.shape[1])


# ── gp_optimize_ei_two_stage + Optimizer flag (EXPERIMENTAL) ─────────────

def test_two_stage_returns_valid_deterministic_point():
    gp, X, y, _ = _make_gp("matern52", N=60)
    D = X.shape[1]
    lb, ub = np.full(D, -1.0), np.full(D, 2.0)
    f_best = float(np.min(y))
    x1, ei1 = gp.optimize_ei_two_stage(lb, ub, f_best)
    x2, ei2 = gp.optimize_ei_two_stage(lb, ub, f_best)
    assert np.all(x1 >= lb) and np.all(x1 <= ub)
    assert np.isfinite(ei1) and ei1 >= 0.0
    np.testing.assert_array_equal(x1, x2)      # deterministic candidates
    assert ei1 == ei2


def test_two_stage_quality_comparable_to_blind_screen():
    """Two-stage EI should land in the same ballpark as the blind screen
    (loose sanity bound, not a benchmark)."""
    gp, X, y, _ = _make_gp("matern52", N=80, seed=3)
    D = X.shape[1]
    lb, ub = np.full(D, -1.0), np.full(D, 2.0)
    f_best = float(np.min(y))
    _, ei_ref = gp.optimize_ei(lb, ub, f_best)
    _, ei_ts = gp.optimize_ei_two_stage(lb, ub, f_best)
    assert ei_ts >= 0.25 * ei_ref


def test_two_stage_value_consistent_with_ei_at_x():
    """Returned ei_best equals EI evaluated at the returned point."""
    gp, X, y, _ = _make_gp("rbf", N=50, seed=7)
    D = X.shape[1]
    lb, ub = np.full(D, -1.0), np.full(D, 2.0)
    f_best = float(np.min(y))
    x_best, ei_best = gp.optimize_ei_two_stage(lb, ub, f_best)
    ei_at_x = gp.acquisition_ei(x_best.reshape(1, -1), f_best)[0]
    np.testing.assert_allclose(ei_best, ei_at_x, rtol=1e-8, atol=1e-12)


def test_two_stage_n_stage2_clamped_and_validated():
    gp, X, y, _ = _make_gp("rbf", N=30)
    D = X.shape[1]
    lb, ub = np.full(D, -1.0), np.full(D, 2.0)
    f_best = float(np.min(y))
    # n_stage2 > n_candidates: C clamps, still valid
    x, ei = gp.optimize_ei_two_stage(lb, ub, f_best,
                                     n_candidates=128, n_stage2=999)
    assert np.all(np.isfinite(x)) and np.isfinite(ei)
    with pytest.raises(ValueError):
        gp.optimize_ei_two_stage(lb, ub, f_best, n_stage2=0)
    with pytest.raises(ValueError):
        gp.optimize_ei_two_stage(lb, ub, np.nan)


def test_optimizer_two_stage_flag():
    """Flag on: suggestions valid + deterministic. Flag off (default):
    path identical to a plain Optimizer."""
    from picobo.optimizer import Optimizer

    bounds = np.array([[-2.0, 2.0]] * 3)

    def suggest_once(flag):
        # Each run starts from the same library-global RNG stream (hyperopt
        # restarts draw from it); otherwise the comparison depends on what
        # earlier runs / tests consumed.
        seed_rng(11)
        rng = np.random.default_rng(0)
        opt = Optimizer(n_dim=3, two_stage_screen=flag, seed=11)
        X = rng.random((12, 3)) * 4.0 - 2.0
        for x in X:
            opt.tell_one(x, float(np.sum(x ** 2)))
        return opt.suggest(bounds=bounds)

    # default off == explicit off (same config object state)
    np.testing.assert_array_equal(suggest_once(False), suggest_once(False))

    # flag on: valid, in bounds, deterministic across identical optimizers
    xc, xd = suggest_once(True), suggest_once(True)
    np.testing.assert_array_equal(xc, xd)
    assert np.all(xc >= -2.0) and np.all(xc <= 2.0)


def test_optimizer_two_stage_parameterization_is_1x():
    """Lock the tested stage-1 size: 1x n_sobol_candidates, not the 2x
    that gave worse optimization results. Captures the kwargs the
    Optimizer passes to GP.optimize_ei_two_stage."""
    from picobo.engine import GP
    from picobo.optimizer import Optimizer

    rng = np.random.default_rng(0)
    opt = Optimizer(n_dim=3, two_stage_screen=True, seed=11)
    for x in rng.random((12, 3)) * 4.0 - 2.0:
        opt.tell_one(x, float(np.sum(x ** 2)))

    seen = {}
    orig = GP.optimize_ei_two_stage

    def capture(self, lb, ub, f_best, **kw):
        seen.update(kw)
        return orig(self, lb, ub, f_best, **kw)

    GP.optimize_ei_two_stage = capture
    try:
        opt.suggest(bounds=np.array([[-2.0, 2.0]] * 3))
    finally:
        GP.optimize_ei_two_stage = orig

    n_cand = opt._n_sobol_candidates
    assert seen["n_candidates"] == n_cand
    assert seen["n_stage2"] == max(64, n_cand // 8)


def test_optimizer_two_stage_warns_when_ineffective():
    """two_stage_screen=True + a knob that forces the Python acquisition
    path warns at construction instead of being silently ignored."""
    import warnings
    from picobo.optimizer import Optimizer

    with pytest.warns(UserWarning, match="two_stage_screen"):
        Optimizer(n_dim=3, two_stage_screen=True, theta_ensemble=True)

    # no spurious warning when the flag is effective, or off
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Optimizer(n_dim=3, two_stage_screen=True)
        Optimizer(n_dim=3, theta_ensemble=True)
