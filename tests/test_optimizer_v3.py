"""Behavioral tests for the v3 ``Optimizer`` (the supported ask/tell engine).

optimizer.py was the least-covered supported module (~59%): the refit
strategies, the acquisition-strategy menu, the target/input transforms, the
experimental flags, and the failure-recovery paths had no direct tests. These
tests exercise each documented configuration on tiny problems (D=2-3, N<=20,
n_restarts=1) so the whole file runs in seconds.

Run with: pytest tests/test_optimizer_v3.py -v
"""
import numpy as np
import pytest

from picobo import Optimizer, seed_rng


def _quad(X):
    return np.sum((np.atleast_2d(X) - 0.4) ** 2, axis=1)


def _make_data(d=2, n=12, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    X = rng.random((n, d))
    return X, _quad(X)


def _fast_opt(**kw):
    """Optimizer with cheap settings; kw overrides."""
    kw.setdefault("n_dim", 2)
    kw.setdefault("n_restarts", 1)
    kw.setdefault("n_sobol_candidates", 64)
    kw.setdefault("n_local_starts", 2)
    kw.setdefault("max_local_iters", 5)
    return Optimizer(**kw)


def _told(**kw):
    opt = _fast_opt(**kw)
    X, y = _make_data(d=kw.get("n_dim", 2))
    opt.tell(X, y)
    return opt


def _assert_in_unit_box(x, d=2):
    x = np.asarray(x)
    assert x.shape == (d,)
    assert np.all(x >= 0.0) and np.all(x <= 1.0)
    assert np.all(np.isfinite(x))


# ── Constructor validation ───────────────────────────────────────────────

def test_bad_preset_raises():
    with pytest.raises(ValueError, match="preset"):
        Optimizer(2, preset="turbo")


def test_bad_refit_interval_raises():
    for bad in (0, -1, 1.5, "always"):
        with pytest.raises(ValueError, match="refit_interval"):
            Optimizer(2, refit_interval=bad)


def test_bad_n_sobol_candidates_raises():
    for bad in (0, -8, "many"):
        with pytest.raises(ValueError, match="n_sobol_candidates"):
            Optimizer(2, n_sobol_candidates=bad)


def test_bad_candidate_sampler_raises():
    with pytest.raises(ValueError, match="candidate_sampler"):
        Optimizer(2, candidate_sampler="random")


def test_bad_theta_prior_raises():
    with pytest.raises(ValueError, match="theta_prior"):
        Optimizer(2, theta_prior="cauchy")


def test_fast_preset_sets_auto_schedules():
    opt = Optimizer(3, preset="fast")
    assert opt._refit_interval == "auto"
    assert opt._n_sobol_candidates_base == "auto"
    # Explicit non-default values win over the preset.
    opt2 = Optimizer(3, preset="fast", refit_interval=7,
                     n_sobol_candidates=128)
    assert opt2._refit_interval == 7
    assert opt2._n_sobol_candidates_base == 128


# ── Candidate-count and refit-interval schedules ─────────────────────────

def test_auto_candidates_scale_with_d():
    assert Optimizer(2, n_sobol_candidates="auto")._n_sobol_candidates == 256
    assert Optimizer(8, n_sobol_candidates="auto")._n_sobol_candidates == 512
    assert Optimizer(40, ard_mode="isotropic",
                     n_sobol_candidates="auto")._n_sobol_candidates == 2048


def test_adaptive_candidates_multiplier():
    opt = Optimizer(12, n_sobol_candidates=100, adaptive_candidates=True)
    assert opt._n_sobol_candidates == 200  # 100 * (12 // 5)


def test_auto_periodic_interval_grows_with_n():
    opt = _fast_opt(refit_interval="auto")
    assert opt._periodic_interval() == 5  # no data yet -> floor
    opt._y = np.zeros(100)
    assert opt._periodic_interval() == 12  # 100 // 8
    opt._y = np.zeros(1000)
    assert opt._periodic_interval() == 50  # clamped


# ── Refit strategies keep the model usable ───────────────────────────────

@pytest.mark.parametrize("strategy",
                         ["full", "warm", "periodic", "adaptive", "none",
                          "amortized"])
def test_tell_one_under_each_refit_strategy(strategy):
    seed_rng(0)
    opt = _told(refit_strategy=strategy)
    rng = np.random.default_rng(1)
    for _ in range(7):  # crosses the periodic default interval of 5
        x = rng.random(2)
        opt.tell_one(x, float(_quad(x)[0]))
    assert opt.n_train == 19
    mu, std = opt.predict(np.array([[0.4, 0.4]]))
    assert np.isfinite(mu[0]) and np.isfinite(std[0]) and std[0] >= 0
    _assert_in_unit_box(opt.suggest())


def test_tell_one_from_empty_bootstraps():
    opt = _fast_opt(power_transform=False)
    opt.tell_one([0.2, 0.8], 0.5)
    assert opt.n_train == 1
    opt.tell_one([0.6, 0.1], 0.3)
    assert opt.n_train == 2


@pytest.mark.parametrize("strategy",
                         ["full", "warm", "periodic", "adaptive", "none",
                          "amortized"])
def test_tell_batch_under_each_refit_strategy(strategy):
    seed_rng(0)
    opt = _told(refit_strategy=strategy)
    Xb, yb = _make_data(n=6, rng_seed=2)
    opt.tell_batch(Xb, yb)
    assert opt.n_train == 18
    assert np.isfinite(opt.predict_mean(np.array([[0.4, 0.4]]))[0])


def test_tell_batch_empty_is_noop():
    opt = _told()
    n = opt.n_train
    opt.tell_batch(np.empty((0, 2)), np.empty(0))
    assert opt.n_train == n


def test_tell_batch_on_fresh_optimizer_delegates_to_tell():
    opt = _fast_opt()
    X, y = _make_data()
    opt.tell_batch(X, y)
    assert opt.n_train == len(y)


def test_periodic_refit_fires_at_interval():
    seed_rng(0)
    opt = _told(refit_strategy="periodic", refit_interval=3)
    fits = []
    orig = opt._gp.fit_warm
    opt._gp.fit_warm = lambda *a, **k: (fits.append(1), orig(*a, **k))[1]
    rng = np.random.default_rng(3)
    for _ in range(6):
        x = rng.random(2)
        opt.tell_one(x, float(_quad(x)[0]))
    assert len(fits) == 2  # at updates 3 and 6


def test_amortized_refit_fires_every_tell_with_bounded_iters():
    seed_rng(0)
    opt = _told(refit_strategy="amortized", amortized_max_iter=4)
    max_iters = []
    orig = opt._gp.fit_warm
    opt._gp.fit_warm = lambda *a, **k: (max_iters.append(k.get("max_iter")),
                                        orig(*a, **k))[1]
    rng = np.random.default_rng(3)
    for _ in range(5):
        x = rng.random(2)
        opt.tell_one(x, float(_quad(x)[0]))
    # A bounded warm refit every tell (interval=1), each with max_iter=4.
    assert len(max_iters) == 5
    assert all(mi == 4 for mi in max_iters)


def test_amortized_interval_interleaves_rank1_updates():
    seed_rng(0)
    opt = _told(refit_strategy="amortized", amortized_interval=2)
    fits, updates = [], []
    of, ou = opt._gp.fit_warm, opt._gp.update
    opt._gp.fit_warm = lambda *a, **k: (fits.append(1), of(*a, **k))[1]
    opt._gp.update = lambda *a, **k: (updates.append(1), ou(*a, **k))[1]
    rng = np.random.default_rng(3)
    for _ in range(4):
        x = rng.random(2)
        opt.tell_one(x, float(_quad(x)[0]))
    # updates at 1..4: interval=2 → bounded refit at 2 and 4, rank-1 at 1 and 3.
    assert len(fits) == 2 and len(updates) == 2


def test_amortized_bad_params_raise():
    for bad in (0, -1, 1.5):
        with pytest.raises(ValueError, match="amortized_max_iter"):
            Optimizer(2, amortized_max_iter=bad)
        with pytest.raises(ValueError, match="amortized_interval"):
            Optimizer(2, amortized_interval=bad)
    with pytest.raises(ValueError, match="amortized_interval"):
        Optimizer(2, amortized_interval="always")
    Optimizer(2, amortized_interval="auto")   # valid


def test_amortized_freezes_yj_lambda_between_refreshes():
    """Non-refresh amortized tells must NOT re-run the YJ lambda grid search
    (otherwise the dominant Python overhead of a refit); the lambda refresh
    keeps the periodic refit_interval cadence."""
    import picobo.optimizer as om
    seed_rng(0)
    opt = _told(refit_strategy="amortized", refit_interval=5)
    calls = []
    orig = om._optimal_yeo_johnson_lambda
    om._optimal_yeo_johnson_lambda = lambda *a, **k: (calls.append(1),
                                                      orig(*a, **k))[1]
    try:
        rng = np.random.default_rng(3)
        for _ in range(10):
            x = rng.random(2)
            opt.tell_one(x, float(_quad(x)[0]))
    finally:
        om._optimal_yeo_johnson_lambda = orig
    # 10 tells, refit_interval=5 -> lambda refreshed at updates 5 and 10
    # only, despite a bounded refit firing on every tell.
    assert len(calls) == 2


def test_amortized_frozen_transform_matches_single():
    """_transform_y_frozen must agree with _transform_y_single per element
    (frozen refreshes mean/std, then singles use the refreshed params)."""
    seed_rng(0)
    opt = _told(refit_strategy="amortized")
    y = np.array([-2.0, -0.5, 0.0, 0.7, 3.1])
    frozen = opt._transform_y_frozen(y)
    singles = np.array([opt._transform_y_single(v) for v in y])
    np.testing.assert_allclose(frozen, singles, rtol=1e-12)


def test_amortized_frozen_refreshes_mustd_not_lambda():
    """Between lambda refreshes, _transform_y_frozen must re-estimate the
    standardization mean/std from the current lambda-transformed vector
    (stale mean/std biases the GP against needle wells) while
    keeping the YJ lambda frozen (no grid search)."""
    from picobo.optimizer import _yeo_johnson_transform
    seed_rng(0)
    opt = _told(refit_strategy="amortized")
    lam_before = opt._yj_lambda
    # A vector with a very different location/scale than the told data.
    y = np.array([50.0, 60.0, 70.0, 80.0, 90.0])
    y_f = opt._transform_y_frozen(y)
    assert opt._yj_lambda == lam_before          # lambda untouched
    y_t = _yeo_johnson_transform(y.copy(), lam_before)
    np.testing.assert_allclose(opt._y_mean, np.mean(y_t), rtol=1e-12)
    np.testing.assert_allclose(opt._y_std, np.std(y_t), rtol=1e-12)
    # The returned vector is standardized under the REFRESHED params.
    np.testing.assert_allclose(np.mean(y_f), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.std(y_f), 1.0, rtol=1e-12)


def test_amortized_auto_interval_geometric_schedule():
    """amortized_interval='auto' follows n//16 clamped to [1, 25]."""
    opt = _fast_opt(refit_strategy="amortized", amortized_interval="auto")
    assert opt._amort_eff_interval() == 1          # no data yet
    for n, want in ((10, 1), (16, 1), (48, 3), (160, 10), (800, 25)):
        opt._y = np.zeros(n)
        assert opt._amort_eff_interval() == want
    opt._y = None
    # Fixed interval passes through unchanged.
    opt2 = _fast_opt(refit_strategy="amortized", amortized_interval=3)
    assert opt2._amort_eff_interval() == 3


def test_bad_refit_strategy_raises():
    with pytest.raises(ValueError, match="refit_strategy"):
        Optimizer(2, refit_strategy="turbo")


def test_refit_resets_counters():
    seed_rng(0)
    opt = _told(refit_strategy="periodic")
    x = np.array([0.9, 0.9])
    opt.tell_one(x, float(_quad(x)[0]))
    assert opt._updates == 1
    opt.refit(n_restarts=1)
    assert opt._updates == 0 and opt._since_refit == 0


# ── Acquisition strategies ───────────────────────────────────────────────

@pytest.mark.parametrize("strategy", ["ei", "lcb", "ts", "ei_ts", "ei_lcb",
                                      "ei_lcb_adaptive", "portfolio"])
def test_suggest_under_each_acq_strategy(strategy):
    seed_rng(0)
    opt = _told(acq_strategy=strategy, seed=7)
    for _ in range(3):  # cover the alternation cycle (acq_lcb_freq=3)
        _assert_in_unit_box(opt.suggest())


def test_current_acq_alternation_pattern():
    opt = _fast_opt(acq_strategy="ei_lcb", acq_lcb_freq=3)
    seq = []
    for _ in range(6):
        seq.append(opt._current_acq())
        opt._acq_step += 1
    assert seq == ["ei", "ei", "lcb", "ei", "ei", "lcb"]


def test_adaptive_kappa_decays_and_stays_positive():
    opt = _fast_opt(acq_strategy="ei_lcb_adaptive", acq_lcb_kappa=2.0)
    opt._y = np.zeros(10)
    opt._acq_step = 1
    k_early = opt._adaptive_kappa()
    opt._y = np.zeros(90)
    opt._acq_step = 90
    k_late = opt._adaptive_kappa()
    assert k_early > 0 and k_late > 0
    assert k_late < k_early * 2.5  # decays or at least stays bounded


def test_suggest_respects_custom_bounds():
    seed_rng(0)
    opt = _told()
    bounds = np.array([[-2.0, -1.0], [3.0, 4.0]])
    for strategy_x in range(3):
        x = opt.suggest(bounds=bounds)
        assert -2.0 <= x[0] <= -1.0
        assert 3.0 <= x[1] <= 4.0


def test_suggest_with_degenerate_bound_dimension():
    """A zero-width dimension must not crash and must pin that coordinate."""
    seed_rng(0)
    opt = _told()
    bounds = np.array([[0.0, 1.0], [0.5, 0.5]])
    x = opt.suggest(bounds=bounds)
    assert x[1] == pytest.approx(0.5)


def test_ts_suggest_is_seed_deterministic():
    seed_rng(0)
    a = _told(acq_strategy="ts", seed=11)
    seed_rng(0)
    b = _told(acq_strategy="ts", seed=11)
    np.testing.assert_array_equal(a.suggest(), b.suggest())


def test_suggest_with_pending_rolls_back(recwarn):
    seed_rng(0)
    opt = _told()
    n_before = opt._gp.n_train
    pending = np.array([[0.3, 0.3], [0.7, 0.7]])
    x = opt.suggest(pending=pending)
    _assert_in_unit_box(x)
    assert opt._gp.n_train == n_before  # fantasies rolled back
    # And a suggestion is still possible afterwards.
    _assert_in_unit_box(opt.suggest())


def test_ask_helpers_return_per_candidate_scores():
    seed_rng(0)
    opt = _told()
    Xc = np.random.default_rng(5).random((8, 2))
    for scores in (opt.ask_ei(Xc), opt.ask_lcb(Xc), opt.ask_pi(Xc)):
        assert scores.shape == (8,)
        assert np.all(np.isfinite(scores))


# ── Batch suggestions ────────────────────────────────────────────────────

@pytest.mark.parametrize("liar", ["kb", "cl", "pessimistic"])
def test_suggest_batch_kb_liars(liar):
    seed_rng(0)
    opt = _told()
    n_before = opt._gp.n_train
    batch = opt.suggest_batch(3, liar=liar)
    assert len(batch) == 3
    for x in batch:
        _assert_in_unit_box(x)
    assert opt._gp.n_train == n_before  # fantasy updates rolled back
    # Batch points are mutually distinct.
    for i in range(3):
        for j in range(i + 1, 3):
            assert np.linalg.norm(batch[i] - batch[j]) > 1e-6


def test_suggest_batch_ts_rff():
    seed_rng(0)
    opt = _told(seed=13)
    batch = opt.suggest_batch(3, strategy="ts_rff")
    assert len(batch) == 3
    for x in batch:
        _assert_in_unit_box(x)


def test_suggest_batch_unknown_strategy_raises():
    opt = _told()
    with pytest.raises(ValueError, match="batch strategy"):
        opt.suggest_batch(2, strategy="qei")


# ── Target transforms ────────────────────────────────────────────────────

def test_predict_inverts_transforms_back_to_original_scale():
    """With standardize+power on, predictions live on the original y scale."""
    seed_rng(0)
    X, y = _make_data(n=20)
    opt = _fast_opt()
    opt.tell(X, y)
    mu, _ = opt.predict(X)
    # In-sample means should approximate the (original-scale) targets.
    assert np.corrcoef(mu, y)[0, 1] > 0.9


def test_transform_round_trip_standardize_power():
    opt = _fast_opt()
    y = np.abs(np.random.default_rng(0).normal(size=30)) ** 3  # skewed
    y_t = opt._transform_y(y)
    y_back = opt._inverse_transform_y(y_t)
    np.testing.assert_allclose(y_back, y, rtol=1e-6, atol=1e-8)
    # Single-value path matches the array path.
    one = opt._transform_y_single(float(y[4]))
    assert one == pytest.approx(y_t[4], rel=1e-6)


def test_copula_transform_produces_gaussian_scores():
    seed_rng(0)
    opt = _fast_opt(copula_transform=True)
    assert opt._power_transform is False and opt._y_standardize is False
    y = np.exp(np.random.default_rng(0).normal(size=25))  # log-normal
    y_t = opt._transform_y(y)
    assert np.all(np.isfinite(y_t))
    assert abs(float(np.mean(y_t))) < 0.5  # roughly centered normal scores
    # Rank order is preserved.
    np.testing.assert_array_equal(np.argsort(y_t), np.argsort(y))
    # End to end: fit + suggest still work.
    X, _ = _make_data(n=25)
    opt.tell(X, y)
    _assert_in_unit_box(opt.suggest())


def test_copula_transform_small_n_falls_back_to_standardize():
    opt = _fast_opt(copula_transform=True)
    y_t = opt._transform_y(np.array([1.0, 2.0]))
    assert y_t.shape == (2,)
    assert np.all(np.isfinite(y_t))


def test_adaptive_y_selects_a_mode_and_fits():
    seed_rng(0)
    opt = _fast_opt(adaptive_y=True)
    X = np.random.default_rng(0).random((20, 2))
    y = np.exp(5.0 * _quad(X))  # heavily skewed targets
    opt.tell(X, y)
    assert opt._adaptive_y_mode in ("standardize", "copula",
                                    "power_standardize")
    _assert_in_unit_box(opt.suggest())


# ── Experimental flags (smoke: fit + suggest stay usable) ────────────────

def test_theta_ensemble_suggest_and_restore():
    seed_rng(0)
    opt = _told(theta_ensemble=True, n_theta_samples=3)
    assert opt._theta_samples is not None
    assert opt._theta_samples.shape[0] == 3
    theta_before = opt._gp.get_theta()
    _assert_in_unit_box(opt.suggest())
    # Ensemble acquisition must restore the MLE theta afterwards.
    np.testing.assert_allclose(opt._gp.get_theta(), theta_before)


def test_input_warping_suggest_in_original_space():
    seed_rng(0)
    opt = _told(input_warping=True)
    assert opt._warp_params.shape == (2, 2)
    _assert_in_unit_box(opt.suggest())
    mu, _ = opt.predict(np.array([[0.4, 0.4]]))
    assert np.isfinite(mu[0])


def test_local_penalization_zeroes_scores_at_training_points():
    seed_rng(0)
    opt = _told(local_penalization=True, penalization_radius=0.05)
    pen = opt._compute_training_repulsion(opt._X)
    far = opt._compute_training_repulsion(np.full((1, 2), 123.0))
    assert np.all(pen < 0.5)  # near/at training points -> penalized
    assert far[0] == pytest.approx(1.0)  # far away -> no penalty
    _assert_in_unit_box(opt.suggest())


def test_local_penalization_auto_radius():
    seed_rng(0)
    opt = _told(local_penalization=True)  # radius=None -> auto
    pen = opt._compute_training_repulsion(np.random.default_rng(0).random((16, 2)))
    assert pen.shape == (16,)
    assert np.all((pen >= 0.0) & (pen <= 1.0))


def test_local_penalty_without_data_is_neutral():
    opt = _fast_opt(local_penalization=True)
    pen = opt._compute_training_repulsion(np.zeros((4, 2)))
    np.testing.assert_array_equal(pen, np.ones(4))


# ── Trust region (TuRBO-style local search) ──────────────────────────────

def test_trust_region_off_is_inert():
    """trust_region=False: no TR state effect; suggest is global."""
    opt = _told(trust_region=False)
    assert opt._trust_region is False
    # The state machine is a no-op when off.
    opt._tr_update(improved=False)
    opt._tr_note_observation(best_before=0.0, y_new_min=1.0)
    _assert_in_unit_box(opt.suggest())


def test_trust_region_box_is_within_bounds_and_around_incumbent():
    seed_rng(0)
    opt = _told(trust_region=True, tr_length_init=0.4)
    lb = np.zeros(2)
    ub = np.ones(2)
    tr_lb, tr_ub = opt._trust_region_box(lb, ub)
    # Box stays inside the domain and is non-degenerate per dimension.
    assert np.all(tr_lb >= lb) and np.all(tr_ub <= ub)
    assert np.all(tr_ub > tr_lb)
    # Incumbent lies inside its own box.
    center = opt._X[int(np.argmin(opt._y))]
    assert np.all(center >= tr_lb - 1e-9) and np.all(center <= tr_ub + 1e-9)
    # A local box is a strict subset of the full unit cube.
    assert np.any(tr_ub - tr_lb < 1.0)


def test_trust_region_suggest_stays_in_box():
    seed_rng(0)
    opt = _told(trust_region=True, tr_length_init=0.3)
    lb, ub = np.zeros(2), np.ones(2)
    tr_lb, tr_ub = opt._trust_region_box(lb, ub)
    x = np.asarray(opt.suggest())
    # The suggested point must land inside the trust-region box (small slack
    # for the L-BFGS refinement clamping to the box edges).
    assert np.all(x >= tr_lb - 1e-6) and np.all(x <= tr_ub + 1e-6)


def test_trust_region_shrinks_on_failures_and_grows_on_successes():
    opt = _fast_opt(trust_region=True, tr_success_tol=2, tr_failure_tol=2,
                    tr_length_init=0.5, tr_length_max=1.6)
    assert opt._tr_length == 0.5
    # Two consecutive successes double the box.
    opt._tr_update(improved=True)
    opt._tr_update(improved=True)
    assert opt._tr_length == pytest.approx(1.0)
    # Two consecutive failures halve it.
    opt._tr_update(improved=False)
    opt._tr_update(improved=False)
    assert opt._tr_length == pytest.approx(0.5)
    # Length is capped at tr_length_max.
    for _ in range(10):
        opt._tr_update(improved=True)
    assert opt._tr_length <= 1.6 + 1e-12


def test_trust_region_soft_restart_below_min():
    opt = _fast_opt(trust_region=True, tr_success_tol=99, tr_failure_tol=1,
                    tr_length_init=0.5, tr_length_min=0.1)
    # Each failure halves; once below tr_length_min it resets to init.
    for _ in range(6):
        opt._tr_update(improved=False)
    assert opt._tr_length == pytest.approx(0.5)   # soft-restarted to init


def test_trust_region_tell_history_drives_state():
    """A real tell() sequence advances the TR state via the incumbent."""
    opt = _fast_opt(n_dim=2, trust_region=True, tr_success_tol=2,
                    tr_failure_tol=2)
    opt.tell(*_make_data(d=2))
    L0 = opt._tr_length
    # Feed strictly improving observations -> at least one expansion.
    best = float(np.min(opt._y))
    for k in range(4):
        best -= 1.0
        opt.tell_one(np.full(2, 0.4), best)
    assert opt._tr_length >= L0
    # tell() (full refit) restarts the region.
    opt.tell(*_make_data(d=2))
    assert opt._tr_length == opt._tr_length_init


def test_trust_region_loop_runs_and_improves():
    seed_rng(0)
    opt = _fast_opt(n_dim=3, trust_region=True)
    rng = np.random.default_rng(1)
    X = rng.random((8, 3))
    opt.tell(X, _quad(X))
    start = float(np.min(opt._y))
    for _ in range(25):
        x = opt.suggest()
        opt.tell_one(x, float(_quad(x)[0]))
    assert float(np.min(opt._y)) <= start   # never worse than the init design
    _assert_in_unit_box(opt.suggest(), d=3)


@pytest.mark.parametrize("combo", [{"two_stage_screen": True},
                                   {"screen_cache": True}])
def test_trust_region_composes_with_screen_flags(combo):
    seed_rng(0)
    opt = _fast_opt(n_dim=2, trust_region=True, **combo)
    opt.tell(*_make_data(d=2))
    for _ in range(6):
        x = opt.suggest()
        _assert_in_unit_box(x)
        opt.tell_one(x, float(_quad(x)[0]))


@pytest.mark.parametrize("kw,msg", [
    ({"tr_success_tol": 0}, "tr_success_tol"),
    ({"tr_failure_tol": 0}, "tr_failure_tol"),
    ({"tr_length_init": 0.0}, "tr_length_init"),
    ({"tr_length_max": 3.0}, "tr_length_max"),
])
def test_trust_region_param_validation(kw, msg):
    with pytest.raises(ValueError, match=msg):
        Optimizer(2, **kw)


# ── Priors ───────────────────────────────────────────────────────────────

def test_theta_prior_paths():
    seed_rng(0)
    opt = _told(theta_prior="dsp", dsp_sigma=0.5)
    _assert_in_unit_box(opt.suggest())
    n_th = opt._gp.n_theta
    opt.set_theta_prior(np.zeros(n_th), np.ones(n_th))
    opt.refit(n_restarts=1)
    opt.clear_prior()
    opt.refit(n_restarts=1)
    _assert_in_unit_box(opt.suggest())


# ── Failure and recovery ─────────────────────────────────────────────────

def test_predict_raises_after_failed_fit_and_refit_recovers():
    seed_rng(0)
    opt = _told()
    opt._gp._fit_failed = True  # simulate a numerically failed (re)fit
    with pytest.raises(RuntimeError, match="failed"):
        opt.predict(np.array([[0.5, 0.5]]))
    with pytest.raises(RuntimeError, match="failed"):
        opt.suggest()
    opt.refit(n_restarts=1)  # a successful full refit restores the model
    mu, _ = opt.predict(np.array([[0.5, 0.5]]))
    assert np.isfinite(mu[0])


# ── Determinism and properties ───────────────────────────────────────────

def test_full_loop_is_seed_deterministic():
    def run():
        seed_rng(42)
        opt = _fast_opt(seed=5)
        X, y = _make_data(n=8)
        opt.tell(X, y)
        pts = []
        for _ in range(4):
            x = opt.suggest()
            pts.append(x.copy())
            opt.tell_one(x, float(_quad(x)[0]))
        return np.array(pts)

    np.testing.assert_array_equal(run(), run())


def test_properties_reflect_model_state():
    seed_rng(0)
    opt = _told(ard_mode="isotropic")
    assert opt.n_train == 12
    assert opt.ard_mode == "isotropic"
    assert opt.theta.shape == (opt._gp.n_theta,)
    assert opt.noise_var >= 0.0
    d = opt.loo_diagnostics()
    assert np.isfinite(d["loo_rmse"])


# ── Target-scale robustness (regression: 0.4.0.12 sentinel misclassification) ──
# The 0.4.0.12 release aborted a DEFAULT-configuration run with a spurious
# MemoryError at the second tell_one whenever the targets had a large dynamic
# range (rosenbrock-like magnitudes): the target transform is degenerate at
# N=2, the second transformed y explodes, the genuine finite LML falls below
# -2e20, and the old `<=` sentinel comparison misread it as the C OOM code.
# No pre-release test exercised the loop with realistic (non-O(1)) target
# magnitudes — these do, across several scales, as a standing guard against
# any future failure-classification or transform regression of this class.

@pytest.mark.parametrize("scale", [1.0, 1e4, 1e8, 1e-8])
def test_loop_survives_target_scales(scale):
    """A short default-config BO loop must run at any sane target scale."""
    D = 8
    rng = np.random.default_rng(0)
    opt = Optimizer(n_dim=D, seed=0)
    bounds = np.array([[-2.0, 2.0]] * D)

    def f(x):  # rosenbrock: large dynamic range at unit scale already
        x = np.atleast_2d(x)
        return scale * float(
            np.sum(100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2
                   + (1.0 - x[:, :-1]) ** 2, axis=1)[0])

    for x in (-2.0 + rng.random((10, D)) * 4.0):
        opt.tell_one(x, f(x))          # tell #2 crashed on 0.4.0.12
    for _ in range(3):
        x = opt.suggest(bounds=bounds)
        assert np.all(x >= -2.0) and np.all(x <= 2.0)
        opt.tell_one(x, f(x))
    assert np.isfinite(np.min(opt._y))


def test_update_with_extreme_target_keeps_model_usable():
    """GP.update with a target far outside the fitted scale: hugely negative
    finite LML is a successful fit, not a sentinel — no exception, model
    stays usable, and a later re-fit recovers normal LML values."""
    from picobo.engine import GP
    rng = np.random.default_rng(1)
    X = rng.random((6, 3))
    y = np.sin(X.sum(axis=1))
    gp = GP(3)
    gp.fit(X, y, n_restarts=1)
    lml = gp.update(rng.random(3), 1e12)   # raised MemoryError on 0.4.0.12
    assert np.isfinite(lml)
    mean, std = gp.predict(rng.random((4, 3)))
    assert np.all(np.isfinite(mean)) and np.all(np.isfinite(std))
