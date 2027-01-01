"""Tests for the speed options:

  * candidate_sampler: sobol / halton / uniform / lhs screening for the
    C-level EI optimizer and the v3 Optimizer
  * n_sobol_candidates="auto": D-scaled screen size
  * refit_interval="auto": geometric-in-N periodic refit schedule

All options are opt-in; defaults must behave exactly as before (covered by
the pre-existing suites).
"""
import numpy as np
import pytest

from picobo import GP, Optimizer


def _seeded_data(n, d, seed):
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    z = 4.0 * X - 2.0
    y = np.sum(z ** 2, axis=1)          # sphere on [0,1]^d
    return X, y


def _fit_gp(n=40, d=3, seed=7):
    X, y = _seeded_data(n, d, seed)
    gp = GP(d, kernel="matern52", noise=1e-6)
    gp.fit(X, y, n_restarts=2)
    return gp, X, y


# ── candidate_sampler ────────────────────────────────────────────────

@pytest.mark.parametrize("sampler", ["sobol", "halton", "uniform", "lhs"])
def test_optimize_ei_samplers_in_bounds_and_consistent(sampler):
    gp, X, y = _fit_gp()
    d = X.shape[1]
    lb, ub = np.zeros(d), np.ones(d)
    f_best = float(y.min())
    x_best, ei_best = gp.optimize_ei(lb, ub, f_best, n_candidates=512,
                                     sampler=sampler)
    assert np.all(x_best >= lb - 1e-12) and np.all(x_best <= ub + 1e-12)
    assert np.isfinite(ei_best) and ei_best >= 0.0
    ei_at = gp.acquisition_ei(x_best.reshape(1, -1), f_best)[0]
    np.testing.assert_allclose(ei_at, ei_best, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("sampler", ["sobol", "halton", "uniform", "lhs"])
def test_optimize_ei_samplers_deterministic(sampler):
    """Candidate sets are fixed per run: two identical calls must agree."""
    gp, X, y = _fit_gp(seed=8)
    d = X.shape[1]
    lb, ub = np.zeros(d), np.ones(d)
    f_best = float(y.min())
    xa, va = gp.optimize_ei(lb, ub, f_best, n_candidates=256, sampler=sampler)
    xb, vb = gp.optimize_ei(lb, ub, f_best, n_candidates=256, sampler=sampler)
    np.testing.assert_array_equal(xa, xb)
    assert va == vb


def test_optimize_ei_screen_only_samplers_differ():
    """Screen-only (no polish): different samplers should generally pick
    different screening argmins — guards against the sampler flag being
    silently ignored."""
    gp, X, y = _fit_gp(seed=9)
    d = X.shape[1]
    lb, ub = np.zeros(d), np.ones(d)
    f_best = float(y.min())
    picks = {}
    for s in ("sobol", "halton", "uniform", "lhs"):
        x, _ = gp.optimize_ei(lb, ub, f_best, n_candidates=128,
                              n_local_starts=0, sampler=s)
        picks[s] = x
    distinct = {tuple(np.round(v, 12)) for v in picks.values()}
    assert len(distinct) >= 2


def test_optimize_ei_rejects_unknown_sampler():
    gp, X, y = _fit_gp()
    d = X.shape[1]
    with pytest.raises(ValueError, match="sampler"):
        gp.optimize_ei(np.zeros(d), np.ones(d), 0.0, sampler="latin")


def test_optimizer_rejects_unknown_sampler():
    with pytest.raises(ValueError, match="candidate_sampler"):
        Optimizer(2, candidate_sampler="qmc")


@pytest.mark.parametrize("sampler", ["halton", "uniform", "lhs"])
def test_optimizer_suggest_with_sampler(sampler):
    d = 2
    X, y = _seeded_data(20, d, 10)
    # stock configuration (EI/TS alternation pattern this test relies on)
    opt = Optimizer(d, n_restarts=2, candidate_sampler=sampler, preset=None)
    opt.tell(X, y)
    x = opt.suggest()
    assert x.shape == (d,) and np.all(x >= 0) and np.all(x <= 1)
    # deterministic within a run
    np.testing.assert_array_equal(x, opt.suggest())


# ── n_sobol_candidates="auto" ────────────────────────────────────────

@pytest.mark.parametrize("d,expected", [(2, 256), (4, 256), (6, 384),
                                        (20, 1280), (32, 2048), (50, 2048)])
def test_auto_candidates_schedule(d, expected):
    opt = Optimizer(d, n_sobol_candidates="auto")
    assert opt._n_sobol_candidates == expected


def test_auto_candidates_suggest_works():
    d = 3
    X, y = _seeded_data(20, d, 11)
    opt = Optimizer(d, n_restarts=2, n_sobol_candidates="auto")
    opt.tell(X, y)
    x = opt.suggest()
    assert x.shape == (d,) and np.all(x >= 0) and np.all(x <= 1)


def test_candidates_rejects_bad_value():
    with pytest.raises(ValueError, match="n_sobol_candidates"):
        Optimizer(2, n_sobol_candidates="adaptive")
    with pytest.raises(ValueError, match="n_sobol_candidates"):
        Optimizer(2, n_sobol_candidates=0)


# ── refit_interval="auto" ────────────────────────────────────────────

def test_auto_refit_interval_schedule_values():
    # floor of 5: small-N behavior matches the default fixed interval, the
    # schedule only relaxes as N grows (benchmarked: n//8 < 5 at tiny N
    # caused MORE refits than default and a 0.8x slowdown at D=2)
    opt = Optimizer(3, refit_interval="auto")
    for n, expected in [(0, 5), (7, 5), (16, 5), (40, 5), (48, 6), (100, 12),
                        (300, 37), (500, 50), (1000, 50)]:
        opt._y = np.zeros(n) if n else None
        assert opt._periodic_interval() == expected, n
    opt._y = None


def test_auto_refit_fires_and_counts_reset():
    d = 2
    X, y = _seeded_data(16, d, 12)
    opt = Optimizer(d, n_restarts=2, refit_interval="auto")
    opt.tell(X, y)             # full fit; counters reset
    assert opt._last_refit_updates == 0
    rng = np.random.default_rng(13)
    fired = []
    for i in range(10):
        xn = rng.random(d)
        opt.tell_one(xn, float(np.sum((4 * xn - 2) ** 2)))
        fired.append(opt._last_refit_updates)
    # With N growing 16 -> 26, interval = N//8 is 2-3: several refits must
    # have fired, and the counter must track them monotonically.
    assert fired[-1] > 0
    assert any(b > a for a, b in zip(fired, fired[1:]))
    # model stays usable
    x = opt.suggest()
    assert np.all(x >= 0) and np.all(x <= 1)


def test_auto_refit_tell_batch():
    d = 2
    X, y = _seeded_data(16, d, 14)
    opt = Optimizer(d, n_restarts=2, refit_interval="auto")
    opt.tell(X, y)
    Xb, yb = _seeded_data(6, d, 15)
    opt.tell_batch(Xb, yb)     # 6 updates >= interval (16//8=2) -> refit
    assert opt._last_refit_updates == opt._updates == 6
    assert opt.n_train == 22


def test_fixed_refit_semantics_unchanged():
    """Legacy modulo semantics for integer intervals must be preserved."""
    d = 2
    X, y = _seeded_data(10, d, 16)
    opt = Optimizer(d, n_restarts=2, refit_strategy="periodic",
                    refit_interval=3)
    opt.tell(X, y)
    rng = np.random.default_rng(17)
    refits = []
    for i in range(1, 7):
        xn = rng.random(d)
        before = opt._last_refit_updates
        opt.tell_one(xn, float(np.sum((4 * xn - 2) ** 2)))
        refits.append(opt._last_refit_updates != before)
    # updates counter hits 3 and 6 -> refits exactly at steps 3 and 6
    assert refits == [False, False, True, False, False, True]


def test_refit_interval_rejects_bad_value():
    with pytest.raises(ValueError, match="refit_interval"):
        Optimizer(2, refit_interval="always")
    with pytest.raises(ValueError, match="refit_interval"):
        Optimizer(2, refit_interval=0)


def test_auto_refit_composes_with_adaptive():
    d = 2
    X, y = _seeded_data(16, d, 18)
    opt = Optimizer(d, n_restarts=2, refit_strategy="adaptive",
                    refit_interval="auto")
    opt.tell(X, y)
    rng = np.random.default_rng(19)
    for _ in range(4):
        xn = rng.random(d)
        opt.tell_one(xn, float(np.sum((4 * xn - 2) ** 2)))
    x = opt.suggest()
    assert np.all(x >= 0) and np.all(x <= 1)


# ── preset="fast" ────────────────────────────────────────────────────

def test_preset_fast_wires_auto_schedules():
    opt = Optimizer(6, preset="fast")
    assert opt._refit_interval == "auto"
    assert opt._n_sobol_candidates_base == "auto"
    assert opt._candidate_sampler == "sobol"      # sampler stays default


def test_preset_fast_explicit_values_win():
    opt = Optimizer(6, preset="fast", refit_interval=7,
                    n_sobol_candidates=512)
    assert opt._refit_interval == 7
    assert opt._n_sobol_candidates_base == 512


def test_preset_rejects_unknown():
    with pytest.raises(ValueError, match="preset"):
        Optimizer(2, preset="turbo")


def test_minimize_forwards_preset():
    from picobo import minimize

    def sphere_obj(x):
        return float(np.sum((4.0 * np.asarray(x) - 2.0) ** 2))

    res = minimize(sphere_obj, 2, budget=20, seed=3, preset="fast")
    assert res["best_y"] < 1.0


# ── mini loop: all fast options together stay sane ───────────────────

def test_fast_options_mini_bo_loop():
    d = 2
    opt = Optimizer(d, n_restarts=2, refit_interval="auto",
                    n_sobol_candidates="auto", candidate_sampler="lhs",
                    seed=0)
    X, y = _seeded_data(8, d, 21)
    opt.tell(X, y)
    best = float(y.min())
    for _ in range(25):
        x = opt.suggest()
        v = float(np.sum((4 * x - 2) ** 2))
        best = min(best, v)
        opt.tell_one(x, v)
    # sphere optimum is 0 at x=0.5; a 33-eval budget must get close
    assert best < 0.3, best
