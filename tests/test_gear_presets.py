"""Gears: preset="quality" / "balanced" / "fast" are pure aliases of options.

"quality" is the default; preset=None selects the stock configuration. The
gear-controlled options default to None and resolve as
explicit value > gear value > stock value.
"""
import inspect

import numpy as np
import pytest

import picobo
from picobo import Optimizer, minimize
from picobo.optimizer import DEFAULT_PRESET, GEAR_PRESETS, _STOCK_DEFAULTS

GEARS = ["quality", "balanced", "fast"]


def _sphere(x):
    return float(np.sum((np.asarray(x) - 0.3) ** 2))


def _trace(opt_factory, d=3, n_init=8, steps=10, seed=11):
    """Run a short seeded loop and return all suggestions."""
    picobo.seed_rng(seed)
    rng = np.random.default_rng(seed)
    X0 = rng.random((n_init, d))
    y0 = np.array([_sphere(x) for x in X0])
    opt = opt_factory()
    opt.tell(X0, y0)
    best, out = float(y0.min()), []
    for _ in range(steps):
        x = opt.suggest(f_best=best)
        y = _sphere(x)
        opt.tell_one(x, y)
        best = min(best, y)
        out.append(np.array(x))
    return np.array(out)


def test_gear_options_default_to_unset_in_signature():
    sig = inspect.signature(Optimizer.__init__).parameters
    for k in _STOCK_DEFAULTS:
        assert sig[k].default is None, k
    assert sig["preset"].default == DEFAULT_PRESET == "quality"


def test_preset_none_is_stock_configuration():
    a = _trace(lambda: Optimizer(3, preset=None))
    b = _trace(lambda: Optimizer(3, preset=None, **_STOCK_DEFAULTS))
    assert np.array_equal(a, b)
    opt = Optimizer(3, preset=None)
    assert opt._kernel == "matern52" and opt._trust_region is False
    assert opt._acq_strategy == "ei_ts" and opt._strategy == "periodic"


def test_default_is_quality_gear():
    a = _trace(lambda: Optimizer(3))
    b = _trace(lambda: Optimizer(3, preset="quality"))
    assert np.array_equal(a, b)


def test_gear_keys_are_known_options():
    sig = inspect.signature(Optimizer.__init__).parameters
    for g in GEARS:
        for k in GEAR_PRESETS[g]:
            assert k in sig and k in _STOCK_DEFAULTS, (g, k)


@pytest.mark.parametrize("gear", GEARS)
def test_gear_is_bit_identical_to_explicit_options(gear):
    a = _trace(lambda: Optimizer(3, preset=gear))
    b = _trace(lambda: Optimizer(3, preset=None, **GEAR_PRESETS[gear]))
    assert np.array_equal(a, b)


@pytest.mark.parametrize("gear", GEARS)
def test_gear_sets_core_options(gear):
    opt = Optimizer(4, preset=gear)
    assert opt._strategy == "amortized"
    assert opt._acq_strategy == "ei_lcb"
    assert opt._acq_lcb_freq == 2


def test_balanced_and_fast_use_auto_schedules():
    for g in ("balanced", "fast"):
        opt = Optimizer(6, preset=g)
        assert opt._refit_interval == "auto"
        assert opt._n_sobol_candidates_base == "auto"
    assert Optimizer(6, preset="quality")._n_sobol_candidates_base == 2048


def test_explicit_values_win_over_gear():
    opt = Optimizer(4, preset="quality", acq_lcb_freq=4, refit_strategy="full")
    assert opt._acq_lcb_freq == 4
    assert opt._strategy == "full"


def test_explicit_stock_values_win_over_gear():
    # Passing a value equal to the stock default still overrides the gear.
    for g in (None, *GEARS):
        opt = Optimizer(4, preset=g, kernel="matern52", trust_region=False,
                        acq_strategy="ei_ts", theta_prior="none",
                        refit_strategy="periodic")
        assert opt._kernel == "matern52" and opt._trust_region is False
        assert opt._acq_strategy == "ei_ts"
        assert opt._strategy == "periodic"


def _min(**kw):
    picobo.seed_rng(5)
    return minimize(_sphere, 2, budget=14, seed=5, **kw)


def test_minimize_default_is_quality_gear():
    a = _min()
    b = _min(preset="quality")
    assert np.array_equal(a["X"], b["X"])


def test_minimize_preset_none_keeps_its_base():
    # preset=None: Matern-3/2, 2 restarts on the stock Optimizer options.
    a = _min(preset=None)
    b = _min(preset=None, kernel="matern32", n_restarts=2, refit_strategy="periodic",
             refit_interval=5, n_sobol_candidates=2048, n_local_starts=5,
             max_lbfgs_iter=20, theta_prior="none")
    assert np.array_equal(a["X"], b["X"])


@pytest.mark.parametrize("gear", GEARS)
def test_minimize_accepts_gears(gear):
    res = minimize(_sphere, 2, budget=16, seed=3, preset=gear)
    assert np.isfinite(res["best_y"]) and res["best_y"] < 0.5


def test_unknown_gear_rejected():
    with pytest.raises(ValueError, match="preset"):
        Optimizer(2, preset="ultra")
