"""EXPERIMENTAL screen K* cache (acq_cache.c).

Contract under test: with the cache enabled, the C suggest paths return
BIT-IDENTICAL results to the uncached paths for element-wise kernel
configs (all Matern kernels, ARD RBF) — across appends (update), full
refits (fit), truncation, and normalization. Isotropic RBF goes through
a BLAS kernel path whose appended rows may differ by ~1 ulp, so it gets
an allclose check instead.
"""
import numpy as np
import pytest

from picobo import GP, seed_rng
from picobo.optimizer import Optimizer


def _make_pair(D=4, N=20, seed=0, kernel="matern52", normalize=False):
    """Two identically-fitted GPs: (cached, uncached)."""
    rng = np.random.default_rng(seed)
    X = rng.random((N, D)) * 4.0 - 2.0
    y = np.sum(X ** 2, axis=1) + 0.1 * rng.standard_normal(N)
    gps = []
    for _ in range(2):
        gp = GP(n_dim=D, kernel=kernel)
        if normalize:
            gp.set_normalize(True)
        # n_restarts=1: multi-restart draws from the library-global RNG
        # would let the two fits land on different theta (test the RNG,
        # not the cache)
        gp.fit(X, y, n_restarts=1)
        gps.append(gp)
    gps[0].set_screen_cache(True)
    return gps[0], gps[1], rng


def _loop_suggestions(gp_a, gp_b, rng, D, n_steps=8,
                      method="optimize_ei"):
    """Drive both GPs through an identical update sequence (appends
    exercise the cache's incremental rows) and collect suggestions.
    Full-refit invalidation has its own dedicated test."""
    lb, ub = np.full(D, -2.0), np.full(D, 2.0)
    out_a, out_b = [], []
    for t in range(n_steps):
        f_best = -1.0 + 0.01 * t
        for gp, out in ((gp_a, out_a), (gp_b, out_b)):
            if method == "optimize_ei":
                x, v = gp.optimize_ei(lb, ub, f_best)
            elif method == "optimize_lcb":
                x, v = gp.optimize_lcb(lb, ub)
            else:
                x, v = gp.optimize_ei_two_stage(lb, ub, f_best)
            out.append((x.copy(), v))
        x_new = rng.random(D) * 4.0 - 2.0
        y_new = float(np.sum(x_new ** 2))
        for gp in (gp_a, gp_b):
            gp.update(x_new, y_new)
    return out_a, out_b


def _assert_pairs_equal(out_a, out_b, exact=True):
    for (xa, va), (xb, vb) in zip(out_a, out_b):
        if exact:
            np.testing.assert_array_equal(xa, xb)
            assert va == vb
        else:
            np.testing.assert_allclose(xa, xb, rtol=1e-9, atol=1e-12)
            np.testing.assert_allclose(va, vb, rtol=1e-9)


@pytest.mark.parametrize("normalize", [False, True])
def test_optimize_ei_bitidentical_across_updates(normalize):
    D = 4
    gp_a, gp_b, rng = _make_pair(D=D, normalize=normalize)
    out_a, out_b = _loop_suggestions(gp_a, gp_b, rng, D)
    _assert_pairs_equal(out_a, out_b, exact=True)


def test_optimize_ei_bitidentical_across_full_refits():
    """A full gp.fit between suggests (theta + epoch change) must
    invalidate the cache and still give identical results."""
    D = 3
    gp_a, gp_b, rng = _make_pair(D=D, N=15, seed=1)
    lb, ub = np.full(D, -2.0), np.full(D, 2.0)
    X = rng.random((15, D)) * 4.0 - 2.0
    y = np.sum((X - 0.5) ** 2, axis=1)
    for t in range(4):
        for gp in (gp_a, gp_b):
            # n_restarts=1: multi-restart fits draw random starts from
            # the library-global RNG, so two sequential fits can land on
            # different theta — that would test the RNG, not the cache.
            gp.fit(X, y, n_restarts=1)
        xa, va = gp_a.optimize_ei(lb, ub, float(np.min(y)))
        xb, vb = gp_b.optimize_ei(lb, ub, float(np.min(y)))
        np.testing.assert_array_equal(xa, xb)
        assert va == vb
        X = np.vstack([X, rng.random((2, D)) * 4.0 - 2.0])
        y = np.sum((X - 0.5) ** 2, axis=1)


def test_optimize_lcb_bitidentical():
    D = 4
    gp_a, gp_b, rng = _make_pair(D=D, seed=2)
    out_a, out_b = _loop_suggestions(gp_a, gp_b, rng, D,
                                     method="optimize_lcb")
    _assert_pairs_equal(out_a, out_b, exact=True)


def test_two_stage_bitidentical_with_cache():
    D = 4
    gp_a, gp_b, rng = _make_pair(D=D, seed=3)
    out_a, out_b = _loop_suggestions(gp_a, gp_b, rng, D,
                                     method="two_stage")
    _assert_pairs_equal(out_a, out_b, exact=True)


def test_truncate_rollback_consistent():
    """Fantasy pattern: update -> suggest -> truncate -> update different
    point -> suggest. Cached must equal uncached at every step."""
    D = 3
    gp_a, gp_b, rng = _make_pair(D=D, N=12, seed=4)
    lb, ub = np.full(D, -2.0), np.full(D, 2.0)
    n0 = 12
    for gp in (gp_a, gp_b):
        gp.update(np.zeros(D), 0.5)
    xa, va = gp_a.optimize_ei(lb, ub, 0.0)
    xb, vb = gp_b.optimize_ei(lb, ub, 0.0)
    np.testing.assert_array_equal(xa, xb)
    for gp in (gp_a, gp_b):
        gp.truncate(n0)
        gp.update(np.full(D, 0.25), 0.7)
    xa, va = gp_a.optimize_ei(lb, ub, 0.0)
    xb, vb = gp_b.optimize_ei(lb, ub, 0.0)
    np.testing.assert_array_equal(xa, xb)
    assert va == vb


def test_fit_warm_data_replacement_invalidates():
    """gp.fit_warm replaces the training data wholesale (without the
    theta re-draw of gp.fit) — the cache must invalidate via fit_epoch
    and stay identical to uncached."""
    D = 3
    gp_a, gp_b, rng = _make_pair(D=D, N=15, seed=12)
    lb, ub = np.full(D, -2.0), np.full(D, 2.0)
    for t in range(3):
        X = rng.random((15 + t, D)) * 4.0 - 2.0
        y = np.sum((X - 0.2 * t) ** 2, axis=1)
        # keep both models on the same data (rng consumed once above)
        for gp in (gp_a, gp_b):
            gp.fit_warm(X, y)
        xa, va = gp_a.optimize_ei(lb, ub, float(np.min(y)))
        xb, vb = gp_b.optimize_ei(lb, ub, float(np.min(y)))
        np.testing.assert_array_equal(xa, xb)
        assert va == vb


def test_suggest_batch_bitidentical_with_cache():
    """suggest_batch's fantasy loop (update -> suggest -> truncate) must
    stay bit-identical with the cache on, at the Optimizer level."""
    D = 3
    rng = np.random.default_rng(13)
    X0 = rng.random((12, D)) * 4.0 - 2.0

    def run(cache):
        # Same library-global RNG stream for both runs (hyperopt restarts
        # draw from it); otherwise the result depends on earlier tests.
        seed_rng(5)
        opt = Optimizer(n_dim=D, seed=5, screen_cache=cache)
        for x in X0:
            opt.tell_one(x, float(np.sum(x ** 2)))
        b1 = opt.suggest_batch(4, bounds=np.array([[-2.0, 2.0]] * D))
        x1 = opt.suggest(bounds=np.array([[-2.0, 2.0]] * D))
        return np.asarray(b1), np.asarray(x1)

    b_off, x_off = run(False)
    b_on, x_on = run(True)
    np.testing.assert_array_equal(b_off, b_on)
    np.testing.assert_array_equal(x_off, x_on)


def test_isotropic_rbf_allclose():
    """Iso-RBF goes through the BLAS kernel path; appended rows may
    differ by ~1 ulp from a fresh build — allclose, not equality."""
    D = 4
    rng = np.random.default_rng(5)
    X = rng.random((80, D)) * 4.0 - 2.0   # N>64 to engage the BLAS path
    y = np.sum(X ** 2, axis=1)
    gps = []
    for _ in range(2):
        gp = GP(n_dim=D, kernel="rbf", ard_mode="isotropic")
        gp.fit(X, y, n_restarts=1)
        gps.append(gp)
    gps[0].set_screen_cache(True)
    out_a, out_b = _loop_suggestions(gps[0], gps[1], rng, D, n_steps=5)
    _assert_pairs_equal(out_a, out_b, exact=False)


def test_nondeterministic_sampler_falls_back():
    """uniform sampler is RNG-driven: the cache must decline and the two
    GPs must stay in RNG lockstep (identical results)."""
    D = 3
    gp_a, gp_b, _ = _make_pair(D=D, N=15, seed=6)
    lb, ub = np.full(D, -2.0), np.full(D, 2.0)
    for _ in range(3):
        xa, va = gp_a.optimize_ei(lb, ub, 0.0, sampler="uniform")
        xb, vb = gp_b.optimize_ei(lb, ub, 0.0, sampler="uniform")
        np.testing.assert_array_equal(xa, xb)
        assert va == vb


def test_flag_toggle_and_property():
    gp = GP(n_dim=2)
    assert gp.screen_cache_enabled is False
    gp.set_screen_cache(True)
    assert gp.screen_cache_enabled is True
    gp.set_screen_cache(False)
    assert gp.screen_cache_enabled is False


def test_optimizer_flag_loop_bitidentical():
    """Optimizer(screen_cache=True) must reproduce the default optimizer
    trajectory exactly (default config incl. periodic refits and the
    ei_ts strategy)."""
    D = 3
    bounds = np.array([[-2.0, 2.0]] * D)

    def run(flag):
        rng = np.random.default_rng(7)
        seed_rng(9)                   # same global RNG stream for both runs
        opt = Optimizer(n_dim=D, seed=9, screen_cache=flag)
        for x in rng.random((10, D)) * 4.0 - 2.0:
            opt.tell_one(x, float(np.sum(x ** 2)))
        xs = []
        for _ in range(12):
            x = opt.suggest(bounds=bounds)
            xs.append(x.copy())
            opt.tell_one(x, float(np.sum(x ** 2)))
        return np.array(xs)

    np.testing.assert_array_equal(run(False), run(True))


def test_optimizer_flag_composes_with_two_stage():
    D = 3
    bounds = np.array([[-2.0, 2.0]] * D)

    def run(cache):
        rng = np.random.default_rng(8)
        seed_rng(11)                  # same global RNG stream for both runs
        opt = Optimizer(n_dim=D, seed=11, two_stage_screen=True,
                        screen_cache=cache)
        for x in rng.random((10, D)) * 4.0 - 2.0:
            opt.tell_one(x, float(np.sum(x ** 2)))
        xs = []
        for _ in range(8):
            x = opt.suggest(bounds=bounds)
            xs.append(x.copy())
            opt.tell_one(x, float(np.sum(x ** 2)))
        return np.array(xs)

    np.testing.assert_array_equal(run(False), run(True))
