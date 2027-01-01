"""Fitted-state consistency regression tests.

Before these guards, three classes of silent inconsistency were possible:

1. **Stale decomposition:** ``set_theta``/``set_noise``/``set_noise_vector``/
   ``set_learn_noise``/``set_ard_mode`` on a fitted model changed the
   parameters WITHOUT rebuilding the cached Cholesky decomposition, so
   ``predict`` silently combined new parameters with a factorization built
   under the old ones. Now the model raises until ``recompute()`` or a
   (re)fit.
2. **Silent recompute failure:** ``gp_recompute`` returned ``void``, so a
   failed rebuild left the model marked unfitted with no Python-visible
   signal. Now it reports status and the standard loud-and-sticky
   numerical-failure policy applies.
3. **Silent native resource failure:** ``gp_set_learn_noise`` could fail
   to allocate and silently no-op while Python recorded the flag change,
   and ``gp_acquisition_ei``/``lcb``/``pi`` filled their outputs with
   zeros on allocation failure (a plausible-looking acquisition surface).
   Both now raise ``MemoryError``.

Run with: pytest tests/test_state_consistency.py -v
"""
import numpy as np
import pytest

import picobo.engine as engine
from picobo.engine import GP


@pytest.fixture
def rng():
    return np.random.default_rng(42)


def make_fitted(rng, D=3, N=25, **kw):
    X = rng.random((N, D))
    y = np.sum((X - 0.5) ** 2, axis=1)
    gp = GP(D, **kw)
    gp.fit(X, y, n_restarts=1)
    return gp, X, y


STALE_MSG = "stale"


# ── 1. Stale-decomposition invalidation ─────────────────────────────────

def test_set_theta_after_fit_invalidates(rng):
    gp, X, _ = make_fitted(rng)
    theta = gp.get_theta()
    gp.set_theta(theta + 0.1)
    with pytest.raises(RuntimeError, match=STALE_MSG):
        gp.predict(X[:4])
    with pytest.raises(RuntimeError, match=STALE_MSG):
        gp.acquisition_ei(X[:4], 0.0)
    gp.recompute()
    mu, sd = gp.predict(X[:4])
    assert np.all(np.isfinite(mu)) and np.all(np.isfinite(sd))


def test_set_theta_recompute_matches_control(rng):
    """set_theta + recompute must equal an identically-parameterized model."""
    gp, X, y = make_fitted(rng)
    theta = gp.get_theta() + 0.2

    gp.set_theta(theta)
    gp.recompute()

    ctl = GP(X.shape[1])
    ctl.fit(X, y, n_restarts=0)
    ctl.set_theta(theta)
    ctl.recompute()

    Xq = np.random.default_rng(7).random((10, X.shape[1]))
    mu_a, sd_a = gp.predict(Xq)
    mu_b, sd_b = ctl.predict(Xq)
    np.testing.assert_allclose(mu_a, mu_b, rtol=0, atol=1e-12)
    np.testing.assert_allclose(sd_a, sd_b, rtol=0, atol=1e-12)


@pytest.mark.parametrize("mutate", [
    lambda gp: gp.set_noise(1e-3),
    lambda gp: gp.set_learn_noise(True),
    lambda gp: gp.set_ard_mode("isotropic"),
])
def test_parameter_setters_invalidate(rng, mutate):
    gp, X, _ = make_fitted(rng)
    mutate(gp)
    with pytest.raises(RuntimeError, match=STALE_MSG):
        gp.predict(X[:4])
    gp.recompute()
    gp.predict(X[:4])   # usable again


def test_noise_vector_setters_invalidate(rng):
    gp, X, _ = make_fitted(rng)
    gp.set_noise_vector(np.full(gp.n_train, 1e-4))
    with pytest.raises(RuntimeError, match=STALE_MSG):
        gp.predict(X[:4])
    gp.recompute()
    gp.predict(X[:4])
    gp.clear_noise_vector()
    with pytest.raises(RuntimeError, match=STALE_MSG):
        gp.predict(X[:4])
    gp.recompute()
    gp.predict(X[:4])


def test_update_and_truncate_refuse_stale_model(rng):
    gp, X, _ = make_fitted(rng)
    n0 = gp.n_train
    gp.set_theta(gp.get_theta() + 0.1)
    with pytest.raises(RuntimeError, match=STALE_MSG):
        gp.update(X[0], 1.0)
    with pytest.raises(RuntimeError, match=STALE_MSG):
        gp.update_batch(X[:2], np.array([1.0, 2.0]))
    with pytest.raises(RuntimeError, match=STALE_MSG):
        gp.truncate(n0 - 1)
    gp.recompute()
    gp.update(X[0] + 0.01, 1.0)
    gp.truncate(n0)


def test_refit_clears_staleness(rng):
    gp, X, y = make_fitted(rng)
    gp.set_theta(gp.get_theta() + 0.1)
    gp.fit(X, y, n_restarts=1)   # a fresh fit supersedes the stale marker
    gp.predict(X[:4])


def test_setters_before_fit_do_not_invalidate(rng):
    """Configure-then-fit (the normal flow) must be unaffected."""
    D = 3
    gp = GP(D)
    gp.set_noise(1e-4)
    gp.set_theta(np.zeros(gp.n_theta))
    gp.set_learn_noise(True)
    gp.set_learn_noise(False)
    X = rng.random((20, D))
    y = np.sum(X, axis=1)
    gp.fit(X, y, n_restarts=1)
    gp.predict(X[:4])


def test_learn_noise_noop_does_not_invalidate(rng):
    gp, X, _ = make_fitted(rng)          # learn_noise is off
    gp.set_learn_noise(False)            # unchanged flag: no-op
    gp.predict(X[:4])


# ── 2. recompute() failure policy ───────────────────────────────────────

def test_recompute_failure_is_loud_and_sticky(rng, monkeypatch):
    gp, X, _ = make_fitted(rng)
    gp.set_noise(1e-3)
    monkeypatch.setattr(engine._c, "gp_recompute", lambda ptr: -3,
                        raising=False)
    with pytest.warns(RuntimeWarning, match="recompute"):
        gp.recompute()
    with pytest.raises(RuntimeError):
        gp.predict(X[:4])
    monkeypatch.undo()
    gp.recompute()                       # real recompute clears the state
    gp.predict(X[:4])


# ── 3. Native resource-failure reporting ────────────────────────────────

def test_set_learn_noise_alloc_failure_keeps_python_state(rng, monkeypatch):
    gp, _, _ = make_fitted(rng)
    n_theta_before = gp.n_theta
    monkeypatch.setattr(engine._c, "gp_set_learn_noise",
                        lambda ptr, flag: -2, raising=False)
    with pytest.raises(MemoryError):
        gp.set_learn_noise(True)
    assert gp._learn_noise is False          # Python flag NOT desynced
    assert gp.n_theta == n_theta_before
    monkeypatch.undo()
    gp.set_learn_noise(True)                 # real call succeeds
    assert gp._learn_noise is True
    assert gp.n_theta == n_theta_before + 1


@pytest.mark.parametrize("method,args", [
    ("acquisition_ei", (0.0,)),
    ("acquisition_lcb", (2.0,)),
    ("acquisition_pi", (0.0,)),
])
def test_acquisition_alloc_failure_raises_memoryerror(rng, monkeypatch,
                                                      method, args):
    """OOM in the native evaluators must raise, never return zeros."""
    gp, X, _ = make_fitted(rng)
    cname = "gp_" + method
    monkeypatch.setattr(engine._c, cname,
                        lambda *a, **k: -2, raising=False)
    with pytest.raises(MemoryError):
        getattr(gp, method)(X[:4], *args)


def test_batched_grad_alloc_failure_raises_memoryerror(rng, monkeypatch):
    gp, X, _ = make_fitted(rng)
    monkeypatch.setattr(engine._c, "gp_acquisition_ei_grad",
                        lambda *a, **k: -2, raising=False)
    with pytest.raises(MemoryError):
        gp.acquisition_ei_grad(X[:4], 0.0)
    monkeypatch.setattr(engine._c, "gp_posterior_grad_batch",
                        lambda *a, **k: -2, raising=False)
    with pytest.raises(MemoryError):
        gp.posterior_grad_batch(X[:4])


def test_acquisition_empty_candidates_return_empty(rng):
    """M=0 still short-circuits to empty arrays (no native call)."""
    gp, X, _ = make_fitted(rng)
    Xc = np.empty((0, X.shape[1]))
    assert gp.acquisition_ei(Xc, 0.0).shape == (0,)
    assert gp.acquisition_lcb(Xc).shape == (0,)
    assert gp.acquisition_pi(Xc, 0.0).shape == (0,)
