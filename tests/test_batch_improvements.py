"""Regression tests for the batch-acquisition improvements:
truncate rollback (Fix 4), tunable liar (Fix 1), Thompson batch (Fix 3),
analytical EI gradient (Fix 6).
"""
import numpy as np
import pytest

from picobo import GP, OptimizerV2

BOUNDS = np.array([[-2.0, 2.0], [-2.0, 2.0]])


def _rosen(x):
    x = np.asarray(x)
    return float((1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2)


def _init(n=8, seed=0):
    rng = np.random.default_rng(seed)
    X = BOUNDS[:, 0] + rng.random((n, 2)) * (BOUNDS[:, 1] - BOUNDS[:, 0])
    y = np.array([_rosen(x) for x in X])
    return X, y


# ── Fix 4: truncate rollback is exact ────────────────────────────────
def test_truncate_rollback_exact():
    rng = np.random.default_rng(0)
    N, D = 24, 3
    X = rng.random((N, D)); y = np.sin(X.sum(1))
    gp = GP(D, kernel="matern52", noise=1e-6, learn_noise=False)
    gp.fit(X, y, n_restarts=1)
    Xt = rng.random((25, D))
    m0, s0 = gp.predict(Xt)
    for _ in range(5):
        gp.update(rng.random(D), 0.0)
    assert gp.n_train == N + 5
    gp.truncate(N)
    assert gp.n_train == N
    m1, s1 = gp.predict(Xt)
    assert np.max(np.abs(m0 - m1)) < 1e-9
    assert np.max(np.abs(s0 - s1)) < 1e-9


# ── Fix 1: liar options run; batch stays diverse; state restored ─────
@pytest.mark.parametrize("liar", ["kb", "pessimistic", "cl"])
def test_batch_liar_diverse_and_restored(liar):
    X, y = _init()
    opt = OptimizerV2(n_dim=2, kernel="matern52", batch_liar=liar)
    opt.tell(X, y)
    batch = np.array(opt.suggest_batch(4, f_best=float(y.min()), bounds=BOUNDS))
    assert batch.shape == (4, 2)
    assert not np.allclose(batch, batch[0])          # diverse
    assert opt.n_train == len(X)                      # fantasies rolled back
    # every point within bounds
    assert np.all(batch >= BOUNDS[:, 0] - 1e-9) and np.all(batch <= BOUNDS[:, 1] + 1e-9)


# ── Fix 3: Thompson-sampling batch ───────────────────────────────────
def test_thompson_batch():
    X, y = _init()
    opt = OptimizerV2(n_dim=2, kernel="matern52")
    opt.tell(X, y)
    batch = np.array(opt.suggest_batch(4, bounds=BOUNDS, strategy="ts"))
    assert batch.shape == (4, 2)
    assert len({tuple(np.round(b, 9)) for b in batch}) == 4   # distinct
    assert opt.n_train == len(X)                              # no fantasy


def test_thompson_batch_deterministic():
    """TS is reproducible given the GP state (seed derived from n_train, or
    passed explicitly) — no dependence on global RNG state."""
    X, y = _init()
    opt = OptimizerV2(n_dim=2, kernel="matern52")
    opt.tell(X, y)
    b1 = np.array(opt.suggest_batch(4, bounds=BOUNDS, strategy="ts"))
    b2 = np.array(opt.suggest_batch(4, bounds=BOUNDS, strategy="ts"))
    np.testing.assert_array_equal(b1, b2)                     # same state -> same batch
    b3 = np.array(opt.suggest_batch(4, bounds=BOUNDS, strategy="ts", seed=123))
    b4 = np.array(opt.suggest_batch(4, bounds=BOUNDS, strategy="ts", seed=123))
    np.testing.assert_array_equal(b3, b4)


# ── Fix 6: analytical EI gradient matches finite differences ─────────
@pytest.mark.parametrize("kernel", ["rbf", "matern32", "matern52"])
def test_ei_gradient_matches_fd(kernel):
    rng = np.random.default_rng(2)
    N, D = 20, 3
    X = rng.random((N, D)); y = np.cos(3 * X[:, 0]) + X[:, 1] ** 2
    gp = GP(D, kernel=kernel, noise=1e-4, ard_mode="full", learn_noise=True)
    gp.fit(X, y, n_restarts=2)
    fb = float(y.min())
    h = 1e-6
    for _ in range(10):
        x = rng.random(D)
        _, g = gp.ei_value_grad(x, fb)
        gfd = np.empty(D)
        for j in range(D):
            xp = x.copy(); xp[j] += h
            xm = x.copy(); xm[j] -= h
            gfd[j] = (gp.ei_value_grad(xp, fb)[0] - gp.ei_value_grad(xm, fb)[0]) / (2 * h)
        # combined abs+rel tolerance: near-zero components are dominated by the
        # finite-difference floor (~1e-7), large components by relative error.
        assert np.allclose(g, gfd, rtol=1e-3, atol=1e-5)
