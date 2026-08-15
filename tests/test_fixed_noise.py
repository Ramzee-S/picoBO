"""Tests for fixed per-point observation noise (opt-in heteroscedastic input).

The stochastic-kriging / FixedNoiseGP pattern: known per-observation noise
variances added to the scalar noise on the kernel diagonal. Covers: sklearn
alpha-array equivalence, backward compatibility of the scalar path, rank-1
update / batch-update / truncate consistency, LML+LPL gradients, learn_noise
composition, input validation, and the OptimizerV2 wiring (including the
1/y_std^2 rescale under target standardization).
Run with: pytest tests/test_fixed_noise.py -v
"""
import numpy as np
import pytest

from picobo import GP, OptimizerV2


# ─── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def rng():
    return np.random.default_rng(11)


@pytest.fixture
def data(rng):
    """N=30, D=2 smooth data + per-point noise variances."""
    X = rng.random((30, 2))
    y = np.sin(5 * X[:, 0]) + 0.5 * np.cos(3 * X[:, 1])
    nv = rng.uniform(1e-4, 5e-2, 30)
    return X, y, nv


THETA = np.array([np.log(0.5), np.log(0.5), np.log(1.2)])
BASE_NOISE = 1e-6


def fit_fixed(X, y, nv=None, **kw):
    """GP at fixed hyperparameters THETA (no hyperopt)."""
    gp = GP(X.shape[1], kernel="rbf", noise=BASE_NOISE, **kw)
    gp.fit(X, y, n_restarts=0, noise_var=nv)
    gp.set_theta(THETA)
    gp.recompute()
    return gp


# ─── sklearn equivalence ───────────────────────────────────────────────

def test_matches_sklearn_alpha_array(data):
    """Posterior mean/std and LML match sklearn's per-point alpha exactly."""
    sklearn = pytest.importorskip("sklearn")
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel

    X, y, nv = data
    gp = fit_fixed(X, y, nv)

    kern = ConstantKernel(1.2, "fixed") * RBF([0.5, 0.5], "fixed")
    sk = GaussianProcessRegressor(kernel=kern, alpha=BASE_NOISE + nv,
                                  normalize_y=False, optimizer=None)
    sk.fit(X, y - y.mean())

    Xq = X + 0.013
    mu_p, sd_p = gp.predict(Xq)
    mu_s, sd_s = sk.predict(Xq, return_std=True)
    np.testing.assert_allclose(mu_p, mu_s + y.mean(), atol=1e-10)
    np.testing.assert_allclose(sd_p, sd_s, atol=1e-8)
    assert abs(-gp.neg_lml(THETA) - sk.log_marginal_likelihood()) < 1e-9


# ─── Backward compatibility ────────────────────────────────────────────

def test_zero_vector_equals_scalar_path(data):
    """An all-zero vector reproduces the scalar-only model exactly."""
    X, y, _ = data
    gp_scalar = fit_fixed(X, y)
    gp_zero = fit_fixed(X, y, np.zeros(len(y)))
    Xq = X + 0.013
    np.testing.assert_allclose(gp_zero.predict(Xq)[0],
                               gp_scalar.predict(Xq)[0], atol=1e-12)
    np.testing.assert_allclose(gp_zero.predict(Xq)[1],
                               gp_scalar.predict(Xq)[1], atol=1e-12)


def test_clear_restores_scalar_path(data):
    X, y, nv = data
    gp = fit_fixed(X, y, nv)
    gp.clear_noise_vector()
    gp.recompute()
    gp_scalar = fit_fixed(X, y)
    Xq = X + 0.013
    np.testing.assert_allclose(gp.predict(Xq)[0],
                               gp_scalar.predict(Xq)[0], atol=1e-12)
    assert gp.get_noise_vector() is None


def test_vector_roundtrip(data):
    X, y, nv = data
    gp = fit_fixed(X, y, nv)
    np.testing.assert_allclose(gp.get_noise_vector(), nv, atol=0)


# ─── Incremental update / batch / truncate consistency ─────────────────

def test_update_noisy_matches_rebuild(data):
    """Rank-1 update with per-point noise == full C rebuild of same state."""
    X, y, nv = data
    gp = fit_fixed(X[:-1], y[:-1], nv[:-1])
    gp.update(X[-1], y[-1], noise_var=nv[-1])
    Xq = X + 0.013
    mu_inc, sd_inc = gp.predict(Xq)
    gp.recompute()          # rebuild from stored rows incl. fixed_noise
    mu_rb, sd_rb = gp.predict(Xq)
    np.testing.assert_allclose(mu_inc, mu_rb, atol=1e-9)
    np.testing.assert_allclose(sd_inc, sd_rb, atol=1e-9)


def test_update_batch_noisy_matches_rebuild(data):
    """Block Cholesky extension with per-point noise == full C rebuild."""
    X, y, nv = data
    gp = fit_fixed(X[:-4], y[:-4], nv[:-4])
    gp.update_batch(X[-4:], y[-4:], noise_var=nv[-4:])
    assert gp.n_train == len(y)
    Xq = X + 0.013
    mu_inc, sd_inc = gp.predict(Xq)
    gp.recompute()
    mu_rb, sd_rb = gp.predict(Xq)
    np.testing.assert_allclose(mu_inc, mu_rb, atol=1e-9)
    np.testing.assert_allclose(sd_inc, sd_rb, atol=1e-9)


def test_truncate_restores_prefix_state(data):
    """Fantasy updates roll back exactly with a noise vector active."""
    X, y, nv = data
    gp = fit_fixed(X, y, nv)
    Xq = X + 0.013
    mu0, sd0 = gp.predict(Xq)
    n0 = gp.n_train
    gp.update(np.array([0.3, 0.7]), 0.1)        # fantasy, no noise
    gp.update(np.array([0.6, 0.2]), -0.2, noise_var=0.5)
    assert gp.truncate(n0) == n0
    mu1, sd1 = gp.predict(Xq)
    np.testing.assert_allclose(mu0, mu1, atol=1e-10)
    np.testing.assert_allclose(sd0, sd1, atol=1e-10)
    np.testing.assert_allclose(gp.get_noise_vector(), nv, atol=0)


# ─── Gradients and objectives with a vector active ─────────────────────

@pytest.mark.parametrize("grad_fn", ["neg_lml_grad", "neg_lpl_grad"])
def test_gradients_vs_finite_differences(data, grad_fn):
    """Analytic LML and LOO-pseudo-likelihood gradients stay exact."""
    X, y, nv = data
    gp = GP(2, kernel="rbf", noise=BASE_NOISE, learn_noise=True)
    gp.fit(X, y, n_restarts=0, noise_var=nv)
    theta = np.array([np.log(0.5), np.log(0.6), np.log(1.1), 0.5 * np.log(1e-3)])
    val_fn = getattr(gp, grad_fn.replace("_grad", ""))
    _, grad = getattr(gp, grad_fn)(theta)
    eps = 1e-6
    for j in range(len(theta)):
        tp, tm = theta.copy(), theta.copy()
        tp[j] += eps
        tm[j] -= eps
        fd = (val_fn(tp) - val_fn(tm)) / (2 * eps)
        assert abs(grad[j] - fd) < 1e-4 * max(1.0, abs(fd)), \
            f"{grad_fn}[{j}]: analytic {grad[j]} vs FD {fd}"


def test_learn_noise_composes(data, rng):
    """learn_noise learns a global nugget ON TOP of the fixed variances."""
    X, y, nv = data
    gp = GP(2, kernel="rbf", noise=1e-4, learn_noise=True)
    gp.fit(X, y + 0.05 * rng.standard_normal(len(y)), n_restarts=2,
           noise_var=nv)
    assert gp.noise_var >= 0.0
    assert np.isfinite(gp.diagnostics()["loo_nlpd"])


def test_high_noise_point_is_downweighted():
    """A corrupted point with large known variance barely moves the mean."""
    X = np.linspace(0, 1, 12).reshape(-1, 1)
    y = np.sin(3 * X[:, 0])
    y_bad = y.copy()
    y_bad[6] += 3.0
    nv = np.full(12, 1e-6)
    nv[6] = 25.0
    gp_trust = GP(1, noise=1e-6)
    gp_trust.fit(X, y_bad, n_restarts=2)
    gp_down = GP(1, noise=1e-6)
    gp_down.fit(X, y_bad, n_restarts=2, noise_var=nv)
    xq = X[6].reshape(1, -1)
    err_trust = abs(gp_trust.predict(xq)[0][0] - y[6])
    err_down = abs(gp_down.predict(xq)[0][0] - y[6])
    assert err_down < 0.5 * err_trust


# ─── Input validation ──────────────────────────────────────────────────

def test_rejects_bad_vectors(data):
    X, y, nv = data
    gp = GP(2)
    with pytest.raises(ValueError):
        gp.fit(X, y, n_restarts=0, noise_var=nv[:-1])       # wrong length
    with pytest.raises(ValueError):
        gp.fit(X, y, n_restarts=0, noise_var=-np.abs(nv))   # negative
    with pytest.raises(ValueError):
        gp.set_noise_vector([np.nan, 1.0])                  # non-finite
    with pytest.raises(ValueError):
        gp.update(X[0], y[0], noise_var=-1.0)


# ─── OptimizerV2 wiring ────────────────────────────────────────────────

@pytest.fixture
def v2_data(rng):
    X = rng.random((25, 3))
    y = 10.0 + 50.0 * np.sin(5 * X[:, 0]) + X[:, 1]   # wide range: real y_std
    nv = rng.uniform(0.01, 4.0, 25)
    return X, y, nv


def test_v2_tell_rescales_by_y_std(v2_data):
    X, y, nv = v2_data
    opt = OptimizerV2(3, seed=0)
    opt.tell(X, y, noise_var=nv)
    np.testing.assert_allclose(opt._gp.get_noise_vector(),
                               nv / opt._y_std ** 2, rtol=1e-12)


def test_v2_no_standardize_passes_raw(v2_data):
    X, y, nv = v2_data
    opt = OptimizerV2(3, y_standardize=False, seed=0)
    opt.tell(X, y, noise_var=nv)
    np.testing.assert_allclose(opt._gp.get_noise_vector(), nv, rtol=0)


def test_v2_incremental_paths_stay_in_sync(v2_data, rng):
    """tell_one / tell_batch keep the GP vector aligned across refit and
    rank-1 update paths (periodic strategy exercises both)."""
    X, y, nv = v2_data
    opt = OptimizerV2(3, seed=0)
    opt.tell(X, y, noise_var=nv)
    for _ in range(5):
        xn = rng.random(3)
        opt.tell_one(xn, 10.0 + 50.0 * np.sin(5 * xn[0]) + xn[1],
                     noise_var=0.5)
    opt.tell_batch(rng.random((3, 3)), [11.0, 12.0, 13.0],
                   noise_var=[0.1, 0.2, 0.3])
    opt.tell_one(rng.random(3), 12.0)     # no noise -> zero entry appended
    assert opt._y_noise[-1] == 0.0
    assert opt._gp.n_train == 25 + 5 + 3 + 1
    np.testing.assert_allclose(opt._gp.get_noise_vector(),
                               opt._y_noise / opt._y_std ** 2, rtol=1e-12)


def test_v2_suggest_paths_run_with_noise(v2_data):
    """suggest / suggest_batch (fantasy + rollback) work with a vector."""
    X, y, nv = v2_data
    opt = OptimizerV2(3, seed=0)
    opt.tell(X, y, noise_var=nv)
    x1 = opt.suggest()
    assert x1.shape == (3,)
    batch = opt.suggest_batch(3)
    assert len(batch) == 3
    assert opt._gp.n_train == 25          # fantasies rolled back
    np.testing.assert_allclose(opt._gp.get_noise_vector(),
                               nv / opt._y_std ** 2, rtol=1e-12)


def test_v2_without_noise_unchanged(v2_data):
    """No noise_var anywhere -> no vector ever reaches the GP."""
    X, y, _ = v2_data
    opt = OptimizerV2(3, seed=0)
    opt.tell(X, y)
    opt.tell_one(np.full(3, 0.5), 12.0)
    assert opt._y_noise is None
    assert opt._gp.get_noise_vector() is None


def test_v2_noisy_then_clean_tell_clears(v2_data):
    """A fresh tell() without noise_var clears the previous vector."""
    X, y, nv = v2_data
    opt = OptimizerV2(3, seed=0)
    opt.tell(X, y, noise_var=nv)
    opt.tell(X, y)
    assert opt._y_noise is None
    assert opt._gp.get_noise_vector() is None
