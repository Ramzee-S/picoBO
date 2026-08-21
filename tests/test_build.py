"""Build and integration tests for picoBO.

Tests that the C library loads, all operations work end-to-end,
and results are numerically correct. Run with: pytest tests/test_build.py -v
"""
import numpy as np
import pytest

# ─── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def rng():
    return np.random.default_rng(42)

@pytest.fixture
def sphere_data_small(rng):
    """N=30, D=2 sphere function data."""
    X = rng.random((30, 2))
    y = np.sum((X - 0.5) ** 2, axis=1)
    return X, y

@pytest.fixture
def sphere_data_medium(rng):
    """N=100, D=5 sphere function data."""
    X = rng.random((100, 5))
    y = np.sum((X - 0.5) ** 2, axis=1)
    return X, y


# ═══════════════════════════════════════════════════════════════════════
# 1. Library loading
# ═══════════════════════════════════════════════════════════════════════

class TestLibraryLoad:
    """Verify the C shared library loads and basic ctypes bindings work."""

    def test_import_picobo(self):
        from picobo import (GP, Optimizer, OptimizerV2, minimize,  # noqa: F401
                            PicoBOSurrogate, __version__)  # noqa: F401
        # Version-agnostic: must match pyproject.toml when available (repo
        # checkout), and always look like a version string — a hard-coded
        # literal here broke on every release bump.
        import re
        from pathlib import Path
        assert re.fullmatch(r"\d+(\.\d+)+", __version__)
        pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
        if pyproject.is_file():
            m = re.search(r'^version *= *"([^"]+)"', pyproject.read_text(),
                          re.MULTILINE)
            assert m and m.group(1) == __version__

    def test_create_destroy(self):
        from picobo import GP
        gp = GP(n_dim=3, kernel="matern52", noise=1e-6)
        assert gp.n_theta > 0
        del gp  # should not segfault

    def test_version_string(self):
        from picobo._lib import _lib
        from picobo import __version__
        v = _lib.gp_version()
        assert v is not None
        # The C-side PICOBO_VERSION must track the Python package version;
        # they drifted historically (C stuck at "0.1.0"). Keep them in sync.
        assert v.decode() == __version__, (
            f"gp_version()={v.decode()!r} != __version__={__version__!r}; "
            "bump PICOBO_VERSION in src/picobo_internal.h on release."
        )

    def test_all_kernels_load(self):
        from picobo import GP
        for k in ["rbf", "matern32", "matern52"]:
            gp = GP(n_dim=2, kernel=k, noise=1e-6)
            assert gp.n_theta > 0

    def test_all_ard_modes(self):
        from picobo import GP
        for mode in ["isotropic", "full"]:
            gp = GP(n_dim=5, kernel="matern52", noise=1e-6, ard_mode=mode)
            assert gp.ard_mode == mode


# ═══════════════════════════════════════════════════════════════════════
# 2. GP Fitting
# ═══════════════════════════════════════════════════════════════════════

class TestGPFitting:
    """Core GP fit/predict correctness."""

    def test_fit_returns_lml(self, sphere_data_small):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        lml = gp.fit(X, y, n_restarts=1)
        assert np.isfinite(lml)

    def test_predict_shape(self, sphere_data_small, rng):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=1)
        X_test = rng.random((50, 2))
        mu, std = gp.predict(X_test)
        assert mu.shape == (50,)
        assert std.shape == (50,)
        assert np.all(std >= 0)

    def test_predict_training_points(self, sphere_data_small):
        """Predictions at training points should be close to y."""
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=2)
        mu, std = gp.predict(X)
        np.testing.assert_allclose(mu, y, atol=0.05)

    def test_predict_quality_r2(self, sphere_data_medium, rng):
        """R² on held-out data should be > 0.99 for sphere."""
        from picobo import GP
        X, y = sphere_data_medium
        gp = GP(n_dim=5, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=2)
        X_test = rng.random((200, 5))
        y_test = np.sum((X_test - 0.5) ** 2, axis=1)
        mu, _ = gp.predict(X_test)
        ss_res = np.sum((y_test - mu) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        r2 = 1 - ss_res / ss_tot
        assert r2 > 0.99, f"R² = {r2:.4f}, expected > 0.99"

    def test_fit_warm(self, sphere_data_small):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=2)
        theta_before = gp.get_theta().copy()
        lml = gp.fit_warm(X, y)
        assert np.isfinite(lml)
        # Warm fit from good theta should stay close
        theta_after = gp.get_theta()
        assert np.allclose(theta_before, theta_after, atol=0.5)

    def test_predict_mean_only(self, sphere_data_small, rng):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=1)
        X_test = rng.random((10, 2))
        mu_only = gp.predict_mean(X_test)
        mu_full, _ = gp.predict(X_test)
        # predict_mean and predict are separate C paths, so they are not bit
        # identical: FMA contraction differs by build (opt level, -march,
        # compiler), giving ~1e-7 relative disagreement under a -O0 sanitizer
        # build vs the -O3 -march=native release. Assert a realistic, portable
        # agreement rather than a tolerance that only holds for one build.
        np.testing.assert_allclose(mu_only, mu_full, rtol=1e-6, atol=1e-9)

    @pytest.mark.parametrize("kernel", ["rbf", "matern32", "matern52"])
    def test_all_kernels_fit(self, sphere_data_small, kernel):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel=kernel, noise=1e-6)
        lml = gp.fit(X, y, n_restarts=1)
        assert np.isfinite(lml)
        mu, std = gp.predict(X[:5])
        assert np.all(np.isfinite(mu))


# ═══════════════════════════════════════════════════════════════════════
# 3. Incremental updates
# ═══════════════════════════════════════════════════════════════════════

class TestIncrementalUpdate:
    """Rank-1 Cholesky update correctness."""

    def test_update_single_point(self, sphere_data_small, rng):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=2)
        n_before = gp.n_train
        x_new = rng.random(2)
        y_new = float(np.sum((x_new - 0.5) ** 2))
        gp.update(x_new, y_new)
        assert gp.n_train == n_before + 1

    def test_update_predictions_consistent(self, sphere_data_small, rng):
        """After update, prediction at new point should be close to y_new."""
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=2)
        x_new = rng.random(2)
        y_new = float(np.sum((x_new - 0.5) ** 2))
        gp.update(x_new, y_new)
        mu, std = gp.predict(x_new.reshape(1, -1))
        assert abs(mu[0] - y_new) < 0.1, f"mu={mu[0]:.4f}, y_new={y_new:.4f}"

    def test_update_batch(self, sphere_data_small, rng):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=1)
        X_new = rng.random((5, 2))
        y_new = np.sum((X_new - 0.5) ** 2, axis=1)
        gp.update_batch(X_new, y_new)
        assert gp.n_train == 35

    def test_many_sequential_updates(self, sphere_data_small, rng):
        """20 sequential updates should not crash or corrupt state."""
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=1)
        for i in range(20):
            x = rng.random(2)
            gp.update(x, float(np.sum((x - 0.5) ** 2)))
        assert gp.n_train == 50
        mu, std = gp.predict(rng.random((5, 2)))
        assert np.all(np.isfinite(mu))


# ═══════════════════════════════════════════════════════════════════════
# 4. Acquisition functions
# ═══════════════════════════════════════════════════════════════════════

class TestAcquisition:

    def test_ei_shape_and_positive(self, sphere_data_small, rng):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=1)
        X_cand = rng.random((100, 2))
        ei = gp.acquisition_ei(X_cand, float(np.min(y)))
        assert ei.shape == (100,)
        assert np.all(ei >= 0)

    def test_lcb_shape(self, sphere_data_small, rng):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=1)
        X_cand = rng.random((100, 2))
        lcb = gp.acquisition_lcb(X_cand, kappa=2.0)
        assert lcb.shape == (100,)
        assert np.all(np.isfinite(lcb))

    def test_pi_shape_and_range(self, sphere_data_small, rng):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=1)
        X_cand = rng.random((100, 2))
        pi = gp.acquisition_pi(X_cand, float(np.min(y)))
        assert pi.shape == (100,)
        assert np.all(pi >= 0)
        assert np.all(pi <= 1)


# ═══════════════════════════════════════════════════════════════════════
# 5. Diagnostics
# ═══════════════════════════════════════════════════════════════════════

class TestDiagnostics:

    def test_loo_diagnostics(self, sphere_data_small):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=2)
        diag = gp.diagnostics()
        assert "loo_r2" in diag
        assert "loo_rmse" in diag
        assert "lml" in diag
        assert diag["loo_r2"] > 0.9, f"LOO R² = {diag['loo_r2']:.4f}"

    def test_neg_lml_and_grad(self, sphere_data_small):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=1)
        theta = gp.get_theta()
        nll, grad = gp.neg_lml_grad(theta)
        assert np.isfinite(nll)
        assert grad.shape == theta.shape
        assert np.all(np.isfinite(grad))

    @pytest.mark.parametrize("kernel", ["rbf", "matern32", "matern52"])
    @pytest.mark.parametrize("D", [8, 19])
    def test_neg_lml_grad_high_d_finite_difference(self, kernel, D):
        # High-D FD check: the SIMD gradient contraction processes 4
        # dimensions per lane plus a scalar tail, so D=8 (full lanes) and
        # D=19 (lanes + tail) exercise both; the sklearn validation suite
        # only checks gradients at D=3 (tail only).
        import warnings
        from picobo import GP
        rng = np.random.default_rng(7)
        X = rng.random((40, D))
        y = np.sin(3.0 * X[:, 0]) + 0.5 * X[:, -1] ** 2
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp = GP(n_dim=D, kernel=kernel, noise=1e-4)
        gp.fit(X, y, n_restarts=1)
        # Check away from the fitted optimum (there the gradient is ~0 and
        # the FD quotient is pure roundoff noise); the shift makes every
        # component O(1).
        theta = gp.get_theta()
        theta += 0.3 * (-1.0) ** np.arange(len(theta))
        _, grad = gp.neg_lml_grad(theta)
        # Central differences through a Cholesky carry ~1e-6 absolute noise
        # (LML is O(100)); a structural gradient bug (wrong bucket fold,
        # missing symmetry factor) shows up as O(1) relative error, far
        # above these tolerances.
        eps = 1e-4
        for i in range(len(theta)):
            tp, tm = theta.copy(), theta.copy()
            tp[i] += eps
            tm[i] -= eps
            fd = (gp.neg_lml(tp) - gp.neg_lml(tm)) / (2 * eps)
            err = abs(grad[i] - fd)
            assert err < 1e-5 or err / max(abs(grad[i]), abs(fd)) < 1e-3, \
                f"theta[{i}]: analytic {grad[i]:.6g} vs FD {fd:.6g}"


# ═══════════════════════════════════════════════════════════════════════
# 6. Optimizer (ask/tell BO driver)
# ═══════════════════════════════════════════════════════════════════════

class TestOptimizer:

    def test_tell_and_suggest(self, rng):
        from picobo import Optimizer
        opt = Optimizer(n_dim=2, kernel="matern32",
                        refit_strategy="periodic", refit_interval=5, n_restarts=1)
        X = rng.random((20, 2))
        y = np.sum((X - 0.5) ** 2, axis=1)
        opt.tell(X, y)
        x_next = opt.suggest(f_best=float(np.min(y)))
        assert np.asarray(x_next).shape == (2,)
        assert np.all((x_next >= 0) & (x_next <= 1))

    def test_tell_one_incremental(self, rng):
        from picobo import Optimizer
        opt = Optimizer(n_dim=2, kernel="matern32",
                        refit_strategy="periodic", refit_interval=3, n_restarts=1)
        X = rng.random((10, 2))
        y = np.sum((X - 0.5) ** 2, axis=1)
        opt.tell(X, y)
        for _ in range(10):
            x = rng.random(2)
            opt.tell_one(x, float(np.sum((x - 0.5) ** 2)))
        assert opt.n_train == 20

    @pytest.mark.parametrize("strategy", ["full", "warm", "periodic", "none"])
    def test_all_refit_strategies(self, rng, strategy):
        from picobo import Optimizer
        opt = Optimizer(n_dim=2, kernel="matern32",
                        refit_strategy=strategy, refit_interval=3, n_restarts=1)
        X = rng.random((15, 2))
        y = np.sum((X - 0.5) ** 2, axis=1)
        opt.tell(X, y)
        for _ in range(6):
            x = rng.random(2)
            opt.tell_one(x, float(np.sum((x - 0.5) ** 2)))
        x_next = opt.suggest(f_best=float(np.min(y)))
        assert np.all(np.isfinite(x_next))

    def test_bo_loop_finds_minimum(self, rng):
        """Full ask/tell BO loop on sphere d=2 should approach the optimum."""
        from picobo import Optimizer
        np.random.seed(0)  # determinism for the optimizer's internal sampling
        opt = Optimizer(n_dim=2, kernel="matern32",
                        refit_strategy="periodic", refit_interval=5, n_restarts=2)
        X = rng.random((10, 2))
        y = np.sum((X - 0.5) ** 2, axis=1)
        opt.tell(X, y)
        best = float(np.min(y))
        for _ in range(30):
            x = opt.suggest(f_best=best)
            y_next = float(np.sum((np.asarray(x) - 0.5) ** 2))
            opt.tell_one(x, y_next)
            best = min(best, y_next)
        assert best < 0.05, f"best={best:.6f}, expected < 0.05"


# ═══════════════════════════════════════════════════════════════════════
# 7. OptimizerV2 / minimize / COBO adapter
# ═══════════════════════════════════════════════════════════════════════

class TestPicoBOExtras:

    def test_optimizer_v2_suggest(self, rng):
        from picobo import OptimizerV2
        surr = OptimizerV2(n_dim=2, kernel="matern52", noise=1e-6,
                            refit_strategy="periodic", refit_interval=5, n_restarts=1)
        X = rng.random((15, 2))
        y = np.sum((X - 0.5) ** 2, axis=1)
        surr.tell(X, y)
        x_next = surr.suggest(f_best=float(np.min(y)))
        assert x_next.shape == (2,)
        assert np.all((x_next >= 0) & (x_next <= 1))

    def test_minimize_sphere(self):
        from picobo import minimize
        result = minimize(
            lambda x: float(np.sum((np.asarray(x) - 0.5) ** 2)),
            d=2, budget=30, seed=42)
        assert result["best_y"] < 0.05, f"best_y={result['best_y']:.6f}"

    def test_v2_suggest_batch_is_diverse_on_wide_range(self, rng):
        """Regression (Issue01): suggest_batch must return DISTINCT points on
        an objective with a large output range. Without target standardization
        EI collapses to ~0 and the batch degenerated to q identical points."""
        from picobo import OptimizerV2

        def rosenbrock(x):
            x = np.asarray(x)
            return float((1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2)

        bounds = np.array([[-2.0, 2.0], [-2.0, 2.0]])
        U = rng.random((8, 2))
        X = bounds[:, 0] + U * (bounds[:, 1] - bounds[:, 0])
        y = np.array([rosenbrock(x) for x in X])  # spans ~[0, few thousand]

        opt = OptimizerV2(n_dim=2, kernel="matern52")  # y_standardize on by default
        opt.tell(X, y)
        batch = np.array(opt.suggest_batch(4, f_best=float(y.min()), bounds=bounds))

        assert batch.shape == (4, 2)
        # Not all identical, and no two points coincide.
        assert not np.allclose(batch, batch[0]), "batch collapsed to identical points"
        from scipy.spatial.distance import pdist
        assert pdist(batch).min() > 1e-6, "batch contains duplicate points"

    def test_v2_predict_returns_raw_units(self, rng):
        """With y_standardize on, predict() must report in original units."""
        from picobo import OptimizerV2
        X = rng.random((20, 2))
        y = 1000.0 * np.sum((X - 0.5) ** 2, axis=1) + 500.0  # shifted/scaled
        opt = OptimizerV2(n_dim=2, kernel="matern52")
        opt.tell(X, y)
        mu, std = opt.predict(X)
        # Predictions should land in the objective's range, not standardized ~[-2,2].
        assert mu.max() > 100.0 and mu.min() > 0.0
        assert np.all(std >= 0)

    def test_cobo_adapter_interface(self, rng):
        from picobo import PicoBOSurrogate
        surr = PicoBOSurrogate(kernel="matern52")
        X = rng.random((20, 3))
        y = np.sum((X - 0.5) ** 2, axis=1)
        surr.fit(X, y)
        mu, std = surr.predict(X[:5])
        assert mu.shape == (5,)
        assert std.shape == (5,)


# ═══════════════════════════════════════════════════════════════════════
# 8. ARD modes and priors
# ═══════════════════════════════════════════════════════════════════════

class TestARDAndPriors:

    def test_isotropic_fewer_params(self):
        from picobo import GP
        gp_full = GP(n_dim=10, kernel="matern52", noise=1e-6, ard_mode="full")
        gp_iso = GP(n_dim=10, kernel="matern52", noise=1e-6, ard_mode="isotropic")
        assert gp_iso.n_theta < gp_full.n_theta

    def test_dsp_prior(self, sphere_data_small):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.set_dsp_prior(sigma=1.0)
        lml = gp.fit(X, y, n_restarts=1)
        assert np.isfinite(lml)

    def test_gaussian_prior(self, sphere_data_small):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        n = gp.n_theta
        gp.set_prior(np.zeros(n), np.ones(n))
        lml = gp.fit(X, y, n_restarts=1)
        assert np.isfinite(lml)
        gp.clear_prior()

    def test_theta_bounds(self, sphere_data_small):
        from picobo import GP
        X, y = sphere_data_small
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        n = gp.n_theta
        lo = np.full(n, -2.0)
        hi = np.full(n, 2.0)
        gp.set_theta_bounds(lo, hi)
        gp.fit(X, y, n_restarts=1)
        theta = gp.get_theta()
        assert np.all(theta >= lo - 0.1) and np.all(theta <= hi + 0.1)


# ═══════════════════════════════════════════════════════════════════════
# 9. Edge cases and robustness
# ═══════════════════════════════════════════════════════════════════════

class TestRobustness:

    def test_constant_y(self):
        """GP should handle constant target without crash."""
        from picobo import GP
        X = np.random.rand(20, 2)
        y = np.ones(20) * 3.0
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=1)
        mu, std = gp.predict(X[:5])
        np.testing.assert_allclose(mu, 3.0, atol=0.1)

    def test_single_dimension(self):
        from picobo import GP
        X = np.random.rand(30, 1)
        y = np.sin(5 * X.ravel())
        gp = GP(n_dim=1, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=1)
        mu, std = gp.predict(X[:5])
        assert np.all(np.isfinite(mu))

    def test_large_dimension(self):
        from picobo import GP
        D = 20
        X = np.random.rand(50, D)
        y = np.sum((X - 0.5) ** 2, axis=1)
        gp = GP(n_dim=D, kernel="matern52", noise=1e-6)
        gp.fit(X, y, n_restarts=1)
        mu, std = gp.predict(X[:5])
        assert np.all(np.isfinite(mu))

    def test_near_duplicate_points(self):
        """Near-duplicate inputs should not crash (jitter handles it)."""
        from picobo import GP
        X = np.vstack([np.random.rand(20, 2), np.random.rand(20, 2) * 1e-10])
        y = np.sum((X - 0.5) ** 2, axis=1)
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        lml = gp.fit(X, y, n_restarts=1)
        # Should not crash; LML may be bad but should be finite
        assert np.isfinite(lml)


# ═══════════════════════════════════════════════════════════════════════
# 11. ctypes-boundary input validation
# ═══════════════════════════════════════════════════════════════════════

class TestBoundaryValidation:
    """The C layer takes N from X.shape[0] and reads y as a bare pointer, so
    the Python wrapper must reject shape mismatches (out-of-bounds reads) and
    non-finite entries (silent NaN predictions) BEFORE crossing into C.
    """

    def test_fit_rejects_short_y(self):
        from picobo import GP
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        X = np.random.rand(20, 2)
        y = np.random.rand(15)              # too short -> would read past end
        with pytest.raises(ValueError, match="y has length"):
            gp.fit(X, y, n_restarts=1)

    def test_fit_rejects_long_y(self):
        from picobo import GP
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        X = np.random.rand(20, 2)
        y = np.random.rand(25)
        with pytest.raises(ValueError, match="y has length"):
            gp.fit(X, y, n_restarts=1)

    def test_fit_rejects_wrong_n_dim(self):
        from picobo import GP
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        X = np.random.rand(20, 3)           # 3 cols, model is 2-D
        y = np.random.rand(20)
        with pytest.raises(ValueError, match="expected n_dim"):
            gp.fit(X, y, n_restarts=1)

    def test_fit_rejects_nan_in_y(self):
        from picobo import GP
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        X = np.random.rand(20, 2)
        y = np.sum((X - 0.5) ** 2, axis=1)
        y[3] = np.nan
        with pytest.raises(ValueError, match="non-finite"):
            gp.fit(X, y, n_restarts=1)

    def test_fit_rejects_inf_in_X(self):
        from picobo import GP
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        X = np.random.rand(20, 2)
        X[2, 1] = np.inf
        y = np.random.rand(20)
        with pytest.raises(ValueError, match="non-finite"):
            gp.fit(X, y, n_restarts=1)

    def test_fit_accepts_column_vector_y(self):
        """A (N, 1) target column is ravelled, not rejected."""
        from picobo import GP
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        X = np.random.rand(20, 2)
        y = np.sum((X - 0.5) ** 2, axis=1).reshape(-1, 1)
        lml = gp.fit(X, y, n_restarts=1)
        assert np.isfinite(lml)

    def test_fit_warm_rejects_short_y(self):
        from picobo import GP
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        X = np.random.rand(20, 2)
        y = np.sum((X - 0.5) ** 2, axis=1)
        gp.fit(X, y, n_restarts=1)
        with pytest.raises(ValueError, match="y has length"):
            gp.fit_warm(X, y[:15])

    def test_update_batch_rejects_mismatched_lengths(self):
        from picobo import GP
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        X = np.random.rand(20, 2)
        y = np.sum((X - 0.5) ** 2, axis=1)
        gp.fit(X, y, n_restarts=1)
        X_new = np.random.rand(5, 2)
        y_new = np.random.rand(3)           # mismatched
        with pytest.raises(ValueError, match="y has length"):
            gp.update_batch(X_new, y_new)

    def test_update_rejects_wrong_dim_point(self):
        from picobo import GP
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        X = np.random.rand(20, 2)
        y = np.sum((X - 0.5) ** 2, axis=1)
        gp.fit(X, y, n_restarts=1)
        with pytest.raises(ValueError, match="expected n_dim"):
            gp.update(np.random.rand(3), 0.5)

    def test_update_rejects_nan_target(self):
        from picobo import GP
        gp = GP(n_dim=2, kernel="matern52", noise=1e-6)
        X = np.random.rand(20, 2)
        y = np.sum((X - 0.5) ** 2, axis=1)
        gp.fit(X, y, n_restarts=1)
        with pytest.raises(ValueError, match="non-finite"):
            gp.update(np.random.rand(2), np.nan)


# ═══════════════════════════════════════════════════════════════════════
# 10. Noise learning
# ═══════════════════════════════════════════════════════════════════════

class TestNoiseLearning:

    def test_learn_noise_recovers_known_noise(self, rng):
        """With learn_noise=True, GP should recover σ within 50% on
        synthetic noisy data."""
        from picobo import GP
        D, N, true_sigma = 3, 100, 0.1
        X = rng.random((N, D))
        y_clean = np.sum((X - 0.5) ** 2, axis=1)
        y = y_clean + rng.normal(0, true_sigma, N)
        gp = GP(n_dim=D, kernel="matern52", noise=0.01,
                     learn_noise=True)
        gp.fit(X, y, n_restarts=3)
        learned_sigma = np.sqrt(gp.noise_var)
        assert 0.5 * true_sigma < learned_sigma < 2.0 * true_sigma, \
            f"learned σ={learned_sigma:.4f}, expected near {true_sigma}"

    def test_learn_noise_safe_at_zero_noise(self, rng):
        """learn_noise=True on noiseless data should not crash and
        should keep noise small."""
        from picobo import GP
        D, N = 2, 50
        X = rng.random((N, D))
        y = np.sum((X - 0.5) ** 2, axis=1)
        gp = GP(n_dim=D, kernel="matern52", noise=1e-6,
                     learn_noise=True)
        lml = gp.fit(X, y, n_restarts=2)
        assert np.isfinite(lml)
        # Learned noise should stay small on noiseless data
        assert gp.noise_var < 0.01, \
            f"noise_var={gp.noise_var:.6f}, expected < 0.01"

    def test_learn_noise_n_theta_incremented(self):
        """learn_noise=True should add one to n_theta."""
        from picobo import GP
        gp_no = GP(n_dim=5, kernel="matern52", noise=1e-6)
        gp_yes = GP(n_dim=5, kernel="matern52", noise=1e-6,
                         learn_noise=True)
        assert gp_yes.n_theta == gp_no.n_theta + 1


# ═══════════════════════════════════════════════════════════════════════
# 8. Numerics / BLAS integrity
# ═══════════════════════════════════════════════════════════════════════

class TestNumericsIntegrity:
    """Guards against a buggy BLAS Cholesky corrupting the log-marginal-
    likelihood, gradient, and fit (some OpenBLAS builds are affected).
    """

    # Deterministic N=24 problem with an independently verified reference NLML.
    # N=24 is deliberate: a buggy Cholesky can return correct results for tiny
    # matrices and only go wrong at larger N. See _selftest.py.
    _GEN = np.array([0.7548776662, 0.5698402910, 0.4301597090])
    _IDX = np.arange(1, 25)[:, None]
    _X = (_IDX * _GEN[None, :]) % 1.0
    _Y = np.sum((_X - 0.5) ** 2, axis=1) + 0.1 * np.cos(3.0 * _X[:, 0])
    _THETA = np.array([np.log(0.4), np.log(1.0)])
    _REF_NLML = 4.441910015096

    def _fit(self):
        from picobo import GP
        gp = GP(n_dim=3, kernel="matern52", noise=1e-3, ard_mode="isotropic")
        gp.fit(self._X, self._Y, n_restarts=0)
        return gp

    def test_nlml_matches_reference(self):
        """LML value must match the reference (catches broken dpotrf/dpotrs)."""
        gp = self._fit()
        nlml = gp.neg_lml(self._THETA)
        assert abs(nlml - self._REF_NLML) < 1e-3, (
            f"NLML={nlml:.6f} != reference {self._REF_NLML:.6f}. "
            "Likely a buggy BLAS Cholesky; try a different OpenBLAS build."
        )

    def test_analytic_gradient_matches_finite_difference(self):
        """Analytic LML gradient must agree with finite differences."""
        gp = self._fit()
        _, grad = gp.neg_lml_grad(self._THETA)
        eps = 1e-6
        fd = np.array([
            (gp.neg_lml(self._THETA + eps * e)
             - gp.neg_lml(self._THETA - eps * e)) / (2 * eps)
            for e in np.eye(len(self._THETA))
        ])
        assert np.allclose(grad, fd, atol=1e-4), \
            f"analytic {grad} vs finite-diff {fd}"

    def test_verify_numerics_passes(self):
        """The import-time self-check helper must pass on this build."""
        from picobo import verify_numerics
        verify_numerics(force=True)  # raises RuntimeError on a broken BLAS
