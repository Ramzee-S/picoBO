"""Tests for the CV fitting additions.

Covers: exact k-fold diagnostics (block leave-one-out identity), the LOO
pseudo-likelihood objective (value consistency + analytic gradient vs finite
differences), CV-based multi-restart selection, and warm refits with escape
restarts. Run with: pytest tests/test_cv_fitting.py -v
"""
import warnings

import numpy as np
import pytest

from picobo import GP, Optimizer, OptimizerV2, fit_auto, minimize
from picobo.engine import seed_rng


# ─── Fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def rng():
    return np.random.default_rng(7)


@pytest.fixture
def data_small(rng):
    """N=30, D=3 smooth test data."""
    X = rng.random((30, 3))
    y = np.sum((X - 0.5) ** 2, axis=1) + 0.01 * rng.standard_normal(30)
    return X, y


@pytest.fixture
def data_medium(rng):
    """N=80, D=4 smooth test data."""
    X = rng.random((80, 4))
    y = np.sum(np.sin(3.0 * X) * (X - 0.4), axis=1)
    return X, y


def _fitted_gp(X, y, **kwargs):
    gp = GP(n_dim=X.shape[1], **kwargs)
    seed_rng(123)
    gp.fit(X, y, n_restarts=2)
    return gp


# ═══════════════════════════════════════════════════════════════════════
# 1. Exact k-fold diagnostics
# ═══════════════════════════════════════════════════════════════════════

class TestKFoldDiagnostics:

    def test_k_equals_n_reproduces_loo(self, data_medium):
        """|F| = 1 folds are exactly the analytic LOO formulae."""
        X, y = data_medium
        gp = _fitted_gp(X, y, kernel="matern52")
        loo = gp.diagnostics()
        kf = gp.diagnostics_kfold(k=len(y), seed=0)

        assert kf["k"] == len(y)
        assert kf["n"] == len(y)
        assert kf["rmse"] == pytest.approx(loo["loo_rmse"], rel=1e-10)
        assert kf["r2"] == pytest.approx(loo["loo_r2"], rel=1e-8)
        assert kf["nlpd"] == pytest.approx(loo["loo_nlpd"], rel=1e-8)
        # singleton folds: joint fold density == marginal density
        assert kf["nlpd_joint"] == pytest.approx(kf["nlpd"], rel=1e-10)
        assert kf["coverage95"] == pytest.approx(loo["loo_coverage95"])
        assert kf["max_error"] == pytest.approx(loo["loo_max_error"],
                                                rel=1e-10)

    def test_kfold_basic(self, data_medium):
        X, y = data_medium
        gp = _fitted_gp(X, y, kernel="matern52")
        kf = gp.diagnostics_kfold(k=5, seed=1)

        assert kf["k"] == 5
        assert kf["n"] == len(y)
        for key in ("rmse", "r2", "nlpd", "nlpd_joint", "coverage95",
                    "max_error"):
            assert np.isfinite(kf[key])
        assert kf["rmse"] > 0.0
        assert 0.0 <= kf["coverage95"] <= 1.0
        # k-fold holds out more than LOO, so it should not be wildly better
        loo = gp.diagnostics()
        assert kf["rmse"] >= 0.5 * loo["loo_rmse"]

    def test_kfold_deterministic_and_seed_sensitive(self, data_medium):
        X, y = data_medium
        gp = _fitted_gp(X, y, kernel="rbf")
        a = gp.diagnostics_kfold(k=5, seed=42)
        b = gp.diagnostics_kfold(k=5, seed=42)
        c = gp.diagnostics_kfold(k=5, seed=43)
        assert a == b
        assert a["nlpd"] != c["nlpd"]  # different fold partition

    def test_kfold_does_not_disturb_global_rng(self, data_small):
        """The fold shuffle must not consume the library RNG stream."""
        X, y = data_small
        gp1 = _fitted_gp(X, y, kernel="matern52")
        t1 = gp1.get_theta().copy()
        gp2 = GP(n_dim=X.shape[1], kernel="matern52")
        seed_rng(123)
        gp2.fit(X[:20], y[:20], n_restarts=1)
        gp2.diagnostics_kfold(k=4, seed=5)
        seed_rng(123)
        gp2.fit(X, y, n_restarts=2)
        np.testing.assert_allclose(gp2.get_theta(), t1)


# ═══════════════════════════════════════════════════════════════════════
# 2. LOO pseudo-likelihood: value and analytic gradient
# ═══════════════════════════════════════════════════════════════════════

class TestPseudoLikelihood:

    def test_value_matches_loo_nlpd(self, data_medium):
        """Without priors, neg LPL == N * mean LOO NLPD at the same theta."""
        X, y = data_medium
        gp = _fitted_gp(X, y, kernel="matern52")
        gp.clear_prior()
        loo = gp.diagnostics()  # uses current theta/noise
        nlpl = gp.neg_lpl(gp.get_theta())
        # rel 1e-6: the diagnostics path factorizes with a 1e-10 jitter
        # (compute_K_inv) while the LPL path starts jitter-free.
        assert nlpl == pytest.approx(len(y) * loo["loo_nlpd"], rel=1e-6)

    @pytest.mark.parametrize("kernel", ["rbf", "matern32", "matern52"])
    @pytest.mark.parametrize("ard_mode", ["isotropic", "full"])
    def test_gradient_finite_difference(self, data_small, kernel, ard_mode):
        X, y = data_small
        gp = _fitted_gp(X, y, kernel=kernel, ard_mode=ard_mode)
        gp.clear_prior()
        theta0 = gp.get_theta() + 0.05  # move off the optimum so grads are nonzero

        val, grad = gp.neg_lpl_grad(theta0)
        assert np.isfinite(val)
        assert np.all(np.isfinite(grad))

        h = 1e-5
        fd = np.empty_like(grad)
        for j in range(len(theta0)):
            tp, tm = theta0.copy(), theta0.copy()
            tp[j] += h
            tm[j] -= h
            fd[j] = (gp.neg_lpl(tp) - gp.neg_lpl(tm)) / (2 * h)

        # atol 5e-5: near-zero components are BLAS-kernel sensitive (CI
        # runners pick different OpenBLAS paths, e.g. AVX2 vs AVX-512),
        # while rtol keeps the large components tight.
        np.testing.assert_allclose(grad, fd, rtol=5e-4, atol=5e-5)

    def test_gradient_finite_difference_learn_noise(self, data_small):
        """The joint-noise theta layout (noise last, sv shifted) is exercised."""
        X, y = data_small
        gp = GP(n_dim=X.shape[1], kernel="matern52", learn_noise=True)
        seed_rng(123)
        gp.fit(X, y, n_restarts=1)
        theta0 = gp.get_theta() + 0.05

        val, grad = gp.neg_lpl_grad(theta0)
        assert np.isfinite(val)

        h = 1e-5
        fd = np.empty_like(grad)
        for j in range(len(theta0)):
            tp, tm = theta0.copy(), theta0.copy()
            tp[j] += h
            tm[j] -= h
            fd[j] = (gp.neg_lpl(tp) - gp.neg_lpl(tm)) / (2 * h)

        # atol 5e-5: near-zero components are BLAS-kernel sensitive (CI
        # runners pick different OpenBLAS paths, e.g. AVX2 vs AVX-512),
        # while rtol keeps the large components tight.
        np.testing.assert_allclose(grad, fd, rtol=5e-4, atol=5e-5)

    def test_fit_with_loo_objective(self, data_medium):
        X, y = data_medium
        gp = GP(n_dim=X.shape[1], kernel="matern52")
        gp.set_fit_objective("loo")
        seed_rng(123)
        gp.fit(X, y, n_restarts=2)

        mu, sd = gp.predict(X[:10])
        assert np.all(np.isfinite(mu))
        assert np.all(sd >= 0.0)
        # The LOO fit should score at least as well on its own criterion as
        # a default LML fit does (same restarts, same seed).
        loo_score = gp.diagnostics()["loo_nlpd"]
        gp_ml = _fitted_gp(X, y, kernel="matern52")
        assert loo_score <= gp_ml.diagnostics()["loo_nlpd"] + 1e-6

    def test_loo_objective_deterministic(self, data_small):
        X, y = data_small
        thetas = []
        for _ in range(2):
            gp = GP(n_dim=X.shape[1], kernel="rbf")
            gp.set_fit_objective("loo")
            seed_rng(99)
            gp.fit(X, y, n_restarts=2)
            thetas.append(gp.get_theta().copy())
        np.testing.assert_array_equal(thetas[0], thetas[1])


# ─── Independent reference for the LOO pseudo-likelihood ──────────────
# test_value_matches_loo_nlpd compares neg_lpl against gp_loo_diagnostics,
# but both use the same closed-form A_ii identity, so a shared mistake would
# pass. These tests instead compare against literal leave-one-out
# conditioning (N separate (N-1)x(N-1) solves) with a NumPy kernel that is
# first anchored to the engine's own predictions.

_GROUPS = [[0, 1], [2]]
_KERNELS = ["rbf", "matern32", "matern52"]
_ARD_MODES = ["isotropic", "grouped", "full"]


def _ref_kernel(X1, X2, theta, kernel, ard_mode, learn_noise):
    """NumPy kernel matching picoBO's theta layout (log ls..., log sv[, log sn])."""
    D = X1.shape[1]
    sv = np.exp(theta[len(theta) - 1 - int(learn_noise)])
    if ard_mode == "isotropic":
        ls = np.full(D, np.exp(theta[0]))
    elif ard_mode == "full":
        ls = np.exp(theta[:D])
    else:
        ls = np.empty(D)
        for g, dims in enumerate(_GROUPS):
            ls[dims] = np.exp(theta[g])
    diff = (X1[:, None, :] - X2[None, :, :]) / ls
    r2 = np.sum(diff * diff, axis=-1)
    r = np.sqrt(r2)
    if kernel == "rbf":
        return sv * np.exp(-0.5 * r2)
    if kernel == "matern32":
        return sv * (1.0 + np.sqrt(3.0) * r) * np.exp(-np.sqrt(3.0) * r)
    return sv * (1.0 + np.sqrt(5.0) * r + (5.0 / 3.0) * r2) * np.exp(-np.sqrt(5.0) * r)


def _make_gp(kernel, ard_mode, learn_noise=False, noise=1e-4):
    gp = GP(n_dim=3, kernel=kernel,
            ard_mode="full" if ard_mode == "grouped" else ard_mode,
            noise=noise, learn_noise=learn_noise)
    gp.set_normalize(False)   # reference kernel works on raw X
    if ard_mode == "grouped":
        gp.set_ard_mode("grouped", groups=_GROUPS)
    return gp


def _bruteforce_neg_lpl(X, y, theta, kernel, ard_mode, learn_noise, noise_diag):
    """sum_i -log N(y_i | mu_{-i}, var_{-i}) by explicit leave-one-out.

    Fixed-mean GP: y is centered once by the full-data mean, matching the
    engine (the closed-form identity does not re-center per fold).
    """
    N = len(y)
    K = _ref_kernel(X, X, theta, kernel, ard_mode, learn_noise)
    yc = y - y.mean()
    total = 0.0
    for i in range(N):
        m = np.arange(N) != i
        Kmm = K[np.ix_(m, m)] + np.diag(noise_diag[m])
        k = K[m, i]
        mu = k @ np.linalg.solve(Kmm, yc[m])
        var = K[i, i] - k @ np.linalg.solve(Kmm, k) + noise_diag[i]
        total += 0.5 * np.log(2.0 * np.pi * var) + 0.5 * (yc[i] - mu) ** 2 / var
    return total


def _fd_grad(fn, theta, h=1e-5):
    fd = np.empty_like(theta)
    for j in range(len(theta)):
        tp, tm = theta.copy(), theta.copy()
        tp[j] += h
        tm[j] -= h
        fd[j] = (fn(tp) - fn(tm)) / (2.0 * h)
    return fd


class TestPseudoLikelihoodReference:

    @pytest.mark.parametrize("kernel", _KERNELS)
    @pytest.mark.parametrize("ard_mode", _ARD_MODES)
    def test_reference_kernel_matches_engine(self, data_small, kernel, ard_mode):
        """Anchor: the NumPy kernel reproduces the engine's posterior exactly."""
        X, y = data_small
        gp = _make_gp(kernel, ard_mode)
        seed_rng(123)
        gp.fit(X, y, n_restarts=1)
        theta = gp.get_theta()

        Ky = _ref_kernel(X, X, theta, kernel, ard_mode, False) \
            + gp.noise_var * np.eye(len(y))
        Xt = np.random.default_rng(1).random((6, 3))
        ks = _ref_kernel(Xt, X, theta, kernel, ard_mode, False)
        mu_ref = ks @ np.linalg.solve(Ky, y - y.mean()) + y.mean()
        var_ref = np.exp(theta[-1]) - np.sum(ks * np.linalg.solve(Ky, ks.T).T, axis=1)

        mu, sd = gp.predict(Xt)
        np.testing.assert_allclose(mu, mu_ref, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(sd, np.sqrt(var_ref), rtol=1e-8, atol=1e-10)

    @pytest.mark.parametrize("kernel", _KERNELS)
    @pytest.mark.parametrize("ard_mode", _ARD_MODES)
    @pytest.mark.parametrize("noise_kind", ["scalar", "learned", "fixed_vector"])
    def test_value_matches_bruteforce_loo(self, data_small, kernel, ard_mode,
                                          noise_kind):
        X, y = data_small
        N = len(y)
        learn_noise = noise_kind == "learned"
        gp = _make_gp(kernel, ard_mode, learn_noise=learn_noise)
        fixed = (np.random.default_rng(3).uniform(1e-4, 1e-3, N)
                 if noise_kind == "fixed_vector" else None)
        seed_rng(123)
        gp.fit(X, y, n_restarts=1, noise_var=fixed)
        gp.clear_prior()
        theta = gp.get_theta() + 0.1   # off the optimum

        if learn_noise:
            noise_diag = np.full(N, np.exp(2.0 * theta[-1]))
        else:
            noise_diag = np.full(N, 1e-4) + (fixed if fixed is not None else 0.0)
        ref = _bruteforce_neg_lpl(X, y, theta, kernel, ard_mode,
                                  learn_noise, noise_diag)
        if learn_noise:
            # The noise hyperprior is always on under learn_noise (pseudo_lik.c).
            ref += 0.5 * (2.0 * theta[-1] + 6.0) ** 2 / 2.25

        assert gp.neg_lpl(theta) == pytest.approx(ref, rel=1e-9)

    @pytest.mark.parametrize("kernel", _KERNELS)
    def test_gradient_finite_difference_grouped(self, data_small, kernel):
        """Grouped ARD is not covered by test_gradient_finite_difference."""
        X, y = data_small
        gp = _make_gp(kernel, "grouped")
        seed_rng(123)
        gp.fit(X, y, n_restarts=1)
        gp.clear_prior()
        theta0 = gp.get_theta() + 0.05
        assert len(theta0) == len(_GROUPS) + 1

        _, grad = gp.neg_lpl_grad(theta0)
        np.testing.assert_allclose(grad, _fd_grad(gp.neg_lpl, theta0),
                                   rtol=5e-4, atol=5e-5)

    @pytest.mark.parametrize("learn_noise", [False, True])
    def test_gradient_finite_difference_with_prior(self, data_small, learn_noise):
        """FD tests above clear the prior; check value+gradient with it on."""
        X, y = data_small
        gp = _make_gp("matern52", "full", learn_noise=learn_noise)
        seed_rng(123)
        gp.fit(X, y, n_restarts=1)
        n_theta = gp.n_theta
        n_kern = n_theta - int(learn_noise)
        prior_mean = np.linspace(-1.0, 0.5, n_theta)
        prior_var = np.linspace(0.5, 2.0, n_theta)
        theta0 = gp.get_theta() + 0.05

        gp.clear_prior()
        base = gp.neg_lpl(theta0)
        gp.set_prior(prior_mean, prior_var)
        with_prior = gp.neg_lpl(theta0)
        # The Gaussian prior covers kernel params only; noise has its own.
        diff = theta0[:n_kern] - prior_mean[:n_kern]
        assert with_prior - base == pytest.approx(
            0.5 * np.sum(diff * diff / prior_var[:n_kern]), rel=1e-9)

        _, grad = gp.neg_lpl_grad(theta0)
        np.testing.assert_allclose(grad, _fd_grad(gp.neg_lpl, theta0),
                                   rtol=5e-4, atol=5e-5)


# ═══════════════════════════════════════════════════════════════════════
# 3. CV-based multi-restart selection
# ═══════════════════════════════════════════════════════════════════════

class TestRestartSelection:

    def test_select_by_loo_runs(self, data_medium):
        X, y = data_medium
        gp = GP(n_dim=X.shape[1], kernel="matern52")
        gp.set_restart_selection("loo")
        seed_rng(123)
        lml = gp.fit(X, y, n_restarts=3)
        assert np.isfinite(lml)
        mu, sd = gp.predict(X[:5])
        assert np.all(np.isfinite(mu))
        assert np.all(np.isfinite(gp.diagnostics()["loo_nlpd"]))

    def test_select_by_loo_deterministic(self, data_small):
        X, y = data_small
        thetas = []
        for _ in range(2):
            gp = GP(n_dim=X.shape[1], kernel="matern52")
            gp.set_restart_selection("loo")
            seed_rng(7)
            gp.fit(X, y, n_restarts=3)
            thetas.append(gp.get_theta().copy())
        np.testing.assert_array_equal(thetas[0], thetas[1])


# ═══════════════════════════════════════════════════════════════════════
# 4. Warm refits with escape restarts
# ═══════════════════════════════════════════════════════════════════════

class TestWarmRestarts:

    def test_fit_warm_restarts(self, data_medium):
        X, y = data_medium
        gp = _fitted_gp(X[:60], y[:60], kernel="matern52")
        nlml_ref = -gp.fit_warm(X, y)                      # pure warm
        gp2 = _fitted_gp(X[:60], y[:60], kernel="matern52")
        seed_rng(5)
        nlml_esc = -gp2.fit_warm(X, y, n_restarts=3)       # warm + escapes
        assert np.isfinite(nlml_ref) and np.isfinite(nlml_esc)
        # Extra restarts can only improve (or match) the warm-start optimum
        assert nlml_esc <= nlml_ref + 1e-6

    def test_optimizer_passthrough(self, rng):
        """New Optimizer knobs work end-to-end in a short BO run."""
        opt = Optimizer(n_dim=2, ard_mode="isotropic",
                        fit_objective="loo", select_by="loo",
                        warm_restarts=2, refit_interval=3, seed=0)
        X0 = rng.random((6, 2))
        y0 = np.sum((X0 - 0.5) ** 2, axis=1)
        opt.tell(X0, y0)
        for _ in range(4):
            x = opt.suggest()
            assert np.all(np.isfinite(x))
            assert np.all(x >= -1e-12) and np.all(x <= 1 + 1e-12)
            opt.tell_one(x, float(np.sum((x - 0.5) ** 2)))

    def test_c_policy_warm_restarts(self, data_medium):
        """set_warm_restarts drives the C-level 'periodic' refit policy."""
        X, y = data_medium
        gp = GP(n_dim=X.shape[1], kernel="matern52")
        seed_rng(3)
        gp.fit(X[:40], y[:40], n_restarts=1)
        gp.set_refit_strategy("periodic", 3)
        gp.set_warm_restarts(2)
        for i in range(40, 52):
            lml = gp.update(X[i], y[i])
        assert np.isfinite(lml)
        mu, sd = gp.predict(X[:5])
        assert np.all(np.isfinite(mu)) and np.all(sd >= 0.0)

    def test_optimizer_v2_passthrough(self, rng):
        opt = OptimizerV2(n_dim=2, ard_mode="isotropic",
                          fit_objective="loo", select_by="loo",
                          warm_restarts=2, refit_interval=3, seed=0)
        X0 = rng.random((6, 2))
        y0 = np.sum((X0 - 0.5) ** 2, axis=1)
        opt.tell(X0, y0)
        for _ in range(3):
            x = opt.suggest()
            assert np.all(np.isfinite(x))
            opt.tell_one(x, float(np.sum((x - 0.5) ** 2)))

    def test_minimize_passthrough(self):
        res = minimize(lambda x: float(np.sum((x - 0.5) ** 2)),
                       d=2, budget=12, seed=1,
                       fit_objective="loo", select_by="loo",
                       warm_restarts=2)
        assert np.isfinite(res["best_y"])
        assert len(res["y"]) == 12
        assert res["best_y"] <= min(res["y"][:5])  # BO not worse than init


# ═══════════════════════════════════════════════════════════════════════
# 5. Hyperprior (MAP) passthrough on the v3 Optimizer / minimize
# ═══════════════════════════════════════════════════════════════════════

class TestPriorPassthrough:

    def test_theta_prior_dsp_is_active(self, rng):
        """theta_prior='dsp' must change the fitting objective (MAP)."""
        opt = Optimizer(n_dim=3, theta_prior="dsp", dsp_sigma=0.5, seed=0)
        X0 = rng.random((10, 3))
        y0 = np.sum((X0 - 0.5) ** 2, axis=1)
        opt.tell(X0, y0)
        theta = opt._gp.get_theta()
        with_prior = opt._gp.neg_lml(theta)
        opt.clear_prior()
        without_prior = opt._gp.neg_lml(theta)
        # The prior contributes a nonnegative quadratic penalty; at a theta
        # away from the prior mean the two objectives must differ.
        assert with_prior > without_prior

    def test_prior_composes_with_loo_objective(self, rng):
        """MAP-regularized LOO: prior terms enter the LPL objective too."""
        opt = Optimizer(n_dim=3, fit_objective="loo", theta_prior="dsp",
                        dsp_sigma=0.5, seed=0)
        X0 = rng.random((10, 3))
        y0 = np.sum((X0 - 0.5) ** 2, axis=1)
        opt.tell(X0, y0)
        theta = opt._gp.get_theta()
        with_prior = opt._gp.neg_lpl(theta)
        opt.clear_prior()
        without_prior = opt._gp.neg_lpl(theta)
        assert with_prior > without_prior
        x = opt.suggest()
        assert np.all(np.isfinite(x))

    def test_set_theta_prior_custom(self, rng):
        opt = Optimizer(n_dim=2, seed=0)
        n_theta = 2 + 1 + 1  # 2 lengthscales + signal var + learned noise
        opt.set_theta_prior(np.zeros(n_theta), np.full(n_theta, 0.25))
        X0 = rng.random((8, 2))
        y0 = np.sum((X0 - 0.5) ** 2, axis=1)
        opt.tell(X0, y0)
        assert np.all(np.isfinite(opt.suggest()))

    def test_invalid_theta_prior_raises(self):
        with pytest.raises(ValueError, match="theta_prior"):
            Optimizer(n_dim=2, theta_prior="bogus")

    def test_minimize_prior_passthrough(self):
        res = minimize(lambda x: float(np.sum((x - 0.5) ** 2)),
                       d=2, budget=12, seed=1,
                       theta_prior="dsp", dsp_sigma=0.7)
        assert np.isfinite(res["best_y"])
        assert len(res["y"]) == 12


# ═══════════════════════════════════════════════════════════════════════
# 6. Adaptive refit strategy
# ═══════════════════════════════════════════════════════════════════════

class TestAdaptiveRefit:

    def test_c_policy_triggers_on_degradation(self, data_medium):
        """Hair-trigger thresholds + shifted targets must force a refit."""
        X, y = data_medium
        gp = GP(n_dim=X.shape[1], kernel="matern52")
        seed_rng(3)
        gp.fit(X[:40], y[:40], n_restarts=1)
        gp.set_refit_strategy("adaptive", 1000)   # ceiling never reached
        gp.set_adaptive_thresholds(1e-4, 1e-4)
        t0 = gp.get_theta().copy()
        # Feed points from a *shifted* objective so the surrogate degrades
        for i in range(40, 60):
            gp.update(X[i], 5.0 * y[i] + 3.0)
        assert not np.allclose(gp.get_theta(), t0)

    def test_c_policy_quiet_when_stable(self, data_medium):
        """Huge thresholds + huge ceiling: theta must stay bitwise fixed."""
        X, y = data_medium
        gp = GP(n_dim=X.shape[1], kernel="matern52")
        seed_rng(3)
        gp.fit(X[:40], y[:40], n_restarts=1)
        gp.set_refit_strategy("adaptive", 1000)
        gp.set_adaptive_thresholds(1e9, 1e9)
        t0 = gp.get_theta().copy()
        # stay under max_incremental (20): that pre-existing drift guard
        # forces a refit regardless of strategy
        for i in range(40, 55):
            gp.update(X[i], y[i])
        np.testing.assert_array_equal(gp.get_theta(), t0)
        mu, sd = gp.predict(X[:5])
        assert np.all(np.isfinite(mu)) and np.all(sd >= 0.0)

    def test_c_policy_ceiling_fallback(self, data_medium):
        """With inert thresholds, the refit_interval ceiling still refits."""
        X, y = data_medium
        gp = GP(n_dim=X.shape[1], kernel="matern52")
        seed_rng(3)
        gp.fit(X[:40], y[:40], n_restarts=1)
        gp.set_refit_strategy("adaptive", 5)
        gp.set_adaptive_thresholds(1e9, 1e9)
        for i in range(40, 60):
            lml = gp.update(X[i], 5.0 * y[i] + 3.0)
        assert np.isfinite(lml)

    def test_v3_adaptive_smoke(self, rng):
        opt = Optimizer(n_dim=2, refit_strategy="adaptive",
                        refit_interval=6, adaptive_nlpd_delta=0.1, seed=0)
        X0 = rng.random((6, 2))
        y0 = np.sum((X0 - 0.5) ** 2, axis=1)
        opt.tell(X0, y0)
        for _ in range(5):
            x = opt.suggest()
            assert np.all(np.isfinite(x))
            opt.tell_one(x, float(np.sum((x - 0.5) ** 2)))
        opt.tell_batch(rng.random((3, 2)),
                       rng.random(3))
        assert np.all(np.isfinite(opt.suggest()))

    def test_v2_adaptive_smoke(self, rng):
        opt = OptimizerV2(n_dim=2, refit_strategy="adaptive",
                          refit_interval=6, seed=0)
        X0 = rng.random((6, 2))
        y0 = np.sum((X0 - 0.5) ** 2, axis=1)
        opt.tell(X0, y0)
        for _ in range(4):
            x = opt.suggest()
            assert np.all(np.isfinite(x))
            opt.tell_one(x, float(np.sum((x - 0.5) ** 2)))


# ═══════════════════════════════════════════════════════════════════════
# 7. Cross-model selection (fit_auto)
# ═══════════════════════════════════════════════════════════════════════

class TestFitAuto:

    def test_basic(self, data_medium):
        X, y = data_medium
        gp, report = fit_auto(X, y, seed=5)
        assert len(report) == 6  # 3 kernels x 2 ard modes
        scores = [e["score"] for e in report]
        assert scores == sorted(scores)
        assert np.isfinite(scores[0])
        # The returned GP is the winner, fitted and usable
        assert gp.diagnostics()["loo_nlpd"] == pytest.approx(
            report[0]["score"], abs=1e-10)
        mu, sd = gp.predict(X[:5])
        assert np.all(np.isfinite(mu)) and np.all(sd >= 0.0)

    def test_deterministic(self, data_small):
        X, y = data_small
        _, r1 = fit_auto(X, y, seed=11)
        _, r2 = fit_auto(X, y, seed=11)
        assert [(e["kernel"], e["ard_mode"], e["score"]) for e in r1] \
            == [(e["kernel"], e["ard_mode"], e["score"]) for e in r2]

    @pytest.mark.parametrize("criterion", ["kfold", "lml"])
    def test_other_criteria(self, data_small, criterion):
        X, y = data_small
        gp, report = fit_auto(X, y, criterion=criterion, k=4,
                              kernels=("rbf", "matern52"),
                              ard_modes=("isotropic",), seed=2)
        assert len(report) == 2
        assert np.isfinite(report[0]["score"])
        assert np.all(np.isfinite(gp.predict(X[:3])[0]))

    def test_bad_args(self, data_small):
        X, y = data_small
        with pytest.raises(ValueError, match="criterion"):
            fit_auto(X, y, criterion="bogus")
        with pytest.raises(ValueError, match="grouped"):
            fit_auto(X, y, ard_modes=("grouped",))


# ═══════════════════════════════════════════════════════════════════════
# 8. Dimension limits
# ═══════════════════════════════════════════════════════════════════════

class TestDimensionLimits:

    def test_hard_limit(self):
        with pytest.raises(ValueError, match=r"\[1, 50\]"):
            GP(n_dim=51)
        with pytest.raises(ValueError):
            GP(n_dim=0)

    def test_max_dim_creates_with_warning(self):
        with pytest.warns(UserWarning, match="quality degrades"):
            gp = GP(n_dim=50)
        assert gp.n_theta > 0

    def test_warning_threshold(self):
        with pytest.warns(UserWarning, match="quality degrades"):
            GP(n_dim=20)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            GP(n_dim=19)  # must not warn

    def test_optimizer_inherits_limit(self):
        with pytest.raises(ValueError):
            Optimizer(n_dim=60)
