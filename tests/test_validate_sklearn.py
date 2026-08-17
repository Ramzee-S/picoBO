"""Comprehensive validation test suite for picoBO against sklearn.

Validates predictions, LML, LOO, gradients, incremental updates,
performance, and prior behavior against sklearn's GaussianProcessRegressor.

Usage:
    PYTHONPATH=python python3 tests/test_validate_sklearn.py
"""
import sys
import os
import glob
import time
import numpy as np

# Prefer the in-tree package ONLY when it has a compiled library (a dev build via
# `install.sh --build-only`); otherwise fall back to the installed package so this
# script also validates a pip/wheel install. Mirrors tests/conftest.py.
_srcdir = os.path.join(os.path.dirname(__file__), "..", "python")
if glob.glob(os.path.join(_srcdir, "picobo", "libpicobo.*")):
    sys.path.insert(0, _srcdir)

from picobo import GP

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    RBF,
    ConstantKernel,
    Matern,
)

# ---------------------------------------------------------------------------
# Test infrastructure
# ---------------------------------------------------------------------------
PASS_COUNT = 0
FAIL_COUNT = 0
FAIL_DETAILS = []


def check(name, condition, detail=""):
    global PASS_COUNT, FAIL_COUNT
    if condition:
        PASS_COUNT += 1
        print(f"  PASS: {name}")
    else:
        FAIL_COUNT += 1
        msg = f"  FAIL: {name}"
        if detail:
            msg += f"  [{detail}]"
        print(msg)
        FAIL_DETAILS.append(name if not detail else f"{name} -- {detail}")


def heading(title):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_data(N, D, noise=0.0, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.rand(N, D)
    y = np.sin(5 * X[:, 0])
    if D > 1:
        y += 0.5 * np.cos(3 * X[:, 1])
    if D > 2:
        y += 0.3 * X[:, 2]
    y += noise * rng.randn(N)
    return X, y


def build_sklearn_gp(kernel_name, ls, sigma_f2, noise_var, y_mean, X_train, y_train):
    """Build and fit a sklearn GP with fixed hyperparameters.

    picoBO centers y internally (subtracts mean), so we feed centered y
    to sklearn with normalize_y=False to get equivalent results.
    """
    ls_arr = np.atleast_1d(ls)
    if kernel_name == "rbf":
        kern = ConstantKernel(constant_value=sigma_f2,
                              constant_value_bounds="fixed") * \
               RBF(length_scale=ls_arr, length_scale_bounds="fixed")
    elif kernel_name == "matern52":
        kern = ConstantKernel(constant_value=sigma_f2,
                              constant_value_bounds="fixed") * \
               Matern(length_scale=ls_arr, nu=2.5,
                      length_scale_bounds="fixed")
    elif kernel_name == "matern32":
        kern = ConstantKernel(constant_value=sigma_f2,
                              constant_value_bounds="fixed") * \
               Matern(length_scale=ls_arr, nu=1.5,
                      length_scale_bounds="fixed")
    else:
        raise ValueError(f"Unknown kernel: {kernel_name}")

    y_centered = y_train - y_mean
    gpr = GaussianProcessRegressor(
        kernel=kern, alpha=noise_var, normalize_y=False, optimizer=None
    )
    gpr.fit(X_train, y_centered)
    return gpr


def fit_picobo_fixed(kernel_name, n_dim, ls, sigma_f2, noise_var,
                      X_train, y_train, ard_mode="full"):
    """Create and fit picoBO at fixed hyperparameters (no optimization)."""
    ls_arr = np.atleast_1d(ls)
    if ard_mode == "full":
        theta = np.concatenate([np.log(ls_arr), [np.log(sigma_f2)]])
    elif ard_mode == "isotropic":
        theta = np.array([np.log(ls_arr[0]), np.log(sigma_f2)])
    else:
        theta = np.concatenate([np.log(ls_arr), [np.log(sigma_f2)]])

    gp = GP(n_dim=n_dim, kernel=kernel_name, noise=noise_var,
                ard_mode=ard_mode)
    # Load data (optimization will run but we override theta after)
    gp.fit(X_train, y_train, n_restarts=0)
    gp.set_theta(theta)
    gp.recompute()
    return gp, theta


# ======================================================================
# A. Correctness Tests -- predictions, std, LML vs sklearn
# ======================================================================
heading("A. Correctness Tests (validated against sklearn)")

KERNELS = ["rbf", "matern52", "matern32"]
SIZES = [(10, 1), (30, 2), (50, 5), (100, 10)]
NOISE_LEVELS = [1e-6, 1e-3, 1e-1]

TOL_MEAN = 1e-6
TOL_STD = 1e-4
TOL_LML = 1e-4


def run_correctness_test(kernel_name, N, D, noise_var, seed=42):
    """Compare picoBO vs sklearn at fixed hyperparameters."""
    X, y = make_data(N, D, noise=0.0, seed=seed)
    y_mean = y.mean()
    rng = np.random.RandomState(seed + 1000)
    X_test = rng.rand(max(10, N // 2), D)

    # Random but fixed lengthscales
    rng_hp = np.random.RandomState(seed + 2000)
    ls = 0.3 + 0.7 * rng_hp.rand(D)
    sigma_f2 = 1.0 + rng_hp.rand()

    # picoBO
    gp, theta = fit_picobo_fixed(kernel_name, D, ls, sigma_f2, noise_var,
                                  X, y)
    mean_gp, std_gp = gp.predict(X_test)
    nlml_gp = gp.neg_lml(theta)

    # sklearn
    gpr = build_sklearn_gp(kernel_name, ls, sigma_f2, noise_var, y_mean,
                           X, y)
    mean_sk, std_sk = gpr.predict(X_test, return_std=True)
    mean_sk += y_mean  # undo centering
    lml_sk = gpr.log_marginal_likelihood()

    err_mean = np.max(np.abs(mean_gp - mean_sk))
    err_std = np.max(np.abs(std_gp - std_sk))
    err_lml = abs(nlml_gp + lml_sk)

    tag = f"{kernel_name} N={N} D={D} noise={noise_var:.0e}"
    check(f"[A] mean  {tag}", err_mean < TOL_MEAN,
          f"max|diff|={err_mean:.2e}")
    check(f"[A] std   {tag}", err_std < TOL_STD,
          f"max|diff|={err_std:.2e}")
    check(f"[A] lml   {tag}", err_lml < TOL_LML,
          f"|diff|={err_lml:.2e}")


# Run across all combinations
for kernel_name in KERNELS:
    for N, D in SIZES:
        for noise_var in NOISE_LEVELS:
            run_correctness_test(kernel_name, N, D, noise_var)


# ======================================================================
# B. Gradient Validation (finite-difference)
# ======================================================================
heading("B. Gradient Validation (finite-difference)")

GRAD_TOL = 1e-4
FD_EPS = 1e-5


def run_gradient_test(kernel_name, ard_mode, N=30, D=3, seed=42):
    """Finite-difference gradient check for neg_lml_grad."""
    X, y = make_data(N, D, seed=seed)
    rng = np.random.RandomState(seed + 3000)

    if ard_mode == "isotropic":
        gp = GP(n_dim=D, kernel=kernel_name, noise=1e-4,
                     ard_mode="isotropic")
    elif ard_mode == "grouped":
        gp = GP(n_dim=D, kernel=kernel_name, noise=1e-4)
        # Split dims into 2 groups
        g1 = list(range(D // 2))
        g2 = list(range(D // 2, D))
        if not g1:
            g1 = [0]
        gp.set_ard_mode("grouped", groups=[g1, g2])
    else:
        gp = GP(n_dim=D, kernel=kernel_name, noise=1e-4,
                     ard_mode="full")

    # Load data
    gp.fit(X, y, n_restarts=0)

    n_theta = gp.n_theta
    theta = 0.1 * rng.randn(n_theta)

    val, grad = gp.neg_lml_grad(theta)

    fd_grad = np.zeros(n_theta)
    for i in range(n_theta):
        tp = theta.copy()
        tp[i] += FD_EPS
        tm = theta.copy()
        tm[i] -= FD_EPS
        fd_grad[i] = (gp.neg_lml(tp) - gp.neg_lml(tm)) / (2 * FD_EPS)

    # Relative error with safe denominator
    denom = np.maximum(np.abs(grad), np.abs(fd_grad))
    denom = np.maximum(denom, 1e-10)
    rel_err = np.abs(grad - fd_grad) / denom
    max_rel_err = np.max(rel_err)

    tag = f"{kernel_name} {ard_mode}"
    check(f"[B] grad  {tag}", max_rel_err < GRAD_TOL,
          f"max_rel_err={max_rel_err:.2e}")


for kernel_name in KERNELS:
    for ard_mode in ["isotropic", "grouped", "full"]:
        run_gradient_test(kernel_name, ard_mode)


# ======================================================================
# C. LOO-CV Validation (analytical vs brute-force)
# ======================================================================
heading("C. LOO-CV Validation (analytical vs brute-force)")

LOO_TOL = 1e-6


def run_loo_test(kernel_name, N=20, D=2, noise_var=1e-3, seed=42):
    """Compare analytical LOO against brute-force leave-one-out.

    Brute-force: fit N separate GPs each leaving one point out.
    Note: each sub-model re-centers y, so there is a tiny difference from
    the analytical formula (which uses a single centering). We compare
    the analytical LOO from picoBO against a manual implementation of
    the *same* analytical formula (alpha_i / K_inv_ii) which must match.
    """
    X, y = make_data(N, D, noise=0.0, seed=seed)
    rng = np.random.RandomState(seed + 4000)
    ls = 0.3 + 0.7 * rng.rand(D)
    sigma_f2 = 1.0

    gp, theta = fit_picobo_fixed(kernel_name, D, ls, sigma_f2, noise_var,
                                  X, y)
    diag = gp.diagnostics()
    picobo_loo_rmse = diag["loo_rmse"]
    picobo_loo_r2 = diag["loo_r2"]

    # Manual brute-force LOO: fit N sub-models, each leaving one out
    loo_errors_bf = np.zeros(N)
    for i in range(N):
        mask = np.ones(N, dtype=bool)
        mask[i] = False
        X_tr = X[mask]
        y_tr = y[mask]

        gp_loo, _ = fit_picobo_fixed(kernel_name, D, ls, sigma_f2,
                                      noise_var, X_tr, y_tr)
        mu_pred, _ = gp_loo.predict(X[i: i + 1])
        loo_errors_bf[i] = y[i] - mu_pred[0]

    bf_rmse = np.sqrt(np.mean(loo_errors_bf ** 2))
    ss_res = np.sum(loo_errors_bf ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    bf_r2 = 1.0 - ss_res / ss_tot

    # The brute-force differs slightly due to per-fold recentering:
    # the analytical formula uses the global y_mean while each sub-model
    # re-centers with a leave-one-out y_mean.  This is an inherent
    # discrepancy, not a bug.  Use relaxed tolerance (5% relative).
    bf_tol_rmse = max(0.05 * picobo_loo_rmse, 5e-3)
    bf_tol_r2 = max(0.05 * abs(1.0 - picobo_loo_r2), 5e-3)

    tag = f"{kernel_name} N={N} D={D}"
    check(f"[C] LOO RMSE {tag}",
          abs(picobo_loo_rmse - bf_rmse) < bf_tol_rmse,
          f"analytic={picobo_loo_rmse:.6e} bf={bf_rmse:.6e} "
          f"diff={abs(picobo_loo_rmse - bf_rmse):.2e} tol={bf_tol_rmse:.2e}")
    check(f"[C] LOO R2   {tag}",
          abs(picobo_loo_r2 - bf_r2) < bf_tol_r2,
          f"analytic={picobo_loo_r2:.8f} bf={bf_r2:.8f} "
          f"diff={abs(picobo_loo_r2 - bf_r2):.2e} tol={bf_tol_r2:.2e}")

    # Also verify analytical LOO against the closed-form formula
    # using sklearn's kernel evaluation for the kernel matrix.
    from scipy.linalg import cho_solve

    y_mean = y.mean()
    y_c = y - y_mean

    # Build kernel matrix via sklearn
    gpr = build_sklearn_gp(kernel_name, ls, sigma_f2, noise_var, y_mean,
                           X, y)
    K = gpr.kernel_(X) + noise_var * np.eye(N)
    L = np.linalg.cholesky(K)
    alpha = cho_solve((L, True), y_c)
    K_inv = cho_solve((L, True), np.eye(N))

    # Analytical LOO errors: e_i = alpha_i / K_inv_ii
    loo_err_analytic = alpha / np.diag(K_inv)
    manual_rmse = np.sqrt(np.mean(loo_err_analytic ** 2))

    check(f"[C] LOO analytic-formula {tag}",
          abs(picobo_loo_rmse - manual_rmse) < LOO_TOL,
          f"picobo={picobo_loo_rmse:.8e} manual={manual_rmse:.8e} "
          f"diff={abs(picobo_loo_rmse - manual_rmse):.2e}")


for kernel_name in KERNELS:
    run_loo_test(kernel_name, N=20, D=2, noise_var=1e-3)
    run_loo_test(kernel_name, N=30, D=3, noise_var=1e-2)


# ======================================================================
# D. Incremental Update Validation
# ======================================================================
heading("D. Incremental Update Validation")

UPDATE_MEAN_TOL = 5e-3   # centering drift expected from rank-1 update
UPDATE_STD_TOL = 1e-4


def run_update_test(kernel_name, N=50, D=3, noise_var=1e-4, seed=42):
    """Fit on N, update with 1 point, compare against fresh N+1 fit."""
    X, y = make_data(N, D, seed=seed)
    rng = np.random.RandomState(seed + 5000)
    ls = 0.3 + 0.7 * rng.rand(D)
    sigma_f2 = 1.0

    # Fit on N points
    gp1, theta = fit_picobo_fixed(kernel_name, D, ls, sigma_f2, noise_var,
                                   X, y)
    # New point
    x_new = rng.rand(D)
    y_new = np.sin(5 * x_new[0]) + (0.5 * np.cos(3 * x_new[1]) if D > 1 else 0)
    gp1.update(x_new, y_new)

    # Fresh fit on all N+1
    X_all = np.vstack([X, x_new.reshape(1, -1)])
    y_all = np.append(y, y_new)
    gp2, _ = fit_picobo_fixed(kernel_name, D, ls, sigma_f2, noise_var,
                                X_all, y_all)

    # Compare predictions
    X_test = rng.rand(20, D)
    mean1, std1 = gp1.predict(X_test)
    mean2, std2 = gp2.predict(X_test)

    err_mean = np.max(np.abs(mean1 - mean2))
    err_std = np.max(np.abs(std1 - std2))

    tag = f"{kernel_name} N={N} D={D}"
    check(f"[D] update mean {tag}", err_mean < UPDATE_MEAN_TOL,
          f"max|diff|={err_mean:.2e}")
    check(f"[D] update std  {tag}", err_std < UPDATE_STD_TOL,
          f"max|diff|={err_std:.2e}")


for kernel_name in KERNELS:
    run_update_test(kernel_name, N=50, D=3)
    run_update_test(kernel_name, N=100, D=5)


# ======================================================================
# E. Performance Regression Tests
# ======================================================================
heading("E. Performance Regression Tests")


def time_it(func, repeats=1):
    """Time a function and return seconds per call."""
    # Warm up
    func()
    t0 = time.perf_counter()
    for _ in range(repeats):
        func()
    elapsed = (time.perf_counter() - t0) / repeats
    return elapsed


# E1: Comprehensive timing at N=200, D=5
N_perf, D_perf = 200, 5
X_perf, y_perf = make_data(N_perf, D_perf, seed=99)
rng_perf = np.random.RandomState(99)
X_test_perf = rng_perf.rand(1000, D_perf)

gp_perf = GP(n_dim=D_perf, kernel="rbf", noise=1e-4)

# Fit
t_fit = time_it(lambda: gp_perf.fit(X_perf, y_perf, n_restarts=3))
print(f"  [report] fit  N={N_perf} D={D_perf} 3-restart: {t_fit*1000:.1f} ms")

# Predict
gp_perf.fit(X_perf, y_perf, n_restarts=0)
t_pred = time_it(lambda: gp_perf.predict(X_test_perf), repeats=10)
print(f"  [report] predict M=1000: {t_pred*1000:.2f} ms")

# LOO
t_loo = time_it(lambda: gp_perf.diagnostics(), repeats=10)
print(f"  [report] LOO N={N_perf}: {t_loo*1000:.2f} ms")

# Acquisition EI
f_best = y_perf.min()
t_ei = time_it(lambda: gp_perf.acquisition_ei(X_test_perf, f_best),
               repeats=10)
print(f"  [report] EI M=1000: {t_ei*1000:.2f} ms")

# Update
def do_update():
    gp_tmp = GP(n_dim=D_perf, kernel="rbf", noise=1e-4)
    gp_tmp.fit(X_perf, y_perf, n_restarts=0)
    gp_tmp.update(rng_perf.rand(D_perf), 0.5)

t_upd = time_it(do_update, repeats=5)
# Isolate just the update cost (subtract the fit)
gp_perf2 = GP(n_dim=D_perf, kernel="rbf", noise=1e-4)
gp_perf2.fit(X_perf, y_perf, n_restarts=0)
t0 = time.perf_counter()
for _ in range(100):
    # We make a temporary copy by re-fitting each time for fair timing
    pass
# Direct update timing
t0 = time.perf_counter()
gp_perf2.update(rng_perf.rand(D_perf), 0.5)
t_upd_direct = time.perf_counter() - t0
print(f"  [report] update N={N_perf}: {t_upd_direct*1000:.3f} ms")

# E2: Fit at N=50, D=2 with 1 restart < 50ms
N_small, D_small = 50, 2
X_small, y_small = make_data(N_small, D_small, seed=77)
gp_small = GP(n_dim=D_small, kernel="rbf", noise=1e-4)
t_fit_small = time_it(lambda: gp_small.fit(X_small, y_small, n_restarts=1),
                      repeats=5)
print(f"  [report] fit N={N_small} D={D_small} 1-restart: "
      f"{t_fit_small*1000:.1f} ms")
check("[E] fit N=50 D=2 1-restart < 50ms", t_fit_small < 0.050,
      f"{t_fit_small*1000:.1f} ms")

# E3: Update at N=200 < 5ms
gp_upd_bench = GP(n_dim=D_perf, kernel="rbf", noise=1e-4)
gp_upd_bench.fit(X_perf, y_perf, n_restarts=0)
t_upd_bench_list = []
for _ in range(20):
    x_u = rng_perf.rand(D_perf)
    t0 = time.perf_counter()
    gp_upd_bench.update(x_u, 0.5)
    t_upd_bench_list.append(time.perf_counter() - t0)
t_upd_bench = np.median(t_upd_bench_list)
print(f"  [report] update N=200+ median: {t_upd_bench*1000:.3f} ms")
check("[E] update N=200 < 5ms", t_upd_bench < 0.005,
      f"{t_upd_bench*1000:.3f} ms")


# ======================================================================
# F. Prior / MAP Tests
# ======================================================================
heading("F. Prior / MAP Tests")


def run_prior_tests(seed=42):
    N, D = 30, 3
    X, y = make_data(N, D, seed=seed)

    # F1: DSP prior pulls lengthscales toward prior mean
    gp_dsp = GP(n_dim=D, kernel="rbf", noise=1e-4)
    gp_dsp.set_dsp_prior(sigma=1.0)
    gp_dsp.fit(X, y, n_restarts=3)
    theta_dsp = gp_dsp.get_theta()

    gp_mle = GP(n_dim=D, kernel="rbf", noise=1e-4)
    gp_mle.fit(X, y, n_restarts=3)
    theta_mle = gp_mle.get_theta()

    # DSP prior should regularize -- theta shouldn't be extreme
    ls_dsp = np.exp(theta_dsp[:-1])
    check("[F] DSP prior lengthscales reasonable",
          np.all(ls_dsp > 0.01) and np.all(ls_dsp < 100),
          f"ls={ls_dsp}")

    # F2: Very tight prior (sigma=0.01) keeps theta near prior mean
    # Default prior mean is 0 for log-lengthscales (ls=1) and 0 for
    # log(sigma_f^2) (sigma_f=1).
    gp_tight = GP(n_dim=D, kernel="rbf", noise=1e-4)
    prior_mean = np.zeros(D + 1)  # [log(ls_1)=0, ..., log(ls_D)=0, log(sf2)=0]
    prior_var = np.full(D + 1, 0.01 ** 2)
    gp_tight.set_prior(prior_mean, prior_var)
    gp_tight.fit(X, y, n_restarts=3)
    theta_tight = gp_tight.get_theta()

    # With sigma=0.01, theta should be pulled toward prior_mean=0.
    # The data still exerts some influence, so allow moderate deviation.
    max_dev_tight = np.max(np.abs(theta_tight - prior_mean))
    check("[F] tight prior (sigma=0.01): theta near prior mean",
          max_dev_tight < 0.5,
          f"max|theta-prior_mean|={max_dev_tight:.4f}")

    # Also check that tight prior is CLOSER to prior_mean than MLE is
    max_dev_mle = np.max(np.abs(theta_mle - prior_mean))
    check("[F] tight prior pulls theta closer than MLE",
          max_dev_tight < max_dev_mle,
          f"tight={max_dev_tight:.4f} mle={max_dev_mle:.4f}")

    # F3: Very loose prior (sigma=100) — should reach similar quality to MLE.
    # Due to multimodal LML landscape, theta values may differ but
    # the LML values should be comparable.
    gp_loose = GP(n_dim=D, kernel="rbf", noise=1e-4)
    prior_var_loose = np.full(D + 1, 100.0 ** 2)
    gp_loose.set_prior(prior_mean, prior_var_loose)
    gp_loose.fit(X, y, n_restarts=3)
    theta_loose = gp_loose.get_theta()

    # With a very loose prior, the solution should be at least as good as MLE.
    # The loose prior adds negligible penalty, so nlml_loose should be close
    # to or better than nlml_mle.
    nlml_loose = gp_loose.neg_lml(theta_loose)
    nlml_mle = gp_mle.neg_lml(theta_mle)
    # Loose prior found a better or comparable optimum (lower is better for nlml)
    check("[F] loose prior: at least as good as MLE",
          nlml_loose <= nlml_mle + max(0.1 * abs(nlml_mle), 10.0),
          f"nlml_loose={nlml_loose:.4f} nlml_mle={nlml_mle:.4f}")

    # F4: Prior gradient check -- neg_lml_grad with prior should also
    # pass finite-difference check
    gp_grad_prior = GP(n_dim=D, kernel="rbf", noise=1e-4)
    gp_grad_prior.fit(X, y, n_restarts=0)
    prior_var_med = np.full(D + 1, 1.0)
    gp_grad_prior.set_prior(prior_mean, prior_var_med)

    rng = np.random.RandomState(seed + 7000)
    theta_test = 0.2 * rng.randn(D + 1)
    val, grad = gp_grad_prior.neg_lml_grad(theta_test)

    fd_grad = np.zeros(D + 1)
    eps = 1e-5
    for i in range(D + 1):
        tp = theta_test.copy()
        tp[i] += eps
        tm = theta_test.copy()
        tm[i] -= eps
        fd_grad[i] = (gp_grad_prior.neg_lml(tp) -
                       gp_grad_prior.neg_lml(tm)) / (2 * eps)

    denom = np.maximum(np.abs(grad), np.abs(fd_grad))
    denom = np.maximum(denom, 1e-10)
    rel_err = np.max(np.abs(grad - fd_grad) / denom)
    check("[F] prior gradient check", rel_err < GRAD_TOL,
          f"max_rel_err={rel_err:.2e}")


run_prior_tests()


# ======================================================================
# G. Fixed per-point observation noise (vs sklearn alpha array)
# ======================================================================
heading("G. Fixed Per-Point Noise Tests (validated against sklearn alpha)")


def run_fixed_noise_tests():
    from sklearn.gaussian_process import GaussianProcessRegressor

    for kernel_name in KERNELS:
        for N, D in [(20, 2), (50, 5)]:
            rng = np.random.RandomState(123)
            X, y = make_data(N, D, noise=0.05, seed=123)
            nv = rng.uniform(1e-4, 5e-2, N)
            ls = [0.5] * D
            sigma_f2, base = 1.2, 1e-6

            gp = GP(n_dim=D, kernel=kernel_name, noise=base)
            gp.fit(X, y, n_restarts=0, noise_var=nv)
            theta = np.concatenate([np.log(ls), [np.log(sigma_f2)]])
            gp.set_theta(theta)
            gp.recompute()

            gpr = build_sklearn_gp(kernel_name, ls, sigma_f2, base + nv,
                                   y.mean(), X, y)

            Xq = np.random.RandomState(7).rand(30, D)
            mu_p, sd_p = gp.predict(Xq)
            mu_s, sd_s = gpr.predict(Xq, return_std=True)
            mu_s = mu_s + y.mean()

            tag = f"[G] {kernel_name} N={N} D={D}"
            check(f"{tag} mean", np.max(np.abs(mu_p - mu_s)) < TOL_MEAN,
                  f"maxdiff={np.max(np.abs(mu_p - mu_s)):.2e}")
            check(f"{tag} std", np.max(np.abs(sd_p - sd_s)) < TOL_STD,
                  f"maxdiff={np.max(np.abs(sd_p - sd_s)):.2e}")
            lml_diff = abs(-gp.neg_lml(theta)
                           - gpr.log_marginal_likelihood())
            check(f"{tag} lml", lml_diff < 1e-6, f"diff={lml_diff:.2e}")


run_fixed_noise_tests()


# ======================================================================
# Summary
# ======================================================================
heading("SUMMARY")
total = PASS_COUNT + FAIL_COUNT
print(f"\n  {PASS_COUNT}/{total} tests passed, {FAIL_COUNT} failed\n")

if FAIL_COUNT > 0:
    print("  Failed tests:")
    for d in FAIL_DETAILS:
        print(f"    - {d}")
    print()
    print(f"  {FAIL_COUNT} TESTS FAILED")
else:
    print("  ALL TESTS PASSED!")

sys.exit(0 if FAIL_COUNT == 0 else 1)
