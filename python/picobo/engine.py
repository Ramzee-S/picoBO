"""Thin ctypes wrapper around the picobo C library."""

import numpy as np
from . import _lib

_c = _lib._lib
c_int = _lib.c_int
c_double = _lib.c_double
c_double_p = _lib.c_double_p
c_int_p = _lib.c_int_p

KERNELS = {"rbf": 0, "matern32": 1, "matern52": 2}
ARD_MODES = {"isotropic": 0, "grouped": 1, "full": 2}
ARD_MODES_INV = {0: "isotropic", 1: "grouped", 2: "full"}


def _ptr(arr):
    """Get C pointer from numpy array (zero-copy)."""
    return arr.ctypes.data_as(c_double_p)


def _ptr_int(arr):
    return arr.ctypes.data_as(c_int_p)


def seed_rng(seed):
    """Seed picoBO's library-global RNG (hyperopt restart draws).

    Call immediately before ``GP.fit`` / ``Optimizer.tell`` for reproducible
    fits. Without seeding, consecutive fits consume successive draws from the
    shared stream, so two fits on identical data may settle on slightly
    different (equally valid) hyperparameters.

    Note the stream is global to the loaded library: seeding affects all GP
    instances in the process, and reproducibility additionally requires the
    same sequence of fit calls.
    """
    import ctypes as _ct
    _c.gp_seed_rng(_ct.c_uint(int(seed) & 0xFFFFFFFF))


class GP:
    """High-performance Gaussian Process backed by C/LAPACK.

    Parameters
    ----------
    n_dim : int
        Input dimensionality (1-128).
    kernel : str
        Kernel type: 'rbf', 'matern32', 'matern52'.
    noise : float
        Observation noise variance (initial value when learn_noise=True).
    ard_mode : str
        ARD mode: 'isotropic', 'grouped', 'full'.
    learn_noise : bool
        If True, jointly optimize log(σn) alongside kernel hyperparameters
        via L-BFGS. Uses a LogNormal(-6, 1.5) prior on σn² matching BoTorch.
        After fit(), the learned noise is available via the noise_var property.
        Default False (fixed noise).
    """

    def __init__(self, n_dim, kernel="rbf", noise=1e-6, ard_mode="full",
                 learn_noise=False):
        kernel_id = KERNELS.get(kernel, 0)
        self._ptr = _c.gp_create(c_int(n_dim), c_int(kernel_id))
        if not self._ptr:
            raise MemoryError("Failed to create GP model")
        self._n_dim = n_dim
        self._learn_noise = bool(learn_noise)
        _c.gp_set_noise(self._ptr, c_double(noise))
        if ard_mode != "full":
            _c.gp_set_ard_mode(self._ptr, c_int(ARD_MODES[ard_mode]))
        if learn_noise:
            _c.gp_set_learn_noise(self._ptr, c_int(1))

    def __del__(self):
        if hasattr(self, "_ptr") and self._ptr:
            _c.gp_destroy(self._ptr)
            self._ptr = None

    # ── Configuration ─────────────────────────────────────────

    def set_normalize(self, normalize=True):
        """Enable/disable input X normalization to [0,1]^D."""
        _c.gp_set_normalize(self._ptr, c_int(1 if normalize else 0))

    def set_noise(self, noise_var):
        _c.gp_set_noise(self._ptr, c_double(noise_var))

    def set_learn_noise(self, flag=True):
        """Enable/disable joint noise optimization in L-BFGS.

        When enabled, appends log(σn) to the theta vector and optimizes
        it jointly with kernel hyperparameters. A LogNormal(-6, 1.5) prior
        on σn² prevents noise from drifting on noiseless data.
        """
        _c.gp_set_learn_noise(self._ptr, c_int(1 if flag else 0))
        self._learn_noise = bool(flag)

    @property
    def noise_var(self):
        return _c.gp_get_noise_var(self._ptr)

    @property
    def signal_var(self):
        """Kernel signal variance exp(theta[sv]). With learn_noise the last
        theta entry is log-noise, so the signal entry sits one before it."""
        theta = self.get_theta()
        sv_idx = len(theta) - 1 - (1 if self._learn_noise else 0)
        return float(np.exp(theta[sv_idx]))

    def set_use_cg(self, use_cg=True):
        """Enable hybrid CG solver for large-N hyperopt (N>=300).

        Uses Conjugate Gradient for K^{-1}y and Hutchinson trace estimation
        for gradients, while keeping Cholesky for log|K|. Saves the O(N^3)
        dpotri (matrix inverse) call per L-BFGS iteration.
        """
        _c.gp_set_use_cg(self._ptr, c_int(1 if use_cg else 0))

    def set_theta(self, theta):
        theta = np.ascontiguousarray(theta, dtype=np.float64)
        _c.gp_set_theta(self._ptr, _ptr(theta))

    def get_theta(self):
        n = _c.gp_get_n_theta(self._ptr)
        theta = np.empty(n, dtype=np.float64)
        _c.gp_get_theta(self._ptr, _ptr(theta))
        return theta

    def set_theta_bounds(self, lower, upper):
        lower = np.ascontiguousarray(lower, dtype=np.float64)
        upper = np.ascontiguousarray(upper, dtype=np.float64)
        _c.gp_set_theta_bounds(self._ptr, _ptr(lower), _ptr(upper))

    # ── ARD Mode ──────────────────────────────────────────────

    def set_ard_mode(self, mode, groups=None):
        """Set ARD mode. For 'grouped', pass groups as list of lists."""
        if groups is not None:
            n_groups = len(groups)
            dim_to_group = np.zeros(self._n_dim, dtype=np.int32)
            for g, dims in enumerate(groups):
                for d in dims:
                    dim_to_group[d] = g
            _c.gp_set_groups(self._ptr, _ptr_int(dim_to_group), c_int(n_groups))
        ret = _c.gp_set_ard_mode(self._ptr, c_int(ARD_MODES[mode]))
        if ret != 0:
            raise ValueError(f"Failed to set ARD mode '{mode}' (groups not set?)")

    def get_lengthscales(self):
        ls = np.empty(self._n_dim, dtype=np.float64)
        _c.gp_get_lengthscales(self._ptr, _ptr(ls))
        return ls

    @property
    def n_theta(self):
        return _c.gp_get_n_theta(self._ptr)

    @property
    def ard_mode(self):
        return ARD_MODES_INV[_c.gp_get_ard_mode(self._ptr)]

    # ── Prior ─────────────────────────────────────────────────

    def set_prior(self, mean, var):
        mean = np.ascontiguousarray(mean, dtype=np.float64)
        var = np.ascontiguousarray(var, dtype=np.float64)
        _c.gp_set_prior(self._ptr, _ptr(mean), _ptr(var))

    def clear_prior(self):
        _c.gp_clear_prior(self._ptr)

    def set_dsp_prior(self, sigma=1.0):
        _c.gp_set_dsp_prior(self._ptr, c_double(sigma))

    # ── Fitting ───────────────────────────────────────────────

    # Sentinel returned by the C layer when the Cholesky decomposition fails
    # (e.g. a non-positive-definite kernel matrix that jitter could not rescue).
    _FIT_FAIL_SENTINEL = -1e20

    def fit(self, X, y, n_restarts=3):
        """Fit the GP: optimize hyperparameters and factorize the kernel.

        Parameters
        ----------
        X : array (N, n_dim)
            Training inputs.
        y : array (N,)
            Training targets.
        n_restarts : int
            Number of L-BFGS restarts for hyperparameter optimization
            (more restarts = more robust to local optima, slower).

        Returns
        -------
        float
            The log marginal likelihood at the fitted hyperparameters.
        """
        X = np.asfortranarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        N, D = X.shape
        assert D == self._n_dim, f"X has {D} dims, expected {self._n_dim}"
        lml = _c.gp_fit(self._ptr, _ptr(X), c_int(N), c_int(D),
                        _ptr(y), c_int(n_restarts))
        if lml <= self._FIT_FAIL_SENTINEL:
            import warnings
            warnings.warn(
                "picobo.GP.fit: Cholesky decomposition failed; the model is "
                "not usable and predictions will be invalid. This usually "
                "means a numerically singular kernel matrix -- try a larger "
                "`noise`, fewer near-duplicate points, or input normalization.",
                RuntimeWarning, stacklevel=2,
            )
        return lml

    def fit_adaptive(self, X, y, n_restarts=3):
        """Fit with adaptive restart count: fewer restarts at large N.

        At small N (<50) restarts are cheap so we use the full count.
        At large N (>=200) each restart is expensive, so we reduce.
        Quality is preserved because with enough data the likelihood
        landscape has fewer local optima.
        """
        X = np.asfortranarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        N, D = X.shape
        assert D == self._n_dim, f"X has {D} dims, expected {self._n_dim}"

        if N < 50:
            nr = max(n_restarts, 3)
        elif N < 150:
            nr = min(n_restarts, 2)
        elif N < 300:
            nr = 1
        else:
            nr = 0  # single start — at large N the landscape is well-behaved

        return _c.gp_fit(self._ptr, _ptr(X), c_int(N), c_int(D),
                         _ptr(y), c_int(nr))

    def fit_warm(self, X, y):
        """Refit hyperparameters warm-started from the current solution.

        Cheaper than :meth:`fit` when the data has changed only slightly
        (e.g. one point added). Returns the log marginal likelihood.
        """
        X = np.asfortranarray(X, dtype=np.float64)
        y = np.ascontiguousarray(y, dtype=np.float64)
        N, D = X.shape
        return _c.gp_fit_warm(self._ptr, _ptr(X), c_int(N), c_int(D),
                              _ptr(y))

    def update(self, x_new, y_new):
        """Add one observation via a rank-1 Cholesky update (O(N^2)).

        Keeps the current hyperparameters; use :meth:`fit` or :meth:`fit_warm`
        to re-optimize them. Returns the updated log marginal likelihood.
        """
        x_new = np.ascontiguousarray(x_new, dtype=np.float64).ravel()
        return _c.gp_update(self._ptr, _ptr(x_new), c_double(float(y_new)))

    def update_batch(self, X_new, y_new):
        """Add several observations via successive rank-1 updates."""
        X_new = np.asfortranarray(X_new, dtype=np.float64)
        y_new = np.ascontiguousarray(y_new, dtype=np.float64)
        B = X_new.shape[0]
        return _c.gp_update_batch(self._ptr, _ptr(X_new), _ptr(y_new),
                                  c_int(B))

    def recompute(self):
        _c.gp_recompute(self._ptr)

    def truncate(self, n):
        """Roll the training set back to its first ``n`` points and rebuild.

        Undoes fantasy rank-1 :meth:`update` calls (batch acquisition) without a
        full re-fit: keeps the current hyperparameters and ``y_mean``, so it is
        cheaper than :meth:`fit` and introduces no hyperparameter drift.
        """
        return _c.gp_truncate(self._ptr, c_int(int(n)))

    def set_refit_strategy(self, strategy, interval=5):
        strategies = {"full": 0, "warm": 1, "none": 2, "periodic": 3}
        _c.gp_set_refit_strategy(self._ptr,
                                 c_int(strategies[strategy]),
                                 c_int(interval))

    # ── Prediction ────────────────────────────────────────────

    def predict(self, X_test):
        """Posterior mean and standard deviation at test points.

        Parameters
        ----------
        X_test : array (M, n_dim)

        Returns
        -------
        (mean, std) : tuple of arrays, each shape (M,)
        """
        X_test = np.asfortranarray(X_test, dtype=np.float64)
        M = X_test.shape[0]
        mean = np.empty(M, dtype=np.float64)
        std = np.empty(M, dtype=np.float64)
        _c.gp_predict(self._ptr, _ptr(X_test), c_int(M),
                      _ptr(mean), _ptr(std))
        return mean, std

    def predict_mean(self, X_test):
        """Posterior mean only (faster than :meth:`predict` when std is unused)."""
        X_test = np.asfortranarray(X_test, dtype=np.float64)
        M = X_test.shape[0]
        mean = np.empty(M, dtype=np.float64)
        _c.gp_predict_mean(self._ptr, _ptr(X_test), c_int(M), _ptr(mean))
        return mean

    def predict_full_cov(self, X_test):
        """Joint posterior mean and full latent covariance at test points.

        Returns ``(mean, cov)`` with shapes ``(M,)`` and ``(M, M)``. The
        covariance carries no observation noise on its diagonal, consistent
        with :meth:`predict`'s std. Intended for modest M (batch sizes /
        candidate sets) — cost is O(N^2 M + N M^2).
        """
        X_test = np.asfortranarray(X_test, dtype=np.float64)
        M = X_test.shape[0]
        mean = np.empty(M, dtype=np.float64)
        cov = np.empty((M, M), dtype=np.float64, order="F")
        _c.gp_predict_full_cov(self._ptr, _ptr(X_test), c_int(M),
                               _ptr(mean), _ptr(cov))
        return mean, cov

    def get_normalization(self):
        """Input-scaling state: ``(active, x_min, x_range)``.

        When ``active`` is False the model works on raw inputs and
        ``x_min``/``x_range`` are meaningless.
        """
        x_min = np.empty(self._n_dim, dtype=np.float64)
        x_range = np.empty(self._n_dim, dtype=np.float64)
        active = _c.gp_get_normalization(self._ptr, _ptr(x_min), _ptr(x_range))
        return bool(active), x_min, x_range

    # ── Acquisition ───────────────────────────────────────────

    def acquisition_ei(self, X_cand, f_best):
        X_cand = np.asfortranarray(X_cand, dtype=np.float64)
        M = X_cand.shape[0]
        ei = np.empty(M, dtype=np.float64)
        _c.gp_acquisition_ei(self._ptr, _ptr(X_cand), c_int(M),
                             c_double(f_best), _ptr(ei))
        return ei

    def ei_value_grad(self, x, f_best):
        """Expected Improvement and its analytical gradient at a single point.

        Returns ``(ei, grad)`` where ``grad`` is ``d(EI)/dx`` (shape ``(n_dim,)``)
        in the original input space.
        """
        x = np.ascontiguousarray(x, dtype=np.float64).ravel()
        grad = np.empty(x.size, dtype=np.float64)
        ei = _c.gp_ei_value_grad(self._ptr, _ptr(x), c_double(float(f_best)),
                                 _ptr(grad))
        return ei, grad

    def optimize_ei(self, lb, ub, f_best, n_candidates=2048,
                    n_local_starts=5, max_lbfgs_iter=20):
        """Maximize EI in C (Sobol screening + multi-start L-BFGS-B).

        Returns ``(x_best, ei_best)``.
        """
        lb = np.ascontiguousarray(lb, dtype=np.float64)
        ub = np.ascontiguousarray(ub, dtype=np.float64)
        x_best = np.empty(self._n_dim, dtype=np.float64)
        val = _c.gp_optimize_ei(self._ptr, _ptr(lb), _ptr(ub),
                                c_double(float(f_best)),
                                c_int(n_candidates), c_int(n_local_starts),
                                c_int(max_lbfgs_iter), _ptr(x_best))
        return x_best, val

    def optimize_lcb(self, lb, ub, kappa=2.0, n_candidates=2048,
                     n_local_starts=5, max_lbfgs_iter=20):
        """Minimize LCB(x) = mu - kappa*sigma in C. Returns ``(x_best, lcb_best)``."""
        lb = np.ascontiguousarray(lb, dtype=np.float64)
        ub = np.ascontiguousarray(ub, dtype=np.float64)
        x_best = np.empty(self._n_dim, dtype=np.float64)
        val = _c.gp_optimize_lcb(self._ptr, _ptr(lb), _ptr(ub),
                                 c_double(float(kappa)),
                                 c_int(n_candidates), c_int(n_local_starts),
                                 c_int(max_lbfgs_iter), _ptr(x_best))
        return x_best, val

    def acquisition_lcb(self, X_cand, kappa=2.0):
        X_cand = np.asfortranarray(X_cand, dtype=np.float64)
        M = X_cand.shape[0]
        lcb = np.empty(M, dtype=np.float64)
        _c.gp_acquisition_lcb(self._ptr, _ptr(X_cand), c_int(M),
                              c_double(kappa), _ptr(lcb))
        return lcb

    def acquisition_pi(self, X_cand, f_best):
        X_cand = np.asfortranarray(X_cand, dtype=np.float64)
        M = X_cand.shape[0]
        pi = np.empty(M, dtype=np.float64)
        _c.gp_acquisition_pi(self._ptr, _ptr(X_cand), c_int(M),
                             c_double(f_best), _ptr(pi))
        return pi

    # ── Diagnostics ───────────────────────────────────────────

    def diagnostics(self):
        """Leave-one-out cross-validation diagnostics (analytic, O(N)).

        Returns a dict with ``loo_rmse``, ``loo_r2``, ``loo_nlpd``,
        ``loo_coverage95``, ``loo_max_error``, ``lml``, ``condition_est``,
        ``n_theta`` and ``ard_mode``.
        """
        diag = _c.gp_loo_diagnostics(self._ptr)
        return {
            "loo_rmse": diag.loo_rmse,
            "loo_r2": diag.loo_r2,
            "loo_nlpd": diag.loo_nlpd,
            "loo_coverage95": diag.loo_coverage95,
            "loo_max_error": diag.loo_max_error,
            "lml": diag.lml,
            "condition_est": diag.condition_est,
            "n_theta": diag.n_theta,
            "ard_mode": ARD_MODES_INV.get(diag.ard_mode, "unknown"),
        }

    def neg_lml(self, theta):
        theta = np.ascontiguousarray(theta, dtype=np.float64)
        return _c.gp_neg_lml(self._ptr, _ptr(theta))

    def neg_lml_grad(self, theta):
        theta = np.ascontiguousarray(theta, dtype=np.float64)
        grad = np.empty(len(theta), dtype=np.float64)
        val = _c.gp_neg_lml_grad(self._ptr, _ptr(theta), _ptr(grad))
        return val, grad

    @property
    def n_train(self):
        return _c.gp_get_n_train(self._ptr)
