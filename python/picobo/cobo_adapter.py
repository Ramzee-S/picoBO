"""COBO SurrogateModel adapter for picoBO.

Wraps OptimizerV2 to comply with COBO's SurrogateModel ABC,
enabling drop-in use in COBO's optimizer pipeline.

Usage in COBO:
    from picobo.cobo_adapter import PicoBOSurrogate
    from cobo.surrogates.registry import register_surrogate
    register_surrogate("picobo", PicoBOSurrogate)

    # Then use in COBO's optimizer:
    result = minimize(problem, surrogate="picobo")
"""
import numpy as np

try:
    from cobo_surrogates.base import SurrogateModel
except ImportError:
    # Standalone mode: define minimal ABC
    from abc import ABC, abstractmethod

    class SurrogateModel(ABC):
        def __init__(self):
            self._n_train = 0

        @property
        @abstractmethod
        def supports_uncertainty(self): ...

        @abstractmethod
        def fit(self, X, y): ...

        @abstractmethod
        def predict(self, X): ...

        @abstractmethod
        def _clone(self): ...

        @property
        def is_fitted(self):
            return self._n_train > 0

        @property
        def n_train(self):
            return self._n_train


from .engine import GP

try:
    from ._lib import _lib as _lib2, c_int, c_double, c_double_p
    _HAS_C_EXT = True
except (ImportError, OSError):
    _HAS_C_EXT = False


class PicoBOSurrogate(SurrogateModel):
    """COBO-compatible surrogate backed by picoBO's C engine.

    Provides:
    - C-level GP fitting with SIMD-optimized kernels
    - C-level noise optimization via LML grid search
    - C-level Sobol + L-BFGS acquisition optimization (via suggest())
    - Analytical LOO-CV diagnostics
    - Full ARD with tight bounds [-3, 3]

    Parameters
    ----------
    kernel : str
        'rbf', 'matern32', or 'matern52' (default).
    n_restarts : int
        L-BFGS restarts for hyperparameter optimization.
    refit_interval : int
        Refit hyperparameters every N fit() calls.
    optimize_noise : bool
        Optimize observation noise via C-level LML grid search.
    noise : float
        Initial observation noise variance.
    """

    supports_uncertainty = True

    def __init__(self, kernel="matern52", n_restarts=2,
                 refit_interval=5, optimize_noise=True, noise=1e-4):
        super().__init__()
        self._kernel = kernel
        self._n_restarts = n_restarts
        self._refit_interval = refit_interval
        self._optimize_noise = optimize_noise
        self._noise = noise
        self._gp = None
        self._d = None
        self._fit_count = 0

    def fit(self, X, y):
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        y = np.asarray(y, dtype=np.float64).ravel()
        n, d = X.shape
        self._n_train = n
        self._d = d

        if self._gp is None or self._gp._n_dim != d:
            self._gp = GP(n_dim=d, kernel=self._kernel, noise=self._noise)
            # Tight bounds (GPFastR-style)
            n_theta = self._gp.n_theta
            self._gp.set_theta_bounds(np.full(n_theta, -3.0),
                                       np.full(n_theta, 3.0))

        self._fit_count += 1
        if self._fit_count == 1 or self._fit_count % self._refit_interval == 0:
            self._gp.fit(X, y, n_restarts=self._n_restarts)
        else:
            self._gp.fit_warm(X, y)

        # C-level noise optimization
        if (self._optimize_noise and _HAS_C_EXT
                and self._fit_count == 1 and n >= 5):
            _lib2.gp_optimize_noise(
                self._gp._ptr, None, c_int(0), c_int(self._n_restarts))

    def predict(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if self._gp is None or not self._n_train:
            m = X.shape[0]
            return np.zeros(m), np.ones(m)
        return self._gp.predict(X)

    def _clone(self):
        return PicoBOSurrogate(
            kernel=self._kernel,
            n_restarts=self._n_restarts,
            refit_interval=self._refit_interval,
            optimize_noise=self._optimize_noise,
            noise=self._noise,
        )

    # ── Extended API (beyond SurrogateModel ABC) ─────────────────

    def suggest(self, f_best, bounds=None, n_candidates=2048,
                n_starts=5, max_iter=20):
        """C-level Sobol + L-BFGS acquisition optimization."""
        if self._gp is None or not self._n_train:
            return np.random.rand(self._d)

        d = self._d
        if bounds is None:
            bounds = np.column_stack([np.zeros(d), np.ones(d)])
        lb = np.ascontiguousarray(bounds[:, 0], dtype=np.float64)
        ub = np.ascontiguousarray(bounds[:, 1], dtype=np.float64)
        x_best = np.empty(d, dtype=np.float64)

        if _HAS_C_EXT:
            _lib2.gp_optimize_ei(
                self._gp._ptr,
                lb.ctypes.data_as(c_double_p),
                ub.ctypes.data_as(c_double_p),
                c_double(f_best),
                c_int(n_candidates), c_int(n_starts), c_int(max_iter),
                x_best.ctypes.data_as(c_double_p))
        else:
            X_cand = np.random.rand(n_candidates, d)
            X_cand = lb + X_cand * (ub - lb)
            ei = self._gp.acquisition_ei(X_cand, f_best)
            x_best = X_cand[np.argmax(ei)]

        return x_best

    def loo_r2(self):
        if self._gp is None:
            return 0.0
        diag = self._gp.diagnostics()
        return diag.get("loo_r2", 0.0)

    def loo_rmse(self):
        if self._gp is None:
            return float("inf")
        diag = self._gp.diagnostics()
        return diag.get("loo_rmse", float("inf"))

    @property
    def hyperparameters(self):
        if self._gp is None:
            return {}
        return {"theta": self._gp.get_theta()}
