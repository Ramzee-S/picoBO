"""OptimizerV2 — picoBO with C-level acquisition + joint noise learning.

A simpler configuration (Matern 5/2, pure EI, no power transform) than
the default Optimizer; retained for the wall-clock study baseline.
1. C-level Sobol screening + L-BFGS acquisition optimization (gp_optimize_ei)
2. Joint noise learning via L-BFGS with LogNormal(-6, 1.5) prior (optimize_noise=True)
3. Tighter hyperparameter bounds [-3, 3] matching GPFastR
All hot paths run entirely in C — zero Python callbacks.
"""
import numpy as np

from .engine import GP
from . import _lib as _picobo_lib

try:
    from . import _lib as _lib2
    _HAS_C_EXT = True
except (ImportError, OSError):
    _HAS_C_EXT = False


class OptimizerV2:
    """Enhanced GP surrogate for BO with Sobol candidates + acquisition refinement.

    Parameters
    ----------
    n_dim : int
        Input dimensionality.
    kernel : str
        Kernel type: 'rbf', 'matern32', 'matern52'.
    noise : float
        Initial observation noise variance.
    ard_mode : str
        ARD mode: 'isotropic', 'grouped', 'full'.
    refit_strategy : str
        'full', 'warm', 'periodic', 'none'.
    refit_interval : int
        Refit every K updates (for 'periodic' strategy).
    n_restarts : int
        Number of random restarts for full hyperopt.
    n_sobol_candidates : int
        Number of Sobol candidates for acquisition screening.
    n_local_starts : int
        Number of top candidates to refine with L-BFGS.
    max_local_iters : int
        Number of refinement rounds for acquisition optimization.
    optimize_noise : bool
        If True (default), jointly learn noise variance via L-BFGS
        with a LogNormal(-6, 1.5) prior on σn², matching BoTorch.
        Replaces the legacy alternating grid search.
    """

    def __init__(self, n_dim, kernel="matern52", noise=1e-4,
                 ard_mode="full", refit_strategy="periodic",
                 refit_interval=5, n_restarts=3,
                 n_sobol_candidates=2048, n_local_starts=5,
                 max_local_iters=20,
                 optimize_noise=True, noise_reopt_interval=10):
        # When optimize_noise=True, use joint L-BFGS noise learning
        # instead of the legacy alternating grid search.
        self._gp = GP(n_dim, kernel=kernel, noise=noise,
                          ard_mode=ard_mode,
                          learn_noise=optimize_noise)
        self._n_dim = n_dim
        self._n_restarts = n_restarts
        self._strategy = refit_strategy
        self._refit_interval = refit_interval
        self._updates = 0
        self._X = None
        self._y = None

        # C-level acquisition optimization parameters
        self._n_sobol_candidates = n_sobol_candidates
        self._n_local_starts = n_local_starts
        self._max_local_iters = max_local_iters

        # Noise optimization
        self._optimize_noise = optimize_noise
        self._noise_reopt_interval = noise_reopt_interval
        self._noise_reopt_counter = 0

        # Tighten bounds to [-3, 3] (GPFastR-style, prevents extreme hyperparams)
        n_theta = self._gp.n_theta
        lo = np.full(n_theta, -3.0)
        hi = np.full(n_theta, 3.0)
        self._gp.set_theta_bounds(lo, hi)

    # ── Data management ──────────────────────────────────────────

    def tell(self, X, y):
        """Set full training data and fit.

        When optimize_noise=True (default), noise is learned jointly with
        other hyperparameters via L-BFGS — no separate grid search needed.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        self._X = X.copy()
        self._y = y.copy()
        self._gp.fit(X, y, n_restarts=self._n_restarts)

        self._updates = 0
        self._noise_reopt_counter = 0

    def tell_one(self, x_new, y_new):
        """Add one observation with auto refit + periodic noise re-optimization."""
        x_new = np.asarray(x_new, dtype=np.float64).ravel()
        y_new = float(y_new)

        if self._X is None:
            self._X = x_new.reshape(1, -1)
            self._y = np.array([y_new])
            self._gp.fit(self._X, self._y, n_restarts=self._n_restarts)
            return

        self._X = np.vstack([self._X, x_new])
        self._y = np.append(self._y, y_new)
        self._updates += 1
        self._noise_reopt_counter += 1

        if self._strategy == "full":
            self._gp.fit(self._X, self._y, n_restarts=self._n_restarts)
        elif self._strategy == "warm":
            self._gp.fit_warm(self._X, self._y)
        elif self._strategy == "periodic":
            if self._updates % self._refit_interval == 0:
                self._gp.fit_warm(self._X, self._y)
            else:
                self._gp.update(x_new, y_new)
        else:  # none
            self._gp.update(x_new, y_new)

        # With learn_noise=True, noise is re-optimized jointly during
        # fit_warm/fit calls — no separate grid search needed.

    def refit(self, n_restarts=None):
        """Force a full refit."""
        if self._X is not None:
            nr = n_restarts if n_restarts is not None else self._n_restarts
            self._gp.fit(self._X, self._y, n_restarts=nr)
            self._updates = 0

    # ── Prediction ───────────────────────────────────────────────

    def predict(self, X_test):
        return self._gp.predict(X_test)

    def predict_mean(self, X_test):
        return self._gp.predict_mean(X_test)

    # ── Acquisition (raw, on given candidates) ───────────────────

    def ask_ei(self, X_candidates, f_best=None):
        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))
        return self._gp.acquisition_ei(X_candidates, f_best)

    def ask_lcb(self, X_candidates, kappa=2.0):
        return self._gp.acquisition_lcb(X_candidates, kappa)

    def ask_pi(self, X_candidates, f_best=None):
        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))
        return self._gp.acquisition_pi(X_candidates, f_best)

    # ── C-level acquisition optimization ────────────────────────

    def suggest(self, f_best=None, acq="ei", bounds=None):
        """Suggest next point using C-level Halton screening + L-BFGS refinement.

        Calls gp_optimize_ei() in C — the entire optimization loop
        (candidate generation, screening, multi-start L-BFGS) runs in C
        with zero Python callbacks. This is the GPFastR approach.

        Parameters
        ----------
        f_best : float or None
            Current best observed value. Auto-detected if None.
        acq : str
            Acquisition function (currently 'ei' uses C optimizer).
        bounds : array-like, shape (d, 2), or None
            Search bounds. Defaults to [0,1]^d.

        Returns
        -------
        x_next : ndarray, shape (d,)
            Suggested next evaluation point.
        """
        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))

        d = self._n_dim
        if bounds is None:
            bounds = np.column_stack([np.zeros(d), np.ones(d)])

        lb = np.ascontiguousarray(bounds[:, 0], dtype=np.float64)
        ub = np.ascontiguousarray(bounds[:, 1], dtype=np.float64)
        x_best = np.empty(d, dtype=np.float64)

        if _HAS_C_EXT and acq == "ei":
            # All-in-C: Halton screening + multi-start L-BFGS
            _lib2._lib2.gp_optimize_ei(
                self._gp._ptr,
                lb.ctypes.data_as(_lib2.c_double_p),
                ub.ctypes.data_as(_lib2.c_double_p),
                _lib2.c_double(f_best),
                _lib2.c_int(self._n_sobol_candidates),
                _lib2.c_int(self._n_local_starts),
                _lib2.c_int(self._max_local_iters),
                x_best.ctypes.data_as(_lib2.c_double_p),
            )
        else:
            # Fallback: batch evaluation in C, selection in Python
            X_cand = np.random.rand(self._n_sobol_candidates, d)
            X_cand = lb + X_cand * (ub - lb)
            ei = self._gp.acquisition_ei(X_cand, f_best)
            x_best = X_cand[np.argmax(ei)].copy()

        return x_best

    # ── Batch BO: Kriging Believer ───────────────────────────────

    def suggest_batch(self, batch_size, f_best=None, acq="ei", bounds=None):
        """Suggest a batch of points using Kriging Believer strategy.

        Algorithm (from GPFastR):
        1. Select point via suggest()
        2. Fantasy: add (x, GP_mean(x)) as pseudo-observation via rank-1 update
        3. Repeat for batch_size points
        4. Rollback: restore GP to original state

        Parameters
        ----------
        batch_size : int
            Number of points to suggest.
        f_best : float or None
            Current best value.
        acq : str
            Acquisition function.
        bounds : array-like or None
            Search bounds.

        Returns
        -------
        batch : list of ndarray
            Batch of suggested points.
        """
        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))

        batch = []
        fantasy_xs = []
        fantasy_ys = []
        current_f_best = f_best

        for _ in range(batch_size):
            # Suggest next point using current GP state
            x_next = self.suggest(f_best=current_f_best, acq=acq, bounds=bounds)
            batch.append(x_next.copy())

            # Fantasy: predict GP mean at this point
            mu, _ = self._gp.predict(x_next.reshape(1, -1))
            y_fantasy = mu[0]

            # Add fantasy observation via rank-1 update (cheap!)
            self._gp.update(x_next, y_fantasy)
            fantasy_xs.append(x_next)
            fantasy_ys.append(y_fantasy)

            # Update f_best for next iteration
            if y_fantasy < current_f_best:
                current_f_best = y_fantasy

        # Rollback: restore GP to original state by refitting
        if self._X is not None and len(fantasy_xs) > 0:
            self._gp.fit(self._X, self._y, n_restarts=1)

        return batch

    # ── Diagnostics ──────────────────────────────────────────────

    def loo_diagnostics(self):
        return self._gp.diagnostics()

    def set_ard_mode(self, mode, groups=None):
        self._gp.set_ard_mode(mode, groups)

    def set_dsp_prior(self, sigma=1.0):
        self._gp.set_dsp_prior(sigma)

    @property
    def theta(self):
        return self._gp.get_theta()

    @property
    def n_train(self):
        return self._gp.n_train

    @property
    def noise_var(self):
        return self._gp.noise_var

    @property
    def ard_mode(self):
        return self._gp.ard_mode
