"""OptimizerV2 — picoBO with C-level acquisition + joint noise learning.

A simpler configuration (Matern 5/2, pure EI, no power transform) than
the default Optimizer; retained for the wall-clock study baseline.
1. C-level Sobol screening + L-BFGS acquisition optimization (gp_optimize_ei)
2. Joint noise learning via L-BFGS with LogNormal(-6, 1.5) prior (optimize_noise=True)
3. Tighter hyperparameter bounds [-3, 3] matching GPFastR
4. Target standardization (y_standardize=True) so Expected Improvement stays
   well-scaled on wide-range objectives — required for suggest_batch to return
   a diverse batch rather than q identical points.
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
    y_standardize : bool
        If True (default), standardize targets to zero-mean, unit-variance
        before fitting the GP. Without this, objectives with a large output
        range (e.g. Rosenbrock) collapse Expected Improvement to ~0 across
        the domain, so ``suggest``/``suggest_batch`` return a degenerate,
        non-diverse batch. The transform is O(N) and does not affect the
        wall-clock timing this class is used to benchmark. All ``f_best``
        arguments and ``predict`` results are in the original (raw) units;
        standardization is applied internally.
    batch_liar : str
        Fantasy ("liar") used by ``suggest_batch`` in the Kriging-Believer loop:
        ``"kb"`` (default) = posterior mean (classic, neutral); ``"pessimistic"``
        = mean + ``batch_kappa``·std (suppresses re-picks and spreads the batch —
        recommended for multimodal objectives); ``"cl"`` = worst observed value
        (constant-liar). Default is ``"kb"`` for backward-compatible batch output;
        try ``"pessimistic"`` when batch diversity matters.
    batch_kappa : float
        Pessimism coefficient for ``batch_liar="pessimistic"`` (default 1.0).
    """

    def __init__(self, n_dim, kernel="matern52", noise=1e-4,
                 ard_mode="full", refit_strategy="periodic",
                 refit_interval=5, n_restarts=3,
                 n_sobol_candidates=2048, n_local_starts=5,
                 max_local_iters=20,
                 optimize_noise=True, noise_reopt_interval=10,
                 y_standardize=True,
                 batch_liar="kb", batch_kappa=1.0):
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

        # Target standardization (raw y stored; transform applied at fit time)
        self._y_standardize = y_standardize
        self._y_mean = 0.0
        self._y_std = 1.0

        # Batch (Kriging-Believer) fantasy strategy — the "liar":
        #   "kb"          : fantasy = posterior mean (neutral; classic KB)
        #   "pessimistic" : fantasy = mean + kappa * std (suppresses re-picks,
        #                   spreads the batch; better on multimodal objectives)
        #   "cl"          : fantasy = worst observed value (constant-liar)
        self._batch_liar = batch_liar
        self._batch_kappa = batch_kappa

        # Tighten bounds to [-3, 3] (GPFastR-style, prevents extreme hyperparams)
        n_theta = self._gp.n_theta
        lo = np.full(n_theta, -3.0)
        hi = np.full(n_theta, 3.0)
        self._gp.set_theta_bounds(lo, hi)

    # ── Target standardization ───────────────────────────────────
    # `self._y` always stores RAW targets. The transform parameters are
    # recomputed from the full raw target vector at every full/warm refit,
    # and the stored parameters are reused for cheap incremental updates —
    # matching the pattern used by the main Optimizer class.

    def _transform_y(self, y):
        """Standardize the full target vector, storing the fit parameters."""
        if not self._y_standardize:
            return y.copy()
        self._y_mean = float(np.mean(y))
        self._y_std = max(float(np.std(y)), 1e-8)
        return (y - self._y_mean) / self._y_std

    def _transform_y_single(self, y_val):
        """Standardize one target value using the stored parameters."""
        if not self._y_standardize:
            return float(y_val)
        return (float(y_val) - self._y_mean) / self._y_std

    def _inverse_transform_y(self, y_t):
        """Map GP-space values back to original units."""
        if not self._y_standardize:
            return y_t
        return y_t * self._y_std + self._y_mean

    # ── Data management ──────────────────────────────────────────

    def tell(self, X, y):
        """Set full training data and fit.

        When optimize_noise=True (default), noise is learned jointly with
        other hyperparameters via L-BFGS — no separate grid search needed.
        Targets are standardized internally when y_standardize=True.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        self._X = X.copy()
        self._y = y.copy()
        self._gp.fit(X, self._transform_y(self._y), n_restarts=self._n_restarts)

        self._updates = 0
        self._noise_reopt_counter = 0

    def tell_one(self, x_new, y_new):
        """Add one observation with auto refit + periodic noise re-optimization."""
        x_new = np.asarray(x_new, dtype=np.float64).ravel()
        y_new = float(y_new)

        if self._X is None:
            self._X = x_new.reshape(1, -1)
            self._y = np.array([y_new])
            self._gp.fit(self._X, self._transform_y(self._y),
                         n_restarts=self._n_restarts)
            return

        self._X = np.vstack([self._X, x_new])
        self._y = np.append(self._y, y_new)
        self._updates += 1
        self._noise_reopt_counter += 1

        if self._strategy == "full":
            self._gp.fit(self._X, self._transform_y(self._y),
                         n_restarts=self._n_restarts)
        elif self._strategy == "warm":
            self._gp.fit_warm(self._X, self._transform_y(self._y))
        elif self._strategy == "periodic":
            if self._updates % self._refit_interval == 0:
                self._gp.fit_warm(self._X, self._transform_y(self._y))
            else:
                # Incremental rank-1 update reuses the stored transform params.
                self._gp.update(x_new, self._transform_y_single(y_new))
        else:  # none
            self._gp.update(x_new, self._transform_y_single(y_new))

        # With learn_noise=True, noise is re-optimized jointly during
        # fit_warm/fit calls — no separate grid search needed.

    def refit(self, n_restarts=None):
        """Force a full refit."""
        if self._X is not None:
            nr = n_restarts if n_restarts is not None else self._n_restarts
            self._gp.fit(self._X, self._transform_y(self._y), n_restarts=nr)
            self._updates = 0

    # ── Prediction ───────────────────────────────────────────────

    def predict(self, X_test):
        mu, std = self._gp.predict(X_test)
        if self._y_standardize:
            mu = mu * self._y_std + self._y_mean
            std = std * self._y_std
        return mu, std

    def predict_mean(self, X_test):
        return self._inverse_transform_y(self._gp.predict_mean(X_test))

    # ── Acquisition (raw, on given candidates) ───────────────────
    # f_best is given in original units and standardized internally so it is
    # comparable to the GP, which is fit on standardized targets.

    def ask_ei(self, X_candidates, f_best=None):
        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))
        return self._gp.acquisition_ei(X_candidates, self._transform_y_single(f_best))

    def ask_lcb(self, X_candidates, kappa=2.0):
        return self._gp.acquisition_lcb(X_candidates, kappa)

    def ask_pi(self, X_candidates, f_best=None):
        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))
        return self._gp.acquisition_pi(X_candidates, self._transform_y_single(f_best))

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
        # Standardize f_best into the GP's internal target space.
        f_best_t = self._transform_y_single(f_best) if f_best is not None else 0.0
        return self._optimize_ei(f_best_t, acq=acq, bounds=bounds)

    def _optimize_ei(self, f_best_t, acq="ei", bounds=None):
        """Optimize EI for an *already standardized* f_best. Returns x_best."""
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
                _lib2.c_double(f_best_t),
                _lib2.c_int(self._n_sobol_candidates),
                _lib2.c_int(self._n_local_starts),
                _lib2.c_int(self._max_local_iters),
                x_best.ctypes.data_as(_lib2.c_double_p),
            )
        else:
            # Fallback: batch evaluation in C, selection in Python
            X_cand = np.random.rand(self._n_sobol_candidates, d)
            X_cand = lb + X_cand * (ub - lb)
            ei = self._gp.acquisition_ei(X_cand, f_best_t)
            x_best = X_cand[np.argmax(ei)].copy()

        return x_best

    def _space_filling_point(self, bounds, existing, seed):
        """Pick a Sobol candidate maximizing min-distance to `existing` points.

        Used as a guardrail fallback when the acquisition optimizer returns a
        point that duplicates one already in the batch.
        """
        d = self._n_dim
        lb = np.asarray(bounds[:, 0], dtype=np.float64)
        ub = np.asarray(bounds[:, 1], dtype=np.float64)
        try:
            from scipy.stats.qmc import Sobol
            U = Sobol(d, scramble=True, seed=seed).random(256)
        except ImportError:
            rng = np.random.default_rng(seed)
            U = rng.random((256, d))
        cand = lb + U * (ub - lb)
        if not existing:
            return cand[0].copy()
        E = np.asarray(existing)
        # min L2 distance from each candidate to the existing selections
        dmin = np.sqrt(((cand[:, None, :] - E[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        return cand[int(np.argmax(dmin))].copy()

    # ── Batch BO: Thompson sampling ──────────────────────────────

    def _suggest_batch_ts(self, batch_size, bounds, seed=None):
        """Thompson-sampling batch over a Sobol candidate set (marginal TS).

        Draw `batch_size` independent posterior samples and take the minimizer of
        each. Naturally diverse; no fantasy/rollback. Works in the GP's
        standardized target space (the target transform is monotone, so the
        minimizer is unchanged).

        Deterministic given the GP state: when ``seed`` is None it is derived
        from the current training size, so a call reproduces exactly while still
        varying naturally across BO iterations (the training set grows). Pass an
        explicit ``seed`` to override.
        """
        d = self._n_dim
        if bounds is None:
            bounds = np.column_stack([np.zeros(d), np.ones(d)])
        else:
            bounds = np.asarray(bounds, dtype=np.float64)
        lb, ub = bounds[:, 0], bounds[:, 1]

        s = int(seed) if seed is not None else int(self.n_train)

        # Candidate pool (cap for speed; TS quality is not sensitive to a huge M).
        M = min(self._n_sobol_candidates, 1024)
        try:
            from scipy.stats.qmc import Sobol
            U = Sobol(d, scramble=True, seed=s).random(M)
        except ImportError:
            U = np.random.default_rng(s).random((M, d))
        X_cand = lb + U * (ub - lb)

        mu, sd = self._gp.predict(X_cand)          # standardized-space posterior
        sd = np.maximum(sd, 1e-12)
        rng = np.random.default_rng(s)

        batch, chosen = [], set()
        for _ in range(batch_size):
            sample = mu + sd * rng.standard_normal(M)   # one posterior draw
            order = np.argsort(sample)                   # ascending (minimize)
            for idx in order:
                if idx not in chosen:                    # keep the batch distinct
                    chosen.add(int(idx))
                    batch.append(X_cand[idx].copy())
                    break
        return batch

    # ── Batch BO: Kriging Believer ───────────────────────────────

    def suggest_batch(self, batch_size, f_best=None, acq="ei", bounds=None,
                      strategy="kb", seed=None):
        """Suggest a batch of points for parallel evaluation.

        Parameters
        ----------
        batch_size : int
            Number of points to suggest.
        f_best : float or None
            Current best value.
        acq : str
            Acquisition function (Kriging-Believer path).
        bounds : array-like or None
            Search bounds.
        strategy : str
            ``"kb"`` (default): Kriging-Believer greedy loop with the configured
            ``batch_liar``. ``"ts"``: Thompson sampling — draw ``batch_size``
            independent posterior samples over a Sobol candidate set and take the
            minimizer of each. TS needs no fantasy/rollback and is diverse by
            construction (this is the cheap *marginal* TS: samples use the
            per-point posterior mean/std, not the joint covariance).
        seed : int or None
            Random seed for the ``"ts"`` strategy (Sobol scramble + posterior
            draws). When None, a seed is derived from the current training size,
            so TS is deterministic given the GP state yet varies across BO
            iterations. Ignored by the (deterministic) ``"kb"`` strategy.

        Returns
        -------
        batch : list of ndarray
            Batch of suggested points.
        """
        if strategy == "ts":
            return self._suggest_batch_ts(batch_size, bounds, seed=seed)

        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))

        d = self._n_dim
        if bounds is None:
            bounds = np.column_stack([np.zeros(d), np.ones(d)])
        else:
            bounds = np.asarray(bounds, dtype=np.float64)
        # Scale for duplicate detection: a fraction of the domain diagonal.
        diag = float(np.linalg.norm(bounds[:, 1] - bounds[:, 0])) or 1.0
        dup_tol = 1e-6 * diag

        # Work entirely in the GP's standardized target space so the
        # fantasized rank-1 updates are on the same scale as the fit.
        current_f_best_t = (self._transform_y_single(f_best)
                            if f_best is not None else 0.0)

        # Worst standardized target — only needed by the constant-liar strategy.
        # Use the stored transform params (transform is monotone, so the worst
        # raw target maps to the worst standardized target); avoids the
        # side-effect of _transform_y recomputing y_mean/y_std.
        worst_t = (self._transform_y_single(float(np.max(self._y)))
                   if (self._batch_liar == "cl" and self._y is not None) else 0.0)

        batch = []
        n_fantasies = 0
        degenerate = False
        n_before = self._gp.n_train   # for the O(N^2) truncate rollback (Fix 4)

        for i in range(batch_size):
            x_next = self._optimize_ei(current_f_best_t, acq=acq, bounds=bounds)

            # Guardrail: if the acquisition optimizer returns a point that
            # duplicates one already chosen (flat/degenerate acquisition),
            # substitute a space-filling pick so the batch stays diverse.
            if batch and min(float(np.linalg.norm(x_next - b)) for b in batch) < dup_tol:
                degenerate = True
                x_next = self._space_filling_point(bounds, batch, seed=i + 1)

            batch.append(x_next.copy())

            # Fantasy ("liar"): assign a believed outcome at the chosen point and
            # inject it as a pseudo-observation via a cheap rank-1 update, so the
            # next pick sees suppressed acquisition there. All in standardized space.
            mu, sd = self._gp.predict(x_next.reshape(1, -1))
            if self._batch_liar == "kb":
                y_fantasy_t = mu[0]                              # neutral liar
            elif self._batch_liar == "cl":
                y_fantasy_t = worst_t                            # constant-liar
            else:  # "pessimistic": mean nudged upward -> spreads the batch
                y_fantasy_t = mu[0] + self._batch_kappa * sd[0]
            self._gp.update(x_next, y_fantasy_t)
            n_fantasies += 1

            if y_fantasy_t < current_f_best_t:
                current_f_best_t = y_fantasy_t

        # Rollback: drop the fantasy points and rebuild (Fix 4). Because
        # gp.update() only appends rows and leaves the original data, y_mean and
        # hyperparameters untouched, truncating back to n_before restores the
        # exact pre-batch state in O(N^2) — no hyperopt, no hyperparameter drift.
        if n_fantasies > 0:
            self._gp.truncate(n_before)

        if degenerate:
            import warnings
            warnings.warn(
                "suggest_batch: acquisition was degenerate (a suggested point "
                "duplicated an earlier one); substituted a space-filling point "
                "to preserve batch diversity. Check target scaling if this "
                "recurs (y_standardize is on by default).",
                RuntimeWarning, stacklevel=2)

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
