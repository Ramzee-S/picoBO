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
import zlib

import numpy as np

from .engine import GP

try:
    from . import _lib  # noqa: F401 -- availability probe for the C fast path
    _HAS_C_EXT = True
except (ImportError, OSError):
    _HAS_C_EXT = False


def derive_seed(explicit, salt, y, extra=0):
    """Per-call seed for stochastic batch strategies.

    An explicit seed always wins. Otherwise the seed is derived from the
    optimizer's constructor-level seed salt and a hash of the observed
    targets: any single run reproduces exactly (the seed is a pure function
    of the optimizer state), but independent repetitions of a study — which
    start from different initial designs — get different candidate pools and
    posterior draws. Deriving from the training-set SIZE alone (the old
    default) made all repetitions with the same evaluation schedule share
    identical pools, so pool-based strategies (ts/ts_joint/qei/lp) could
    collapse onto identical picks across repetitions.
    """
    if explicit is not None:
        return int(explicit) & 0xFFFFFFFF
    h = zlib.crc32(y.tobytes()) if y is not None else 0
    s = 0 if salt is None else int(salt)
    return (h ^ s ^ ((int(extra) * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF


def space_filling_point(n_dim, bounds, existing, seed):
    """Pick a Sobol candidate maximizing min-distance to `existing` points.

    Guardrail fallback shared by the batch strategies: used when an
    acquisition optimizer returns a point duplicating one already selected.
    """
    lb = np.asarray(bounds[:, 0], dtype=np.float64)
    ub = np.asarray(bounds[:, 1], dtype=np.float64)
    try:
        from scipy.stats.qmc import Sobol
        U = Sobol(n_dim, scramble=True, seed=seed).random(256)
    except ImportError:
        rng = np.random.default_rng(seed)
        U = rng.random((256, n_dim))
    cand = lb + U * (ub - lb)
    if not existing:
        return cand[0].copy()
    E = np.asarray(existing)
    dmin = np.sqrt(((cand[:, None, :] - E[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    return cand[int(np.argmax(dmin))].copy()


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
        'full', 'warm', 'periodic', 'none', or 'adaptive' ('periodic' plus
        early warm refits when the LOO diagnostics degrade past
        adaptive_nlpd_delta / adaptive_cov_delta; monitoring costs one
        O(N^3) diagnostic per tell — FAST at loop sizes).
    refit_interval : int
        Refit every K updates (for 'periodic'; the fallback ceiling for
        'adaptive').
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
    fit_objective : str
        Hyperparameter fitting objective: 'lml' (default, FAST — the
        benchmarked fast path) or 'loo' (LOO pseudo-likelihood — more
        robust under kernel misspecification; **SLOW with the default
        ard_mode='full'** — one N x N gemm per dimension per gradient
        evaluation; near-LML cost only with isotropic/grouped ARD).
    select_by : str
        Multi-restart winner criterion: 'nlml' (default, objective value)
        or 'loo' (lowest LOO NLPD at one extra O(N^3) inverse per restart).
        FAST; safe inside the BO loop.
    warm_restarts : int
        Restarts for warm refits ('warm'/'periodic' strategies). Default 1
        (pure warm start, unchanged behavior); values > 1 add random escape
        restarts so theta cannot stay trapped in a stale local optimum.
        FAST (~×n on the warm refits only).
    adaptive_nlpd_delta : float
        For refit_strategy='adaptive': early refit when loo_nlpd worsens
        by more than this since the last refit (default 0.2).
    adaptive_cov_delta : float
        For refit_strategy='adaptive': early refit when loo_coverage95
        drops by more than this since the last refit (default 0.15).
    seed : int or None
        Seed salt for the stochastic batch strategies (ts / ts_joint /
        ts_rff / lp / qei). Per-call seeds are derived from this salt plus a
        hash of the observed targets, so a run reproduces exactly given the
        same data and salt, while independent repetitions (different initial
        designs) automatically get different candidate pools and posterior
        draws. ``None`` (default) derives purely from the data. A per-call
        ``seed=`` passed to :meth:`suggest_batch` overrides both.

    Notes
    -----
    Per-observation noise (opt-in): when each observation's noise variance
    is KNOWN (e.g. the sample variance of replicate measurements), pass it
    via ``tell(X, y, noise_var=...)`` / ``tell_one(x, y, noise_var=...)`` /
    ``tell_batch(X, y, noise_var=...)`` — the stochastic-kriging /
    FixedNoiseGP pattern. The variances are given in ORIGINAL target units;
    with ``y_standardize=True`` they are rescaled by ``1/y_std**2``
    internally so they stay consistent with the standardized fit. With
    ``optimize_noise=True`` (default) the learned scalar noise acts as a
    global nugget on top of the fixed per-point variances. Off by default:
    without ``noise_var`` the behavior is exactly the scalar-noise model.
    """

    def __init__(self, n_dim, kernel="matern52", noise=1e-4,
                 ard_mode="full", refit_strategy="periodic",
                 refit_interval=5, n_restarts=3,
                 n_sobol_candidates=2048, n_local_starts=5,
                 max_local_iters=20,
                 optimize_noise=True, noise_reopt_interval=10,
                 y_standardize=True,
                 batch_liar="kb", batch_kappa=1.0,
                 fit_objective="lml", select_by="nlml", warm_restarts=1,
                 adaptive_nlpd_delta=0.2, adaptive_cov_delta=0.15,
                 seed=None):
        # When optimize_noise=True, use joint L-BFGS noise learning
        # instead of the legacy alternating grid search.
        self._gp = GP(n_dim, kernel=kernel, noise=noise,
                          ard_mode=ard_mode,
                          learn_noise=optimize_noise)
        if fit_objective != "lml":
            self._gp.set_fit_objective(fit_objective)
        if select_by != "nlml":
            self._gp.set_restart_selection(select_by)
        self._n_dim = n_dim
        self._kernel = kernel
        self._n_restarts = n_restarts
        self._warm_restarts = warm_restarts
        self._strategy = refit_strategy
        self._refit_interval = refit_interval
        self._updates = 0
        self._X = None
        self._y = None

        # Adaptive refit state (refit_strategy="adaptive")
        self._adapt_nlpd_delta = adaptive_nlpd_delta
        self._adapt_cov_delta = adaptive_cov_delta
        self._since_refit = 0
        self._adapt_ref = None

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

        # Fixed per-observation noise (opt-in; raw target units). None until
        # a noise_var is passed to tell/tell_one/tell_batch; then one entry
        # per observation, kept in step with self._y.
        self._y_noise = None

        # Batch (Kriging-Believer) fantasy strategy — the "liar":
        #   "kb"          : fantasy = posterior mean (neutral; classic KB)
        #   "pessimistic" : fantasy = mean + kappa * std (suppresses re-picks,
        #                   spreads the batch; better on multimodal objectives)
        #   "cl"          : fantasy = worst observed value (constant-liar)
        self._batch_liar = batch_liar
        self._batch_kappa = batch_kappa
        # Constructor-level seed salt for the stochastic batch strategies
        # (see derive_seed): None = derive purely from the observed data.
        self._seed = seed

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

    # ── Fixed per-observation noise (opt-in) ─────────────────────
    # Raw-unit variances are stored in self._y_noise (one per observation,
    # in step with self._y) and rescaled by 1/y_std^2 into the GP's
    # standardized target space at fit/update time.

    @staticmethod
    def _check_noise(noise_var, n_expected):
        nv = np.asarray(noise_var, dtype=np.float64).ravel()
        if nv.size != n_expected:
            raise ValueError(
                f"noise_var has length {nv.size}, expected {n_expected} "
                f"(one variance per observation)")
        if not np.all(np.isfinite(nv)) or np.any(nv < 0.0):
            raise ValueError("noise_var entries must be finite and >= 0")
        return nv

    def _append_noise(self, noise_var, count):
        """Track noise for `count` new observations (self._y already grown).

        Passing noise for some observations only is fine: points told
        without noise_var get a fixed term of 0 (scalar noise still applies).
        """
        if noise_var is None and self._y_noise is None:
            return
        if self._y_noise is None:   # first noisy tell: backfill zeros
            self._y_noise = np.zeros(len(self._y) - count)
        new = (np.zeros(count) if noise_var is None
               else self._check_noise(noise_var, count))
        self._y_noise = np.append(self._y_noise, new)

    def _fit_noise_kwarg(self):
        """Noise vector in GP target space for a full/warm fit, or None.

        Uses the CURRENT transform params, so call only after
        :meth:`_transform_y` has run for this fit. Clears any stale GP
        vector when per-observation noise is not in use.
        """
        if self._y_noise is None:
            self._gp.clear_noise_vector()
            return None
        if self._y_standardize:
            return self._y_noise / (self._y_std ** 2)
        return self._y_noise

    def _noise_single_t(self, noise_var):
        """One observation's fixed noise term in GP target space."""
        v = 0.0 if noise_var is None else float(noise_var)
        return v / (self._y_std ** 2) if self._y_standardize else v

    # ── Data management ──────────────────────────────────────────

    def tell(self, X, y, noise_var=None):
        """Set full training data and fit.

        When optimize_noise=True (default), noise is learned jointly with
        other hyperparameters via L-BFGS — no separate grid search needed.
        Targets are standardized internally when y_standardize=True.

        noise_var : array (N,), optional — KNOWN per-observation noise
        variances in raw target units (opt-in; e.g. replicate variances).
        See the class docstring's per-observation-noise note.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        self._X = X.copy()
        self._y = y.copy()
        self._y_noise = (None if noise_var is None
                         else self._check_noise(noise_var, len(self._y)))
        y_t = self._transform_y(self._y)
        self._gp.fit(X, y_t, n_restarts=self._n_restarts,
                     noise_var=self._fit_noise_kwarg())

        self._updates = 0
        self._noise_reopt_counter = 0
        self._since_refit = 0
        self._adapt_ref = None

    def _adaptive_should_refit(self):
        """Adaptive strategy: refit at the periodic ceiling, or early when
        the LOO diagnostics degraded past the thresholds since the last
        refit. Costs one O(N^3) diagnostic per call."""
        if self._since_refit >= self._refit_interval:
            return True
        d = self._gp.diagnostics()
        if d["n_theta"] == 0:
            return False
        if self._adapt_ref is None:
            self._adapt_ref = (d["loo_nlpd"], d["loo_coverage95"])
            return False
        ref_nlpd, ref_cov = self._adapt_ref
        return (d["loo_nlpd"] - ref_nlpd > self._adapt_nlpd_delta
                or ref_cov - d["loo_coverage95"] > self._adapt_cov_delta)

    def _adaptive_refit(self):
        y_t = self._transform_y(self._y)
        self._gp.fit_warm(self._X, y_t, n_restarts=self._warm_restarts,
                          noise_var=self._fit_noise_kwarg())
        self._since_refit = 0
        self._adapt_ref = None

    def tell_one(self, x_new, y_new, noise_var=None):
        """Add one observation with auto refit + periodic noise re-optimization.

        noise_var : float, optional — this observation's KNOWN noise variance
        in raw target units (opt-in; see the class docstring).
        """
        x_new = np.asarray(x_new, dtype=np.float64).ravel()
        y_new = float(y_new)

        if self._X is None:
            self._X = x_new.reshape(1, -1)
            self._y = np.array([y_new])
            self._append_noise(noise_var, 1)
            y_t = self._transform_y(self._y)
            self._gp.fit(self._X, y_t, n_restarts=self._n_restarts,
                         noise_var=self._fit_noise_kwarg())
            return

        self._X = np.vstack([self._X, x_new])
        self._y = np.append(self._y, y_new)
        self._append_noise(noise_var, 1)
        self._updates += 1
        self._noise_reopt_counter += 1

        if self._strategy == "full":
            y_t = self._transform_y(self._y)
            self._gp.fit(self._X, y_t, n_restarts=self._n_restarts,
                         noise_var=self._fit_noise_kwarg())
        elif self._strategy == "warm":
            y_t = self._transform_y(self._y)
            self._gp.fit_warm(self._X, y_t, n_restarts=self._warm_restarts,
                              noise_var=self._fit_noise_kwarg())
        elif self._strategy == "periodic":
            if self._updates % self._refit_interval == 0:
                y_t = self._transform_y(self._y)
                self._gp.fit_warm(self._X, y_t,
                                  n_restarts=self._warm_restarts,
                                  noise_var=self._fit_noise_kwarg())
            else:
                # Incremental rank-1 update reuses the stored transform params.
                self._gp.update(x_new, self._transform_y_single(y_new),
                                noise_var=self._noise_single_t(noise_var))
        elif self._strategy == "adaptive":
            self._gp.update(x_new, self._transform_y_single(y_new),
                            noise_var=self._noise_single_t(noise_var))
            self._since_refit += 1
            if self._adaptive_should_refit():
                self._adaptive_refit()
        else:  # none
            self._gp.update(x_new, self._transform_y_single(y_new),
                            noise_var=self._noise_single_t(noise_var))

        # With learn_noise=True, noise is re-optimized jointly during
        # fit_warm/fit calls — no separate grid search needed.

    def tell_batch(self, X_new, y_new, noise_var=None):
        """Add a batch of observations with ONE refit decision for the batch.

        This is the intended way to feed back the results of a parallel batch
        (``suggest_batch``): the target transform is applied once, all points
        enter via ONE block Cholesky update in C (O(q N^2) total, level-3
        BLAS; single points fall back to a rank-1 update), and at most
        one warm refit runs — instead of the per-point transform + refit
        bookkeeping that q separate :meth:`tell_one` calls would do.

        Refit semantics match :meth:`tell_one`: 'full'/'warm' refit once per
        call; 'periodic' refits when the cumulative update count crosses a
        multiple of ``refit_interval``; 'none' never refits.

        noise_var : array (q,), optional — the new observations' KNOWN noise
        variances in raw target units (opt-in; see the class docstring).
        """
        X_new = np.atleast_2d(np.asarray(X_new, dtype=np.float64))
        y_new = np.asarray(y_new, dtype=np.float64).ravel()
        q = len(y_new)
        if q == 0:
            return
        if self._X is None:
            self.tell(X_new, y_new, noise_var=noise_var)
            return

        self._X = np.vstack([self._X, X_new])
        self._y = np.append(self._y, y_new)
        self._append_noise(noise_var, q)
        prev = self._updates
        self._updates += q
        self._noise_reopt_counter += q

        def _new_noise_t():
            """The q new points' fixed noise terms in GP target space."""
            if self._y_noise is None:
                return None
            nv = self._y_noise[-q:]
            return nv / (self._y_std ** 2) if self._y_standardize else nv

        if self._strategy == "full":
            y_t = self._transform_y(self._y)
            self._gp.fit(self._X, y_t, n_restarts=self._n_restarts,
                         noise_var=self._fit_noise_kwarg())
        elif self._strategy == "warm":
            y_t = self._transform_y(self._y)
            self._gp.fit_warm(self._X, y_t, n_restarts=self._warm_restarts,
                              noise_var=self._fit_noise_kwarg())
        elif self._strategy == "periodic":
            crossed = (self._updates // self._refit_interval) \
                    > (prev // self._refit_interval)
            if crossed:
                y_t = self._transform_y(self._y)
                self._gp.fit_warm(self._X, y_t,
                                  n_restarts=self._warm_restarts,
                                  noise_var=self._fit_noise_kwarg())
            else:
                y_t = np.array([self._transform_y_single(v) for v in y_new])
                self._gp.update_batch(X_new, y_t, noise_var=_new_noise_t())
        elif self._strategy == "adaptive":
            y_t = np.array([self._transform_y_single(v) for v in y_new])
            self._gp.update_batch(X_new, y_t, noise_var=_new_noise_t())
            self._since_refit += q
            if self._adaptive_should_refit():
                self._adaptive_refit()
        else:  # none
            y_t = np.array([self._transform_y_single(v) for v in y_new])
            self._gp.update_batch(X_new, y_t, noise_var=_new_noise_t())

    def refit(self, n_restarts=None):
        """Force a full refit."""
        if self._X is not None:
            nr = n_restarts if n_restarts is not None else self._n_restarts
            y_t = self._transform_y(self._y)
            self._gp.fit(self._X, y_t, n_restarts=nr,
                         noise_var=self._fit_noise_kwarg())
            self._updates = 0
            self._since_refit = 0
            self._adapt_ref = None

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

    def suggest(self, f_best=None, acq="ei", bounds=None, pending=None):
        """Suggest next point using C-level Sobol screening + L-BFGS refinement.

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
        pending : array-like (P, d) or None
            Asynchronous BO: points already dispatched to workers but not yet
            evaluated. They are fantasized with the mean liar (posterior mean,
            which leaves the mean function unchanged and only shrinks the
            posterior variance — the GP-BUCB hallucination), the acquisition
            is optimized, and the fantasies are rolled back before returning.

        Returns
        -------
        x_next : ndarray, shape (d,)
            Suggested next evaluation point.
        """
        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))
        # Standardize f_best into the GP's internal target space.
        f_best_t = self._transform_y_single(f_best) if f_best is not None else 0.0

        if pending is None or len(pending) == 0:
            return self._optimize_ei(f_best_t, acq=acq, bounds=bounds)

        pending = np.atleast_2d(np.asarray(pending, dtype=np.float64))
        n_before = self._gp.n_train
        try:
            mu, _ = self._gp.predict(pending)
            # Mean liar (variance-only): fantasizing the posterior mean leaves
            # the mean elsewhere unchanged, so injecting all pending points in
            # one block update is exact — same result as sequential rank-1s.
            self._gp.update_batch(pending, mu)
            # KB incumbent: fantasies count as observations for EI's f_best,
            # otherwise EI stays positive at a pending point whose predicted
            # mean beats f_best (sigma -> 0 but mu < f_best) and re-picks it.
            f_best_t = min(f_best_t, float(np.min(mu)))
            return self._optimize_ei(f_best_t, acq=acq, bounds=bounds)
        finally:
            self._gp.truncate(n_before)

    def _optimize_ei(self, f_best_t, acq="ei", bounds=None):
        """Optimize EI for an *already standardized* f_best. Returns x_best."""
        d = self._n_dim
        if bounds is None:
            bounds = np.column_stack([np.zeros(d), np.ones(d)])

        lb = np.ascontiguousarray(bounds[:, 0], dtype=np.float64)
        ub = np.ascontiguousarray(bounds[:, 1], dtype=np.float64)
        x_best = np.empty(d, dtype=np.float64)

        if _HAS_C_EXT and acq == "ei":
            # All-in-C: screening + multi-start L-BFGS. Routed through
            # GP.optimize_ei (not the raw ctypes symbol) so the fit-failed
            # guard, bounds/scalar validation, and the C NAN sentinel
            # translation apply; the checks are O(D) per call.
            x_best, _ = self._gp.optimize_ei(
                lb, ub, f_best_t,
                n_candidates=self._n_sobol_candidates,
                n_local_starts=self._n_local_starts,
                max_lbfgs_iter=self._max_local_iters)
        else:
            # Fallback: batch evaluation in C, selection in Python
            X_cand = np.random.rand(self._n_sobol_candidates, d)
            X_cand = lb + X_cand * (ub - lb)
            ei = self._gp.acquisition_ei(X_cand, f_best_t)
            x_best = X_cand[np.argmax(ei)].copy()

        return x_best

    def _space_filling_point(self, bounds, existing, seed):
        return space_filling_point(self._n_dim, bounds, existing, seed)

    # ── Batch BO: Thompson sampling ──────────────────────────────

    def _suggest_batch_ts(self, batch_size, bounds, seed=None):
        """Thompson-sampling batch over a Sobol candidate set (marginal TS).

        Draw `batch_size` independent posterior samples and take the minimizer of
        each. Naturally diverse; no fantasy/rollback. Works in the GP's
        standardized target space (the target transform is monotone, so the
        minimizer is unchanged).

        Deterministic given the optimizer state: when ``seed`` is None it is
        derived from the constructor seed salt and a hash of the observed
        targets, so a call reproduces exactly, varies across BO iterations
        (the data grows), and decorrelates across study repetitions. Pass an
        explicit ``seed`` to override.
        """
        d = self._n_dim
        if bounds is None:
            bounds = np.column_stack([np.zeros(d), np.ones(d)])
        else:
            bounds = np.asarray(bounds, dtype=np.float64)
        lb, ub = bounds[:, 0], bounds[:, 1]

        s = self._derive_seed(seed)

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

    def _derive_seed(self, seed):
        """Resolve the per-call seed for a stochastic batch strategy.

        Explicit ``seed`` wins; otherwise derived from the constructor seed
        salt and a hash of the observed targets (see :func:`derive_seed`) —
        reproducible given the optimizer state, yet different across study
        repetitions that start from different initial designs.
        """
        return derive_seed(seed, self._seed, self._y, extra=self.n_train)

    def _candidate_pool(self, bounds, n, seed):
        """Sobol candidates in [lb, ub]; returns (X_cand, U) with U in [0,1]^d."""
        d = self._n_dim
        lb, ub = bounds[:, 0], bounds[:, 1]
        try:
            from scipy.stats.qmc import Sobol
            U = Sobol(d, scramble=True, seed=seed).random(int(n))
        except ImportError:
            U = np.random.default_rng(seed).random((int(n), d))
        return lb + U * (ub - lb), U

    # ── Batch BO: GP-BUCB (hallucinated LCB) ─────────────────────

    def _suggest_batch_bucb(self, batch_size, bounds, kappa):
        """GP-BUCB (Desautels et al. 2014): greedy LCB with hallucinated
        observations.

        Each pick minimizes LCB = mu - kappa*sigma (C-level optimizer), then a
        fantasy observation equal to the posterior MEAN is injected via a
        rank-1 update. The mean liar leaves the posterior mean function
        unchanged and only shrinks the variance — exactly the GP-BUCB
        hallucination — so subsequent picks are repelled by the reduced
        uncertainty, not by invented objective values. Rolled back at the end.

        ``kappa=None`` uses the GP-UCB-style growing schedule
        kappa_t = sqrt(2 log(t^2 pi^2 / (6 delta))), delta=0.1, t=n_train.
        """
        if kappa is None:
            t = max(int(self.n_train), 1)
            kappa = float(np.sqrt(2.0 * np.log(
                t * t * np.pi * np.pi / (6.0 * 0.1))))
        lb = np.ascontiguousarray(bounds[:, 0], dtype=np.float64)
        ub = np.ascontiguousarray(bounds[:, 1], dtype=np.float64)
        diag = float(np.linalg.norm(ub - lb)) or 1.0
        dup_tol = 1e-6 * diag

        batch = []
        n_before = self._gp.n_train
        try:
            for i in range(batch_size):
                x_next, _ = self._gp.optimize_lcb(
                    lb, ub, kappa=kappa,
                    n_candidates=self._n_sobol_candidates,
                    n_local_starts=self._n_local_starts,
                    max_lbfgs_iter=self._max_local_iters)
                if batch and min(float(np.linalg.norm(x_next - b))
                                 for b in batch) < dup_tol:
                    x_next = self._space_filling_point(bounds, batch, seed=i + 1)
                batch.append(x_next.copy())
                mu, _ = self._gp.predict(x_next.reshape(1, -1))
                self._gp.update(x_next, mu[0])   # mean liar: variance-only
        finally:
            self._gp.truncate(n_before)
        return batch

    # ── Batch BO: joint Thompson sampling (discrete candidate set) ──

    def _suggest_batch_ts_joint(self, batch_size, bounds, seed=None):
        """Joint TS: coherent draws from the JOINT posterior over a Sobol
        candidate set (uses the full covariance from C).

        Unlike the marginal 'ts' strategy the draws respect correlations
        between candidates, so nearby candidates move together and the
        batch diversity comes from genuine posterior structure. Cost is one
        O(N^2 M + N M^2) covariance + one O(M^3) Cholesky, M capped at 512.
        """
        s = self._derive_seed(seed)
        M = min(self._n_sobol_candidates, 512)
        X_cand, _ = self._candidate_pool(bounds, M, s)

        # Drop candidates that (nearly) coincide with training points:
        # re-picking an evaluated location wastes budget AND the resulting
        # near-duplicate rows ill-condition later refits (slow jitter retries).
        if self._X is not None and len(self._X) > 0:
            diag = float(np.linalg.norm(bounds[:, 1] - bounds[:, 0])) or 1.0
            d2 = ((X_cand[:, None, :] - self._X[None, :, :]) ** 2).sum(axis=2)
            keep = np.sqrt(d2.min(axis=1)) > 1e-3 * diag
            if keep.sum() >= max(batch_size, 8):
                X_cand = X_cand[keep]
                M = len(X_cand)

        mean, cov = self._gp.predict_full_cov(X_cand)
        # Adaptive jitter: the candidate covariance is often near-singular.
        scale = max(float(np.mean(np.diag(cov))), 1e-12)
        L_c = None
        for jit_mult in (1e-9, 1e-7, 1e-5, 1e-3):
            try:
                L_c = np.linalg.cholesky(cov + jit_mult * scale * np.eye(M))
                break
            except np.linalg.LinAlgError:
                continue
        rng = np.random.default_rng(s)
        if L_c is None:   # degenerate posterior — marginal fallback
            sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
            samples = mean[:, None] + sd[:, None] \
                * rng.standard_normal((M, batch_size))
        else:
            samples = mean[:, None] + L_c @ rng.standard_normal((M, batch_size))

        batch, chosen = [], set()
        for j in range(batch_size):
            for idx in np.argsort(samples[:, j]):
                if int(idx) not in chosen:
                    chosen.add(int(idx))
                    batch.append(X_cand[idx].copy())
                    break
        return batch

    # ── Batch BO: pathwise Thompson sampling (RFF) ────────────────

    def _suggest_batch_ts_rff(self, batch_size, bounds, seed=None,
                              n_features=256, refine_iters=15):
        """Pathwise TS (Wilson et al. 2020): draw coherent posterior FUNCTION
        samples via random Fourier features + pathwise conditioning, then
        minimize each path continuously (screening + coordinate refinement).

        Naturally diverse and asynchronous-friendly; no fantasy/rollback.
        One N x N solve per batch; path evaluations are O(F + N) each.
        """
        from .pathwise import PathwiseSampler
        s = self._derive_seed(seed)
        rng = np.random.default_rng(s)

        sampler = PathwiseSampler(self._gp, self._X, self._kernel,
                                  n_features=n_features, rng=rng)
        sampler.draw(batch_size)
        X_best = sampler.minimize_paths(
            bounds[:, 0], bounds[:, 1],
            n_candidates=min(self._n_sobol_candidates, 512),
            refine_iters=refine_iters, sobol_seed=s)

        diag = float(np.linalg.norm(bounds[:, 1] - bounds[:, 0])) or 1.0
        dup_tol = 1e-6 * diag
        batch = []
        for i, x in enumerate(X_best):
            if batch and min(float(np.linalg.norm(x - b)) for b in batch) < dup_tol:
                x = self._space_filling_point(bounds, batch, seed=i + 1)
            batch.append(np.asarray(x, dtype=np.float64).copy())
        return batch

    # ── Batch BO: local penalization ──────────────────────────────

    def _suggest_batch_lp(self, batch_size, f_best_t, bounds, seed=None,
                          lp_radius=None):
        """Local penalization (González et al. 2016): greedy argmax of EI
        times the soft Lipschitz exclusion penalty

            phi_j(x) = 0.5 * erfc( (mu_j - m - L*||x - x_j||) / (sqrt(2) s_j) )

        i.e. the probability that the minimizer can lie at distance ||x-x_j||
        from batch point x_j, given f(x_j) ~ N(mu_j, s_j^2), current best m,
        and a Lipschitz estimate L (max finite-difference slope of the
        posterior mean over the candidate pool). Promising picks (mu_j ~ m)
        get small exclusion balls; poor picks get big ones.

        One C-level batch EI evaluation + one predict over the Sobol pool;
        each pick then costs O(M) — the cheapest diversity mechanism here.
        Pass ``lp_radius`` to bypass the Lipschitz penalty and use a plain
        Gaussian repulsion of that radius (unit-cube units) instead; that
        fallback is also used when scipy is unavailable.
        """
        s = self._derive_seed(seed)
        M = self._n_sobol_candidates
        X_cand, U = self._candidate_pool(bounds, M, s)

        ei = self._gp.acquisition_ei(X_cand, f_best_t)

        erfc = None
        if lp_radius is None:
            try:
                from scipy.special import erfc
            except ImportError:
                pass

        if erfc is not None:
            mu, sd = self._gp.predict(X_cand)     # GP (transformed) space
            # Lipschitz estimate: max |dmu| / |dx| over random candidate
            # pairs (distances in unit-cube coordinates, like the penalty).
            rng = np.random.default_rng(s)
            perm = rng.permutation(M)
            dx = np.sqrt(((U - U[perm]) ** 2).sum(axis=1))
            ok = dx > 1e-9
            L = float(np.max(np.abs(mu - mu[perm])[ok] / dx[ok])) if ok.any() else 1.0
            L = max(L, 1e-4)

            penalty = np.ones(M)
            excluded = np.zeros(M, dtype=bool)
            batch = []
            for _ in range(batch_size):
                score = ei * penalty
                # Hard-exclude already-picked candidates: when mu_idx <= m
                # the Lipschitz exclusion ball is empty and greedy would
                # otherwise re-pick the same pool point.
                score[excluded] = -np.inf
                idx = int(np.argmax(score))
                excluded[idx] = True
                batch.append(X_cand[idx].copy())
                dist = np.sqrt(((U - U[idx][None, :]) ** 2).sum(axis=1))
                z = (mu[idx] - f_best_t - L * dist) \
                    / (np.sqrt(2.0) * max(sd[idx], 1e-9))
                penalty *= 0.5 * erfc(z)
            return batch

        # Fallback: plain Gaussian repulsion with a fixed/heuristic radius.
        r = lp_radius
        if r is None:
            ls = self._gp.get_lengthscales()
            active, _, x_range = self._gp.get_normalization()
            width = bounds[:, 1] - bounds[:, 0]
            ls_orig = ls * x_range if active else ls
            with np.errstate(divide="ignore", invalid="ignore"):
                ls_unit = ls_orig / np.where(width == 0.0, 1.0, width)
            r = float(np.clip(0.5 * np.median(ls_unit), 0.02, 0.2))

        penalty = np.ones(M)
        batch = []
        for _ in range(batch_size):
            idx = int(np.argmax(ei * penalty))
            batch.append(X_cand[idx].copy())
            d2 = ((U - U[idx][None, :]) ** 2).sum(axis=1)
            penalty *= 1.0 - np.exp(-d2 / (2.0 * r * r))
        return batch

    # ── Batch BO: greedy Monte-Carlo qEI over a candidate pool ────

    def _suggest_batch_qei(self, batch_size, f_best_t, bounds, seed=None,
                           pool_size=64, n_mc=128):
        """Greedy Monte-Carlo qEI on a discrete candidate pool.

        The joint-EI counterpart of the KB loop: draw coherent joint posterior
        samples over the top-EI candidates (one predict_full_cov + one
        Cholesky), then greedily add the point with the largest incremental

            qEI(S + {c}) = E[ max(f_best - min_{x in S+{c}} f(x), 0) ]

        estimated on shared sample paths. Greedy qEI is submodular, so this
        is a (1 - 1/e) approximation of the joint optimum over the pool —
        at a tiny fraction of the cost of optimizing q*D variables. Cost:
        one C EI sweep + one pool covariance + O(pool * n_mc * q) numpy.
        """
        s = self._derive_seed(seed)
        M = self._n_sobol_candidates
        X_cand, _ = self._candidate_pool(bounds, M, s)

        ei = self._gp.acquisition_ei(X_cand, f_best_t)
        P = min(max(pool_size, batch_size), M)
        top = np.argsort(ei)[::-1][:P]
        pool = X_cand[top]

        mean, cov = self._gp.predict_full_cov(pool)
        scale = max(float(np.mean(np.diag(cov))), 1e-12)
        L_c = None
        for jit in (1e-9, 1e-7, 1e-5, 1e-3):
            try:
                L_c = np.linalg.cholesky(cov + jit * scale * np.eye(P))
                break
            except np.linalg.LinAlgError:
                continue
        rng = np.random.default_rng(s)
        if L_c is None:
            sd = np.sqrt(np.maximum(np.diag(cov), 0.0))
            samples = mean[:, None] + sd[:, None] * rng.standard_normal((P, n_mc))
        else:
            samples = mean[:, None] + L_c @ rng.standard_normal((P, n_mc))

        cur_min = np.full(n_mc, np.inf)
        chosen = []
        for _ in range(batch_size):
            cand_min = np.minimum(samples, cur_min[None, :])      # (P, n_mc)
            qei = np.maximum(f_best_t - cand_min, 0.0).mean(axis=1)
            qei[chosen] = -np.inf
            j = int(np.argmax(qei))
            chosen.append(j)
            cur_min = np.minimum(cur_min, samples[j])
        return [pool[j].copy() for j in chosen]

    # ── Batch BO: Kriging Believer ───────────────────────────────

    def suggest_batch(self, batch_size, f_best=None, acq="ei", bounds=None,
                      strategy="kb", seed=None, kappa=2.0):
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
            ``batch_liar`` (EI + fantasy rank-1 updates, rollback at the end).
            ``"bucb"``: GP-BUCB — greedy LCB (mu - kappa*sigma, C-level
            optimizer) with hallucinated mean-liar updates that only shrink
            the variance; principled UCB-family batching.
            ``"ts"``: cheap *marginal* Thompson sampling over a Sobol candidate
            set (per-point mean/std, no correlations).
            ``"ts_joint"``: joint Thompson sampling — coherent draws from the
            full posterior covariance over the candidate set.
            ``"ts_rff"``: pathwise Thompson sampling — random-Fourier-feature
            posterior sample paths, each minimized continuously. The strongest
            TS variant; also the natural basis for asynchronous BO.
            ``"lp"``: local penalization (González-style Lipschitz exclusion
            balls) — one batch EI evaluation, greedy picks; cheapest option.
            ``"qei"``: greedy Monte-Carlo qEI over the top-EI candidate pool
            using coherent joint posterior samples (submodular greedy, so a
            (1-1/e) approximation of the joint optimum over the pool).
        seed : int or None
            Random seed for the stochastic strategies (Sobol scramble +
            posterior draws). When None, a seed is derived from the
            constructor-level seed salt and a hash of the observed targets:
            deterministic given the optimizer state, varying across BO
            iterations, and — unlike a size-derived seed — different across
            study repetitions that start from different initial designs.
            Ignored by the (deterministic) ``"kb"`` and ``"bucb"`` strategies.
        kappa : float or None
            Exploration weight for the ``"bucb"`` strategy (default 2.0);
            ``None`` selects the GP-UCB growing schedule.

        Returns
        -------
        batch : list of ndarray
            Batch of suggested points.
        """
        d = self._n_dim
        if bounds is None:
            bounds_arr = np.column_stack([np.zeros(d), np.ones(d)])
        else:
            bounds_arr = np.asarray(bounds, dtype=np.float64)

        if strategy == "ts":
            return self._suggest_batch_ts(batch_size, bounds, seed=seed)
        if strategy == "bucb":
            return self._suggest_batch_bucb(batch_size, bounds_arr, kappa)
        if strategy == "ts_joint":
            return self._suggest_batch_ts_joint(batch_size, bounds_arr,
                                                seed=seed)
        if strategy == "ts_rff":
            return self._suggest_batch_ts_rff(batch_size, bounds_arr,
                                              seed=seed)
        if strategy in ("lp", "qei"):
            fb = f_best
            if fb is None and self._y is not None:
                fb = float(np.min(self._y))
            fb_t = self._transform_y_single(fb) if fb is not None else 0.0
            if strategy == "lp":
                return self._suggest_batch_lp(batch_size, fb_t, bounds_arr,
                                              seed=seed)
            return self._suggest_batch_qei(batch_size, fb_t, bounds_arr,
                                           seed=seed)
        if strategy != "kb":
            raise ValueError(f"unknown batch strategy: {strategy!r}")

        if f_best is None and self._y is not None:
            f_best = float(np.min(self._y))

        bounds = bounds_arr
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
