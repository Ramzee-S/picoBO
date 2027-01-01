"""Thin ctypes wrapper around the picobo C library."""

import ctypes
import warnings

import numpy as np
from . import _lib
from ._threads import apply_for_n

#: Hard upper limit on the input dimension (mirrors GP_MAX_DIM in picobo.h).
MAX_DIM = 50
#: Dimension from which a quality warning is emitted at model creation.
WARN_DIM = 20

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


def _validate_fit_xy(X, y, n_dim):
    """Convert and validate ``(X, y)`` at the ctypes boundary for a fit call.

    Returns ``(X, y, N)`` as contiguous float64 (``X`` Fortran-order,
    ``y`` C-order). Raises ``ValueError`` on a shape mismatch or a
    non-finite entry. The C layer takes ``N`` from ``X.shape[0]`` and
    reads ``y`` as a bare pointer, so a shorter ``y`` would be read past
    its end (out-of-bounds); and a NaN/Inf in ``X``/``y`` would propagate
    silently into every prediction. Both are rejected here.
    """
    X = np.asfortranarray(X, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64).ravel()
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (N, n_dim); got shape {X.shape}")
    N, D = X.shape
    if D != n_dim:
        raise ValueError(f"X has {D} columns, expected n_dim={n_dim}")
    if y.shape[0] != N:
        raise ValueError(
            f"y has length {y.shape[0]}, expected {N} "
            f"(one target per row of X)")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values (NaN or Inf)")
    if not np.all(np.isfinite(y)):
        raise ValueError("y contains non-finite values (NaN or Inf)")
    return X, y, N


def _as_test_matrix(X, n_dim, name="X_test", check_finite=True):
    """Convert and validate a test/candidate matrix at the ctypes boundary.

    The prediction and acquisition C entry points take the point count from
    ``X.shape[0]`` and read ``n_dim`` columns per row straight from the array
    pointer. Without this guard a 1-D input of shape ``(n_dim,)`` is misread as
    ``n_dim`` points, and a matrix with the wrong column count causes the C
    layer to read past the buffer (out-of-bounds) and return plausible garbage.
    Both are rejected here so malformed input becomes a ``ValueError`` rather
    than an unsafe native read.

    The shape/column checks are O(1) (integer comparisons on ``X.shape``) and
    free relative to the C work. ``check_finite`` (a full O(M*n_dim) scan) is on
    by default to match :func:`_validate_fit_xy`; it is still negligible beside
    the O(N^2 * M) prediction cost, but callers on trusted internal paths may
    pass ``check_finite=False``.
    """
    X = np.asfortranarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D (M, n_dim={n_dim}); got shape {X.shape}. "
            f"For a single point use X.reshape(1, -1).")
    if X.shape[1] != n_dim:
        raise ValueError(
            f"{name} has {X.shape[1]} columns, expected n_dim={n_dim}")
    if check_finite and not np.all(np.isfinite(X)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return X


def _as_theta_vector(v, n_theta, name):
    """Convert and validate a length-``n_theta`` parameter vector for C.

    ``gp_set_theta``/``gp_set_theta_bounds``/``gp_set_prior`` all ``memcpy``
    exactly ``n_theta`` doubles from the passed pointer, so a shorter array is
    an out-of-bounds read. Enforce the exact length and finiteness here.
    """
    v = np.ascontiguousarray(v, dtype=np.float64).ravel()
    if v.size != n_theta:
        raise ValueError(
            f"{name} has length {v.size}, expected n_theta={n_theta}")
    if not np.all(np.isfinite(v)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return v


def _as_bounds(lb, ub, n_dim):
    """Convert and validate acquisition-optimizer bounds (each length n_dim)."""
    lb = np.ascontiguousarray(lb, dtype=np.float64).ravel()
    ub = np.ascontiguousarray(ub, dtype=np.float64).ravel()
    if lb.size != n_dim or ub.size != n_dim:
        raise ValueError(
            f"bounds must each have length n_dim={n_dim}; "
            f"got lb={lb.size}, ub={ub.size}")
    if not np.all(np.isfinite(lb)) or not np.all(np.isfinite(ub)):
        raise ValueError("bounds contain non-finite values (NaN or Inf)")
    if np.any(ub < lb):
        raise ValueError("each upper bound must be >= its lower bound")
    return lb, ub


def _as_finite_scalar(x, name):
    """Validate a scalar that flows into C as a double: finite float."""
    x = float(x)
    if not np.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x}")
    return x


def _as_variance(x, name, strict=False):
    """Validate a variance/scale scalar: finite and >= 0 (> 0 if strict)."""
    x = _as_finite_scalar(x, name)
    if x < 0.0 or (strict and x == 0.0):
        raise ValueError(
            f"{name} must be {'> 0' if strict else '>= 0'}, got {x}")
    return x


def _as_count(x, name, minimum):
    """Validate an integer count that flows into C loop/allocation sizes."""
    n = int(x)
    if n != x:
        raise ValueError(f"{name} must be an integer, got {x!r}")
    if n < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {n}")
    return n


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
        Input dimensionality. Hard limit 1-50 (``ValueError`` outside);
        a ``UserWarning`` is emitted from 20 up, where small-budget GP-BO
        surrogate quality degrades (consider isotropic/grouped ARD).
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

    Notes
    -----
    Per-point observation noise (opt-in): when each observation's noise
    variance is KNOWN (e.g. from replicate measurements), pass it as
    ``fit(X, y, noise_var=array)`` — the stochastic-kriging / FixedNoiseGP
    pattern. See :meth:`set_noise_vector`. The default remains a single
    scalar (homoscedastic) noise.
    """

    def __init__(self, n_dim, kernel="rbf", noise=1e-6, ard_mode="full",
                 learn_noise=False):
        n_dim = int(n_dim)
        if n_dim < 1 or n_dim > MAX_DIM:
            raise ValueError(
                f"n_dim={n_dim} is outside the supported range "
                f"[1, {MAX_DIM}]. picoBO targets low-dimensional problems "
                f"at small evaluation budgets; beyond D={MAX_DIM} GP-BO in "
                f"this regime is not meaningfully better than random search."
            )
        if n_dim >= WARN_DIM:
            warnings.warn(
                f"n_dim={n_dim}: picoBO's surrogate quality degrades for "
                f"D >= {WARN_DIM} at small evaluation budgets (full-ARD "
                f"lengthscales become poorly identified). Consider "
                f"ard_mode='isotropic' or 'grouped', and interpret results "
                f"with care.",
                UserWarning,
                stacklevel=2,
            )
        if kernel not in KERNELS:
            raise ValueError(
                f"kernel must be one of {sorted(KERNELS)}, got {kernel!r}")
        if ard_mode not in ARD_MODES:
            raise ValueError(
                f"ard_mode must be one of {sorted(ARD_MODES)}, "
                f"got {ard_mode!r}")
        noise = _as_variance(noise, "noise")
        kernel_id = KERNELS[kernel]
        self._ptr = _c.gp_create(c_int(n_dim), c_int(kernel_id))
        if not self._ptr:
            raise MemoryError("Failed to create GP model")
        self._n_dim = n_dim
        self._learn_noise = bool(learn_noise)
        # Usability state: set True by a failed fit/update (Cholesky sentinel),
        # which then makes predict/acquisition raise until a successful (re)fit.
        self._fit_failed = False
        # Staleness state: set True when a parameter setter (set_theta,
        # set_noise, ...) changes the model AFTER data were fitted, so the
        # cached decomposition no longer matches the parameters. Predictions
        # and acquisitions raise until recompute() or a (re)fit.
        self._stale = False
        _c.gp_set_noise(self._ptr, c_double(noise))
        if ard_mode != "full":
            _c.gp_set_ard_mode(self._ptr, c_int(ARD_MODES[ard_mode]))
        if learn_noise:
            if _c.gp_set_learn_noise(self._ptr, c_int(1)) != 0:
                raise MemoryError(
                    "picobo.GP: could not allocate the learn_noise "
                    "hyperparameter arrays")

    def __del__(self):
        if hasattr(self, "_ptr") and self._ptr:
            _c.gp_destroy(self._ptr)
            self._ptr = None

    # ── Configuration ─────────────────────────────────────────

    def set_normalize(self, normalize=True):
        """Enable/disable input X normalization to [0,1]^D."""
        _c.gp_set_normalize(self._ptr, c_int(1 if normalize else 0))

    def set_screen_cache(self, enable=True):
        """EXPERIMENTAL: enable the acquisition screen K* cache.

        When on, the C suggest paths (:meth:`optimize_ei`,
        :meth:`optimize_lcb`, :meth:`optimize_ei_two_stage`) reuse the
        static candidate set's cross-kernel across calls, appending one
        row per new training point instead of rebuilding the O(N*M*D)
        kernel matrix every call. Deterministic samplers only
        ('sobol'/'halton'; other samplers silently use the uncached
        path). Results are bit-identical to the uncached path for
        Matern kernels and ARD RBF; the isotropic-RBF BLAS path may
        differ by ~1 ulp on appended rows. Default off.

        Experimental: may change or be removed.
        """
        _c.gp_set_screen_cache(self._ptr, c_int(1 if enable else 0))

    @property
    def screen_cache_enabled(self):
        """EXPERIMENTAL: whether the screen K* cache is enabled."""
        return bool(_c.gp_get_screen_cache(self._ptr))

    def set_noise(self, noise_var):
        """Set the scalar observation-noise variance.

        On a fitted model this invalidates the cached decomposition: call
        :meth:`recompute` (or re-fit) before predicting.
        """
        noise_var = _as_variance(noise_var, "noise_var")
        _c.gp_set_noise(self._ptr, c_double(noise_var))
        self._mark_params_changed()

    # ── Fixed per-point observation noise (opt-in) ────────────
    # Stochastic-kriging / FixedNoiseGP pattern: a KNOWN variance per
    # training point (e.g. from replicate measurements), added to the
    # scalar `noise` on the kernel diagonal. Composes with learn_noise
    # (the learned scalar becomes a global nugget on top). Off by
    # default; the scalar-noise behavior is unchanged unless used.

    @staticmethod
    def _require_noise_vector_support():
        if not _lib._HAS_NOISE_VECTOR:
            raise RuntimeError(
                "This libpicobo build does not support per-point noise "
                "(gp_set_noise_vector missing) — rebuild the C library.")

    def _noise_vector_arg(self, noise_var, n_expected):
        """Validate a per-point noise array → contiguous float64 or raise."""
        self._require_noise_vector_support()
        nv = np.ascontiguousarray(noise_var, dtype=np.float64).ravel()
        if n_expected is not None and nv.size != n_expected:
            raise ValueError(
                f"noise_var has length {nv.size}, expected {n_expected} "
                f"(one variance per training point)")
        if not np.all(np.isfinite(nv)) or np.any(nv < 0.0):
            raise ValueError("noise_var entries must be finite and >= 0")
        return nv

    def set_noise_vector(self, noise_var):
        """Set fixed per-point observation-noise variances (opt-in).

        ``noise_var`` (length N) is ADDED per-point to the scalar ``noise``
        on the kernel diagonal — the FixedNoiseGP / stochastic-kriging
        pattern for known replicate variances. Entry i corresponds to
        training point i of the next :meth:`fit` (usually pass
        ``noise_var=`` to :meth:`fit` directly instead). ``None`` clears.
        With ``learn_noise=True`` the learned scalar acts as a global
        nugget on top of the fixed variances.
        """
        if noise_var is None:
            self.clear_noise_vector()
            return
        nv = self._noise_vector_arg(noise_var, None)
        ret = _c.gp_set_noise_vector(self._ptr, _ptr(nv), c_int(nv.size))
        if ret != 0:
            raise ValueError("gp_set_noise_vector rejected the input")
        self._mark_params_changed()

    def clear_noise_vector(self):
        """Remove the fixed per-point noise vector (back to scalar-only)."""
        if _lib._HAS_NOISE_VECTOR:
            _c.gp_clear_noise_vector(self._ptr)
            self._mark_params_changed()

    def get_noise_vector(self):
        """Active per-point noise terms (length ``n_train``), or ``None``."""
        if not _lib._HAS_NOISE_VECTOR:
            return None
        n = self.n_train
        out = np.zeros(max(n, 1), dtype=np.float64)
        got = _c.gp_get_noise_vector(self._ptr, _ptr(out))
        return out[:n] if got else None

    @property
    def has_noise_vector(self):
        return (bool(_lib._HAS_NOISE_VECTOR)
                and _c.gp_get_noise_vector(self._ptr, None) > 0)

    def set_learn_noise(self, flag=True):
        """Enable/disable joint noise optimization in L-BFGS.

        When enabled, appends log(σn) to the theta vector and optimizes
        it jointly with kernel hyperparameters. A LogNormal(-6, 1.5) prior
        on σn² prevents noise from drifting on noiseless data.

        Raises ``MemoryError`` if the resized hyperparameter arrays could
        not be allocated; the model (native and Python state) is unchanged.
        On a fitted model a successful change invalidates the cached
        decomposition: call :meth:`recompute` (or re-fit) before predicting.
        """
        if _c.gp_set_learn_noise(self._ptr, c_int(1 if flag else 0)) != 0:
            raise MemoryError(
                "picobo.GP.set_learn_noise: could not allocate the resized "
                "hyperparameter arrays; the model is unchanged."
            )
        changed = self._learn_noise != bool(flag)
        self._learn_noise = bool(flag)
        if changed:
            self._mark_params_changed()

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
        """Set the hyperparameter vector (log-space, length ``n_theta``).

        On a fitted model this invalidates the cached decomposition: call
        :meth:`recompute` (or re-fit) before predicting.
        """
        theta = _as_theta_vector(theta, self.n_theta, "theta")
        _c.gp_set_theta(self._ptr, _ptr(theta))
        self._mark_params_changed()

    def get_theta(self):
        n = _c.gp_get_n_theta(self._ptr)
        theta = np.empty(n, dtype=np.float64)
        _c.gp_get_theta(self._ptr, _ptr(theta))
        return theta

    def set_theta_bounds(self, lower, upper):
        lower = _as_theta_vector(lower, self.n_theta, "lower")
        upper = _as_theta_vector(upper, self.n_theta, "upper")
        if np.any(upper < lower):
            raise ValueError("each theta upper bound must be >= its lower bound")
        _c.gp_set_theta_bounds(self._ptr, _ptr(lower), _ptr(upper))

    # ── ARD Mode ──────────────────────────────────────────────

    def set_ard_mode(self, mode, groups=None):
        """Set ARD mode. For 'grouped', pass groups as list of lists."""
        if mode not in ARD_MODES:
            raise ValueError(
                f"ard_mode must be one of {sorted(ARD_MODES)}, got {mode!r}")
        if groups is not None:
            n_groups = len(groups)
            dim_to_group = np.zeros(self._n_dim, dtype=np.int32)
            for g, dims in enumerate(groups):
                for d in dims:
                    if not (0 <= d < self._n_dim):
                        raise ValueError(
                            f"group dimension index {d} out of range "
                            f"[0, {self._n_dim})")
                    dim_to_group[d] = g
            _c.gp_set_groups(self._ptr, _ptr_int(dim_to_group), c_int(n_groups))
        ret = _c.gp_set_ard_mode(self._ptr, c_int(ARD_MODES[mode]))
        if ret != 0:
            raise ValueError(f"Failed to set ARD mode '{mode}' (groups not set?)")
        self._mark_params_changed()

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
        mean = _as_theta_vector(mean, self.n_theta, "prior mean")
        var = _as_theta_vector(var, self.n_theta, "prior var")
        if np.any(var <= 0.0):
            raise ValueError("prior var entries must be > 0")
        _c.gp_set_prior(self._ptr, _ptr(mean), _ptr(var))

    def clear_prior(self):
        _c.gp_clear_prior(self._ptr)

    def set_dsp_prior(self, sigma=1.0):
        sigma = _as_variance(sigma, "sigma", strict=True)
        _c.gp_set_dsp_prior(self._ptr, c_double(sigma))

    # ── Fitting ───────────────────────────────────────────────

    # Sentinels returned by the C layer (GP_FIT_FAIL_* in picobo.h):
    # -1e20 = numerical failure (a non-positive-definite kernel matrix that
    # jitter could not rescue); -2e20 = allocation failure while growing the
    # model, which leaves the previous fit UNCHANGED and therefore raises
    # MemoryError instead of poisoning the model.
    _FIT_FAIL_SENTINEL = -1e20
    _FIT_OOM_SENTINEL = -2e20

    def _record_fit_result(self, lml, where):
        """Track usability from a fit/update return value and warn on failure.

        A finite log-marginal-likelihood above the C failure sentinels means
        the factorization succeeded. The OOM sentinel (allocation failure;
        the C layer leaves the previous fit unchanged) raises ``MemoryError``
        without touching the usability flag. Any other sentinel or non-finite
        value means the Cholesky failed (a singular kernel matrix that jitter
        could not rescue): the model is marked not-usable and any later
        predict/acquisition call raises (see :meth:`_raise_if_fit_failed`)
        until a successful (re)fit. Returns ``lml`` unchanged so callers keep
        their existing return contract.
        """
        # The sentinels are EXACT constants returned by the C layer (both are
        # exactly representable doubles), so match them by equality: a
        # genuine, catastrophically negative finite LML (e.g. an update
        # against a degenerate target transform early in a run can yield
        # ~-1e21) is a successful factorization, not a C failure code, and
        # must not be misclassified as OOM / numerical failure. (Bug fixed
        # post-0.4.0.12: `<=` here turned such fits into spurious
        # MemoryErrors.)
        if lml == self._FIT_OOM_SENTINEL:
            raise MemoryError(
                f"picobo.GP.{where}: could not allocate memory to grow the "
                "model. The previous fit (if any) is unchanged and remains "
                "usable."
            )
        # Any completed fit/update attempt supersedes parameter staleness
        # (the decomposition was rebuilt from the current parameters, whether
        # or not the factorization succeeded).
        self._stale = False
        if not np.isfinite(lml) or lml == self._FIT_FAIL_SENTINEL:
            self._fit_failed = True
            warnings.warn(
                f"picobo.GP.{where}: Cholesky decomposition failed; the model "
                "is not usable and predict/acquisition calls will raise until a "
                "successful (re)fit. This usually means a numerically singular "
                "kernel matrix -- try a larger `noise`, fewer near-duplicate "
                "points, or input normalization.",
                RuntimeWarning, stacklevel=3,
            )
        else:
            self._fit_failed = False
        return lml

    def _raise_if_fit_failed(self):
        """Guard predict/acquisition: refuse to run on a numerically-failed model.

        Only a fit/update that hit the Cholesky sentinel sets this state; a
        never-fitted model is left alone (its behavior is unchanged), so this
        turns a silently unusable model (which would return garbage) into a
        clear error without affecting valid flows.
        """
        if self._fit_failed:
            raise RuntimeError(
                "picobo.GP: the last fit/update failed numerically (singular "
                "kernel matrix), so this model cannot produce valid "
                "predictions. Re-fit with a larger `noise`, fewer near-duplicate "
                "points, or input normalization before predicting."
            )
        self._raise_if_stale()

    def _raise_if_stale(self):
        """Guard against a silently inconsistent cached decomposition.

        Parameter setters (``set_theta``, ``set_noise``, ``set_noise_vector``,
        ``clear_noise_vector``, ``set_learn_noise``, ``set_ard_mode``) change
        the model WITHOUT rebuilding the fitted Cholesky decomposition, so a
        fitted model would otherwise combine new parameters with a
        decomposition built under the old ones. Rather than returning such
        internally inconsistent predictions, the model raises here until
        :meth:`recompute` or a (re)fit rebuilds the decomposition.
        """
        if self._stale:
            raise RuntimeError(
                "picobo.GP: model parameters were changed after fitting "
                "(set_theta/set_noise/set_noise_vector/set_learn_noise/"
                "set_ard_mode), so the cached decomposition is stale. Call "
                "recompute() or re-fit before predicting."
            )

    def _mark_params_changed(self):
        """Called by parameter setters: invalidate the fit if data exist."""
        if self.n_train > 0:
            self._stale = True

    def fit(self, X, y, n_restarts=3, noise_var=None):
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
        noise_var : array (N,), optional
            Fixed per-point observation-noise variances (opt-in; see
            :meth:`set_noise_vector`). Added per-point to the scalar
            ``noise`` on the kernel diagonal. ``None`` (default) keeps
            the current setting — scalar-only unless a vector was set.

        Returns
        -------
        float
            The log marginal likelihood at the fitted hyperparameters.
        """
        n_restarts = _as_count(n_restarts, "n_restarts", 0)
        X, y, N = _validate_fit_xy(X, y, self._n_dim)
        D = self._n_dim
        if noise_var is not None:
            self.set_noise_vector(self._noise_vector_arg(noise_var, N))
        apply_for_n(N)
        lml = _c.gp_fit(self._ptr, _ptr(X), c_int(N), c_int(D),
                        _ptr(y), c_int(n_restarts))
        return self._record_fit_result(lml, "fit")

    def fit_adaptive(self, X, y, n_restarts=3):
        """Fit with adaptive restart count: fewer restarts at large N.

        At small N (<50) restarts are cheap so we use the full count
        (at least 3). As N grows each restart gets expensive, so we reduce: at most 2
        restarts below N = 150, 1 restart from N = 150, none from N = 300.
        Quality is preserved because with enough data the likelihood
        landscape has fewer local optima.
        """
        n_restarts = _as_count(n_restarts, "n_restarts", 0)
        X, y, N = _validate_fit_xy(X, y, self._n_dim)
        D = self._n_dim

        if N < 50:
            nr = max(n_restarts, 3)
        elif N < 150:
            nr = min(n_restarts, 2)
        elif N < 300:
            nr = 1
        else:
            nr = 0  # single start — at large N the landscape is well-behaved

        apply_for_n(N)
        lml = _c.gp_fit(self._ptr, _ptr(X), c_int(N), c_int(D),
                        _ptr(y), c_int(nr))
        return self._record_fit_result(lml, "fit_adaptive")

    def fit_warm(self, X, y, n_restarts=1, noise_var=None, max_iter=None,
                 factr=0.0, pgtol=0.0):
        """Refit hyperparameters warm-started from the current solution.

        Cheaper than :meth:`fit` when the data has changed only slightly
        (e.g. one point added). With ``n_restarts > 1``, the extra restarts
        start from random points within the theta bounds so a long sequence
        of warm refits cannot stay trapped in a stale local optimum
        (``theta_init_heuristic`` is never re-run either way). Optional
        ``noise_var`` (length N) sets fixed per-point noise as in
        :meth:`fit`.

        ``max_iter`` caps the L-BFGS-B iterations per restart. Default
        ``None`` uses the standard warm-refit cap (50). A small value (e.g.
        5) drives the *amortized* refit policy: warm-started from the
        one-step-stale theta, a few iterations track the optimum, so a
        bounded refit can run every suggest instead of a full refit every
        ``refit_interval`` tells. ``factr``/``pgtol`` (only honored together
        with ``max_iter``) loosen the L-BFGS-B convergence tolerances for
        such tracking refits; <= 0 keeps the standard quality tolerances
        (1e4 / 1e-6). Returns the log marginal likelihood.
        """
        n_restarts = _as_count(n_restarts, "n_restarts", 0)
        X, y, N = _validate_fit_xy(X, y, self._n_dim)
        D = self._n_dim
        if noise_var is not None:
            self.set_noise_vector(self._noise_vector_arg(noise_var, N))
        apply_for_n(N)
        if max_iter is not None:
            max_iter = _as_count(max_iter, "max_iter", 1)
            nr = n_restarts if n_restarts >= 1 else 1
            lml = _c.gp_fit_warm_restarts_maxiter(
                self._ptr, _ptr(X), c_int(N), c_int(D), _ptr(y),
                c_int(nr), c_int(max_iter),
                c_double(float(factr)), c_double(float(pgtol)))
        elif n_restarts <= 1:
            lml = _c.gp_fit_warm(self._ptr, _ptr(X), c_int(N), c_int(D),
                                 _ptr(y))
        else:
            lml = _c.gp_fit_warm_restarts(self._ptr, _ptr(X), c_int(N),
                                          c_int(D), _ptr(y), c_int(n_restarts))
        return self._record_fit_result(lml, "fit_warm")

    def update(self, x_new, y_new, noise_var=0.0):
        """Add one observation via a rank-1 Cholesky update (O(N^2)).

        Keeps the current hyperparameters; use :meth:`fit` or :meth:`fit_warm`
        to re-optimize them. Optional ``noise_var`` (scalar, opt-in) is the
        new point's fixed per-point noise term (see :meth:`set_noise_vector`).
        Returns the updated log marginal likelihood.
        """
        # A rank-1 update extends the existing decomposition, so it must not
        # run on one that no longer matches the parameters.
        self._raise_if_stale()
        x_new = np.ascontiguousarray(x_new, dtype=np.float64).ravel()
        if x_new.size != self._n_dim:
            raise ValueError(
                f"x_new has {x_new.size} entries, expected n_dim={self._n_dim}")
        if not np.isfinite(x_new).all() or not np.isfinite(float(y_new)):
            raise ValueError("x_new / y_new contain non-finite values")
        nv = float(noise_var)
        if nv != 0.0:
            if not np.isfinite(nv) or nv < 0.0:
                raise ValueError("noise_var must be finite and >= 0")
            self._require_noise_vector_support()
            lml = _c.gp_update_noisy(self._ptr, _ptr(x_new),
                                     c_double(float(y_new)), c_double(nv))
        else:
            lml = _c.gp_update(self._ptr, _ptr(x_new), c_double(float(y_new)))
        return self._record_fit_result(lml, "update")

    def update_batch(self, X_new, y_new, noise_var=None):
        """Add several observations via successive rank-1 updates.

        Optional ``noise_var`` (length B, opt-in) gives each new point's
        fixed per-point noise term (see :meth:`set_noise_vector`).
        """
        self._raise_if_stale()
        X_new, y_new, B = _validate_fit_xy(X_new, y_new, self._n_dim)
        if noise_var is not None:
            nv = self._noise_vector_arg(noise_var, B)
            lml = _c.gp_update_batch_noisy(self._ptr, _ptr(X_new),
                                           _ptr(y_new), _ptr(nv), c_int(B))
        else:
            lml = _c.gp_update_batch(self._ptr, _ptr(X_new), _ptr(y_new),
                                     c_int(B))
        return self._record_fit_result(lml, "update_batch")

    def recompute(self):
        """Rebuild the decomposition from the CURRENT parameters and data.

        Required after :meth:`set_theta` / :meth:`set_noise` /
        :meth:`set_noise_vector` / :meth:`set_learn_noise` /
        :meth:`set_ard_mode` on a fitted model. On success the model is
        fully consistent again. If the factorization fails, the standard
        numerical-failure policy applies: a ``RuntimeWarning`` is emitted
        and predict/acquisition calls raise until a successful
        :meth:`recompute` or (re)fit.
        """
        if _c.gp_recompute(self._ptr) != 0:
            self._fit_failed = True
            warnings.warn(
                "picobo.GP.recompute: Cholesky decomposition failed with the "
                "current parameters; the model is not usable and "
                "predict/acquisition calls will raise until a successful "
                "recompute() or (re)fit. This usually means a numerically "
                "singular kernel matrix -- try a larger `noise`, fewer "
                "near-duplicate points, or input normalization.",
                RuntimeWarning, stacklevel=2,
            )
        else:
            self._fit_failed = False
        self._stale = False

    def truncate(self, n):
        """Roll the training set back to its first ``n`` points and rebuild.

        Undoes fantasy rank-1 :meth:`update` calls (batch acquisition) without a
        full re-fit: keeps the current hyperparameters and ``y_mean``, so it is
        cheaper than :meth:`fit` and introduces no hyperparameter drift.
        """
        # Truncation reuses the existing Cholesky factor, so it must not run
        # on a decomposition that no longer matches the parameters.
        self._raise_if_stale()
        return _c.gp_truncate(self._ptr, c_int(int(n)))

    def set_refit_strategy(self, strategy, interval=5):
        strategies = {"full": 0, "warm": 1, "none": 2, "periodic": 3,
                      "adaptive": 4}
        if strategy not in strategies:
            raise ValueError(
                f"strategy must be one of {sorted(strategies)}, "
                f"got {strategy!r}")
        interval = _as_count(interval, "interval", 1)
        _c.gp_set_refit_strategy(self._ptr,
                                 c_int(strategies[strategy]),
                                 c_int(interval))

    def set_adaptive_thresholds(self, nlpd_delta=0.2, cov_delta=0.15):
        """Degradation thresholds for the 'adaptive' refit strategy.

        Relative to the LOO diagnostics measured after the last refit, an
        early warm refit triggers when ``loo_nlpd`` worsens by more than
        ``nlpd_delta`` OR ``loo_coverage95`` drops by more than
        ``cov_delta``; the ``interval`` from :meth:`set_refit_strategy`
        remains the periodic fallback ceiling. Monitoring costs one O(N^3)
        inverse per update (sub-ms at N~100, ~10 ms at N~500).
        """
        _c.gp_set_adaptive_thresholds(self._ptr, c_double(nlpd_delta),
                                      c_double(cov_delta))

    def set_warm_restarts(self, n_restarts):
        """Restarts for the C-level automatic refit policy's warm refits. FAST
        (multiplies the warm-refit cost by ~n; still milliseconds at BO-loop
        sizes).

        Applies to the 'warm'/'periodic' refit strategies triggered from
        :meth:`update` (see :meth:`set_refit_strategy`). Default 1 (pure
        warm start); values > 1 add random escape restarts so theta cannot
        stay trapped in a stale local optimum. The Python-side counterpart
        for explicit refits is ``fit_warm(..., n_restarts=...)``.
        """
        _c.gp_set_warm_restarts(self._ptr,
                                c_int(_as_count(n_restarts, "n_restarts", 0)))

    def set_fit_objective(self, objective):
        """Choose the hyperparameter fitting objective.

        ``"lml"`` (default, FAST) is Type-II maximum likelihood — the fast
        path used by all benchmarks. ``"loo"`` is the LOO pseudo-likelihood
        (Rasmussen & Williams 5.4.2) — more robust under kernel
        misspecification, but its gradient costs one N x N matrix multiply
        per lengthscale parameter: near-LML cost with
        ``ard_mode="isotropic"``/``"grouped"`` (FAST), **SLOW with full ARD**
        (one gemm per dimension per gradient evaluation — intended for
        offline fitting, not fast BO loops).
        """
        objectives = {"lml": 0, "loo": 1}
        if objective not in objectives:
            raise ValueError(
                f"objective must be one of {sorted(objectives)}, "
                f"got {objective!r}")
        _c.gp_set_fit_objective(self._ptr, c_int(objectives[objective]))

    def set_restart_selection(self, mode):
        """Choose how multi-restart fits pick the winning restart. FAST.

        ``"nlml"`` (default) keeps the restart with the best objective
        value. ``"loo"`` keeps the restart with the lowest LOO NLPD —
        restarts are still optimized on the fitting objective with analytic
        gradients; only the winner is chosen by cross-validation (one extra
        O(N^3) inverse per restart — cheap; safe inside the BO loop).
        """
        modes = {"nlml": 0, "loo": 1}
        if mode not in modes:
            raise ValueError(
                f"mode must be one of {sorted(modes)}, got {mode!r}")
        _c.gp_set_restart_selection(self._ptr, c_int(modes[mode]))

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
        self._raise_if_fit_failed()
        X_test = _as_test_matrix(X_test, self._n_dim)
        M = X_test.shape[0]
        mean = np.empty(M, dtype=np.float64)
        std = np.empty(M, dtype=np.float64)
        _c.gp_predict(self._ptr, _ptr(X_test), c_int(M),
                      _ptr(mean), _ptr(std))
        return mean, std

    def predict_mean(self, X_test):
        """Posterior mean only (faster than :meth:`predict` when std is unused)."""
        self._raise_if_fit_failed()
        X_test = _as_test_matrix(X_test, self._n_dim)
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
        self._raise_if_fit_failed()
        X_test = _as_test_matrix(X_test, self._n_dim)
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

    @staticmethod
    def _check_acq_status(ret, where):
        """Map a GP_STATUS_* return to the documented failure policy.

        A resource failure raises ``MemoryError`` instead of surfacing a
        plausible-looking (formerly all-zero) acquisition surface.
        """
        if ret == 0:
            return
        if ret == -2:   # GP_STATUS_ENOMEM
            raise MemoryError(
                f"picobo.GP.{where}: could not allocate the native "
                "evaluation workspace")
        raise RuntimeError(
            f"picobo.GP.{where}: native evaluation failed (invalid "
            "arguments or no successful fit)")

    def acquisition_ei(self, X_cand, f_best):
        self._raise_if_fit_failed()
        X_cand = _as_test_matrix(X_cand, self._n_dim, name="X_cand")
        f_best = _as_finite_scalar(f_best, "f_best")
        M = X_cand.shape[0]
        ei = np.empty(M, dtype=np.float64)
        if M == 0:
            return ei
        ret = _c.gp_acquisition_ei(self._ptr, _ptr(X_cand), c_int(M),
                                   c_double(f_best), _ptr(ei))
        self._check_acq_status(ret, "acquisition_ei")
        return ei

    def acquisition_ei_grad(self, X_cand, f_best):
        """EXPERIMENTAL: batched EI values AND analytic gradients.

        One BLAS-3 pass over all ``M`` candidates (2 dtrsm + 2 dgemm in C).
        Returns ``(ei, grad)`` where ``ei`` has shape ``(M,)`` and ``grad``
        has shape ``(M, n_dim)`` — ``grad[m]`` is ``d(EI)/dx`` at candidate
        ``m`` in the original input space. Values match
        :meth:`acquisition_ei`; per-point gradients match
        :meth:`ei_value_grad`. Cost is ~2x a value-only screen.

        Experimental: may change or be removed.
        """
        self._raise_if_fit_failed()
        X_cand = _as_test_matrix(X_cand, self._n_dim, name="X_cand")
        f_best = _as_finite_scalar(f_best, "f_best")
        M = X_cand.shape[0]
        ei = np.empty(M, dtype=np.float64)
        grad = np.empty((M, self._n_dim), dtype=np.float64, order="F")
        if M == 0:
            return ei, grad
        ret = _c.gp_acquisition_ei_grad(self._ptr, _ptr(X_cand), c_int(M),
                                        c_double(f_best), _ptr(ei), _ptr(grad))
        self._check_acq_status(ret, "acquisition_ei_grad")
        return ei, grad

    def posterior_grad_batch(self, X_test):
        """EXPERIMENTAL: batched posterior mean/std AND their gradients.

        One BLAS-3 pass over all ``M`` points. Returns
        ``(mu, std, dmu, dstd)`` with shapes ``(M,)``, ``(M,)``,
        ``(M, n_dim)``, ``(M, n_dim)`` — gradients are w.r.t. ``x`` in the
        original input space, with ``dstd = 0`` where ``std < 1e-12``.
        This is the modular screening primitive: acquisition scores
        (UCB potentials, sigma-gradient exploration credits, ...) can be
        assembled from these in NumPy without further C changes.

        Experimental: may change or be removed.
        """
        self._raise_if_fit_failed()
        X_test = _as_test_matrix(X_test, self._n_dim, name="X_test")
        M = X_test.shape[0]
        mu = np.empty(M, dtype=np.float64)
        std = np.empty(M, dtype=np.float64)
        dmu = np.empty((M, self._n_dim), dtype=np.float64, order="F")
        dstd = np.empty((M, self._n_dim), dtype=np.float64, order="F")
        if M == 0:
            return mu, std, dmu, dstd
        ret = _c.gp_posterior_grad_batch(self._ptr, _ptr(X_test), c_int(M),
                                         _ptr(mu), _ptr(std), _ptr(dmu),
                                         _ptr(dstd))
        self._check_acq_status(ret, "posterior_grad_batch")
        return mu, std, dmu, dstd

    def ei_value_grad(self, x, f_best):
        """Expected Improvement and its analytical gradient at a single point.

        Returns ``(ei, grad)`` where ``grad`` is ``d(EI)/dx`` (shape ``(n_dim,)``)
        in the original input space.
        """
        self._raise_if_fit_failed()
        x = np.ascontiguousarray(x, dtype=np.float64).ravel()
        if x.size != self._n_dim:
            raise ValueError(
                f"x has {x.size} entries, expected n_dim={self._n_dim}")
        if not np.all(np.isfinite(x)):
            raise ValueError("x contains non-finite values (NaN or Inf)")
        f_best = _as_finite_scalar(f_best, "f_best")
        grad = np.empty(x.size, dtype=np.float64)
        ei = _c.gp_ei_value_grad(self._ptr, _ptr(x), c_double(f_best),
                                 _ptr(grad))
        return ei, grad

    #: Screening samplers for :meth:`optimize_ei` (GP_ACQ_SAMPLER_* in C).
    ACQ_SAMPLERS = {"sobol": 0, "halton": 1, "uniform": 2, "lhs": 3}

    def optimize_ei(self, lb, ub, f_best, n_candidates=2048,
                    n_local_starts=5, max_lbfgs_iter=20, sampler="sobol"):
        """Maximize EI in C (candidate screening + multi-start L-BFGS-B).

        ``sampler`` picks the screening sequence ('sobol' default, 'halton',
        'uniform', 'lhs'); all are deterministic — the candidate set is the
        same on every call. ``n_local_starts=0`` returns the screening
        argmin (no refinement). Returns ``(x_best, ei_best)``.
        """
        self._raise_if_fit_failed()
        lb, ub = _as_bounds(lb, ub, self._n_dim)
        f_best = _as_finite_scalar(f_best, "f_best")
        n_candidates = _as_count(n_candidates, "n_candidates", 1)
        n_local_starts = _as_count(n_local_starts, "n_local_starts", 0)
        max_lbfgs_iter = _as_count(max_lbfgs_iter, "max_lbfgs_iter", 0)
        x_best = np.empty(self._n_dim, dtype=np.float64)
        try:
            samp = self.ACQ_SAMPLERS[sampler]
        except KeyError:
            raise ValueError(
                f"sampler must be one of {sorted(self.ACQ_SAMPLERS)}, "
                f"got {sampler!r}") from None
        val = _c.gp_optimize_ei_sampler(self._ptr, _ptr(lb), _ptr(ub),
                                        c_double(f_best),
                                        c_int(n_candidates),
                                        c_int(n_local_starts),
                                        c_int(max_lbfgs_iter), c_int(samp),
                                        _ptr(x_best))
        if np.isnan(val):
            # Arguments were validated above, so NAN means the C optimizer
            # could not allocate its candidate buffers.
            raise MemoryError("gp_optimize_ei: candidate allocation failed")
        return x_best, val

    def optimize_ei_two_stage(self, lb, ub, f_best, n_candidates=4096,
                              n_stage2=256, n_local_starts=5,
                              max_lbfgs_iter=20, sampler="sobol"):
        """EXPERIMENTAL: two-stage EI maximization in C.

        Stage 1 screens ``n_candidates`` quasi-random points by posterior
        MEAN only (skips the O(N^2 M) triangular solve), stage 2 evaluates
        full EI on the ``n_stage2`` lowest-mean candidates (clamped to the
        screen size) and refines from the top ``n_local_starts`` with
        L-BFGS-B. Deterministic candidate sets, like :meth:`optimize_ei`.
        Returns ``(x_best, ei_best)``.

        Experimental: may change or be removed.
        """
        self._raise_if_fit_failed()
        lb, ub = _as_bounds(lb, ub, self._n_dim)
        f_best = _as_finite_scalar(f_best, "f_best")
        n_candidates = _as_count(n_candidates, "n_candidates", 1)
        n_stage2 = _as_count(n_stage2, "n_stage2", 1)
        n_local_starts = _as_count(n_local_starts, "n_local_starts", 0)
        max_lbfgs_iter = _as_count(max_lbfgs_iter, "max_lbfgs_iter", 0)
        x_best = np.empty(self._n_dim, dtype=np.float64)
        try:
            samp = self.ACQ_SAMPLERS[sampler]
        except KeyError:
            raise ValueError(
                f"sampler must be one of {sorted(self.ACQ_SAMPLERS)}, "
                f"got {sampler!r}") from None
        val = _c.gp_optimize_ei_two_stage(self._ptr, _ptr(lb), _ptr(ub),
                                          c_double(f_best),
                                          c_int(n_candidates),
                                          c_int(n_stage2),
                                          c_int(n_local_starts),
                                          c_int(max_lbfgs_iter), c_int(samp),
                                          _ptr(x_best))
        if np.isnan(val):
            # Arguments were validated above, so NAN means the C optimizer
            # could not allocate its candidate buffers.
            raise MemoryError(
                "gp_optimize_ei_two_stage: candidate allocation failed")
        return x_best, val

    def optimize_lcb(self, lb, ub, kappa=2.0, n_candidates=2048,
                     n_local_starts=5, max_lbfgs_iter=20):
        """Minimize LCB(x) = mu - kappa*sigma in C. Returns ``(x_best, lcb_best)``."""
        self._raise_if_fit_failed()
        lb, ub = _as_bounds(lb, ub, self._n_dim)
        kappa = _as_finite_scalar(kappa, "kappa")
        n_candidates = _as_count(n_candidates, "n_candidates", 1)
        n_local_starts = _as_count(n_local_starts, "n_local_starts", 0)
        max_lbfgs_iter = _as_count(max_lbfgs_iter, "max_lbfgs_iter", 0)
        x_best = np.empty(self._n_dim, dtype=np.float64)
        val = _c.gp_optimize_lcb(self._ptr, _ptr(lb), _ptr(ub),
                                 c_double(kappa),
                                 c_int(n_candidates), c_int(n_local_starts),
                                 c_int(max_lbfgs_iter), _ptr(x_best))
        if np.isnan(val):
            raise MemoryError("gp_optimize_lcb: candidate allocation failed")
        return x_best, val

    def acquisition_lcb(self, X_cand, kappa=2.0):
        self._raise_if_fit_failed()
        X_cand = _as_test_matrix(X_cand, self._n_dim, name="X_cand")
        kappa = _as_finite_scalar(kappa, "kappa")
        M = X_cand.shape[0]
        lcb = np.empty(M, dtype=np.float64)
        if M == 0:
            return lcb
        ret = _c.gp_acquisition_lcb(self._ptr, _ptr(X_cand), c_int(M),
                                    c_double(kappa), _ptr(lcb))
        self._check_acq_status(ret, "acquisition_lcb")
        return lcb

    def acquisition_pi(self, X_cand, f_best):
        self._raise_if_fit_failed()
        X_cand = _as_test_matrix(X_cand, self._n_dim, name="X_cand")
        f_best = _as_finite_scalar(f_best, "f_best")
        M = X_cand.shape[0]
        pi = np.empty(M, dtype=np.float64)
        if M == 0:
            return pi
        ret = _c.gp_acquisition_pi(self._ptr, _ptr(X_cand), c_int(M),
                                   c_double(f_best), _ptr(pi))
        self._check_acq_status(ret, "acquisition_pi")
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

    def diagnostics_kfold(self, k=5, seed=0):
        """Exact k-fold CV at the current hyperparameters — no refits. FAST.

        Uses the block leave-one-out identity on the cached kernel inverse:
        one O(N^3) inverse plus k small Choleskys of size N/k. ``k`` is
        clamped to ``[2, N]``; ``k = N`` reproduces :meth:`diagnostics`
        exactly. The fold assignment is a seeded shuffle, so results are
        deterministic for a given ``seed``. ``nlpd`` uses per-point marginal
        variances (comparable across k and to ``loo_nlpd``); ``nlpd_joint``
        scores each fold under its full joint Gaussian (per-point average) —
        the two coincide at ``k = N``.
        """
        res = _c.gp_kfold_diagnostics(self._ptr, c_int(int(k)),
                                      ctypes.c_uint(int(seed)))
        return {
            "rmse": res.rmse,
            "r2": res.r2,
            "nlpd": res.nlpd,
            "nlpd_joint": res.nlpd_joint,
            "coverage95": res.coverage95,
            "max_error": res.max_error,
            "k": res.k,
            "n": res.n,
        }

    def neg_lml(self, theta):
        theta = _as_theta_vector(theta, self.n_theta, "theta")
        return _c.gp_neg_lml(self._ptr, _ptr(theta))

    def neg_lml_grad(self, theta):
        theta = _as_theta_vector(theta, self.n_theta, "theta")
        grad = np.empty(self.n_theta, dtype=np.float64)
        val = _c.gp_neg_lml_grad(self._ptr, _ptr(theta), _ptr(grad))
        return val, grad

    def neg_lpl(self, theta):
        """Negative LOO pseudo-likelihood (with theta priors) at ``theta``."""
        theta = _as_theta_vector(theta, self.n_theta, "theta")
        return _c.gp_neg_lpl(self._ptr, _ptr(theta))

    def neg_lpl_grad(self, theta):
        """Value and analytic gradient (R&W eq. 5.13) of the negative LPL."""
        theta = _as_theta_vector(theta, self.n_theta, "theta")
        grad = np.empty(self.n_theta, dtype=np.float64)
        val = _c.gp_neg_lpl_grad(self._ptr, _ptr(theta), _ptr(grad))
        return val, grad

    @property
    def n_train(self):
        return _c.gp_get_n_train(self._ptr)
