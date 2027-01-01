"""Load the picobo shared library and define function signatures."""

import ctypes
import platform
from pathlib import Path

c_int = ctypes.c_int
c_double = ctypes.c_double
c_double_p = ctypes.POINTER(c_double)
c_int_p = ctypes.POINTER(c_int)
c_void_p = ctypes.c_void_p
c_char_p = ctypes.c_char_p


def _load_lib():
    suffix = {
        "Linux": ".so",
        "Darwin": ".dylib",
        "Windows": ".dll",
    }.get(platform.system(), ".so")


    pkg_dir = Path(__file__).parent
    lib_name = f"libpicobo{suffix}"
    candidates = [
        pkg_dir / lib_name,                       # installed wheel / install.sh
        pkg_dir / "lib" / lib_name,
        pkg_dir.parent.parent / "build" / lib_name,
    ]
    for path in candidates:
        if path.exists():
            return ctypes.CDLL(str(path))
    # Editable installs (pip install -e .): scikit-build-core leaves the shared
    # library under build/{wheel_tag}/ rather than beside these bindings. Search
    # the build tree as a last resort before the system loader.
    build_dir = pkg_dir.parent.parent / "build"
    if build_dir.is_dir():
        found = next(build_dir.rglob(lib_name), None)
        if found is not None:
            return ctypes.CDLL(str(found))
    # Fallback: system library path
    return ctypes.CDLL(lib_name)


_lib = _load_lib()

# ── Diagnostics struct ────────────────────────────────────────────
class GPDiagnostics(ctypes.Structure):
    _fields_ = [
        ("loo_rmse", c_double),
        ("loo_r2", c_double),
        ("loo_nlpd", c_double),
        ("loo_coverage95", c_double),
        ("loo_max_error", c_double),
        ("lml", c_double),
        ("condition_est", c_double),
        ("n_theta", c_int),
        ("ard_mode", c_int),
    ]


# ── k-fold CV result struct ───────────────────────────────────────
class GPKFoldResult(ctypes.Structure):
    _fields_ = [
        ("rmse", c_double),
        ("r2", c_double),
        ("nlpd", c_double),
        ("nlpd_joint", c_double),
        ("coverage95", c_double),
        ("max_error", c_double),
        ("k", c_int),
        ("n", c_int),
    ]


# ── Lifecycle ─────────────────────────────────────────────────────
_lib.gp_create.restype = c_void_p
_lib.gp_create.argtypes = [c_int, c_int]

_lib.gp_destroy.restype = None
_lib.gp_destroy.argtypes = [c_void_p]

# ── Configuration ─────────────────────────────────────────────────
_lib.gp_set_normalize.restype = None
_lib.gp_set_normalize.argtypes = [c_void_p, c_int]

# EXPERIMENTAL: opt-in acquisition screen K* cache
if hasattr(_lib, "gp_set_screen_cache"):
    _lib.gp_set_screen_cache.restype = None
    _lib.gp_set_screen_cache.argtypes = [c_void_p, c_int]
    _lib.gp_get_screen_cache.restype = c_int
    _lib.gp_get_screen_cache.argtypes = [c_void_p]

_lib.gp_set_noise.restype = None
_lib.gp_set_noise.argtypes = [c_void_p, c_double]

_lib.gp_set_learn_noise.restype = c_int
_lib.gp_set_learn_noise.argtypes = [c_void_p, c_int]

_lib.gp_get_noise_var.restype = c_double
_lib.gp_get_noise_var.argtypes = [c_void_p]

# ── Fixed per-point observation noise (optional; builds > 0.4.0.7) ─
# Guarded like the BLAS-thread symbols: an older libpicobo.so may not
# export these. engine.py raises a clear error when they are absent.
_HAS_NOISE_VECTOR = hasattr(_lib, "gp_set_noise_vector")
if _HAS_NOISE_VECTOR:
    _lib.gp_set_noise_vector.restype = c_int
    _lib.gp_set_noise_vector.argtypes = [c_void_p, c_double_p, c_int]

    _lib.gp_clear_noise_vector.restype = None
    _lib.gp_clear_noise_vector.argtypes = [c_void_p]

    _lib.gp_get_noise_vector.restype = c_int
    _lib.gp_get_noise_vector.argtypes = [c_void_p, c_double_p]

    _lib.gp_update_noisy.restype = c_double
    _lib.gp_update_noisy.argtypes = [c_void_p, c_double_p, c_double, c_double]

    _lib.gp_update_batch_noisy.restype = c_double
    _lib.gp_update_batch_noisy.argtypes = [c_void_p, c_double_p, c_double_p,
                                           c_double_p, c_int]

_lib.gp_set_use_cg.restype = None
_lib.gp_set_use_cg.argtypes = [c_void_p, c_int]

_lib.gp_set_fit_objective.restype = None
_lib.gp_set_fit_objective.argtypes = [c_void_p, c_int]

_lib.gp_set_restart_selection.restype = None
_lib.gp_set_restart_selection.argtypes = [c_void_p, c_int]

_lib.gp_set_warm_restarts.restype = None
_lib.gp_set_warm_restarts.argtypes = [c_void_p, c_int]

_lib.gp_set_adaptive_thresholds.restype = None
_lib.gp_set_adaptive_thresholds.argtypes = [c_void_p, c_double, c_double]

_lib.gp_set_theta.restype = None
_lib.gp_set_theta.argtypes = [c_void_p, c_double_p]

_lib.gp_get_theta.restype = None
_lib.gp_get_theta.argtypes = [c_void_p, c_double_p]

_lib.gp_set_theta_bounds.restype = None
_lib.gp_set_theta_bounds.argtypes = [c_void_p, c_double_p, c_double_p]

# ── ARD Mode ──────────────────────────────────────────────────────
_lib.gp_set_ard_mode.restype = c_int
_lib.gp_set_ard_mode.argtypes = [c_void_p, c_int]

_lib.gp_set_groups.restype = None
_lib.gp_set_groups.argtypes = [c_void_p, c_int_p, c_int]

_lib.gp_get_ard_mode.restype = c_int
_lib.gp_get_ard_mode.argtypes = [c_void_p]

_lib.gp_get_n_theta.restype = c_int
_lib.gp_get_n_theta.argtypes = [c_void_p]

_lib.gp_get_lengthscales.restype = None
_lib.gp_get_lengthscales.argtypes = [c_void_p, c_double_p]

# ── Prior ─────────────────────────────────────────────────────────
_lib.gp_set_prior.restype = None
_lib.gp_set_prior.argtypes = [c_void_p, c_double_p, c_double_p]

_lib.gp_clear_prior.restype = None
_lib.gp_clear_prior.argtypes = [c_void_p]

_lib.gp_set_dsp_prior.restype = None
_lib.gp_set_dsp_prior.argtypes = [c_void_p, c_double]

# ── Fitting ───────────────────────────────────────────────────────
_lib.gp_fit.restype = c_double
_lib.gp_fit.argtypes = [c_void_p, c_double_p, c_int, c_int, c_double_p, c_int]

_lib.gp_fit_warm.restype = c_double
_lib.gp_fit_warm.argtypes = [c_void_p, c_double_p, c_int, c_int, c_double_p]

_lib.gp_fit_warm_restarts.restype = c_double
_lib.gp_fit_warm_restarts.argtypes = [c_void_p, c_double_p, c_int, c_int,
                                      c_double_p, c_int]

_lib.gp_fit_warm_restarts_maxiter.restype = c_double
_lib.gp_fit_warm_restarts_maxiter.argtypes = [c_void_p, c_double_p, c_int,
                                              c_int, c_double_p, c_int, c_int,
                                              c_double, c_double]

_lib.gp_update.restype = c_double
_lib.gp_update.argtypes = [c_void_p, c_double_p, c_double]

_lib.gp_update_batch.restype = c_double
_lib.gp_update_batch.argtypes = [c_void_p, c_double_p, c_double_p, c_int]

_lib.gp_recompute.restype = c_int
_lib.gp_recompute.argtypes = [c_void_p]

_lib.gp_seed_rng.restype = None
_lib.gp_seed_rng.argtypes = [ctypes.c_uint]

# ── BLAS thread control (optional; present in builds >= 0.4.0.6) ───
# Guarded because an older libpicobo.so on a user's machine may not export
# these; the Python layer falls back to probing the BLAS directly.
if hasattr(_lib, "picobo_set_blas_threads"):
    _lib.picobo_set_blas_threads.restype = c_int
    _lib.picobo_set_blas_threads.argtypes = [c_int]
    _lib.picobo_get_blas_threads.restype = c_int
    _lib.picobo_get_blas_threads.argtypes = []
    _lib.picobo_can_control_blas_threads.restype = c_int
    _lib.picobo_can_control_blas_threads.argtypes = []

_lib.gp_truncate.restype = c_int
_lib.gp_truncate.argtypes = [c_void_p, c_int]

_lib.gp_ei_value_grad.restype = c_double
_lib.gp_ei_value_grad.argtypes = [c_void_p, c_double_p, c_double, c_double_p]

_lib.gp_set_refit_strategy.restype = None
_lib.gp_set_refit_strategy.argtypes = [c_void_p, c_int, c_int]

# ── Prediction ────────────────────────────────────────────────────
_lib.gp_predict.restype = None
_lib.gp_predict.argtypes = [c_void_p, c_double_p, c_int, c_double_p, c_double_p]

_lib.gp_predict_full_cov.restype = None
_lib.gp_predict_full_cov.argtypes = [c_void_p, c_double_p, c_int,
                                     c_double_p, c_double_p]

_lib.gp_get_normalization.restype = c_int
_lib.gp_get_normalization.argtypes = [c_void_p, c_double_p, c_double_p]

_lib.gp_predict_mean.restype = None
_lib.gp_predict_mean.argtypes = [c_void_p, c_double_p, c_int, c_double_p]

# ── Acquisition ───────────────────────────────────────────────────
_lib.gp_acquisition_ei.restype = c_int
_lib.gp_acquisition_ei.argtypes = [c_void_p, c_double_p, c_int, c_double, c_double_p]

# EXPERIMENTAL: batched EI value + gradient screen.
if hasattr(_lib, "gp_acquisition_ei_grad"):
    _lib.gp_acquisition_ei_grad.restype = c_int
    _lib.gp_acquisition_ei_grad.argtypes = [c_void_p, c_double_p, c_int,
                                            c_double, c_double_p, c_double_p]

# EXPERIMENTAL: two-stage EI optimizer.
if hasattr(_lib, "gp_optimize_ei_two_stage"):
    _lib.gp_optimize_ei_two_stage.restype = c_double
    _lib.gp_optimize_ei_two_stage.argtypes = [c_void_p, c_double_p, c_double_p,
                                              c_double, c_int, c_int, c_int,
                                              c_int, c_int, c_double_p]

# EXPERIMENTAL: batched posterior + gradients.
if hasattr(_lib, "gp_posterior_grad_batch"):
    _lib.gp_posterior_grad_batch.restype = c_int
    _lib.gp_posterior_grad_batch.argtypes = [c_void_p, c_double_p, c_int,
                                             c_double_p, c_double_p,
                                             c_double_p, c_double_p]

_lib.gp_acquisition_lcb.restype = c_int
_lib.gp_acquisition_lcb.argtypes = [c_void_p, c_double_p, c_int, c_double, c_double_p]

_lib.gp_acquisition_pi.restype = c_int
_lib.gp_acquisition_pi.argtypes = [c_void_p, c_double_p, c_int, c_double, c_double_p]

# ── Diagnostics ───────────────────────────────────────────────────
_lib.gp_loo_diagnostics.restype = GPDiagnostics
_lib.gp_loo_diagnostics.argtypes = [c_void_p]

_lib.gp_neg_lml.restype = c_double
_lib.gp_neg_lml.argtypes = [c_void_p, c_double_p]

_lib.gp_neg_lml_grad.restype = c_double
_lib.gp_neg_lml_grad.argtypes = [c_void_p, c_double_p, c_double_p]

_lib.gp_neg_lpl.restype = c_double
_lib.gp_neg_lpl.argtypes = [c_void_p, c_double_p]

_lib.gp_neg_lpl_grad.restype = c_double
_lib.gp_neg_lpl_grad.argtypes = [c_void_p, c_double_p, c_double_p]

_lib.gp_kfold_diagnostics.restype = GPKFoldResult
_lib.gp_kfold_diagnostics.argtypes = [c_void_p, c_int, ctypes.c_uint]

# ── Info ──────────────────────────────────────────────────────────
_lib.gp_get_n_train.restype = c_int
_lib.gp_get_n_train.argtypes = [c_void_p]

_lib.gp_get_n_dim.restype = c_int
_lib.gp_get_n_dim.argtypes = [c_void_p]

_lib.gp_version.restype = c_char_p
_lib.gp_version.argtypes = []

# ── Acquisition/noise optimization (merged from former picobo2/_lib2) ──

# gp_optimize_ei
_lib.gp_optimize_ei.argtypes = [
    c_void_p, c_double_p, c_double_p, c_double,
    c_int, c_int, c_int, c_double_p,
]
_lib.gp_optimize_ei.restype = c_double

# gp_optimize_ei_sampler (explicit screening sampler: 0=sobol 1=halton
# 2=uniform 3=lhs)
_lib.gp_optimize_ei_sampler.argtypes = [
    c_void_p, c_double_p, c_double_p, c_double,
    c_int, c_int, c_int, c_int, c_double_p,
]
_lib.gp_optimize_ei_sampler.restype = c_double

# gp_optimize_lcb
_lib.gp_optimize_lcb.argtypes = [
    c_void_p, c_double_p, c_double_p, c_double,
    c_int, c_int, c_int, c_double_p,
]
_lib.gp_optimize_lcb.restype = c_double

# gp_optimize_noise
_lib.gp_optimize_noise.argtypes = [
    c_void_p,     # model
    c_double_p,   # noise_grid (NULL for default)
    c_int,        # n_grid (0 for default)
    c_int,        # n_restarts
]
_lib.gp_optimize_noise.restype = c_double

# gp_optimize_noise_fast
_lib.gp_optimize_noise_fast.argtypes = [c_void_p]
_lib.gp_optimize_noise_fast.restype = c_double


_lib2 = _lib
