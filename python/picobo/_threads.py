"""BLAS thread-count control for picoBO.

picoBO targets small evaluation budgets (N < ~500). For those matrix sizes an
OpenBLAS left at its default — one thread per core — spends more time launching
and synchronizing threads than doing arithmetic, so a fit can be *slower* on a
big machine than on a laptop, while also monopolizing cores that are often
shared with the simulations being optimized. See ``dev/notes`` benchmarks.

This module gives picoBO a small, **size-aware** default: it picks the BLAS
thread count from the training-set size N at each fit, capped well below the
core count. The policy is:

    N < 128   -> 2 threads
    N >= 128  -> 4 threads     (hard cap; further capped to os.cpu_count())

The cap is a small constant, deliberately *not* scaled to the core count.
Benchmarks on both a 14-core and a 104-core machine put the single-process knee
at ~4 threads for picoBO's target regime (N < ~500): going from 1->2->4 threads
is a clear win, and 4->16 is flat (and eventually *worse* once threads exceed
cores). Using every core is consistently the slowest option. See the "BLAS
threads" section of the README and dev/notes for the measurements.

Parallel benchmarking (many BO loops at once, one per process) is the opposite
regime: there BLAS threads from different processes contend for the same cores,
and total throughput is maximized at **1 thread per process** (measured ~4-6x
faster than 4 threads/process at full core utilization). Set
``PICOBO_NUM_THREADS=1`` (or OMP_NUM_THREADS=1) in each worker for that case.

Override precedence (highest first), resolved once at import:

    1. PICOBO_NUM_THREADS   picoBO-specific. An integer pins that many threads
                            for every picoBO fit; the literal "auto" (default)
                            selects the size-aware policy above.
    2. OPENBLAS_NUM_THREADS / OMP_NUM_THREADS
                            If either is set (and PICOBO_NUM_THREADS is not),
                            picoBO leaves the BLAS thread count exactly as the
                            user/cluster configured it and does nothing.
    3. (nothing set)        the size-aware policy, applied automatically.

At runtime the same choices are available programmatically::

    picobo.set_blas_threads(1)        # pin 1 thread
    picobo.set_blas_threads("auto")   # (re)enable the size-aware policy
    picobo.get_blas_threads()         # -> dict describing the current state

Isolation note: numpy and scipy bundle their *own* separate OpenBLAS libraries,
so changing picoBO's BLAS thread count does not affect their threading.
"""

import os

from ._lib import _lib

# Size-aware policy tiers: (N_upper_exclusive, threads). Last tier is the cap.
# Floor is 2 (never 1): in a full BO loop the acquisition-optimization step
# inherits the fit's thread count, and a 1-thread fit starves it, making the
# whole loop slower than 2 threads. The cap (_MAX_TIER_THREADS) is a small
# constant, not scaled to core count -- the knee is at ~4 on machines of very
# different sizes.
_TIERS = ((128, 2),)
_MAX_TIER_THREADS = 4

_MODE = "auto"          # "auto" | "fixed" | "external"
_FIXED_N = None         # thread count when _MODE == "fixed"
_LAST_APPLIED = None    # last value actually pushed to the BLAS (dedupe)
_CPU_COUNT = os.cpu_count() or 1


# ── low-level setter/getter resolution ────────────────────────────────────────
def _resolve_backend():
    """Return (setter, getter) callables controlling the linked BLAS, or
    (None, None) if the thread count cannot be controlled.

    Primary path: the picobo_set_blas_threads forwarder compiled into
    libpicobo (builds >= 0.4.0.6), which always targets the exact BLAS picoBO
    linked. Fallback for older shared libraries: probe the process for an
    OpenBLAS thread-control symbol via ctypes.
    """
    if hasattr(_lib, "picobo_set_blas_threads"):
        def _set(n):
            return bool(_lib.picobo_set_blas_threads(int(n)))

        def _get():
            return int(_lib.picobo_get_blas_threads())
        if _lib.picobo_can_control_blas_threads():
            return _set, _get

    # Fallback: locate an OpenBLAS set/get pair already loaded in the process.
    import ctypes
    candidates = []
    try:
        candidates.append(ctypes.CDLL(None))               # RTLD_DEFAULT
    except OSError:
        pass
    try:
        import glob
        import scipy_openblas32  # type: ignore
        libs = sorted(glob.glob(os.path.join(
            scipy_openblas32.get_lib_dir(), "libscipy_openblas.*")))
        if libs:
            candidates.append(ctypes.CDLL(libs[0]))
    except Exception:
        pass
    for lib in candidates:
        for prefix in ("scipy_openblas", "openblas"):
            setter = getattr(lib, prefix + "_set_num_threads", None)
            getter = getattr(lib, prefix + "_get_num_threads", None)
            if setter is not None and getter is not None:
                setter.argtypes = [ctypes.c_int]
                setter.restype = None
                getter.argtypes = []
                getter.restype = ctypes.c_int

                def _set(n, _s=setter):
                    _s(int(n))
                    return True

                def _get(_g=getter):
                    return int(_g())
                return _set, _get
    return None, None


_set_threads, _get_threads = _resolve_backend()


def _controllable():
    return _set_threads is not None


def auto_threads_for_n(n):
    """Thread count the size-aware policy would choose for a fit at size ``n``."""
    threads = _MAX_TIER_THREADS
    for upper, t in _TIERS:
        if n < upper:
            threads = t
            break
    return max(1, min(threads, _CPU_COUNT))


def _push(n):
    """Apply ``n`` threads to the BLAS, skipping redundant calls."""
    global _LAST_APPLIED
    if not _controllable():
        return
    n = max(1, min(int(n), _CPU_COUNT))
    if n != _LAST_APPLIED:
        _set_threads(n)
        _LAST_APPLIED = n


def apply_for_n(n):
    """Set the BLAS thread count appropriate for a fit at size ``n``.

    Called by the fitting routines before entering the C fit. Honors the mode
    resolved at import: size-aware in "auto", constant in "fixed", untouched in
    "external".
    """
    if _MODE == "auto":
        _push(auto_threads_for_n(n))
    elif _MODE == "fixed":
        _push(_FIXED_N)
    # "external": leave the BLAS exactly as configured outside picoBO.


# ── public API ────────────────────────────────────────────────────────────────
def set_blas_threads(n):
    """Control how many BLAS threads picoBO uses.

    Parameters
    ----------
    n : int or "auto"
        A positive integer pins that many threads for every subsequent picoBO
        fit. The string ``"auto"`` (re)enables the size-aware policy, which
        chooses the count from the training-set size N at each fit.

    Returns
    -------
    int or None
        The thread count applied immediately (for an integer ``n``), or None
        when switching to ``"auto"`` (the count is then chosen per fit). Returns
        None as well if the linked BLAS's thread count cannot be controlled at
        runtime (in which case use the OPENBLAS_NUM_THREADS env var instead).
    """
    global _MODE, _FIXED_N
    if isinstance(n, str):
        if n.lower() != "auto":
            raise ValueError(f"set_blas_threads: expected a positive int or "
                             f"'auto', got {n!r}")
        _MODE = "auto"
        return None
    n = int(n)
    if n < 1:
        raise ValueError(f"set_blas_threads: thread count must be >= 1, got {n}")
    _MODE = "fixed"
    _FIXED_N = n
    if not _controllable():
        return None
    _push(n)
    return _LAST_APPLIED


def get_blas_threads():
    """Return a dict describing the current BLAS threading state.

    Keys: ``mode`` ("auto" / "fixed" / "external"), ``current`` (threads the
    BLAS reports now, or None if unknown), ``fixed`` (the pinned count when
    mode is "fixed"), ``controllable`` (whether picoBO can set the count),
    ``cpu_count``, and ``policy`` (human-readable tier description).
    """
    current = None
    if _controllable():
        try:
            current = _get_threads()
        except Exception:
            current = None
    tiers = ", ".join(f"N<{u}:{t}" for u, t in _TIERS)
    return {
        "mode": _MODE,
        "current": current,
        "fixed": _FIXED_N if _MODE == "fixed" else None,
        "controllable": _controllable(),
        "cpu_count": _CPU_COUNT,
        "policy": f"{tiers}, else {_MAX_TIER_THREADS} (capped to cpu_count)",
    }


def _init_from_env():
    """Resolve the threading mode once, from the environment. See module docs."""
    global _MODE, _FIXED_N
    picobo_env = os.environ.get("PICOBO_NUM_THREADS")
    if picobo_env is not None and picobo_env.strip() != "":
        val = picobo_env.strip()
        if val.lower() == "auto":
            _MODE = "auto"
        else:
            try:
                _FIXED_N = max(1, int(val))
                _MODE = "fixed"
                _push(_FIXED_N)
            except ValueError:
                # Unparseable value: fall back to the size-aware default.
                _MODE = "auto"
        return
    # No picoBO-specific override: respect an explicit BLAS/OMP setting if the
    # user/cluster made one, otherwise apply the size-aware default.
    if os.environ.get("OPENBLAS_NUM_THREADS") or os.environ.get("OMP_NUM_THREADS"):
        _MODE = "external"
    else:
        _MODE = "auto"
        # Apply a conservative baseline immediately so any BLAS work before the
        # first fit (e.g. the import-time numerics self-check) is not spread
        # across every core. Per-fit calls refine this by N.
        _push(auto_threads_for_n(0))


_init_from_env()
