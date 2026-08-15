"""Runtime numerics self-check.

Some BLAS builds have a buggy Cholesky (``dpotrf`` / ``dpotrs``) that returns
``info == 0`` but produces incorrect factors. picoBO's log-marginal-likelihood,
its gradient, and the whole hyperparameter fit run through these routines, so a
bad BLAS could return wrong results without any error. This module runs a tiny,
deterministic GP computation at import time and raises if the result disagrees
with an independently verified reference value — turning a silent correctness
failure into a clear one.

Set ``PICOBO_SKIP_BLAS_CHECK=1`` to skip the check (not recommended).
"""

import os

# Negative log-marginal-likelihood of the deterministic problem defined in
# ``verify_numerics``. Cross-checked to 12 digits against an independent NumPy
# computation with a correct BLAS. It depends only on the GP math, not on the
# machine, so it is portable.
#
# The problem uses N=24 points on purpose: a buggy Cholesky can still return the
# *correct* result for very small matrices and only go wrong for larger ones, so
# a tiny check could miss it. A known-bad BLAS yields ~6.77 here vs the correct
# 4.44 -- comfortably outside the tolerance.
_REFERENCE_NLML = 4.441910015096
_TOLERANCE = 1e-3

_checked = False


def verify_numerics(force=False):
    """Check picoBO against a known-good reference; raise on a broken BLAS.

    Runs once per process (cached). Pass ``force=True`` to re-run. Raises
    ``RuntimeError`` if the computed log-marginal-likelihood is wrong, which
    almost always indicates a broken BLAS/LAPACK Cholesky.
    """
    global _checked
    if _checked and not force:
        return
    if os.environ.get("PICOBO_SKIP_BLAS_CHECK") and not force:
        _checked = True
        return

    import numpy as np
    from .engine import GP

    # Fully deterministic design (closed-form additive-recurrence, no RNG) so
    # the reference value is reproducible across NumPy versions and machines.
    N, D = 24, 3
    generators = np.array([0.7548776662, 0.5698402910, 0.4301597090])
    idx = np.arange(1, N + 1)[:, None]
    X = (idx * generators[None, :]) % 1.0
    y = np.sum((X - 0.5) ** 2, axis=1) + 0.1 * np.cos(3.0 * X[:, 0])

    gp = GP(n_dim=D, kernel="matern52", noise=1e-3, ard_mode="isotropic")
    gp.fit(X, y, n_restarts=0)
    nlml = gp.neg_lml(np.array([np.log(0.4), np.log(1.0)]))

    _checked = True

    if not np.isfinite(nlml) or abs(nlml - _REFERENCE_NLML) > _TOLERANCE:
        raise RuntimeError(
            "picoBO numerics self-check FAILED: log-marginal-likelihood is "
            f"{nlml:.6f}, expected {_REFERENCE_NLML:.6f}.\n"
            "\n"
            "The linked BLAS/LAPACK returned a wrong Cholesky (dpotrf/dpotrs) -- "
            "a bug present in some OpenBLAS builds (e.g. Ubuntu's system "
            "OpenBLAS 0.3.20). The fix is to rebuild picoBO against a known-good "
            "OpenBLAS. Two easy options:\n"
            "\n"
            "  1) Use a conda-forge OpenBLAS environment, then reinstall:\n"
            "         conda install -c conda-forge openblas\n"
            "         pip install --force-reinstall --no-cache-dir --no-binary picobo picobo\n"
            "\n"
            "  2) Point the build at a specific good OpenBLAS .so (for example\n"
            "     the one bundled with a recent NumPy) via config-settings:\n"
            "         GOOD=$(python -c \"import numpy,glob,os;"
            "print(glob.glob(os.path.join(os.path.dirname(numpy.__file__),"
            "'..','numpy.libs','libscipy_openblas*'))[0])\")\n"
            "         pip install --force-reinstall --no-cache-dir picobo \\\n"
            "             --config-settings=cmake.define.BLAS_LIBRARIES=$GOOD \\\n"
            "             --config-settings=cmake.define.LAPACK_LIBRARIES=$GOOD\n"
            "\n"
            "The prebuilt wheels bundle a known-good OpenBLAS and are unaffected.\n"
            "\n"
            "To bypass this check (NOT recommended -- results would be wrong), "
            "set PICOBO_SKIP_BLAS_CHECK=1."
        )
