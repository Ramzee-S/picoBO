"""picoBO — a small, fast C/LAPACK engine for Bayesian optimization.

The compute-heavy work runs in C: kernels, Cholesky with rank-1 updates,
L-BFGS-B hyperparameter optimization, and acquisition optimization. The
Python layer orchestrates the loop and handles transforms/validation, so
the O(N^2)-O(N^3) linear algebra that dominates small-budget BO stays in C.

Quick start:
    import picobo
    result = picobo.minimize(lambda x: sum((xi - 0.5)**2 for xi in x),
                             d=5, budget=100)

Layers:
    picobo.GP          low-level Gaussian process (fit / predict / rank-1 update)
    picobo.Optimizer   the ask/tell Bayesian-optimization driver (recommended)
    picobo.minimize    one-call BO loop

Using picoBO as a fast standalone GP regressor (no BO loop):
    gp = picobo.GP(n_dim=5, kernel="matern52")
    gp.fit_adaptive(X, y)          # fits hyperparameters; auto restart schedule
    mean, std = gp.predict(X_test)
    d = gp.diagnostics()           # ANALYTIC leave-one-out, O(N), NO refits
    print(d["loo_r2"], d["loo_rmse"], d["loo_nlpd"])
    #   ^ use this instead of a refit-per-point LOO loop (~800x slower).
    #     gp.diagnostics_kfold(k=5) gives exact k-fold CV, also refit-free.
    # Noisy targets: pass learn_noise=True (or noise=<measured variance>).

Performance note: on many-core machines picoBO caps its own BLAS threads by
default (small problems run fastest on a few threads, not all cores). The
default suits a SINGLE BO loop or GP fit. Running many in PARALLEL (one per
process, e.g. benchmarking) oversubscribes the cores — give each worker
PICOBO_NUM_THREADS=1. Override anytime with picobo.set_blas_threads(n) or
PICOBO_NUM_THREADS; inspect with get_blas_threads().
"""

from .engine import GP, seed_rng
from .model_select import fit_auto
from .optimizer import Optimizer
from .optimizer_v2 import OptimizerV2
from .minimize import minimize
from .cobo_adapter import PicoBOSurrogate
from .pathwise import PathwiseSampler
from ._selftest import verify_numerics
from ._threads import set_blas_threads, get_blas_threads

__version__ = "0.4.0.13"
__all__ = [
    "GP",
    "fit_auto",
    "Optimizer",
    "OptimizerV2",
    "minimize",
    "PicoBOSurrogate",
    "PathwiseSampler",
    "seed_rng",
    "verify_numerics",
    "set_blas_threads",
    "get_blas_threads",
]

# Fail loudly if linked against a BLAS with a buggy Cholesky, which would
# otherwise produce wrong GP fits. Bypass with PICOBO_SKIP_BLAS_CHECK=1.
verify_numerics()
