"""picoBO — a small, fast C/LAPACK engine for Bayesian optimization.

The whole BO loop runs in C: kernels, Cholesky with rank-1 updates,
L-BFGS-B hyperparameter optimization, and acquisition optimization, with
no Python in the hot path.

Quick start:
    import picobo
    result = picobo.minimize(lambda x: sum((xi - 0.5)**2 for xi in x),
                             d=5, budget=100)

Layers:
    picobo.GP          low-level Gaussian process (fit / predict / rank-1 update)
    picobo.Optimizer   the ask/tell Bayesian-optimization driver (recommended)
    picobo.minimize    one-call BO loop
"""

from .engine import GP, seed_rng
from .model_select import fit_auto
from .optimizer import Optimizer
from .optimizer_v2 import OptimizerV2
from .minimize import minimize
from .cobo_adapter import PicoBOSurrogate
from .pathwise import PathwiseSampler
from ._selftest import verify_numerics

__version__ = "0.4.0.5"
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
]

# Fail loudly if linked against a BLAS with a buggy Cholesky, which would
# otherwise produce wrong GP fits. Bypass with PICOBO_SKIP_BLAS_CHECK=1.
verify_numerics()
