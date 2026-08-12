"""Batch Bayesian optimization — propose several points per round.

When you can evaluate the objective at several points at once (a compute cluster,
several experiment rigs, ...), ask for a whole batch instead of one point.
`OptimizerV2.suggest_batch` defaults to a Kriging-Believer strategy: it proposes
a point, fantasizes its outcome via a cheap rank-1 update, and repeats — so the
batch is *diverse* rather than q copies of the same point.

Other strategies via `suggest_batch(..., strategy=...)`:
  "bucb"     GP-BUCB: greedy LCB with hallucinated (variance-only) updates
  "ts"       marginal Thompson sampling (cheapest, per-point posterior)
  "ts_joint" joint Thompson sampling (full covariance over the candidate set)
  "ts_rff"   pathwise Thompson sampling (RFF sample paths, minimized
             continuously — also the natural basis for async BO)
  "lp"       local penalization (one EI sweep + distance penalty)
Feed results back with `tell_batch(X, y)` (one refit decision per batch), and
use `suggest(pending=X_in_flight)` for asynchronous workers.

(To instead run many *independent* optimizations — for benchmarking, algorithm
selection, or hyperparameter sweeps — just loop over `minimize` / `Optimizer`.
Each run keeps little state and pins to a single thread, so many run well in
parallel across processes. That is the other sense of "batched" picoBO targets.)

Run:  python examples/05_batched.py
"""
import numpy as np
from scipy.stats.qmc import Sobol
from picobo import OptimizerV2

# Hartmann-6: a standard 6-D BO benchmark on [0,1]^6, global minimum ~ -3.322.
_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
_A = np.array([[10, 3, 17, 3.5, 1.7, 8],
               [0.05, 10, 17, 0.1, 8, 14],
               [3, 3.5, 1.7, 10, 17, 8],
               [17, 8, 0.05, 10, 0.1, 14]])
_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886],
                      [2329, 4135, 8307, 3736, 1004, 9991],
                      [2348, 1451, 3522, 2883, 3047, 6650],
                      [4047, 8828, 8732, 5743, 1091, 381]])


def hartmann6(x):
    x = np.asarray(x)
    return float(-np.sum(_ALPHA * np.exp(-np.sum(_A * (x - _P) ** 2, axis=1))))


d, batch_size, rounds, n_init = 6, 4, 12, 12
opt = OptimizerV2(n_dim=d, kernel="matern52")

# Initial design
X = Sobol(d, scramble=True, seed=0).random(n_init)
y = np.array([hartmann6(x) for x in X])
opt.tell(X, y)

best_init = float(np.min(y))
best = best_init
for _ in range(rounds):
    batch = opt.suggest_batch(batch_size, f_best=best)   # q diverse candidates
    ys = [hartmann6(x) for x in batch]                    # evaluate the batch (in parallel in practice)
    opt.tell_batch(np.asarray(batch), np.asarray(ys))     # one refit decision per batch
    best = min(best, min(ys))

print(f"batch size = {batch_size}, {rounds} rounds "
      f"= {n_init + batch_size * rounds} total evaluations")
print(f"best after initial design ({n_init} pts) = {best_init:.3f}")
print(f"best after batch BO                      = {best:.3f}")
print("(Hartmann-6 global optimum is ~ -3.322)")
