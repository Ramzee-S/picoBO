"""Asynchronous Bayesian optimization with a process worker pool.

When evaluations run in parallel and take VARIABLE time (simulations,
hardware rigs), a synchronous batch loop stalls every round on its slowest
worker. Asynchronous BO never waits for the full batch: the moment any
worker finishes, its result enters the model (an O(N^2) rank-1 update) and
a replacement point is dispatched immediately, conditioned on the points
still in flight via `suggest(pending=...)` (mean-liar fantasies, injected
as one block Cholesky update and rolled back exactly).

Two extra tricks shown here:

1. **Pending conditioning** — `opt.suggest(pending=X_in_flight)` suppresses
   the acquisition around the P still-running points, so replacements stay
   diverse without waiting for their results.
2. **Speculative pre-compute** — while all workers are busy, the central
   process is idle; it can compute the NEXT suggestion ahead of time so a
   finishing worker is re-dispatched with ~zero latency. The trade: the
   pre-computed point saw the mean-liar fantasy instead of the actual
   result that arrives — a standard, benign approximation.

The optimizer object itself must stay in ONE process (the embedded
Fortran L-BFGS-B is not reentrant); only the objective evaluations are
parallel. That is exactly the architecture below.

Run:  python examples/06_async_pool.py
"""
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np

from picobo import Optimizer

D = 4
N_WORKERS = 4
BUDGET = 48                # total evaluations (including the initial design)
N_INIT = 2 * D + 2
RNG = np.random.default_rng(0)


def objective(x):
    """Levy on [0,1]^D with a heavy-tailed simulated runtime."""
    z = 20.0 * np.asarray(x) - 10.0
    w = 1.0 + (z - 1.0) / 4.0
    val = (np.sin(np.pi * w[0]) ** 2
           + np.sum((w[:-1] - 1.0) ** 2
                    * (1.0 + 10.0 * np.sin(np.pi * w[:-1] + 1.0) ** 2))
           + (w[-1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * w[-1]) ** 2))
    # Simulated variable eval time: lognormal, median ~0.15 s, long tail.
    delay = float(np.random.default_rng(abs(hash(x.tobytes())) % 2**32)
                  .lognormal(mean=-1.9, sigma=0.8))
    time.sleep(min(delay, 2.0))
    return float(val)


def main():
    opt = Optimizer(D, preset="fast", seed=0)

    # Initial design, evaluated in parallel (order does not matter).
    X_init = RNG.random((N_INIT, D))
    with ProcessPoolExecutor(N_WORKERS) as pool:
        y_init = list(pool.map(objective, X_init))
    opt.tell(X_init, np.asarray(y_init))
    best = float(np.min(y_init))
    n_evals = N_INIT

    t0 = time.perf_counter()
    busy_time = 0.0            # summed worker busy seconds (for utilization)

    with ProcessPoolExecutor(N_WORKERS) as pool:
        in_flight = {}                                   # future -> x
        # Fill the pool: each dispatch conditions on the points already
        # in flight so the initial wave is diverse.
        for _ in range(N_WORKERS):
            pending = (np.array([v[0] for v in in_flight.values()])
                       if in_flight else None)
            x = opt.suggest(pending=pending)
            in_flight[pool.submit(objective, x)] = (x, time.perf_counter())

        # Speculative next point, conditioned on everything in flight.
        x_spec = opt.suggest(
            pending=np.array([v[0] for v in in_flight.values()]))

        while n_evals < BUDGET:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for fut in done:
                x_done, t_start = in_flight.pop(fut)
                busy_time += time.perf_counter() - t_start
                y_done = fut.result()
                opt.tell_one(x_done, y_done)             # rank-1 (refit per
                best = min(best, y_done)                 #  the auto schedule)
                n_evals += 1
                if n_evals >= BUDGET:
                    continue
                # Re-dispatch instantly with the pre-computed point...
                in_flight[pool.submit(objective, x_spec)] = (
                    x_spec, time.perf_counter())
            # ...and pre-compute the next one while workers grind.
            if in_flight and n_evals < BUDGET:
                x_spec = opt.suggest(
                    pending=np.array([v[0] for v in in_flight.values()]))

        # Drain what is still running (results are free — keep them).
        for fut, (x_done, t_start) in in_flight.items():
            busy_time += time.perf_counter() - t_start
            y_done = fut.result()
            opt.tell_one(x_done, y_done)
            best = min(best, y_done)
            n_evals += 1

    wall = time.perf_counter() - t0
    util = busy_time / (wall * N_WORKERS)
    print(f"async : best={best:.4f}  evals={n_evals}  wall={wall:.1f}s  "
          f"worker utilization={util:.0%}")
    return best


def main_sync():
    """Baseline: synchronous batch rounds (suggest_batch + tell_batch).
    Every round waits for its slowest worker before the next dispatch."""
    opt = Optimizer(D, preset="fast", seed=0)
    X_init = RNG.random((N_INIT, D))
    with ProcessPoolExecutor(N_WORKERS) as pool:
        y_init = list(pool.map(objective, X_init))
    opt.tell(X_init, np.asarray(y_init))
    best = float(np.min(y_init))
    n_evals = N_INIT

    t0 = time.perf_counter()
    with ProcessPoolExecutor(N_WORKERS) as pool:
        while n_evals < BUDGET:
            q = min(N_WORKERS, BUDGET - n_evals)
            batch = opt.suggest_batch(q)
            ys = list(pool.map(objective, batch))        # barrier: slowest
            opt.tell_batch(np.asarray(batch), np.asarray(ys))
            best = min(best, float(np.min(ys)))
            n_evals += q
    wall = time.perf_counter() - t0
    print(f"sync  : best={best:.4f}  evals={n_evals}  wall={wall:.1f}s  "
          f"(each round stalls on its slowest worker)")
    return best


if __name__ == "__main__":
    import sys
    main()
    if "--compare" in sys.argv:
        main_sync()
