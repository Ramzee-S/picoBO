"""Tests for the asynchronous BO pattern (examples/06_async_pool.py):
suggest(pending=...) driving a dispatch/complete loop with out-of-order
results and speculative pre-compute. No real process pool — completions
are simulated deterministically so the tests are fast and reproducible.
"""
import numpy as np

import picobo
from picobo import Optimizer


def sphere(x):
    z = 4.0 * np.asarray(x) - 2.0
    return float(np.sum(z ** 2))


def run_async_loop(seed, budget=40, n_workers=4, completion="lifo"):
    """Async pattern with simulated workers: dispatch up to n_workers,
    complete one at a time in a deterministic (non-FIFO) order, re-dispatch
    with a speculatively pre-computed point."""
    d = 2
    picobo.seed_rng(seed)     # C-side RNG: makes repeat runs bit-identical
    rng = np.random.default_rng(seed)
    n_init = 2 * d + 2
    X0 = rng.random((n_init, d))
    y0 = np.array([sphere(x) for x in X0])

    opt = Optimizer(d, preset="fast", seed=seed)
    opt.tell(X0, y0)
    best = float(y0.min())
    n_evals = n_init

    in_flight = []                       # list of x, completed out of order
    for _ in range(n_workers):
        pending = np.array(in_flight) if in_flight else None
        in_flight.append(opt.suggest(pending=pending))

    x_spec = opt.suggest(pending=np.array(in_flight))

    while n_evals < budget:
        # deterministic out-of-order completion: LIFO or middle-first
        idx = -1 if completion == "lifo" else len(in_flight) // 2
        x_done = in_flight.pop(idx)
        y_done = sphere(x_done)
        opt.tell_one(x_done, y_done)
        best = min(best, y_done)
        n_evals += 1
        if n_evals >= budget:
            break
        in_flight.append(x_spec)                        # instant re-dispatch
        x_spec = opt.suggest(pending=np.array(in_flight))

    return best, opt


def test_async_loop_improves_and_bookkeeping_consistent():
    best, opt = run_async_loop(seed=1)
    # 40 evals on 2-D sphere must get close to the optimum (0 at x=0.5)
    assert best < 0.3, best
    # every completed evaluation (and only those) is in the model:
    # 6 init + 34 async tells; the 3 still-in-flight points are absent
    assert opt.n_train == 40
    # no fantasy residue: a fresh suggest must work and stay in bounds
    x = opt.suggest()
    assert np.all(x >= 0) and np.all(x <= 1)


def test_async_loop_deterministic():
    b1, o1 = run_async_loop(seed=2)
    b2, o2 = run_async_loop(seed=2)
    assert b1 == b2
    np.testing.assert_array_equal(o1._X, o2._X)


def test_async_loop_out_of_order_orders_differ_but_both_work():
    b_lifo, _ = run_async_loop(seed=3, completion="lifo")
    b_mid, _ = run_async_loop(seed=3, completion="mid")
    # different completion orders are different trajectories; both must
    # still optimize
    assert b_lifo < 0.5 and b_mid < 0.5


def test_pending_dispatches_stay_diverse():
    """The first wave of dispatches (each conditioned on the previous
    in-flight points) must not collapse onto one point."""
    d = 2
    rng = np.random.default_rng(4)
    X0 = rng.random((10, d))
    y0 = np.array([sphere(x) for x in X0])
    opt = Optimizer(d, preset="fast", seed=4)
    opt.tell(X0, y0)

    wave = []
    for _ in range(4):
        pending = np.array(wave) if wave else None
        wave.append(opt.suggest(pending=pending))
    dists = [np.linalg.norm(a - b)
             for i, a in enumerate(wave) for b in wave[i + 1:]]
    assert min(dists) > 1e-3, dists
