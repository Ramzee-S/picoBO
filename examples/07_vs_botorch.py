"""Head-to-head: picoBO vs. BoTorch on the same problem, same budget.

Both optimizers get the *same* Sobol initial design and the *same* evaluation
budget on Hartmann-6 (6-D, global minimum -3.32237), and both run
single-threaded so the wall-clock is a core-for-core comparison. The script
reports the final values, the gap to the optimum and the wall-clock time of
each method.

BoTorch is an optional, large dependency. If it (and torch) are not
installed, this script still runs picoBO and a random-search baseline and tells
you how to enable the comparison:

    pip install botorch

Run:  python examples/07_vs_botorch.py
"""
import os
import time
import warnings

# Fair core-for-core timing: pin every backend to a single thread BEFORE the
# numerical libraries are imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats.qmc import Sobol

from picobo import Optimizer

# --- Hartmann-6: global minimum f* = -3.32237 on [0, 1]^6 --------------------
_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
_A = np.array([
    [10.0, 3.0, 17.0, 3.5, 1.7, 8.0],
    [0.05, 10.0, 17.0, 0.1, 8.0, 14.0],
    [3.0, 3.5, 1.7, 10.0, 17.0, 8.0],
    [17.0, 8.0, 0.05, 10.0, 0.1, 14.0],
])
_P = 1e-4 * np.array([
    [1312, 1696, 5569, 124, 8283, 5886],
    [2329, 4135, 8307, 3736, 1004, 9991],
    [2348, 1451, 3522, 2883, 3047, 6650],
    [4047, 8828, 8732, 5743, 1091, 381],
])
F_STAR = -3.32237

D, N_INIT, BUDGET, SEEDS = 6, 12, 50, 3


def hartmann6(x):
    x = np.asarray(x, dtype=float)
    inner = np.sum(_A * (x[None, :] - _P) ** 2, axis=1)
    return float(-np.sum(_ALPHA * np.exp(-inner)))


def sobol_init(seed):
    X = Sobol(D, scramble=True, seed=seed).random(N_INIT)
    y = np.array([hartmann6(x) for x in X])
    return X, y


def run_picobo(X0, y0):
    opt = Optimizer(n_dim=D, kernel="matern52", preset=None)
    opt.tell(X0, y0)
    best = float(np.min(y0))
    hist = [best] * N_INIT
    for _ in range(BUDGET - N_INIT):
        x = opt.suggest(f_best=best)
        yv = hartmann6(x)
        opt.tell_one(x, yv)
        best = min(best, yv)
        hist.append(best)
    return np.array(hist)


def run_random(X0, y0, seed):
    rng = np.random.default_rng(1000 + seed)
    best = float(np.min(y0))
    hist = [best] * N_INIT
    for _ in range(BUDGET - N_INIT):
        best = min(best, hartmann6(rng.random(D)))
        hist.append(best)
    return np.array(hist)


def run_botorch(X0, y0):
    import torch
    from botorch.acquisition import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.set_num_threads(1)
    dt = torch.double
    # BoTorch MAXIMIZES; we minimize Hartmann-6, so the model learns -f.
    X = torch.tensor(X0, dtype=dt)
    Y = torch.tensor(-y0, dtype=dt).unsqueeze(-1)
    bounds = torch.stack([torch.zeros(D, dtype=dt), torch.ones(D, dtype=dt)])

    best = float(np.min(y0))
    hist = [best] * N_INIT
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(BUDGET - N_INIT):
            model = SingleTaskGP(X, Y, outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
            acqf = LogExpectedImprovement(model, best_f=Y.max())
            cand, _ = optimize_acqf(acqf, bounds=bounds, q=1,
                                    num_restarts=10, raw_samples=256)
            x = cand.detach().numpy().ravel()
            yv = hartmann6(x)
            X = torch.cat([X, cand.detach()], dim=0)
            Y = torch.cat([Y, torch.tensor([[-yv]], dtype=dt)], dim=0)
            best = min(best, yv)
            hist.append(best)
    return np.array(hist)


# --- run all methods over the shared initial designs -------------------------
try:
    import botorch  # noqa: F401
    have_botorch = True
except ImportError:
    have_botorch = False

results = {}  # name -> (curves, total_seconds)


def timed(name, fn):
    t0 = time.perf_counter()
    curves = [fn(seed) for seed in range(SEEDS)]
    results[name] = (np.mean(curves, axis=0), time.perf_counter() - t0)


inits = [sobol_init(s) for s in range(SEEDS)]
timed("random", lambda s: run_random(*inits[s], s))
timed("picoBO", lambda s: run_picobo(*inits[s]))
if have_botorch:
    timed("BoTorch", lambda s: run_botorch(*inits[s]))

# --- report ------------------------------------------------------------------
print(f"Hartmann-6  (D={D}, global minimum f* = {F_STAR:.5f})")
print(f"shared Sobol init = {N_INIT}, budget = {BUDGET}, seeds = {SEEDS}, single-threaded\n")
print(f"{'method':>10} | {'final best':>11} | {'gap to f*':>10} | {'wall-clock':>11} | {'per suggest':>12}")
print("-" * 66)
n_suggest = BUDGET - N_INIT
for name in ("random", "picoBO", "BoTorch"):
    if name not in results:
        continue
    curve, secs = results[name]
    final = curve[-1]
    per = 1e3 * secs / (SEEDS * n_suggest)
    print(f"{name:>10} | {final:>11.4f} | {final - F_STAR:>10.4f} | "
          f"{secs:>9.2f}s | {per:>9.1f} ms")

if have_botorch:
    _, t_pico = results["picoBO"]
    _, t_bo = results["BoTorch"]
    print(f"\nSame budget (compare the final values above). Whole loop: picoBO "
          f"{t_pico:.2f}s, BoTorch {t_bo:.2f}s (ratio {t_bo / t_pico:.0f}x); "
          f"{1e3 * t_pico / (SEEDS * n_suggest):.1f} ms vs "
          f"{1e3 * t_bo / (SEEDS * n_suggest):.0f} ms per decision.")
else:
    print("\n(BoTorch not installed -- `pip install botorch` to add the head-to-head.)")

# --- optional plot -----------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    evals = np.arange(1, BUDGET + 1)
    col = {"random": "#111111", "picoBO": "#14b8a6", "BoTorch": "#e8743b"}   # picoBO mint, BoTorch orange
    zed = {"picoBO": 10}   # draw picoBO on top
    plt.figure(figsize=(6, 4))
    for name in ("random", "picoBO", "BoTorch"):
        if name in results:
            plt.plot(evals, results[name][0], color=col[name], label=name,
                     lw=2.6 if name == "picoBO" else 1.9, zorder=zed.get(name, 3))
    plt.axhline(F_STAR, ls="--", c="gray", lw=1, label="global optimum")
    plt.xlabel("evaluations")
    plt.ylabel("best value found")
    plt.title(f"picoBO vs. BoTorch -- Hartmann-6 (mean of {SEEDS} seeds)")
    plt.legend()
    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "07_vs_botorch.png")
    plt.savefig(out, dpi=110)
    print(f"saved comparison plot -> {out}")
except ImportError:
    print("(install matplotlib to also save a comparison plot)")
