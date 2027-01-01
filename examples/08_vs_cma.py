"""Comparison with CMA-ES in the small-budget, moderate-D regime.

CMA-ES is a widely used derivative-free optimizer for continuous problems in
~5-20 dimensions. It is an *evolutionary* method: it samples a population every
generation and adapts its covariance from those samples, so it typically uses
many evaluations. Bayesian optimization fits a surrogate and spends more
computation per point, with the aim of needing fewer evaluations. That only
helps if the BO's own decision cost stays small compared with the objective,
which is what picoBO is designed for.

This example covers that regime: a few hundred evaluations, each costing
~10-100 ms, in D = 10, on Ackley, Rosenbrock and Griewank. It reports the best
value after a given number of evaluations, each method's overhead per
decision, and what that overhead adds at a stated per-evaluation cost.

Scope: this is a small-budget, D <= ~12 setting. With many more evaluations,
or with D closer to 20, CMA-ES can catch up with or overtake BO.

CMA-ES is optional (`pip install cma`); without it the script runs picoBO and a
random baseline. BoTorch is included as a second GP-BO reference only if both it
and the env var below are set (it takes roughly 100x longer per decision than
picoBO here, so it is off by default):
PICOBO_BOTORCH=1 python examples/08_vs_cma.py

Run:  python examples/08_vs_cma.py
"""
import os
import time
import warnings

# Fair core-for-core timing: pin every backend to a single thread.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from picobo import minimize

# picoBO's default initial design is not a power of two, so SciPy's Sobol engine
# warns about balance properties -- benign here, silence it for clean output.
warnings.filterwarnings("ignore", message=".*power of 2.*")

D, BUDGET, SEEDS = 10, 120, 5
COST_MS = (10.0, 100.0)          # per-evaluation objective costs to model


# --- benchmarks, defined on their standard domains, mapped from [0,1]^D -------
def ackley(x):
    a, b, c = 20.0, 0.2, 2.0 * np.pi
    return float(-a * np.exp(-b * np.sqrt(np.mean(x ** 2)))
                 - np.exp(np.mean(np.cos(c * x))) + a + np.e)


def rosenbrock(x):
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def griewank(x):
    i = np.arange(1, len(x) + 1)
    return float(np.sum(x ** 2) / 4000.0 - np.prod(np.cos(x / np.sqrt(i))) + 1.0)


def _scaled(fn, lo, hi):
    lo, hi = np.full(D, lo), np.full(D, hi)
    return lambda u: fn(lo + (hi - lo) * np.asarray(u, dtype=float))


# (objective on [0,1]^D, global minimum f*)
BENCH = {
    "Ackley":     (_scaled(ackley, -5.0, 5.0), 0.0),
    "Rosenbrock": (_scaled(rosenbrock, -2.048, 2.048), 0.0),
    "Griewank":   (_scaled(griewank, -600.0, 600.0), 0.0),
}


# --- methods: each returns (best_so_far[BUDGET], optimizer_overhead_seconds) --
def run_random(f, seed):
    rng = np.random.default_rng(1000 + seed)
    best, hist = np.inf, []
    for _ in range(BUDGET):
        best = min(best, f(rng.random(D)))
        hist.append(best)
    return np.array(hist), 0.0


def run_picobo(f, seed):
    """Optimizer overhead = total wall-clock minus time spent in the objective."""
    obj = {"t": 0.0}

    def timed(u):
        t = time.perf_counter()
        v = f(u)
        obj["t"] += time.perf_counter() - t
        return v
    t0 = time.perf_counter()
    res = minimize(timed, d=D, budget=BUDGET, seed=seed, preset=None)
    overhead = time.perf_counter() - t0 - obj["t"]
    # Running minimum over evaluations in order -> fair start (minimize()'s history
    # flattens the initial design to its best, which starts the curve too low).
    hist = np.minimum.accumulate(np.asarray(res["y"], dtype=float))
    if len(hist) < BUDGET:
        hist = np.concatenate([hist, np.full(BUDGET - len(hist), hist[-1])])
    return hist[:BUDGET], overhead


def run_cma(f, seed):
    import cma
    obj = {"t": 0.0}

    def timed(u):
        t = time.perf_counter()
        v = f(u)
        obj["t"] += time.perf_counter() - t
        return v
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = cma.CMAEvolutionStrategy(
            0.5 * np.ones(D), 0.2,
            {"bounds": [0, 1], "seed": seed + 1, "verbose": -9, "maxfevals": BUDGET})
        best, hist = np.inf, []
        while not es.stop() and len(hist) < BUDGET:
            sols = es.ask()
            ys = [timed(s) for s in sols]
            es.tell(sols, ys)
            for y in ys:
                best = min(best, y)
                hist.append(best)
                if len(hist) >= BUDGET:
                    break
    overhead = time.perf_counter() - t0 - obj["t"]
    hist = (hist + [best] * BUDGET)[:BUDGET]
    return np.array(hist), overhead


def run_botorch(f, seed):
    import torch
    from botorch.acquisition import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from scipy.stats.qmc import Sobol

    torch.set_num_threads(1)
    dt, n_init = torch.double, 2 * D
    X0 = Sobol(D, scramble=True, seed=seed).random(n_init)
    y0 = np.array([f(x) for x in X0])
    Xt = torch.tensor(X0, dtype=dt)
    Yt = torch.tensor(-y0, dtype=dt).unsqueeze(-1)         # BoTorch maximizes -f
    bounds = torch.stack([torch.zeros(D, dtype=dt), torch.ones(D, dtype=dt)])
    best, overhead = float(y0.min()), 0.0
    hist = list(np.minimum.accumulate(y0))                  # fair running-min over the init design
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(BUDGET - n_init):
            t = time.perf_counter()
            model = SingleTaskGP(Xt, Yt, outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
            acqf = LogExpectedImprovement(model, best_f=Yt.max())
            cand, _ = optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=5, raw_samples=128)
            overhead += time.perf_counter() - t                 # decision cost only
            x = cand.detach().numpy().ravel()
            yv = f(x)
            Xt = torch.cat([Xt, cand.detach()])
            Yt = torch.cat([Yt, torch.tensor([[-yv]], dtype=dt)])
            best = min(best, yv)
            hist.append(best)
    return np.array(hist), overhead


# --- assemble the method list, skipping unavailable optional backends --------
METHODS = [("random", run_random), ("picoBO", run_picobo)]
try:
    import cma  # noqa: F401
    METHODS.insert(1, ("CMA-ES", run_cma))
    HAVE_CMA = True
except ImportError:
    HAVE_CMA = False

HAVE_BO = False
if os.environ.get("PICOBO_BOTORCH") == "1":
    try:
        import botorch  # noqa: F401
        METHODS.append(("BoTorch", run_botorch))
        HAVE_BO = True
    except ImportError:
        pass


def n_decisions(name):
    """Evaluations at which the method actually runs its optimizer (not init)."""
    return BUDGET if name in ("picoBO", "CMA-ES") else BUDGET - 2 * D


# --- run ---------------------------------------------------------------------
print(f"picoBO vs CMA-ES on {D}-D benchmarks  (budget = {BUDGET}, median of {SEEDS} seeds)")
if not HAVE_CMA:
    print("(cma not installed -- `pip install cma` to add the CMA-ES comparison)")
print()

overhead_ms = {}                                     # name -> per-decision ms
DATA = {}                                            # bench -> name -> median curve
for bench, (f, fstar) in BENCH.items():
    curves, over = {}, {}
    for name, fn in METHODS:
        runs = [fn(f, s) for s in range(SEEDS)]
        curves[name] = np.median([r[0] for r in runs], axis=0)
        over[name] = 1e3 * np.mean([r[1] for r in runs]) / n_decisions(name)
    DATA[bench] = curves
    for name in over:
        overhead_ms.setdefault(name, []).append(over[name])

    names = [n for n, _ in METHODS]
    print(f"== {bench}  (f* = {fstar:g}; best value found, lower is better) ==")
    head = f"{'evals':>6} | " + " | ".join(f"{n:>9}" for n in names)
    print(head)
    print("-" * len(head))
    for k in (20, 40, 80, BUDGET):
        cells = " | ".join(f"{curves[n][k - 1]:>9.3f}" for n in names)
        print(f"{k:>6} | {cells}")
    print()

# --- overhead + the wall-clock consequence -----------------------------------
print("Optimizer overhead per decision (median over benchmarks):")
for name in [n for n, _ in METHODS if n != "random"]:
    print(f"  {name:>8}: {np.median(overhead_ms[name]):>7.2f} ms")

pico = np.median(overhead_ms["picoBO"])
print("\nWhat that overhead costs in wall-clock, per evaluation, at a given objective cost:")
print(f"  {'objective/eval':>15} | {'picoBO':>18} | {'CMA-ES':>14} | {'BoTorch':>16}")
for c in COST_MS:
    cma_o = np.median(overhead_ms["CMA-ES"]) if HAVE_CMA else 0.0
    bo_o = np.median(overhead_ms["BoTorch"]) if HAVE_BO else float("nan")
    def frac(o):
        return f"{c + o:6.1f} ms ({o / c * 100:4.0f}% tax)"
    bo_cell = frac(bo_o) if HAVE_BO else "  (set PICOBO_BOTORCH=1)"
    print(f"  {c:>12.0f} ms | {frac(pico):>18} | "
          f"{frac(cma_o) if HAVE_CMA else 'n/a':>14} | {bo_cell:>16}")

shares = ", ".join(f"{pico / c * 100:.0f}% of a {c:.0f} ms objective" for c in COST_MS)
print(f"\npicoBO decides in ~{pico:.1f} ms per step ({shares}).")
if HAVE_CMA:
    print(f"CMA-ES decides in ~{np.median(overhead_ms['CMA-ES']):.2f} ms per step.")
if HAVE_BO:
    bo_o = np.median(overhead_ms["BoTorch"])
    print(f"BoTorch decides in ~{bo_o:.0f} ms per step (~{bo_o / pico:.0f}x picoBO).")
else:
    print("(Set PICOBO_BOTORCH=1 to include BoTorch.)")
print("Compare the best values per benchmark in the tables above.")


# --- optional plot -----------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"random": "#111111", "CMA-ES": "#8a8f98", "picoBO": "#14b8a6", "BoTorch": "#e8743b"}
    fig, axes = plt.subplots(1, len(BENCH), figsize=(4.6 * len(BENCH), 3.8))
    evals = np.arange(1, BUDGET + 1)
    for ax, (bench, (f, fstar)) in zip(np.atleast_1d(axes), BENCH.items()):
        for name, _ in METHODS:
            curve = DATA[bench][name]                       # reuse computed curves
            ax.plot(evals, np.maximum(curve - fstar, 1e-9), color=col[name], label=name,
                    lw=2.6 if name == "picoBO" else 1.9, zorder=10 if name == "picoBO" else 3)
        ax.set_yscale("log")
        ax.set_xlabel("evaluations")
        ax.set_title(f"{bench} ({D}-D)", fontsize=11)
        ax.grid(True, which="both", alpha=0.25)
    np.atleast_1d(axes)[0].set_ylabel("best value found (log, lower is better)")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"picoBO vs CMA-ES -- best value per evaluation (median of {SEEDS} seeds)",
                 fontsize=12)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "08_vs_cma.png")
    fig.savefig(out, dpi=110)
    print(f"\nsaved plot -> {out}")
except ImportError:
    print("\n(install matplotlib to also save a plot)")
