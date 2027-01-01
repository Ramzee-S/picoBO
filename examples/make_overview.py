"""Generate examples/benchmarks_overview.html -- a self-contained overview page.

Runs picoBO against BoTorch, CMA-ES and random search on a cheap synthetic
benchmark (Hartmann-6), moderate-dimension benchmarks on which CMA-ES is
commonly used (Ackley / Rosenbrock / Griewank), and a real 8-hyperparameter MLP
tuning task on digits -- then bakes every figure and a small gallery of the API
examples into ONE portable HTML file (images embedded as base64 data URIs, no
external assets, opens offline anywhere).

The page focuses on wall-clock time: picoBO's C/LAPACK engine needs a few
milliseconds per decision (about 100x less than BoTorch in these runs), an
overhead that is small once one evaluation takes 100 ms or more.

Requires numpy + matplotlib. scikit-learn, cma and BoTorch are optional (each
section degrades gracefully). BoTorch dominates the runtime and is gated behind
HEAVY=1 so drafts stay quick.

Run:  python examples/make_overview.py             # picoBO + CMA-ES + sklearn
      HEAVY=1 python examples/make_overview.py      # add BoTorch (slow, minutes)
      NREP=4 python examples/make_overview.py       # quick draft
"""
import base64
import io
import os
import platform
import time
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats.qmc import Sobol

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from picobo import GP, Optimizer, OptimizerV2, minimize

warnings.filterwarnings("ignore", message=".*power of 2.*")

NREP = int(os.environ.get("NREP", "16"))
HEAVY = os.environ.get("HEAVY", "0") == "1"          # run BoTorch (slow)
HERE = os.path.dirname(os.path.abspath(__file__))

# Output path override (default: the shipped page). Rendering to a temp file and
# moving it into place lets a regeneration avoid ever exposing a half-written page.
OUT = os.environ.get("OUT", os.path.join(HERE, "benchmarks_overview.html"))

# On-disk cache of the (expensive) benchmark DATA, so re-rendering after a cosmetic
# change (colours, labels) is instant instead of re-running BoTorch, and adding a new
# method later only computes that method. Persisted next to the script (gitignored)
# by default; override the dir with OVERVIEW_CACHE=<dir>, FRESH=1 to force recompute.
import pickle

_CACHE = os.environ.get("OVERVIEW_CACHE", os.path.join(HERE, ".overview_cache"))


def _cache_file(key):
    return os.path.join(_CACHE, f"{key}_nrep{NREP}_heavy{int(HEAVY)}.pkl")


def _cache_load(key):
    p = _cache_file(key)
    if _CACHE and os.path.exists(p) and os.environ.get("FRESH") != "1":
        with open(p, "rb") as fh:
            return pickle.load(fh)
    return None


def _cache_save(key, val):
    if _CACHE:
        os.makedirs(_CACHE, exist_ok=True)
        with open(_cache_file(key), "wb") as fh:
            pickle.dump(val, fh)


def cached(key, fn):
    hit = _cache_load(key)
    if hit is not None:
        return hit
    val = fn()
    _cache_save(key, val)
    return val

# Fixed colour convention. picoBO is the hero (mint green -- deliberately NOT
# orange, which is BoTorch's branding) and is always drawn on top. BoTorch orange,
# HEBO blue, SMAC purple, Optuna gold, scikit-optimize brown; the plain baselines
# random and CMA-ES are muted (black / grey). ACC == picoBO's colour.
COL = {"random": "#111111", "picoBO": "#14b8a6", "BoTorch": "#e8743b",
       "CMA-ES": "#8a8f98", "HEBO": "#3b82f6", "SMAC": "#7b6cd9",
       "Optuna": "#ca8a04", "scikit-optimize": "#8c564b"}
ACC, INK = "#14b8a6", "#1c1e21"
GREY, SECOND = "#8a8f98", "#e8743b"    # gallery-local neutral + contrast (decoupled from methods)


def _z(name):
    """z-order / linewidth so the picoBO curve always sits on top."""
    return (10, 2.6) if name == "picoBO" else (3, 1.9)

have = {}
for mod in ("botorch", "sklearn", "cma", "optuna", "skopt"):
    try:
        __import__(mod)
        have[mod] = True
    except ImportError:
        have[mod] = False


def fig_to_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# =============================================================================
# 1. Hartmann-6 -- cheap objective, so wall-clock == optimizer decision cost
# =============================================================================
_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
_A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
               [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]], dtype=float)
_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                      [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
F_STAR = -3.32237
H_D, H_INIT, H_BUDGET = 6, 10, 40


def hartmann6(x):
    x = np.asarray(x, dtype=float)
    return float(-np.sum(_ALPHA * np.exp(-np.sum(_A * (x[None, :] - _P) ** 2, axis=1))))


def _eval_init(points, obj, t0, bh, th, best):
    ys = []
    for x in points:
        yv = obj(x)
        ys.append(yv)
        best = min(best, yv)
        bh.append(best)
        th.append(time.perf_counter() - t0)
    return ys, best


def h_picobo(seed):
    X0 = Sobol(H_D, scramble=True, seed=seed).random(H_INIT)
    t0 = time.perf_counter()
    bh, th = [], []
    y0, best = _eval_init(X0, hartmann6, t0, bh, th, np.inf)
    opt = Optimizer(n_dim=H_D, kernel="matern52", preset=None)
    opt.tell(X0, np.array(y0))
    for _ in range(H_BUDGET - H_INIT):
        x = opt.suggest(f_best=best)
        yv = hartmann6(x)
        opt.tell_one(x, yv)
        best = min(best, yv)
        bh.append(best)
        th.append(time.perf_counter() - t0)
    return np.array(bh), np.array(th)


def h_botorch(seed):
    import torch
    from botorch.acquisition import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.set_num_threads(1)
    dt = torch.double
    X0 = Sobol(H_D, scramble=True, seed=seed).random(H_INIT)
    t0 = time.perf_counter()
    bh, th = [], []
    y0, best = _eval_init(X0, hartmann6, t0, bh, th, np.inf)
    X = torch.tensor(X0, dtype=dt)
    Y = torch.tensor(-np.array(y0), dtype=dt).unsqueeze(-1)
    bounds = torch.stack([torch.zeros(H_D, dtype=dt), torch.ones(H_D, dtype=dt)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(H_BUDGET - H_INIT):
            model = SingleTaskGP(X, Y, outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
            acqf = LogExpectedImprovement(model, best_f=Y.max())
            cand, _ = optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=5, raw_samples=128)
            x = cand.detach().numpy().ravel()
            yv = hartmann6(x)
            X = torch.cat([X, cand.detach()], dim=0)
            Y = torch.cat([Y, torch.tensor([[-yv]], dtype=dt)], dim=0)
            best = min(best, yv)
            bh.append(best)
            th.append(time.perf_counter() - t0)
    return np.array(bh), np.array(th)


def _step_interp(grid, thist, vhist):
    idx = np.searchsorted(thist, grid, side="right") - 1
    return np.where(idx >= 0, vhist[np.clip(idx, 0, len(vhist) - 1)], np.nan)


def time_panels(data, ylabel, title, hline=None, order=None):
    order = order or list(data)
    allt = np.concatenate([t for runs in data.values() for _, t in runs])
    tmin = max(allt[allt > 0].min() * 0.7, 1e-4)
    tmax = allt.max() * 1.05
    grid = np.logspace(np.log10(tmin), np.log10(tmax), 240)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
    nrep = len(data[order[0]])
    for name in order:
        z, lw = _z(name)
        runs = data[name]
        b0, t0 = runs[0]
        axL.step(np.maximum(t0, tmin), b0, where="post", color=COL[name], lw=lw, zorder=z, label=name)
        M = np.vstack([_step_interp(grid, t, b) for b, t in runs])
        allp = ~np.isnan(M).any(axis=0)
        lo = np.full(grid.shape, np.nan)
        med = np.full(grid.shape, np.nan)
        hi = np.full(grid.shape, np.nan)
        if allp.any():
            lo[allp] = np.percentile(M[:, allp], 25, axis=0)
            med[allp] = np.median(M[:, allp], axis=0)
            hi[allp] = np.percentile(M[:, allp], 75, axis=0)
        axR.plot(grid, med, color=COL[name], lw=lw, zorder=z, label=name)
        axR.fill_between(grid, lo, hi, color=COL[name], alpha=0.18, linewidth=0, zorder=z - 1)
    for ax, sub in ((axL, "single run (seed 0)"), (axR, f"median + IQR band ({nrep} seeds)")):
        ax.set_xscale("log")
        ax.set_xlabel("wall-clock time (s)")
        ax.set_xlim(tmin, tmax)
        if hline is not None:
            ax.axhline(hline, ls="--", c="#b0b4bb", lw=1, zorder=0)
        ax.set_title(sub, fontsize=10, color="#555")
        ax.grid(True, which="both", alpha=0.22)
    axL.set_ylabel(ylabel)
    axL.legend(frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=12, y=1.02)
    return fig_to_b64(fig)


def value_by_time(T, thist, vhist):
    m = thist <= T
    return vhist[m][-1] if m.any() else vhist[0]


# =============================================================================
# 2. Moderate-D benchmarks vs CMA-ES -- sample-efficiency at small budgets
# =============================================================================
C_D, C_BUDGET, C_SEEDS = 10, 200, min(NREP, 6)


def _ackley(x):
    a, b, c = 20.0, 0.2, 2 * np.pi
    return float(-a * np.exp(-b * np.sqrt(np.mean(x ** 2)))
                 - np.exp(np.mean(np.cos(c * x))) + a + np.e)


def _rosenbrock(x):
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def _griewank(x):
    i = np.arange(1, len(x) + 1)
    return float(np.sum(x ** 2) / 4000 - np.prod(np.cos(x / np.sqrt(i))) + 1)


def _sc(fn, lo, hi):
    lo, hi = np.full(C_D, lo), np.full(C_D, hi)
    return lambda u: fn(lo + (hi - lo) * np.asarray(u, dtype=float))


CBENCH = {"Ackley": _sc(_ackley, -5, 5), "Rosenbrock": _sc(_rosenbrock, -2.048, 2.048),
          "Griewank": _sc(_griewank, -600, 600)}


def c_random(f, seed):
    rng = np.random.default_rng(1000 + seed)
    best, hist = np.inf, []
    for _ in range(C_BUDGET):
        best = min(best, f(rng.random(C_D)))
        hist.append(best)
    return np.array(hist), 0.0


def c_picobo(f, seed):
    obj = {"t": 0.0}

    def timed(u):
        t = time.perf_counter()
        v = f(u)
        obj["t"] += time.perf_counter() - t
        return v
    t0 = time.perf_counter()
    res = minimize(timed, d=C_D, budget=C_BUDGET, seed=seed, preset=None)
    over = time.perf_counter() - t0 - obj["t"]
    # Running minimum over evaluations in order (fair start; minimize()'s own history
    # flattens the initial design to its best, which would start the curve too low).
    return np.minimum.accumulate(np.asarray(res["y"], dtype=float))[:C_BUDGET], over


def c_cma(f, seed):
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
        es = cma.CMAEvolutionStrategy(0.5 * np.ones(C_D), 0.2,
                                      {"bounds": [0, 1], "seed": seed + 1, "verbose": -9,
                                       "maxfevals": C_BUDGET})
        best, hist = np.inf, []
        while not es.stop() and len(hist) < C_BUDGET:
            sols = es.ask()
            ys = [timed(s) for s in sols]
            es.tell(sols, ys)
            for y in ys:
                best = min(best, y)
                hist.append(best)
                if len(hist) >= C_BUDGET:
                    break
    over = time.perf_counter() - t0 - obj["t"]
    return np.array((hist + [best] * C_BUDGET)[:C_BUDGET]), over


def c_botorch(f, seed):
    import torch
    from botorch.acquisition import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.set_num_threads(1)
    dt, n_init = torch.double, 2 * C_D
    X0 = Sobol(C_D, scramble=True, seed=seed).random(n_init)
    y0 = np.array([f(x) for x in X0])
    Xt = torch.tensor(X0, dtype=dt)
    Yt = torch.tensor(-y0, dtype=dt).unsqueeze(-1)
    bounds = torch.stack([torch.zeros(C_D, dtype=dt), torch.ones(C_D, dtype=dt)])
    best, hist, over = float(y0.min()), list(np.minimum.accumulate(y0)), 0.0   # fair running-min init
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(C_BUDGET - n_init):
            t = time.perf_counter()
            model = SingleTaskGP(Xt, Yt, outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
            acqf = LogExpectedImprovement(model, best_f=Yt.max())
            cand, _ = optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=5, raw_samples=128)
            over += time.perf_counter() - t
            x = cand.detach().numpy().ravel()
            yv = f(x)
            Xt = torch.cat([Xt, cand.detach()])
            Yt = torch.cat([Yt, torch.tensor([[-yv]], dtype=dt)])
            best = min(best, yv)
            hist.append(best)
    return np.array(hist), over


def cma_compute():
    """Expensive part (cacheable): median curves + per-decision overhead."""
    methods = [("random", c_random), ("picoBO", c_picobo)]
    if have["cma"]:
        methods.insert(1, ("CMA-ES", c_cma))
    if HEAVY and have["botorch"]:
        methods.append(("BoTorch", c_botorch))
    order = [n for n, _ in methods]
    n_dec = {"picoBO": C_BUDGET, "CMA-ES": C_BUDGET, "random": C_BUDGET,
             "BoTorch": C_BUDGET - 2 * C_D}
    curves = {b: {} for b in CBENCH}
    over_ms = {n: [] for n in order}
    for bench, f in CBENCH.items():
        for name, fn in methods:
            runs = [fn(f, s) for s in range(C_SEEDS)]
            curves[bench][name] = np.median([r[0] for r in runs], axis=0)
            over_ms[name].append(1e3 * np.mean([r[1] for r in runs]) / n_dec[name])
    med = {n: float(np.median(over_ms[n])) for n in order if n != "random"}
    return {"curves": curves, "over": med, "order": order}


def cma_render(data):
    """Cheap part (re-runs on cosmetic changes): draw the figure from cached data."""
    order, curves = data["order"], data["curves"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    ev = np.arange(1, C_BUDGET + 1)
    for ax, bench in zip(axes, CBENCH):
        for name in order:
            z, lw = _z(name)
            ax.plot(ev, np.maximum(curves[bench][name], 1e-9), lw=lw, zorder=z, color=COL[name], label=name)
        ax.set_yscale("log")
        ax.set_xlabel("evaluations")
        ax.set_title(f"{bench} ({C_D}-D)", fontsize=11)
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("best value found (log)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Quality vs. evaluations on {C_D}-D benchmarks  (median of {C_SEEDS} seeds, lower is better)",
                 fontsize=12, y=1.03)
    fig.tight_layout()
    return fig_to_b64(fig)


def cma_time_figure(data, costs=(0.001, 0.010, 0.050, 0.100)):
    """Same curves, but x = MODELLED wall-clock for a given per-evaluation cost:
    wall-clock(k) = k * (objective_cost + method's median per-decision overhead).
    Rows = objective cost; columns = benchmark. On this axis the methods with a
    small per-decision overhead (picoBO, CMA-ES) are compressed to the left of
    BoTorch, whose per-decision overhead is several times a 10-100 ms objective."""
    order, curves, over = data["order"], data["curves"], data["over"]
    k = np.arange(1, C_BUDGET + 1)
    fig, axes = plt.subplots(len(costs), len(CBENCH), figsize=(13, 3.7 * len(costs)), squeeze=False)
    for r, c in enumerate(costs):
        for ci, bench in enumerate(CBENCH):
            ax = axes[r][ci]
            for name in order:
                z, lw = _z(name)
                o = over.get(name, 0.0) / 1e3               # s/decision (0 for random)
                t = k * (c + o)
                ax.plot(t, np.maximum(curves[bench][name], 1e-9), lw=lw, zorder=z,
                        color=COL[name], label=name)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(True, which="both", alpha=0.22)
            if r == 0:
                ax.set_title(f"{bench} ({C_D}-D)", fontsize=11)
            if r == len(costs) - 1:
                ax.set_xlabel("modelled wall-clock (s)")
            if ci == 0:
                ax.set_ylabel(f"{c * 1e3:.0f} ms / eval\nbest value (log)")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Same benchmarks, wall-clock on the x-axis: best value vs. modelled time\n"
                 "= evaluations × (objective cost + measured per-decision overhead)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    return fig_to_b64(fig)


def cma_time_table(data, costs=(0.001, 0.010, 0.050, 0.100)):
    """For each objective cost: how many evaluations each method fits in a fixed
    wall-clock budget, and the best value it reaches there."""
    order, curves, over = data["order"], data["curves"], data["over"]
    # budget = time for picoBO to finish all C_BUDGET evals at the larger cost, rounded
    rows = ""
    for c in costs:
        budget_s = C_BUDGET * (c + over.get("picoBO", 0.0) / 1e3)
        cells = ""
        for name in order:
            o = over.get(name, 0.0) / 1e3
            n_fit = int(min(C_BUDGET, budget_s // (c + o)))
            n_fit = max(n_fit, 1)
            # median final value across benchmarks at that eval count
            vals = [curves[b][name][n_fit - 1] for b in CBENCH]
            cells += f"<td>{n_fit} evals<span class='muted'> → {np.median(vals):.3g}</span></td>"
        rows += f"<tr><td class='m'>{c * 1e3:.0f} ms/eval, {budget_s:.1f}s budget</td>{cells}</tr>"
    hdr = "".join(f"<th>{n}</th>" for n in order)
    return (f"<p class='muted'>In a fixed wall-clock budget (set to the time picoBO needs for all "
            f"{C_BUDGET} evaluations), how many evaluations each method completes &mdash; and the median "
            f"best value it reaches (lower is better):</p>"
            f"<table><thead><tr><th>objective cost / budget</th>{hdr}</tr></thead>"
            f"<tbody>{rows}</tbody></table>")


def cma_overhead_table(med, order):
    pico = med.get("picoBO", 0.0)
    rows = ""
    for name in [n for n in order if n != "random"]:
        rows += f"<tr><td class='m'>{name}</td><td>{med[name]:.2f} ms</td></tr>"
    body = (f"<table><thead><tr><th>method</th><th>overhead / decision</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>")
    costs = ""
    for c in (10.0, 100.0):
        cells = ""
        for name in [n for n in order if n != "random"]:
            o = med[name]
            cells += f"<td>{c + o:.1f} ms<span class='muted'> ({o / c * 100:.0f}%)</span></td>"
        costs += f"<tr><td class='m'>{c:.0f} ms objective</td>{cells}</tr>"
    hdr = "".join(f"<th>{n}</th>" for n in order if n != "random")
    cost_tbl = (f"<table><thead><tr><th>wall-clock per evaluation</th>{hdr}</tr></thead>"
                f"<tbody>{costs}</tbody></table>")
    note = ""
    if "CMA-ES" in med and "BoTorch" in med:
        bo = med["BoTorch"]
        note = (f"<p class='hi'>picoBO decides in ~{pico:.1f} ms per step (CMA-ES: "
                f"{med['CMA-ES']:.2f} ms; the table above shows what that adds to a 10 ms and a "
                f"100 ms objective). BoTorch progresses about as fast per evaluation but decides in "
                f"~{bo:.0f} ms (about {bo / max(pico, 1e-9):.0f}&times; picoBO's), about "
                f"{bo / 100:.0f}&times; the cost of a 100 ms and {bo / 10:.0f}&times; that of a "
                f"10 ms objective.</p>")
    elif "CMA-ES" in med:
        note = (f"<p class='hi'>picoBO decides in ~{pico:.1f} ms per step (CMA-ES: "
                f"{med['CMA-ES']:.2f} ms; the table above shows what that adds to a 10 ms and a "
                f"100 ms objective). (Run with <code>HEAVY=1</code> to add BoTorch, which takes "
                f"longer per decision.)</p>")
    return body + cost_tbl + note


# =============================================================================
# 2b. ARD interpretability -- which inputs actually matter
# =============================================================================
A_D = 10
A_ACTIVE = {1: "strong", 4: "medium", 7: "weak"}


def _ard_objective(x):
    x = np.asarray(x, dtype=float)
    return float(np.sin(3.0 * np.pi * x[1]) + 2.0 * (x[4] - 0.5) ** 2 + 0.8 * x[7])


def ard_compute():
    X = Sobol(A_D, scramble=True, seed=1).random(80)
    y = np.array([_ard_objective(x) for x in X])
    gp = GP(A_D, kernel="matern52", noise=1e-6, ard_mode="full")
    gp.fit(X, y, n_restarts=8)
    ls = gp.get_lengthscales()
    rel = (1.0 / ls)
    rel = rel / rel.max()
    order = np.argsort(rel)[::-1]
    gap = float(rel[order[len(A_ACTIVE) - 1]] / max(rel[order[len(A_ACTIVE)]], 1e-12))
    return {"rel": rel, "gap": gap, "recovered": bool(set(order[:len(A_ACTIVE)]) == set(A_ACTIVE))}


def ard_render(data):
    rel = data["rel"]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    colors = [ACC if d in A_ACTIVE else GREY for d in range(A_D)]
    ax.bar(np.arange(A_D), rel, color=colors, edgecolor="white", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(A_D))
    ax.set_xlabel("input dimension")
    ax.set_ylabel("ARD relevance\n1 / lengthscale (log)")
    ax.set_title("picoBO recovers which inputs matter (mint = truly active)", fontsize=11)
    for d, lbl in A_ACTIVE.items():
        ax.annotate(lbl, (d, rel[d]), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=8, color=ACC)
    ax.grid(True, axis="y", which="both", alpha=0.25)
    fig.tight_layout()
    return fig_to_b64(fig)


# =============================================================================
# 3. Real HPO: an 8-hyperparameter MLP on digits, in the CMA-ES regime
# =============================================================================
M_D, M_BUDGET, M_SEEDS = 8, 200, min(NREP, 5)


def mlp_setup():
    from sklearn.datasets import load_digits
    from sklearn.metrics import log_loss
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    X, y = load_digits(return_X_y=True)
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.33, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
    labels = np.arange(10)

    def model(u):
        u = np.asarray(u, dtype=float)
        return MLPClassifier(
            solver="adam", max_iter=60, random_state=0,
            hidden_layer_sizes=(int(round(10 ** (0.7 + 1.1 * u[0]))),
                                int(round(10 ** (0.7 + 1.1 * u[1])))),
            alpha=10 ** (-6 + 7 * u[2]), learning_rate_init=10 ** (-4 + 2.5 * u[3]),
            beta_1=0.7 + 0.29 * u[4], beta_2=0.9 + 0.099 * u[5],
            epsilon=10 ** (-9 + 7 * u[6]), batch_size=int(round(32 + 224 * u[7])))

    def logloss(u):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = model(u).fit(Xtr, ytr)
        return float(log_loss(yva, m.predict_proba(Xva), labels=labels))

    def error(u):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = model(u).fit(Xtr, ytr)
        return 100.0 * (1.0 - m.score(Xva, yva))
    return logloss, error


def m_random(ll, seed):
    rng = np.random.default_rng(seed)
    best, bu, hist = np.inf, None, []
    for _ in range(M_BUDGET):
        u = rng.random(M_D)
        v = ll(u)
        if v < best:
            best, bu = v, u
        hist.append(best)
    return np.array(hist), bu, 0.0


def m_picobo(ll, seed):
    obj = {"t": 0.0}

    def timed(u):
        t = time.perf_counter()
        v = ll(u)
        obj["t"] += time.perf_counter() - t
        return v
    t0 = time.perf_counter()
    res = minimize(timed, d=M_D, budget=M_BUDGET, seed=seed, preset=None)
    over = time.perf_counter() - t0 - obj["t"]
    curve = np.minimum.accumulate(np.asarray(res["y"], dtype=float))[:M_BUDGET]   # fair running-min
    return curve, res["best_x"], over


def m_cma(ll, seed):
    import cma
    obj = {"t": 0.0}

    def timed(u):
        t = time.perf_counter()
        v = ll(u)
        obj["t"] += time.perf_counter() - t
        return v
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = cma.CMAEvolutionStrategy(0.5 * np.ones(M_D), 0.2,
                                      {"bounds": [0, 1], "seed": seed + 1, "verbose": -9,
                                       "maxfevals": M_BUDGET})
        best, bu, hist = np.inf, None, []
        while not es.stop() and len(hist) < M_BUDGET:
            sols = es.ask()
            ys = [timed(s) for s in sols]
            es.tell(sols, ys)
            for s, y in zip(sols, ys):
                if y < best:
                    best, bu = y, s
                hist.append(best)
                if len(hist) >= M_BUDGET:
                    break
    over = time.perf_counter() - t0 - obj["t"]
    return np.array((hist + [best] * M_BUDGET)[:M_BUDGET]), bu, over


def m_botorch(ll, seed):
    import torch
    from botorch.acquisition import LogExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Standardize
    from botorch.optim import optimize_acqf
    from gpytorch.mlls import ExactMarginalLogLikelihood

    torch.set_num_threads(1)
    dt, n_init = torch.double, 2 * M_D
    X0 = Sobol(M_D, scramble=True, seed=seed).random(n_init)
    y0 = np.array([ll(x) for x in X0])
    Xt = torch.tensor(X0, dtype=dt)
    Yt = torch.tensor(-y0, dtype=dt).unsqueeze(-1)
    bounds = torch.stack([torch.zeros(M_D, dtype=dt), torch.ones(M_D, dtype=dt)])
    best, bu, over = float(y0.min()), X0[int(np.argmin(y0))], 0.0
    hist = list(np.minimum.accumulate(y0))                                       # fair running-min init
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(M_BUDGET - n_init):
            t = time.perf_counter()
            model = SingleTaskGP(Xt, Yt, outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
            acqf = LogExpectedImprovement(model, best_f=Yt.max())
            cand, _ = optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=5, raw_samples=128)
            over += time.perf_counter() - t
            u = cand.detach().numpy().ravel()
            v = ll(u)
            Xt = torch.cat([Xt, cand.detach()])
            Yt = torch.cat([Yt, torch.tensor([[-v]], dtype=dt)])
            if v < best:
                best, bu = v, u
            hist.append(best)
    return np.array(hist), bu, over


def m_optuna(ll, seed):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    obj, hist, best, bu = {"t": 0.0}, [], [np.inf], [None]

    def objective(trial):
        u = np.array([trial.suggest_float(f"x{i}", 0.0, 1.0) for i in range(M_D)])
        t = time.perf_counter()
        v = ll(u)
        obj["t"] += time.perf_counter() - t
        if v < best[0]:
            best[0], bu[0] = v, u
        hist.append(best[0])
        return v
    t0 = time.perf_counter()
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=M_BUDGET)
    over = time.perf_counter() - t0 - obj["t"]
    return np.array(hist[:M_BUDGET]), bu[0], over


def m_skopt(ll, seed):
    from skopt import gp_minimize
    obj, hist, best, bu = {"t": 0.0}, [], [np.inf], [None]

    def f(x):
        u = np.asarray(x, dtype=float)
        t = time.perf_counter()
        v = ll(u)
        obj["t"] += time.perf_counter() - t
        if v < best[0]:
            best[0], bu[0] = v, u
        hist.append(best[0])
        return v
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp_minimize(f, [(0.0, 1.0)] * M_D, n_calls=M_BUDGET, n_initial_points=2 * M_D,
                    acq_func="EI", random_state=seed)
    over = time.perf_counter() - t0 - obj["t"]
    h = np.array(hist[:M_BUDGET])
    if len(h) < M_BUDGET:
        h = np.concatenate([h, np.full(M_BUDGET - len(h), h[-1])])
    return h, bu[0], over


# Real-HPO method registry. Optuna and scikit-optimize are added here (only in the
# MLP section). Cache is augmented per method: existing curves are reused, so adding
# a method only computes that method.
def mlp_compute():
    ll, error = mlp_setup()
    methods = [("random", m_random), ("picoBO", m_picobo)]
    if have["cma"]:
        methods.insert(1, ("CMA-ES", m_cma))
    if have.get("optuna"):
        methods.append(("Optuna", m_optuna))
    if have.get("skopt"):
        methods.append(("scikit-optimize", m_skopt))
    if HEAVY and have["botorch"]:
        methods.append(("BoTorch", m_botorch))
    order = [n for n, _ in methods]
    n_dec = {"picoBO": M_BUDGET, "CMA-ES": M_BUDGET, "random": M_BUDGET, "Optuna": M_BUDGET,
             "BoTorch": M_BUDGET - 2 * M_D, "scikit-optimize": M_BUDGET - 2 * M_D}

    ckey = f"mlp{M_BUDGET}"                          # budget in key so a budget change recomputes
    prev = _cache_load(ckey) or {"curves": {}, "over": {}, "ferr": {}}
    curves, over_ms, ferr = prev["curves"], prev["over"], prev["ferr"]
    obj_ms = prev.get("obj_ms")
    if obj_ms is None:                              # measure the median fit (objective) time once
        rng = np.random.default_rng(12345)
        ts = []
        for _ in range(15):
            u = rng.random(M_D)
            t = time.perf_counter()
            ll(u)
            ts.append(time.perf_counter() - t)
        obj_ms = float(np.median(ts) * 1e3)

    def _snapshot():
        _cache_save(ckey, {"curves": curves, "over": over_ms, "ferr": ferr, "obj_ms": obj_ms})
    _snapshot()
    for name, fn in methods:
        if name in curves:                          # reuse already-computed method
            continue
        runs = [fn(ll, s) for s in range(M_SEEDS)]
        curves[name] = np.median([r[0] for r in runs], axis=0)
        over_ms[name] = 1e3 * np.mean([r[2] for r in runs]) / n_dec[name]
        ferr[name] = float(np.median([error(r[1]) for r in runs]))
        _snapshot()                                 # save after each method -> resumable
    return {"curves": curves, "over": over_ms, "ferr": ferr, "order": order, "obj_ms": obj_ms}


def mlp_render(data):
    """Cheap part: figure + table + note from cached data."""
    curves, over_ms, ferr, order = data["curves"], data["over"], data["ferr"], data["order"]
    ev = np.arange(1, M_BUDGET + 1)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for name in order:
        z, lw = _z(name)
        ax.plot(ev, curves[name], lw=lw, zorder=z, color=COL[name], label=f"{name}  ({ferr[name]:.2f}% err)")
    ax.set_yscale("log")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("validation log-loss (log, lower is better)")
    ax.set_title(f"8-HP MLP on digits (median of {M_SEEDS} seeds)", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    b64 = fig_to_b64(fig)
    rows = ""
    for name in order:
        over = "&mdash;" if name == "random" else f"{over_ms[name]:.1f} ms"
        rows += (f"<tr><td class='m'>{name}</td><td>{curves[name][-1]:.3f}</td>"
                 f"<td>{ferr[name]:.2f}%</td><td>{over}</td></tr>")
    tbl = (f"<table><thead><tr><th>method</th><th>final log-loss</th><th>final error</th>"
           f"<th>overhead / decision</th></tr></thead><tbody>{rows}</tbody></table>")
    # Factual summary built from the numbers in the table (errors compared as displayed).
    pico_o, pico_err, pico_ll = over_ms.get("picoBO", 0.0), ferr["picoBO"], curves["picoBO"][-1]
    shown = {n: round(ferr[n], 2) for n in order}
    lowest = min(shown[n] for n in order if n != "random")
    if shown["picoBO"] <= lowest:
        tied = [n for n in order if n not in ("picoBO", "random") and shown[n] == shown["picoBO"]]
        rank = "no method has a lower final error" + (
            f" ({', '.join(tied)} has the same)" if tied else "")
    else:
        lower = [n for n in order if shown[n] < shown["picoBO"]]
        rank = f"{', '.join(lower)} reach a lower final error"
    slow = [f"{n} ~{over_ms[n]:.0f}&nbsp;ms" for n in ("BoTorch", "scikit-optimize") if n in over_ms]
    fast = [f"{n} ~{over_ms[n]:.1f}&nbsp;ms" for n in ("Optuna", "CMA-ES") if n in over_ms]
    per = slow + fast
    note = (f"<p class='hi'>Over {M_BUDGET} evaluations picoBO reaches <b>{pico_err:.2f}% error</b> / "
            f"{pico_ll:.4f} log-loss, with ~{pico_o:.1f}&nbsp;ms per decision; random search reaches "
            f"{ferr.get('random', 0):.2f}%. In this run {rank}."
            + (f" Per decision: {', '.join(per)}." if per else "") + "</p>")
    return b64, tbl + note


def mlp_time_figure(data):
    """MLP log-loss vs. real wall-clock: here the objective has a genuine cost
    (one fit per evaluation), so wall-clock(k) = k * (fit time + method's per-decision
    overhead). Methods with a small per-decision overhead (see the MLP table) are
    fit-dominated; the costlier ones are stretched to the right."""
    curves, over, order, obj_s = data["curves"], data["over"], data["order"], data["obj_ms"] / 1e3
    k = np.arange(1, M_BUDGET + 1)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    for name in order:
        z, lw = _z(name)
        o = over.get(name, 0.0) / 1e3
        ax.plot(k * (obj_s + o), curves[name], lw=lw, zorder=z, color=COL[name], label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("modelled wall-clock (s)")
    ax.set_ylabel("validation log-loss (log, lower is better)")
    ax.set_title(f"8-HP MLP: log-loss vs. wall-clock  (~{data['obj_ms']:.0f} ms / fit)", fontsize=12)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    return fig_to_b64(fig)


# =============================================================================
# 4. API-example gallery -- one small figure per 01-06 example
# =============================================================================
def _branin01(u):
    x1, x2 = 15.0 * u[0] - 5.0, 15.0 * u[1]
    a, b, c = 1.0, 5.1 / (4 * np.pi ** 2), 5.0 / np.pi
    r, s, t = 6.0, 10.0, 1.0 / (8 * np.pi)
    return float(a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s)


def _branin_grid():
    g = np.linspace(0, 1, 120)
    Z = np.array([[_branin01([a, b]) for a in g] for b in g])
    return np.meshgrid(g, g), Z


def _f1d(x):
    return np.sin(3 * np.pi * x) * 0.6 + 0.5 * x


def g01(ax):
    SEEDS, B = 7, 60
    H = np.array([minimize(lambda x: float(np.sum((np.asarray(x) - 0.5) ** 2)),
                           d=5, budget=B, seed=s, preset=None)["history"] for s in range(SEEDS)])
    ev = np.arange(1, B + 1)
    ax.plot(ev, np.median(H, 0), color=ACC, lw=2, label="picoBO minimize()")
    ax.fill_between(ev, np.percentile(H, 25, 0), np.percentile(H, 75, 0), color=ACC, alpha=0.18, lw=0)
    ax.set_yscale("log")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("best value (log)")
    ax.set_title("01  minimize(): convergence, 5-D sphere", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, which="both", alpha=0.22)


def g02(ax):
    d, B, ninit = 2, 45, 8
    opt = Optimizer(n_dim=d, kernel="matern52", preset=None)
    X = Sobol(d, scramble=True, seed=0).random(ninit)
    y = np.array([_branin01(x) for x in X])
    opt.tell(X, y)
    best, pts = float(y.min()), list(X)
    for _ in range(B - ninit):
        xn = opt.suggest(f_best=best)
        yn = _branin01(xn)
        opt.tell_one(xn, yn)
        best = min(best, yn)
        pts.append(xn)
    pts = np.array(pts)
    (gx, gy), Z = _branin_grid()
    ax.contourf(gx, gy, np.log10(Z + 1), levels=18, cmap="Greys_r", alpha=0.55)
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=np.arange(len(pts)), cmap="viridis",
                    s=22, edgecolor="w", lw=0.3)
    opt_x = np.array([[(-np.pi + 5) / 15, 12.275 / 15], [(np.pi + 5) / 15, 2.275 / 15],
                      [(9.42478 + 5) / 15, 2.475 / 15]])
    ax.scatter(opt_x[:, 0], opt_x[:, 1], marker="*", s=130, c=SECOND,
               edgecolor="k", lw=0.4, label="optima")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("02  ask/tell: BO homing in on Branin", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("eval order", fontsize=8)


def g03(ax):
    rng = np.random.default_rng(3)
    Xtr = np.sort(rng.random(9))[:, None]
    ytr = _f1d(Xtr.ravel())
    gp = GP(n_dim=1, kernel="matern52", noise=1e-6)
    gp.fit(Xtr, ytr, n_restarts=4)
    xs = np.linspace(0, 1, 300)[:, None]
    m, s = gp.predict(xs)
    xr = xs.ravel()
    ax.plot(xr, _f1d(xr), color=GREY, lw=1.5, ls="--", label="true function")
    ax.plot(xr, m, color=ACC, lw=2, label="GP mean")
    ax.fill_between(xr, m - 2 * s, m + 2 * s, color=ACC, alpha=0.18, lw=0, label="±2σ")
    ax.scatter(Xtr.ravel(), ytr, c=INK, s=28, zorder=5, label="observations")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("03  raw GP: posterior mean ± 2σ", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.22)


def g04(ax):
    rng = np.random.default_rng(4)
    sig = 0.12
    Xtr = np.sort(rng.random(22))[:, None]
    ytr = _f1d(Xtr.ravel()) + sig * rng.standard_normal(22)
    xs = np.linspace(0, 1, 300)[:, None]
    gfix = GP(n_dim=1, kernel="matern52", noise=1e-6, learn_noise=False)
    gfix.fit(Xtr, ytr, n_restarts=4)
    glearn = GP(n_dim=1, kernel="matern52", noise=1e-2, learn_noise=True)
    glearn.fit(Xtr, ytr, n_restarts=4)
    mf, _ = gfix.predict(xs)
    ml, sl = glearn.predict(xs)
    xr = xs.ravel()
    ax.plot(xr, _f1d(xr), color=GREY, lw=1.5, ls="--", label="true signal")
    ax.plot(xr, mf, color=SECOND, lw=1.5, label="fixed 1e-6 (overfits noise)")
    ax.plot(xr, ml, color=ACC, lw=2, label="learn_noise=True")
    ax.fill_between(xr, ml - 2 * sl, ml + 2 * sl, color=ACC, alpha=0.15, lw=0)
    ax.scatter(Xtr.ravel(), ytr, c=INK, s=16, alpha=0.6, zorder=5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("04  learn_noise: signal vs noise", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(True, alpha=0.22)


def g05(ax):
    d, ninit, q = 2, 10, 6
    opt = OptimizerV2(n_dim=d, kernel="matern52")
    X = Sobol(d, scramble=True, seed=1).random(ninit)
    y = np.array([_branin01(x) for x in X])
    opt.tell(X, y)
    batch = np.asarray(opt.suggest_batch(q, f_best=float(y.min())))
    (gx, gy), Z = _branin_grid()
    ax.contourf(gx, gy, np.log10(Z + 1), levels=18, cmap="Greys_r", alpha=0.55)
    ax.scatter(X[:, 0], X[:, 1], c=GREY, s=26, edgecolor="w", lw=0.3, label="initial design")
    ax.scatter(batch[:, 0], batch[:, 1], c=ACC, s=80, marker="D",
               edgecolor="k", lw=0.5, label=f"q={q} batch")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("05  batch: one round of q diverse points", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")


def g06(ax):
    NW, N = 4, 32
    rng = np.random.default_rng(0)
    dur = np.clip(rng.lognormal(-1.2, 0.7, N), 0.03, 2.0)
    free = np.zeros(NW)
    abars = []
    for k in range(N):
        w = int(np.argmin(free))
        abars.append((w, free[w], dur[k]))
        free[w] += dur[k]
    a_wall = free.max()
    sbars, t = [], 0.0
    for r in range(0, N, NW):
        block = dur[r:r + NW]
        for i, dd in enumerate(block):
            sbars.append((i, t, dd))
        t += block.max()
    s_wall = t
    wall = max(a_wall, s_wall)

    def draw(bars, y0, color, w, tag, util):
        for wk, st, dd in bars:
            ax.barh(y0 + wk * 0.9, dd, left=st, height=0.8, color=color, edgecolor="w", lw=0.4)
        ax.text(wall * 1.02, y0 + 1.5, f"{tag}\n{w:.1f}s · {util:.0%} busy", fontsize=8, va="center")
    draw(abars, 0, ACC, a_wall, "async", dur.sum() / (a_wall * NW))
    draw(sbars, 5.5, SECOND, s_wall, "sync (barrier)", dur.sum() / (s_wall * NW))
    ax.set_yticks([1.5, 7.0])
    ax.set_yticklabels(["async", "sync"])
    ax.set_xlabel("wall-clock time (s)")
    ax.set_title("06  async vs sync: worker-time*", fontsize=10)
    ax.set_xlim(0, wall * 1.3)
    ax.grid(True, axis="x", alpha=0.22)


def gallery_section():
    fig, axes = plt.subplots(3, 2, figsize=(12, 13))
    for fn, ax in zip([g01, g02, g03, g04, g05, g06], axes.ravel()):
        fn(ax)
    fig.tight_layout()
    return fig_to_b64(fig)


# =============================================================================
# Assemble the page
# =============================================================================
def versions():
    import scipy
    v = {"python": platform.python_version(), "numpy": np.__version__,
         "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}
    if have["sklearn"]:
        import sklearn
        v["scikit-learn"] = sklearn.__version__
    if have["cma"]:
        import cma
        v["cma"] = cma.__version__
    if have["botorch"] and HEAVY:
        import botorch
        import torch
        v["botorch"], v["torch"] = botorch.__version__, torch.__version__
    return v


print(f"Generating overview: NREP={NREP}, HEAVY={HEAVY}, "
      f"have={{cma:{have['cma']}, sklearn:{have['sklearn']}, botorch:{have['botorch']}}}")

print("  [1/4] Hartmann-6 ...")


def _compute_hartmann():
    d = {"picoBO": [h_picobo(s) for s in range(NREP)]}
    if HEAVY and have["botorch"]:
        print("        + BoTorch (slow) ...")
        d["BoTorch"] = [h_botorch(s) for s in range(NREP)]
    return d


h_data = cached("hartmann", _compute_hartmann)
h_order = [n for n in ("picoBO", "BoTorch") if n in h_data]
h_fig = time_panels(h_data, "best value found",
                    "Hartmann-6 (6-D): quality vs. wall-clock  —  lower is better",
                    hline=F_STAR, order=h_order)


def fixed_time_table():
    budgets = [0.05, 0.1, 0.5, 2.0]
    head = "".join(f"<th>{b:g}s</th>" for b in budgets)
    body = ""
    for name in h_order:
        runs = h_data[name]
        cells = "".join(
            f"<td>{np.median([value_by_time(tb, t, b) for b, t in runs]):.3f}</td>" for tb in budgets)
        body += f"<tr><td class='m'>{esc(name)}</td>{cells}</tr>"
    med_pico = np.median([t[-1] for _, t in h_data["picoBO"]])
    note = ""
    if "BoTorch" in h_data:
        med_bo = np.median([t[-1] for _, t in h_data["BoTorch"]])
        note = (f"<p class='hi'>picoBO completes its whole {H_BUDGET}-evaluation loop in a median "
                f"<b>{med_pico * 1e3:.0f} ms</b>; BoTorch needs <b>{med_bo:.1f} s</b> "
                f"(&times;{med_bo / max(med_pico, 1e-9):.0f}) for the same budget.</p>")
    return (f"<table><thead><tr><th>median best value by&hellip;</th>{head}</tr></thead>"
            f"<tbody>{body}</tbody></table>"
            f"<p class='muted'>Lower is better; global optimum f* = {F_STAR}. The objective is "
            f"essentially free, so wall-clock is the time the optimizer spends deciding where to "
            f"sample.</p>{note}")


h_table = fixed_time_table()

print("  [2/4] Moderate-D vs CMA-ES ...")
c_data = cached(f"cma{C_BUDGET}", cma_compute)      # budget in key so a budget change recomputes
c_fig = cma_render(c_data)
c_table = cma_overhead_table(c_data["over"], c_data["order"])
c_time_fig = cma_time_figure(c_data)
c_time_tbl = cma_time_table(c_data)

print("  [2b] ARD interpretability ...")
a_data = cached("ard", ard_compute)
a_fig = ard_render(a_data)

m_fig, m_block = "", ""
if have["sklearn"]:
    print("  [3/4] Real HPO (MLP on digits) ...")
    m_data = mlp_compute()          # self-caches; only new methods (Optuna/skopt) compute
    m_fig, m_block = mlp_render(m_data)
    m_time_fig = mlp_time_figure(m_data)

print("  [4/4] API-example gallery ...")
gal_fig = gallery_section()

ver = versions()
cpu = platform.processor() or platform.machine()
ver_str = ", ".join(f"{k} {v}" for k, v in ver.items())

EXAMPLES = [
    ("01_minimize.py", "One-line BO with minimize()"),
    ("02_ask_tell_loop.py", "Drive the loop yourself (ask/tell)"),
    ("03_low_level_gp.py", "Raw GP: fit / predict / LOO / rank-1 update"),
    ("04_noisy_objective.py", "Jointly learn observation noise"),
    ("05_batched.py", "Batch BO (kb / ts / qei ...)"),
    ("06_async_pool.py", "Asynchronous BO over a worker pool"),
    ("07_vs_botorch.py", "Head-to-head vs. BoTorch on Hartmann-6: quality and wall-clock"),
    ("08_vs_cma.py", "vs. CMA-ES on 10-D benchmarks: quality per evaluation and decision cost"),
    ("09_hpo_vs_cma.py", "Real 8-HP MLP tuning vs. CMA-ES: quality and decision cost"),
    ("10_ard_active_dims.py", "ARD lengthscales indicate which inputs matter"),
]
ex_rows = "".join(f"<tr><td class='m'><a href='{f}'>{f}</a></td><td>{esc(d)}</td></tr>"
                  for f, d in EXAMPLES)

# Section numbering (the MLP section is present only when scikit-learn is installed).
N_ARD = 3
N_MLP = 4 if m_fig else None
N_GALLERY = 5 if m_fig else 4
N_TABLE = N_GALLERY + 1

mlp_html = ""
if m_fig:
    mlp_html = f"""
  <h2>{N_MLP} &nbsp; Real hyperparameter tuning: an 8-knob MLP on digits</h2>
  <p class="muted">Tuning eight continuous hyperparameters of a two-hidden-layer MLP (both
     layer sizes, L2 alpha, learning rate, Adam's beta_1/beta_2/epsilon, batch size) on
     scikit-learn's digits. Each fit costs ~50&ndash;150&nbsp;ms &mdash; the same D&nbsp;=&nbsp;5&ndash;20,
     sub-second-evaluation regime. We optimise validation <b>log-loss</b> (smooth, so the GP can
     model it; raw 0/1 error has a divergence cliff BO gets stuck on) and report the resulting
     error.</p>
  <figure><img alt="MLP tuning vs evaluations" src="data:image/png;base64,{m_fig}"></figure>
  {m_block}
  <h3 style="font-size:16px;margin:26px 0 2px">The same tuning, on a wall-clock axis</h3>
  <p class="muted">Unlike the synthetic benchmarks, here the objective has a real cost
     (~{m_data['obj_ms']:.0f}&nbsp;ms per fit), so we can plot log-loss against actual wall-clock =
     evaluations&nbsp;&times;&nbsp;(fit&nbsp;time&nbsp;+&nbsp;per-decision overhead). picoBO, Optuna and
     CMA-ES decide in a few milliseconds or less (see the table above), so their time is dominated by
     the fits; BoTorch and scikit-optimize take longer per decision than one fit, so their curves are
     shifted to the right.</p>
  <figure><img alt="MLP tuning vs wall-clock" src="data:image/png;base64,{m_time_fig}"></figure>"""

skip = [n for n in ("cma", "sklearn") if not have[n]]
if not HEAVY:
    skip.append("botorch (HEAVY=1 to include)")
skip_note = ""
if skip:
    skip_note = (f"<p class='muted'>Note: {', '.join(skip)} not included when this page was "
                 f"generated. Install the optional packages (and set <code>HEAVY=1</code> for BoTorch) "
                 f"and re-run <code>make_overview.py</code> to fill in those curves.</p>")

HTML = f"""<meta charset="utf-8">
<title>picoBO Benchmarks</title>
<style>
  :root {{ --bg:#ffffff; --fg:#1c1e21; --muted:#6b7280; --card:#f7f8fa;
           --line:#e4e7ec; --accent:#1f9d8f; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg);
          font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif; }}
  .wrap {{ max-width:1000px; margin:0 auto; padding:40px 22px 70px; }}
  h1 {{ font-size:30px; margin:0 0 4px; letter-spacing:-.4px; }}
  h2 {{ font-size:21px; margin:44px 0 6px; }}
  .sub {{ color:var(--muted); margin:0 0 26px; }}
  .hero {{ background:linear-gradient(135deg,#e9faf7,#eef0ff); border:1px solid var(--line);
           border-radius:14px; padding:20px 24px; margin:24px 0 8px; }}
  .hero b {{ color:var(--accent); }}
  figure {{ margin:18px 0; }}
  img {{ width:100%; height:auto; border:1px solid var(--line); border-radius:10px; background:#fff; }}
  table {{ border-collapse:collapse; width:100%; margin:14px 0; font-size:14px; }}
  th,td {{ text-align:left; padding:7px 12px; border-bottom:1px solid var(--line); }}
  th {{ color:var(--muted); font-weight:600; font-size:12.5px; text-transform:uppercase; letter-spacing:.03em; }}
  td.m {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:13px; }}
  .hi {{ background:var(--card); border-left:3px solid var(--accent); padding:9px 14px;
         border-radius:6px; margin:12px 0; }}
  .muted {{ color:var(--muted); font-size:13.5px; }}
  a {{ color:var(--accent); }}
  code {{ background:var(--card); padding:1px 5px; border-radius:4px; font-size:13px; }}
  footer {{ margin-top:52px; padding-top:16px; border-top:1px solid var(--line);
            color:var(--muted); font-size:12.5px; }}
</style>
<div class="wrap">
  <h1>picoBO &mdash; benchmark overview</h1>
  <p class="sub">A small C/LAPACK Gaussian-process engine for Bayesian optimization.
     Target regime: small evaluation budgets (N &lt; ~500), D &le; ~20.</p>

  <div class="hero">
    In these runs, BoTorch progressed about as fast per evaluation as picoBO (ahead for parts of
    the budget), and picoBO ended below CMA-ES within the small budgets used here. The page
    focuses on <b>wall-clock time</b>: picoBO needs a few milliseconds per decision (about
    100&times; less than BoTorch in sections&nbsp;1 and&nbsp;2), an overhead that is small once one
    evaluation takes 100&nbsp;ms or more (see the table in section&nbsp;2).
  </div>
  {skip_note}

  <h2>1 &nbsp; Hartmann-6: quality vs. wall-clock</h2>
  <p class="muted">Same Sobol initial design ({H_INIT} points), same {H_BUDGET}-evaluation budget,
     single-threaded. The objective is cheap, so the time axis is dominated by each optimizer's
     own decision cost &mdash; the overhead that picoBO is designed to keep small.</p>
  <figure><img alt="Hartmann-6 quality vs time" src="data:image/png;base64,{h_fig}"></figure>
  <h3 style="font-size:16px;margin:22px 0 2px">Quality at a fixed time budget</h3>
  {h_table}

  <h2>2 &nbsp; Moderate dimensions vs. CMA-ES: sample-efficiency</h2>
  <p class="muted">CMA-ES is a common choice for continuous problems in ~5&ndash;20 dimensions; as an
     evolutionary method it typically uses many evaluations. In the run shown here, on standard {C_D}-D
     benchmarks, CMA-ES is ahead during the first part of the budget on Rosenbrock and Griewank, and
     picoBO has the lowest median value at the end of the {C_BUDGET}-evaluation budget on all three.
     picoBO's decisions cost a few milliseconds each, which is small once one evaluation takes
     100&nbsp;ms or more (see the table). (Scope: with a much larger budget, or with D closer to 20,
     CMA-ES may catch up.)</p>
  <figure><img alt="picoBO vs CMA-ES on 10-D benchmarks" src="data:image/png;base64,{c_fig}"></figure>
  {c_table}

  <h3 style="font-size:16px;margin:26px 0 2px">The same runs, but on a wall-clock axis</h3>
  <p class="muted">Per evaluation, BoTorch progresses about as fast as picoBO here (it can be
     ahead for much of the budget) &mdash; but it spends <b>~{c_data['over'].get('BoTorch', 0) / 1e3:.2f}&nbsp;s deciding each
     point</b> versus picoBO's ~{c_data['over'].get('picoBO', 0):.0f}&nbsp;ms. For a 10&ndash;100&nbsp;ms
     objective we therefore also compare <b>quality vs. wall-clock</b>, not only vs. evaluation count. Below,
     the x-axis is modelled time = evaluations&nbsp;&times;&nbsp;(objective cost + each method's measured
     per-decision overhead), for 1, 10, 50 and 100&nbsp;ms objectives (top to bottom). At 1&nbsp;ms picoBO's decision cost exceeds the objective cost, so per unit of time CMA-ES can
     run more evaluations (in the table below both reach the evaluation cap) &mdash; the lower edge of
     picoBO's regime; the overhead's share falls as the objective gets costlier (see the table above).
     picoBO and CMA-ES complete many more evaluations per second than BoTorch (see the table below),
     so they reach low values earlier in time; in that table picoBO has the lowest median value.</p>
  <figure><img alt="picoBO vs CMA-ES vs BoTorch on a wall-clock axis" src="data:image/png;base64,{c_time_fig}"></figure>
  {c_time_tbl}

  <h2>{N_ARD} &nbsp; Which inputs matter? Reading the ARD lengthscales</h2>
  <p class="muted">picoBO fits an automatic-relevance-determination kernel: one lengthscale per input,
     learned by maximum likelihood. A short lengthscale means the objective varies quickly along that
     axis (it matters); a long one means it is nearly flat (irrelevant). Here a 10-D function depends on
     only three inputs, and in this run an 80-point fit identifies those three &mdash; in the order
     of their strength &mdash; and separates them from the seven inert directions by a factor of
     ~{a_data['gap']:.0f} in relevance. The GP in the BO loop uses the same kind of kernel.</p>
  <figure><img alt="ARD relevance recovers the active input dimensions" src="data:image/png;base64,{a_fig}"></figure>

  {mlp_html}

  <h2>{N_GALLERY} &nbsp; The API, at a glance</h2>
  <p class="muted">A small figure for each of the core walkthrough examples (01&ndash;06). The async
     panel (06) is a worker-time schematic with simulated evaluation durations.</p>
  <figure><img alt="API example gallery" src="data:image/png;base64,{gal_fig}"></figure>

  <h2>{N_TABLE} &nbsp; All examples</h2>
  <p class="muted">Runnable, self-contained scripts in this folder.</p>
  <table><thead><tr><th>file</th><th>shows</th></tr></thead><tbody>{ex_rows}</tbody></table>

  <footer>
    Generated by <code>examples/make_overview.py</code> &mdash; stock configuration (<code>preset=None</code>), nrep={NREP}.
    Machine: {esc(cpu)}, {os.cpu_count()} logical CPUs, BLAS pinned to 1 thread.
    Package versions: {esc(ver_str)}.<br>
    Absolute times vary with hardware and package versions; re-run the script to regenerate this
    page for your own environment.
  </footer>
</div>
"""

with open(OUT, "w") as fh:
    fh.write(HTML)
print(f"wrote {OUT}")
