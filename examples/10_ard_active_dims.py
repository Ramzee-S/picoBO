"""Which inputs actually matter? Reading picoBO's ARD lengthscales.

A Gaussian process is often used only for its predictions. picoBO's GP also
fits an *automatic relevance determination* (ARD) kernel: one lengthscale per
input dimension, learned by maximum likelihood. A
short lengthscale means the objective changes quickly along that axis (the input
matters); a long one means the surface is nearly flat along it (the input is
close to irrelevant). So after a fit the lengthscales indicate which inputs
matter, without a separate analysis.

This example is not a race against another optimizer. It builds a 10-D function
whose value depends on only three of its inputs (with deliberately different
strengths), fits picoBO's GP to a modest sample, and checks whether the
learned lengthscales single out those three active dimensions and rank them by
how much they matter. The GP in picoBO's Bayesian optimization loop uses the
same kind of kernel.

The GP engine used here (`picobo.GP`) is a supported part of the public API.

Run:  python examples/10_ard_active_dims.py
"""
import os

# Single-threaded BLAS keeps this tiny fit fast and deterministic.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import warnings

import numpy as np

from picobo import GP

warnings.filterwarnings("ignore", message=".*power of 2.*")

D = 10                       # ambient dimensionality
ACTIVE = {1: "strong", 4: "medium", 7: "weak"}   # dim -> label; the rest are inert
N_SAMPLES = 80               # a modest design -- ARD works well before you have many points


def objective(x):
    """Value depends on only three of the ten inputs, with different strengths.

    - dim 1: a fast sinusoid          -> short lengthscale (very relevant)
    - dim 4: a moderate parabola      -> medium lengthscale
    - dim 7: a gentle linear trend    -> longer lengthscale (weakly relevant)
    dims 0,2,3,5,6,8,9 do not appear  -> lengthscale pinned long (irrelevant)
    """
    x = np.asarray(x, dtype=float)
    return (np.sin(3.0 * np.pi * x[1])          # strong, wiggly
            + 2.0 * (x[4] - 0.5) ** 2            # medium curvature
            + 0.8 * x[7])                        # weak linear trend


# --- sample the function and fit the ARD GP ----------------------------------
try:
    from scipy.stats.qmc import Sobol
    X = Sobol(D, scramble=True, seed=1).random(N_SAMPLES)
except ImportError:                              # numpy-only fallback
    X = np.random.default_rng(1).random((N_SAMPLES, D))
y = np.array([objective(x) for x in X])

gp = GP(D, kernel="matern52", noise=1e-6, ard_mode="full")
gp.fit(X, y, n_restarts=8)                        # learn one lengthscale per input

lengthscales = gp.get_lengthscales()              # length D, in [0,1]-input units
# Relevance is the inverse lengthscale, normalised so the most-relevant dim = 1.
relevance = 1.0 / lengthscales
relevance = relevance / relevance.max()


# --- report ------------------------------------------------------------------
print(f"ARD relevance from a {N_SAMPLES}-point fit of a {D}-D function "
      f"with {len(ACTIVE)} active inputs\n")
order = np.argsort(relevance)[::-1]
print(f"{'rank':>4} | {'dim':>3} | {'lengthscale':>11} | {'relevance':>9} | truth")
print("-" * 48)
for rank, d in enumerate(order, 1):
    truth = f"ACTIVE ({ACTIVE[d]})" if d in ACTIVE else "inert"
    print(f"{rank:>4} | {d:>3} | {lengthscales[d]:>11.3f} | "
          f"{relevance[d]:>9.3f} | {truth}")

recovered = set(order[:len(ACTIVE)])
ok = recovered == set(ACTIVE)
gap = relevance[order[len(ACTIVE) - 1]] / max(relevance[order[len(ACTIVE)]], 1e-12)
print(f"\nTop-{len(ACTIVE)} dimensions by relevance: {sorted(recovered)}")
print(f"True active dimensions:            {sorted(ACTIVE)}")
print(f"Recovered exactly: {ok}   (relevance gap to first inert dim: {gap:.0f}x)")
rank_of = {"strong": 0, "medium": 1, "weak": 2}
true_order = sorted(ACTIVE, key=lambda d: rank_of[ACTIVE[d]])   # [1, 4, 7]
same_order = [int(d) for d in order[:len(ACTIVE)]] == true_order
print(f"Order of the top-{len(ACTIVE)} matches the true strengths "
      f"(dim 1 > dim 4 > dim 7): {same_order}")


# --- optional plot -----------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    MINT, GREY = "#14b8a6", "#8a8f98"
    colors = [MINT if d in ACTIVE else GREY for d in range(D)]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(np.arange(D), relevance, color=colors, edgecolor="white", linewidth=0.6)
    ax.set_yscale("log")
    ax.set_xticks(np.arange(D))
    ax.set_xlabel("input dimension")
    ax.set_ylabel("ARD relevance = 1 / lengthscale (log, normalised)")
    ax.set_title("picoBO recovers which inputs matter (mint = truly active)", fontsize=11)
    for d, lbl in ACTIVE.items():
        ax.annotate(lbl, (d, relevance[d]), textcoords="offset points",
                    xytext=(0, 4), ha="center", fontsize=8, color=MINT)
    ax.grid(True, axis="y", which="both", alpha=0.25)
    fig.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "10_ard_active_dims.png")
    fig.savefig(out, dpi=110)
    print(f"\nsaved plot -> {out}")
except ImportError:
    print("\n(install matplotlib to also save a plot)")
