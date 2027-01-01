"""Real hyperparameter tuning in the CMA-ES regime: an 8-knob MLP on digits.

This is the real-world counterpart of `08_vs_cma.py`. We tune eight continuous
hyperparameters of a two-hidden-layer MLP (both layer sizes, L2 alpha, initial
learning rate, Adam's beta_1 / beta_2 / epsilon, and the batch size) on
scikit-learn's digits set. Each fit costs ~50-150 ms -- the
"cheap-but-not-free objective, D = 5-20" regime in which CMA-ES is commonly
used.

Two choices matter:
  * We optimise validation **log-loss**, not 0/1 error. Log-loss is smooth, so
    the GP surrogate can actually model it; raw error has flat plateaus and a
    near-vertical divergence cliff (a diverging learning rate jumps error to
    ~90%) that a smooth GP cannot fit -- and picoBO gets stuck on it.
  * Ranges are wide (they include genuinely bad regions) but *learnable* -- the
    learning-rate range stops short of guaranteed divergence.

The script reports, for each method, the validation log-loss after a given
number of evaluations, the final log-loss and 0/1 error, and the overhead per
decision. picoBO's decisions take a few milliseconds, which is small compared
with a ~100 ms fit. BoTorch can be added with PICOBO_BOTORCH=1; it takes
roughly 100x longer per decision.

CMA-ES (`pip install cma`) and BoTorch (`pip install botorch`, off by default)
are optional; scikit-learn is required.

Run:  python examples/09_hpo_vs_cma.py
"""
import os
import time
import warnings

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from picobo import minimize

warnings.filterwarnings("ignore", message=".*power of 2.*")

try:
    from sklearn.datasets import load_digits
    from sklearn.metrics import log_loss
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
except ImportError:
    raise SystemExit("This example needs scikit-learn:  pip install scikit-learn")

D, BUDGET, SEEDS = 8, 60, 4

# --- the tuning problem ------------------------------------------------------
_X, _y = load_digits(return_X_y=True)
_Xtr, _Xva, _ytr, _yva = train_test_split(_X, _y, test_size=0.33, random_state=0, stratify=_y)
_sc = StandardScaler().fit(_Xtr)
_Xtr, _Xva = _sc.transform(_Xtr), _sc.transform(_Xva)
_LABELS = np.arange(10)


def _model(u):
    """Map a unit-cube point to a two-hidden-layer MLP (wide, learnable ranges)."""
    u = np.asarray(u, dtype=float)
    return MLPClassifier(
        solver="adam", max_iter=60, random_state=0,
        hidden_layer_sizes=(int(round(10 ** (0.7 + 1.1 * u[0]))),      # ~5 .. 79
                            int(round(10 ** (0.7 + 1.1 * u[1])))),
        alpha=10 ** (-6 + 7 * u[2]),                                   # 1e-6 .. 10
        learning_rate_init=10 ** (-4 + 2.5 * u[3]),                    # 1e-4 .. ~0.03
        beta_1=0.7 + 0.29 * u[4], beta_2=0.9 + 0.099 * u[5],
        epsilon=10 ** (-9 + 7 * u[6]),                                 # 1e-9 .. 1e-2
        batch_size=int(round(32 + 224 * u[7])))                       # 32 .. 256


def val_logloss(u):
    """Smooth objective: validation cross-entropy of the fitted MLP."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = _model(u).fit(_Xtr, _ytr)
    return float(log_loss(_yva, m.predict_proba(_Xva), labels=_LABELS))


def val_error(u):
    """Reporting metric: validation 0/1 error (%) of the same configuration."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = _model(u).fit(_Xtr, _ytr)
    return 100.0 * (1.0 - m.score(_Xva, _yva))


# --- methods: each returns (logloss_history[BUDGET], best_u, overhead_s) ------
def run_random(seed):
    rng = np.random.default_rng(seed)
    best, best_u, hist = np.inf, None, []
    for _ in range(BUDGET):
        u = rng.random(D)
        v = val_logloss(u)
        if v < best:
            best, best_u = v, u
        hist.append(best)
    return np.array(hist), best_u, 0.0


def run_picobo(seed):
    obj = {"t": 0.0}

    def timed(u):
        t = time.perf_counter()
        v = val_logloss(u)
        obj["t"] += time.perf_counter() - t
        return v
    t0 = time.perf_counter()
    res = minimize(timed, d=D, budget=BUDGET, seed=seed, preset=None)
    overhead = time.perf_counter() - t0 - obj["t"]
    # Running minimum over evaluations in order -> fair start vs. the other methods.
    hist = np.minimum.accumulate(np.asarray(res["y"], dtype=float))[:BUDGET]
    return hist, res["best_x"], overhead


def run_cma(seed):
    import cma
    obj = {"t": 0.0}

    def timed(u):
        t = time.perf_counter()
        v = val_logloss(u)
        obj["t"] += time.perf_counter() - t
        return v
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        es = cma.CMAEvolutionStrategy(
            0.5 * np.ones(D), 0.2,
            {"bounds": [0, 1], "seed": seed + 1, "verbose": -9, "maxfevals": BUDGET})
        best, best_u, hist = np.inf, None, []
        while not es.stop() and len(hist) < BUDGET:
            sols = es.ask()
            ys = [timed(s) for s in sols]
            es.tell(sols, ys)
            for s, y in zip(sols, ys):
                if y < best:
                    best, best_u = y, s
                hist.append(best)
                if len(hist) >= BUDGET:
                    break
    overhead = time.perf_counter() - t0 - obj["t"]
    hist = (hist + [best] * BUDGET)[:BUDGET]
    return np.array(hist), best_u, overhead


def run_botorch(seed):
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
    y0 = np.array([val_logloss(x) for x in X0])
    Xt = torch.tensor(X0, dtype=dt)
    Yt = torch.tensor(-y0, dtype=dt).unsqueeze(-1)
    bounds = torch.stack([torch.zeros(D, dtype=dt), torch.ones(D, dtype=dt)])
    best = float(y0.min())
    best_u = X0[int(np.argmin(y0))]
    hist = list(np.minimum.accumulate(y0))                  # fair running-min over the init design
    overhead = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(BUDGET - n_init):
            t = time.perf_counter()
            model = SingleTaskGP(Xt, Yt, outcome_transform=Standardize(m=1))
            fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
            acqf = LogExpectedImprovement(model, best_f=Yt.max())
            cand, _ = optimize_acqf(acqf, bounds=bounds, q=1, num_restarts=5, raw_samples=128)
            overhead += time.perf_counter() - t
            u = cand.detach().numpy().ravel()
            v = val_logloss(u)
            Xt = torch.cat([Xt, cand.detach()])
            Yt = torch.cat([Yt, torch.tensor([[-v]], dtype=dt)])
            if v < best:
                best, best_u = v, u
            hist.append(best)
    return np.array(hist), best_u, overhead


# --- assemble methods --------------------------------------------------------
METHODS = [("random", run_random), ("picoBO", run_picobo)]
try:
    import cma  # noqa: F401
    METHODS.insert(1, ("CMA-ES", run_cma))
except ImportError:
    print("(cma not installed -- `pip install cma` to add the CMA-ES comparison)\n")

HAVE_BO = False
if os.environ.get("PICOBO_BOTORCH") == "1":
    try:
        import botorch  # noqa: F401
        METHODS.append(("BoTorch", run_botorch))
        HAVE_BO = True
    except ImportError:
        pass


def n_decisions(name):
    return BUDGET if name in ("picoBO", "CMA-ES") else BUDGET - 2 * D


# --- run ---------------------------------------------------------------------
print("Tuning an 8-hyperparameter MLP on digits  (validation log-loss, lower is better)")
print(f"D = {D}, budget = {BUDGET}, median of {SEEDS} seeds, single-threaded\n")

curves, overhead_ms, final_err = {}, {}, {}
for name, fn in METHODS:
    runs = [fn(s) for s in range(SEEDS)]
    curves[name] = np.median([r[0] for r in runs], axis=0)
    overhead_ms[name] = 1e3 * np.mean([r[2] for r in runs]) / n_decisions(name)
    final_err[name] = np.median([val_error(r[1]) for r in runs])

names = [n for n, _ in METHODS]
print(f"{'evals':>6} | " + " | ".join(f"{n:>9}" for n in names))
print("-" * (8 + 12 * len(names)))
for k in (10, 20, 40, BUDGET):
    print(f"{k:>6} | " + " | ".join(f"{curves[n][k - 1]:>9.3f}" for n in names))

print(f"\n{'method':>8} | {'final log-loss':>14} | {'final error':>12} | {'overhead/decision':>18}")
print("-" * 60)
for name in names:
    over = "  --  " if name == "random" else f"{overhead_ms[name]:.1f} ms"
    print(f"{name:>8} | {curves[name][-1]:>14.3f} | {final_err[name]:>11.2f}% | {over:>18}")

# --- summary -----------------------------------------------------------------
if "CMA-ES" in curves:
    # first evaluation at which picoBO reaches CMA-ES's *final* log-loss
    target = curves["CMA-ES"][-1]
    hit = curves["picoBO"] <= target
    if hit.any():
        print(f"\npicoBO first reaches CMA-ES's final log-loss ({target:.3f}) at evaluation "
              f"{int(np.argmax(hit)) + 1} of {BUDGET}.")
    else:
        print(f"\npicoBO does not reach CMA-ES's final log-loss ({target:.3f}) within "
              f"{BUDGET} evaluations.")
    print(f"Final log-loss: picoBO {curves['picoBO'][-1]:.3f}, CMA-ES {target:.3f}; "
          f"final 0/1 error: picoBO {final_err['picoBO']:.2f}%, "
          f"CMA-ES {final_err['CMA-ES']:.2f}%.")
print(f"picoBO's decisions take ~{overhead_ms['picoBO']:.1f} ms each.")
if HAVE_BO:
    print(f"BoTorch: final log-loss {curves['BoTorch'][-1]:.3f}, final 0/1 error "
          f"{final_err['BoTorch']:.2f}%, ~{overhead_ms['BoTorch']:.0f} ms per decision "
          f"(~{overhead_ms['BoTorch'] / overhead_ms['picoBO']:.0f}x picoBO).")

# --- optional plot -----------------------------------------------------------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    col = {"random": "#111111", "CMA-ES": "#8a8f98", "picoBO": "#14b8a6", "BoTorch": "#e8743b"}
    evals = np.arange(1, BUDGET + 1)
    plt.figure(figsize=(6.4, 4.2))
    for name in names:
        plt.plot(evals, curves[name], color=col[name], label=f"{name}  ({final_err[name]:.2f}% err)",
                 lw=2.6 if name == "picoBO" else 1.9, zorder=10 if name == "picoBO" else 3)
    plt.yscale("log")
    plt.xlabel("evaluations")
    plt.ylabel("validation log-loss (log scale, lower is better)")
    plt.title(f"8-HP MLP on digits: picoBO vs CMA-ES (median of {SEEDS} seeds)")
    plt.legend(frameon=False, fontsize=9)
    plt.grid(True, which="both", alpha=0.25)
    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__), "09_hpo_vs_cma.png")
    plt.savefig(out, dpi=110)
    print(f"\nsaved plot -> {out}")
except ImportError:
    print("\n(install matplotlib to also save a plot)")
