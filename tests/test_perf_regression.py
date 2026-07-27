"""Performance regression test suite for picoBO.

Run this after any code change to verify performance hasn't degraded.
Reports timing for all key operations and flags regressions.
"""
import sys, time, json
import numpy as np
from pathlib import Path

sys.path.insert(0, "python")
from picobo import GP

RESULTS_FILE = Path("bench/perf_baseline.json")


def timed(fn, n_repeats=1):
    """Time a function, return median of n_repeats in seconds."""
    times = []
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return np.median(times), result


def make_data(N, D, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.rand(N, D)
    y = np.sin(5 * X[:, 0]) + (0.5 * np.cos(3 * X[:, 1]) if D > 1 else 0)
    return X, y


def run_benchmark(N, D, kernel="rbf", n_restarts=3):
    X, y = make_data(N, D)
    X_test = np.random.rand(1000, D)

    gp = GP(n_dim=D, kernel=kernel, noise=1e-4)

    # Fit
    t_fit, _ = timed(lambda: gp.fit(X, y, n_restarts=n_restarts))

    # Predict (mean+std)
    t_pred, _ = timed(lambda: gp.predict(X_test), n_repeats=3)

    # Predict (mean only)
    t_pred_mean, _ = timed(lambda: gp.predict_mean(X_test), n_repeats=3)

    # EI acquisition
    f_best = y.min()
    t_ei, _ = timed(lambda: gp.acquisition_ei(X_test, f_best), n_repeats=3)

    # LOO diagnostics
    t_loo, diag = timed(lambda: gp.diagnostics(), n_repeats=3)

    # Update (5 updates, report median)
    update_times = []
    for _ in range(5):
        x_new = np.random.rand(D)
        t_upd, _ = timed(lambda: gp.update(x_new, 0.5))
        update_times.append(t_upd)
    t_upd = np.median(update_times)

    return {
        "N": N, "D": D, "kernel": kernel,
        "fit_ms": t_fit * 1000,
        "predict_ms": t_pred * 1000,
        "predict_mean_ms": t_pred_mean * 1000,
        "ei_ms": t_ei * 1000,
        "loo_ms": t_loo * 1000,
        "update_ms": t_upd * 1000,
        "loo_r2": diag["loo_r2"],
    }


# ── Benchmark Configurations ──────────────────────────────────────
CONFIGS = [
    (20, 2, "rbf", 1),
    (50, 2, "rbf", 3),
    (50, 5, "rbf", 3),
    (100, 5, "rbf", 3),
    (200, 5, "rbf", 3),
    (200, 10, "rbf", 3),
    (50, 2, "matern52", 3),
    (100, 5, "matern52", 3),
    (200, 10, "matern52", 3),
]

# ── Performance Limits ────────────────────────────────────────────
# These are generous limits that should pass even on slow machines.
# The goal is to catch 10x+ regressions, not tune for exact timing.
LIMITS = {
    "fit_ms": {(20, 2): 500, (50, 2): 2000, (50, 5): 5000,
               (100, 5): 20000, (200, 5): 40000, (200, 10): 40000},
    "predict_ms": {(20, 2): 50, (50, 2): 50, (50, 5): 100,
                   (100, 5): 500, (200, 5): 500, (200, 10): 500},
    "update_ms": {(20, 2): 5, (50, 2): 5, (50, 5): 5,
                  (100, 5): 5, (200, 5): 5, (200, 10): 5},
}

np.random.seed(42)

print("=" * 100)
print("picoBO Performance Regression Test")
print("=" * 100)

results = []
regressions = 0

print(f"\n{'N':>5} {'D':>3} {'kern':>8} | {'fit':>10} {'pred':>10} {'pred_m':>10} "
      f"{'EI':>10} {'LOO':>10} {'update':>10} | {'R²':>7}")
print("-" * 100)

for N, D, kernel, nr in CONFIGS:
    r = run_benchmark(N, D, kernel, nr)
    results.append(r)

    # Check limits
    key = (N, D)
    flags = ""
    for metric, limits in LIMITS.items():
        if key in limits and r[metric] > limits[key]:
            flags += f" SLOW:{metric}"
            regressions += 1

    print(f"{N:5d} {D:3d} {kernel:>8} | {r['fit_ms']:8.1f}ms {r['predict_ms']:8.1f}ms "
          f"{r['predict_mean_ms']:8.1f}ms {r['ei_ms']:8.1f}ms {r['loo_ms']:8.1f}ms "
          f"{r['update_ms']:8.3f}ms | {r['loo_r2']:.4f}{flags}")

# Save results as baseline
print(f"\n{'='*100}")
if regressions > 0:
    print(f"  {regressions} PERFORMANCE REGRESSIONS detected")
else:
    print("  All performance checks passed")
    # Save as new baseline
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Baseline saved to {RESULTS_FILE}")

print(f"{'='*100}")
sys.exit(1 if regressions > 0 else 0)
