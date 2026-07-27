"""Tests for picoBO: surrogate, COBO adapter, minimize, C extensions."""
import sys
sys.path.insert(0, "/workspace/shared/picoBO/python")

import numpy as np
import time

passed = 0
failed = 0

def check(name, condition):
    global passed, failed
    if condition:
        print(f"  PASS {name}")
        passed += 1
    else:
        print(f"  FAIL {name}")
        failed += 1


# ── 1. C extension loading ──────────────────────────────────────
print("=== C Extensions ===")
from picobo.optimizer_v2 import _HAS_C_EXT
check("C extensions loaded", _HAS_C_EXT)

from picobo._lib import _lib as _lib2
check("gp_optimize_ei symbol", hasattr(_lib2, 'gp_optimize_ei'))
check("gp_optimize_noise symbol", hasattr(_lib2, 'gp_optimize_noise'))
check("gp_optimize_noise_fast symbol", hasattr(_lib2, 'gp_optimize_noise_fast'))

# ── 2. OptimizerV2 ─────────────────────────────────────────────
print("\n=== OptimizerV2 ===")
from picobo import OptimizerV2

X = np.random.rand(30, 5)
y = np.sum((X - 0.5)**2, axis=1)
X_test = np.random.rand(10, 5)

# With noise optimization
s = OptimizerV2(n_dim=5, optimize_noise=True)
s.tell(X, y)
mu, std = s.predict(X_test)
check("predict shape", mu.shape == (10,) and std.shape == (10,))
check("predict mean finite", np.all(np.isfinite(mu)))
check("predict std non-negative", np.all(std >= 0))

# suggest (C-level)
x_next = s.suggest(f_best=float(np.min(y)))
check("suggest shape", x_next.shape == (5,))
check("suggest in bounds", np.all(x_next >= 0) and np.all(x_next <= 1))

# tell_one
s.tell_one(x_next, float(np.sum((x_next - 0.5)**2)))
check("tell_one updates count", s.n_train == 31)

# Without noise optimization
s2 = OptimizerV2(n_dim=5, optimize_noise=False)
s2.tell(X, y)
mu2, std2 = s2.predict(X_test)
check("no-noise-opt works", np.all(np.isfinite(mu2)))

# suggest_batch (Kriging Believer)
batch = s.suggest_batch(3, f_best=float(np.min(y)))
check("suggest_batch returns 3 points", len(batch) == 3)
check("suggest_batch points in bounds", all(np.all(p >= 0) and np.all(p <= 1) for p in batch))

# ── 3. COBO Adapter ─────────────────────────────────────────────
print("\n=== PicoBOSurrogate (COBO adapter) ===")
from picobo import PicoBOSurrogate

gs = PicoBOSurrogate(kernel="matern52", optimize_noise=True)
check("supports_uncertainty", gs.supports_uncertainty is True)
check("not fitted initially", gs.is_fitted is False)

gs.fit(X, y)
check("is_fitted after fit", gs.is_fitted is True)
check("n_train", gs.n_train == 30)

mu_c, std_c = gs.predict(X_test)
check("predict shape (COBO)", mu_c.shape == (10,))
check("predict quality", np.corrcoef(mu_c, np.sum((X_test-0.5)**2, axis=1))[0,1] > 0.9)

# Clone
gs_clone = gs._clone()
check("clone is fresh", gs_clone.is_fitted is False)
check("clone same config", gs_clone._kernel == "matern52")

# suggest (extended API)
x_s = gs.suggest(f_best=float(np.min(y)))
check("suggest from adapter", x_s.shape == (5,))

# LOO diagnostics
r2 = gs.loo_r2()
check("LOO R² > 0.9", r2 > 0.9)

# ── 4. minimize() convenience function ──────────────────────────
print("\n=== minimize() ===")
from picobo import minimize

result = minimize(
    lambda x: float(np.sum((np.asarray(x) - 0.5)**2)),
    d=3, budget=40, seed=42, optimize_noise=True,
)
check("result has best_y", "best_y" in result)
check("result has best_x", "best_x" in result)
check("best_y < 0.01", result["best_y"] < 0.01)
check("history length", len(result["history"]) == 40)
check("X shape", result["X"].shape == (40, 3))

# With custom bounds
result2 = minimize(
    lambda x: float(np.sum(np.asarray(x)**2)),
    d=2, budget=30, bounds=[[-2, 2], [-2, 2]], seed=123,
)
check("custom bounds best_y < 0.1", result2["best_y"] < 0.1)

# ── 5. Speed sanity check ───────────────────────────────────────
print("\n=== Speed ===")
X_large = np.random.rand(200, 10)
y_large = np.sum((X_large - 0.5)**2, axis=1)

s_speed = OptimizerV2(n_dim=10, optimize_noise=False)
t0 = time.perf_counter()
s_speed.tell(X_large, y_large)
t_fit = time.perf_counter() - t0

t0 = time.perf_counter()
for _ in range(100):
    s_speed.predict(np.random.rand(1, 10))
t_pred1 = (time.perf_counter() - t0) / 100

print(f"  fit(200, 10): {t_fit*1000:.1f}ms")
print(f"  predict(1):   {t_pred1*1e6:.0f}µs")
check("fit < 5s", t_fit < 5.0)
check("predict(1) < 1ms", t_pred1 < 0.001)

# ── Summary ─────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Results: {passed} passed, {failed} failed")
if failed == 0:
    print("ALL TESTS PASSED")
