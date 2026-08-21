# picoBO

**Lightning-fast Bayesian Optimization for small evaluation budgets.**

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Platform](https://img.shields.io/badge/platform-Linux%20x86--64-lightgrey.svg)
![Status](https://img.shields.io/badge/status-work--in--progress-orange.svg)

picoBO aims to enable high-performing, *fast* Bayesian Optimization (BO) for
optimization problems with **small evaluation budgets** (roughly **N < 500**)
and **low-medium input dimensions**: the recommended range is **D ≤ 25**. 
At higher dimensions, GP surrogate quality at small budgets starts to degrade 
(consider `ard_mode="isotropic"` or `"grouped"` there).

Many popular BO packages (e.g. BoTorch, HEBO) are designed for *expensive*
optimization problems, where the cost of each function evaluation dominates the
overhead of GP fitting and acquisition optimization. But BO can also be useful when
computational resources and time are limited and each function evaluation is
cheap enough to be comparable to that overhead. In this regime the conventional BO machinery
itself becomes the bottleneck, and an efficient implementation can dramatically
improve the speed and throughput of the optimization.

picoBO provides such an implementation: **the compute-heavy work runs in C** —
kernels, Cholesky with rank-1 updates, L-BFGS-B hyperparameter optimization, and
acquisition optimization — so there is no Python (and no autodiff) in the numerical
hot path. Python orchestrates the ask/tell loop, applies transforms and batch
strategies, and calls your objective; the per-iteration GP and acquisition cost
that dominates small-budget BO stays in C. On small-budget problems picoBO
completes full BO loops **tens to hundreds of times faster** than BoTorch and
HEBO, at comparable or better solution quality.

Beyond speeding up individual runs, picoBO is also designed for **batched GP
fitting and batched optimization runs** — fitting many GP models or running many
optimizations simultaneously. This is convenient for benchmarking optimizer
performance, algorithm selection, and hyperparameter tuning.

> **Status:** work in progress, but already usable. APIs may still change.

## Why it matters

<p align="center">
  <img src="assets/objective_vs_time.png" alt="Objective vs. wall-clock time: picoBO reaches comparable solutions tens-to-hundreds of times sooner than BoTorch and HEBO" width="100%">
</p>

Best objective found versus **wall-clock time** on two standard benchmarks (mean
over 15 seeds). picoBO reaches solutions of comparable or better quality **tens
to hundreds of times sooner**. On a log-time axis, the horizontal gap between the
curves *is* the speedup.

<sub>Per-iteration times are approximated by distributing each run's measured
total time across its iterations, so the horizontal separation between methods is
exact while the intra-curve shape is interpolated. Measured on an Intel Xeon,
single CPU core, picoBO vs. BoTorch (CPU) vs. HEBO.</sub>

## Quick start

```python
from picobo import minimize

result = minimize(
    lambda x: sum((xi - 0.5) ** 2 for xi in x),
    d=5,
    budget=100,
)
print(f"Best: y={result['best_y']:.6f} at x={result['best_x']}")
```

Just want a **fast GP regressor** (no BO loop)? Jump to
[Raw Gaussian process — `GP`](#raw-gaussian-process--gp-picobo-as-a-fast-standalone-regressor):
`fit_adaptive` → `predict` → `diagnostics()` (analytic O(N) LOO — no refit loop).

More runnable examples in [`examples/`](examples/): one-line `minimize`, the
ask/tell loop, the low-level GP, and noisy objectives.

## Installation

**Platform:** Linux x86-64 (primary; prebuilt wheels). Also builds from source
and passes the full test suite on Linux aarch64 / ARM64 — tested on an NVIDIA
Jetson. macOS and Windows are not supported yet.

Pick whichever fits: a **source install** (the primary path — `pip` builds the C
library for you), a **prebuilt wheel** (when one is available; no build tools
needed), or a **development build** (in-tree, for hacking on picoBO).

### Option 1 — From source with pip (recommended)

This is the primary, supported install path (Linux x86-64). `pip` builds the C
library for you — via `scikit-build-core` + CMake, no separate build step — and
pulls in a known-good OpenBLAS automatically, so there is **no system BLAS to
install**.

**Requirements:** CMake >= 3.16, a C compiler (gcc/clang), gfortran (for the
bundled Fortran L-BFGS-B), Python >= 3.10, NumPy >= 1.20.

```bash
pip install git+https://github.com/Ramzee-S/picoBO
```

Or clone first, which also gives you the tests and examples:

```bash
git clone https://github.com/Ramzee-S/picoBO
cd picoBO
pip install .          # or: ./install.sh   (detects a good BLAS, then installs)
```

### Option 2 — Prebuilt wheel (Linux x86-64, when available)

Self-contained wheels bundle a known-good OpenBLAS, so there is nothing to
compile. **Wheels are provided on a best-effort basis and are not guaranteed for
every release** — the source install (Option 1) is the primary path. When built,
they are Linux `manylinux_2_28` / x86-64 for CPython 3.10–3.13.

```bash
# If a wheel has been published to PyPI:
pip install picobo
```

Otherwise, if a wheel run is available, download the wheel for your Python
version from a
[GitHub Actions `wheels` run](https://github.com/Ramzee-S/picoBO/actions/workflows/wheels.yml)
and install it directly:

```bash
pip install picobo-*-cp311-cp311-manylinux_2_28_x86_64.whl
```

> **CPU requirement:** the Linux wheels are compiled for `x86-64-v3` and need an
> **AVX2-capable CPU** (Intel Haswell / AMD Excavator, ~2013 or newer). On older
> CPUs, install from source instead (Option 1). The bundled OpenBLAS is
> `DYNAMIC_ARCH` and picks the best kernel for your CPU at run time.

### Option 3 — Development build (in-tree)

```bash
git clone https://github.com/Ramzee-S/picoBO && cd picoBO
./install.sh --build-only              # compile libpicobo into python/picobo/
export PYTHONPATH="$PWD/python:$PYTHONPATH"
```

`install.sh --test` builds, installs, and runs the test suite.

### A note on BLAS

A source install pins a known-good OpenBLAS automatically (`scipy-openblas32`),
and `import picobo` self-checks the linked BLAS, so the default just works. To
understand the buggy-Cholesky caveat or build against a different BLAS (system
OpenBLAS, MKL), see [`BLAS.md`](BLAS.md).

## Usage

**Which path are you on?** picoBO serves two audiences; pick your entry point and
thread setting:

| You want to… | Use | BLAS threads |
|---|---|---|
| **Optimize** a function (Bayesian optimization) | `minimize()` / `Optimizer` | default (auto) — leave it |
| **Fit / validate a GP** (regression, no BO) | `GP.fit_adaptive` → `predict` → `diagnostics()` | default (auto) — leave it |
| Run **many BO loops or GP fits in parallel** (one per process, e.g. benchmarking) | processes, one seed each | set **`PICOBO_NUM_THREADS=1`** per process |

The default thread policy (2–4, size-aware) is tuned for a **single** BO loop or
GP fit. Running N of them at once oversubscribes the cores, so give each worker
`PICOBO_NUM_THREADS=1` (see [BLAS threads](#blas-threads)). picoBO is not
thread-safe *within* a process — always parallelize with processes.

### One-line BO — `minimize()`

```python
from picobo import minimize

result = minimize(
    objective,          # callable: x -> float
    d=5,                # dimensions
    budget=100,         # total evaluations (including initial design)
    bounds=[(0, 1)] * 5,
    kernel="matern32",
    seed=42,
)
# result['best_x'], result['best_y'], result['X'], result['y'], result['history']
```

### Full control — `Optimizer` (ask/tell)

```python
from picobo import Optimizer
import numpy as np
from scipy.stats.qmc import Sobol

opt = Optimizer(n_dim=5, kernel="matern32")   # strong defaults (see below)

X = Sobol(5, scramble=True, seed=42).random(20)
y = np.array([objective(x) for x in X])
opt.tell(X, y)

best = float(np.min(y))
for _ in range(80):
    x_next = opt.suggest(f_best=best)      # ask
    y_next = objective(x_next)             # evaluate
    opt.tell_one(x_next, y_next)           # tell (rank-1 Cholesky update)
    best = min(best, y_next)
```

### Batch & asynchronous BO — `suggest_batch` / `tell_batch`

When several evaluations can run at once (a cluster, several rigs, parallel
simulations), ask for a whole batch and feed the results back in one call:

```python
from picobo import OptimizerV2
import numpy as np

opt = OptimizerV2(n_dim=5)
opt.tell(X, y)

batch = opt.suggest_batch(4, strategy="bucb")     # 4 diverse points
ys = [objective(x) for x in batch]                # evaluate in parallel
opt.tell_batch(np.asarray(batch), np.asarray(ys)) # ONE refit decision per batch

x_next = opt.suggest(pending=X_in_flight)         # asynchronous workers:
                                                  # fantasize in-flight points
```

Several batch strategies are available (`suggest_batch(..., strategy=...)`) —
Kriging Believer, GP-BUCB, marginal/joint/pathwise Thompson sampling, local
penalization, and greedy qEI — along with fully asynchronous, pending-point
optimization (`suggest(pending=...)`; see `examples/06_async_pool.py`). The
strategies, their costs, and the batch-refit/reproducibility details are
documented in [`README_DETAIL.md`](README_DETAIL.md#batch--asynchronous-bo).

### Raw Gaussian process — `GP` (picoBO as a fast standalone regressor)

picoBO is a fast GP **regressor** in its own right — you don't need the BO loop.
Fit it, predict, and validate the fit **without a refit-per-point loop**:

```python
from picobo import GP
import numpy as np

X = np.random.rand(100, 5); y = np.sum((X - 0.5) ** 2, axis=1)

gp = GP(n_dim=5, kernel="matern52")   # rbf | matern32 | matern52
gp.fit_adaptive(X, y)                 # fit hyperparameters (auto restart schedule)
mean, std = gp.predict(X[:10])        # posterior mean & std
d = gp.diagnostics()                  # ANALYTIC leave-one-out, O(N), NO refits
```

> **Don't hand-roll LOO.** A leave-one-out or k-fold loop that **refits** the GP
> per held-out point is the most common way to make picoBO look slow (~N× the
> cost). `gp.diagnostics()` / `gp.diagnostics_kfold(k)` return exact LOO / k-fold
> from the cached Cholesky instead.

It supports the three kernels, isotropic/grouped/full ARD, scalar or learned
noise, **known per-point noise** (`noise_var=`, the FixedNoiseGP pattern),
incremental rank-1/block updates, full posterior covariance, and pathwise
posterior sample paths (`picobo.PathwiseSampler`). The full API — `fit_adaptive`
vs `fit`, noise/kernel guidance, per-point noise, and the incremental
methods — is in [`README_DETAIL.md`](README_DETAIL.md#raw-gaussian-process-gp).

### Cross-validation: diagnostics, fitting, and selection

Beyond the analytic LOO diagnostics above, picoBO has opt-in cross-validation
features (also available on `Optimizer`/`OptimizerV2`/`minimize` via the
constructor). **The defaults are the fast path — none are active unless you turn
them on.** In brief:

- `diagnostics_kfold(k)` — exact refit-free k-fold CV.
- `select_by="loo"` — pick the multi-restart winner by LOO NLPD.
- `fit_objective="loo"` — LOO pseudo-likelihood fitting (robust under kernel
  misspecification; FAST with isotropic/grouped ARD, SLOW with full ARD).
- `fit_auto(X, y)` — cross-model kernel/ARD selection by LOO/k-fold NLPD.
- `theta_prior="dsp"` / `gp.set_prior(...)` — hyperpriors for MAP fitting.
- `warm_restarts`, `refit_strategy="adaptive"` — escape stale optima / refit
  early when the surrogate degrades.

Each is tagged FAST (safe inside the BO loop) or SLOW (offline fitting), with
costs, code, and the hyperprior/refit semantics, in
[`README_DETAIL.md`](README_DETAIL.md#cross-validation-diagnostics-fitting-and-selection).

## Batched use

picoBO is built to run **many GPs / many optimizations at once** efficiently
(lightweight per-model state, cache-friendly C routines, and thread pinning),
which makes large benchmarking sweeps, algorithm selection, and hyperparameter
studies practical. An optional adapter (`picobo.PicoBOSurrogate`) also lets
picoBO plug into the COBO constrained-BO framework — not required for standard
unconstrained use.

## API summary

| Layer | Class / function | Use case |
|-------|------------------|----------|
| `picobo.minimize()` | One-line BO | Quick experiments, simple objectives |
| `picobo.Optimizer` | Full-control BO loop | Ask/tell, quality enhancements (recommended); batch via `kb`/`ts_rff` |
| `picobo.OptimizerV2` | Simpler BO loop | Matérn 5/2, pure EI, no transforms; full batch-strategy menu |
| `picobo.GP` | Raw GP | Custom pipelines, fitting/prediction only |
| `picobo.fit_auto()` | Cross-model selection | Fit kernel/ARD candidates, keep the best by LOO/k-fold NLPD |
| `picobo.PathwiseSampler` | Posterior sample paths | Pathwise (RFF) Thompson sampling, custom batch/async schemes |

Stability tiers (supported / experimental / internal) are defined in
[`API_STABILITY.md`](API_STABILITY.md). Note the C library and its header
(`picobo.h`) are **internal** — only the Python API above is supported.

## Configuration reference

`Optimizer` ships strong defaults — Matérn 5/2, target standardization + power
transform, joint noise learning, periodic warm refits, EI/Thompson alternation,
and a Sobol-screened C acquisition optimizer — so most users never touch them.
For the fast configuration, pass `preset="fast"` to `Optimizer` or `minimize`.

The **complete parameter table** (every default, the refit strategies, and the
opt-in speed knobs) is in
[`README_DETAIL.md`](README_DETAIL.md#configuration-reference).

## How it works

```
Python API (picobo.minimize / Optimizer / GP)
      |  ctypes, zero-copy numpy arrays
C library (libpicobo.so)
  Kernels ...... RBF, Matérn 3/2, Matérn 5/2 (isotropic/grouped/full ARD, SIMD)
  Cholesky ..... LAPACK dpotrf + rank-1/block rank-q updates, O(N^2) truncate
  Hyperopt ..... embedded L-BFGS-B with analytical gradients, seedable RNG
  Acquisition .. EI/LCB/PI + Sobol screening + multi-start L-BFGS, all in C
  Posterior .... mean/std and joint full covariance (basis for TS / qEI)
  LOO .......... analytical O(N) cross-validation
      |
External: OpenBLAS/MKL (BLAS/LAPACK), L-BFGS-B (Fortran)
```

## Performance

Full BO loops on an Intel Xeon, single CPU core, sphere D=5:

| N | picoBO | BoTorch CPU | HEBO | Speedup vs BoTorch | Speedup vs HEBO |
|---|--------|-------------|------|-------------------:|----------------:|
| 60  | 0.5s | 14s  | 85s  | 28× | 170× |
| 120 | 1.7s | 83s  | 171s | 49× | 100× |
| 200 | 4.0s | 51s  | --   | 13× | --   |

(The table is single-core; the default thread policy below makes a single loop
somewhat faster than these numbers.)

### BLAS threads

picoBO's heavy linear algebra (Cholesky factorizations, matrix products) runs in
OpenBLAS, which by default spreads each operation across (nearly) all cores of
the machine. For picoBO's target regime — small evaluation budgets, `N < ~500` —
that is a **pessimization**: the matrices are small enough that thread
launch/synchronization overhead outweighs the parallel work, so a fit on a
64-core server can be *slower* than on a laptop, and it monopolizes a machine
that is often shared with the simulations being optimized.

**By default picoBO therefore picks a small, size-aware thread count** for its
own BLAS, chosen from the training-set size `N` at each fit:

| N (training points) | BLAS threads |
|---------------------|-------------:|
| `N < 128`           | 2            |
| `N >= 128`          | 4 (hard cap) |

The cap of 4 is a small constant, deliberately **not** scaled to the core count.
Across machines from 14 to 104 cores the single-process speed knee sits at ~4
threads for the whole target range (`N < ~500`): going 1 → 2 → 4 threads is a
clear win, while 4 → 16 is flat and eventually *regresses* once threads exceed
useful parallelism. Using every core is consistently the **slowest** option.

This only controls picoBO's own linked OpenBLAS — numpy and scipy bundle their
own separate BLAS libraries and are unaffected.

**Overriding it.** Precedence, highest first:

```bash
# Pin picoBO's BLAS to a fixed thread count (integer), or "auto" for the policy:
export PICOBO_NUM_THREADS=8      # e.g. a big idle machine, large N, want max single-run speed
export PICOBO_NUM_THREADS=1      # force single-threaded
export PICOBO_NUM_THREADS=auto   # the size-aware default (same as unset)

# If PICOBO_NUM_THREADS is unset, an explicit OpenBLAS/OMP setting is respected
# and left untouched:
export OPENBLAS_NUM_THREADS=2
```

or at runtime:

```python
import picobo
picobo.set_blas_threads(1)        # pin 1 thread
picobo.set_blas_threads("auto")   # re-enable the size-aware policy
picobo.get_blas_threads()
# -> {'mode': 'auto', 'current': 2, 'fixed': None, 'controllable': True,
#     'cpu_count': 104, 'policy': 'N<128:2, else 4 (capped to cpu_count)'}
```

**Running many BO loops in parallel (benchmarking).** This is the opposite
regime: with one loop per process, BLAS threads from different processes contend
for the same cores, and total throughput is highest at **1 thread per process**
— measured ~4–6× faster than 4 threads/process at full core utilization. Set one
thread per worker:

```bash
PICOBO_NUM_THREADS=1 python run_one_benchmark.py    # in each worker process
```

picoBO's per-process default (2–4 threads) will oversubscribe in that setup;
because a process cannot see its siblings, the single-thread choice is left to
you. picoBO is not thread-safe within a process, so always parallelize with
**processes**, one seed per fresh process.

## Citing picoBO

If you use picoBO in your research, please cite:

```bibtex
@article{sala2026picobo,
  title  = {pico{BO}: A Small, Fast Gaussian Process Engine for Bayesian Optimization},
  author = {Sala, R.},
  year   = {2026}
}
```

A `CITATION.cff` is included, so GitHub's "Cite this repository" button will
generate this for you.

## License

picoBO is released under the MIT License (see [`LICENSE`](LICENSE)). It bundles
L-BFGS-B (BSD-3-Clause) and links BLAS/LAPACK at runtime; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for details.
</content>
