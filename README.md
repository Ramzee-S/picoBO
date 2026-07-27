# picoBO

**Lightning-fast Bayesian Optimization for small evaluation budgets.**

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)
![Status](https://img.shields.io/badge/status-work--in--progress-orange.svg)

picoBO aims to enable high-performing, *fast* Bayesian Optimization (BO) for
optimization problems with **small evaluation budgets** (roughly **N < 500**).

Many popular BO packages (e.g. BoTorch, HEBO) are designed for *expensive*
optimization problems, where the cost of each function evaluation dominates the
overhead of GP fitting and acquisition optimization. But BO is also useful when
computational resources and time are limited and each function evaluation is
cheap enough to be comparable to that overhead. In this regime the BO machinery
itself becomes the bottleneck, and an efficient implementation can dramatically
improve the speed and throughput of the optimization.

picoBO provides such an implementation: **the entire BO loop runs in C** —
kernels, Cholesky with rank-1 updates, L-BFGS-B hyperparameter optimization, and
acquisition optimization — with no Python in the hot path. On small-budget
problems it completes full BO loops **tens to hundreds of times faster** than
BoTorch and HEBO, at comparable or better solution quality.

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

More runnable examples in [`examples/`](examples/): one-line `minimize`, the
ask/tell loop, the low-level GP, and noisy objectives.

## Installation

**Requirements:** CMake >= 3.16, C compiler (gcc/clang), gfortran (for the
bundled Fortran L-BFGS-B), BLAS/LAPACK (OpenBLAS recommended),
Python >= 3.8, NumPy >= 1.20.

> **A note on OpenBLAS.** A few OpenBLAS builds have a buggy Cholesky that can
> silently return wrong results. picoBO guards against this automatically:
> `import picobo` runs a fast numerics self-check and raises loudly if the
> linked BLAS is bad, so you get a clear error instead of wrong numbers. If it
> ever triggers, switch to a recent OpenBLAS (conda-forge, or the one bundled
> with NumPy/SciPy). The prebuilt wheels bundle a known-good OpenBLAS.

Installing from source builds the C library automatically (via
`scikit-build-core` + CMake — no separate build step):

```bash
pip install git+https://github.com/Ramzee-S/picoBO
```

Or clone first, which also gives you the tests and examples:

```bash
git clone https://github.com/Ramzee-S/picoBO
cd picoBO
pip install .          # or: ./install.sh   (detects a good BLAS, then installs)
```

`install.sh --build-only` compiles the C library in-tree for development
(`export PYTHONPATH=$PWD/python:$PYTHONPATH`); `install.sh --test` also runs the
test suite.

> Prebuilt wheels (self-contained, with OpenBLAS bundled) are produced by the
> `wheels` CI workflow and will be published per release.

## Usage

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

### Raw Gaussian process — `GP`

```python
from picobo import GP
import numpy as np

gp = GP(n_dim=5, kernel="matern52", noise=1e-6)
X = np.random.rand(100, 5); y = np.sum((X - 0.5) ** 2, axis=1)
gp.fit(X, y, n_restarts=3)

mean, std = gp.predict(X[:10])          # posterior
gp.update(np.random.rand(5), 0.1)       # rank-1 incremental update, O(N^2)
print("LOO R^2 =", gp.diagnostics()["loo_r2"])
```

Set `learn_noise=True` to jointly learn the observation noise on noisy problems.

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
| `picobo.Optimizer` | Full-control BO loop | Ask/tell, quality enhancements (recommended) |
| `picobo.OptimizerV2` | Simpler BO loop | Matérn 5/2, pure EI, no transforms |
| `picobo.GP` | Raw GP | Custom pipelines, fitting/prediction only |

## Configuration reference

`Optimizer` (recommended) defaults:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `kernel` | `"matern32"` | `'rbf'`, `'matern32'`, `'matern52'` |
| `noise` | `1e-4` | Initial observation-noise variance |
| `refit_strategy` | `"periodic"` | `'full'`, `'warm'`, `'periodic'`, `'none'` |
| `refit_interval` | `5` | Refit every K-th step (for `'periodic'`) |
| `n_restarts` | `2` | L-BFGS restarts for hyperparameter optimization |
| `optimize_noise` | `True` | Jointly learn noise variance via L-BFGS |
| `power_transform` | `True` | Yeo-Johnson power transform on targets |
| `y_standardize` | `True` | Zero-mean, unit-variance target standardization |
| `acq_strategy` | `"ei_ts"` | `'ei'`, `'lcb'`, `'ei_lcb'`, `'ts'`, `'ei_ts'` |

**Refit strategies** trade speed for accuracy. `"periodic"` (the default) does an
O(N²) rank-1 update each step and a full O(N³) hyperparameter refit every K-th
step — the best speed/quality balance for small budgets. `"none"` is fastest
(rank-1 only); `"full"` is most accurate (full refit every step).

## How it works

```
Python API (picobo.minimize / Optimizer / GP)
      |  ctypes, zero-copy numpy arrays
C library (libpicobo.so)
  Kernels ...... RBF, Matérn 3/2, Matérn 5/2 (isotropic/grouped/full ARD, SIMD)
  Cholesky ..... LAPACK dpotrf + rank-1 update (O(N^2) incremental)
  Hyperopt ..... embedded L-BFGS-B with analytical gradients
  Acquisition .. EI/LCB/PI + Sobol screening + multi-start L-BFGS, all in C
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
