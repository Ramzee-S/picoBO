# picoBO

**Lightning-fast Bayesian Optimization for small evaluation budgets.**

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Platform](https://img.shields.io/badge/platform-Linux%20x86--64-lightgrey.svg)
![Status](https://img.shields.io/badge/status-work--in--progress-orange.svg)

picoBO aims to enable high-performing, *fast* Bayesian Optimization (BO) for
optimization problems with **small evaluation budgets** (roughly **N < 500**)
and **low-medium input dimensions**: the reccomended range is **D ≤ 25**. 
At higher dimensions, GP surrogate quality at small budgets starts to degrade 
(consider `ard_mode="isotropic"` or `"grouped"` there).

Many popular BO packages (e.g. BoTorch, HEBO) are designed for *expensive*
optimization problems, where the cost of each function evaluation dominates the
overhead of GP fitting and acquisition optimization. But BO can also be useful when
computational resources and time are limited and each function evaluation is
cheap enough to be comparable to that overhead. In this regime the conventional BO machinery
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

Just want a **fast GP regressor** (no BO loop)? Jump to
[Raw Gaussian process — `GP`](#raw-gaussian-process--gp-picobo-as-a-fast-standalone-regressor):
`fit_adaptive` → `predict` → `diagnostics()` (analytic O(N) LOO — no refit loop).

More runnable examples in [`examples/`](examples/): one-line `minimize`, the
ask/tell loop, the low-level GP, and noisy objectives.

## Installation

> **⚠️ Platform support — Linux (x86-64 primary; aarch64 builds from source).**
> picoBO is developed and tested on **64-bit Linux (x86-64)**, where the source
> install below is the supported path and prebuilt wheels are provided.
> **Linux aarch64 (ARM64 — e.g. NVIDIA Jetson/Tegra) also builds from source**
> and passes the full test suite; `install.sh` detects a non-x86 CPU and tunes
> the build automatically (`pip install .` works directly too). No aarch64 wheels
> are published yet, so use the source install (Option 1) there. **macOS and
> Windows are not supported and are not a current priority** — the C core is
> portable, but the build has not been set up or validated there, so a build may
> or may not work. Support for other platforms may come later but is not promised.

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

### The OpenBLAS note (and choosing a different BLAS)

> A few OpenBLAS builds have a buggy Cholesky that can silently return wrong
> results (Ubuntu's *system* OpenBLAS 0.3.20 is a known example). picoBO avoids
> this by default: a source install builds against **`scipy-openblas32`** (a
> known-good, `DYNAMIC_ARCH` OpenBLAS maintained by the SciPy project, pulled in
> automatically as a build + runtime dependency), so it is correct on any distro
> regardless of the system BLAS. Prebuilt wheels bundle the same known-good
> OpenBLAS. As a backstop, `import picobo` runs a fast numerics self-check and
> raises loudly if a bad BLAS ever slips through.
>
> To build against a *different* BLAS (e.g. a tuned system OpenBLAS or MKL),
> either turn the default off:
>
> ```bash
> pip install . --config-settings=cmake.define.PICOBO_USE_SCIPY_OPENBLAS=OFF
> ```
>
> or pin a specific `libopenblas.so` explicitly (this always wins):
>
> ```bash
> GOOD=/path/to/libopenblas.so   # e.g. $CONDA_PREFIX/lib/libopenblas.so
> pip install --force-reinstall --no-cache-dir . \
>     --config-settings=cmake.define.BLAS_LIBRARIES=$GOOD \
>     --config-settings=cmake.define.LAPACK_LIBRARIES=$GOOD
> ```
>
> `./install.sh` detects and pins a good local OpenBLAS for you (used for the
> development build). The `.so`'s RPATH then keeps that BLAS at runtime.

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

Batch strategies (`OptimizerV2.suggest_batch(..., strategy=...)`):

| Strategy | Idea | Relative cost |
|----------|------|---------------|
| `"kb"` (default) | Kriging Believer: greedy EI + fantasy updates; liar via `batch_liar` (`"kb"` mean / `"cl"` worst / `"pessimistic"` mean+κσ) | q C-level EI optimizations |
| `"bucb"` | GP-BUCB: greedy LCB with variance-only hallucination; `kappa=None` = GP-UCB schedule | q C-level LCB optimizations |
| `"ts"` | Marginal Thompson sampling over a Sobol pool | cheapest |
| `"ts_joint"` | Joint-covariance Thompson sampling over the pool | pool covariance + Cholesky |
| `"ts_rff"` | Pathwise Thompson sampling: RFF posterior sample paths, minimized continuously (also the natural basis for async BO) | one N×N solve per batch |
| `"lp"` | Local penalization (González-style Lipschitz exclusion) | one EI sweep |
| `"qei"` | Greedy Monte-Carlo qEI over the top-EI pool (submodular greedy) | one pool covariance |

`Optimizer` (the transform-rich class) supports `"kb"` (a greedy fantasy loop
around its own configured acquisition stack) and `"ts_rff"`; use `OptimizerV2`
for the full menu.

Notes for batch use:

- `tell_batch` adds all q points as **one block Cholesky update** (falls back
  to rank-1 updates automatically) and makes at most one warm refit per batch.
  With the `"periodic"` refit strategy, pick `refit_interval` as a multiple of
  the batch size q to control the refit cadence (e.g. `interval=2*q` = refit
  every second batch); the default (5) with q=4 refits nearly every batch.
- Fantasy updates inside `suggest_batch`/`suggest(pending=...)` never trigger
  refits and are rolled back exactly (O(N²) truncate). `suggest(pending=...)`
  injects all pending fantasies as one block Cholesky update and lowers the
  EI incumbent to the best fantasy mean (Kriging-Believer semantics), so
  replacements stay diverse.
- **Full async loop**: `examples/06_async_pool.py` shows the complete
  pattern — a process worker pool with variable eval times, instant
  re-dispatch on every completion via `suggest(pending=...)`, and
  speculative pre-compute of the next point so dispatch latency is ~zero.
  Run it with `--compare` to see the throughput gap vs synchronous batch
  rounds (~1.8× with 4 workers on a heavy-tailed workload, ~80% worker
  utilization).
- **Reproducibility:** stochastic strategies derive their seeds from the
  observed data plus an optional `seed=` constructor salt — a run reproduces
  exactly, while study repetitions with different initial designs decorrelate.
  A per-call `seed=` overrides both. `picobo.seed_rng(s)` additionally makes
  the C hyperparameter fits bit-reproducible.
- **Throughput:** on many-core machines, pin BLAS to one thread
  (`OPENBLAS_NUM_THREADS=1`) for the small matrices BO uses, and parallelize
  across runs by process — a full 200-evaluation 4-D run then costs well under
  a second of BO overhead.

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

# Model validation — ANALYTIC leave-one-out, O(N), NO refits:
d = gp.diagnostics()
print(d["loo_r2"], d["loo_rmse"], d["loo_nlpd"], d["loo_coverage95"])
kf = gp.diagnostics_kfold(k=5)        # exact k-fold CV, also refit-free
```

> **Don't hand-roll LOO.** Writing your own leave-one-out or k-fold loop that
> **refits** the GP for each held-out point is the single most common way to make
> picoBO look slow — it costs roughly **N× more** than it should (hundreds of
> cold fits vs. one). `gp.diagnostics()` returns exact LOO from the cached
> Cholesky in O(N); `gp.diagnostics_kfold(k)` does exact k-fold the same way.
> Reach for these whenever you're asking "how good is this fit?".

**`fit_adaptive` vs `fit`.** `fit_adaptive(X, y)` uses a full multi-restart
hyperparameter search at small N and automatically drops to fewer restarts as N
grows (1 restart at N≈170, 0 at N≥300) — the likelihood landscape is
well-behaved with more data, so quality is preserved while large-N fits stay
cheap. Prefer it unless you want to pin the restart count yourself with
`gp.fit(X, y, n_restarts=3)`.

**Noise & kernel.** The default nugget `noise=1e-6` suits (near-)deterministic
targets such as simulators. For genuinely **noisy** data set `learn_noise=True`
(jointly learn the noise) or pass `noise≈`(measured variance) — a near-zero
nugget on noisy targets invites over/under-fitting. The default kernel is `rbf`
(very smooth); use `matern52` (or `matern32`) for rough or physical responses.

**Per-point noise (opt-in).** When each observation's noise variance is
**known** — e.g. the sample variance of replicate measurements — pass it as an
array: `gp.fit(X, y, noise_var=variances)` (the stochastic-kriging /
`FixedNoiseGP` pattern; sklearn's `alpha` array). Entry *i* is added to the
scalar `noise` on diagonal entry *i* of the kernel matrix, so points measured
precisely are trusted and points measured noisily are downweighted — no new
hyperparameters, no fitting-stability cost. Composes with `learn_noise=True`
(the learned scalar becomes a global nugget on top). Incremental counterparts:
`gp.update(x, y, noise_var=v)` and `gp.update_batch(X, y, noise_var=vs)`.
The same option is available on the BO loop:
`OptimizerV2.tell/tell_one/tell_batch(..., noise_var=...)` take variances in
**raw target units** and rescale them internally under target standardization.
Off by default — without `noise_var` the noise model is the single scalar
described above.

Incremental / advanced: `gp.update(x, y)` is a rank-1 Cholesky update (O(N²));
`gp.update_batch(X_new, y_new)` extends by several points via one block Cholesky;
`gp.predict_full_cov(X)` returns the joint posterior covariance;
`picobo.seed_rng(s)` makes fits bit-reproducible; `picobo.PathwiseSampler` gives
coherent posterior *sample paths* (pathwise Thompson sampling).

### Cross-validation: diagnostics, fitting, and selection

Beyond the analytic LOO diagnostics above, picoBO has opt-in CV features
(also available on `Optimizer`/`OptimizerV2`/`minimize` via the
constructor). **The defaults are the fast path — none of these are active
unless you turn them on.** Each option below is tagged **FAST** (fine inside
the speed-critical BO loop) or **SLOW** (intended for offline model
fitting/analysis, not for fast BO runs):

| Option | Speed | Cost | When to use |
|--------|-------|------|-------------|
| `diagnostics_kfold(k, seed)` | **FAST** | one cached O(N³) inverse + k tiny Choleskys, no refits | model checking, kernel/ARD comparison, reporting |
| `select_by="loo"` | **FAST** | one extra O(N³) inverse per restart | robustness to kernel misspecification, fine in the BO loop |
| `warm_restarts=n` | **FAST** | multiplies warm-refit cost by ~n (still ms at loop sizes) | escape stale hyperparameter optima in long runs |
| `refit_strategy="adaptive"` | **FAST** | one O(N³) diagnostic per tell (sub-ms at N≈100, ~10 ms at N≈500) | early refits when the surrogate degrades, periodic ceiling otherwise |
| `fit_auto(X, y, ...)` | **FAST** | one ordinary fit + one O(N³) inverse per candidate | kernel/ARD-mode selection by LOO/k-fold NLPD |
| `fit_objective="loo"` + isotropic/grouped ARD | **FAST** | ≈ LML cost (1 gemm per grad eval) | misspecified kernels at near-zero extra cost |
| `fit_objective="loo"` + **full ARD** | **SLOW** | one N×N gemm **per dimension** per gradient eval (~1.5–4× LML per fit, growing with D·N³) | offline "fit one good GP", not fast BO loops |

For scale: a full default BO run (`minimize`, d=5, budget=100, all fits
included) takes ~1–3 s; with `select_by="loo"` or `warm_restarts=2` it stays
in that range. A single offline `fit_objective="loo"` full-ARD fit at
N=400, d=20 takes ~25 s — that mode is deliberate slow-and-careful fitting.

```python
# FAST — exact k-fold CV at the current hyperparameters, no refits
# (block leave-one-out identity on the cached kernel inverse).
kf = gp.diagnostics_kfold(k=5, seed=0)
# kf["rmse"], kf["nlpd"] (per-point marginal), kf["nlpd_joint"] (joint fold
# density), kf["coverage95"], ... — k=N reproduces gp.diagnostics() exactly.

# FAST — keep the LML optimization (analytic gradients) but pick the
# multi-restart winner by LOO NLPD: cheap CV robustness, BO-loop safe.
gp.set_restart_selection("loo")  # default: "nlml"

# SLOW with full ARD (default ard_mode) — LOO pseudo-likelihood as the
# fitting objective (R&W 5.4.2), more robust when the kernel is
# misspecified. Near-LML cost ONLY with ard_mode="isotropic"/"grouped";
# with full ARD the gradient costs one N x N gemm per dimension.
gp.set_fit_objective("loo")      # default: "lml"

# FAST — cross-model selection: fit every (kernel, ard_mode) candidate on
# LML (analytic gradients) and keep the one with the best LOO NLPD.
# Cost = one ordinary fit + one O(N^3) inverse per candidate.
from picobo import fit_auto
gp, report = fit_auto(X, y)   # kernels x {isotropic, full}, criterion="loo"
# report: per-candidate scores sorted best-first (criterion also "kfold"/"lml")
```

**Hyperpriors compose with both objectives** (MAP fitting, FAST — priors add
O(n_theta) terms only): setting a prior (`theta_prior="dsp"` on
`Optimizer`/`minimize`, or `gp.set_dsp_prior(sigma)` / `gp.set_prior(mean,
var)` on a raw `GP`) turns `fit_objective="lml"` into MAP type-II ML and
`fit_objective="loo"` into MAP-regularized LOO — there is no separate "MAP"
objective to select. `gp.clear_prior()` returns to pure ML/LOO fitting; with
`optimize_noise`/`learn_noise` the noise entry always keeps its built-in
LogNormal prior.

Notes: the `"loo"` objective always uses the Cholesky path (`set_use_cg` is
ignored while it is active), and warm refits can be given escape restarts via
`gp.fit_warm(X, y, n_restarts=3)` (explicit refits) or
`gp.set_warm_restarts(3)` (the automatic `'warm'`/`'periodic'` refit policy
after `update`), so a long warm-refit sequence cannot stay trapped in a stale
hyperparameter optimum.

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

## Configuration reference

`Optimizer` (recommended) defaults:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `kernel` | `"matern52"` | `'rbf'`, `'matern32'`, `'matern52'` |
| `noise` | `1e-4` | Initial observation-noise variance |
| `refit_strategy` | `"periodic"` | `'full'`, `'warm'`, `'periodic'`, `'none'`, `'adaptive'` (periodic + early refits on LOO-diagnostic degradation — FAST at loop sizes) |
| `refit_interval` | `5` | Refit every K-th update (for `'periodic'`; fallback ceiling for `'adaptive'`). `"auto"`: geometric-in-N schedule — interval `= max(5, min(50, N//8))`, i.e. identical to the default at small N, then refit only every ~12% growth of the training set (FAST at larger N, benchmark-validated quality) |
| `n_restarts` | `3` | L-BFGS restarts for hyperparameter optimization |
| `n_sobol_candidates` | `2048` | Screening candidates for the C-level acquisition optimizer. `"auto"`: D-scaled `min(2048, max(256, 64·D))` — 1.5–2× faster suggests at D ≤ 10, benchmark-validated quality |
| `candidate_sampler` | `"sobol"` | Screening sequence: `'sobol'`, `'halton'`, `'uniform'`, `'lhs'`. Sobol validated best; alternatives provided for experimentation |
| `preset` | `None` | `"fast"` = the benchmark-validated fast configuration (`refit_interval="auto"` + `n_sobol_candidates="auto"`). Explicit non-default values win over the preset. Also accepted by `minimize()` |
| `optimize_noise` | `True` | Jointly learn noise variance via L-BFGS |
| `power_transform` | `True` | Yeo-Johnson power transform on targets |
| `y_standardize` | `True` | Zero-mean, unit-variance target standardization |
| `acq_strategy` | `"ei_ts"` | `'ei'`, `'lcb'`, `'ei_lcb'`, `'ei_lcb_adaptive'`, `'ts'`, `'ei_ts'`, `'portfolio'` |
| `fit_objective` | `"lml"` | `'lml'` (default, FAST) or `'loo'` (LOO pseudo-likelihood; robust under kernel misspecification — **SLOW with full ARD**, near-LML cost only with isotropic/grouped ARD) |
| `select_by` | `"nlml"` | `'nlml'` (default) or `'loo'` (pick the multi-restart winner by LOO NLPD — FAST, BO-loop safe) |
| `warm_restarts` | `1` | Restarts for warm refits; `> 1` adds random escape restarts (FAST, ~×n on warm refits only) |
| `theta_prior` | `"none"` | `'none'` or `'dsp'` (dimension-scaled lengthscale prior → MAP fitting; composes with either `fit_objective` — FAST) |
| `dsp_sigma` | `1.0` | Prior std (log-space) for `theta_prior='dsp'`; smaller = stronger regularization |
| `adaptive_nlpd_delta` | `0.2` | For `refit_strategy='adaptive'`: early refit when `loo_nlpd` worsens by more than this since the last refit |
| `adaptive_cov_delta` | `0.15` | For `refit_strategy='adaptive'`: early refit when `loo_coverage95` drops by more than this since the last refit |
| `seed` | `None` | Seed salt for stochastic sampling (TS acquisition, batch strategies) |

**Refit strategies** trade speed for accuracy. `"periodic"` (the default) does an
O(N²) rank-1 update each step and a warm hyperparameter refit every K-th
update — the best speed/quality balance for small budgets. `"none"` is fastest
(rank-1 only); `"full"` is most accurate (full multi-restart refit every step).
`"adaptive"` is `"periodic"` plus *early* warm refits whenever the LOO
diagnostics degrade past thresholds (`adaptive_nlpd_delta`,
`adaptive_cov_delta`; on a raw `GP` use `gp.set_refit_strategy("adaptive",
interval)` + `gp.set_adaptive_thresholds(...)`) since the last refit —
monitoring costs one O(N³) diagnostic per step (sub-ms at N≈100, ~10 ms at
N≈500), so it is FAST at loop sizes. `tell_batch` advances the counter by the batch size and refits at
most once per batch.

**Speed knobs** (opt-in, defaults unchanged): profiling shows the
per-iteration budget splits roughly half/half between the hyperparameter
refit and the acquisition suggest — and within suggest, the candidate screen
dominates. `n_sobol_candidates="auto"` shrinks the screen with D
(1.5–2× faster suggests at D ≤ 10); `refit_interval="auto"` relaxes the refit
cadence as N grows (pays off for longer runs, N ≳ 100). Both were validated
on a 5-function × 4-dimension benchmark (50 seeds): no measurable quality
loss (1.4–1.8× overall at 40–100-eval budgets; 2.6–4.3× at 300-eval budgets,
where the two compose). Shorthand for the pair:
`Optimizer(d, preset="fast")` or `minimize(f, d, budget, preset="fast")`.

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
