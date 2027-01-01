# picoBO — detailed reference / user manual

This is the **complete reference** for picoBO. The [README](README.md) is kept
short and human-scannable; the full detail — every batch strategy, the raw-GP
API, the cross-validation options, and the complete configuration reference —
lives here. It aims to be complete.

See also: [`BLAS.md`](BLAS.md) (the OpenBLAS caveat and choosing a different
BLAS), [`API_STABILITY.md`](API_STABILITY.md) (which interfaces are supported vs
experimental), and the runnable [`examples/`](examples).

**Contents**
- [Batch & asynchronous BO](#batch--asynchronous-bo)
- [Raw Gaussian process (`GP`)](#raw-gaussian-process-gp)
- [Cross-validation: diagnostics, fitting, and selection](#cross-validation-diagnostics-fitting-and-selection)
- [Configuration reference](#configuration-reference)

---

## Batch & asynchronous BO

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

### Batch strategies

`OptimizerV2.suggest_batch(..., strategy=...)`:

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

### Notes for batch use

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

---

## Raw Gaussian process (`GP`)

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
grows (1 restart from N = 150, none from N = 300) — the likelihood landscape is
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

---

## Cross-validation: diagnostics, fitting, and selection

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

---

## Configuration reference

`Optimizer` (recommended) defaults. The default gear is `preset="quality"`;
for the options a gear sets, the table shows *quality value · stock value*
(the stock value applies with `preset=None`, or when the gear leaves the
option alone). A value you pass explicitly always wins.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `kernel` | `"matern32"` · `"matern52"` | `'rbf'`, `'matern32'`, `'matern52'` |
| `noise` | `1e-4` | Initial observation-noise variance |
| `ard_mode` | `"full"` | `'full'` (one lengthscale per dimension), `'isotropic'`, `'grouped'` |
| `refit_strategy` | `"amortized"` · `"periodic"` | `'full'`, `'warm'`, `'periodic'`, `'none'`, `'adaptive'` (periodic + early refits on LOO-diagnostic degradation — FAST at loop sizes), `'amortized'` (spread the refit across suggests for a flat per-step latency — FAST; used by all gears) |
| `refit_interval` | `5` | Refit every K-th update (for `'periodic'`; fallback ceiling for `'adaptive'`; the target-transform refresh cadence for `'amortized'`). `"auto"`: geometric-in-N schedule — interval `= max(5, min(50, N//8))`, i.e. identical to the default at small N, then refit only every ~12% growth of the training set (FAST at larger N, benchmark-validated quality) |
| `amortized_max_iter` | `15` | For `refit_strategy='amortized'`: L-BFGS iteration cap per bounded warm refit — the speed/quality dial (smaller = cheaper but less-converged θ; use ≥15 for iteration-hungry objectives) |
| `amortized_interval` | `1` | For `refit_strategy='amortized'`: run a bounded warm refit every this many tells (`1` = every tell = quality-first). `"auto"` = geometric-in-N cadence trading toward lower total time. Between bounded refits the Yeo-Johnson λ is held fixed (its grid search refreshes only at the `refit_interval` cadence) while the standardization mean/std are re-estimated each refit, so an improving optimum can't bias the surrogate |
| `n_restarts` | `2` · `3` | L-BFGS restarts for hyperparameter optimization |
| `n_sobol_candidates` | `2048` | Screening candidates for the C-level acquisition optimizer. `"auto"`: D-scaled `min(2048, max(256, 64·D))` — 1.5–2× faster suggests at D ≤ 10, benchmark-validated quality |
| `n_local_starts` | `5` | Best screened candidates refined locally (`3` in "balanced"/"fast") |
| `max_local_iters` | `20` | Iteration cap per local refinement (`10` in "balanced"/"fast") |
| `candidate_sampler` | `"sobol"` | Screening sequence: `'sobol'`, `'halton'`, `'uniform'`, `'lhs'`. Sobol validated best; alternatives provided for experimentation |
| `preset` | `"quality"` | Gear: `"quality"`, `"balanced"`, `"fast"`, or `None` for the stock configuration (see *Gears* below). Explicitly passed options always win over the gear. Also accepted by `minimize()` |
| `optimize_noise` | `True` | Jointly learn noise variance via L-BFGS |
| `power_transform` | `True` | Yeo-Johnson power transform on targets |
| `y_standardize` | `True` | Zero-mean, unit-variance target standardization |
| `acq_strategy` | `"ei_lcb"` · `"ei_ts"` | `'ei'`, `'lcb'`, `'ei_lcb'`, `'ei_lcb_adaptive'`, `'ts'`, `'ei_ts'`, `'portfolio'` |
| `acq_lcb_freq` | `2` · `3` | For `'ei_lcb'`: LCB every this many steps |
| `trust_region` | `True` · `False` | TuRBO-style local search: restrict each `suggest` to an adaptive anisotropic box around the incumbent (per-dim side scaled by the ARD lengthscales), grown/shrunk on tell success/failure. Recovers exploitation on rugged / higher-D objectives where a global screen wanders; composes with any acquisition and adds no per-step overhead. On in all gears; best paired with `refit_strategy="amortized"`. Tuned via `tr_length_init` (0.8) / `tr_length_min` / `tr_length_max`, `tr_success_tol` (3), `tr_failure_tol` (None → `max(4, D)`) |
| `screen_cache` | `False` | Reuse acquisition-screen work between steps (same results, faster). `True` in "balanced"/"fast", but it has no effect while the trust region is active, so it only helps with `trust_region=False` |
| `fit_objective` | `"lml"` | `'lml'` (default, FAST) or `'loo'` (LOO pseudo-likelihood; robust under kernel misspecification — **SLOW with full ARD**, near-LML cost only with isotropic/grouped ARD) |
| `select_by` | `"nlml"` | `'nlml'` (default) or `'loo'` (pick the multi-restart winner by LOO NLPD — FAST, BO-loop safe) |
| `warm_restarts` | `1` | Restarts for warm refits; `> 1` adds random escape restarts (FAST, ~×n on warm refits only) |
| `theta_prior` | `"dsp"` · `"none"` | `'none'` or `'dsp'` (dimension-scaled lengthscale prior → MAP fitting; composes with either `fit_objective` — FAST) |
| `dsp_sigma` | `1.0` | Prior std (log-space) for `theta_prior='dsp'`; smaller = stronger regularization |
| `adaptive_nlpd_delta` | `0.2` | For `refit_strategy='adaptive'`: early refit when `loo_nlpd` worsens by more than this since the last refit |
| `adaptive_cov_delta` | `0.15` | For `refit_strategy='adaptive'`: early refit when `loo_coverage95` drops by more than this since the last refit |
| `seed` | `None` | Seed salt for stochastic sampling (TS acquisition, batch strategies) |

Further opt-in options (`theta_ensemble`, `input_warping`,
`local_penalization`, `copula_transform`, `adaptive_y`,
`adaptive_candidates`, `two_stage_screen`) are described in
`help(picobo.Optimizer)`.

**Refit strategies** trade speed for accuracy (the gears use `"amortized"`). `"periodic"` (the stock default) does an
O(N²) rank-1 update each step and a warm hyperparameter refit every K-th
update — a speed/quality compromise for small budgets. `"none"` is fastest
(rank-1 only); `"full"` is most accurate (full multi-restart refit every step).
`"adaptive"` is `"periodic"` plus *early* warm refits whenever the LOO
diagnostics degrade past thresholds (`adaptive_nlpd_delta`,
`adaptive_cov_delta`; on a raw `GP` use `gp.set_refit_strategy("adaptive",
interval)` + `gp.set_adaptive_thresholds(...)`) since the last refit —
monitoring costs one O(N³) diagnostic per step (sub-ms at N≈100, ~10 ms at
N≈500), so it is FAST at loop sizes. `tell_batch` advances the counter by the batch size and refits at
most once per batch.

`"amortized"` spreads the hyperparameter refit across suggests: instead of the
`"periodic"` pattern of cheap rank-1 updates plus one full multi-iteration
refit every `refit_interval` tells (a latency spike), it runs a *bounded*,
loose-tolerance warm refit (`amortized_max_iter` L-BFGS iterations) every
`amortized_interval` tells, flattening that spike. The Yeo-Johnson λ — whose grid search is the costly part — refreshes
only at the `refit_interval` cadence, while the target mean/std are
re-estimated at every bounded refit (free, and it keeps an improving optimum
from biasing the zero-mean surrogate). Aimed at cheap objectives where
BO-loop overhead dominates the wall clock: the default `amortized_interval=1`
is the quality-first profile, `amortized_interval="auto"` trades toward lower
total time. Benchmark for your regime before relying on it.

**Speed knobs** (opt-in on the stock configuration): profiling shows the
per-iteration budget splits roughly half/half between the hyperparameter
refit and the acquisition suggest — and within suggest, the candidate screen
dominates. `n_sobol_candidates="auto"` shrinks the screen with D
(1.5–2× faster suggests at D ≤ 10); `refit_interval="auto"` relaxes the refit
cadence as N grows (pays off for longer runs, N ≳ 100). Both were validated
on a 5-function × 4-dimension benchmark (50 seeds): no measurable quality
loss (1.4–1.8× overall at 40–100-eval budgets; 2.6–4.3× at 300-eval budgets,
where the two compose). The "balanced" and "fast" gears use them. On the
stock configuration pass them explicitly:
`Optimizer(d, preset=None, refit_interval="auto", n_sobol_candidates="auto")`.

### Gears (`preset=`)

Named configurations of the options above (pure aliases — no extra
algorithm). `"quality"` is the default; `preset=None` selects the stock
configuration (Matérn 5/2, periodic refits, EI/Thompson alternation, global
screen). Options you pass explicitly always win over the gear, e.g.
`Optimizer(d, trust_region=False)` is the quality gear without the trust
region. All three share a Matérn-3/2 GP (2 restarts), amortized bounded
refits (`refit_strategy="amortized"`), a trust region and EI/LCB alternation
with LCB every second step (`acq_strategy="ei_lcb"`, `acq_lcb_freq=2`).

| gear | adds | use when |
|---|---|---|
| `"quality"` | dimension-scaled lengthscale prior (`theta_prior="dsp"`) | quality per evaluation matters most |
| `"balanced"` | `refit_interval="auto"`, `n_sobol_candidates="auto"`, `screen_cache=True`, `n_local_starts=3`, `max_local_iters=10` | about 2× less overhead, near-equal quality |
| `"fast"` | `"balanced"` + `amortized_interval="auto"` | lowest overhead per step of the three gears |

The `screen_cache=True` that "balanced" and "fast" set has no effect while
the trust region is active (the moving box changes the candidate set every
step); their lower overhead comes from the other options. It only helps when
`trust_region=False` is passed explicitly.

`Optimizer(d, preset="balanced")`, `minimize(f, d, budget, preset="quality")`.
Previously, `preset="fast"` meant only `refit_interval="auto"` +
`n_sobol_candidates="auto"`.
