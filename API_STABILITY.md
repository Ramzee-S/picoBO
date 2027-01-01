# API Stability

picoBO is **beta (pre-1.0)** research software. The API is usable and reasonably
settled, but it is **not yet frozen**: signatures and defaults may change between
releases. This document says which interfaces are supported, which are
experimental, and how changes are handled, so you can choose what to depend on.

Versioning is currently `MAJOR.MINOR.PATCH.SUB` (e.g. `0.4.0.11`); while pre-1.0,
minor/patch bumps may include small breaking changes, which are always noted in
[`CHANGELOG.md`](CHANGELOG.md).

## Support tiers

### Supported (recommended)

These are the intended entry points. Breaking changes will be called out in the
changelog and, where practical, preceded by a deprecation period.

- **`picobo.minimize()`** — one-call optimization. The simplest stable entry
  point.
- **`picobo.Optimizer`** — the recommended ask/tell engine (v3), using its
  documented default configuration, the **quality gear** (target
  standardization, power transform, Matérn-3/2, dimension-scaled lengthscale
  prior, amortized bounded refits, trust region, EI/LCB alternation). The
  gears `preset="quality"` / `"balanced"` / `"fast"` and `preset=None` (stock
  configuration) are supported. The core methods (`suggest`,
  `tell`/`tell_one`, construction with the documented core arguments) are
  supported.
- **`picobo.GP`** — the supported low-level Gaussian-process interface
  (`fit`, `predict`, `predict_mean`, `predict_full_cov`, `update`, `truncate`,
  `diagnostics`, `set_theta_bounds`, `ei_value_grad`, the acquisition and
  acquisition-optimizer methods). Input validation at this boundary is part of
  the contract: malformed arrays raise `ValueError`.
- **Utility functions:** `seed_rng`, `verify_numerics`, `set_blas_threads`,
  `get_blas_threads`, `__version__`.

### Experimental (use with care)

Available and tested to varying degrees, but the interface, defaults, or exact
behavior may change without a deprecation period. Pin an exact picoBO version if
you depend on these.

- **`picobo.OptimizerV2`** — the simpler v2 pipeline, retained for batch
  functionality (`suggest_batch`, including `strategy="ts"` and the `batch_liar`
  options) and for reproducing some benchmark configurations. Treat it as a
  legacy/benchmark surface rather than the recommended engine.
- **`Optimizer`'s experimental flags**, all **off by default**:
  `theta_ensemble`, `input_warping`, `local_penalization`,
  `adaptive_candidates`, `copula_transform`, `adaptive_y`,
  `two_stage_screen`. These explore research ideas and are less thoroughly
  exercised than the default path. (`two_stage_screen` is better tested than
  the others: in full optimization runs with its current settings it reached
  the same best values as the default screen, with lower suggest time at
  larger N. It remains experimental: its signature and settings may still
  change.)
- **Trust-region tuning knobs** (`tr_length_init`, `tr_length_min`,
  `tr_length_max`, `tr_success_tol`, `tr_failure_tol`) — the TuRBO-style
  trust region itself (`trust_region=True`) is part of every gear and thus
  supported through the gears; the knob set and adaptation rule may still
  change.
- **Amortized-refit knobs** (`amortized_max_iter`, `amortized_interval`) —
  the bounded warm-refit strategy (`refit_strategy="amortized"`) is part of
  every gear and thus supported through the gears; cadence semantics and
  knob names may still change.
  The backing `GP.fit_warm(max_iter=, factr=, pgtol=)` keyword extensions
  are experimental with it.
- **`dsp_sigma`** — width of the dimension-scaled lengthscale prior
  (`theta_prior="dsp"`, part of the quality gear).
- **`Optimizer.suggest_batch` / `Optimizer.tell_batch`** — v3 batch
  suggestion with `strategy="kb"` (fantasy liar loop) and
  `strategy="ts_rff"` (pathwise RFF Thompson batch). The full batch menu
  (`bucb`/`ts_joint`/`qei`/`lp`) remains on `OptimizerV2.suggest_batch`.
- **`GP` fixed per-point observation noise** — `set_noise_vector`,
  `get_noise_vector`, `clear_noise_vector`, `has_noise_vector`, and the
  `noise_var=` keywords on `fit`/`fit_warm`/`update`/`update_batch`
  (stochastic-kriging / FixedNoiseGP pattern). Off by default; scalar-noise
  behavior is unchanged unless used.
- **`Optimizer`'s `screen_cache` flag and `GP.set_screen_cache` /
  `GP.screen_cache_enabled`** — opt-in acquisition screen K* cache: the C
  suggest paths reuse the static candidate set's cross-kernel across BO
  steps (one appended row per tell) instead of rebuilding it every
  suggest. Bit-identical results on the element-wise kernel paths
  (Matern kernels, ARD RBF; isotropic RBF may differ by ~1 ulp);
  deterministic samplers only. Off by default.
- **Batched gradient / two-stage screening methods on `GP`** —
  `acquisition_ei_grad` (batched EI values + analytic gradients),
  `posterior_grad_batch` (batched mean/std + their gradients), and
  `optimize_ei_two_stage` (mean-only screen → EI top-K → refinement).
  Signatures and behavior may change; the boundary-validation contract
  (malformed input raises `ValueError`) applies to them like the supported
  `GP` methods.
- **`picobo.fit_auto`** and **`picobo.PathwiseSampler`** — supporting
  functionality that may evolve.
- **`picobo.PicoBOSurrogate`** — a compatibility adapter for the COBO surrogate
  interface; supported only insofar as that compatibility is maintained.

### Internal (no stability guarantee)

Anything not listed above — modules and names prefixed with `_`
(`picobo._lib`, `picobo._selftest`, `picobo._threads`, …), the C ABI in
`libpicobo`/`picobo.h`, and undocumented keyword arguments — is internal and may
change or disappear at any time. Do not rely on it.

## Error handling

picoBO uses one consistent policy for reporting failures:

- **Malformed input raises immediately.** Wrong array rank/shape, a wrong column
  count, a wrong `theta`/`prior`/`bounds` length, non-finite entries, an unknown
  `kernel`/`ard_mode`/strategy name, or invalid bounds raise `ValueError` at the
  Python boundary before any pointer crosses into C. There are no silent
  fallbacks (an unknown kernel is an error, not a coerced RBF).
- **Resource failure raises.** If the native model cannot be allocated,
  construction raises `MemoryError`. If a `fit`/`update` cannot allocate
  memory to *grow* an existing model, it raises `MemoryError` and the
  previous fit is left unchanged (the model stays usable). If the C
  acquisition optimizer cannot allocate its candidate buffers,
  `optimize_ei`/`optimize_lcb` raise `MemoryError`. The batched acquisition
  evaluators (`acquisition_ei`/`acquisition_lcb`/`acquisition_pi`,
  `acquisition_ei_grad`, `posterior_grad_batch`) likewise raise
  `MemoryError` if their own work arrays cannot be allocated. Not yet
  reported by `acquisition_ei`/`acquisition_lcb`/`acquisition_pi`: an
  allocation failure inside the prediction step, or a call on a model that
  was never fitted (fit the model first). `set_learn_noise` raises
  `MemoryError` if the resized hyperparameter arrays cannot be allocated,
  and leaves the model (native and Python state) unchanged.
- **Changing parameters after fitting invalidates the fit.** `set_theta`,
  `set_noise`, `set_noise_vector`, `clear_noise_vector`, `set_learn_noise`,
  and `set_ard_mode` on a fitted model mark the cached decomposition stale:
  `predict`/acquisition/`update`/`truncate` calls raise `RuntimeError`
  (rather than silently combining new parameters with a decomposition built
  under the old ones) until `recompute()` or a (re)fit rebuilds it. A failed
  `recompute()` follows the numerical-failure policy below.
- **Numerical fit failure is loud and sticky.** If a `fit`/`fit_warm`/
  `fit_adaptive`/`update`/`update_batch` cannot factorize the kernel (a singular
  matrix that jitter cannot rescue), it emits a `RuntimeWarning` and marks the
  model unusable. Any subsequent `predict`/`predict_mean`/`predict_full_cov`,
  `acquisition_*`, `ei_value_grad`, or `optimize_ei`/`optimize_lcb` call then
  raises `RuntimeError` — rather than returning plausible-looking garbage — until
  a successful re-fit clears the state. Re-fit with a larger `noise`, fewer
  near-duplicate points, or input normalization.

## Deprecation approach

While pre-1.0, we aim to:

- announce a change in [`CHANGELOG.md`](CHANGELOG.md) under the release that makes
  it;
- keep a deprecated name working (emitting a `DeprecationWarning`) for at least
  one release where practical, before removal.

If you need a hard stability guarantee today, **pin an exact version**. Feedback
on which interfaces you depend on is welcome (see [`CONTRIBUTING.md`](CONTRIBUTING.md))
and will inform what gets stabilized first for a 1.0 line.
