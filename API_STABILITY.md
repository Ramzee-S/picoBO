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
  documented, on-by-default configuration (target standardization, power
  transform, EI/Thompson alternation, periodic refit). The core methods
  (`suggest`, `tell`/`tell_one`, construction with the documented core
  arguments) are supported.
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
  `adaptive_candidates`, `copula_transform`, `adaptive_y`. These explore
  research ideas and are less thoroughly exercised than the default path.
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
  `optimize_ei`/`optimize_lcb` raise `MemoryError`.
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
