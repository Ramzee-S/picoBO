# Changelog

All notable changes to picoBO are documented here. The format loosely follows
[Keep a Changelog](https://keepachangelog.com/), and the project aims to follow
semantic versioning.

## [0.4.1.1] - 2026-12-31

**Upgrading from 0.4.0.13** — The new default optimizer settings change
the sequence of suggested points. Pass `preset=None` to `Optimizer` or
`minimize()` to retain the previous defaults. See **Changed** below for
the updated meaning of `preset="fast"` and changes to the C API.

### Added
- **Gears: `preset="quality"`, `"balanced"`, `"fast"`** on `Optimizer` and
  `minimize()`. Named configurations of existing options (pure aliases,
  bit-identical to passing the options explicitly): a Matérn-3/2 GP with
  amortized bounded refits, a trust region and EI/LCB alternation;
  "quality" adds a dimension-scaled lengthscale prior, "balanced" trades
  search effort for about 2× lower overhead, "fast" additionally thins the
  bounded refits. `picobo.optimizer.GEAR_PRESETS` lists the exact options.
- **Amortized hyperparameter refit on `Optimizer`
  (`refit_strategy="amortized"`).** Instead of cheap rank-1 updates plus one
  full multi-iteration warm refit every `refit_interval` tells (a per-step
  cost spike), it runs a bounded, loose-tolerance warm refit
  (`amortized_max_iter` L-BFGS iterations, default 15) every
  `amortized_interval` tells (default 1, or `"auto"` for a geometric-in-N
  cadence). The Yeo-Johnson lambda is refreshed at the `refit_interval`
  cadence; the standardization mean/std are re-estimated at every bounded
  refit. New C entry `gp_fit_warm_restarts_maxiter` and
  `GP.fit_warm(max_iter=, factr=, pgtol=)` back it.
- **Trust-region local search on `Optimizer` (`trust_region=True`).** A
  TuRBO-style adaptive box around the incumbent (per-dimension side scaled by
  the ARD lengthscales) restricts each `suggest`'s acquisition search; the box
  grows and shrinks from the `tell` success/failure history and
  soft-restarts below its minimum size. Knobs: `tr_length_init`,
  `tr_length_min`, `tr_length_max`, `tr_success_tol`, `tr_failure_tol`.
- **Experimental acquisition speedups** (experimental tier):
  - `Optimizer(screen_cache=True)` / `GP.set_screen_cache(True)`: reuses the
    acquisition screen's cross-kernel `K(X_train, X_cand)` across BO steps,
    appending one row per `tell`. Bit-identical results for Matérn kernels and
    ARD RBF; deterministic candidate samplers (`sobol`/`halton`) only. The
    "balanced" and "fast" gears set it, but it has no effect while the trust
    region is active (the moving box changes the candidate set every step);
    it only speeds up runs with `trust_region=False`.
  - `Optimizer(two_stage_screen=True)` (off by default): two-stage EI
    maximization in C — a posterior-mean screen, full EI on the lowest-mean
    eighth (at least 64 points), then the usual L-BFGS-B refinement.
  - New `GP` methods `acquisition_ei_grad`, `posterior_grad_batch` and
    `optimize_ei_two_stage` (C: `gp_acquisition_ei_grad`,
    `gp_posterior_grad_batch`, `gp_optimize_ei_two_stage`).
- **Comparison examples** `07_vs_botorch.py` (Hartmann-6 vs. BoTorch),
  `08_vs_cma.py` and `09_hpo_vs_cma.py` (vs. CMA-ES, including an MLP
  hyperparameter-tuning task) and `10_ard_active_dims.py` (ARD lengthscales
  identify the active inputs), plus `make_overview.py` and the self-contained
  `benchmarks_overview.html`.
  Optional backends are skipped when not installed. The comparison scripts
  use `preset=None`.

### Changed
- **The default configuration is now the "quality" gear** (`Optimizer` and
  `minimize()`: `preset="quality"` by default), so amortized refits and the
  trust region are on by default. Results of a plain `Optimizer(d)` /
  `minimize(f, d, budget)` call change accordingly; `preset=None` restores
  the previous default configuration exactly (bit-identical trajectories).
- **Explicitly passed options always win over a gear.** On `Optimizer`, the
  options a gear can set (`kernel`, `n_restarts`, `refit_strategy`,
  `refit_interval`, `n_sobol_candidates`, `n_local_starts`,
  `max_local_iters`, `acq_strategy`, `acq_lcb_freq`, `trust_region`,
  `theta_prior`, `screen_cache`, `amortized_interval`) now default to `None`
  and resolve as explicit value > gear value > stock value. `minimize()`
  exposes only part of them (`kernel`, `n_restarts`, `refit_strategy`,
  `refit_interval`, `n_sobol_candidates`, `n_local_starts`, `theta_prior`,
  and `max_lbfgs_iter`, which sets `max_local_iters`); these also default to
  `None` and resolve the same way; the other gear options always take the
  gear's value (or the stock value with `preset=None`).
- **`preset="fast"` now selects the "fast" gear.** Its previous meaning
  (`refit_interval="auto"` + `n_sobol_candidates="auto"` on the default
  configuration) is available with `preset=None` plus those two options.
- **Parameter setters on a fitted `GP` now invalidate the cached
  decomposition.** After `set_theta`, `set_noise`, `set_noise_vector`,
  `clear_noise_vector`, `set_learn_noise` or `set_ard_mode` on a fitted
  model, `predict`, acquisition, `update` and `truncate` calls raise
  `RuntimeError` until `recompute()` or a (re)fit rebuilds the
  factorization; previously they silently combined the new parameters with
  the old decomposition. `recompute()` now reports failure under the
  standard numerical-failure policy. The built-in optimizers are unaffected.
- **C API:** `gp_acquisition_ei`, `gp_acquisition_lcb`,
  `gp_acquisition_pi`, `gp_set_learn_noise` and `gp_recompute` now return
  an `int` status (`GP_STATUS_*` codes in `picobo.h`) instead of `void`.
- **`Optimizer(local_penalization=True)` documentation** now states that it
  is a single-point repulsion from already-evaluated points, distinct from
  the batch local-penalization strategy of `OptimizerV2.suggest_batch`
  (`strategy="lp"`); its automatic radius is now computed deterministically.
- **`install.sh`** now fails when the CMake configure/build or the
  `pip install` step fails, instead of continuing (and possibly testing an
  older library).

### Fixed
- **Allocation failures of the batched acquisition evaluators' own work
  arrays are now reported** (`MemoryError`) instead of silently returning
  zeros (`GP.acquisition_ei` / `acquisition_lcb` / `acquisition_pi` and the
  batched gradient evaluators). Not yet covered: an allocation failure inside
  the prediction step, and calls on a model that was never fitted.
- **`GP.set_learn_noise` can no longer desynchronize Python and C state.**
  If the native resize of the hyperparameter arrays fails, it raises
  `MemoryError` and leaves the model unchanged.
- **A failed full-recompute fallback inside a rank-1 `update` no longer
  returns a stale log-marginal-likelihood**; the numerical-failure policy
  applies instead.

### Tests
- New suites for the gears (`test_gear_presets.py`), the screen cache
  (`test_screen_cache.py`), the batched gradient and two-stage screen
  (`test_acq_grad_batch.py`) and the parameter/decomposition consistency
  contracts (`test_state_consistency.py`); trust-region and amortized-refit
  coverage in `test_optimizer_v3.py`.
- Independent reference for the LOO pseudo-likelihood
  (`TestPseudoLikelihoodReference` in `tests/test_cv_fitting.py`): literal
  leave-one-out conditioning across all kernels × ARD modes × noise modes,
  plus finite-difference gradient checks for grouped ARD and active theta
  priors.
- Order-independence: tests that depend on the library-global RNG reseed
  it, environment-dependent cases run in fresh processes, and the BLAS
  thread resolver has in-process coverage.

### Docs
- README, `README_DETAIL.md` and `API_STABILITY.md` describe the gears, the
  amortized refit, the trust region and the experimental flags; the
  configuration table shows gear and stock values.
- `examples/README.md` lists the comparison examples.
- The README includes a repository citation and a short no-warranty note.
- `THIRD_PARTY_NOTICES.md` now covers the Sobol polynomials from the Joe–Kuo table and
  gives the full license texts of the libraries bundled in the binary wheels
  (with the GPL-3.0, GCC Runtime Library Exception and LGPL-2.1 texts in
  `licenses/`); the wheel build now includes these files. `SECURITY.md` names
  GitHub private vulnerability reporting as the only contact.

## [0.4.0.13] - 2026-08-21

Patch release: one bugfix over 0.4.0.12, plus regression tests.

### Fixed
- **Spurious `MemoryError`/failure-marking on catastrophically negative but
  genuine log-marginal-likelihoods (affects released 0.4.0.12).** The Python
  boundary classified C fit/update results with `<=` against the failure
  sentinels (-1e20 numerical, -2e20 out-of-memory), so a *successful*
  factorization whose true LML fell below -2e20 — reachable from
  `Optimizer.tell_one` at N=2 on targets with a large dynamic range (the
  early target transform is degenerate; e.g. rosenbrock at D=8 yields
  lml ~ -7.6e21) — raised `MemoryError` and aborted the run. The sentinels
  are exact constants and are now matched by equality; hugely negative
  finite LMLs are treated as the successful fits they are.

### Tests
- Sentinel-classification regression tests (values below the sentinels are
  successes; exact sentinels still raise/warn) and an end-to-end
  `GP.update` extreme-target test.
- **Loop-level target-scale guards** (the class of test whose absence let
  the bug ship): a short default-configuration BO loop on a
  rosenbrock-shaped objective at target scales 1, 1e4, 1e8 and 1e-8 must
  complete, and `GP.update` far outside the fitted scale must leave the
  model usable.

## [0.4.0.12] - 2026-08-21

Post-0.4.0.11 follow-ups from a second review pass.

### Fixed
- **Native out-of-bounds write in the GP likelihood diagnostics (affects
  released 0.4.0.11 and earlier).** `GP.neg_lml`, `GP.neg_lml_grad`,
  `GP.neg_lpl`, and `GP.neg_lpl_grad` passed caller-provided theta arrays to C
  without validating their length against the model's `n_theta`. The scalar
  variants could read past an undersized array; the gradient variants allocated
  only `len(theta)` output elements while the C routine writes `n_theta`
  doubles — heap corruption reachable from public Python methods with ordinary
  NumPy input (typically a delayed `corrupted size vs. prev_size` abort). All
  four now enforce exact-length, finite, contiguous-float64 theta via the
  shared validator and allocate `n_theta`-sized gradients. Regression tests
  cover the malformed-input matrix and run in the ASan/UBSan CI job. Found by
  a follow-up external review.

### Changed
- **Scalar numeric-domain validation at the Python boundary.** Variances and
  scales (`GP(noise=)`, `set_noise`, `set_dsp_prior`), theta-bound ordering
  (`set_theta_bounds` now rejects `upper < lower`), counts (`n_restarts`,
  refit `interval`, `n_candidates`, `n_local_starts`, `max_lbfgs_iter`), and
  acquisition scalars (`f_best`, `kappa`) are validated (finite / sign /
  integer) before reaching C, raising `ValueError` instead of producing
  misleading numerics. `n_restarts=0` remains accepted (C clamps it to 1).
  All checks are once-per-call; no hot-path cost.
- **Native allocation checks in the acquisition optimizer.** The C driver
  behind `optimize_ei`/`optimize_lcb` now guards `M > 0`, `D > 0` and
  candidate-buffer size overflow, and checks every allocation. Invalid
  arguments or allocation failure return NAN through the C API (documented in
  `picobo.h`), which the Python wrappers translate to `MemoryError`; an
  L-BFGS-B workspace allocation failure degrades gracefully to the screening
  result. The C API remains reachable by internal callers, so these checks no
  longer rely on Python-side validation alone.
- **One consistent error policy on numerical fit failure.** A `fit`, `fit_warm`,
  `fit_adaptive`, `update`, or `update_batch` that hits the C Cholesky failure
  sentinel now uniformly warns (`RuntimeWarning`) and marks the model unusable;
  any subsequent `predict`/`predict_mean`/`predict_full_cov`, `acquisition_*`,
  `ei_value_grad`, or `optimize_ei`/`optimize_lcb` call raises `RuntimeError`
  until a successful re-fit, instead of returning plausible-looking garbage.
  Previously only `fit` warned and the poisoned model was silently usable. The
  full policy is documented in `API_STABILITY.md`. A never-fitted model is
  unaffected. (11 new regression tests.)

### Packaging
- **Lean binary install.** Redistributable wheels vendor OpenBLAS, so the
  `scipy-openblas32` runtime dependency is stripped from the built wheels'
  metadata (the sdist keeps it for source installs) — `pip install picobo` from
  a wheel no longer pulls a redundant ~30 MB OpenBLAS.

### Fixed (second batch)
- **`Optimizer`/`OptimizerV2`/`PicoBOSurrogate` EI fast paths bypassed the GP
  wrapper.** All three called `gp_optimize_ei*` through the raw ctypes symbol
  with the model pointer, skipping the fit-failed guard (a numerically failed
  model silently returned garbage suggestions), input validation, and the NAN
  sentinel translation. They now route through `GP.optimize_ei` — the same C
  call; the added checks are O(D) per suggest.
- **`theta_ensemble` left the GP at a perturbed theta.** The Laplace Hessian
  probe evaluates `neg_lml_grad` at `theta_mle + eps`, which writes theta into
  the model; predictions between `tell()` and the next `suggest()` used that
  perturbed state. The MLE state is now restored after the probe loop.

### Changed (second batch)
- **Allocation failure during fit/update now raises `MemoryError`.** The C
  layer returns a distinct sentinel (`GP_FIT_FAIL_NOMEM`, `-2e20`) when it
  cannot grow the model — previously indistinguishable from a Cholesky
  failure. Since the C layer leaves the previous fit unchanged on OOM, Python
  raises `MemoryError` without poisoning the model (the sticky-failure flag is
  untouched), matching the documented policy in `API_STABILITY.md`.

### Tests
- **New `tests/test_optimizer_v3.py` (57 tests): `optimizer.py` coverage 59%
  → 89%** (package total 77% → 87%). Covers constructor validation, preset
  semantics, auto schedules, all refit strategies (tell/tell_one/tell_batch),
  all seven acquisition strategies, bounds edge cases, pending-point rollback,
  batch liars, transform round-trips, experimental-flag smoke tests, seed
  determinism, and failed-fit recovery.
- Subprocess crash-isolation regression test: the exact malformed call that
  corrupted the heap in v0.4.0.11 is replayed in an isolated subprocess, so a
  future native-crash regression fails one pinned test instead of killing the
  test runner.

### CI / build
- Dropped the dead `bench_gp` CMake target (its source never existed) and
  stopped compiling the native C test executables during wheel builds.
- Coverage floor: the Python 3.12 CI job enforces `--cov-fail-under=85`.
- New lint job (ruff, `E9` + pyflakes `F` only — real defects, not style);
  the codebase was cleaned to pass it (unused imports/variables removed).
- **The exact uploaded wheel is now validated.** The metadata strip above
  modifies wheels after cibuildwheel's test step, so the wheels workflow gained
  a post-strip validation stage: `twine check` on every wheel, a
  METADATA assertion that `scipy-openblas32` is gone, and a clean-venv install
  of the stripped wheel that verifies the vendored BLAS resolves
  (`verify_numerics`) and passes the full pytest + sklearn suites.
- Ordinary CI now also runs Python 3.11 and 3.13 (previously wheel-build-only
  coverage), so interpreter-specific breakage surfaces before a release.
- Bumped GitHub actions off deprecated Node runtimes: `checkout` v4→v7,
  `setup-python` v5→v7, `upload-artifact` v4→v7, `download-artifact` v4→v8.
  (`cibuildwheel` stays pinned at v2.21; upgrading it changes build defaults
  and should be validated separately.)

### Docs
- Package docstring no longer claims "the whole BO loop runs in C"; aligned
  with the README's accurate description (compute-heavy work in C, Python
  orchestration). `picobo.h` and the README now state conspicuously that the
  C API is internal/unsupported. Fixed a README typo ("reccomended").

## [0.4.0.11] - 2026-08-18

Robustness/hardening pass following an external code review, plus a CI
hardening pass (sanitizers, a second compiler, native C tests). No
default-behavior change and no numerics change: every new check rejects
malformed input that previously became an out-of-bounds native read or a silent
wrong result. Test suite now 255 pytest + 172-check sklearn validation, plus two
native C-ABI test executables run under CTest.

### Fixed
- **ctypes boundary validation.** `GP.predict`, `predict_mean`,
  `predict_full_cov`, `acquisition_ei`/`lcb`/`pi`, `ei_value_grad`, and the
  `optimize_ei`/`optimize_lcb` bounds now validate rank, exact input
  dimensionality, length, and finiteness before calling C. Previously a 1-D
  `(n_dim,)` array was misread as `n_dim` points and a wrong-width matrix caused
  the C layer to read past the buffer; both now raise `ValueError`.
  `set_theta`/`set_theta_bounds`/`set_prior` gained the same length guards.
- **Atomic capacity growth.** `picobo_ensure_capacity` (C) now allocates all
  replacement buffers before freeing any old ones and returns a status code; on
  out-of-memory the model is left unchanged instead of holding freed/NULL
  buffers.

### Changed
- **No more silent fallbacks.** An unknown `kernel`/`ard_mode`/refit-strategy/
  fit-objective/restart-selection name now raises a descriptive `ValueError`
  instead of silently selecting a default (unknown kernel used to become RBF).
- **Accurate C-header claims.** `picobo.h`'s design banner no longer claims "no
  dynamic allocation in hot paths" or "thread-safe: no global state"; it now
  states that some paths allocate temporaries and that the library is not
  thread-safe and keeps process-global state (RNG, BLAS thread controls).

### Added
- `tests/test_input_validation.py` — 31 malformed-input regression tests.
- `tests/test_version_consistency.py` — the version string is now
  single-sourced from `pyproject.toml` and enforced across `__init__.py`,
  `src/picobo_internal.h`, and `CITATION.cff` by CI.
- `CONTRIBUTING.md`, `SECURITY.md`, and `API_STABILITY.md`.
- **Native C-ABI tests.** `tests/test_gp.c` and `tests/test_kernel.c` exercise
  the C engine directly (create/fit/predict/update/truncate, posterior and
  full-covariance consistency, and finite-difference checks of the EI, marginal-
  likelihood, and kernel-lengthscale gradients). They build as the `test_gp` /
  `test_kernel` executables and are registered with CTest. (The CMake targets
  had referenced these files for some time, but the sources were absent, so the
  targets were silently skipped.)

### CI
- **AddressSanitizer + UndefinedBehaviorSanitizer job.** A Debug build compiled
  with `-fsanitize=address,undefined -fno-sanitize-recover=undefined` runs the
  native C tests and the full Python suite over the ctypes boundary — the path
  where an out-of-bounds native read or UB regression would surface.
- **Clang build.** The C engine is now also built and tested with Clang, not
  only GCC, to flush out compiler-specific portability / UB issues.
- The standalone sklearn numerical validation (172 checks) already gates CI as
  an explicit step.

## [0.4.0.10] - 2026-08-18

Speed work: profiling-driven, all opt-in
or transparently faster, default behavior and numerics unchanged
(221 tests + 172-check sklearn validation green on two machines).

### Added
- **`Optimizer(refit_interval="auto")`** — geometric-in-N periodic refit
  schedule: interval `= max(5, min(50, N//8))`, identical to the default at
  small N, then refit only every ~12% training-set growth. Composes with
  `refit_strategy="adaptive"` as its ceiling. Benchmark-validated (5 functions
  × D∈{2,6,10,20}, 50 seeds, second machine): no measurable quality loss.
- **`Optimizer(n_sobol_candidates="auto")`** — D-scaled acquisition screen,
  `min(2048, max(256, 64·D))`. 1.5–2× faster suggests at D ≤ 10 at validated
  equal quality (the screen only seeds the top-K L-BFGS refinement).
- **`Optimizer(preset="fast")` / `minimize(..., preset="fast")`** — shorthand
  for the validated fast configuration (`refit_interval="auto"` +
  `n_sobol_candidates="auto"`): 1.4–1.8× at 40–100-eval budgets, 2.6–4.3× at
  300-eval budgets, no measured quality loss (5 functions × D∈{2,6,10,20},
  50 seeds, two machines). Explicit non-default values win over the preset.
- **`Optimizer(candidate_sampler=...)` / `GP.optimize_ei(sampler=...)`** —
  screening sequence option: `'sobol'` (default), `'halton'`, `'uniform'`,
  `'lhs'`; new C entry point `gp_optimize_ei_sampler` (`GP_ACQ_SAMPLER_*`).
  All samplers are deterministic per run. Benchmarks favor Sobol — the
  alternatives are provided for experimentation.

### Changed
- **SIMD kernel-gradient contraction** (`kernels_grad.c`): the LML-gradient
  pair loop now runs on gathered contiguous rows with AVX2 per-dimension
  accumulation (theta buckets folded once at the end), replacing the scalar
  strided loop. Same math, summation order aside; validated by
  finite-difference gradient tests up to D=19 and the sklearn suite.
  Measured (two machines): ~1.5–1.7× on the gradient share of each L-BFGS
  iteration and **1.3–1.5× on the end-to-end warm refit at D = 17–50**
  (the hyperopt refit is ~72% of the per-iteration budget at D=50);
  D ≤ 8 unchanged. No cliff at D=16→17 exists — the cost was a smooth
  scalar tax growing with D.
- **Blocked pending-point injection** in `Optimizer.suggest(pending=...)` and
  `OptimizerV2.suggest(pending=...)`: the mean-liar fantasies of all pending
  points are injected in one block Cholesky update instead of P sequential
  rank-1 updates (mean-liar hallucination is variance-only, so this is
  numerically identical — verified by test). 2.4–5.9× faster injection;
  `suggest(pending=P)` cost is now essentially flat in P.

### Added (async)
- **`examples/06_async_pool.py`** — full asynchronous-BO pattern: process
  worker pool with variable eval times, instant re-dispatch on each
  completion via `suggest(pending=...)`, speculative pre-compute of the
  next suggestion (zero dispatch latency), `--compare` mode vs synchronous
  batch rounds (~1.8× throughput with 4 workers on a heavy-tailed
  workload). Deterministic in-process tests in `tests/test_async_loop.py`.

### Fixed
- **`suggest(pending=...)` could re-pick a pending point** (both
  `Optimizer` and `OptimizerV2`): the mean-liar fantasy shrinks the
  variance but leaves the mean, so EI stayed positive at a pending point
  whose predicted mean beat `f_best` — the acquisition collapsed onto it.
  The EI incumbent is now lowered to the best fantasy mean
  (Kriging-Believer semantics, matching the `suggest_batch` loop).
- **Segfault in the C acquisition optimizer at `n_local_starts=0`**
  (screen-only mode): K=0 read past a zero-byte allocation. The screening
  argmin is now computed directly; `n_local_starts=0` is a supported way to
  skip local refinement.
- **Halton screening bases for dimensions > 20 were not prime** (the fallback
  synthesized composite bases → degenerate projections); replaced with a
  proper 128-prime table covering all supported dimensions.

## [0.4.0.9] - 2026-08-17

Hardening release prompted by an external review, plus first-time packaging for
PyPI (Linux wheels + sdist). No change to default behavior or numerics.

### Fixed
- **Input validation at the ctypes boundary** (`engine.py`): `fit`,
  `fit_adaptive`, `fit_warm`, and `update_batch` now reject a `y` whose length
  does not match `X.shape[0]` (the C layer reads `y` as a bare pointer sized by
  `N`, so a short `y` was an out-of-bounds read), a wrong column count, and
  non-finite `X`/`y` (previously a `NaN`/`Inf` propagated silently into every
  prediction). `update` validates the point dimension and a finite target. The
  `python -O`-stripped `assert` on dimensions is replaced by a real
  `ValueError`.
- **`install.sh` BLAS auto-detection**: the NumPy/SciPy-wheel fallback globbed
  `lib*openblas*.so*` and pinned the first match unchecked. On modern NumPy that
  is the ILP64 build (`libscipy_openblas64_`, symbol `dgemm_64_`), so `import
  picobo` failed with `undefined symbol: dgemm_`. It now skips `*64_*`/`ilp64`
  names and verifies the candidate actually exports the LP64 `dgemm_` (also
  rejecting SciPy's symbol-prefixed `scipy_dgemm_` and any unloadable library),
  with an actionable message when none qualifies. (Does not affect the
  `pip install` path, which links the bundled `scipy-openblas32`.)
- **C version string**: `gp_version()` reported `"0.1.0"` regardless of the
  package version; it now tracks `__version__` (checked by a test).

### Added
- Redistributable **PyPI packaging**: a `publish` step in the `wheels` workflow
  (PyPI/TestPyPI via OIDC Trusted Publishing) and a hardened `sdist.exclude`.
- Compile-time `_Static_assert(GP_MAX_DIM <= PICOBO_MAX_DIM)` so the fixed C
  stack buffers can never be under-sized by a future dimension-bound change.
- Regression tests: `TestBoundaryValidation` (mismatched-length / non-finite
  input paths) and a `gp_version() == __version__` drift check.

## [0.4.0.8] - 2026-08-15

Feature: **fixed per-point observation noise** (opt-in) — the
stochastic-kriging / `FixedNoiseGP` pattern for observations whose noise
variance is *known* (e.g. sample variances of replicate measurements). Off by
default; without it the noise model remains the single scalar σn² (fixed or
learned) and all existing behavior is bit-identical.

### Added
- **C**: `gp_set_noise_vector` / `gp_clear_noise_vector` / `gp_get_noise_vector`
  store a per-point variance vector that is ADDED to the scalar `noise_var` on
  the kernel-matrix diagonal in every objective and decomposition path (fit,
  LML value+grad incl. the CG path, LOO pseudo-likelihood value+grad, LOO/k-fold
  diagnostics, noise grid search). `gp_update_noisy` / `gp_update_batch_noisy`
  carry the appended points' terms through the rank-1 / block-Cholesky updates;
  `gp_truncate` rollback needs no special handling (row-aligned storage).
  Composes with `learn_noise` — the learned scalar becomes a global nugget on
  top of the fixed variances; noise-gradient formulas are unchanged (exact).
- **Python `GP`**: `fit`/`fit_warm(..., noise_var=array)`,
  `update(..., noise_var=scalar)`, `update_batch(..., noise_var=array)`,
  `set_noise_vector`/`clear_noise_vector`/`get_noise_vector`/`has_noise_vector`.
  Validates length/finiteness/non-negativity; raises a clear error against an
  older `libpicobo` without the symbols.
- **`OptimizerV2`**: `tell`/`tell_one`/`tell_batch(..., noise_var=...)` take
  variances in **raw target units** and rescale by `1/y_std²` internally under
  `y_standardize`; the vector stays row-aligned across warm refits, periodic
  rank-1 updates, and batch fantasy/rollback. Observations told without
  `noise_var` get a fixed term of 0 (scalar noise still applies).
- **Tests**: `tests/test_fixed_noise.py` (18 tests) + a section G in
  `tests/test_validate_sklearn.py` (18 checks) validating posterior mean/std
  and LML against sklearn's `alpha`-array GP to machine precision, plus
  finite-difference gradient checks, update/truncate consistency, and the
  OptimizerV2 rescaling/bookkeeping.

### Fixed
- The LOO pseudo-likelihood signal-variance gradient used a shortcut identity
  (`A·K_nf = I − σn²A`) valid only for a scalar noise diagonal; it now uses the
  weighted form when a per-point vector is active (scalar path untouched).

## [0.4.0.7] - 2026-08-15

Packaging: drop end-of-life Python versions. No code or API changes.

### Changed
- **Minimum Python is now 3.10** (`requires-python = ">=3.10"`), and the wheel
  build matrix is `cp310`–`cp313`. Python 3.8/3.9 are past/nearing end-of-life
  and current cibuildwheel (4.x) no longer builds 3.8; this keeps the matrix
  small and buildable with a single command (no per-version overrides).

Note: `scipy-openblas32` remains a **runtime** dependency by design — a *source*
install links it via RPATH to the sibling package; redistributable wheels vendor
their own copy (auditwheel) and do not need it at runtime, but the metadata
dependency is shared between sdist and wheel.

## [0.4.0.6] - 2026-08-15

Performance: size-aware BLAS thread control. On many-core machines OpenBLAS
defaulted to spreading every fit across (nearly) all cores, which for picoBO's
target regime (small N) is *slower* than a few threads — thread launch/sync
overhead dominates the small matrix work — and needlessly monopolizes a machine
often shared with the simulations being optimized. picoBO now picks a small,
size-aware thread count by default. Numerics are unchanged; single-run results
stay deterministic for a fixed policy.

### Added
- **`picobo.set_blas_threads(n)`** and **`picobo.get_blas_threads()`** public
  API. `set_blas_threads(int)` pins a fixed count; `set_blas_threads("auto")`
  (re)enables the size-aware policy. `get_blas_threads()` returns the current
  mode, live thread count, controllability, and policy string.
- **`PICOBO_NUM_THREADS`** environment variable: an integer pins that many
  threads; `auto` selects the size-aware policy. Takes precedence over
  `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS` for picoBO's own BLAS.
- C forwarders `picobo_set_blas_threads` / `picobo_get_blas_threads` /
  `picobo_can_control_blas_threads` (`src/threads.c`), weak-linked so they work
  for both the `scipy_`-prefixed and plain OpenBLAS builds and no-op safely on a
  BLAS whose thread count cannot be controlled at runtime.

### Changed
- **Default BLAS threading is now size-aware**, applied automatically at import:
  `N < 128 -> 2 threads`, `N >= 128 -> 4` (hard cap 4, further capped to
  `os.cpu_count()`). Benchmarks on 14- and 104-core machines put the
  single-process knee at ~4 threads across the whole target range (N < ~500);
  4->16 threads is flat and eventually regresses, and using all cores is
  consistently the slowest option. The cap is a small constant, not scaled to
  core count. An explicit `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS` (without
  `PICOBO_NUM_THREADS`) is respected and left untouched.
- picoBO's linked OpenBLAS is separate from numpy's and scipy's (each bundles
  its own), so this does not change their threading.

### Note — parallel benchmarking
Running many BO loops at once (one per process) is the opposite regime: BLAS
threads from different processes contend for the same cores. Total throughput is
maximized at **1 thread per process** (measured ~4–6× faster than 4
threads/process at full core utilization). Set `PICOBO_NUM_THREADS=1` in each
worker. See the README "BLAS threads" section.

## [0.4.0.5] - 2026-08-15

Packaging: correct-by-default BLAS for source installs and redistributable
wheels. No API or numerical-behavior changes; existing code runs unchanged.

### Changed
- **Source installs now build against `scipy-openblas32`** by default — a
  known-good, `DYNAMIC_ARCH` OpenBLAS pulled in automatically as a build +
  runtime dependency. This makes `pip install .` / `pip install git+...` correct
  on any distro regardless of the system BLAS (some, e.g. Ubuntu's system
  OpenBLAS 0.3.20, have a buggy Cholesky). scipy-openblas32 exports `scipy_`-
  prefixed symbols, handled transparently via compile-time remapping plus a small
  BLAS-1 shim (`src/blas_shim.c`) for the vendored Fortran L-BFGS-B.
  Fully override-able: `-DBLAS_LIBRARIES=...` wins, or
  `-DPICOBO_USE_SCIPY_OPENBLAS=OFF` restores the system-BLAS path.
- **Redistributable Linux wheels** (cibuildwheel + auditwheel) now vendor the
  known-good OpenBLAS and libgfortran, producing self-contained
  `manylinux_2_28_x86_64` wheels for CPython 3.8–3.13. Wheels require an
  AVX2-capable CPU (`x86-64-v3`, ~2013+); the vendored OpenBLAS is `DYNAMIC_ARCH`
  and dispatches per-CPU at run time.
- Clearer install-time diagnostics: the numerics self-check prints exact
  remediation commands, and CMake warns when linking an unpinned system BLAS.
- README installation section restructured (prebuilt wheel / source / dev build).

## [0.4.0.4] - 2026-08-15

Cross-validation-based fitting options: exact k-fold diagnostics, the LOO
pseudo-likelihood as an alternative fitting objective, CV-based restart
selection, warm refits with escape restarts, adaptive refit scheduling,
cross-model selection (`fit_auto`), MAP hyperprior passthrough, and
dimension limits. All opt-in; defaults and existing behavior unchanged
(the D limits are the one behavioral change: creation now fails for
D > 50 and warns from D >= 20).

### Added
- **`gp_kfold_diagnostics`** (C, → `GP.diagnostics_kfold(k, seed)`): exact
  k-fold CV at the current hyperparameters via the block leave-one-out
  identity (`e_F = (A_FF)^{-1} alpha_F`, `Sigma_F = (A_FF)^{-1}` with
  `A = (K + sigma_n^2 I)^{-1}`). One O(N^3) inverse (cached `compute_K_inv`)
  plus k small Choleskys — no refits. Seeded fold shuffle (local RNG stream;
  does not disturb fit reproducibility); `k = N` reproduces
  `gp_loo_diagnostics` exactly.
- **LOO pseudo-likelihood objective** (`src/pseudo_lik.c`;
  `gp_set_fit_objective` / `GP.set_fit_objective("loo")` /
  `Optimizer(fit_objective="loo")`): negative LOO log predictive probability
  with the analytic gradient of R&W eq. 5.13, plugged into the existing
  L-BFGS-B multi-restart machinery (same theta priors/bounds as LML). The
  signal-variance and noise gradient components are gemm-free via
  `A K = I - sigma_n^2 A`; each lengthscale parameter costs one N x N gemm
  (irreducible, R&W 5.4.2), so isotropic/grouped ARD stays near LML cost
  while full ARD at large D is a deliberate slow mode. Test hooks
  `gp_neg_lpl` / `gp_neg_lpl_grad` (→ `GP.neg_lpl`, `GP.neg_lpl_grad`).
  New kernel helpers `kernel_grad_base` / `kernel_grad_matrix_ls`
  materialize per-parameter derivative matrices for all three kernels.
- **CV-based restart selection** (`gp_set_restart_selection` /
  `GP.set_restart_selection("loo")` / `Optimizer(select_by="loo")`):
  multi-restart fits still optimize the fitting objective with analytic
  gradients, but the winning restart is chosen by LOO NLPD (one extra
  Cholesky + `dpotri` per restart) — cheap robustness under kernel
  misspecification, usable inside the fast BO loop.
  `hyperopt_multi_restart` now returns the selection score, so the noise
  grid (`gp_optimize_noise`) automatically selects on the same criterion.
- **`gp_fit_warm_restarts`** (C, → `GP.fit_warm(X, y, n_restarts=...)` /
  `Optimizer(warm_restarts=...)`): warm refit plus optional random escape
  restarts so a long warm-refit sequence ('warm'/'periodic' strategies)
  cannot stay trapped in a stale theta local optimum. `gp_fit_warm` is the
  `n_restarts=1` special case (behavior unchanged).
- **Dimension limits** (`GP_MAX_DIM` in picobo.h): hard limit `D <= 50` —
  `gp_create` returns NULL and `GP(n_dim=...)` raises `ValueError` outside
  `[1, 50]` (internal per-dimension stack buffers are sized for bounded D;
  previously full ARD with D > 128 silently overflowed them). A
  `UserWarning` is emitted from `D >= 20`, where small-budget surrogate
  quality degrades (suggests isotropic/grouped ARD).
- **Joint fold NLPD** in k-fold results (`nlpd_joint`): each fold scored
  under its full joint Gaussian (log-det from the fold factor,
  `e' Sigma^-1 e = alpha_F' e` for free); coincides with the marginal
  `nlpd` at `k = N`.
- **`gp_set_warm_restarts`** (C, → `GP.set_warm_restarts`): escape restarts
  for the C-level automatic refit policy ('warm'/'periodic' after
  `gp_update`), matching `gp_fit_warm_restarts` for explicit refits.
- **`OptimizerV2` and `minimize()`** now expose `fit_objective`,
  `select_by`, and `warm_restarts` (v3 `Optimizer` already did).
- **Adaptive refit strategy** (`GP_REFIT_ADAPTIVE` /
  `refit_strategy="adaptive"` on `Optimizer`/`OptimizerV2`/`minimize`, C
  policy configured via `gp_set_refit_strategy` +
  `gp_set_adaptive_thresholds`, → `GP.set_adaptive_thresholds`): behaves
  like 'periodic' (rank-1 updates, warm refit at the `refit_interval`
  ceiling) but additionally triggers an EARLY warm refit when, relative to
  the LOO diagnostics measured after the last refit, `loo_nlpd` worsens by
  more than `adaptive_nlpd_delta` (default 0.2) or `loo_coverage95` drops
  by more than `adaptive_cov_delta` (default 0.15). Monitoring costs one
  O(N^3) diagnostic per update — FAST at loop sizes. Baselines re-anchor
  after every refit; the pre-existing `max_incremental` drift guard is
  unchanged and still forces a refit after 20 rank-1 updates.
- **`picobo.fit_auto(X, y, ...)`** (`model_select.py`): cross-model
  selection — fit every (kernel, ard_mode) candidate on the chosen
  objective (analytic gradients), score by `criterion` ('loo' LOO NLPD
  default, 'kfold', or 'lml'), return the winning fitted `GP` plus a
  sorted per-candidate report. One ordinary fit + one O(N^3) inverse per
  candidate — FAST. Deterministic per `seed`; supports `learn_noise`,
  `fit_objective`, `theta_prior` passthrough ('grouped' ARD excluded —
  needs a group assignment).
- `minimize()` now also exposes `refit_strategy` (default 'periodic').
- **Hyperprior passthrough on the v3 `Optimizer` and `minimize()`**:
  `theta_prior="none"|"dsp"` (+ `dsp_sigma`) constructor parameter, and
  `set_dsp_prior` / `set_theta_prior` / `clear_prior` methods (parity with
  `OptimizerV2`/`GP`). Priors were already implemented in both objectives
  (identical value+gradient terms in `likelihood.c` and `pseudo_lik.c`),
  so this makes MAP type-II ML (`fit_objective="lml"` + prior) and
  MAP-regularized LOO (`"loo"` + prior) reachable from the recommended
  API — there is deliberately no separate "MAP" objective enum. FAST
  (O(n_theta) extra terms).
- README: dimension limits in the intro; new "Cross-validation:
  diagnostics, fitting, and selection" section under `GP`; configuration
  reference rows for the new options (incl. `use_cg` being ignored under
  the LOO objective). All CV options are tagged **FAST** (BO-loop safe) or
  **SLOW** (`fit_objective="loo"` with full ARD — offline fitting only),
  with measured run-time context, in the README, the docstrings
  (engine/Optimizer/OptimizerV2/minimize), and the picobo.h comments — the
  default fast path is unchanged and none of these options are active
  unless explicitly enabled.
- Tests: `tests/test_cv_fitting.py` (18 tests — k=N ≡ LOO exactness,
  determinism/seed-sensitivity, RNG-stream isolation, LPL value vs LOO NLPD
  consistency, finite-difference gradient checks across kernels x ARD modes
  x learn_noise, LOO-objective and LOO-selection fits, warm-restart
  improvement, Optimizer passthrough).

## [0.4.0.3] - 2026-08-12

Batch-acquisition baselines + low-overhead machinery for parallel/async BO
studies (compare batch strategies per problem/machine/parallelism).

### Added
- **`gp_predict_full_cov`** (C, → `GP.predict_full_cov`): joint posterior mean
  and full latent covariance over M test points (one `dtrsm` + `dsyrk`). The
  primitive behind joint TS and future q-point acquisitions.
- **`gp_optimize_lcb`** (C, → `GP.optimize_lcb`): minimize `mu - kappa*sigma`
  with the same Sobol-screening + multi-start L-BFGS-B machinery as EI, using
  a shared analytic posterior-gradient core (`acq_opt.c` refactor; EI behavior
  unchanged, dead finite-difference helper removed).
- **`OptimizerV2.tell_batch(X, y)`**: feed back a parallel batch with one
  target-transform pass, rank-1 updates in C, and at most one warm refit per
  batch (instead of per-point refit bookkeeping).
- **New `suggest_batch` strategies**: `"bucb"` (GP-BUCB: greedy LCB +
  hallucinated mean-liar updates — variance-only, with exact rollback),
  `"ts_joint"` (coherent draws from the joint posterior over the candidate
  set), `"ts_rff"` (pathwise Thompson sampling: random-Fourier-feature sample
  paths minimized continuously; `picobo.PathwiseSampler`), `"lp"` (local
  penalization: one EI sweep + multiplicative distance penalty).
- **Asynchronous suggestions**: `suggest(pending=X_in_flight)` fantasizes
  in-flight points with the mean liar (GP-BUCB hallucination) and rolls back.
- **`gp_get_normalization`** (C, → `GP.get_normalization`) and
  `GP.signal_var` — expose the exact input scaling / kernel amplitude so
  Python-side samplers match the C model.
- Tests: `tests/test_batch_v2.py` (29 tests — truncate exactness, full-cov
  consistency, LCB/EI optimizer guards, tell_batch equivalence, pending
  rollback, per-strategy batch validity, mini batch-BO vs random search).

### Changed
- **`gp_truncate` is now O(N^2)** : Cholesky factors are nested, so rolling
  back appended fantasy points reuses the leading block of L (one `dpotrs`
  for alpha) instead of rebuilding + refactorizing the kernel matrix (O(N^3)).
  Fantasy-heavy loops (KB/BUCB batches, async `pending`) get cheaper at
  large N; results are bit-identical.

### Added (round 2 — open-issue fixes)
- **`picobo.seed_rng(seed)`** (C: `gp_seed_rng`): seed the library-global
  RNG behind hyperopt restarts; seeded fits are bit-reproducible.
- **Block `gp_update_batch`**: one `dtrsm` panel solve + one B x B corner
  factorization instead of B sequential rank-1 updates; refit policy applied
  once per batch (counters advance by B); sequential fallback on
  near-singular corners. The refit policy is now a single shared helper
  (`apply_refit_policy`) used by `gp_update` and `gp_update_batch`.
- **`Optimizer` (transform-rich class) batch support**: `tell_batch`,
  `suggest(pending=...)`, and `suggest_batch` with `"kb"` (greedy fantasy
  loop around its own configured acquisition/transform stack) and
  `"ts_rff"` (with inverse Kumaraswamy mapping under input warping).
- **`suggest_batch(strategy="qei")`** in `OptimizerV2`: greedy Monte-Carlo
  qEI over the top-EI candidate pool with coherent joint posterior samples
  (submodular greedy => (1-1/e) approximation over the pool).
- **`"lp"` upgraded to González et al. (2016)**: soft Lipschitz exclusion
  penalizer (erfc form, L estimated from posterior-mean differences over the
  pool) with hard exclusion of re-picked pool points; the old Gaussian
  repulsion remains as the scipy-free / fixed-radius fallback.
- **`"bucb"` kappa schedule**: `kappa=None` selects the GP-UCB growing
  schedule sqrt(2 log(t^2 pi^2 / (6*0.1))).
- **`"ts_joint"` candidate dedup**: drops pool candidates that nearly
  coincide with training points (they wasted budget and their near-duplicate
  rows ill-conditioned later refits — the "slow tells" issue).
- **`PathwiseSampler.eval_per_path`**: per-path probe evaluation; the
  refinement loop no longer computes a (q, q) cross matrix for its diagonal.

### Fixed
- **Default seeds for stochastic strategies no longer collapse across study
  repetitions.** Previously the per-call seed defaulted to the training-set
  size, so repetitions with the same evaluation schedule shared identical
  Sobol pools and posterior draws — ts/ts_joint/lp/qei could return
  literally identical results across independent runs. Default seeds are now
  derived from a hash of the observed targets plus an optional
  constructor-level `seed` salt (`Optimizer(..., seed=)`,
  `OptimizerV2(..., seed=)`): runs stay exactly reproducible given the same
  data and salt, repetitions with different initial designs decorrelate
  automatically, and an explicit per-call `seed=` still overrides
  everything. Also applied to `Optimizer`'s Thompson-sampling acquisition
  draws (same collapse mechanism via `_acq_step`-derived seeds).

## [0.4.0.2] - 2026-08-10

Batch-acquisition improvements. No change to default `suggest_batch`
output — the new liar defaults to the classic Kriging-Believer mean.

### Added
- **`OptimizerV2` batch liar is tunable** via `batch_liar` (`"kb"` default =
  posterior mean; `"pessimistic"` = mean + `batch_kappa`·std, recommended for
  multimodal problems; `"cl"` = worst observed) and `batch_kappa`.
- **Thompson-sampling batch**: `suggest_batch(strategy="ts")` draws q independent
  posterior samples over a Sobol set (diverse by construction, no fantasy).
  Reproducible: seed derived from training size, or pass `seed=`.
- **Analytical EI gradient** in C (`gp_ei_value_grad` → `GP.ei_value_grad`); the
  L-BFGS acquisition optimizer now uses it instead of finite differences
  (matches FD to ~1e-6; faster, scaling with dimension).
- **`GP.truncate(n)`** (C `gp_truncate`) to roll the training set back to its
  first `n` points.

### Changed
- **`suggest_batch` rollback is O(N²) and drift-free.** Fantasy points are undone
  with `truncate()` instead of a full re-fit — 24–199× faster and no
  hyperparameter drift between the pre-batch fit and the rollback.

## [0.4.0.1] - 2026-08-10

### Fixed
- **`OptimizerV2.suggest_batch` returned identical points on wide-range
  objectives.** `OptimizerV2` fed raw targets to the GP, so on objectives with
  a large output range (e.g. Rosenbrock) Expected Improvement collapsed to ~0
  across the domain, the acquisition optimizer returned a trivial default
  point, and the Kriging-Believer batch degenerated to `q` identical points —
  silently, with no warning.

### Added
- **`y_standardize` option on `OptimizerV2`** (default `True`), mirroring the
  main `Optimizer`. Targets are standardized to zero mean / unit variance
  internally; `f_best` arguments and `predict` results remain in original
  units. Set `y_standardize=False` to restore the previous raw-target
  behaviour (some existing tests or examples may depend on it).
- **Degeneracy guardrail in `suggest_batch`.** If a suggested point duplicates
  one already in the batch, a space-filling point is substituted and a
  `RuntimeWarning` is emitted, so a non-diverse batch is never returned
  silently.
- Regression tests covering batch diversity on a wide-range objective and
  raw-unit `predict` output.

## [0.4.0]

- Initial public release.
