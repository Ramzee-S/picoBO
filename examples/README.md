# picoBO examples

Runnable, self-contained examples. Build/install picoBO first (see the top-level
`README.md`), then run any of them from the repository root:

```bash
python examples/01_minimize.py
```

## API walkthroughs

| File | Shows |
|------|-------|
| `01_minimize.py` | One-line Bayesian optimization with `minimize()` |
| `02_ask_tell_loop.py` | Driving the BO loop yourself with `Optimizer` (ask/tell) |
| `03_low_level_gp.py` | Raw GP: fit, predict, LOO diagnostics, rank-1 update |
| `04_noisy_objective.py` | Jointly learning observation noise (`learn_noise=True`) |
| `05_batched.py` | Batch BO: propose several points per round (`suggest_batch` strategies: kb/bucb/ts/ts_joint/ts_rff/lp/qei; feed back with `tell_batch`; async via `suggest(pending=...)`) |
| `06_async_pool.py` | Asynchronous BO over a process worker pool: `suggest(pending=...)` conditioning + speculative pre-compute |

`01`, `03`, and `04` only need `numpy`; `02`, `05`, and `06` also use `scipy` for
the Sobol initial design.

## Comparisons

> The comparison scripts 07, 08 and 09 and `make_overview.py` select
> picoBO's stock configuration with `preset=None` (example 10 fits a `GP`
> directly), and the figures (07–10 and `benchmarks_overview.html`) were made
> with it. picoBO's default is the `"quality"` gear (see the top-level
> README); the scripts and figures will be updated and regenerated with the
> gears.

The comparisons focus on **wall-clock time**. In the runs shown in
`benchmarks_overview.html`, picoBO's progress per evaluation was similar to
that of the other GP-BO tools tested and ended below CMA-ES within the small
budgets used, while it needed a few milliseconds per decision (about 100x less
than BoTorch in those runs); that overhead is small once one evaluation takes
100 ms or more (see the table there). Examples 07, 08 and 09 compare against
BoTorch (a widely used GP-BO library) and CMA-ES (a common choice for
derivative-free optimization in ~5–20 dimensions); example 10 shows what the
fitted GP tells you about the inputs.

| File | Shows | Optional extras |
|------|-------|-----------------|
| `07_vs_botorch.py` | vs. **BoTorch** on Hartmann-6: same Sobol init and budget, single-threaded — final values and wall-clock time of both | `botorch`, `matplotlib` |
| `08_vs_cma.py` | vs. **CMA-ES** on 10-D Ackley/Rosenbrock/Griewank: best value per number of evaluations, and what each method's per-decision overhead adds at 10–100 ms/eval | `cma`, `botorch` (opt-in via `PICOBO_BOTORCH=1`), `matplotlib` |
| `09_hpo_vs_cma.py` | Real HPO: tuning an 8-hyperparameter MLP on digits (~100 ms/fit) vs. **CMA-ES** — validation log-loss and error per number of evaluations, and per-decision overhead | `scikit-learn` (required), `cma`, `botorch` (opt-in), `matplotlib` |
| `10_ard_active_dims.py` | Interpretability: after fitting, picoBO's ARD lengthscales indicate **which inputs matter** — three active dimensions among ten, ranked by strength — a by-product of the GP fit, not a race | `matplotlib` |

Each **degrades gracefully**: missing optional backends are skipped (picoBO plus
a random baseline always run). BoTorch is the slowest to *decide*, so `08`/`09`
leave it off unless `PICOBO_BOTORCH=1` is set.

`benchmarks_overview.html` is a single self-contained page (all figures embedded
as base64, opens offline) built by `make_overview.py`: the Hartmann, CMA-ES,
ARD and MLP sections above, plus a small gallery of the 01–06 API examples. Regenerate it for your own machine with:

```bash
pip install scipy matplotlib cma scikit-learn optuna scikit-optimize
python examples/make_overview.py
pip install botorch                        # optional, for the BoTorch curves
HEAVY=1 python examples/make_overview.py   # also run BoTorch (slow, minutes)
```

`cma`, `scikit-learn`, `optuna` and `scikit-optimize` are optional: sections
or curves whose package is missing are left out (`scikit-learn` is needed
for the MLP section, `optuna` and `scikit-optimize` add curves to it).
