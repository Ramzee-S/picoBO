# picoBO examples

Runnable, self-contained examples. Build/install picoBO first (see the top-level
`README.md`), then run any of them from the `picobo/` directory:

```bash
python examples/01_minimize.py
```

| File | Shows |
|------|-------|
| `01_minimize.py` | One-line Bayesian optimization with `minimize()` |
| `02_ask_tell_loop.py` | Driving the BO loop yourself with `Optimizer` (ask/tell) |
| `03_low_level_gp.py` | Raw GP: fit, predict, LOO diagnostics, rank-1 update |
| `04_noisy_objective.py` | Jointly learning observation noise (`learn_noise=True`) |
| `05_batched.py` | Batch BO: propose several points per round (`suggest_batch` strategies: kb/bucb/ts/ts_joint/ts_rff/lp/qei; feed back with `tell_batch`; async via `suggest(pending=...)`) |

`01`, `03`, and `04` only need `numpy`; `02` and `05` also use `scipy` for the
Sobol initial design.
