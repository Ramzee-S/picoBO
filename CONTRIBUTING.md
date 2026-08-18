# Contributing to picoBO

Thanks for your interest in picoBO. It is early-stage research software (beta),
so the most useful contributions right now are **bug reports**, **reproducible
performance or numerical issues**, and **small, focused fixes**.

## Ground rules

- **Correctness and speed are the product.** picoBO exists to run full BO loops
  fast at small evaluation budgets (roughly `N < 500`, `D ≲ 25`) while matching
  reference GP numerics. A change that regresses either is unlikely to land.
- **Keep defaults stable.** New behavior should be opt-in (a flag, default off or
  backward-compatible). Tests, examples, and the accompanying manuscript depend
  on current defaults.
- **Preserve deterministic single-run reproducibility.** Any new randomized path
  must be seedable.

## Development setup

picoBO is a C/LAPACK core with a ctypes Python layer. You need a C toolchain, a
Fortran compiler (for the vendored L-BFGS-B), CMake ≥ 3.16, and Python ≥ 3.10.

```bash
./install.sh --build-only          # build libpicobo.so into python/picobo/
export PYTHONPATH="$PWD/python:$PYTHONPATH"
python -m pytest tests/ -q         # full Python suite
python tests/test_validate_sklearn.py   # numeric validation vs scikit-learn
```

A known-good OpenBLAS matters: some system OpenBLAS builds have a buggy Cholesky.
`import picobo` runs a numerics self-check and raises loudly if the linked BLAS
is bad. The build prefers the `scipy-openblas32` package automatically; see the
README's BLAS notes if the self-check fires.

## Before opening a pull request

1. **Keep the suites green:** `pytest tests/` and `tests/test_validate_sklearn.py`
   must pass on a good BLAS.
2. **Add a test** for any bug fix or new behavior. Input-validation and numerical
   changes especially need a regression test.
3. **Match the surrounding code.** Follow the existing C and Python style, naming,
   and comment density; the C compiles cleanly under `-Wall -Wextra -Wpedantic`.
4. **Don't regress speed.** If a change touches a hot path, sanity-check timing;
   `tests/test_perf_regression.py` guards the coarse floor.
5. **Bump versions with the helper**, never by hand:
   `python scripts/set_version.py X.Y.Z` (keeps `pyproject.toml`, `__init__.py`,
   the C header, and `CITATION.cff` in lock-step) and add a `CHANGELOG.md` entry.

## Reporting bugs

Please include: picoBO version (`picobo.__version__`), OS and CPU, how the C
library was obtained (wheel vs source build) and the linked BLAS, a minimal
runnable reproducer, and the observed vs expected behavior. Numerical reports are
most actionable with a small deterministic script and a seed.

## Scope of the public API

Not every symbol is a stable, supported interface. See
[`API_STABILITY.md`](API_STABILITY.md) for which interfaces are supported,
which are experimental, and how changes are handled. Security-relevant reports
should follow [`SECURITY.md`](SECURITY.md).
