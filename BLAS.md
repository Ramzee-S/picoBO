# BLAS notes: the OpenBLAS caveat and choosing a different BLAS

picoBO's heavy linear algebra (Cholesky, matrix products) runs in an external
BLAS/LAPACK. Which BLAS you link matters for **correctness** (a few builds are
buggy) and for **speed** (thread count — see the "BLAS threads" section of the
[README](README.md)). This document covers the correctness side and how to pick
a different BLAS.

## Why picoBO pins a known-good OpenBLAS

A few OpenBLAS builds have a buggy Cholesky that can silently return wrong
results (Ubuntu's *system* OpenBLAS 0.3.20 is a known example). picoBO avoids
this by default: a source install builds against **`scipy-openblas32`** — a
known-good, `DYNAMIC_ARCH` OpenBLAS maintained by the SciPy project, pulled in
automatically as a build + runtime dependency — so it is correct on any distro
regardless of the system BLAS. Prebuilt wheels bundle the same known-good
OpenBLAS.

As a backstop, `import picobo` runs a fast numerics self-check
(`picobo.verify_numerics()`) and raises loudly if a bad BLAS ever slips through,
so you get a clear error rather than silently wrong results.

## Building against a different BLAS

To build against a *different* BLAS (e.g. a tuned system OpenBLAS or MKL), either
turn the default off:

```bash
pip install . --config-settings=cmake.define.PICOBO_USE_SCIPY_OPENBLAS=OFF
```

or pin a specific `libopenblas.so` explicitly (this always wins):

```bash
GOOD=/path/to/libopenblas.so   # e.g. $CONDA_PREFIX/lib/libopenblas.so
pip install --force-reinstall --no-cache-dir . \
    --config-settings=cmake.define.BLAS_LIBRARIES=$GOOD \
    --config-settings=cmake.define.LAPACK_LIBRARIES=$GOOD
```

`./install.sh` detects and pins a good local OpenBLAS for you (used for the
development build). The `.so`'s RPATH then keeps that BLAS at runtime.

## See also

- **Thread count** (a performance, not correctness, knob): the "BLAS threads"
  section of the [README](README.md) and `picobo.set_blas_threads()`.
- **Numerics self-check**: `picobo.verify_numerics()`.
