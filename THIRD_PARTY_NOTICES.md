# Third-party notices

picoBO is distributed under the MIT License (see `LICENSE`). It bundles and/or
depends on the following third-party components, under their own licenses.

## Bundled (redistributed in this repository)

### L-BFGS-B (version 3.0)
- Location: `external/lbfgsb/` (`lbfgsb.f`, `linpack.f`, `timer.f`)
- License: New BSD (3-clause) — see `external/lbfgsb/License.txt`
- Copyright (c) 2011, Jorge Nocedal and Jose Luis Morales.
- Note: `lbfgsb.f` has been modified from the original (diagnostic `write`
  statements gated/silenced; changes are marked with `c-picobo` comments).
- The authors request that publications using L-BFGS-B cite:
  - R. H. Byrd, P. Lu, J. Nocedal, *A Limited Memory Algorithm for Bound
    Constrained Optimization*, SIAM J. Sci. Stat. Comput., 16(5), 1995.
  - C. Zhu, R. H. Byrd, J. Nocedal, *Algorithm 778: L-BFGS-B*, ACM TOMS,
    23(4), 1997.
  - J. L. Morales, J. Nocedal, *Remark on "Algorithm 778"*, ACM TOMS,
    38(1), 2011.

## Runtime dependencies (not redistributed)

### BLAS / LAPACK (OpenBLAS recommended)
- Linked at build time; not included in this repository.
- OpenBLAS is licensed under the BSD 3-clause license.
- A few OpenBLAS builds have a buggy Cholesky (`dpotrf`/`dpotrs`); picoBO's
  import-time self-check detects this and raises rather than returning wrong
  results. Prefer a recent OpenBLAS, or use the prebuilt wheels (BLAS bundled).

### NumPy
- Required Python dependency; licensed under the modified BSD (3-clause) license.
