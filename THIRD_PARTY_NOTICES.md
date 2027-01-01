# Third-party notices

picoBO is licensed under the GNU Affero General Public License, version 3
only (`AGPL-3.0-only`). See [LICENSE](LICENSE). The following third-party
components retain their own licenses and copyright notices.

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

### Sobol polynomials (S. Joe and F. Y. Kuo)
- Location: `src/sobol.c` (the polynomials for dimensions 2–14 follow their
  table; the initial direction numbers and the polynomials for dimensions
  15–21 are picoBO's own choice)
- Source: <https://web.maths.unsw.edu.au/~fkuo/sobol/>; S. Joe and F. Y. Kuo,
  *Constructing Sobol sequences with better two-dimensional projections*,
  SIAM J. Sci. Comput. 30, 2635–2654, 2008.
- License (BSD-style):

```
Copyright (c) 2008, Frances Y. Kuo and Stephen Joe
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.

    * Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in the
      documentation and/or other materials provided with the distribution.

    * Neither the names of the copyright holders nor the names of the
      University of New South Wales and the University of Waikato
      and its contributors may be used to endorse or promote products derived
      from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Runtime dependencies (not redistributed in this repository)

### BLAS / LAPACK (OpenBLAS recommended)
- Linked at build time; not included in this repository or in the source
  distribution. The prebuilt binary wheels bundle OpenBLAS (see below).
- OpenBLAS is licensed under the BSD 3-clause license.
- A few OpenBLAS builds have a buggy Cholesky (`dpotrf`/`dpotrs`); picoBO's
  import-time self-check detects this and raises rather than returning wrong
  results. Prefer a recent OpenBLAS, or use the prebuilt wheels (BLAS bundled).

### NumPy
- Required Python dependency; licensed under the modified BSD (3-clause) license.

## Bundled in binary wheels

The prebuilt wheels (built with cibuildwheel; see `.github/workflows/wheels.yml`
and `[tool.cibuildwheel]` in `pyproject.toml`) are made self-contained by
auditwheel, which copies the following shared libraries into the wheel's
`picobo.libs/` directory. They are not part of the source code of picoBO.
The wheels also carry this file, `LICENSE`, `external/lbfgsb/License.txt` and
the files in `licenses/` (in the wheel's `.dist-info/licenses/` directory).

### OpenBLAS (from the `scipy-openblas32` package)
- Source: <https://github.com/OpenMathLib/OpenBLAS/>
- License: BSD 3-clause:

```
Copyright (c) 2011-2014, The OpenBLAS Project
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

   1. Redistributions of source code must retain the above copyright
      notice, this list of conditions and the following disclaimer.

   2. Redistributions in binary form must reproduce the above copyright
      notice, this list of conditions and the following disclaimer in
      the documentation and/or other materials provided with the
      distribution.
   3. Neither the name of the OpenBLAS project nor the names of
      its contributors may be used to endorse or promote products
      derived from this software without specific prior written
      permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE
USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### LAPACK (contained in OpenBLAS)
- Source: <https://github.com/OpenMathLib/OpenBLAS/>
- License: modified BSD (BSD-3-Clause-Open-MPI):

```
Copyright (c) 1992-2013 The University of Tennessee and The University
                        of Tennessee Research Foundation.  All rights
                        reserved.
Copyright (c) 2000-2013 The University of California Berkeley. All
                        rights reserved.
Copyright (c) 2006-2013 The University of Colorado Denver.  All rights
                        reserved.

$COPYRIGHT$

Additional copyrights may follow

$HEADER$

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are
met:

- Redistributions of source code must retain the above copyright
  notice, this list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright
  notice, this list of conditions and the following disclaimer listed
  in this license in the documentation and/or other materials
  provided with the distribution.

- Neither the name of the copyright holders nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

The copyright holders provide no reassurances that the source code
provided does not infringe any patent, copyright, or any other
intellectual property rights of third parties.  The copyright holders
disclaim any liability to any recipient for claims brought against
recipient by any third party for infringement of that parties
intellectual property rights.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### The `scipy-openblas32` build of OpenBLAS
- Source: <https://github.com/MacPython/openblas-libs>
- The OpenBLAS library comes from this package. Its own license (BSD 2-clause),
  as distributed with the package:

```
BSD 2-Clause License

Copyright (c) 2021, MacPython
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

The `scipy-openblas32` library depends on the GCC runtime libraries
`libgfortran` and `libquadmath` (license: see the next section).

### GCC runtime libraries
- `libgfortran` (the Fortran runtime used by L-BFGS-B): GNU General Public
  License version 3 or later, with the GCC Runtime Library Exception 3.1.
  Notice from the `libgfortran` sources:

```
Copyright (C) 2002-2017 Free Software Foundation, Inc.

Libgfortran is free software; you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation; either version 3, or (at your option)
any later version.

Libgfortran is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

Under Section 7 of GPL version 3, you are granted additional
permissions described in the GCC Runtime Library Exception, version
3.1, as published by the Free Software Foundation.

You should have received a copy of the GNU General Public License and
a copy of the GCC Runtime Library Exception along with this program;
see the files COPYING3 and COPYING.RUNTIME respectively.  If not, see
<http://www.gnu.org/licenses/>.
```

  The full texts are in `licenses/GPL-3.0.txt` (GCC's `COPYING3`) and
  `licenses/GCC-exception-3.1.txt` (GCC's `COPYING.RUNTIME`).
- `libquadmath` (needed by `libgfortran`): GNU Lesser (Library) General Public
  License, version 2 or later. It is shipped as a separate shared library,
  which can be replaced by another compatible build. Notice from the
  `libquadmath` sources (`quadmath.h`):

```
GCC Quad-Precision Math Library
   Copyright (C) 2010-2019 Free Software Foundation, Inc.
   Written by Francois-Xavier Coudert  <fxcoudert@gcc.gnu.org>

This file is part of the libquadmath library.
Libquadmath is free software; you can redistribute it and/or
modify it under the terms of the GNU Library General Public
License as published by the Free Software Foundation; either
version 2 of the License, or (at your option) any later version.

Libquadmath is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
Library General Public License for more details.

You should have received a copy of the GNU Library General Public
License along with libquadmath; see the file COPYING.LIB.  If
not, write to the Free Software Foundation, Inc., 51 Franklin Street - Fifth Floor,
Boston, MA 02110-1301, USA.
```

  The full text of the license as shipped with GCC (`COPYING.LIB`, version
  2.1) is in `licenses/LGPL-2.1.txt`.
- `libgcc_s` is also used at run time (same license and exception as
  `libgfortran`), but it is not bundled: the manylinux policy takes it from
  the system.
- Files in the wheels: `picobo.libs/libgfortran*.so*` and
  `picobo.libs/libquadmath*.so*` — the copies that come with the build
  toolchain (for picoBO's Fortran L-BFGS-B) and with the `scipy-openblas32`
  build of OpenBLAS.
- Availability (source code): `libgfortran`:
  <https://gcc.gnu.org/git/?p=gcc.git;a=tree;f=libgfortran>; `libquadmath`:
  <https://gcc.gnu.org/git/?p=gcc.git;a=tree;f=libquadmath>; GCC release
  tarballs: <https://gcc.gnu.org/>.
