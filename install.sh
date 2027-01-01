#!/bin/bash
# install.sh — Build the C library and install the Python package.
#
# Usage:
#   ./install.sh              # build + install (pip install -e .)
#   ./install.sh --build-only # just compile the C library
#   ./install.sh --test       # build, install, run tests
#
# Requirements:
#   - CMake >= 3.16
#   - C compiler (gcc/clang)
#   - BLAS + LAPACK (openblas recommended)
#   - Python >= 3.8 with numpy
#   - gfortran (for the bundled Fortran L-BFGS-B)

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
PYTHON="${PYTHON:-python3}"

# ── Colors ──
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
ok()   { echo -e "${GREEN}[OK]${NC} $1"; }
warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
fail() { echo -e "${RED}[FAIL]${NC} $1"; exit 1; }

# ── Check dependencies ──
echo "=== picoBO Installer ==="
echo ""
echo "Checking dependencies..."

command -v cmake >/dev/null 2>&1 || fail "cmake not found. Install with: sudo apt install cmake"
command -v gcc   >/dev/null 2>&1 || fail "gcc not found. Install with: sudo apt install build-essential"
command -v $PYTHON >/dev/null 2>&1 || fail "$PYTHON not found"

# Check BLAS.
#
# A few OpenBLAS builds have a buggy Cholesky. We prefer a recent OpenBLAS from
# the active Python environment (conda, or the one bundled with NumPy/SciPy) and
# pin CMake to it; the .so's RUNPATH then makes that BLAS stick at runtime.
# Either way, the `import picobo` self-check flags a bad BLAS if one is linked.
BLAS_ARG=""
GOOD_BLAS=""
for cand in \
    "${CONDA_PREFIX}/lib/libopenblas.so" \
    "${CONDA_PREFIX}/lib/libopenblas.so.0" \
    ~/miniforge3/lib/libopenblas.so.0 ; do
    if [ -n "$cand" ] && [ -e "$cand" ]; then
        GOOD_BLAS="$cand"
        break
    fi
done
# Fall back to the OpenBLAS bundled with NumPy/SciPy wheels (known good).
if [ -z "$GOOD_BLAS" ]; then
    GOOD_BLAS="$($PYTHON - <<'PY' 2>/dev/null
import glob, os, sysconfig, ctypes
pats = []
for base in {sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}:
    pats += glob.glob(os.path.join(base, "*openblas*", "lib*openblas*.so*"))
    pats += glob.glob(os.path.join(base, "*.libs", "lib*openblas*.so*"))

def usable(p):
    b = os.path.basename(p).lower()
    # Skip ILP64 builds (NumPy/SciPy >= 2.x bundle libscipy_openblas64_*):
    # they export 64_-suffixed symbols (dgemm_64_), so linking them for the
    # LP64 name picoBO calls yields "undefined symbol: dgemm_" at import.
    if "64_" in b or "ilp64" in b:
        return False
    # Verify the candidate actually exports the LP64 Fortran symbol; this also
    # rejects an unloadable / ABI-incompatible library up front.
    try:
        return hasattr(ctypes.CDLL(p), "dgemm_")
    except OSError:
        return False

cands = [p for p in pats if usable(p)]
print(cands[0] if cands else "")
PY
)"
fi
if [ -n "$GOOD_BLAS" ] && [ -e "$GOOD_BLAS" ]; then
    BLAS_ARG="-DBLAS_LIBRARIES=$GOOD_BLAS -DLAPACK_LIBRARIES=$GOOD_BLAS"
    ok "Using OpenBLAS: $GOOD_BLAS"
else
    warn "No LP64 OpenBLAS exporting 'dgemm_' found; letting CMake locate one."
    warn "Modern NumPy/SciPy wheels bundle only ILP64 ('dgemm_64_') or symbol-"
    warn "prefixed ('scipy_dgemm_') OpenBLAS, which picoBO cannot link against."
    warn "If import fails with 'undefined symbol: dgemm_' or a bad-BLAS error,"
    warn "install a real LP64 OpenBLAS, e.g.:"
    warn "  conda install -c conda-forge openblas    # or:  apt install libopenblas-dev"
    warn "The import-time self-check will flag a linked-but-broken BLAS."
fi

ok "cmake $(cmake --version | head -1 | awk '{print $3}')"
ok "gcc $(gcc -dumpversion)"
ok "$PYTHON $($PYTHON --version 2>&1 | awk '{print $2}')"

# Check Fortran (optional)
if command -v gfortran >/dev/null 2>&1; then
    ok "gfortran $(gfortran -dumpversion) (Fortran L-BFGS-B)"
else
    fail "gfortran not found (required for the bundled L-BFGS-B). Install with: sudo apt install gfortran"
fi

# Check numpy
$PYTHON -c "import numpy; print(f'numpy {numpy.__version__}')" 2>/dev/null && ok "numpy" || fail "numpy not installed: pip install numpy"

echo ""

# Turn the detected good BLAS into a CMake define for pip (scikit-build-core).
PIP_BLAS=""
if [ -n "$GOOD_BLAS" ]; then
    PIP_BLAS="--config-settings=cmake.define.BLAS_LIBRARIES=$GOOD_BLAS \
              --config-settings=cmake.define.LAPACK_LIBRARIES=$GOOD_BLAS"
fi

# ── Architecture: pyproject pins NATIVE_ARCH=OFF, whose portable x86 target is
#    -march=x86-64-v3. gcc rejects that on non-x86 CPUs (e.g. aarch64/Jetson), so
#    on those we tune for the local machine with NATIVE_ARCH=ON. A source install
#    builds for the machine it runs on anyway, so native tuning is the right call.
ARCH="$(uname -m)"
NATIVE_ARG=""
PIP_NATIVE=""
case "$ARCH" in
    x86_64|amd64) ;;  # portable x86-64-v3 target is fine
    *)
        NATIVE_ARG="-DNATIVE_ARCH=ON"
        PIP_NATIVE="--config-settings=cmake.define.NATIVE_ARCH=ON"
        ok "Non-x86 arch ($ARCH): building with NATIVE_ARCH=ON (-march=native)"
        ;;
esac

# ── Build-only: compile the C library in-tree for development via PYTHONPATH ──
if [ "$1" = "--build-only" ]; then
    echo "=== Building C library (dev) ==="
    # A failed configure/build must fail this script: an older .so left in
    # python/picobo/ would otherwise be tested silently (pipefail keeps the
    # cmake exit status through the output filters).
    set -o pipefail
    mkdir -p "$BUILD_DIR"; cd "$BUILD_DIR"
    cmake "$SCRIPT_DIR" -DCMAKE_BUILD_TYPE=Release $BLAS_ARG $NATIVE_ARG 2>&1 \
        | { grep -E "^--|BLAS|LAPACK|Build type|L-BFGS|Error|error" || true; } \
        || fail "CMake configure failed (see output above)"
    BUILD_LOG="$BUILD_DIR/last_build.log"
    if ! cmake --build . -j"$(nproc)" > "$BUILD_LOG" 2>&1; then
        tail -40 "$BUILD_LOG"
        fail "libpicobo build failed (full log: $BUILD_LOG)"
    fi
    tail -5 "$BUILD_LOG"
    cd "$SCRIPT_DIR"
    if [ -f python/picobo/libpicobo.so ] || [ -f python/picobo/libpicobo.dylib ]; then
        ok "Built. Use it with:  export PYTHONPATH=\"$SCRIPT_DIR/python:\$PYTHONPATH\""
    else
        fail "libpicobo build failed"
    fi
    exit 0
fi

# ── Install: scikit-build-core compiles the C library during pip install ──
echo "=== Building & installing picoBO ==="
# pipefail: a failing pip install must not be masked by the `tail` filter.
set -o pipefail
$PYTHON -m pip install "$SCRIPT_DIR" $PIP_BLAS $PIP_NATIVE 2>&1 | tail -4 \
    || fail "pip install failed"
ok "picobo installed"

# Verify import + numerics self-check (fails loudly on a broken BLAS)
$PYTHON -c "
import picobo, numpy as np
picobo.verify_numerics()
gp = picobo.GP(n_dim=2, kernel='matern52', noise=1e-6)
X = np.random.rand(20, 2); y = np.sum((X - 0.5)**2, axis=1)
gp.fit(X, y, n_restarts=1); gp.predict(X[:3])
print(f'  picobo v{picobo.__version__}: import + self-check + fit/predict OK')
"
ok "Import and numerics self-check passed"

[ "$1" != "--test" ] && { echo ""; ok "Done. Run tests with: pytest tests/"; exit 0; }

# ── Run tests ──
echo ""
echo "=== Running tests ==="
$PYTHON -m pip install -q pytest scipy scikit-learn 2>&1 | tail -1
$PYTHON -m pytest tests/ -q 2>&1 | tail -20
echo ""
ok "All done."
