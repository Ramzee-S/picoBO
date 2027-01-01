cmake_minimum_required(VERSION 3.16)
project(picobo C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Keep the directory of the BLAS/LAPACK we linked against on the install RPATH,
# so the installed/wheeled library finds the *same* BLAS at runtime rather than
# a different one from the system cache (some OpenBLAS builds have a buggy
# Cholesky). cibuildwheel's auditwheel step additionally vendors the BLAS into
# redistributable wheels.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)

# Release flags
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
# NATIVE_ARCH=ON tunes for the build machine (fastest, non-portable binary).
# Turn OFF for binaries meant to run on other machines (e.g. wheels): on x86 the
# portable target is x86-64-v3, which requires an AVX2-capable CPU (Intel
# Haswell / AMD Excavator, ~2013+). This is the x86 wheels' CPU floor. On other
# architectures (e.g. aarch64) there is no x86-64-v3 equivalent to name, so the
# portable build falls back to the compiler's generic baseline. (picoBO's own
# SIMD is not runtime-dispatched; only the vendored OpenBLAS is DYNAMIC_ARCH.)
option(NATIVE_ARCH "Optimize for the build machine's CPU (-march=native)" ON)
if(NATIVE_ARCH)
    set(CMAKE_C_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
else()
    # Portable target: x86-64-v3 on x86, generic baseline elsewhere. gcc rejects
    # -march=x86-64-v3 on non-x86 archs (e.g. aarch64), so only pass it on x86.
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        set(CMAKE_C_FLAGS_RELEASE "-O3 -march=x86-64-v3 -DNDEBUG")
    else()
        set(CMAKE_C_FLAGS_RELEASE "-O3 -DNDEBUG")
    endif()
endif()
set(CMAKE_C_FLAGS_DEBUG "-g -O0 -fsanitize=address -DDEBUG")

# ── BLAS/LAPACK selection ────────────────────────────────────────────────────
# Priority:
#   1. Explicit -DBLAS_LIBRARIES=...  (power users / install.sh / CI pin their
#      own known-good OpenBLAS; this always wins).
#   2. The scipy-openblas32 pip package, if importable and PICOBO_USE_SCIPY_OPENBLAS
#      is ON (default). It is a recent, DYNAMIC_ARCH, known-good OpenBLAS
#      maintained by the SciPy project, so bare `pip install .` is correct on any
#      distro regardless of the (possibly buggy) system OpenBLAS. Its symbols are
#      prefixed 'scipy_', which we remap below with -D defines (no C changes).
#   3. find_package(BLAS/LAPACK) system fallback.
option(PICOBO_USE_SCIPY_OPENBLAS
    "Prefer the scipy-openblas32 pip package as the BLAS when no explicit BLAS_LIBRARIES is given" ON)

set(PICOBO_BLAS_SYMBOL_PREFIX "")          # non-empty => remap raw BLAS symbols
set(PICOBO_SCIPY_OPENBLAS_LIBDIR "")       # non-empty => RPATH to sibling package

if(NOT BLAS_LIBRARIES AND PICOBO_USE_SCIPY_OPENBLAS)
    # Resolve the interpreter of the build environment (scikit-build-core sets
    # Python_EXECUTABLE; otherwise locate one).
    if(DEFINED Python_EXECUTABLE)
        set(_picobo_py "${Python_EXECUTABLE}")
    elseif(DEFINED PYTHON_EXECUTABLE)
        set(_picobo_py "${PYTHON_EXECUTABLE}")
    else()
        find_package(Python3 COMPONENTS Interpreter QUIET)
        set(_picobo_py "${Python3_EXECUTABLE}")
    endif()
    if(_picobo_py)
        execute_process(
            COMMAND "${_picobo_py}" -c
                "import scipy_openblas32 as s, glob, os; \
                 c=sorted(glob.glob(os.path.join(s.get_lib_dir(),'libscipy_openblas.*'))); \
                 print(c[0] if c else '')"
            OUTPUT_VARIABLE _scipy_blas_lib
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _scipy_blas_rc
            ERROR_QUIET)
        if(_scipy_blas_rc EQUAL 0 AND _scipy_blas_lib AND EXISTS "${_scipy_blas_lib}")
            set(BLAS_LIBRARIES "${_scipy_blas_lib}")
            set(LAPACK_LIBRARIES "${_scipy_blas_lib}")
            set(PICOBO_BLAS_SYMBOL_PREFIX "scipy_")
            get_filename_component(PICOBO_SCIPY_OPENBLAS_LIBDIR "${_scipy_blas_lib}" DIRECTORY)
            message(STATUS "Using scipy-openblas32 (known-good, DYNAMIC_ARCH): ${BLAS_LIBRARIES}")
        endif()
    endif()
endif()

# Fall back to a system BLAS/LAPACK if neither an explicit pin nor scipy-openblas
# supplied one. Prefer OpenBLAS (the configuration used for all reported
# measurements); accept any BLAS/LAPACK otherwise.
if(NOT BLAS_LIBRARIES)
    set(PICOBO_BLAS_UNPINNED ON)   # auto-detected system BLAS (unknown quality)
    set(BLA_VENDOR OpenBLAS)
    find_package(BLAS QUIET)
    if(BLAS_FOUND)
        find_package(LAPACK QUIET)
    endif()
    if(NOT BLAS_FOUND OR NOT LAPACK_FOUND)
        unset(BLA_VENDOR)
        find_package(BLAS REQUIRED)
        find_package(LAPACK REQUIRED)
    endif()
endif()

# Remap picoBO's raw Fortran BLAS symbols (dpotrf_, dgemm_, ...) onto the
# prefixed names when linking a symbol-prefixed BLAS (scipy-openblas32 exports
# scipy_dpotrf_ etc.). Done purely with -D defines so no C source changes.
set(PICOBO_BLAS_DEFINES "")
if(PICOBO_BLAS_SYMBOL_PREFIX)
    # Full set of external BLAS/LAPACK symbols picoBO's C references (verified
    # against the compiled library's undefined symbols). The Fortran L-BFGS-B's
    # subset (daxpy/dcopy/ddot/dscal) is handled separately by blas_shim.c.
    foreach(sym daxpy dcopy ddot dgemm dgemv dnrm2 dpotrf dpotri dpotrs dscal dsyrk dtrsm dtrsv)
        list(APPEND PICOBO_BLAS_DEFINES "${sym}_=${PICOBO_BLAS_SYMBOL_PREFIX}${sym}_")
    endforeach()
endif()

# A few OpenBLAS builds (notably Ubuntu's system 0.3.20) have a buggy Cholesky
# that silently returns wrong factors. When we fell back to an auto-detected
# system BLAS (no explicit pin and scipy-openblas32 unavailable), warn at
# configure time and point at the fix -- otherwise the only signal a user gets
# is the import-time self-check raising after install.
if(PICOBO_BLAS_UNPINNED)
    message(WARNING
        "picoBO is linking an auto-detected system BLAS:\n"
        "    ${BLAS_LIBRARIES}\n"
        "Some OpenBLAS builds (e.g. Ubuntu system 0.3.20) have a buggy Cholesky "
        "and will fail picoBO's import-time numerics self-check. To use a "
        "known-good OpenBLAS automatically, install the scipy-openblas32 package "
        "before building (it is a build dependency, so a normal `pip install` "
        "does this for you). Otherwise pin one explicitly:\n"
        "    pip install --force-reinstall --no-cache-dir picobo \\\n"
        "        --config-settings=cmake.define.BLAS_LIBRARIES=/path/to/libopenblas.so \\\n"
        "        --config-settings=cmake.define.LAPACK_LIBRARIES=/path/to/libopenblas.so\n"
        "or use a conda-forge OpenBLAS. Prebuilt wheels bundle a good one.")
endif()

# Check for Fortran (for L-BFGS-B)
include(CheckLanguage)
check_language(Fortran)

# Source files
set(PICOBO_SOURCES
    src/gp_core.c
    src/kernels.c
    src/kernels_grad.c
    src/cholesky.c
    src/likelihood.c
    src/pseudo_lik.c
    src/hyperopt.c
    src/predict.c
    src/acquisition.c
    src/acq_opt.c
    src/acq_cache.c
    src/acq_grad_batch.c
    src/sobol.c
    src/noise_opt.c
    src/loo.c
    src/utils.c
    src/threads.c
)

# L-BFGS-B: use Fortran if available, else C fallback
if(CMAKE_Fortran_COMPILER AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/lbfgsb/lbfgsb.f")
    enable_language(Fortran)
    add_library(lbfgsb STATIC
        external/lbfgsb/lbfgsb.f
        external/lbfgsb/linpack.f
        external/lbfgsb/timer.f
    )
    set(LBFGSB_LIB lbfgsb)
    message(STATUS "Using Fortran L-BFGS-B")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/external/lbfgsb/lbfgsb_c.c")
    add_library(lbfgsb STATIC external/lbfgsb/lbfgsb_c.c)
    target_include_directories(lbfgsb PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/external/lbfgsb)
    set(LBFGSB_LIB lbfgsb)
    message(STATUS "Using C L-BFGS-B fallback")
else()
    message(FATAL_ERROR "No L-BFGS-B implementation found in external/lbfgsb/")
endif()

# When linking a symbol-prefixed BLAS (scipy-openblas32), the vendored Fortran
# L-BFGS-B still needs the four BLAS-1 routines under their plain names. Build a
# tiny shim that provides them (forwarding to the prefixed symbols), compiled
# WITHOUT the -D remap so the plain names stay plain. Its objects are folded
# into both libraries below.
set(PICOBO_SHIM_OBJECTS "")
if(PICOBO_BLAS_SYMBOL_PREFIX STREQUAL "scipy_")
    add_library(picobo_blas_shim OBJECT src/blas_shim.c)
    target_compile_definitions(picobo_blas_shim PRIVATE PICOBO_BLAS_SHIM_SCIPY)
    set_property(TARGET picobo_blas_shim PROPERTY POSITION_INDEPENDENT_CODE ON)
    set(PICOBO_SHIM_OBJECTS $<TARGET_OBJECTS:picobo_blas_shim>)
endif()

# Main shared library
add_library(picobo SHARED ${PICOBO_SOURCES} ${PICOBO_SHIM_OBJECTS})
target_include_directories(picobo
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(picobo
    ${LBFGSB_LIB}
    ${LAPACK_LIBRARIES}
    ${BLAS_LIBRARIES}
    m
)
if(PICOBO_BLAS_DEFINES)
    target_compile_definitions(picobo PRIVATE ${PICOBO_BLAS_DEFINES})
endif()
# When linking the scipy-openblas32 pip package, the runtime library lives in the
# sibling package (site-packages/scipy_openblas32/lib). Add an $ORIGIN-relative
# RPATH so the installed picobo/libpicobo.so finds it (scipy-openblas32 is a
# runtime dependency for source installs; redistributable wheels instead vendor
# the library via auditwheel/delocate, which rewrites this RPATH).
if(PICOBO_SCIPY_OPENBLAS_LIBDIR)
    set_target_properties(picobo PROPERTIES
        INSTALL_RPATH "$ORIGIN/../scipy_openblas32/lib")
endif()

# Also build static library
add_library(picobo_static STATIC ${PICOBO_SOURCES} ${PICOBO_SHIM_OBJECTS})
target_include_directories(picobo_static
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(picobo_static
    ${LBFGSB_LIB}
    ${LAPACK_LIBRARIES}
    ${BLAS_LIBRARIES}
    m
)
if(PICOBO_BLAS_DEFINES)
    target_compile_definitions(picobo_static PRIVATE ${PICOBO_BLAS_DEFINES})
endif()

# Install
if(DEFINED SKBUILD)
    # Building a wheel: place the shared library INSIDE the Python package so
    # it ships in the wheel next to the bindings (picobo/libpicobo.so).
    install(TARGETS picobo
        LIBRARY DESTINATION picobo
        RUNTIME DESTINATION picobo)   # RUNTIME covers the .dll on Windows
else()
    # System install.
    install(TARGETS picobo LIBRARY DESTINATION lib)
    install(FILES include/picobo.h DESTINATION include)
endif()

# Native C tests (direct C-ABI, no Python). Built for development and CI only
# (skipped in wheel builds — scikit-build-core defines SKBUILD — since a wheel
# ships no test binaries). Registered with CTest so `ctest` runs them and the
# ASan/UBSan CI job can execute them under the sanitizers. They link the SHARED
# picobo target (not picobo_static): the shared library resolves BLAS
# internally and exports the internal kernel symbols that test_kernel
# exercises, avoiding a static link-order problem between the bundled L-BFGS-B
# and a symbol-prefixed BLAS.
if(NOT DEFINED SKBUILD AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gp.c")
    enable_testing()

    add_executable(test_gp tests/test_gp.c)
    target_link_libraries(test_gp picobo m)
    add_test(NAME test_gp COMMAND test_gp)

    # test_kernel reaches internal kernel routines, so it needs the private
    # src/ include path for picobo_internal.h.
    add_executable(test_kernel tests/test_kernel.c)
    target_include_directories(test_kernel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_kernel picobo m)
    add_test(NAME test_kernel COMMAND test_kernel)
endif()

# Copy the freshly built shared lib into the source package dir so an in-tree
# `PYTHONPATH=python` dev checkout picks it up. Skipped for wheel builds
# (scikit-build-core defines SKBUILD), where the install() rule above places the
# library into the wheel instead.
# NOTE: this runs for ANY build config, so building picobo from a separate build
# tree (e.g. a Debug/sanitizer build) OVERWRITES the release .so here. After such
# a build, relink release:  cmake --build build --target picobo --clean-first
if(NOT DEFINED SKBUILD)
    add_custom_command(TARGET picobo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy
            $<TARGET_FILE:picobo>
            ${CMAKE_CURRENT_SOURCE_DIR}/python/picobo/
        COMMENT "Copying libpicobo to python package"
    )
endif()

message(STATUS "BLAS: ${BLAS_LIBRARIES}")
message(STATUS "LAPACK: ${LAPACK_LIBRARIES}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
