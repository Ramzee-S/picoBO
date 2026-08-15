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
# Turn OFF for binaries meant to run on other machines (e.g. wheels).
option(NATIVE_ARCH "Optimize for the build machine's CPU (-march=native)" ON)
if(NATIVE_ARCH)
    set(CMAKE_C_FLAGS_RELEASE "-O3 -march=native -DNDEBUG")
else()
    set(CMAKE_C_FLAGS_RELEASE "-O3 -march=x86-64-v3 -DNDEBUG")
endif()
set(CMAKE_C_FLAGS_DEBUG "-g -O0 -fsanitize=address -DDEBUG")

# Find BLAS/LAPACK. Prefer OpenBLAS (the configuration used for all reported
# measurements); fall back to whatever BLAS/LAPACK CMake finds. Passing
# -DBLAS_LIBRARIES=/path/to/libopenblas.so on the command line overrides this.
if(NOT BLAS_LIBRARIES)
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
    src/sobol.c
    src/noise_opt.c
    src/loo.c
    src/utils.c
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

# Main shared library
add_library(picobo SHARED ${PICOBO_SOURCES})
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

# Also build static library
add_library(picobo_static STATIC ${PICOBO_SOURCES})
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

# Tests
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_gp.c")
    add_executable(test_gp tests/test_gp.c)
    target_link_libraries(test_gp picobo_static)

    add_executable(test_kernel tests/test_kernel.c)
    target_link_libraries(test_kernel picobo_static)
endif()

# Benchmarks
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/bench_gp.c")
    add_executable(bench_gp bench/bench_gp.c)
    target_link_libraries(bench_gp picobo_static)
endif()

# Copy shared lib into the source package dir for editable/dev use only.
# Skipped for wheel builds (scikit-build-core), where the install() rule above
# places the library into the wheel instead.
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
