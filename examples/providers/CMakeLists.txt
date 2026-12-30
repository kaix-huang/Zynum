# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
cmake_minimum_required(VERSION 3.22)
project(PortableSolve LANGUAGES C)

set(SOLVE_PROVIDER zynum-shared CACHE STRING "LP64 provider for this application")
set_property(CACHE SOLVE_PROVIDER PROPERTY STRINGS zynum-shared zynum-static openblas mkl)
if(DEFINED BLA_SIZEOF_INTEGER AND NOT "${BLA_SIZEOF_INTEGER}" MATCHES "^(4|ANY|)$")
    message(FATAL_ERROR "PortableSolve requires LP64 integers (BLA_SIZEOF_INTEGER=4)")
endif()

# One application-owned dependency. Nothing overrides CMake's BLAS or LAPACK targets.
add_library(numerics INTERFACE)
if(SOLVE_PROVIDER MATCHES "^zynum-(shared|static)$")
    set(kind "${CMAKE_MATCH_1}")
    find_package(ZynumStandard CONFIG REQUIRED COMPONENTS ${kind})
    target_link_libraries(numerics INTERFACE ZynumStandard::${kind})
elseif(SOLVE_PROVIDER STREQUAL "openblas")
    # Some installations have no CMake or pkg-config files. Keep both headers
    # and the library in the selected prefix, including after a reconfigure.
    if(NOT IS_ABSOLUTE "${OpenBLAS_ROOT}")
        message(FATAL_ERROR "Set OpenBLAS_ROOT to the absolute path of the LP64 installation")
    endif()
    find_path(blas_headers cblas.h PATHS "${OpenBLAS_ROOT}"
        PATH_SUFFIXES include/openblas include NO_DEFAULT_PATH NO_CACHE REQUIRED)
    if(NOT EXISTS "${blas_headers}/lapacke.h")
        message(FATAL_ERROR "Select an OpenBLAS build with LAPACKE in ${blas_headers}")
    endif()
    find_library(blas_library openblas PATHS "${OpenBLAS_ROOT}"
        PATH_SUFFIXES lib lib64 NO_DEFAULT_PATH NO_CACHE REQUIRED)
    target_include_directories(numerics INTERFACE "${blas_headers}")
    target_link_libraries(numerics INTERFACE "${blas_library}")
    target_compile_definitions(numerics INTERFACE SOLVE_OPENBLAS)
elseif(SOLVE_PROVIDER STREQUAL "mkl")
    if(DEFINED MKL_INTERFACE AND NOT MKL_INTERFACE STREQUAL "lp64")
        message(FATAL_ERROR "Select MKL_INTERFACE=lp64")
    endif()
    set(MKL_INTERFACE lp64)
    set(MKL_THREADING sequential)
    find_package(MKL CONFIG REQUIRED)
    target_link_libraries(numerics INTERFACE MKL::MKL)
    target_compile_definitions(numerics INTERFACE SOLVE_MKL)
else()
    message(FATAL_ERROR "Unknown SOLVE_PROVIDER: ${SOLVE_PROVIDER}")
endif()

add_executable(solve solve.c)
set_target_properties(solve PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
target_link_libraries(solve PRIVATE numerics)
enable_testing()
add_test(NAME pivot_and_residual COMMAND solve)
