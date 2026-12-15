# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

cmake_minimum_required(VERSION 3.22)
project(ZynumCPUPeerConsumer LANGUAGES C)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "The optional CPU peer fixtures target Linux.")
endif()

set(ZYNUM_PEER_GROUPS "dense;poisson;spectral" CACHE STRING
    "Semicolon-separated fixture groups to build")
set(ZYNUM_PEER_OPENBLAS_ROOT "" CACHE PATH "Optional prefix of the LP64 OpenBLAS installation")
set(ZYNUM_PEER_FFTW_ROOT "" CACHE PATH "Optional prefix of the double-precision FFTW installation")

set(_groups ${ZYNUM_PEER_GROUPS})
if(NOT _groups)
    message(FATAL_ERROR "Set ZYNUM_PEER_GROUPS to dense, poisson, spectral, spectral-native, fourier, or a semicolon-separated subset.")
endif()
foreach(_group IN LISTS _groups)
    if(NOT _group MATCHES "^(dense|poisson|spectral|spectral-native|fourier)$")
        message(FATAL_ERROR "Unknown peer group '${_group}'. Use dense, poisson, spectral, spectral-native, or fourier.")
    endif()
endforeach()

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

find_package(ZynumCPU CONFIG REQUIRED COMPONENTS shared)
include(CheckCSourceCompiles)
include(CheckCSourceRuns)
include(CMakePushCheckState)

function(find_peer_library name root_option header)
    # Pin a shared library so the paired runner can identify its loader binding.
    set(CMAKE_FIND_LIBRARY_SUFFIXES "${CMAKE_SHARED_LIBRARY_SUFFIX}")
    set(_root "${${root_option}}")
    if(NOT _root STREQUAL "")
        find_library(_library NAMES "${name}" PATHS "${_root}"
            PATH_SUFFIXES lib lib64 "lib/${CMAKE_LIBRARY_ARCHITECTURE}"
            NO_DEFAULT_PATH NO_CACHE)
        find_path(_include NAMES "${header}" PATHS "${_root}"
            PATH_SUFFIXES include "include/${name}"
            "include/${CMAKE_LIBRARY_ARCHITECTURE}/${name}"
            NO_DEFAULT_PATH NO_CACHE)
    else()
        find_library(_library NAMES "${name}" NO_CACHE)
        find_path(_include NAMES "${header}" PATH_SUFFIXES "${name}"
            "${name}-pthread" "${name}-openmp" NO_CACHE)
    endif()
    if(NOT _library OR NOT _include)
        message(FATAL_ERROR
            "The selected groups need lib${name}.so and ${header}. Set ${root_option} to a prefix containing both.")
    endif()
    file(REAL_PATH "${_library}" _library)
    add_library(peer::${name} SHARED IMPORTED)
    set_target_properties(peer::${name} PROPERTIES
        IMPORTED_LOCATION "${_library}"
        INTERFACE_INCLUDE_DIRECTORIES "${_include}")
    message(STATUS "Selected ${name} peer ${_library}")
endfunction()

if("dense" IN_LIST _groups OR "spectral" IN_LIST _groups OR "spectral-native" IN_LIST _groups)
    find_peer_library(openblas ZYNUM_PEER_OPENBLAS_ROOT cblas.h)
    if(CMAKE_CROSSCOMPILING AND NOT CMAKE_CROSSCOMPILING_EMULATOR)
        message(FATAL_ERROR "The LP64 OpenBLAS ABI probe needs a native Linux compiler or CMAKE_CROSSCOMPILING_EMULATOR.")
    endif()

    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_LIBRARIES peer::openblas ${CMAKE_DL_LIBS})
    if("dense" IN_LIST _groups)
        get_target_property(_openblas_include peer::openblas INTERFACE_INCLUDE_DIRECTORIES)
        if(NOT EXISTS "${_openblas_include}/lapacke.h")
            message(FATAL_ERROR
                "The dense group needs lapacke.h beside cblas.h and LAPACKE symbols from the same OpenBLAS shared library. Set ZYNUM_PEER_OPENBLAS_ROOT to such an LP64 installation.")
        endif()
        list(APPEND CMAKE_REQUIRED_DEFINITIONS -DPROBE_DENSE)
    endif()
    if("spectral" IN_LIST _groups OR "spectral-native" IN_LIST _groups)
        list(APPEND CMAKE_REQUIRED_DEFINITIONS -DPROBE_SPECTRAL)
    endif()
    unset(ZYNUM_PEER_OPENBLAS_USABLE CACHE)
    check_c_source_runs([=[
        #define _GNU_SOURCE
        #include <cblas.h>
        #include <dlfcn.h>
        #include <string.h>
        _Static_assert(sizeof(blasint) == 4, "OpenBLAS CBLAS must use LP64");
        #ifdef PROBE_DENSE
        #include <lapacke.h>
        _Static_assert(sizeof(lapack_int) == 4, "OpenBLAS LAPACKE must use LP64");
        #endif

        int main(void) {
            const char *config = openblas_get_config();
            if (!config || strstr(config, "USE64BITINT")) return 1;
            Dl_info library;
            if (!dladdr(dlsym(RTLD_DEFAULT, "openblas_get_config"), &library)) return 1;
            const char *symbols[] = {
            #ifdef PROBE_DENSE
                "cblas_dgemm", "cblas_zgemm", "LAPACKE_dsygvd_work", "LAPACKE_zhegvd_work",
            #endif
            #ifdef PROBE_SPECTRAL
                "cblas_daxpy", "cblas_dcopy", "cblas_ddot", "cblas_dscal",
            #endif
            };
            for (unsigned i = 0; i < sizeof symbols / sizeof *symbols; ++i) {
                Dl_info provider;
                if (!dladdr(dlsym(RTLD_DEFAULT, symbols[i]), &provider) ||
                    provider.dli_fbase != library.dli_fbase) return 1;
            }
            return 0;
        }
    ]=] ZYNUM_PEER_OPENBLAS_USABLE)
    cmake_pop_check_state()
    if(NOT ZYNUM_PEER_OPENBLAS_USABLE)
        message(FATAL_ERROR
            "The selected OpenBLAS must load with LP64 headers and provide all requested CBLAS/LAPACKE symbols from one shared library. See CMakeFiles/CMakeConfigureLog.yaml (or CMakeError.log on older CMake), or set ZYNUM_PEER_OPENBLAS_ROOT to a matching installation.")
    endif()
endif()

if("poisson" IN_LIST _groups OR "fourier" IN_LIST _groups)
    find_peer_library(fftw3 ZYNUM_PEER_FFTW_ROOT fftw3.h)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_LIBRARIES peer::fftw3 m)
    unset(ZYNUM_PEER_FFTW_USABLE CACHE)
    check_c_source_compiles([=[
        #include <fftw3.h>
        int main(void) {
            double input[2] = {0};
            fftw_complex output[2];
            fftw_plan plan = fftw_plan_dft_r2c_3d(1, 1, 2, input, output, FFTW_ESTIMATE);
            if (plan) fftw_destroy_plan(plan);
            return 0;
        }
    ]=] ZYNUM_PEER_FFTW_USABLE)
    cmake_pop_check_state()
    if(NOT ZYNUM_PEER_FFTW_USABLE)
        message(FATAL_ERROR "The poisson and fourier groups need a working double-precision FFTW shared library. Set ZYNUM_PEER_FFTW_ROOT to a matching installation.")
    endif()
endif()

function(add_peer group library)
    set(_target "zynum-${group}-peer")
    set(_sources "")
    foreach(_name IN LISTS ARGN)
        list(APPEND _sources "../reference/${_name}")
    endforeach()
    add_executable(${_target} ${_sources})
    target_link_libraries(${_target} PRIVATE ZynumCPU::shared peer::${library} m)
    target_compile_options(${_target} PRIVATE
        "$<$<C_COMPILER_ID:GNU,Clang>:-fno-fast-math;-ffp-contract=off;-frounding-math>")
endfunction()

if("dense" IN_LIST _groups)
    add_peer(dense openblas measure.c dense.c eigen.c)
    target_compile_definitions(zynum-dense-peer PRIVATE ZYNUM_REFERENCE_MEASURE ZYNUM_REFERENCE_OPENBLAS)
endif()
if("poisson" IN_LIST _groups)
    add_peer(poisson fftw3 poisson_peer.c)
endif()
if("spectral" IN_LIST _groups)
    add_peer(spectral openblas spectral_peer.c)
endif()
if("spectral-native" IN_LIST _groups)
    add_peer(spectral-native openblas spectral_peer.c)
    target_compile_definitions(zynum-spectral-native-peer PRIVATE ZYNUM_PEER_SPECTRAL_NATIVE)
endif()
if("fourier" IN_LIST _groups)
    add_peer(fourier fftw3 poisson_peer.c)
    target_compile_definitions(zynum-fourier-peer PRIVATE ZYNUM_PEER_FOURIER)
endif()
