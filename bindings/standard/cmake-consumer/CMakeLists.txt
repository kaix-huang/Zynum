# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
cmake_minimum_required(VERSION 3.22)
project(ZynumStandardConsumer LANGUAGES C CXX)
enable_testing()

# Exercise the same named mapping in the application and in the nested
# C/C++ link checks below. Honor an explicit policy or mapping from the user.
if(POLICY CMP0200 AND "RelWithDebInfo" IN_LIST CMAKE_CONFIGURATION_TYPES
   AND NOT DEFINED CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO)
    cmake_policy(GET CMP0200 import_policy)
    if(NOT import_policy STREQUAL "OLD")
        cmake_policy(SET CMP0200 NEW)
        set(CMAKE_MAP_IMPORTED_CONFIG_RELWITHDEBINFO Release)
    endif()
endif()

# Cross toolchains may set a compiler target without changing the host
# processor. Reject conflicting language targets before exposing a library.
function(check_incompatible_target)
    set(CMAKE_OSX_ARCHITECTURES "")
    set(CMAKE_C_COMPILER_TARGET x86_64-unknown-linux-gnu)
    set(CMAKE_CXX_COMPILER_TARGET aarch64-unknown-linux-gnu)
    find_package(ZynumStandard CONFIG QUIET COMPONENTS shared)
    if(ZynumStandard_FOUND OR TARGET ZynumStandard::shared OR TARGET ZynumStandard::static OR
       NOT ZynumStandard_NOT_FOUND_MESSAGE MATCHES "target ABI")
        message(FATAL_ERROR "Accepted an SDK for incompatible compiler targets")
    endif()
endfunction()
check_incompatible_target()
find_package(ZynumStandard 0.0.1 CONFIG REQUIRED COMPONENTS static shared)
# An existing name alone does not prove the target's origin or contract.
foreach(key IN ITEMS ZYNUM_STANDARD_ABI ZYNUM_BLAS_ABI ZYNUM_LAPACKE_ABI ZYNUM_FFTW_ABI
                     ZYNUM_SPARSE_ABI ZYNUM_SPARSE_INTEGER_BITS ZYNUM_SPARSE_PROFILE
                     ZYNUM_STANDARD_THREAD_LIMIT ZYNUM_EXECUTION_OWNER ZYNUM_STANDARD_LINKAGE)
    get_target_property(value ZynumStandard::shared INTERFACE_${key})
    get_target_property(keys ZynumStandard::shared COMPATIBLE_INTERFACE_STRING)
    if(NOT key IN_LIST keys OR NOT value)
        message(FATAL_ERROR "Missing ABI constraint ${key}")
    endif()
    set_property(TARGET ZynumStandard::shared PROPERTY INTERFACE_${key} incompatible)
    find_package(ZynumStandard QUIET CONFIG COMPONENTS shared)
    if(ZynumStandard_FOUND OR NOT ZynumStandard_NOT_FOUND_MESSAGE MATCHES "INTERFACE_${key}")
        message(FATAL_ERROR "Did not reject incompatible ${key}")
    endif()
    set_property(TARGET ZynumStandard::shared PROPERTY INTERFACE_${key} "${value}")
endforeach()
find_package(ZynumStandard CONFIG REQUIRED COMPONENTS static shared)

# Include-only consumers can compile references but cannot resolve them.
# Probe the same declaration against real and missing libraries. Check that
# a toolchain's archive-only default is restored after each executable link.
function(check_sparse_capability)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    add_library(headers_only INTERFACE IMPORTED)
    get_target_property(paths ZynumStandard::shared INTERFACE_INCLUDE_DIRECTORIES)
    set_property(TARGET headers_only PROPERTY INTERFACE_INCLUDE_DIRECTORIES "${paths}")
    foreach(target IN ITEMS ZynumStandard::shared headers_only ZynumStandard::static)
        zynum_check_linked_symbol(${target} mkl_sparse_d_mm zynum/standard/mkl_spblas.h linked)
        if((target STREQUAL "headers_only" AND linked) OR
           (NOT target STREQUAL "headers_only" AND NOT linked))
            message(FATAL_ERROR "Unexpected sparse linkage result for ${target}")
        endif()
        if(NOT CMAKE_TRY_COMPILE_TARGET_TYPE STREQUAL "STATIC_LIBRARY")
            message(FATAL_ERROR "Changed the consumer's try-compile setting")
        endif()
    endforeach()
endfunction()
check_sparse_capability()

set(ZYNUM_STANDARD_PEER_LIBRARIES "" CACHE STRING "Optional absolute LP64 BLAS/LAPACKE and FFTW library paths")
foreach(library IN LISTS ZYNUM_STANDARD_PEER_LIBRARIES)
    if(NOT IS_ABSOLUTE "${library}" OR NOT EXISTS "${library}")
        message(FATAL_ERROR "Expected absolute provider library, got ${library}")
    endif()
endforeach()
option(ZYNUM_STANDARD_COMPARE_SPARSE "Also relink Sparse BLAS calls to the selected peer" OFF)
if(ZYNUM_STANDARD_COMPARE_SPARSE AND NOT ZYNUM_STANDARD_PEER_LIBRARIES)
    message(FATAL_ERROR "The sparse comparison requires peer libraries")
endif()
configure_file(consumer.c consumer.cpp COPYONLY)
foreach(client IN ITEMS c11 cxx20 mixed-c11 mixed-cxx20)
    if(client MATCHES "c11$")
        add_library(${client} OBJECT consumer.c)
        set_target_properties(${client} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED TRUE C_EXTENSIONS FALSE)
    else()
        add_library(${client} OBJECT "${CMAKE_CURRENT_BINARY_DIR}/consumer.cpp")
        set_target_properties(${client} PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED TRUE CXX_EXTENSIONS FALSE)
    endif()
    set(providers static shared)
    if(client MATCHES "^mixed-")
        target_compile_definitions(${client} PRIVATE ZYNUM_TEST_WITH_SPARSE)
        if(ZYNUM_STANDARD_COMPARE_SPARSE)
            list(APPEND providers peer)
        endif()
    elseif(ZYNUM_STANDARD_PEER_LIBRARIES)
        list(APPEND providers peer)
    endif()
    # Link the same caller with each provider. Only the header search path
    # from compilation is shared. Do not propagate a provider link to peers.
    target_link_libraries(${client} PRIVATE ZynumStandard::static)
    foreach(provider IN LISTS providers)
        set(app "${client}-${provider}")
        add_executable(${app} $<TARGET_OBJECTS:${client}>)
        if(provider STREQUAL "peer")
            target_link_libraries(${app} PRIVATE ${ZYNUM_STANDARD_PEER_LIBRARIES})
        else()
            target_link_libraries(${app} PRIVATE ZynumStandard::${provider})
        endif()
        target_link_libraries(${app} PRIVATE m)
        add_test(NAME ${app} COMMAND ${app})
    endforeach()
endforeach()
# Compatible interface strings alone do not traverse private archives.
# Exercise two levels, a repeated owner and a real conflicting link.
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.30)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/wrapper.c" "typedef int archive_member;\n")
    foreach(wrapper IN ITEMS inner outer second other)
        add_library(${wrapper} STATIC "${CMAKE_CURRENT_BINARY_DIR}/wrapper.c")
    endforeach()
    target_link_libraries(inner PRIVATE ZynumStandard::shared)
    target_link_libraries(outer PRIVATE inner)
    target_link_libraries(second PRIVATE ZynumStandard::shared)
    target_link_libraries(other PRIVATE ZynumStandard::static)

    add_executable(repeated $<TARGET_OBJECTS:c11>)
    target_link_libraries(repeated PRIVATE outer second m)
    zynum_require_single_owner(repeated)
    add_test(NAME repeated-owner COMMAND repeated)

    add_executable(conflict EXCLUDE_FROM_ALL $<TARGET_OBJECTS:c11>)
    target_link_libraries(conflict PRIVATE outer other m)
    zynum_require_single_owner(conflict)
    add_test(NAME reject-mixed-owners COMMAND "${CMAKE_COMMAND}" --build
        "${CMAKE_CURRENT_BINARY_DIR}" --target conflict --config "$<CONFIG>")
    set_tests_properties(reject-mixed-owners PROPERTIES
        PASS_REGULAR_EXPRESSION "Expected one Zynum execution owner for conflict, found 2")
endif()

add_executable(origin origin.c)
target_link_libraries(origin PRIVATE ${CMAKE_DL_LIBS})
get_target_property(prefix ZynumStandard::shared ZYNUM_STANDARD_INSTALL_PREFIX)
file(READ "${prefix}/include/zynum/standard/abi_manifest.json" manifest)
string(JSON total LENGTH "${manifest}" symbols)
if(NOT total EQUAL 416)
    message(FATAL_ERROR "Expected all 416 standard exports")
endif()
math(EXPR last "${total}-1")
set(symbols)
foreach(index RANGE ${last})
    string(JSON name GET "${manifest}" symbols ${index})
    list(APPEND symbols "${name}")
endforeach()
add_test(NAME shared-origins COMMAND origin $<TARGET_FILE:ZynumStandard::shared> ${symbols})

if(NOT CMAKE_CROSSCOMPILING)
    add_test(NAME installed-declarations COMMAND "${CMAKE_COMMAND}"
        -S "${CMAKE_CURRENT_SOURCE_DIR}/../../sdk-check"
        -B "${CMAKE_CURRENT_BINARY_DIR}/sdk-check" -G "${CMAKE_GENERATOR}"
        "-DPACKAGE=ZynumStandard" "-DPACKAGE_DIR=${ZynumStandard_DIR}"
        "-DSHARED_LIBRARY=$<TARGET_FILE:ZynumStandard::shared>")
endif()
