# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

cmake_minimum_required(VERSION 3.22)
project(ZynumCPUConsumer LANGUAGES C CXX)

# Attempt discovery with an incompatible consumer before importing any targets.
# A failed quiet lookup must not create a target or reserve the SDK prefix.
set(saved_pointer_size "${CMAKE_SIZEOF_VOID_P}")
set(CMAKE_SIZEOF_VOID_P 4)
find_package(ZynumCPU CONFIG QUIET COMPONENTS shared)
if(ZynumCPU_FOUND OR TARGET ZynumCPU::shared OR TARGET ZynumCPU::static)
    message(FATAL_ERROR "Incompatible pointer size was accepted")
endif()
get_property(reserved_prefix GLOBAL PROPERTY ZYNUM_CPU_INSTALL_PREFIX SET)
if(reserved_prefix)
    message(FATAL_ERROR "Failed discovery reserved the SDK prefix")
endif()
set(CMAKE_SIZEOF_VOID_P "${saved_pointer_size}")

if(APPLE)
    function(check_incompatible_deployment)
        set(CMAKE_OSX_DEPLOYMENT_TARGET 0.0)
        find_package(ZynumCPU CONFIG QUIET COMPONENTS shared static)
        if(ZynumCPU_FOUND OR TARGET ZynumCPU::shared OR TARGET ZynumCPU::static OR
           NOT ZynumCPU_NOT_FOUND_MESSAGE MATCHES "macOS deployment target")
            message(FATAL_ERROR "Accepted an SDK for an incompatible deployment target")
        endif()
    endfunction()
    check_incompatible_deployment()
endif()

find_package(ZynumCPU CONFIG REQUIRED COMPONENTS shared)
find_package(ZynumCPU 0.0.1 CONFIG REQUIRED COMPONENTS static)

if(APPLE)
    set(key ZYNUM_CPU_MACOS_DEPLOYMENT_TARGET)
    get_target_property(minimum ZynumCPU::shared INTERFACE_${key})
    get_target_property(keys ZynumCPU::shared COMPATIBLE_INTERFACE_STRING)
    if(NOT minimum OR NOT key IN_LIST keys)
        message(FATAL_ERROR "Missing macOS deployment metadata")
    endif()
    set_property(TARGET ZynumCPU::shared PROPERTY INTERFACE_${key} incompatible)
    find_package(ZynumCPU CONFIG QUIET COMPONENTS shared)
    if(ZynumCPU_FOUND OR NOT ZynumCPU_NOT_FOUND_MESSAGE MATCHES "INTERFACE_${key}")
        message(FATAL_ERROR "Accepted incompatible macOS deployment metadata")
    endif()
    set_property(TARGET ZynumCPU::shared PROPERTY INTERFACE_${key} "${minimum}")
    find_package(ZynumCPU CONFIG REQUIRED COMPONENTS shared static)
endif()

set(consumer_source "${CMAKE_CURRENT_SOURCE_DIR}/consumer.c")
if(NOT EXISTS "${consumer_source}")
    set(consumer_source "${CMAKE_CURRENT_SOURCE_DIR}/../consumer.c")
endif()
get_filename_component(consumer_dir "${consumer_source}" DIRECTORY)
configure_file("${consumer_source}" consumer.cpp COPYONLY)
enable_testing()

foreach(linkage IN ITEMS shared static)
    get_target_property(abi ZynumCPU::${linkage} ZYNUM_CPU_ABI)
    get_target_property(csr ZynumCPU::${linkage} ZYNUM_CPU_CSR_ABI)
    if(NOT abi STREQUAL "1" OR NOT csr STREQUAL "1")
        message(FATAL_ERROR "The CPU SDK requires v1 dense and CSR APIs")
    endif()
    add_executable(c11-${linkage} "${consumer_source}")
    add_executable(cxx20-${linkage} "${CMAKE_CURRENT_BINARY_DIR}/consumer.cpp")
    add_executable(csr-${linkage} "${consumer_dir}/sparse_consumer.c")
    set_target_properties(c11-${linkage} csr-${linkage} PROPERTIES
        C_STANDARD 11 C_STANDARD_REQUIRED TRUE C_EXTENSIONS FALSE)
    set_target_properties(cxx20-${linkage} PROPERTIES
        CXX_STANDARD 20 CXX_STANDARD_REQUIRED TRUE CXX_EXTENSIONS FALSE)
    foreach(consumer IN ITEMS c11-${linkage} cxx20-${linkage} csr-${linkage})
        target_link_libraries(${consumer} PRIVATE ZynumCPU::${linkage})
        if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
            # The independent DFT and residual oracles call libm directly.
            target_link_libraries(${consumer} PRIVATE m)
        endif()
        target_compile_options(${consumer} PRIVATE
            "$<$<COMPILE_LANG_AND_ID:C,Clang,GNU>:-fno-fast-math;-ffp-contract=off>"
            "$<$<COMPILE_LANG_AND_ID:CXX,Clang,GNU>:-fno-fast-math;-ffp-contract=off>")
        add_test(NAME ${consumer} COMMAND ${consumer})
        if(WIN32 AND linkage STREQUAL "shared")
            set_tests_properties(${consumer} PROPERTIES
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:ZynumCPU::shared>")
        endif()
    endforeach()
endforeach()

if(NOT CMAKE_CROSSCOMPILING)
    add_test(NAME installed-declarations COMMAND "${CMAKE_COMMAND}"
        -S "${CMAKE_CURRENT_SOURCE_DIR}/../../sdk-check"
        -B "${CMAKE_CURRENT_BINARY_DIR}/sdk-check" -G "${CMAKE_GENERATOR}"
        "-DPACKAGE=ZynumCPU" "-DPACKAGE_DIR=${ZynumCPU_DIR}"
        "-DSHARED_LIBRARY=$<TARGET_FILE:ZynumCPU::shared>"
        "-DIMPORT_LIBRARY=$<TARGET_LINKER_FILE:ZynumCPU::shared>"
        "-DMINGW=${MINGW}" "-DMSVC=${MSVC}")
endif()
