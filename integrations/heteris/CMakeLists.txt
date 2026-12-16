cmake_minimum_required(VERSION 3.24)
# build.zig.zon is the source version authority, including its prerelease suffix.
file(READ "${CMAKE_CURRENT_LIST_DIR}/../../build.zig.zon" ZYNUM_PACKAGE_METADATA)
string(REGEX MATCH "[.]version = \"([^\"]+)\"" _zynum_version_match "${ZYNUM_PACKAGE_METADATA}")
set(ZYNUM_PACKAGE_VERSION "${CMAKE_MATCH_1}")
if(NOT ZYNUM_PACKAGE_VERSION MATCHES "^([0-9]+)[.]([0-9]+)[.]([0-9]+)")
    message(FATAL_ERROR "Cannot read the Zynum source version from build.zig.zon")
endif()
set(ZYNUM_PACKAGE_NUMERIC_VERSION "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}.${CMAKE_MATCH_3}")
project(zynum VERSION ${ZYNUM_PACKAGE_NUMERIC_VERSION} LANGUAGES C)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
option(ZYNUM_BUILD_STANDALONE "Build the explicit standalone resource provider" OFF)
if(NOT HETERIS_ABI_INCLUDE_DIR)
    find_path(HETERIS_ABI_INCLUDE_DIR heteris.h REQUIRED)
endif()
set(ZYNUM_CPU "baseline" CACHE STRING "Zig CPU model and features for the native runtime")
if(NOT ZYNUM_CPU MATCHES "^[A-Za-z0-9_][A-Za-z0-9_+.-]*$")
    message(FATAL_ERROR "ZYNUM_CPU must name a single Zig CPU target")
endif()
set(ZYNUM_RELEASE_OPTIMIZE "safe" CACHE STRING "Zig optimization for the Release configuration")
set_property(CACHE ZYNUM_RELEASE_OPTIMIZE PROPERTY STRINGS safe fast)
if(NOT ZYNUM_RELEASE_OPTIMIZE MATCHES "^(safe|fast)$")
    message(FATAL_ERROR "ZYNUM_RELEASE_OPTIMIZE must be safe or fast")
endif()
find_program(ZYNUM_ZIG zig REQUIRED)
execute_process(COMMAND "${ZYNUM_ZIG}" version OUTPUT_VARIABLE ZYNUM_ZIG_VERSION
                OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
if(NOT ZYNUM_ZIG_VERSION STREQUAL "0.17.1")
    message(FATAL_ERROR "The selected toolchain is global Zig 0.17.1; found ${ZYNUM_ZIG_VERSION}.")
endif()
if(TARGET heteris_data)
    set(ZYNUM_HETERIS_DATA_TARGET heteris_data)
elseif(TARGET heteris::data)
    set(ZYNUM_HETERIS_DATA_TARGET heteris::data)
else()
    add_library(heteris_data INTERFACE)
    target_include_directories(heteris_data INTERFACE "${HETERIS_ABI_INCLUDE_DIR}")
    set(ZYNUM_HETERIS_DATA_TARGET heteris_data)
endif()
# Native and standalone APIs use the explicit header-only resource contract.
# Reuse Heteris ownership when embedded; an explicit flat SDK remains usable alone.
set(ZYNUM_INSTALL_HETERIS_CONTRACT OFF)
if(TARGET heteris_resource_contract)
    set(ZYNUM_HETERIS_RESOURCE_TARGET heteris_resource_contract)
elseif(TARGET heteris::resource_contract)
    set(ZYNUM_HETERIS_RESOURCE_TARGET heteris::resource_contract)
else()
    set(ZYNUM_INSTALL_HETERIS_CONTRACT ON)
    add_library(heteris_resource_contract INTERFACE)
    target_link_libraries(heteris_resource_contract INTERFACE ${ZYNUM_HETERIS_DATA_TARGET})
    target_include_directories(heteris_resource_contract INTERFACE "${HETERIS_ABI_INCLUDE_DIR}")
    set(ZYNUM_HETERIS_RESOURCE_TARGET heteris_resource_contract)
endif()
# Zig translates these C contracts. Canonical source inputs must invalidate the
# archive even when the selected compatibility forwarders themselves are unchanged.
set(ZYNUM_HETERIS_HEADER_INPUTS
    "${HETERIS_ABI_INCLUDE_DIR}/heteris.h"
    "${HETERIS_ABI_INCLUDE_DIR}/heteris_runtime_provider.h")
if(EXISTS "${HETERIS_ABI_INCLUDE_DIR}/heteris_data.h")
    list(APPEND ZYNUM_HETERIS_HEADER_INPUTS "${HETERIS_ABI_INCLUDE_DIR}/heteris_data.h")
endif()
get_target_property(ZYNUM_HETERIS_CANONICAL_HEADERS ${ZYNUM_HETERIS_RESOURCE_TARGET}
    HETERIS_CONTRACT_SOURCE_HEADERS)
set(ZYNUM_ZIG_HETERIS_RESOURCE_INCLUDE "${HETERIS_ABI_INCLUDE_DIR}")
set(ZYNUM_ZIG_HETERIS_DATA_INCLUDE "")
if(ZYNUM_HETERIS_CANONICAL_HEADERS)
    foreach(header IN LISTS ZYNUM_HETERIS_CANONICAL_HEADERS)
        if(NOT IS_ABSOLUTE "${header}" OR NOT EXISTS "${header}")
            message(FATAL_ERROR "Heteris canonical contract source must be an existing absolute header: ${header}")
        endif()
    endforeach()
    # The owning H target supplies exact canonical inputs. Never derive source
    # directories by walking upward from an abi/include compatibility forwarder.
    unset(ZYNUM_CANONICAL_RESOURCE_DIR)
    unset(ZYNUM_CANONICAL_PROVIDER_DIR)
    unset(ZYNUM_CANONICAL_DATA_DIR)
    foreach(header IN LISTS ZYNUM_HETERIS_CANONICAL_HEADERS)
        get_filename_component(header_name "${header}" NAME)
        get_filename_component(header_directory "${header}" DIRECTORY)
        if(header_name STREQUAL "heteris.h")
            if(DEFINED ZYNUM_CANONICAL_RESOURCE_DIR AND NOT ZYNUM_CANONICAL_RESOURCE_DIR STREQUAL header_directory)
                message(FATAL_ERROR "Heteris source contract has duplicate heteris.h authorities")
            endif()
            set(ZYNUM_CANONICAL_RESOURCE_DIR "${header_directory}")
        elseif(header_name STREQUAL "heteris_runtime_provider.h")
            if(DEFINED ZYNUM_CANONICAL_PROVIDER_DIR AND NOT ZYNUM_CANONICAL_PROVIDER_DIR STREQUAL header_directory)
                message(FATAL_ERROR "Heteris source contract has duplicate heteris_runtime_provider.h authorities")
            endif()
            set(ZYNUM_CANONICAL_PROVIDER_DIR "${header_directory}")
        elseif(header_name STREQUAL "heteris_data.h")
            if(DEFINED ZYNUM_CANONICAL_DATA_DIR AND NOT ZYNUM_CANONICAL_DATA_DIR STREQUAL header_directory)
                message(FATAL_ERROR "Heteris source contract has duplicate heteris_data.h authorities")
            endif()
            set(ZYNUM_CANONICAL_DATA_DIR "${header_directory}")
        endif()
    endforeach()
    if(NOT ZYNUM_CANONICAL_RESOURCE_DIR OR NOT ZYNUM_CANONICAL_PROVIDER_DIR OR
       NOT ZYNUM_CANONICAL_RESOURCE_DIR STREQUAL ZYNUM_CANONICAL_PROVIDER_DIR OR
       NOT ZYNUM_CANONICAL_DATA_DIR)
        message(FATAL_ERROR "Heteris source contract property must identify canonical resource/provider and Data headers")
    endif()
    set(ZYNUM_ZIG_HETERIS_RESOURCE_INCLUDE "${ZYNUM_CANONICAL_RESOURCE_DIR}")
    set(ZYNUM_ZIG_HETERIS_DATA_INCLUDE "${ZYNUM_CANONICAL_DATA_DIR}")
    list(APPEND ZYNUM_HETERIS_HEADER_INPUTS ${ZYNUM_HETERIS_CANONICAL_HEADERS})
else()
    foreach(header IN LISTS ZYNUM_HETERIS_HEADER_INPUTS)
        file(READ "${header}" header_contents)
        if(header_contents MATCHES [=[#[ 	]*include[ 	]*[<"][^>"]*[.][.]/]=])
            message(FATAL_ERROR "Source-relative Heteris headers require HETERIS_CONTRACT_SOURCE_HEADERS; select the owning Heteris component or an explicit flat SDK")
        endif()
    endforeach()
endif()
list(REMOVE_DUPLICATES ZYNUM_HETERIS_HEADER_INPUTS)
set(ZYNUM_ZIG_HETERIS_INCLUDE_ARGS "-Dheteris-include=${ZYNUM_ZIG_HETERIS_RESOURCE_INCLUDE}")
if(ZYNUM_ZIG_HETERIS_DATA_INCLUDE)
    list(APPEND ZYNUM_ZIG_HETERIS_INCLUDE_ARGS "-Dheteris-data-include=${ZYNUM_ZIG_HETERIS_DATA_INCLUDE}")
endif()
# Per-configuration prefixes and caches keep concurrent Debug/Release builds isolated.
set(ZYNUM_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/zig/$<CONFIG>")
set(ZYNUM_ARCHIVE "${ZYNUM_PREFIX}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}zynum${CMAKE_STATIC_LIBRARY_SUFFIX}")
set(ZYNUM_ARTIFACTS "${ZYNUM_ARCHIVE}")
set(ZYNUM_STANDALONE_FLAG false)
if(ZYNUM_BUILD_STANDALONE)
    set(ZYNUM_STANDALONE_ARCHIVE "${ZYNUM_PREFIX}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}zynum-standalone${CMAKE_STATIC_LIBRARY_SUFFIX}")
    list(APPEND ZYNUM_ARTIFACTS "${ZYNUM_STANDALONE_ARCHIVE}")
    set(ZYNUM_STANDALONE_FLAG true)
else()
    # Reusing an ON build directory must not advertise stale standalone output.
    # Remove only the two files installed by this component in its Zig prefixes;
    # an application's external install prefix is never modified here.
    set(ZYNUM_KNOWN_CONFIGS "" Debug Release RelWithDebInfo MinSizeRel ${CMAKE_CONFIGURATION_TYPES} ${CMAKE_BUILD_TYPE})
    list(REMOVE_DUPLICATES ZYNUM_KNOWN_CONFIGS)
    foreach(config IN LISTS ZYNUM_KNOWN_CONFIGS)
        file(REMOVE
            "${CMAKE_CURRENT_BINARY_DIR}/zig/${config}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}zynum-standalone${CMAKE_STATIC_LIBRARY_SUFFIX}"
            "${CMAKE_CURRENT_BINARY_DIR}/zig/${config}/include/zynum_standalone.h")
    endforeach()
endif()
set(ZYNUM_OPTIMIZE "$<IF:$<CONFIG:Debug>,debug,$<IF:$<CONFIG:Release>,${ZYNUM_RELEASE_OPTIMIZE},safe>>")
file(GLOB_RECURSE ZYNUM_ZIG_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.zig" "${CMAKE_CURRENT_SOURCE_DIR}/src/*.c" "${CMAKE_CURRENT_SOURCE_DIR}/src/*.S" "${CMAKE_CURRENT_SOURCE_DIR}/../../src/*.zig"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../interfaces/production/*.zig")
list(APPEND ZYNUM_ZIG_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/../../src/scientific_platform_sources.zig"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src/blas/types.zig"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src/blas/scalar.zig"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src/numerics/recurrence_arithmetic.zig"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../src/numerics/execution/linux_x86_64_gnu_stack_probe.S")
add_custom_command(OUTPUT ${ZYNUM_ARTIFACTS}
    COMMAND "${CMAKE_COMMAND}" -E env "ZIG_GLOBAL_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/zig-global-cache/$<CONFIG>"
            "${ZYNUM_ZIG}" build platform -Dexecution-profile=integrated_native "-Dcpu=${ZYNUM_CPU}" -Doptimize=${ZYNUM_OPTIMIZE}
            -Dstandalone=${ZYNUM_STANDALONE_FLAG}
            ${ZYNUM_ZIG_HETERIS_INCLUDE_ARGS}
            --prefix "${ZYNUM_PREFIX}"
            --cache-dir "${CMAKE_CURRENT_BINARY_DIR}/zig-cache/$<CONFIG>"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.."
    DEPENDS ${ZYNUM_ZIG_SOURCES} "${CMAKE_CURRENT_SOURCE_DIR}/../../build.zig" "${CMAKE_CURRENT_SOURCE_DIR}/../../build.zig.zon"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../include/zynum_native.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/../../include/zynum_native_spectral.h"
            include/zynum.h include/zynum_spectral.h include/zynum_standalone.h
            ${ZYNUM_HETERIS_HEADER_INPUTS}
    VERBATIM)
add_custom_target(zynum_build ALL DEPENDS ${ZYNUM_ARTIFACTS})
add_library(zynum STATIC IMPORTED GLOBAL)
set_target_properties(zynum PROPERTIES IMPORTED_LOCATION "${ZYNUM_ARCHIVE}")
# Imported locations do not evaluate generator expressions. Enumerate known configs.
foreach(config Debug Release RelWithDebInfo MinSizeRel)
    string(TOUPPER "${config}" config_upper)
    set_property(TARGET zynum PROPERTY IMPORTED_LOCATION_${config_upper}
        "${CMAKE_CURRENT_BINARY_DIR}/zig/${config}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}zynum${CMAKE_STATIC_LIBRARY_SUFFIX}")
endforeach()
if(NOT CMAKE_CONFIGURATION_TYPES)
    set_property(TARGET zynum PROPERTY IMPORTED_LOCATION
        "${CMAKE_CURRENT_BINARY_DIR}/zig/${CMAKE_BUILD_TYPE}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}zynum${CMAKE_STATIC_LIBRARY_SUFFIX}")
endif()
add_dependencies(zynum zynum_build)
target_include_directories(zynum INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
target_link_libraries(zynum INTERFACE ${ZYNUM_HETERIS_RESOURCE_TARGET})
if(UNIX)
    target_link_libraries(zynum INTERFACE m)
endif()
if(ZYNUM_BUILD_STANDALONE)
    add_library(zynum_standalone_provider STATIC IMPORTED GLOBAL)
    set_target_properties(zynum_standalone_provider PROPERTIES IMPORTED_LOCATION "${ZYNUM_STANDALONE_ARCHIVE}")
    foreach(config Debug Release RelWithDebInfo MinSizeRel)
        string(TOUPPER "${config}" config_upper)
        set_property(TARGET zynum_standalone_provider PROPERTY IMPORTED_LOCATION_${config_upper}
            "${CMAKE_CURRENT_BINARY_DIR}/zig/${config}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}zynum-standalone${CMAKE_STATIC_LIBRARY_SUFFIX}")
    endforeach()
    if(NOT CMAKE_CONFIGURATION_TYPES)
        set_property(TARGET zynum_standalone_provider PROPERTY IMPORTED_LOCATION
            "${CMAKE_CURRENT_BINARY_DIR}/zig/${CMAKE_BUILD_TYPE}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}zynum-standalone${CMAKE_STATIC_LIBRARY_SUFFIX}")
    endif()
    add_dependencies(zynum_standalone_provider zynum_build)
    target_link_libraries(zynum_standalone_provider INTERFACE zynum)
endif()
if(BUILD_TESTING)
    add_custom_target(zynum_test_build DEPENDS zynum_build)
    add_executable(zynum_native_context tests/native_context.c)
    target_link_libraries(zynum_native_context PRIVATE zynum)
    target_compile_features(zynum_native_context PRIVATE c_std_11)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(zynum_native_context PRIVATE -Wall -Wextra -Werror -UNDEBUG)
    elseif(MSVC)
        target_compile_options(zynum_native_context PRIVATE /UNDEBUG)
    endif()
    add_test(NAME zynum_native_context COMMAND zynum_native_context)
    add_dependencies(zynum_test_build zynum_native_context)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_C_COMPILER_ID MATCHES "^(GNU|Clang)$")
        include(CheckCSourceCompiles)
        check_c_source_compiles([=[
            #include <features.h>
            #if !defined(__x86_64__) || !defined(__GLIBC__) || defined(__ILP32__)
            #error Requires the Linux x86-64 GNU ABI
            #endif
            int main(void) { return 0; }
        ]=] ZYNUM_X86_64_LINUX_GNU)
        if(ZYNUM_X86_64_LINUX_GNU)
            add_executable(zynum_native_complex_abi_c tests/native_complex_abi.c)
            target_link_libraries(zynum_native_complex_abi_c PRIVATE zynum)
            target_compile_features(zynum_native_complex_abi_c PRIVATE c_std_11)
            target_compile_options(zynum_native_complex_abi_c PRIVATE -Wall -Wextra -Werror -UNDEBUG -fno-fast-math)
            add_test(NAME zynum_native_complex_abi_c COMMAND zynum_native_complex_abi_c)
            add_dependencies(zynum_test_build zynum_native_complex_abi_c)
            if(CMAKE_CXX_COMPILER_LOADED AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$")
                add_executable(zynum_native_complex_abi_cpp tests/native_complex_abi.cpp)
                target_link_libraries(zynum_native_complex_abi_cpp PRIVATE zynum)
                target_compile_features(zynum_native_complex_abi_cpp PRIVATE cxx_std_20)
                target_compile_options(zynum_native_complex_abi_cpp PRIVATE -Wall -Wextra -Werror -UNDEBUG -fno-fast-math)
                add_test(NAME zynum_native_complex_abi_cpp COMMAND zynum_native_complex_abi_cpp)
                add_dependencies(zynum_test_build zynum_native_complex_abi_cpp)
            endif()
        endif()
    endif()
    # Formal Runtime tests are present only when the parent explicitly supplies
    # its Runtime target. Header-only Zynum never finds Cargo or builds Runtime.
    if(TARGET heteris_runtime)
        add_executable(zynum_native_runtime tests/native_runtime.c)
        target_link_libraries(zynum_native_runtime PRIVATE zynum heteris_runtime)
        target_compile_features(zynum_native_runtime PRIVATE c_std_11)
        if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(zynum_native_runtime PRIVATE -Wall -Wextra -Werror -UNDEBUG)
        endif()
        add_test(NAME zynum_native_runtime COMMAND zynum_native_runtime)
        add_dependencies(zynum_test_build zynum_native_runtime)
        if(CMAKE_CXX_COMPILER_LOADED)
            add_executable(zynum_native_runtime_cpp tests/native_runtime_cpp.cpp)
            target_link_libraries(zynum_native_runtime_cpp PRIVATE zynum heteris_runtime)
            target_compile_features(zynum_native_runtime_cpp PRIVATE cxx_std_20)
            if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
                target_compile_options(zynum_native_runtime_cpp PRIVATE -Wall -Wextra -Werror -UNDEBUG)
            endif()
            add_test(NAME zynum_native_runtime_cpp COMMAND zynum_native_runtime_cpp)
            add_dependencies(zynum_test_build zynum_native_runtime_cpp)
        endif()
    endif()
    if(ZYNUM_BUILD_STANDALONE)
        add_executable(zynum_standalone tests/standalone.c)
        target_link_libraries(zynum_standalone PRIVATE zynum_standalone_provider)
        target_compile_features(zynum_standalone PRIVATE c_std_11)
        if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(zynum_standalone PRIVATE -Wall -Wextra -Werror -UNDEBUG)
        elseif(MSVC)
            target_compile_options(zynum_standalone PRIVATE /UNDEBUG)
        endif()
        add_test(NAME zynum_standalone COMMAND zynum_standalone)
        add_dependencies(zynum_test_build zynum_standalone)
    endif()
    add_test(NAME zynum_zig_tests
        COMMAND "${CMAKE_COMMAND}" -E env "ZIG_GLOBAL_CACHE_DIR=${CMAKE_CURRENT_BINARY_DIR}/zig-global-cache/$<CONFIG>"
            "${ZYNUM_ZIG}" build test-platform -Dexecution-profile=integrated_native "-Dcpu=${ZYNUM_CPU}" -Doptimize=${ZYNUM_OPTIMIZE}
            ${ZYNUM_ZIG_HETERIS_INCLUDE_ARGS}
            --cache-dir "${CMAKE_CURRENT_BINARY_DIR}/zig-test-cache/$<CONFIG>")
    set_tests_properties(zynum_zig_tests PROPERTIES WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../.." TIMEOUT 180)
endif()
install(FILES ${ZYNUM_ARTIFACTS} DESTINATION "${CMAKE_INSTALL_LIBDIR}")
if(ZYNUM_BUILD_STANDALONE)
    install(FILES include/zynum_standalone.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
endif()
install(FILES include/zynum.h include/zynum_spectral.h ../../include/zynum_native.h ../../include/zynum_native_spectral.h DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
# Embedded Heteris owns its canonical public-header installation. Standalone
# integration accepts only a real flat SDK, never source-relative forwarders.
if(ZYNUM_INSTALL_HETERIS_CONTRACT)
    set(ZYNUM_HETERIS_CONTRACT_HEADERS
        "${HETERIS_ABI_INCLUDE_DIR}/heteris.h"
        "${HETERIS_ABI_INCLUDE_DIR}/heteris_runtime_provider.h")
    set(ZYNUM_HETERIS_NEEDS_DATA_HEADER OFF)
    foreach(header IN LISTS ZYNUM_HETERIS_CONTRACT_HEADERS)
        file(READ "${header}" header_contents)
        if(header_contents MATCHES [=[#[ 	]*include[ 	]*[<"][^>"]*[.][.]/]=])
            message(FATAL_ERROR "Standalone Zynum installation requires a flat Heteris SDK; source-relative forwarding header: ${header}")
        endif()
        if(header_contents MATCHES [=[#[ 	]*include[ 	]*[<"]heteris_data[.]h[>"]]=])
            set(ZYNUM_HETERIS_NEEDS_DATA_HEADER ON)
        endif()
    endforeach()
    if(ZYNUM_HETERIS_NEEDS_DATA_HEADER)
        set(ZYNUM_HETERIS_DATA_HEADER "${HETERIS_ABI_INCLUDE_DIR}/heteris_data.h")
        if(NOT EXISTS "${ZYNUM_HETERIS_DATA_HEADER}")
            message(FATAL_ERROR "The selected flat Heteris SDK requires heteris_data.h")
        endif()
        file(READ "${ZYNUM_HETERIS_DATA_HEADER}" header_contents)
        if(header_contents MATCHES [=[#[ 	]*include[ 	]*[<"][^>"]*[.][.]/]=])
            message(FATAL_ERROR "Standalone Zynum installation requires a flat Heteris Data header")
        endif()
        list(APPEND ZYNUM_HETERIS_CONTRACT_HEADERS "${ZYNUM_HETERIS_DATA_HEADER}")
    endif()
    install(FILES ${ZYNUM_HETERIS_CONTRACT_HEADERS} DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
endif()
install(FILES ../../LICENSE ../../COPYING UPSTREAM.md ZIG-MIT DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/zynum")

# Export a relocatable, Runtime-free package independently of the superproject.
# Source targets are imported Zig artifacts, so their installed counterparts are
# declared in the config rather than exporting a source/build-tree target graph.
set(ZYNUM_PACKAGE_SYSTEM_LIBRARIES "")
if(UNIX)
    set(ZYNUM_PACKAGE_SYSTEM_LIBRARIES m)
endif()
set(ZYNUM_PACKAGE_CMAKE_DIR "${CMAKE_INSTALL_DATADIR}/cmake/Zynum")
set(ZYNUM_PACKAGE_TEMPLATE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../interfaces/production/build/cmake")
configure_package_config_file(
    "${ZYNUM_PACKAGE_TEMPLATE_DIR}/ZynumConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/ZynumConfig.cmake"
    INSTALL_DESTINATION "${ZYNUM_PACKAGE_CMAKE_DIR}"
    PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_LIBDIR)
configure_file(
    "${ZYNUM_PACKAGE_TEMPLATE_DIR}/ZynumConfigVersion.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/ZynumConfigVersion.cmake" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/ZynumConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/ZynumConfigVersion.cmake"
        DESTINATION "${ZYNUM_PACKAGE_CMAKE_DIR}")

# Preserve the exact producer-selected contract identity without exporting
# machine-specific source paths or inventing a separate ABI authority.
set(ZYNUM_PACKAGE_CONTRACT_INPUTS ${ZYNUM_HETERIS_CANONICAL_HEADERS})
if(NOT ZYNUM_PACKAGE_CONTRACT_INPUTS)
    set(ZYNUM_PACKAGE_CONTRACT_INPUTS ${ZYNUM_HETERIS_CONTRACT_HEADERS})
endif()
set(ZYNUM_PACKAGE_CONTRACT_MANIFEST "${CMAKE_CURRENT_BINARY_DIR}/HeterisContractHeaders.sha256")
file(WRITE "${ZYNUM_PACKAGE_CONTRACT_MANIFEST}" "")
foreach(header IN LISTS ZYNUM_PACKAGE_CONTRACT_INPUTS)
    get_filename_component(header_name "${header}" NAME)
    file(SHA256 "${header}" header_sha256)
    file(APPEND "${ZYNUM_PACKAGE_CONTRACT_MANIFEST}" "${header_sha256}  ${header_name}\n")
endforeach()
install(FILES "${ZYNUM_PACKAGE_CONTRACT_MANIFEST}"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/zynum")
install(FILES ../../docs/cmake-package.md
        DESTINATION "${CMAKE_INSTALL_DATADIR}/doc/zynum")
