#!/usr/bin/env python3
"""Plan/run installed Linux CPU package checks; never builds Heteris Runtime."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SOURCE = Path(__file__).resolve().parents[4]
DEVICE_HEADER = "heteris_device_kernel.h"
DEVICE_ARCHIVE = "lib64/libzynum-device.a"
DEVICE_ARTIFACTS = (
    DEVICE_ARCHIVE, "include/zynum_device.h", "include/zynum_device_gemm.h",
    "include/zynum_device_csr.h", "include/zynum_device_panel.h", "include/zynum_device_products.h", "include/zynum_device_vector.h", "include/zynum_device_stencil.h", "include/" + DEVICE_HEADER,
)
HEADERS = {
    "heteris.h": "resources/include/heteris.h",
    "heteris_runtime_provider.h": "resources/include/heteris_runtime_provider.h",
    "heteris_data.h": "data/include/heteris_data.h",
}

def check_install_preparation(run, cache, sdk, guard):
    # A previous full build hides a missing dependency on the Zig archives.
    version = re.match(r"cmake version (\d+)\.(\d+)", run(["cmake", "--version"]))
    if not version or tuple(map(int, version.groups())) < (4, 5):
        return
    if not (shutil.which("make") or shutil.which("gmake")):
        return
    with tempfile.TemporaryDirectory(dir=cache, prefix="install-prep-") as work:
        build, prefix = Path(work) / "build", Path(work) / "prefix"
        run(["cmake", "-S", SOURCE, "-B", build, "-G", "Unix Makefiles",
             "-DCMAKE_BUILD_TYPE=Debug", "-DBUILD_TESTING=OFF",
             "-DHETERIS_ABI_INCLUDE_DIR=" + str(sdk), "-DZYNUM_BUILD_STANDALONE=ON",
             "-DCMAKE_INSTALL_PREFIX=" + str(prefix), "-DCMAKE_INSTALL_LIBDIR=lib64",
             "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=" + str(guard)])
        run(["cmake", "--build", build, "--target", "install_prep/all", "--parallel", "2"])
        run(["cmake", "--install", build])
        for archive in ("libzynum.a", "libzynum-standalone.a"):
            if not (prefix / "lib64" / archive).stat().st_size:
                raise RuntimeError("empty installed archive: " + archive)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--heteris-source", required=True, type=Path)
    parser.add_argument("--device", action="store_true",
                        help="Also qualify the optional host-only device GEMM planner")
    parser.add_argument("--install-root", type=Path, help="Separate installs/logs inside cache; reuses producer build directories")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()
    cache = args.cache_root.expanduser().resolve()
    install_root = args.install_root.expanduser().resolve() if args.install_root else cache
    if install_root != cache and cache not in install_root.parents:
        parser.error("install-root must stay within the assigned cache")
    heteris = args.heteris_source.resolve()
    if cache == SOURCE or SOURCE in cache.parents or cache in SOURCE.parents:
        parser.error("cache must be outside the source and its ancestors")
    contract = heteris / "interfaces/production/public/contracts"
    inputs = {name: contract / relative for name, relative in HEADERS.items()}
    if args.device:
        inputs[DEVICE_HEADER] = contract / "resources/include" / DEVICE_HEADER
        if not inputs[DEVICE_HEADER].is_file():
            parser.error("--device requires the canonical " + DEVICE_HEADER)
    hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()}
    version = re.search(r'[.]version\s*=\s*"([^"]+)"', (SOURCE / "build.zig.zon").read_text()).group(1)
    cases = [(config, enabled) for config in ("Debug", "Release") for enabled in (False, True)]
    def device_enabled(config, standalone):
        # Cover device both with and without standalone within the same four builds.
        return args.device and standalone == (config == "Debug")

    plan = {
        "source": str(SOURCE), "version": version, "cache": str(cache), "install_root": str(install_root), "heteris_source": str(heteris),
        "contract_sha256": hashes,
        "cases": [{"configuration": config, "standalone": enabled} for config, enabled in cases],
        "commands": [
            "CMake 4.5+ with Make: prepare a clean install via install_prep/all and verify both archives",
            "cmake -S SOURCE -B CACHE/CONFIG-on|off/producer -G Ninja -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=CONFIG -DHETERIS_ABI_INCLUDE_DIR=CACHE/sdk/include -DZYNUM_BUILD_STANDALONE=ON|OFF -DCMAKE_INSTALL_PREFIX=CASE/original -DCMAKE_INSTALL_LIBDIR=lib64",
            "cmake --build CACHE/CONFIG-on|off/producer --parallel 2; cmake --install CACHE/CONFIG-on|off/producer",
            "cmake -S tests/installed -B CASE/consumer -G Ninja -DCMAKE_PREFIX_PATH=PREFIX -DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            "cmake --build CASE/consumer; ctest --test-dir CASE/consumer --output-on-failure",
            "negative find_package(required missing standalone / unknown component); optional missing standalone",
            "reject incompatible CMake targets and Heteris contract macro versions before Zig build or installed target creation",
            "quiet missing/corrupt core and incompatible package retries select another prefix without exposing targets",
            "nm -g --defined-only libzynum.a (no naive provider symbols)",
            "move original prefix to relocated; repeat independent consumers with original absent",
            "missing optional archive/header: real core/default and OPTIONAL consumers pass; required standalone fails",
            "reject conflicting existing imported targets; repeated same-prefix core then standalone succeeds",
            "reject each of seven declared link/compile/source usage mismatches on fresh core and standalone targets",
            "linked empty-interface default/core/optional/required and same-prefix repeat controls succeed",
            "inspect compile_commands and Ninja link commands for installed include/archive closure",
        ],
        "boundaries": "C11/C++20 Linux CPU package only; no full Core, material, MPI, GPU, performance or cluster qualification",
    }
    if args.device:
        for case in plan["cases"]:
            case["device"] = device_enabled(case["configuration"], case["standalone"])
        plan["commands"] += [
            "set -DZYNUM_BUILD_DEVICE=ON for Debug with standalone and Release without standalone using CACHE/sdk-device/include",
            "required device discovery before and after relocation, optional discovery after relocation; C11/C++20 link only Zynum::device",
            "required missing device archive or any device header fails; OPTIONAL device leaves core usable",
        ]
    print(json.dumps(plan, indent=2))
    if not args.run:
        return 0
    cache.mkdir(parents=True, exist_ok=True)
    install_root.mkdir(parents=True, exist_ok=True)
    binding = cache / "source-binding.txt"
    if binding.exists() and binding.read_text().strip() != str(SOURCE):
        parser.error("cache belongs to a different source")
    binding.write_text(str(SOURCE) + "\n")
    sdk = cache / ("sdk-device/include" if args.device else "sdk/include")
    sdk.mkdir(parents=True, exist_ok=True)
    for name, path in inputs.items():
        shutil.copyfile(path, sdk / name)
    poison = cache / "poison"
    poison.mkdir(exist_ok=True)
    marker = cache / "forbidden-tool-invoked"
    for name in ("cargo", "rustc", "mpicc", "mpicxx", "mpiexec", "nvcc"):
        tool = poison / name
        tool.write_text("#!/bin/sh\necho " + name + " >> '" + str(marker) + "'\nexit 91\n")
        tool.chmod(0o755)
    guard = poison / "guard.cmake"
    guard.write_text("""macro(find_package)
    if("${ARGV0}" MATCHES "^(Heteris|ScientificPlatform|MPI|CUDAToolkit|CUDA|Rust|Cargo)$")
        message(FATAL_ERROR "Forbidden package discovery: ${ARGV0}")
    endif()
    _find_package(${ARGV})
endmacro()
""")
    env = dict(os.environ, PATH=str(poison) + os.pathsep + os.environ["PATH"])
    report = dict(plan, source_head=subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip(),
                  heteris_head=subprocess.check_output(["git", "-C", str(heteris), "rev-parse", "HEAD"], text=True).strip(),
                  results=[])
    logfile = install_root / "run.log"
    if logfile.exists():
        shutil.copyfile(logfile, install_root / "run.previous.log")
    with logfile.open("w") as log:
        def run(command, expected=0):
            command = [str(item) for item in command]
            print("+ " + " ".join(command), flush=True)
            result = subprocess.run(command, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            log.write("+ " + " ".join(command) + "\n" + result.stdout + "\n")
            log.flush()
            report["results"].append({"command": command, "returncode": result.returncode, "expected": expected})
            if (expected == 0 and result.returncode != 0) or (expected != 0 and result.returncode == 0):
                print(result.stdout, file=sys.stderr)
                raise RuntimeError("unexpected command result")
            return result.stdout

        def consumer(case, label, prefix, components="", expected=0, optional="", optional_found=False):
            build = case / label
            command = ["cmake", "-S", SOURCE / "integrations/heteris/tests/installed", "-B", build, "-G", "Ninja",
                       "-DCMAKE_PREFIX_PATH=" + str(prefix), "-DCMAKE_BUILD_TYPE=" + case.name.split("-")[0],
                       "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DZYNUM_TEST_COMPONENTS=" + components,
                       "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=" + str(guard),
                       "-DZYNUM_TEST_OPTIONAL_COMPONENT=" + optional,
                       "-DZYNUM_TEST_OPTIONAL_FOUND=" + ("ON" if optional_found else "OFF"),
                       "-DZYNUM_TEST_OPTIONAL_STANDALONE=OFF"]
            output = run(command, expected)
            if expected:
                diagnostic = ("Zynum device is unavailable" if components == "device" else
                              "Zynum standalone is unavailable" if components == "standalone" else
                              "Unknown Zynum component")
                if diagnostic not in output:
                    raise RuntimeError("negative case failed for an unrelated reason: " + label)
                return
            run(["cmake", "--build", build, "--parallel", "2"])
            run(["ctest", "--test-dir", build, "--output-on-failure"])
            compile_commands = (build / "compile_commands.json").read_text()
            links = run(["ninja", "-C", build, "-t", "commands"])
            # Every compile includes the relocated installed SDK only; neither
            # source public headers nor the producer's flat SDK can satisfy it.
            for forbidden in (str(SOURCE / "include"), str(SOURCE / "integrations/heteris/include"), str(sdk)):
                if forbidden in compile_commands or forbidden in links:
                    raise RuntimeError("source/producer include path leaked: " + forbidden)
            if str(prefix / "include") not in compile_commands or str(prefix / "lib64/libzynum.a") not in links:
                raise RuntimeError("installed target include/archive closure missing")
            linked_components = components.split(";")
            if optional_found:
                linked_components.append(optional)
            forbidden_links = ["libheteris_runtime", "libmpi", "libcuda", "libcudart"]
            if "standalone" not in linked_components:
                forbidden_links.append("libzynum-standalone.a")
            if "device" in linked_components:
                device_links = run(["ninja", "-C", build, "-t", "commands",
                                    "package_device_c", "package_device_cpp"])
                if str(prefix / DEVICE_ARCHIVE) not in device_links:
                    raise RuntimeError("installed device archive missing from link")
                for forbidden in ("libzynum.a", "libzynum-standalone.a"):
                    if forbidden in device_links:
                        raise RuntimeError("unexpected device link dependency: " + forbidden)
            else:
                forbidden_links.append("libzynum-device.a")
            for forbidden in forbidden_links:
                if forbidden in links:
                    raise RuntimeError("unexpected link dependency: " + forbidden)

        def case_name(config, standalone):
            suffix = "-on" if standalone else "-off"
            return config + suffix + ("-device" if device_enabled(config, standalone) else "")

        # Independently exercise the producer's early rejection. Inject
        # incompatible CMake target metadata after project() so the check is
        # reached even on hosts without a cross-linker.
        bad = cache / "producer-negative"
        bad.mkdir(exist_ok=True)
        foreign_target = bad / "foreign-target.cmake"
        foreign_target.write_text(
            'set(CMAKE_OSX_ARCHITECTURES "")\n'
            'set(CMAKE_C_COMPILER_TARGET foreignarch-unknown-unknown)\n')
        producer_args = ["cmake", "-S", SOURCE, "-G", "Ninja", "-DBUILD_TESTING=OFF",
                         "-DZYNUM_BUILD_DEVICE=" + ("ON" if args.device else "OFF"),
                         "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=" + str(guard)]
        output = run([*producer_args, "-B", bad / "foreign", "-DHETERIS_ABI_INCLUDE_DIR=" + str(sdk),
                      "-DCMAKE_PROJECT_zynum_INCLUDE=" + str(foreign_target)], expected=1)
        if "Incompatible Zynum native target ABI" not in output:
            raise RuntimeError("producer target mismatch failed for an unrelated reason")
        bad_data_target = bad / "data-target.cmake"
        bad_data_target.write_text(
            'add_library(heteris_data INTERFACE)\n'
            'set_property(TARGET heteris_data PROPERTY INTERFACE_HETERIS_DATA_ABI 2)\n')
        output = run([*producer_args, "-B", bad / "data-target",
                      "-DHETERIS_ABI_INCLUDE_DIR=" + str(sdk),
                      "-DCMAKE_PROJECT_zynum_INCLUDE=" + str(bad_data_target)], expected=1)
        if "INTERFACE_HETERIS_DATA_ABI=1" not in output:
            raise RuntimeError("producer metadata mismatch failed for an unrelated reason")
        macros = {
            "heteris_data.h": "HETERIS_ABI_VERSION",
            "heteris_runtime_provider.h": "HETERIS_RUNTIME_PROVIDER_ABI_V1",
        }
        if args.device:
            macros[DEVICE_HEADER] = "HETERIS_KERNEL_ABI_VERSION"

        def wrong_version(source, macro):
            pattern = (r"(?m)^([ 	]*#[ 	]*define[ 	]+" + re.escape(macro) +
                       r"[ \t]+)1([uU]?[ \t]*(?://[^\r\n]*|/[*][^\r\n]*[*]/[ \t]*)?)$")
            replacement, count = re.subn(pattern, r"\g<1>2\g<2>", source)
            if count != 1:
                raise RuntimeError("version probe no longer matches canonical header: " + macro)
            return replacement

        for name, macro in macros.items():
            work = bad / macro
            headers = work / "include"
            shutil.copytree(sdk, headers, dirs_exist_ok=True)
            header = headers / name
            header.write_text(wrong_version(header.read_text(), macro))
            output = run([*producer_args, "-B", work / "build",
                          "-DHETERIS_ABI_INCLUDE_DIR=" + str(headers)], expected=1)
            if macro + "=1" not in output:
                raise RuntimeError("producer macro mismatch failed for an unrelated reason: " + macro)

        check_install_preparation(run, cache, sdk, guard)
        for config, enabled in cases:
            name = case_name(config, enabled)
            device = device_enabled(config, enabled)
            case = install_root / name
            producer = cache / name / "producer"
            prefix, relocated = case / "original", case / "relocated"
            # A previous accepted relocation is reused as the next install
            # prefix; no recursive deletion or extra source/compiler copy.
            if relocated.exists() and not prefix.exists():
                relocated.rename(prefix)
            run(["cmake", "-S", SOURCE, "-B", producer, "-G", "Ninja",
                 "-DBUILD_TESTING=OFF", "-DCMAKE_BUILD_TYPE=" + config,
                 "-DHETERIS_ABI_INCLUDE_DIR=" + str(sdk), "-DZYNUM_BUILD_STANDALONE=" + ("ON" if enabled else "OFF"),
                 "-DZYNUM_BUILD_DEVICE=" + ("ON" if device else "OFF"),
                 "-DCMAKE_INSTALL_PREFIX=" + str(prefix), "-DCMAKE_INSTALL_LIBDIR=lib64",
                 "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=" + str(guard)])
            run(["cmake", "--build", producer, "--parallel", "2"])
            run(["cmake", "--install", producer])
            if version not in (prefix / "share/cmake/Zynum/ZynumConfig.cmake").read_text():
                raise RuntimeError("source prerelease version lost")
            symbols = run(["nm", "-g", "--defined-only", prefix / "lib64/libzynum.a"])
            if "zynum_resources_create_naive" in symbols or "zynum_resources_destroy_naive" in symbols:
                raise RuntimeError("standalone provider leaked into core")
            if not enabled and ((prefix / "lib64/libzynum-standalone.a").exists() or (prefix / "include/zynum_standalone.h").exists()):
                raise RuntimeError("core-only installation contains standalone artifacts")
            selected = {name: digest for name, digest in hashes.items() if device or name != DEVICE_HEADER}
            manifest = prefix / "share/licenses/zynum/HeterisContractHeaders.sha256"
            expected = sorted(f"{digest}  {name}" for name, digest in selected.items())
            if sorted(manifest.read_text().splitlines()) != expected:
                raise RuntimeError("expected one manifest entry per selected Heteris header")
            for header, digest in selected.items():
                if hashlib.sha256((prefix / "include" / header).read_bytes()).hexdigest() != digest:
                    raise RuntimeError(f"installed Heteris header differs from the selected input: {header}")
            for relative in DEVICE_ARTIFACTS:
                artifact = prefix / relative
                if device and not artifact.is_file():
                    raise RuntimeError(f"missing device artifact: {relative}")
                if not device and artifact.exists():
                    raise RuntimeError(f"device-disabled installation contains artifact: {relative}")
            consumer(case, "consumer-default", prefix)
            consumer(case, "consumer-core", prefix, "core")
            consumer(case, "unknown-required", prefix, "not_a_component", expected=1)
            if enabled:
                consumer(case, "consumer-standalone", prefix, "core;standalone")
            else:
                consumer(case, "missing-standalone", prefix, "standalone", expected=1)
                consumer(case, "optional-missing-standalone", prefix, optional="standalone")
            if args.device:
                if device:
                    consumer(case, "consumer-device", prefix, "device")
                else:
                    consumer(case, "missing-device", prefix, "device", expected=1)
                    consumer(case, "optional-missing-device", prefix, optional="device")
            prefix.rename(relocated)
            if prefix.exists():
                raise RuntimeError("original prefix still available")
            components = "core;standalone" if enabled else "core"
            if device:
                components += ";device"
            consumer(case, "consumer-relocated", relocated, components)
            if device:
                consumer(case, "optional-device-relocated", relocated, optional="device", optional_found=True)
        # These regressions reproduce real discovery failures independently of
        # target generation. Missing optional artifacts also get linked callers.
        selected = install_root / case_name("Debug", True) / "relocated"
        other = install_root / case_name("Release", True) / "relocated"
        optional_artifacts = {
            "standalone": ("lib64/libzynum-standalone.a", "include/zynum_standalone.h"),
        }
        if args.device:
            # Include every header in the device umbrella (CSR, panel,
            # products, GEMM, stencil) and the Heteris device contract.
            optional_artifacts["device"] = DEVICE_ARTIFACTS
        for component, paths in optional_artifacts.items():
            for relative in paths:
                artifact = selected / relative
                saved = artifact.with_name(artifact.name + ".package-probe-saved")
                if not artifact.resolve().is_relative_to(install_root) or saved.exists():
                    raise RuntimeError("unsafe or stale optional-artifact probe")
                label = "missing-" + artifact.name.replace(".", "-")
                artifact.rename(saved)
                try:
                    if component == "standalone":
                        consumer(selected.parent, label + "-default", selected)
                        consumer(selected.parent, label + "-core", selected, "core")
                    consumer(selected.parent, label + "-optional", selected, optional=component)
                    consumer(selected.parent, label + "-required", selected, component, expected=1)
                finally:
                    saved.rename(artifact)

        def find(prefix, components="core"):
            return ('set(Zynum_DIR "' + str(prefix / "share/cmake/Zynum") + '")\n'
                    'find_package(Zynum CONFIG REQUIRED COMPONENTS ' + components + ')\n')

        def probe(label, body, expected=0, diagnostic=""):
            source = install_root / "discovery-probes" / (label + "-source")
            source.mkdir(parents=True, exist_ok=True)
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\nproject(Probe LANGUAGES NONE)\n" + body)
            output = run(["cmake", "-S", source, "-B", source.with_name(label), "-G", "Ninja",
                          "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=" + str(guard)], expected)
            if diagnostic and diagnostic not in output:
                raise RuntimeError("probe did not diagnose the selected condition: " + label)

        def quiet_retry(prefix, next_prefix, diagnostic, components="core", setup="", reset=""):
            return (setup +
                    'set(Zynum_DIR "' + str(prefix / "share/cmake/Zynum") + '")\n'
                    'find_package(Zynum CONFIG QUIET COMPONENTS ' + components +
                    ' PATHS "${Zynum_DIR}" NO_DEFAULT_PATH)\n'
                    'get_property(origin GLOBAL PROPERTY ZYNUM_CORE_CONFIG_DIR)\n'
                    'if(Zynum_FOUND OR TARGET Zynum::core OR TARGET Zynum::standalone OR '
                    'TARGET Zynum::device OR origin OR NOT Zynum_NOT_FOUND_MESSAGE MATCHES "' + diagnostic + '")\n'
                    'message(FATAL_ERROR "Failed lookup leaked targets or lost its diagnostic: ${Zynum_NOT_FOUND_MESSAGE}")\n'
                    'endif()\n' + reset + find(next_prefix) +
                    'if(NOT TARGET Zynum::core)\nmessage(FATAL_ERROR "Retry lost core")\nendif()\n')

        for label, metadata in (
                ("compiler-target", 'set(CMAKE_C_COMPILER_TARGET foreignarch-unknown-unknown)\n'),
                ("compiler-targets", 'set(CMAKE_C_COMPILER_TARGET x86_64-unknown-unknown)\n'
                                     'set(CMAKE_CXX_COMPILER_TARGET aarch64-unknown-unknown)\n'),
                ("target-system", 'set(CMAKE_SYSTEM_NAME ForeignOS)\n')):
            setup = ('set(saved_os "${CMAKE_SYSTEM_NAME}")\n'
                     'set(saved_slices "${CMAKE_OSX_ARCHITECTURES}")\n'
                     'set(CMAKE_OSX_ARCHITECTURES "")\n' + metadata)
            reset = ('set(CMAKE_SYSTEM_NAME "${saved_os}")\n'
                     'set(CMAKE_OSX_ARCHITECTURES "${saved_slices}")\n'
                     'unset(CMAKE_C_COMPILER_TARGET)\n'
                     'unset(CMAKE_CXX_COMPILER_TARGET)\n')
            probe("mismatched-" + label, quiet_retry(selected, other, "native target ABI", setup=setup, reset=reset))
        if sys.platform == "darwin":
            probe("universal-apple-slices", quiet_retry(
                selected, other, "native target ABI",
                setup='set(CMAKE_OSX_ARCHITECTURES "arm64;x86_64")\n',
                reset='unset(CMAKE_OSX_ARCHITECTURES)\n'))
            # AppleClang honors the explicit -arch slice over the architecture
            # in its default compiler triple. The package follows that slice.
            apple_arches = (
                'if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")\n'
                'set(native_slice arm64)\nset(foreign_slice x86_64)\n'
                'else()\nset(native_slice x86_64)\nset(foreign_slice arm64)\nendif()\n')
            probe("apple-native-slice-foreign-triple", apple_arches +
                  'set(CMAKE_OSX_ARCHITECTURES "${native_slice}")\n'
                  'set(CMAKE_C_COMPILER_TARGET "${foreign_slice}-apple-darwin")\n' + find(selected))
            probe("apple-foreign-slice-native-triple", quiet_retry(
                selected, other, "native target ABI",
                setup=apple_arches + 'set(CMAKE_OSX_ARCHITECTURES "${foreign_slice}")\n'
                'set(CMAKE_C_COMPILER_TARGET "${native_slice}-apple-darwin")\n',
                reset='unset(CMAKE_OSX_ARCHITECTURES)\nunset(CMAKE_C_COMPILER_TARGET)\n'))

        probe("same-prefix-core-then-standalone",
              find(selected) + find(selected, "core standalone") +
              'if(NOT TARGET Zynum::core OR NOT TARGET Zynum::standalone)\n'
              'message(FATAL_ERROR "Repeated discovery lost targets")\nendif()\n')
        conflict = "Zynum target origin conflict"
        probe("two-prefix-core", find(selected) + find(other), 1, conflict)
        for key in ("ZYNUM_NATIVE_ABI", "HETERIS_RUNTIME_PROVIDER_ABI", "INTERFACE_HETERIS_DATA_ABI"):
            probe("mismatched-" + key, find(selected) +
                  "set_property(TARGET Zynum::core PROPERTY " + key + " 2)\n" +
                  find(selected), 1, conflict)
        standalone = ('add_library(Zynum::standalone STATIC IMPORTED)\n'
                      'set_target_properties(Zynum::standalone PROPERTIES IMPORTED_LOCATION "' +
                      str(selected / "lib64/libzynum-standalone.a") +
                      '" INTERFACE_INCLUDE_DIRECTORIES "' + str(selected / "include") +
                      '" INTERFACE_LINK_LIBRARIES Zynum::core)\n')
        probe("foreign-standalone", standalone + find(other, "core standalone"), 1, conflict)
        # Model the complete platform link interface. Each negative probe
        # must differ in the one property it is intended to exercise.
        core_links = "m;pthread" if sys.platform.startswith("linux") else "m"
        for label, target_type, include, location_override, links in (
                ("wrong-core-type", "INTERFACE", other / "include", "", core_links),
                ("wrong-core-include", "STATIC", selected / "include", "", core_links),
                ("wrong-core-configuration", "STATIC", other / "include",
                 ' IMPORTED_LOCATION_RELEASE "' + str(selected / "lib64/libzynum.a") + '"', core_links),
                ("wrong-core-link-interface", "STATIC", other / "include", "", core_links + ";foreign")):
            body = ('add_library(Zynum::core ' + target_type + ' IMPORTED)\n'
                    'set_target_properties(Zynum::core PROPERTIES IMPORTED_LOCATION "' +
                    str(other / "lib64/libzynum.a") + '" INTERFACE_INCLUDE_DIRECTORIES "' +
                    str(include) + '" INTERFACE_LINK_LIBRARIES "' + links + '"' + location_override + ')\n')
            probe(label, body + find(other), 1, conflict)
        if sys.platform.startswith("linux"):
            body = ('add_library(Zynum::core STATIC IMPORTED)\n'
                    'set_target_properties(Zynum::core PROPERTIES IMPORTED_LOCATION "' +
                    str(other / "lib64/libzynum.a") + '" INTERFACE_INCLUDE_DIRECTORIES "' +
                    str(other / "include") + '" INTERFACE_LINK_LIBRARIES m)\n')
            probe("missing-core-pthread", body + find(other), 1, conflict)
        for property_name in ("location", "include"):
            label = "relative-core-" + property_name
            source = install_root / "discovery-probes" / (label + "-source")
            library = str(other / "lib64/libzynum.a")
            include = str(other / "include")
            if property_name == "location":
                library = os.path.relpath(library, source)
            else:
                include = os.path.relpath(include, source)
            body = ('add_library(Zynum::core STATIC IMPORTED)\n'
                    'set_target_properties(Zynum::core PROPERTIES IMPORTED_LOCATION "' +
                    library + '" INTERFACE_INCLUDE_DIRECTORIES "' + include +
                    '" INTERFACE_LINK_LIBRARIES "' + core_links + '")\n')
            probe(label, body + find(other), 1, conflict)
        # Required core artifacts remain mandatory.
        for relative in ("lib64/libzynum.a", "include/heteris_data.h"):
            artifact = selected / relative
            saved = artifact.with_name(artifact.name + ".package-probe-saved")
            if not artifact.resolve().is_relative_to(install_root) or saved.exists():
                raise RuntimeError("unsafe or stale core-artifact probe")
            try:
                artifact.rename(saved)
                label = artifact.name.replace(".", "-")
                probe("missing-core-" + label, find(selected), 1, artifact.name)
                probe("quiet-retry-missing-" + label, quiet_retry(selected, other, "Missing Zynum SDK file"))
                artifact.write_bytes(b"not an archive" if artifact.suffix == ".a" else b"")
                try:
                    probe("quiet-retry-corrupt-" + label,
                          quiet_retry(selected, other, "Invalid Zynum SDK static archive" if artifact.suffix == ".a"
                                      else "Empty Zynum SDK file"))
                finally:
                    artifact.unlink()
            finally:
                saved.rename(artifact)
        for name, macro in macros.items():
            artifact = selected / "include" / name
            original = artifact.read_bytes()
            artifact.write_text(wrong_version(original.decode(), macro))
            try:
                component = "device" if name == DEVICE_HEADER else "core"
                probe("quiet-retry-version-" + macro,
                      quiet_retry(selected, other, macro + "=1", components=component))
                if component == "device":
                    consumer(selected.parent, "optional-device-wrong-kernel", selected, optional="device")
            finally:
                artifact.write_bytes(original)
            artifact.write_bytes(original + ("\n#define " + macro + " 1u\n").encode())
            try:
                probe("quiet-retry-duplicate-" + macro,
                      quiet_retry(selected, other, macro + "=1", components=component))
            finally:
                artifact.write_bytes(original)

        def usage_interface_probe(kind, property_name=None, mode="required"):
            # A real C consumer makes these usage requirements observable at
            # generation/link time if discovery ever stops rejecting them.
            label = kind + "-" + (property_name.lower() if property_name else mode)
            source = install_root / "usage-interface-probes" / label / "source"
            build = source.with_name("build")
            source.mkdir(parents=True, exist_ok=True)
            (source / "foreign-search").mkdir(exist_ok=True)
            (source / "extra.c").write_text("int foreign_source_probe(void) { return 0; }\n")
            main = ("#include <zynum_native.h>\n" +
                    ("#include <zynum_standalone.h>\n" if kind == "standalone" else "") +
                    "int main(void) { zynum_native_context_requirements_v1 r = {0};\n"
                    "if (zynum_native_context_query_v1(&r) != ZYNUM_NATIVE_OK) return 1;\n" +
                    ("zynum_resources p; if (zynum_resources_create_naive(&p) != HETERIS_OK) return 2;\n"
                     "if (zynum_resources_destroy_naive(&p) != HETERIS_OK) return 3;\n"
                     if kind == "standalone" else "") + "return 0; }\n")
            (source / "main.c").write_text(main)
            body = ""
            if mode != "repeat":
                body += ('add_library(Zynum::core STATIC IMPORTED)\n'
                         'set_target_properties(Zynum::core PROPERTIES IMPORTED_LOCATION "' +
                         str(other / "lib64/libzynum.a") + '" INTERFACE_INCLUDE_DIRECTORIES "' +
                         str(other / "include") + '" INTERFACE_LINK_LIBRARIES "' + core_links + '")\n')
                if kind == "standalone":
                    body += ('add_library(Zynum::standalone STATIC IMPORTED)\n'
                             'set_target_properties(Zynum::standalone PROPERTIES IMPORTED_LOCATION "' +
                             str(other / "lib64/libzynum-standalone.a") +
                             '" INTERFACE_INCLUDE_DIRECTORIES "' + str(other / "include") +
                             '" INTERFACE_LINK_LIBRARIES Zynum::core)\n')
                # Mirror the package ABI on the synthetic controls. Each
                # negative probe changes only the selected usage property.
                body += ('include("' + str(other / "share/cmake/Zynum/ZynumTargetABI.cmake") + '")\n'
                         '_zynum_target_abi(Zynum::core core publish)\n')
                if kind == "standalone":
                    body += '_zynum_target_abi(Zynum::standalone standalone publish)\n'
            if property_name:
                values = {
                    "INTERFACE_LINK_LIBRARIES_DIRECT": "foreign_dependency",
                    "INTERFACE_LINK_LIBRARIES_DIRECT_EXCLUDE": "Zynum::" + kind,
                    "INTERFACE_LINK_OPTIONS": "-Wl,--zynum-foreign-probe",
                    "INTERFACE_LINK_DIRECTORIES": str(source / "foreign-search"),
                    "INTERFACE_COMPILE_OPTIONS": "-DZ_FOREIGN_OPTION",
                    "INTERFACE_COMPILE_DEFINITIONS": "Z_FOREIGN_DEFINITION",
                    "INTERFACE_SOURCES": str(source / "extra.c"),
                }
                body += ('set_property(TARGET Zynum::' + kind + ' PROPERTY ' +
                         property_name + ' "' + values[property_name] + '")\n')
            if mode == "repeat":
                body += find(other) + find(other, "core standalone")
                body += ('set(Zynum_DIR "' + str(other / "share/cmake/Zynum") +
                         '")\nfind_package(Zynum CONFIG REQUIRED)\n')
                body += find(other, "core OPTIONAL_COMPONENTS standalone")
                body += find(other, "core standalone")
            elif mode == "default":
                body += ('set(Zynum_DIR "' + str(other / "share/cmake/Zynum") +
                         '")\nfind_package(Zynum CONFIG REQUIRED)\n')
            else:
                components = ("core OPTIONAL_COMPONENTS standalone" if mode == "optional" else
                              "core standalone" if kind == "standalone" else "core")
                body += find(other, components)
            if kind == "standalone":
                body += ('if(NOT Zynum_standalone_FOUND OR NOT TARGET Zynum::standalone)\n'
                         'message(FATAL_ERROR "Installed standalone control unavailable")\nendif()\n')
            body += ("add_executable(usage_interface_probe main.c)\n"
                     "target_compile_features(usage_interface_probe PRIVATE c_std_11)\n"
                     "target_link_libraries(usage_interface_probe PRIVATE Zynum::" + kind + ")\n"
                     "add_test(NAME usage_interface_probe COMMAND usage_interface_probe)\n")
            (source / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.24)\nproject(UsageProbe LANGUAGES C)\n"
                "include(CTest)\n" + body)
            output = run(["cmake", "-S", source, "-B", build, "-G", "Ninja",
                          "-DCMAKE_BUILD_TYPE=Release",
                          "-DCMAKE_PROJECT_TOP_LEVEL_INCLUDES=" + str(guard)],
                         1 if property_name else 0)
            if property_name:
                if conflict not in output or property_name not in output:
                    raise RuntimeError("usage mismatch was rejected for an unrelated reason: " + label)
            else:
                run(["cmake", "--build", build, "--parallel", "2"])
                run(["ctest", "--test-dir", build, "--output-on-failure"])
                commands = run(["ninja", "-C", build, "-t", "commands"])
                if str(other / "lib64/libzynum.a") not in commands:
                    raise RuntimeError("control lost the selected core archive")
                if kind == "standalone" and str(other / "lib64/libzynum-standalone.a") not in commands:
                    raise RuntimeError("control lost the selected standalone archive")
                if any(value in commands for value in ("foreign_dependency", "foreign-search",
                                                       "Z_FOREIGN", "extra.c")):
                    raise RuntimeError("foreign usage leaked into an empty-interface control")

        for kind in ("core", "standalone"):
            for property_name in (
                    "INTERFACE_LINK_LIBRARIES_DIRECT", "INTERFACE_LINK_LIBRARIES_DIRECT_EXCLUDE",
                    "INTERFACE_LINK_OPTIONS", "INTERFACE_LINK_DIRECTORIES", "INTERFACE_COMPILE_OPTIONS",
                    "INTERFACE_COMPILE_DEFINITIONS", "INTERFACE_SOURCES"):
                usage_interface_probe(kind, property_name)
        for kind, mode in (("core", "default"), ("core", "core"),
                           ("standalone", "optional"), ("standalone", "required"),
                           ("standalone", "repeat")):
            usage_interface_probe(kind, mode=mode)
        after = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in inputs.items()}
        if after != hashes:
            raise RuntimeError("canonical Heteris contract changed during qualification")
        if marker.exists():
            raise RuntimeError("forbidden external tool invoked")
    report["status"] = "passed"
    (install_root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Installed package checks passed; report: " + str(install_root / "report.json"))
    return 0

if __name__ == "__main__":
    sys.exit(main())
