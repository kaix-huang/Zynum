# Installed CMake package

Zynum's CMake integration installs an independent `Zynum` config package.
It does not require the Scientific Platform superproject package.

Use `Zynum::core` here for an explicit execution context and the Heteris
contract. Applications using conventional CBLAS, LAPACKE or FFTW symbols
can install the separate [Zynum Standard SDK](../bindings/standard/README.md)
from Zig. That serial compatibility library owns its reference context.
CMake checks `ZYNUM_EXECUTION_OWNER` on public dependencies. If a static
wrapper links either implementation privately, use the
[final link check](../bindings/standard/README.md#check-a-static-wrapper)
with CMake 3.30 or later. The versioned C CPU SDK and other conventional
packages are listed in the [foreign-language guide](users/c-interfaces.md).

```sh
cmake -S . -B /external/build/zynum -G Ninja \
  -DHETERIS_ABI_INCLUDE_DIR=/selected/flat-contract-sdk/include \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX=/selected/install/zynum
cmake --build /external/build/zynum
cmake --install /external/build/zynum
```

With CMake 4.5 or newer, Makefiles and Ninja also support
`cmake --build /external/build/zynum --target install_prep/all` in place of the
full build above. This prepares the selected Zig archives for `cmake --install`.
The package checks exercise this path in an empty Makefiles build directory
when Make is available.

The producer requires the selected global Zig 0.17.1 and the canonical Heteris
Data/resource C headers. A flat SDK contains `heteris.h`, `heteris_data.h`
and `heteris_runtime_provider.h`, without source-relative forwarding includes.
A header-only Heteris installation (`-DHETERIS_BUILD_RUNTIME=OFF`,
`-DHETERIS_ENABLE_MPI=OFF`, `-DBUILD_TESTING=OFF`) supplies this `include`
directory. Install the Runtime if your application uses its execution provider.
The existing embedded build may instead obtain canonical inputs from the
owning Heteris target. No additional ABI source copies are maintained in Zynum.

For the CMake producer, Zig 0.17.1 reports its actual native architecture,
operating system and ABI. The CMake compiler target must match. The installed
package records this target in `Zynum_TARGET` and checks the consumer before
creating any imported target. Each archive contains a single architecture.
Use a matching GNU or musl ABI on Linux and a matching GNU or MSVC ABI on
Windows wherever the selected native Zig target supports it. CMake's native
SDK integration does not select a cross-compilation target. Windows
consumers need compiler metadata that identifies the GNU or MSVC ABI. The
native CMake checks described below cover Linux and macOS. Windows native
integration requires separate qualification.

For native arm64 macOS builds, check `xcrun --find nmedit` before configuring
and select a single matching Apple slice. The explicit Apple slice takes
precedence over the architecture in the compiler target. Direct Zig builds with an explicit
arm64 macOS target also need the Apple Command Line Tools. The
[symbol isolation step](native_runtime_provider.md) affects the producer only.
Installed C and C++ consumers can use the normal system linker. The check
distinguishes architecture and ABI families. OS and libc minimum versions
and specialized CPU instruction requirements remain the distributor's
responsibility.

Release uses Zig ReleaseSafe and `ZYNUM_CPU=auto`. The portable x86-64
core selects AVX2/FMA or AVX-512 for real panels when the CPU and OS
support them. The same objects execute ordered FP64 Gram and rotation
products. Other operations keep the baseline target. Before first use,
`ZYNUM_MAX_ISA=baseline` or `x86_avx2_fma` can lower that ceiling.

Use `-DZYNUM_CPU=baseline` to omit ISA objects. An explicit CPU such as
`-DZYNUM_CPU=native` specializes the whole core for compatible hosts.
Use separate build directories and the same `ZYNUM_RELEASE_OPTIMIZE`
(`safe` or `fast`) when comparing targets.

Link the installed core target from the consumer's CMake project.

```cmake
find_package(Zynum CONFIG REQUIRED COMPONENTS core)
target_link_libraries(my_consumer PRIVATE Zynum::core)
```

Omitting components selects only `core`. This target contains the native archive,
installed public headers, the bundled canonical Heteris contracts and, on Unix,
`libm`. It never finds Heteris Runtime, Cargo/Rust, MPI or CUDA. The installed
consumer needs C/C++ tools, not Zig or Rust. An integrated application explicitly
selects and links its resource provider separately; the native context never
constructs a fallback provider.

Build with `-DZYNUM_BUILD_STANDALONE=ON` to install the explicit lightweight
provider archive and header. A consumer then requests `COMPONENTS core standalone`
and links `Zynum::standalone`, which links the same `Zynum::core`. A required
missing or unknown component rejects discovery with a diagnostic. An optional
missing standalone component leaves core usable. Default/core-only discovery
does not create the standalone target even in an installation containing it.
Use a fresh prefix for a clean artifact inventory: installing OFF over an old ON
prefix does not delete artifacts owned by the earlier installation.

For GPU launch planning, configure with `-DZYNUM_BUILD_DEVICE=ON` and a
contract SDK containing `heteris_device_kernel.h`. Request
`find_package(Zynum CONFIG REQUIRED COMPONENTS device)`, link
`Zynum::device` and include `<zynum_device.h>`. Individual headers are available for
GEMM, periodic stencils, CSR panel products, panel updates and weighted
column products. See the [operation table](architecture.md#gpu-execution). The archive has no CUDA
dependency. For [execution](architecture.md#gpu-execution), supply a
matching kernel image and a Heteris CUDA backend.

Archive, header and config destinations follow `GNUInstallDirs`. Package paths
are computed from the installed prefix; no source/build path is exported.
The installed archive is the configuration selected by `cmake --install --config`
(or `CMAKE_BUILD_TYPE` for single-config Ninja). Configurations installed to one
prefix replace that same archive; use separate prefixes to retain both Debug and
Release. Missing or empty required artifacts and archives without a self-contained
static-archive signature reject discovery. A quiet failed lookup leaves imported
targets untouched and permits trying a different installation. Successful
discovery establishes one installation for the build tree.

The source version comes from `build.zig.zon`, currently `0.0.1-beta`. The former
integration-only CMake label was `0.1.0`; it now derives the numeric coordinate
`0.0.1` from that same authority. The numeric coordinate is solely a CMake
comparison coordinate, with no stable-release or future compatibility promise.
The full prerelease string remains `Zynum_VERSION`; range requests and numeric
`EXACT` requests do not imply an exact prerelease match.

Installed `share/licenses/zynum` retains Zynum's LICENSE, COPYING, upstream source
record and Zig MIT notice. Bundled Heteris contracts remain exact copies of the
selected Data, resource and provider headers, plus the device contract
when enabled. The producer and installed package verify a single literal
ABI version 1 declaration in the selected Data and Runtime Provider headers.
The optional device component also requires version 1 of the kernel contract.
A missing or ambiguous declaration or an incompatible version rejects that
component. The `HeterisContractHeaders.sha256` manifest records each
producer input once for provenance. The package checks declarations and
archive format. Full ABI and binary integrity require the installed consumer
and release qualification tests. The selected Heteris source has no separate
top-level license file. Distribution provenance and permissions remain a
separate delivery responsibility.

## Focused checks

From Linux, inspect the plan before executing it:

```sh
python3 integrations/heteris/tests/installed/check_package.py \
  --cache-root /external/cache/zynum-package \
  --heteris-source /selected/original/heteris --plan
python3 integrations/heteris/tests/installed/check_package.py \
  --cache-root /external/cache/zynum-package \
  --heteris-source /selected/original/heteris --run
```

The four Debug/Release and standalone OFF/ON builds exercise C11 and C++20
consumers, the explicit provider lifecycle, x86-64 complex ABI, component
discovery, symbol visibility and relocation under `lib64`. Negative cases
check incompatible compiler targets and Heteris versions at the producer
and installation. Quiet failed lookups are followed by a successful retry.
The harness
checks every installed contract header against its source and requires
exactly one manifest entry per selected header.

Add `--device` to both commands to include the fourth contract header and
test the planner in Debug with standalone and Release without it. These
Linux package checks run without a GPU. Release uses ReleaseSafe.
The parent integration/installed matrix remains required before a milestone.

## Optional artifacts and repeated discovery

An ON installation with a missing standalone archive or header still supports
default/core-only discovery. Requesting standalone as an optional component
sets `Zynum_standalone_FOUND` false and keeps core usable; requiring it rejects
discovery. Core's archive and public contract headers always remain required.

Repeated discovery from the same installation may first load core and later add
standalone. At discovery, existing targets must match the package's declared
static-imported type, absolute archive/include paths and checked configuration
locations. The supported usage-interface consistency checks are:

- `INTERFACE_LINK_LIBRARIES` lists `m` on Unix and also `pthread` on Linux for
  core. Standalone links `Zynum::core`. This resolves references from the Zig
  standard library on Linux systems with a separate pthread library. It does
  not create a worker pool or select a runtime provider.
- `INTERFACE_SYSTEM_INCLUDE_DIRECTORIES`,
  `INTERFACE_LINK_LIBRARIES_DIRECT`, `INTERFACE_LINK_LIBRARIES_DIRECT_EXCLUDE`,
  `INTERFACE_LINK_OPTIONS`, `INTERFACE_LINK_DIRECTORIES`,
  `INTERFACE_COMPILE_OPTIONS`, `INTERFACE_COMPILE_DEFINITIONS` and
  `INTERFACE_SOURCES`: empty for both targets.

A mismatch in this declared contract causes a target-origin diagnostic instead
of silently reusing the target. These checks concern the target presented when
`find_package` selects the package. They neither enumerate all CMake properties
nor prevent a consumer from deliberately modifying targets afterward; they are
package consistency checks, not a security sandbox.

The package harness exercises both missing optional artifacts with real default,
core and optional-component linked callers, required-component rejection, foreign
core/standalone targets and each supported link/compile/source usage mismatch in
real C consumer projects. Linked default/core/optional/required and same-prefix
repeat controls exercise the normal empty interfaces. Its optional `--install-root /external/cache/zynum-package/v2` keeps
installs, consumer builds and logs separate while reusing the source-bound
producer build directories under `--cache-root`. The install root must stay
inside that cache. This allows a previously accepted installed prefix to remain
available to other readers during package repair.

## Use Heteris views with a conventional numerical library

For a serial application using the [Standard SDK](../bindings/standard/README.md)
and Heteris Data, set `-DCMAKE_PREFIX_PATH="$heteris_prefix;$zynum_prefix"`
when configuring the application.

```cmake
find_package(Heteris 0.1 CONFIG REQUIRED COMPONENTS data)
find_package(ZynumStandard 0.0.1 CONFIG REQUIRED COMPONENTS shared)
target_link_libraries(myapp PRIVATE heteris::data ZynumStandard::shared)
```

This combination uses header-only metadata and one execution provider.
Keep the host buffers alive until the final operation or handle release.
For 64-bit sparse indices, use the explicit `mkl_sparse_*_64` calls with
the matching offsets and indices. Dense routines retain their LP64 ABI.
