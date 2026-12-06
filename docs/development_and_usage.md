# Development And Usage

This guide covers local development, package setup, and public API usage for
Zynum BLAS (`zynum-blas`). Zynum `0.0.1-beta` is suitable for evaluation and
integration but is not a stable 1.0 contract. Depend on public modules and APIs,
not internal source layout or dispatch thresholds.

## Native RuntimeProvider SDK (in development)

The default reference profile builds without an external SDK. To build the
development-only native integration, select `-Dexecution-profile=integrated_native`
and provide a header-only Heteris SDK through `-Dheteris-include` or
`ZYNUM_HETERIS_INCLUDE`. Supply an explicit absolute include path. If both
inputs are present, they must resolve to the same path. A split resource and
Data contract also needs the Data headers through `-Dheteris-data-include` or
`ZYNUM_HETERIS_DATA_INCLUDE`. Use the same header paths in nested builds.
See the [Native RuntimeProvider SDK guide](native_runtime_provider.md) for
integration-specific commands.

## Local Setup

Use Zig 0.17.1 for the standalone package and current local verification.
Repository tooling requires Python 3.10 or newer. Repository validation
rejects inherited environment variables whose names start with `GIT_`.
The [Contributor Guide](contributors/README.md#required-checks) maintains the
development validation sequence. See the [standalone guide](standalone.md)
for staging and installing the portable package.

For a quick local build and dynamic-dispatch correctness check:

```sh
OUT=$(mktemp -d)
env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
  ZYNUM_SMOKE_OUT="$OUT" \
  ZIG_LOCAL_CACHE_DIR="$OUT/child-cache" ZIG_GLOBAL_CACHE_DIR="$OUT/global-cache" \
  sh <<'ZYNUM_SMOKE'
set -eu
zig build test --summary failures --cache-dir "$ZYNUM_SMOKE_OUT/cache" \
  --prefix "$ZYNUM_SMOKE_OUT/install"
zig build --summary failures --cache-dir "$ZYNUM_SMOKE_OUT/cache" \
  --prefix "$ZYNUM_SMOKE_OUT/install"
ZYNUM_SMOKE
```

For native dynamic-dispatch checks, use `zig build test-dynamic-dispatch`;
`zig build test` without `-Dcpu` selects that path plus host tooling smoke tests.
Use explicit `-Dcpu=baseline` for the full canonical inventory suite on a target
with reviewed native evidence, as listed in [Test Inventory](#test-inventory).

Useful target checks:

```sh
env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
  sh <<'ZYNUM_TARGET_CHECKS'
set -eu
zig build -Dtarget=aarch64-macos -Dcpu=apple_m5 --release=fast --summary failures
zig build test-native-feature -Dcpu=native \
  -Dtest-optimize=safe --release=safe --summary failures
zig build test-inventory-link -Dtarget=x86_64-linux-gnu -Dcpu=baseline \
  -Dtest-optimize=safe --summary failures
zig build -Dtarget=x86_64-linux-gnu -Dcpu=x86_64_v3 --release=fast --summary failures
ZYNUM_TARGET_CHECKS
```

On Apple M5, Zig 0.17 resolves `-Dcpu=native` to `apple_m5` with SME, SME2,
and SME2.1 enabled. Use `zig build -Dcpu=native --release=fast` for a local
specialized build; the explicit `apple_m5` command above is useful for
cross-compilation coverage.

Feature-specific build commands provide compile coverage. `test-native-feature`
runs the same official test bodies for an explicit non-baseline profile only
when the target matches the host and the host supports all requested features.
It is native correctness evidence, not frozen inventory evidence. Performance
claims still require measurements on hardware that provides the advertised
feature tier.

### Zig 0.17 Migration

The existing development CI and release workflows still pin Zig 0.17.0,
which is the minimum in the development manifest. The standalone package
manifest and its workflow use Zig 0.17.1. Record the compiler used for each
result. Development build scripts and benchmark metadata use the following
optimization-mode names.

| Previous name | Zig 0.17 name | Build option |
| --- | --- | --- |
| `Debug` | `debug` | Default, or `-Doptimize=debug` |
| `ReleaseSafe` | `safe` | `--release=safe` |
| `ReleaseFast` | `fast` | `--release=fast` |
| `ReleaseSmall` | `small` | `--release=small` |

For correctness runs, pair `-Dtest-optimize=safe` or `fast` with the matching
`--release` option so test modules and library artifacts use the same mode.
The [contributor checks](contributors/README.md#required-checks) show all three
supported test modes. `small` remains a build mode outside the frozen test matrix.

The migration updates reflection and target APIs, array initialization, lazy
build paths, argument forwarding, and C header translation. Complex vector
loads preserve native memory order under the new endian-independent `@bitCast`
semantics, and panel counts use overflow-safe `@divCeil`. Native-only tests
check executor settings at execution time, including cached configurations.
Existing x86 backend workarounds remain where Zig 0.17 still requires them.

On Apple M5, baseline, native-feature, and dynamic-dispatch correctness checks
passed in `debug`, `safe`, and `fast`. Host tooling, C/C++ and Fortran smoke
checks, ABI export checks, and the Zig example also passed. Linux and Windows
cross-build checks establish compile/link coverage; the native inventory gaps
below remain open. Published [performance data](performance/README.md) and
archived ABI observations retain their original Zig 0.16 provenance.

## Test Inventory

Inventory-dependent tests require an exact `-Dcpu=baseline` query. `native`, an
explicit CPU model, and feature modifiers are not inventory queries. Use
`test-native-feature` for correctness on a matching native host; ordinary
`zig build` produces a baseline host with runtime-selected ISA objects. Explicit
`-Dcpu` selects specialization. See [runtime kernel selection](architecture.md#runtime-kernel-selection).

`tools/test_inventory.json` records the supported test surface: logical roots,
ordered compiler-enumerated sets, target applicability, optimize modes, and
native-evidence joins. Official Zig test runners validate it before executing
test bodies. A row without native evidence remains pending; cross-compilation,
emulation, and observations from another target class cannot fill it.

When reviewed source changes require new compiler observations, the controlled
`--reopen-native-row ROW_ID` operation moves an exact frozen native row back to
pending; repeat the option explicitly for each reviewed row. Start from exact
CURRENT inventory, review the exact whole-file and native-projection NEXT
pins, and synchronize the runner before publication. Do not combine reopening
with source-only refresh, protocol refresh/log input or CURRENT-only checking.
Other active native observations are retained. The checker copies the selected
old frozen rows, bindings and deduplicated complete namesets into
`retired_native_observations`, with the SHA-256 of the exact prior CURRENT
inventory bytes. Existing history survives later refreshes unchanged and is
covered by both inventory digest policies. Only active rows and bindings can
supply test expectations. A retired nameset stays in the active section only
while an active row still references it.

Then run the official `test-inventory` enumerators on the applicable native
machine and modes to capture real V2 protocol blocks. Pending rows emit their
protocol and intentionally return nonzero with `NativeEnumerationRequired`;
this is not a passing mathematical test. Register the reviewed real names, close
CURRENT/NEXT through the reviewed publication process, and run the complete
qualification gates afterward.

For a declared foreign target, compile the enumerator graph without claiming
native execution:

```sh
env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
  sh <<'ZYNUM_FOREIGN_LINK'
zig build test-inventory-link -Dtarget=x86_64-linux-gnu -Dcpu=baseline -Dtest-optimize=debug --summary failures
python3 -B tools/check_test_inventory.py --structure-only
ZYNUM_FOREIGN_LINK
```

This ordinary `test-inventory-link` step is POSIX structure-gated. The exact
native x86_64 Windows GNU baseline instead uses
`test-inventory-link-windows-native-smoke`, a compatibility-only compile/link
step that omits the POSIX structure checker and executes no inventory runner or
test body. It does not provide inventory certification, native enumeration, or
correctness evidence.

Zig 0.17 requires fresh compiler observations for each target. The following historical
baseline matrix records the earlier documentation snapshot, not the current
managed inventory. Consult `tools/check_test_inventory.py` and its current
reviewed data for present status; do not infer current counts from this table.
It counts one row per logical Zig test root and optimization mode:

| Target | Observed | Pending | Inapplicable | CI coverage |
| --- | ---: | ---: | ---: | --- |
| AArch64 macOS | 66 | 0 | 3 | Inventory-certified baseline correctness; native-feature correctness |
| x86_64 Linux GNU | 0 | 69 | 0 | Baseline compile/link; separate native-feature correctness |
| AArch64 Linux GNU | 0 | 66 | 3 | Baseline compile/link |
| x86_64 Windows GNU | 0 | 69 | 0 | Compatibility compile/link; installed DLL smoke checks |

The three inapplicable rows on each AArch64 target belong to the x86-only
structured-object test root. The historical snapshot had 204 pending rows. Restoring or updating
inventory certification requires reviewing native Zig 0.17 protocol logs;
Zig 0.16 records cannot certify the new compiler. The Linux release artifact
job retains its baseline native inventory gate; consult the current guard and
reviewed native observations before making an artifact qualification claim.

The checker without `--structure-only` is the full native-matrix gate. It exits
nonzero while applicable rows remain pending. Inventory checkers use bounded,
fail-closed file admission and reviewed code pins. These establish repository
consistency, not cryptographic authenticity or proof of remote execution.

GitHub Actions assigns the same-SHA Linux source and test-inventory-security
jobs, together with the Linux/macOS build-inventory-security matrix, as the
authority for inventory and repository-security evidence. Each
inventory-certified target row runs the dedicated
`test-host-tool-smoke` aggregate once before its three optimize-mode tests;
those mode tests explicitly disable host-tool smoke, and link-only rows do not
request it. The Windows x86_64 job first builds the library and probe executables,
checks installed library layout, and verifies the canonical DLL's 311 manifest
export names plus exact deterministic results for representative CBLAS Level 1
`daxpy`, Level 2 `dgemv`, and Level 3 `dgemm` calls through that same loaded DLL.
It then runs the explicit native compile/link smoke in all three optimize modes.
These compatibility smokes do not prove the
semantics of all 311 exports, Fortran compatibility, inventory evidence, native
enumeration, attestation, or performance. The nonce-bound completion record
only detects an accidental early exit; a malicious DLL running on the same
runner with the same permissions could still forge process state, and
adversarial attestation would require an isolated execution boundary. The
structure checker is authoritative for the current native matrix above.

Inventory refresh is a dedicated maintenance operation. Validate the full
candidate, inspect the inventory and checker/runner changes together, and keep
local evidence outside the repository. Do not hand-edit content-addressed IDs
or infer native observations. The build-source refresh entry point is:

```sh
python3 -B tools/check_build_inventory.py --refresh-source-derived
```

For exact schemas, resource limits, publication behavior, and exit statuses,
refer to `tools/check_build_inventory.py`, `tools/check_test_inventory.py`, and
the runner sources. Publication tools must run without an untrusted writer that
shares the publisher's effective filesystem credentials. Preserve any reported
recovery material for offline inspection.

The inventory's Python roots remain directly executable:

```sh
env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" \
  sh <<'ZYNUM_PYTHON_TESTS'
python3 -B -m unittest discover -s test/abi/baseline -p "test_*.py"
python3 -B test/abi/baseline/test_abi_artifact_parity.py
python3 -B -m unittest discover -s bench/tools -p "test_*.py"
python3 -B test/build/test_build_inventory.py
python3 -B test/build/test_test_inventory.py
ZYNUM_PYTHON_TESTS
```

The archived ABI observations and the pinned artifact configuration in
`tools/observe_abi_baseline.py` describe the Zig 0.16 baseline. Their compiler
version, generated-input hashes, and optimization spelling remain part of that
historical evidence. The tests validate that evidence; it must not be relabeled
as a Zig 0.17 artifact observation. A new artifact baseline requires a separate
reviewed capture with the current compiler.

The benchmark-tool discovery command runs controller and parser unit tests; it
does not launch a performance measurement.

## Installation

| Build choice | Behavior |
| --- | --- |
| Default or `-Ddispatch=dynamic` | Baseline host code with separately compiled ISA objects and runtime CPU/OS admission |
| Explicit `-Dcpu=...` with default dispatch | Specialized code for that CPU profile |
| `-Ddispatch=specialized` | No runtime ISA resolver; baseline unless a CPU is specified |
| `-Dthread-limit=N` | Build-time worker ceiling, capped by CPU capacity and stricter runtime limits |

`-Doptimize=fast` takes precedence over the `--release` preset.
Each build targets one architecture, OS, and ABI. For a portable Zig dependency,
pass `.dispatch = "dynamic"` explicitly because Zig forwards a CPU option with
`.target`.

`zig build` installs libraries and compatibility artifacts under `zig-out/`.
ELF and Mach-O use:

- `zig-out/lib/libzynum_blas.dylib`, `libzynum_blas.so`, or platform
  equivalent;
- `zig-out/lib/libzynum_blas.a`.

Windows installs:

- `zig-out/bin/zynum_blas.dll`;
- `zig-out/lib/zynum_blas.lib`, the import library;
- `zig-out/lib/static/zynum_blas.lib`, the static archive.

Native Windows benchmark executables use a shared Win32 DLL loader, including
UTF-8 command-line paths converted to UTF-16 for `LoadLibraryW`. The default
install includes GEMM and Level 1 probes; the structured Level 3 and scalar
rotation probes have explicit `build-*-probe` steps. See
[`common/benchmarking.md`](common/benchmarking.md#native-windows-local-benchmarks)
for the local measurement workflow and its evidence boundary.

Use the library-only install step when probes and benchmarks are unnecessary:

```sh
zig build install-libraries --prefix zig-out/install
```

Windows static consumers must name `lib/static/zynum_blas.lib` explicitly and
must not add `lib/static` to a general library-search path.

Use Zig's standard prefix option for another install location:

```sh
zig build --prefix /tmp/zynum-install
```

BLAS compatibility headers, the Fortran module, ABI manifest, and `pkg-config` file
are installed by default. Disable them when only Zig modules or libraries are
needed:

```sh
zig build -Dcompat-headers=false
```

Query installed C/Fortran flags with:

```sh
PKG_CONFIG_PATH=zig-out/lib/pkgconfig pkg-config --cflags --libs zynum_blas
```

## Checked LAPACK/Sparse C and Fortran Interface

The experimental `zynum_checked` library exposes real Cholesky factor/solve and
CSR SpMV through eight namespaced functions with checked descriptors. Install
only this interface, or include it in the ordinary installation:

```sh
zig build install-checked-abi --release=fast
zig build -Dchecked-abi=true --release=fast
```

Run its supplemental native consumers explicitly:

```sh
zig build test-checked-abi -Dcpu=baseline -Dtest-optimize=safe --release=safe
zig build test-checked-fortran -Dcpu=baseline -Dtest-optimize=safe --release=safe
```

The Fortran step requires GNU Fortran; `-Dchecked-gfortran` selects an installed
compiler. The [checked interface guide](interop/README.md) describes buffer
ownership, numerical failures, installation layout and the eight-function
scope. Its consumers are supplemental to the canonical Zig test inventory.

The [module comparison tools](../bench/modules/README.md) measure real
Cholesky/LU and CSR products in independent processes, including checked-entry
cost and numerical checks. Build and measurement are separate commands;
compilation alone provides no performance evidence.

## Package Imports

Zynum exposes four Zig modules:

- `zynum`: top-level facade with `blas`, `lapack`, and `sparse` namespaces;
- `zynum-blas`: BLAS-only submodule;
- `zynum-lapack`: [checked dense factorizations, solves and decompositions](lapack/README.md);
- `zynum-sparse`: [checked sparse storage, conversion, products and solves](sparse/README.md).

Prefer the explicit namespace from the facade:

```zig
const zynum = @import("zynum");
const blas = zynum.blas;
```

BLAS-only consumers may import the submodule when their build exposes it:

```zig
const blas = @import("zynum-blas");
```

## Using Zynum From Another Zig Project

During beta, a local path dependency lets the consumer and checkout move
together. In `build.zig.zon`:

```zig
.{
    .name = .my_app,
    .version = "0.0.0",
    .minimum_zig_version = "0.17.0",
    .dependencies = .{
        .zynum = .{
            .path = "../Zynum",
        },
    },
    .paths = .{
        "build.zig",
        "build.zig.zon",
        "src",
    },
}
```

In `build.zig`:

```zig
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const zynum_dep = b.dependency("zynum", .{
        .target = target,
        .optimize = optimize,
        .dispatch = "dynamic",
    });

    const exe = b.addExecutable(.{
        .name = "my-app",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "zynum", .module = zynum_dep.module("zynum") },
            },
        }),
    });

    b.installArtifact(exe);
}
```

For a published archive, replace `.path` with the release's `.url` and `.hash`.
Use `zig fetch` to obtain the expected hash for the exact archive.

## Runnable Examples

Examples live under `../examples/`:

- `zig/matrix_multiply.zig` uses the typed Zig API;
- `cblas/dgemm.c` uses CBLAS;
- `fortran/dgemm.f90` uses the generated Fortran module.

```sh
zig build --build-file examples/zig/build.zig run
```

Build the library first for C and Fortran examples, then follow
`../examples/README.md` for compiler and linker commands.

## Typed Zig API

The API uses checked views instead of raw BLAS argument lists:

```zig
const x = try blas.constVector(f64, x_values, .{});
const y = try blas.vector(f64, y_values, .{});

try blas.addScaledVector(.{
    .scale = 2.0,
    .input_vector = x,
    .result_vector = y,
});
```

Matrix operations use explicit dimensions:

```zig
const a = try blas.constMatrix(f64, a_values, .{
    .row_count = 4,
    .column_count = 8,
});
const b = try blas.constMatrix(f64, b_values, .{
    .row_count = 8,
    .column_count = 2,
});
const c = try blas.matrix(f64, c_values, .{
    .row_count = 4,
    .column_count = 2,
});

try blas.matrixMultiply(.{
    .left_matrix = a,
    .right_matrix = b,
    .result_matrix = c,
});
```

The checked public Zig BLAS API validates dimensions, strides, leading
dimensions, storage extent arithmetic, backing capacity, and unsupported
aliasing in every optimization mode, including fast. Unrepresentable storage
extents return `InvalidLength`; short backing slices return `BufferTooSmall`.
Validation errors occur before numerical output writes. The raw-pointer legacy
interfaces and unchecked kernels retain their separate caller-validated contract.

## Aliasing Model

Default output operations require result buffers not to overlap inputs unless
the operation is inherently in place.

- In-place operations such as `scaleVector` allow natural self-aliasing.
- BLAS-shaped vector operations such as `swapVectors`, `copyVector`, and
  `addScaledVector` operate over the shared prefix length.
- `Into` operations such as `scaleVectorInto` require equal input and result
  lengths.
- Workspace APIs such as `matrixMultiplyWithWorkspace` support documented
  overlap with caller-provided temporary storage.

Query required workspace before the operation:

```zig
const workspace_len = try blas.matrixMultiplyWorkspaceLength(.{
    .result_matrix = c,
});
```

The caller keeps workspace alive for the operation's duration.

## C, CBLAS, And Fortran Entry Points

Build the library before consuming generated compatibility files:

```sh
zig build
```

C and C++ include:

```c
#include <zynum/blas/cblas.h>
#include <zynum/blas/blas.h>
```

Link with:

```sh
cc example.c -I zig-out/include -L zig-out/lib -lzynum_blas \
  -Wl,-rpath,zig-out/lib
```

Fortran 2003+ users can compile the generated module:

```sh
mkdir -p build/zynum-blas-mod
gfortran -std=f2008 -J build/zynum-blas-mod \
  -c zig-out/include/zynum/blas/blas.f90 \
  -o build/zynum_blas_fortran.o
```

See `fortran_compatibility.md` for ABI details and complex-value caveats.

## Runtime Controls

Set `ZYNUM_MAXIMUM_THREADS` before the first BLAS call. A positive integer caps usable concurrency;
values above runtime CPU capacity are capped. When unset, Zynum uses runtime
capacity and may choose fewer threads internally.

```sh
unset ZYNUM_MAXIMUM_THREADS
```

Dynamic builds also accept `ZYNUM_MAX_ISA` to cap the instruction-set tier.
For example, `ZYNUM_MAX_ISA=baseline` forces a safe baseline route. It is read
once, never grants unsupported capabilities, and has no effect on specialized
builds. See [runtime kernel selection](architecture.md#runtime-kernel-selection)
for accepted tiers.

Instruction-set selection, SME use, and worker strategy are internal dispatch
decisions. Apple AMX is disabled by default because macOS exposes no public
runtime capability signal for the private instruction set. An explicitly
validated `aarch64-macos` deployment may authorize the route at build time with
`-Dapple-amx=true`; CPU family, ASIMD, and SME feature selections are not AMX
execution proof. Without that authorization, Zynum uses its ordinary fallback
and does not issue an AMX raw opcode. See `common/benchmarking.md` for
comparator variables and reproducibility rules.

## Dynamic BLAS Library Cleanup

Code that loads Zynum BLAS with `dlopen` and later unloads it should call:

```c
void zynum_blas_shutdown(void);
```

`zynum_blas_shutdown_` is also exported for Fortran-style callers. Call the hook
after BLAS-using threads are quiescent and before `dlclose`; it clears the
calling thread's cached workspace and stops shared helper state. Normal process
exit needs no explicit call.

## Extending Zynum

For a public Zig operation, add or reuse checked operands and core semantics,
then expose the operation through the API facades and add focused tests. Keep
public names descriptive and preserve the no-alias/workspace contract.

For an ABI export, update the Fortran or CBLAS source, keep wrappers on
`core/unchecked.zig`, run `zig build generate-headers`, review generated files,
and add ABI and header smoke tests. Do not rename standard BLAS symbols.

For a kernel, define its catalog contract first. Keep architecture capability
and state handling under `src/blas/kernels/arch/<arch>/`; keep shape policy,
planning, packing, workspace, and fallback in shared owners. Prove forced-path
correctness, native execution, state restoration, focused gate boundaries, and
the affected representative sweep before production promotion. See
`architecture.md` and `common/benchmarking.md`.

## Generated Files

Regenerate compatibility files and kernel coverage with:

```sh
zig build generate-headers
zig build generate-kernel-coverage
```

Generated outputs are:

- `include/zynum/blas/cblas.h`;
- `include/zynum/blas/blas.h`;
- `include/zynum/blas/blas.f90`; and
- `docs/kernel_coverage.json`.

If compatibility output changes unexpectedly, inspect the ABI export signatures
first. If kernel coverage changes unexpectedly, inspect the kernel registry and
catalog descriptors.
