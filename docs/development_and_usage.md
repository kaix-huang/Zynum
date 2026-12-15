# Development and usage

This guide covers the full development checkout. For downstream application
setup, stage the standalone package and use its public guide.
[Standalone package](standalone.md) · [User guide](users/README.md)

## Native RuntimeProvider SDK (in development)

The default reference profile builds without an external SDK. The
development-only integrated profile requires
`-Dexecution-profile=integrated_native` and the Heteris contract headers.
Supply an explicit absolute include path with `-Dheteris-include` or
`ZYNUM_HETERIS_INCLUDE`. When both are set they must resolve to the same
path. In a split Data/resource SDK use `-Dheteris-data-include` or
`ZYNUM_HETERIS_DATA_INCLUDE` for the Data headers. Use the same paths in
nested builds. The integrated graph must reject missing or incompatible
resources. Use `-Dpoison-reference=true` on the integrated graph to catch
references to the legacy owner during compilation. Exercise the missing-SDK
and mismatched-path failures separately. The headers alone support build
checks. To register `test-native-provider-math` and `test-native-runtime-c`,
pass an explicit prebuilt `-Dheteris-runtime-archive`. Keep provider
submission, close and cleanup checks distinct from a header-only build.
[Native provider guide](native_runtime_provider.md#profiles-and-builds)

## Local setup

The private manifest and workflows pin Zig 0.17.0 as their baseline.
The standalone package requires Zig 0.17.1. Record the actual compiler
and use the matching workflow to interpret evidence. Use an external
prefix and caches. Start with the [contributor checks](contributors/README.md#required-checks)
for full validation.

Without a supplied CPU, the ordinary build uses baseline host code plus
runtime-selected kernels. An explicit CPU selects a specialized build
unless `-Ddispatch=dynamic` is also specified. The standalone Zig and
BLAS runtime control recipes are in the [public Zig guide source](../distribution/standalone/repository/docs/users/README.md#choose-a-cpu-build).

- Use `test-dynamic-dispatch` for native automatic and forced-baseline
  selection checks.
- Use an explicit supported native CPU with `test-native-feature` to run
  the official test bodies under that tier. It requires matching host
  architecture, OS, ABI and object format, plus the requested capabilities.
  Treat those results as target correctness, separate from the frozen
  baseline inventory.
- For foreign targets, build or link checks demonstrate toolchain and
  target closure. Measure claimed performance on matching hardware.

### Zig 0.17 migration

Use `debug`, `safe` and `fast` with `-Dtest-optimize`. For optimized test
runs, pair the mode with `--release=safe` or `--release=fast` so test and
library artifacts agree. `small` is outside the frozen test matrix.
Historical ABI observations pinned in `tools/observe_abi_baseline.py`
come from Zig 0.16. Their compiler identity, input hashes and optimization
spelling remain part of their evidence. Capturing a new ABI baseline requires
a separate reviewed observation. The BLAS archive from October 10, 2026
was measured with Zig 0.17.0 and records that version independently.
[ABI observer](../tools/observe_abi_baseline.py) · [Performance archive](performance/README.md#current-data)

## Test inventory

The [inventory](../tools/test_inventory.json) records logical Zig test roots,
ordered compiler-enumerated namesets, environments, applicable modes and native
evidence. Inventory-dependent tests require the exact `-Dcpu=baseline`
query. A native CPU alias, model or feature modifier selects a different
query. A native row without an observation stays pending. Cross-compilation,
emulation and other target classes provide separate evidence.

For POSIX structure-gated foreign compilation and linkage, run
`test-inventory-link` with the declared target and optimize mode under the
sanitized environment from the contributor guide. For the exact native
x86-64 Windows GNU COFF baseline, use
`test-inventory-link-windows-native-smoke`. It compiles and links without
the POSIX structure checker, enumerator or test-body execution. The full
native-matrix checker without `--structure-only` fails while applicable
rows remain pending.

Review the current CI for platform claims. In the historical Windows GNU
smoke, the canonical DLL was checked for 311 manifest exports and
representative exact `daxpy`, `dgemv` and `dgemm` results. Its completion
record detects accidental early exit. ABI parity for all operations, native
inventory enumeration and performance require their own evidence.
[Private CI workflow](../.github/workflows/ci.yml)

### Refresh native evidence

1. Start from exact reviewed CURRENT inventory bytes. Select an explicit
   `--reopen-native-row ROW_ID` for each affected frozen row and review
   the exact updated whole-file and native-projection pins with the runner.
   Keep this operation separate from source-only refresh, protocol refresh,
   log inputs and CURRENT-only checks.
2. Retain the prior frozen rows, bindings and deduplicated complete namesets
   in `retired_native_observations` with the prior CURRENT inventory digest.
   The checker preserves earlier history. Only active rows and bindings can
   drive test expectations.
3. Run the official `test-inventory` enumerators on the native host in every
   applicable mode. A pending root emits the real V2 protocol and returns
   `NativeEnumerationRequired`. Review the compiler-enumerated names and
   register those observations through the checker.
4. Close CURRENT/NEXT through the reviewed publication process, then run
   the test gates on the accepted inventory. Record correctness execution
   separately from enumeration.

Use `python3 -B tools/check_build_inventory.py --refresh-source-derived`
for the separate build-source refresh. Review inventory, checker and runner
state together. Preserve the observations outside the tree and avoid manual
edits to content-addressed IDs. The bounded checkers and code pins establish
repository consistency. Remote execution and signer identity need their own
evidence. [Build inventory checker](../tools/check_build_inventory.py) · [Test inventory checker](../tools/check_test_inventory.py) · [Runner](../tools/test_inventory_runner.zig)

### Focused Python roots

Use the sanitized environment from the contributor guide. These run
tooling, closure and artifact tests independently of performance.

```sh
python3 -B -m unittest discover -s test/abi/baseline -p 'test_*.py'
python3 -B test/abi/baseline/test_abi_artifact_parity.py
python3 -B -m unittest discover -s test/bench -p 'test_*.py'
python3 -B test/build/test_build_inventory.py
python3 -B test/build/test_test_inventory.py
```

## Checked LAPACK/Sparse C and Fortran interface

The separate experimental `zynum_checked` library exposes real Cholesky
factorization and solves plus CSR SpMV through eight checked C names.
Use `zig build install-checked-abi --release=fast` for that library alone
or add `-Dchecked-abi=true` to a full install. The GNU Fortran consumer can
select a compiler through `-Dchecked-gfortran`. This library and the finite
generated LAPACKE, Sparse and FFTW subsets use their own schema and install
steps. They are distinct from the standalone CPU SDK.
[Checked and generated interfaces](interop/README.md) · [Supplemental tests](contributors/README.md#change-paths)

## Typed Zig API

Use `zynum` for the domain namespaces. The compatibility profile
also exports `zynum-blas`, `zynum-lapack` and `zynum-sparse`.
The staged guide and out-of-tree example show the dependency manifests and
typed calls. [Public Zig guide source](../distribution/standalone/repository/docs/users/README.md) · [Example](../examples/zig/README.md)

## Aliasing model

Typed views borrow the caller's storage. The relevant operation owns the
accepted overlap, exact-alias exception and workspace requirements.
[Linear algebra source](../distribution/standalone/repository/docs/users/linear-algebra.md#typed-blas-overlap) · [Architecture](architecture.md)

## Runtime controls

For compatibility thread and ISA controls, use the public Zig guide. For
the teardown contract, follow the explicit shutdown procedure when an
application dynamically unloads BLAS.
[CPU build choices](../distribution/standalone/repository/docs/users/README.md#choose-a-cpu-build) · [Dynamic library teardown](../distribution/standalone/repository/docs/users/c-interfaces.md#unload-the-blas-shared-library)

## Generated files

The contributor recipe regenerates `cblas.h`, `blas.h`, `blas.f90` and the
ABI manifest under `include/zynum/blas`, plus `docs/kernel_coverage.json`.
Change the owning export declarations or kernel descriptors and review the
generated diff. For changes to dispatch packets and adapters, also check
the multiversion generator. Keep experimental and compatibility entries
covered by the corresponding native and forced-path tests.
[Contributor checks](contributors/README.md#required-checks) · [Internal guides](internals/README.md)
