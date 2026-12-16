# Contributor guide

Follow the [contribution workflow](../../CONTRIBUTING.md) for source
manifests and submissions. Use Zig 0.17.1 and separate build caches from
the tracked tree. Review the [architecture](../architecture.md) and
[internal guides](../internals/README.md) before changing public interfaces
or moving code across numerical domains.

## Required checks

From the standalone root, format-check the project and exercise both CPU
profiles in Debug, ReleaseSafe and ReleaseFast. Use the
[verification workflow](../../.github/workflows/ci.yml) for the platform
matrix and installed consumers.

```sh
build_root=$(mktemp -d)
export ZIG_LOCAL_CACHE_DIR="$build_root/zig-local"
export ZIG_GLOBAL_CACHE_DIR="$build_root/zig-global"
zig fmt --check build.zig build.zig.zon build src bindings test bench examples tools
python3 -B tools/check_layout.py
for mode in Debug ReleaseSafe ReleaseFast; do
  for profile in true false; do
    zig build test -Dcpu=baseline -Ddispatch=dynamic \
      -Dcompatibility="$profile" -Doptimize="$mode" --summary failures || exit
  done
done
zig build test-public-surface test-public-kernels test-public-blas-edge \
  -Dcpu=baseline -Ddispatch=dynamic -Doptimize=ReleaseFast --summary failures
```

Use `test-dynamic-dispatch` with a native compatibility build to check
automatic and forced-baseline selection. Run the
[standalone Zig consumer](../../examples/zig/README.md) and the
[operator example](../users/README.md#add-a-dependency) after changing public
Zig modules or their resource contracts.

## Check the affected interface

| Change | Additional verification |
| --- | --- |
| Zig views or ownership | Test invalid ranges and overlap in ReleaseFast. Check publication, padding, lifetime and workspace rules. |
| CBLAS or Fortran exports | Compare installed static and shared exports and run relocated callers. [ABI reference](../users/fortran.md) |
| CPU C SDK | Run relocated C11/C++20 consumers and the reference workloads. [SDK guide](../users/c-interfaces.md) · [CPU performance and reference tests](../performance/README.md) |
| BLAS dispatch or tuning | Check forced routes, cutoff boundaries, worker controls and fresh-process timing. [Measurement guide](../performance/README.md) |
| LAPACK and sparse kernels | Check dense residuals, sparse results and resource behavior with `test-bench-modules`. [Worker harness](../../bench/modules/README.md) |
| GPU | Record host contracts, device builds and native execution separately. [GPU guide](../users/gpu.md) |
| Source or binary releases | Check manifest, extraction and relocated installation. [Release checklist](release.md) |

Run `zig build generate-headers generate-kernel-coverage` after updating the
owning declarations or kernel descriptors. Review changes under
`include/zynum/blas` and `docs/kernel_coverage.json`. Changes to dispatched
signatures also update the private protocol and adapters. Verify them with
`zig build check-multiversion`.

## Host tooling

Use Python 3.11 or newer. The host tooling can be checked independently with
`test-build-profiles`, `test-abi-artifact-parity-verifier` and
`test-bench-tools`. On native Linux or macOS, run `test-host-tool-smoke`
with a fresh prefix, C and C++ compilers and optional GNU Fortran. It runs
the tooling and installed static consumer checks. Set `-Dhost-python` and
`-Dbench-python` to select the interpreters for host and benchmark tools.
Run `test-package-archive` separately in a clean
checkout or extracted source package.
