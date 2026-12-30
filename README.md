# Zynum

[![Zig 0.17](https://img.shields.io/badge/Zig-0.17-f7a41d?logo=zig&logoColor=white)](https://ziglang.org/)
[![Beta](https://img.shields.io/badge/status-beta-orange)](#stability)
[![LGPL-3.0-or-later](https://img.shields.io/badge/license-LGPL--3.0--or--later-blue.svg)](LICENSE)

Zynum implements BLAS, LAPACK, sparse operations, FFTs, periodic Poisson
solvers and eigensolvers in Zig. Operator patterns compose matrices,
stencils and user callbacks into polynomial filters and iterative solvers.

This is the full development component. It contains the standalone source
templates, generated compatibility interfaces, execution-provider integration,
and tools for testing and release preparation.

## Quick start

### Zig

Stage the standalone package and run its quick start with Zig 0.17.1.
The [first calculation](docs/users/README.md#run-the-first-numerical-calculation)
walks through matrix multiplication and operator patterns in an isolated
build. For full-checkout builds and architecture-specific validation, use the
development guide. [Source staging](docs/standalone.md#source-and-release-closure) · [Development setup](docs/development_and_usage.md#local-setup)

### C and C++

For an existing LP64 application, build [Zynum Standard](bindings/standard/README.md).
It combines CBLAS, GNU Fortran BLAS and selected GNU Fortran LAPACK,
LAPACKE, FFTW3 and LP64 Sparse BLAS routines.
Check the supported routines and integer widths before switching libraries.
Link a single provider for each symbol.

```cmake
find_package(ZynumStandard 0.0.1 CONFIG REQUIRED COMPONENTS shared)
target_link_libraries(myapp PRIVATE ZynumStandard::shared)
```

Use `mkl_sparse_*_64` in Standard for 64-bit sparse indices alongside
LP64 dense routines. For a sparse-only application, select
[ZynumSparse or ZynumSparseILP64](bindings/sparse/README.md) to match
the integer width of its ordinary `mkl_sparse_*` calls. These packages
and Standard define overlapping names. Choose one per process.
For checked sparse products, caller-owned views and workspace, use
[Zynum CPU](docs/standalone.md#cpu-c-interface) with `<zynum/cpu.h>`.
The [C interface guide](docs/users/c-interfaces.md)
lists the individual packages, targets and supported platforms.

### BLAS compatibility

Use the default standalone profile for conventional CBLAS or Fortran symbols.
The full checkout also provides selected generated numerical interfaces and
a separate checked C/Fortran ABI. [BLAS ABI](docs/users/fortran.md) · [Generated interfaces](docs/interop/README.md)

## Documentation

- [Using the full checkout or standalone package](docs/users/README.md)
- [Development checks and native test inventory](docs/contributors/README.md)
- [Architecture](docs/architecture.md) and [scientific capability map](docs/scientific.md)
- [Heteris provider](docs/native_runtime_provider.md) and [installed CMake package](docs/cmake-package.md)
- [Source staging and release acceptance](docs/standalone.md) · [Release checklist](docs/open_source_release_checklist.md)
- [Support](SUPPORT.md) · [Security](SECURITY.md)

## Performance

See the [performance guide](docs/performance/README.md) for checked
measurement workflows and historical evidence. The Apple M5 BLAS charts
cover the measured October 10, 2026 revision and hardware.
[Level 1](docs/assets/benchmarks/current/level1.svg) · [Level 2](docs/assets/benchmarks/current/level2.svg) · [GEMM](docs/assets/benchmarks/current/gemm.svg)

## Stability

The library is in beta. Pin a source revision and use the published Zig
module names or the installed versioned headers. See the individual
interface guides for their compatibility and validation scope.

## License

[LGPL-3.0-or-later](LICENSE). Distributions include the incorporated
[GPL v3 terms](COPYING).
