# Zynum documentation

Start with the [package guide](../README.md) and the
[typed Zig example](../examples/zig/README.md). Both Zig profiles provide
the domain entry points below. The default profile also provides the
typed compatibility facades and the CBLAS and Fortran installation step.

| Interface | Entry point |
| --- | --- |
| Typed Zig BLAS, LAPACK and sparse operations | Default-profile `zynum`, `zynum-blas`, `zynum-lapack`, and `zynum-sparse` modules |
| Matrix products and generalized eigensolves | `zynum.dense` |
| Periodic Laplacian and Poisson solve | `zynum.grid` |
| Chebyshev series and moments | `zynum.spectral.chebyshev` |
| Caller-selected CPU resources and contexts | `zynum.execution` |
| CBLAS and Fortran BLAS compatibility | [Compatibility installation and examples](../README.md#linux-cblas-and-fortran-examples) |
| CPU C matrix, grid, and spectral operations with caller workspace | [CPU SDK installation](../README.md#cpu-c-interface) |
| Discover and link the installed CPU SDK in CMake | [CMake consumers](../README.md#cmake-consumers) |
| Numerical contract tests for the public Zig interface | `zig build test` |
| Installed CPU SDK numerical checks | [C11 reference suite](../README.md#cpu-reference-workloads) |
| Optional equal-accuracy CPU comparisons | [CPU peer comparisons](../README.md#cpu-peer-comparisons) |

The [standalone verification workflow](../.github/workflows/ci.yml) gives
the Zig profile and optimization matrix and the relocated SDK checks.
The [changelog](../CHANGELOG.md) describes the beta API and packaging
changes.

Read the [license](../LICENSE) and its [companion text](../COPYING) before
redistributing the library or a linked program.
