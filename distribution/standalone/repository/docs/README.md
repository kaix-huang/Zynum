# Zynum documentation

Start with the [package guide](../README.md) and the
[typed Zig example](../examples/zig/README.md). The domain entry points
below work in the default and explicit-only builds.

| Interface | Entry point |
| --- | --- |
| Typed Zig BLAS, LAPACK and sparse operations | `@import("zynum")` or one of the package modules |
| Matrix products and generalized eigensolves | `zynum.dense` |
| Periodic Laplacian and Poisson solve | `zynum.grid` |
| Chebyshev series and moments | `zynum.spectral.chebyshev` |
| Caller-selected CPU resources and contexts | `zynum.execution` |
| CBLAS and Fortran BLAS compatibility | `zig build install-libraries` |
| CPU C matrix, grid, and spectral operations with caller workspace | `interfaces/production/public/cpu/build.zig` |
| Numerical contract tests for the public Zig interface | `zig build test` |
| Installed CPU SDK numerical checks | [C11 reference suite](../README.md#cpu-reference-workloads) |

Read the [license](../LICENSE) and its [companion text](../COPYING) before
redistributing the library or a linked program.
