# User guide

## Start here

Use the staged standalone package for a Zig, C or C++ application. It is
independent of the external scientific SDK. From a full development checkout,
follow the [staging guide](../standalone.md) and read the staged `docs/README.md`.
The [public guide source](../../distribution/standalone/repository/docs/README.md)
contains the same reader paths.

| Need | Reference |
| --- | --- |
| Add Zynum to a Zig project or select resources | [Public Zig guide source](../../distribution/standalone/repository/docs/users/README.md) |
| Call dense, grid, Fourier or spectral operations through C | [CPU SDK](../standalone.md#cpu-c-interface) |
| Link a conventional BLAS application | [Fortran and CBLAS ABI](fortran.md) |
| Use an experimental checked or finite generated interface | [Interop in the development checkout](../interop/README.md) |
| Use the external resource provider | [Heteris SDK integration](../native_runtime_provider.md) |
| Start a native GPU session | [GPU guide source](../../distribution/standalone/repository/docs/users/gpu.md) |

## User-facing contract

Use the published Zig module names and installed C headers. Explicit CPU
operations borrow caller-selected execution resources. The default Zig
profile additionally exposes the historical BLAS, LAPACK and sparse
facades. The BLAS compatibility library keeps conventional CBLAS and
Fortran symbols with the published calling conventions. Layout, stride,
aliasing and workspace rules belong to each interface. Internal modules
and dispatch thresholds can change during beta.
