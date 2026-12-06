# User Guide

This layer is for people evaluating or integrating Zynum. It avoids internal
dispatch details unless they affect observable behavior.

## Start Here

| Goal | Read |
| --- | --- |
| Use Zynum as a standalone Zig, C, or C++ dependency | [Standalone guide](../standalone.md) |
| Build the project and run a first program | [`../development_and_usage.md`](../development_and_usage.md) |
| Use the Zig API | [`../development_and_usage.md#typed-zig-api`](../development_and_usage.md#typed-zig-api) |
| Call BLAS from C, C++, or Fortran | [`../fortran_compatibility.md`](../fortran_compatibility.md) |
| Run examples | [`../../examples/README.md`](../../examples/README.md) |
| Understand beta stability | [`../../README.md#stability`](../../README.md#stability) |
| See the planned module roadmap | [`../roadmap.md`](../roadmap.md) |

## User-Facing Contract

- `zynum` provides the `dense`, `grid`, `spectral.chebyshev`, and `execution`
  namespaces in both standalone profiles.
- The CPU C SDK installs `<zynum/cpu.h>` and `zynum_cpu`.
- `zynum-blas` is the BLAS-only Zig package module.
- The installed library is named `zynum_blas`.
- Standard BLAS and CBLAS ABI symbols keep their conventional names.
- `ZYNUM_MAXIMUM_THREADS` caps worker concurrency. Dynamic builds also support
  `ZYNUM_MAX_ISA` for a safe instruction-set downgrade; see the architecture guide.

Avoid depending on files under `src/blas/core/`, `src/blas/kernels/`, or
`src/blas/core/matrix_matrix/` from downstream projects. Those are implementation details
during the beta line.
