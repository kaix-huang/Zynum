# Architecture

Zynum implements numerical operations in Zig. An operation borrows data,
checks its contract and runs on resources selected by its caller. A matrix
view describes a layout. A plan stores reusable work for one algorithm.
Neither represents a general cross-device array.

## Choose an entry point

| You have | Use | Resource owner |
| --- | --- | --- |
| CPU slices and an explicit context | [Zig domains](users/README.md) | The caller supplies storage, scratch and execution resources |
| Existing BLAS code | [Typed Zig](users/linear-algebra.md) or [C and Fortran adapters](users/fortran.md) | The compatibility profile manages its own reference execution path |
| An installed C or C++ client | [CPU SDK](users/c-interfaces.md#cpu-sdk) | The client supplies operands and workspace. The adapter opens and closes a serial context per call |
| A CUDA context, stream and device addresses | [Borrowed launches](users/gpu.md#launch-on-an-existing-stream) | The caller retains every CUDA object through completion |
| A standalone GPU calculation | [Device session](users/gpu.md#open-a-standalone-session) | The explicit session owns one context, stream, module and bounded allocations |

## CPU call path

`src/facades` exposes the selected public profile. All facades refer to one
[core module](../src/zynum.zig) by name. Creating another core instance
would split type identities and execution state. The [CPU SDK](../bindings/cpu)
links to this same implementation.

| Source | Responsibility |
| --- | --- |
| [Scalar arithmetic](../src/blas/scalar.zig) and [numerics](../src/numerics) | Shared real and complex operations, storage ranges, reductions and [execution contracts](../src/numerics/execution) |
| [BLAS](../src/blas) | Typed operands, operation modes, kernels and compatibility ABI |
| [CPU selection](../src/blas/cpu/dispatch.zig) | Select a supported instruction set for BLAS and real panels |
| [Real panels](../src/numerics/real_panels.zig) | Partition right-hand sides by row and submit [tasks](../src/numerics/panel_task.zig) for [indexed operations](../src/sparse/indexed_rows.zig) or [periodic stencils](../src/poisson/periodic_stencil.zig) |
| [lapack](../src/lapack) | Factorizations, solves, inverses and the [dense eigenproblems](../src/lapack/explicit_eigen.zig) exposed as `zynum.eigensolver` |
| [sparse](../src/sparse) and [fft](../src/fft) | Sparse operations and reusable transform plans |
| [patterns](../src/patterns) | Compose callbacks with polynomial, recurrence and Krylov algorithms |
| [poisson](../src/poisson) and [eigensolver](../src/eigensolver) | Periodic grid solvers and internal contour and projected eigenproblem routines |

The checked entry point admits an operation once. Nested operations reuse
that admission. Numerical cores receive validated operands. A pattern can
wrap a user callback or a prepared operation without materializing its matrix.
See [operator patterns](users/patterns.md) for a worked example.

## GPU call path

The [GPU module](../src/gpu/root.zig) is separate from the CPU build.
[Operations](../src/gpu/ops) validate a [standalone session](../src/gpu/standalone)
and select a launch. A caller with CUDA resources can submit a typed argument
tuple directly through [cuda](../src/gpu/cuda). Both paths share the
[launch signatures](../src/gpu/signature.zig).

The [image root](../src/gpu/image.zig) compiles [device kernels](../src/gpu/kernels)
for NVPTX. Host and device import the same [plan definitions](../src/gpu/plan)
for names, geometry and layouts. Plans import neither the driver nor device
intrinsics. A CPU build never loads a CUDA driver. Failed device calls
return errors without switching execution targets or lowering precision.

## Working on the library

Start with [implementation boundaries](internals/README.md). Keep build
registration in [build](../build), independent consumers in [examples](../examples),
correctness checks in [test](../test/README.md) and measurements in
[bench](../bench/README.md). The [contributor checks](contributors/README.md)
verify import direction, document links and numerical behavior.
