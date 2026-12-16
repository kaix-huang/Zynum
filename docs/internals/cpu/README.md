# CPU internals

The CPU core owns numerical semantics, operand traversal and whole-operation plans.
The checked Zig facades validate shape, capacity and aliasing before calling it,
including in ReleaseFast. The compatibility ABI adapts calling conventions to the
same core.

[Scalar types](../../../src/blas/types.zig) keep their public Zig names.
[Shared arithmetic](../../../src/blas/scalar.zig) sits beside them so the
isolated BLAS objects and other numerical domains use the same operations.
[BLAS modes](../../../src/blas/core/shared/scalar.zig) decode option bytes.
[Storage checks](../../../src/numerics/storage.zig) compute byte ranges and
column-major extents. The calling interface checks the provider lease against
caller storage before initializing any task.
[Worker floating-point state](../../../src/blas/fp_environment.zig) is shared
by standalone BLAS objects and [solver checks](../../../src/numerics/floating_point.zig).

| Topic | Guide |
| --- | --- |
| Vector operations and reductions | [Level 1](level1.md) |
| Matrix-vector operations and structured storage | [Level 2](level2.md) |
| Packing, epilogues and structured matrix products | [GEMM and Level 3](gemm.md) |
| Resource admission, tasks and worker lifetime | [Threading](threading.md) |
| CPU capacity, affinity and task placement | [Scheduling](scheduling.md) |
| ISA selection and state | [AArch64](aarch64.md) and [x86-64](x86_64.md) |
| Related guides | [Fortran and CBLAS ABI](../../users/fortran.md), [tuning](../../performance/tuning.md) and [benchmarking](../../performance/benchmarking.md) |

## Kernel contracts

The [BLAS kernel contract](../../../src/blas/kernels/contract.zig) and
[coverage catalog](../../kernel_coverage.json) connect semantic kernel IDs to
the implementations that can execute them. A descriptor identifies the operation,
scalar and layout, ISA and architectural state, lifecycle, and eligibility. Eligibility
includes alignment, stride, aliasing, tails, supported coefficients, packing and
workspace. Include the fallback and whether the kernel owns a complete operation or
only a sub-operation. Sub-operations also need output ownership, merge requirements
and any dependency order.

Core planners select routes. Shared kernels own reusable loops and architecture
wrappers own capability checks, instruction selection and state transitions.
Choose kernel IDs by semantics and capability so that a file move or a target
CPU name does not change their meaning.

A route must pass feasibility before the planner considers measured preference.
A declined whole-operation route hands off before touching caller output. If a
sub-operation declines after earlier work succeeded, resume only at that boundary.
Portable code supplies a total fallback for the advertised operation.

## Runtime selection

Dynamic builds keep the baseline resolver separate from ISA objects, without
cross-boundary LTO. The generated argument protocol is private to a build.
[Hardware detection](../../../src/blas/cpu/features.zig) checks target and OS capability.
Specialized builds use compile-time features and omit dynamic tier selection.
Each operation can further restrict a tier by shape, workspace, numerical policy
or execution state. The architecture pages describe the available ceilings.

Build coverage, native correctness and native throughput establish different things.
Use the [tuning process](../../performance/tuning.md) to decide which routes to
retain and the [benchmark guide](../../performance/benchmarking.md) to measure them.
