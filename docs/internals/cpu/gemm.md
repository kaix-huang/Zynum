# GEMM and structured Level 3

## Ownership and semantics

The [matrix-product planner](../../../src/blas/core/matrix_matrix/planner.zig) composes
the operation from kernel candidates, bounded workspace, packing, tasks and epilogues.
The [shared matrix-matrix layer](../../../src/blas/kernels/shared/matrix_matrix) owns
reusable traversal, packing and catalog definitions. Architecture wrappers supply
capability and instruction bodies. See the [shared kernel contract](README.md#kernel-contracts).

Every GEMM route implements `C = alpha * op(A) * op(B) + beta * C` within its declared
domain. Empty output needs no update. Zero `k` or `alpha` applies beta without reading
inactive operands. Beta zero stores the result without reading old `C`. Preserve
alias rules, leading dimensions, row-major normalization, conjugation and all M, N and
K remainders. Unit-alpha or zero-beta leaves require a caller-supplied epilogue to
complete the public operation.

The explicit F64 and C128 domain operations have their own arithmetic contracts.
Preserve evaluation order and floating-point controls on the caller and workers.
Check domain eligibility independently of compatibility kernels.

## Ordered binary64 products

The [explicit FP64 planner](../../../src/blas/core/matrix_matrix/explicit_f64.zig)
and the reference planner share [output partitions](../../../src/blas/core/matrix_matrix/task_plan.zig).
Each worker retains the whole K reduction. In column-major coordinates,
packed TN transposes A and packed NT transposes B. Both reuse NN kernels.
The [direct NT kernel](../../../src/blas/kernels/shared/matrix_matrix/ordered_nt.zig)
reads the original strides and needs no packing space. The task records
and any packed operand share one scratch lease until all work completes.

The ordered NT entry with caller workspace can stage AVX-512F/FMA
panels for long overwrite products. It requires normal worker controls,
alpha one and beta zero. An output task owns one disjoint slice, laid out
as consecutive strips of 24 rows of A and 8 rows of B per depth step.
The right and bottom fringes use the direct kernel, so partial panels
need no padded inputs. Each output carries its exact FMA prefix between
depth slabs. Worker flags and original operands remain available for a
whole-task scalar replay on NaN. The planner accepts an empty or short
slice and keeps direct execution available. Tile sizes and packing thresholds are internal tuning parameters.

On Apple silicon, [direct NT](../../../src/blas/kernels/arch/aarch64/matrix_matrix/sme_nt.zig)
and [wide prepared products](../../../src/blas/kernels/arch/aarch64/matrix_matrix/sme_rotate.zig)
share an [SME calling convention](../../../src/blas/kernels/arch/aarch64/asm/streaming_panel.zig)
and [rounding checks](../../../src/blas/kernels/arch/aarch64/matrix_matrix/ordered_proof.zig).
They require default worker controls, free streaming state and eight binary64
lanes. For a wide rotation, SME2 reads four transposed slices of B together
and applies the four outer products in order. A partial group uses one slice
at a time. If the inexact flag is clear, a rounded scalar prefix or a bound on all
integer partial sums must establish its final value. An inconclusive check in
direct NT replays the same increasing-K calculation from +0. This is safe only
for the overwrite case. It never resubmits work to the provider.

## Real and complex plans

[Packed SIMD](../../../src/blas/kernels/shared/matrix_matrix/packed_simd.zig) shares the
fixed-width packed-B loop and delegates geometry and instruction selection to its wrappers.
Choose direct strided access, bounded materialization or a native packed layout for
transposed inputs. An NN leaf can serve a transpose only through a plan that represents
the transformed operand and retains a total fallback. Use the shared
[epilogue](../../../src/blas/kernels/shared/matrix_matrix/epilogue.zig) for common
alpha and beta handling.

Pack when panel reuse pays for copying, padding and allocation. Obtain required storage
before changing `C` and define every padded lane that a kernel can read. Small panels can
use bounded stack or caller workspace. Vector-edge GEMM uses GEMV-like traversal to avoid
packing while retaining the matrix operation’s shape, leading dimensions and coefficients.

Complex paths include direct interleaved, vector-edge, three-real-product and four-real-product routes. Account for conjugation, plane layout, materialization and recombination
across the whole call. A real subproduct speedup can disappear in the surrounding steps.
The portable C128 single-row route can share A loads across four neighboring outputs
when B is transposed while preserving each dot product’s reduction order. The incomplete
group uses the scalar tail.

## Structured Level 3

| Family | Ownership and constraints |
| --- | --- |
| SYRK, HERK, SYR2K and HER2K | Write only the stored triangle and apply beta once. Hermitian diagonals remain real. HER2K conjugates alpha for its second product. |
| SYMM and HEMM | Produce general `C` while reading one structured operand. Packing can expand an active panel. Side, triangle and diagonal semantics control that pack. |
| TRMM and TRSM | Update `B` in place. Side, triangle, transpose and diagonal determine traversal. Blocked solves complete diagonal work and trailing updates in dependency order. |

A packed rank update uses two operand panels and a private 64×64 result tile, then commits
the stored triangle. Rank-2k completes both products before commit. Serial workspace is
bounded by 192 KiB. The parallel variant gives up to eight tasks independent buffers and
distributes full tiles separately from thin edge tiles. Rejected parallel admission can
use the serial packed route before any write. If serial workspace is unavailable, use the
portable blocked fallback.

Triangular packing synthesizes a unit diagonal without reading stored diagonal entries.
For alpha zero, clear valid B rows without reading A or old B. TRMM with non-finite
operands in its diagonal tile needs the actual triangular traversal. Multiplication by
explicit dense structural zeros can introduce NaNs absent from the triangular operation.

## Validation focus

Check NN, NT, TN and TT, both layouts, padded leading dimensions, tiny and high K,
vector edges, tile remainders, special coefficients and workspace refusal. Verify
unchanged inputs and guards, and check that only the selected triangle is written.
Confirm the intended executor ran, since a correct result can come from a fallback.
Output and status checks alone do not establish enabled-trap ordering.

Shape preferences live in tuning descriptors. Measure packing, tails and task submission
with the [tuning guide](../../performance/tuning.md) and
[benchmark guide](../../performance/benchmarking.md). See [AArch64](aarch64.md)
and [x86-64](x86_64.md) for architecture constraints.
