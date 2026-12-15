# BLAS Level 2

The [matrix-vector core](../../../src/blas/core/matrix_vector) owns storage traversal,
coefficients and update ordering. The [shared fixed-width layer](../../../src/blas/kernels/shared/matrix_vector/fixed_simd.zig)
reuses contiguous loops across architectures. Describe sub-operation output ownership
and merge requirements using the [shared kernel contract](README.md#kernel-contracts).

| Operation | Natural ownership | Constraint |
| --- | --- | --- |
| No-transpose GEMV | Output row block | Keep rows disjoint across helpers or produce bounded private deltas. |
| Transpose and adjoint GEMV | Output column or dot | Keep reduction and conjugation behavior. |
| GER, GERU and GERC | Matrix column block | Scale one `y` value per column. GERC conjugates the appropriate source once. |
| SYMV and HEMV | Contribution from stored triangle | Each off-diagonal value contributes to two output locations. |
| TRMV and TRSV | Dependency step | Follow the effective triangle and transpose direction for in-place work. |

Preserve CBLAS layout normalization, legal increments and overlaps, complex coefficients
and the real Hermitian diagonal. Banded and packed routes retain their storage. Use a
bounded panel or delta only if its reuse pays for the copy and merge. A triangular unit
diagonal remains unread. Alpha-zero and beta-zero behavior is part of the public
operation. No-transpose GEMV can hold output blocks in registers while traversing
columns. Transpose and adjoint can reuse Level 1 dot leaves when increment,
conjugation, accumulation and tails agree.

## Fused symmetric columns

For supported unit-stride real SBMV, `symmetricAxpyDotUnitReal` loads a band value
once, updates the direct output and forms the reflected dot product. The core owns
beta scaling, diagonal contributions and the final reflected update. A zero direct
coefficient leaves only the dot product. A local overlap refusal uses the unfused
segment in the same column. The enclosing operation may have scaled `y` or finished
earlier columns.

Real SPMV can use the fused column body with a bounded private output delta.
`singlePackedMvUnit` stages the single-task delta, and the multi-task route retains
its existing partition and merge. Keep the packed layout.
The single-task executor checks overlap, extent arithmetic and workspace before
caller output changes. The merge applies beta once. A zero coefficient in a packed
column preserves the scalar `A * 0` behavior for NaN and infinity, while the banded
AXPY update skips that product. Strided and complex calls use their corresponding
portable or selected routes.

## Ordered compact triangular kernels

The experimental real TBSV and TPMV routes preserve stored-triangle traversal and
the original multiply, subtract, add and divide order. TBSV retains signed-zero terms
where needed. TPMV reuses packed offsets and independent ordered accumulators
without contraction or horizontal reassociation. It shares loads across output rows
or packed columns according to transpose mode.

Validate strides, overlap, extent arithmetic and finite input before accepting a
candidate. Stage output privately and commit only after all results pass checks.
TPMV can decline zero or non-finite results. Some vector leaves require normal values.
Workspace has a bounded profile budget. Allocation or numerical refusal falls back
before committing output. Output staging does not establish atomic floating-point
flags or traps.

## Test the composition

The AArch64 aligned single-precision GER panel reuses a loaded 16-row input slice
across columns. A four-column remainder completes an existing task-owned panel and
preserves the `alpha*y` then fused accumulation sequence. Nearby shapes retain the
general vector route.

Check both triangles and layouts, packed and banded boundaries, transpose and
conjugation, signed increments, poisoned unit diagonals, late refusal, output
padding and untouched inputs. The
[matrix-vector tuning profile](../../../src/blas/kernels/shared/matrix_vector/tuning.zig)
owns shape preferences. See the [AArch64 ABI note](aarch64.md#assembly-abi) for the
FCMLA transpose GEMV leaf and [tuning](../../performance/tuning.md) for acceptance.
