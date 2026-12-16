# BLAS Level 1

The [vector core](../../../src/blas/core/vector/operations.zig) normalizes increments
and composes whole calls. The [shared vector kernels](../../../src/blas/kernels/shared/vector)
supply contiguous and fixed-width bodies. See the [CPU kernel contract](README.md#kernel-contracts)
for catalogs, eligibility and fallback.

## Traversal and arithmetic

Preserve positive and negative increments, and zero increments where the operation
allows them. Cover empty vectors and every scalar tail. Keep BLAS index conventions,
including the first logical index on equal `iamax` magnitudes. Retain conjugation,
permitted overlap, non-finite behavior and signed zero.

Copy and swap can move payload bytes when their overlap rules permit it. Choose the
leaf by element size. Swap generally requires disjoint ranges. Interleaved complex
storage can reuse a real leaf for real-alpha scaling or updates when the real-component
traversal is equivalent. Keep the operand category explicit through dispatch and task
descriptors. General complex coefficients, conjugated dots and index or magnitude
reductions require their own semantics.

Independent accumulators shorten reduction dependency chains. Merge them in a fixed
order and test cancellation. Use an overflow-safe norm, such as scaled accumulation.
The shared guarded norm accepts a finite ordinary sum above its length-dependent
underflow floor. Unsafe F32 sums can be recomputed in F64 and unsafe F64 sums use a
scaled route. Contiguous complex norms can use the same contract over real components.

## Retained implementation constraints

- The wide AArch64 ASUM leaf counts real components, including both lanes of complex
  values. Its accumulation width does not extend to IAMAX or other reductions.
- Real AArch64 IAMAX with a sufficiently long positive non-unit stride uses four
  scalar magnitude/index chains. Seed them from the first element and merge ties
  by first logical index. This preserves the scalar treatment of a first-element
  NaN and of later NaNs.
- For large contiguous AArch64 swaps, attempt the existing parallel route before the
  overlapping serial streaming gate. Divide work at whole 128-byte blocks relative
  to the array start, leaving the remainder to the final task. The serial SME leaf
  may align both streams using a predicated prefix when their address residues match.
  Neither path adds a caller alignment requirement.
- Bounded macOS streaming F32 ROT and ROTM retain the streaming leaf and the caller's
  task-zero status behavior. Helpers receive the caller's FPCR and restore their own
  previous FPCR and FPSR afterward. Enabled traps, overlap, non-unit increments and
  unsupported streaming state use the existing fallback.
- F32 SME AXPY initializes independent ZA groups from `y` before the `alpha*x` pass.
  Keep the original zero-plus-`y` and fused multiply-add sequence. F64 retains its
  own schedule.

The [vector profile](../../../src/blas/kernels/shared/vector/tuning.zig) owns length,
width and byte preferences. Wider instructions can lose to a narrower leaf. Verify
the selected path and adjacent tails when vector widths or streaming state change.
See [threading](threading.md) and [tuning](../../performance/tuning.md) for task
ownership and performance acceptance.
