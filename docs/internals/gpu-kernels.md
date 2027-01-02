# Writing a GPU kernel in Zig

Start with the [public contract](../users/gpu.md). Describe the active spans,
arithmetic order, scratch space and effect of a failed operation before
choosing the number of threads. The host validates ownership and launches
on the caller's stream. The device code owns the arithmetic. Both import
the same [plan definitions](../../src/gpu/plan) for the layout.

Keep CUDA intrinsics in [kernels](../../src/gpu/kernels) and import new
device code from [image.zig](../../src/gpu/image.zig). Declare the launch
tuple in [signature.zig](../../src/gpu/signature.zig), reusing the plan's
symbol and block dimensions. The [image test](../../test/gpu/image.zig)
checks the compiled declarations against the host catalog in both directions.
No host operation needs to import the device implementation.

| Question | Where the answer lives |
| --- | --- |
| Which buffers can overlap? | [Device regions](../../src/gpu/standalone/device.zig) and the domain entry point in [BLAS](../../src/gpu/ops/blas.zig) or [LAPACK](../../src/gpu/ops/lapack.zig) |
| Does a complete GEMM tile fit? | [Tile dimensions and coverage](../../src/gpu/plan/gemm_tile.zig) published by each kernel |
| How many GEMV partial vectors fit in scratch? | [Split count and compile-time launch plan](../../src/gpu/plan/gemv.zig) |
| How many transforms does an FFT block own? | [FFT specialization](../../src/gpu/plan/fft.zig) shared with the [host selector](../../src/gpu/ops/fft.zig) |
| Which system and row does a thread own? | [Batch indexing](../../src/gpu/kernels/lapack/matrix_batch.zig) and the [solve layout](../../src/gpu/plan/solve.zig) |
| Who must execute a collective? | [Warp groups](../../src/gpu/kernels/warp.zig) |
| Which operations can compose? | [Actions and polynomial evaluation](../../src/gpu/ops/patterns.zig) |

## Keep GEMM accumulation in order

The [GEMM plan](../../src/gpu/plan/gemm.zig) selects a 64 × 32 output
tile for complete 16-element K panels when A and B have 16-byte-aligned
addresses and column strides. C needs only scalar alignment. The
[FP32 and FP64 kernels](../../src/gpu/kernels/blas/gemm_aligned.zig)
prefetch the next panel while computing the current one. Each lane
accumulates its outputs in increasing K order. Partial tiles use the
general kernel with the same arithmetic order.

[Host scalar tests](../../src/gpu/plan/scalar.zig) inspect the bits of α
and β. This keeps a subnormal coefficient active even when the host
flushes subnormal operands to zero.

## Choose an FP64 MMA tile

With `.fp64_mma`, complete aligned tiles reuse shared input panels.
For other layouts the planner compares the grid size with the number
of multiprocessors. Narrow results and small grids use one
[warp](../../src/gpu/kernels/blas/mma_warp.zig) per 8 × 16 or 16 × 16
tile. The warp keeps its inputs in registers and discards excess outputs.

On larger grids with both dimensions above 32, four warps share a
[32 × 32 tile](../../src/gpu/kernels/blas/mma.zig). They load the next
16 terms into a second shared panel while computing the current one.
Masked copies use zero valid bytes. Both paths use scalar FMA for the
last one to three K terms.

If the chosen entry is absent from an older image, the launcher uses
its 64 × 64 entry before splitting the grid at the Y limit. Each slice
advances B and C by their respective strides. A failed launch is never
replayed.

## Split a long NT reduction

The [split plan](../../src/gpu/plan/gemm_split.zig) assigns interleaved
four-term groups to independent planes. Shorter reductions use smaller
tiles to expose independent work without writing as many planes. The
partition count is a function of the dimensions, so query scratch space
with the matching planner. The [kernel](../../src/gpu/kernels/blas/gemm_nt_split.zig)
advances each operand once per panel. Even strides and a 16-byte-aligned
base allow paired loads for complete pairs. A tile ending on an odd row
uses single-element loads for that operand. The merge visits each lane's planes
in increasing order before combining the lane totals.

## Factor a batch

The [Cholesky factorization](../../src/gpu/kernels/lapack/cholesky.zig) uses
groups of 8, 16 or 32 lanes. Up to order 16, a lane keeps its entire
row in registers. For larger systems it works on eight columns at
a time. It applies the preceding columns in increasing order, then
updates the rest of the panel after each pivot. These two loops share
the same arithmetic order as a scalar left-looking factorization.

At order 32, a full `f32` square has 1,024 entries. The `f64` path
packs the triangle into 528 entries to keep the shared storage close
to 4 KiB per system in either precision. In the packed layout,
column `j` starts after `j × 32 − j × (j − 1) / 2` entries.
The index of row `i` in that column is therefore
`j × 32 + i − j × (j + 1) / 2`. Adjacent live lanes still address
adjacent values. The entire factor stays private until the final
pivot has succeeded.

## Trace one pivot

Consider solving `L Lᵀ X = B` at order 13 with three right-hand sides.
The host picks the first fitting tile, 16 lanes and four columns.
The same tile defines the kernel name and the device specialization.
Eight systems fit in a 128-thread block. Within one system the first
substitution step has the following layout, using zero-based coordinates.

| Group lanes | Column of X | Rows at step 0 | Rows at step 2 |
| --- | --- | --- | --- |
| 0–3 | 0 | 0–3 | 8–11 |
| 4–7 | 1 | 0–3 | 8–11 |
| 8–11 | 2 | 0–3 | 8–11 |
| 12–15 | Inactive | No RHS loads | No RHS loads |

Lane 6 owns column 1 and rows 2, 6, 10 and 14. Its last row lies outside
the matrix. At forward pivot 9 it reads the numerator from lane 5 and
the diagonal from lane 9. Every lane in column 1 divides the same two
operands. Lane 6 updates row 10 with one ordered fused multiply-add.
Broadcasting both operands keeps the division on a common instruction
path and preserves the requested precision. Lane 12 still loads row 12
of the factor. The mapping for the factor depends only on the system
order, independently of the number of right-hand sides.

The [substitution loop](../../src/gpu/kernels/lapack/cholesky_solve.zig) shares
one traversal between both directions. The direction selects the pivot
order and the two factor indices at compile time. The diagonal lives in
registers. One- and two-column tiles load the strict lower triangle
directly. Wider tiles reuse that triangle in shared memory with one
padding element per column to spread transposed accesses across banks.

## Keep participation and output separate

A group mask names physical lanes in one warp. `Group.read` accepts a
group-relative source. `Group.ballot` returns group-relative bits, so
the first set bit still identifies the first bad pivot when a system
occupies the second half of a warp. All named lanes reach each collective,
including lanes with no active row or column. Guard memory operations
individually. When several groups stage factors in shared memory, the
whole warp reaches one barrier before an absent or failed system can
return. Those groups skip all operand loads and still join the barrier.

A failed factorization can pass its status to the solve on the same
stream. The solve skips that system without reading the factor or RHS.
Otherwise it validates the input, checks the two substitutions and stores
the result only after the group agrees on success. No workspace or
synchronization with the host is needed between these calls.

## Preserve the matrix-vector reduction order

For up to 32 columns, each lane of the original `.tile_tree` has at most
one product. [RegisterTree](../../src/gpu/plan/gemv.zig) assigns one, two
or four lanes to each row. They fold the same subtrees locally, then
exchange only the last partials with warp shuffles. Inactive lanes still
participate. The kernel needs no shared memory or extra workspace.
The [device test](../../test/gpu/device.zig) pads the same input to
33 columns and compares the two paths bit for bit.

## Split a long matrix-vector product

For a matrix with 513 rows and 3,073 columns, an eight-way split uses
4,104 temporary elements. Partition `p` processes columns from
`floor(3073 × p / 8)` up to, but excluding, `floor(3073 × (p + 1) / 8)`.
It writes 513 partials starting at `513 × p`. The last block has one
active row. Every lane still joins the reduction and the barrier.
The finishing kernel sums the eight partials in partition order and
applies the output scaling once.

The public split count, the host launch and the two device exports
share the same Zig enum. Its value gives the workspace multiplier.
The compiler specializes the tile and both entry point names together.
Changing the partition count changes the reduction order, so callers
select it explicitly.

## Reuse sparse rows across columns

The [CSR panel kernels](../../src/gpu/kernels/sparse/csr.zig) preserve
the order of the nonzeros, including repeated columns. Eight rows can
share column indices while keeping their own weights.

For grouped products with 1, 2 or 4 right-hand sides, the planner assigns
one thread to each row and column of the output. A thread peels a single
weight if necessary, then loads aligned pairs and accumulates in order.
An exact legacy grid with one thread per group and column remains valid.
When the grid is too small for individual rows, each thread computes the
eight rows together and reuses the input. Widths 8, 16 and 32 use fixed
strides.

For a grouped product or scaled product with 32 columns, the planner
selects one 128-thread block per group when the average group has at
least 16 indices. Each half warp computes one row with two columns per
lane. Aligned panels share 16 input rows and the corresponding weights
in 5,120 bytes of shared memory. Two barriers protect each tile. A partial
tile runs exactly its remaining terms. The compact launch and panels
whose input or output starts eight bytes off a 16-byte boundary use the
original group mapping. With one group both launch sizes are one block,
so aligned panels take the cooperative path.

For addition and Chebyshev recurrence at those three widths, a thread
updates two adjacent columns if the input, output, bias and any previous
state all start on 16-byte boundaries. Remaining threads exit before
reading the row. Each pair looks ahead four entries and keeps an
independent FP64 FMA chain per column. An 8-byte offset on any one
operand selects the scalar path. Both paths use the same launch ABI.

The separate `add_block8` and `chebyshev_block8` entries take 1×8 block
CSR. Each stored column `q` covers scalar columns `8*q` through `8*q+7`.
Row offsets count blocks. Eight weights stay in encounter order for
each block. Use 16-byte aligned FP64 buffers. At width one, a thread
loads the input in four pairs. At widths 2, 4, 8, 16 and 32, a thread
owns two adjacent right-hand sides and reads eight input pairs. The
grid has `ceil(rows * max(1, width / 2) / 128)` blocks. Each output
retains one serial FMA chain, including repeated blocks.

The fused periodic-stencil Chebyshev step accepts Block8 CSR for an
order-six periodic grid with widths 4, 8, 16 and 32. Width four uses the
matching `zynum_stencil_f64_chebyshev_block8_w4` entry, with one thread
owning two adjacent FP64 pairs and grid `(ceil(nx / 128), ny, nz)`.
The last x block exits before any out-of-range access. The prior
unsuffixed and wider entries retain their names and launch geometry.
Rebuild the CUDA image with the host planner; the C header capability
`ZYNUM_DEVICE_STENCIL_BLOCK8_W4_V1` admits width four.

Each RHS retains the separate computation's diagonal product, positive
then negative fused taps in x/y/z order, division and fused correction,
ordered CSR Block8 weights (including repetitions), then the separate
recurrence finish `2 * sum - previous`. The planner validates the complete
CSR and disjoint output spans. Readers and the matching uploaded CSR
must stay valid through execution. The launch manifest stays unchanged
and the operation needs no extra scratch. The device regression compares complete output bytes
and checks invariance of inputs, including periodic wraps, empty/repeated
rows and a partial final x block.

The raw [launch checks](../../src/gpu/signature.zig) validate the grid,
known byte ranges and alignment without reading device addresses.
Validate offsets, index bounds and complete disjoint allocation ranges
before upload. Raw addresses cannot certify these properties.

A [panel update](../../src/gpu/plan/panel.zig) can exchange adjacent
components before multiplication. Use an even width so no pair crosses
a row boundary. For two equally sized groups of interleaved real and
imaginary components, [column products](../../src/gpu/plan/column_products.zig)
support forward and reverse cross terms with two fields. Preserve the
width, number of partitions and number of fields across both launches.
The second grid has one block per output scalar. The fixed sum tree
avoids atomics and keeps tails independent of scheduling order.
The contiguous policy for one or three fields requires an integral number
of rows per part and accumulates each part over consecutive physical rows.
It uses the same scratch layout and finish tree as striped accumulation.
Choose the partition policy explicitly and hold it fixed when comparing
rounded results across devices.

### Update vectors with device-resident scalars

The [vector plan](../../src/gpu/plan/device_vector.zig) supplies packed
FP64 vector updates with an already resident scalar. Scaled subtraction
computes `fma(-s, x[i], y[i])`, and division uses nearest-even FP64
division. Each thread updates one element. The destination is both read
and written, and all bound regions must be distinct. The caller keeps
the scalar initialized and finite and checks that a divisor is nonzero.
This is useful when iterative algorithms produce one or more scalar
coefficients with a device reduction before updating their vector state.

### Generate signed probes on the device

The [panel kernel](../../src/gpu/kernels/blas/panel.zig) can write a
row-major FP64 panel from one 64-bit stream prefix per column. Use the
same first logical row and prefixes when comparing a single wide
launch with several narrower ones. The row index participates in each
column's deterministic sign selection. The caller provides the four
mixing constants and the positive normalized magnitude. Verify the raw
signs alongside the recurrence. Reversing every sign in a column leaves
its self-correlation unchanged.

### Mix reusable real panels

The [panel plan](../../src/gpu/plan/panel.zig) includes fixed four- and
eight-input FP64 mixes for one to four independent output panels. The
[device implementation](../../src/gpu/kernels/blas/panel.zig) assigns
one thread per packed element. The thread loads each input once and
retains the selected number of output accumulators. Each operand's
coefficient table entry belongs to that output, in increasing input
order. Assignment initializes each accumulator to positive zero;
accumulation loads the existing output. The separate policy rounds each
multiplication and addition independently. The explicit fused policy
rounds a single FP64 fused multiply-add per term. It also supports single
term scale/AXPY, with a positive-zero or existing accumulator respectively.
Do not elide zero coefficients or reassociate the additions. Adjacent-component
swap and squared-norm operations retain the separate policy.

Square and weighted add-norm-square use the same packed geometry and
separate rounding. Raw launches validate effective spans for each input,
coefficient table and output, including pairwise overlap. As with other
raw kernels, the resource owner must verify the allocation identities,
exact panel extents and coefficient lifetime.

## Map a periodic grid

The [stencil plan](../../src/gpu/plan/periodic_stencil.zig) selects a
three-dimensional launch for all three radius-six policies when each dimension is
at least six, the point-lane count fits in 32 bits and both grid y
and z fit in 16 bits. Threads in x cover contiguous lanes of a line.
The [kernel](../../src/gpu/kernels/periodic_stencil.zig) can then wrap
each offset once. Other shapes use a flat 64-bit grid-stride loop and
allow multiple wraps. Both paths keep the requested arithmetic and
neighbor order. Test unequal axes, widths crossing a warp, singleton
axes and the index-width boundary when changing the mapping.

For panels of 8 to 32 lanes, consecutive blocks visit a 16-row y strip
across z when the xy plane holds at least 327,680 doubles and y has at
least 32 rows. A block mapped to an even z plane computes that plane
and its next neighbor. The odd block exits. Each new pair of z inputs
feeds both sums in their original order. The last plane of an odd
depth uses the single-output path. A short final y strip visits each
remaining row once. Measure both the kernel and the full recurrence
before changing the threshold for another device.

### Combine a local stencil with a sparse update

For a radius-six panel with 32 columns, `planBlock8` can combine the
local stencil, a 1×8 block CSR product and a Chebyshev update. Prepare
the amplitudes first. Each of 128 threads handles two columns at one
point, keeps the local value in registers and accumulates the sparse
contribution in the original block and weight order. The final
subtraction rounds separately. This removes one full write and read
of the intermediate panel, or 512 bytes per grid point.

The combined kernel uses one z plane per block. Check its launch with
the same shape limits as the radius-six specialization. Keep the CSR
snapshot used during planning unchanged on the device. Compare all
lanes with the separate stencil and block recurrence, including empty
rows, repeated blocks and a partial final strip.

## Choose an FFT launch

The host first checks both layouts and the disjoint device spans. It
chooses an algorithm using only the length, precision, batch and strides.
The compile-time function `kernel(T, n, variant)` supplies the symbol,
threads and transforms per block. Device exports use the same function.
The inverse flag changes the sign of the phase without changing the grid.

For 129 transforms of length 128, the register kernel owns four transforms
per block. It needs 33 blocks. In the last block only one warp owns valid
data. At length 16, two transforms share each warp. Lanes of absent
transforms participate in every shuffle with zero input and skip stores.
Keep these participation rules in the device code. The host only needs
the number of transforms per block to round the grid up correctly.

## Test a change

1. Run `zig build test-gpu-host test-gpu-bench test-gpu-image gpu-kernels -Doptimize=fast`.
   Test each layout with a full tile, both tails, and a partial final block.
   Check the exported names against the selected launch shapes.
2. Run `zig build test-gpu example-gpu -Doptimize=fast` on a compatible
   device. Compare all output bytes, including padding and failed systems,
   for changes that retain the evaluation order. For alternative reduction
   orders also evaluate a high-precision reference or a scaled residual.
3. Inspect register use, spills, shared memory, shuffles and branches in
   the assembled kernel. A shorter loop can lose throughput when unrolling
   reduces the number of resident warps. Recheck synchronization and
   memory accesses with Compute Sanitizer after changing lane ownership.
4. Measure repeated paired samples using [consistent timing boundaries](../performance/gpu.md).
   Report the device, driver, precision, dimensions, leading dimensions
   and batch sizes. Separate any copies required by an in-place peer
   from the arithmetic. Include small launches and padded inputs.

For additional background see NVIDIA's
[warp shuffle contract](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-shfl-sync)
and [memory access guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html).
The [CUTLASS GEMM design](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_api_3x.html)
and [Triton blocked multiplication tutorial](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
illustrate how layout and scheduling affect data reuse.
