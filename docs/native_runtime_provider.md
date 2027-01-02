# Native RuntimeProvider SDK

Use this interface when the application owns a Heteris CPU RuntimeProvider
and calls Zynum through the C ABI. Zynum borrows the provider for each
admitted operation. The application selects the provider, precision and
data layout. The independent Zig package has its own setup instructions.
[Standalone guide](standalone.md)

## Profiles and builds

For CMake applications, use the installed core package and link the Runtime
selected by the application. The platform's local-native route links
`Zynum::core` and `heteris::runtime`. Build and tune the package using the
[installed CMake package guide](cmake-package.md).

For a direct Zig build, point the integrated profile at the canonical
Heteris headers in an installed prefix. The SDK contains `heteris.h`,
`heteris_runtime_provider.h` and `heteris_data.h`. Building the core
requires the headers and Zig. Static arm64 macOS builds also require
`xcrun nmedit` from Apple's Command Line Tools on the build host. This keeps
compiler support symbols inside their archive member so the host application
continues to use libSystem for ordinary math. The installed archives do not
invoke this tool. Executing against Heteris requires a provider implementation.
Use an external prefix and caches.

```sh
SDK=/absolute/path/to/installed/heteris/include
OUT=/absolute/path/to/external-build
export ZIG_LOCAL_CACHE_DIR="$OUT/cache" ZIG_GLOBAL_CACHE_DIR="$OUT/global"
zig build platform -Dexecution-profile=integrated_native -Doptimize=safe \
  -Dheteris-include="$SDK" --prefix "$OUT/install"
```

For a Heteris source checkout, replace `-Dheteris-include` with the
absolute directory `interfaces/production/public/contracts/resources/include`
inside that checkout and add `-Dheteris-data-include` pointing to
`interfaces/production/public/contracts/data/include`. The forwarding
headers in `abi/include` are rejected. If set, `ZYNUM_HETERIS_INCLUDE` and
`ZYNUM_HETERIS_DATA_INCLUDE` must match their CLI counterparts after
normalization. Use matching environment variables for nested build probes.
The installed headers come from the selected SDK's validated include closure.

To run the integrated tests, add `-Dheteris-runtime-archive` with the
absolute path to the prebuilt Runtime archive and replace `platform` with
`test-native-provider-math test-native-runtime-c`. Match the archive to
the target and SDK. The default build uses [portable CPU dispatch](cmake-package.md).
An explicit `-Dcpu` selects one fixed target. Enable `-Dstandalone=true` to install the
separate explicit compatibility provider.

To run the reference baseline independently, use an external directory
reserved for that profile.

```sh
OUT=/absolute/path/to/external-reference
export ZIG_LOCAL_CACHE_DIR="$OUT/cache" ZIG_GLOBAL_CACHE_DIR="$OUT/global"
zig build test test-lapacke-posv test-checked-cholesky-lifecycle \
  -Dexecution-profile=reference -Dcpu=baseline -Doptimize=safe \
  -Dtest-optimize=safe --summary all --prefix "$OUT/install"
```

## Context and calls

1. Call `zynum_native_context_query_v1` to obtain the installed library's
   storage size and alignment. Allocate stable storage and initialize it once
   with `zynum_native_context_init_v1`. The initialization call copies the
   required provider and policy descriptor fields and retains the provider.
2. Keep the storage, provider-owned state and implementation image alive until
   close completes and all calls have returned. Use the header's ABI version,
   struct size and reserved-field rules. Keep report storage disjoint from the
   context and all declared backing ranges unless the specific declaration
   says otherwise.
3. Call `zynum_native_context_request_close_v1` to stop admission. Use
   `zynum_native_context_progress_close_v1` to advance close. It can report
   `BUSY`, `WAITING_RESOURCES` or `RELEASE_FAILED`. After a release failure,
   the context retains the token and a later explicit progress call can retry.
   Reclaim storage when close reaches `CLOSED` and all calls have returned.
   The application remains responsible for draining or resetting the Runtime.

Read the status before inspecting the report. Invalid control ranges can
leave the report untouched. A rejected submission leaves output unchanged.
A quiescent execution failure can leave direct output partial or invalid.
Check the reported output state and preserve scratch ownership until the
operation releases it. Zynum propagates resource and execution failures
without replay or switching providers. The header gives the complete contract
for each call. [Native C header](../include/zynum_native.h)

## Choose an operation

| Work | C entry point and contract |
| --- | --- |
| Dense FP64 | Use `zynum_native_gemm_f64_nn_v1` for column-major NN and `zynum_native_gemm_f64_tn_v1` for column-major TN. Select `ZYNUM_NATIVE_ALGORITHM_PORTABLE_GENERIC`. |
| Ordered NN accumulation | Use `zynum_native_gemm_f64_nn_accumulate_v1` to continue a column-major sum across panels. Set alpha to 1 and beta to 0 for the first panel or 1 to resume. |
| FP64 Gram and other row-major TN products | Use `zynum_native_gemm_f64_row_major_tn_ordered_v1` for long reductions or a bounded provider scratch budget. It walks strided inputs in increasing K order with one batch and scratch for task/control records. `zynum_native_gemm_f64_row_major_tn_v1` may pack A through the provider. Eligible long AArch64 products read both panels directly. |
| FP64 ordered row-major TN with spare storage | With `ZYNUM_NATIVE_GEMM_F64_ORDERED_WORK_V1`, use `zynum_native_gemm_f64_row_major_tn_ordered_work_v1`. Pass a writable disjoint `double` array and its capacity in elements before the report. The call borrows it through synchronous return. A short span or `NULL, 0` is valid. Packing never retries a rejected allocation or submission. |
| Complex128 projections | Use `zynum_native_gemm_c128_row_major_cn_v1` for an adjoint times a normal operand and `zynum_native_gemm_c128_tn_v1` for a column-major transpose times a normal operand. Both take interleaved Complex128, finite scalar components, and capacities and leading dimensions in complex elements. |
| Generalized symmetric or Hermitian eigenproblem | For real data use `zynum_native_generalized_symmetric_eigen_f64_v1` (Jacobi), `zynum_native_generalized_symmetric_eigen_ql_f64_v1` (QL), or opt in to parallel phases with `zynum_native_generalized_symmetric_eigen_ql_f64_v2`. Use `zynum_native_generalized_hermitian_eigen_c128_v1` for complex data. Supply both finite triangles of H and S. Read ascending eigenvalues and corresponding coefficient columns only after OK, CONVERGED and COMPLETE. See [eigenproblem verification](#eigenproblem-verification). |
| Ordered f64 panels | Use `zynum_native_gather_rows_f64_v1` for weighted sums, `zynum_native_accumulate_rows_f64_v1` to update existing rows, or `zynum_native_periodic_stencil_f64_v1` for an axis-0-fastest grid. See [panel layouts and arithmetic](../include/zynum_native.h). |
| Repeated CSR updates | Start with a null handle. Choose `zynum_native_prepare_rows_f64_v1`, `zynum_native_prepare_borrowed_rows_f64_v1`, `zynum_native_prepare_borrowed_csr_u32_f64_v1`, or `zynum_native_prepare_borrowed_csr_row16_f64_v1` once, then `zynum_native_accumulate_prepared_f64_v1` for each panel. Release with `zynum_native_release_rows_f64_v1` on the same context. |
| Repeated weighted gathers | Start with a null handle. Prepare with `zynum_native_prepare_gather_f64_v1`, or use `zynum_native_prepare_borrowed_gather_f64_v1` for fixed, caller-owned arrays. Apply `zynum_native_gather_prepared_f64_v1` to each panel. Release with `zynum_native_release_rows_f64_v1` on the same context. |
| Scaled prepared gathers | Use the gather handle with `zynum_native_gather_scaled_prepared_f64_v1`. Supply one FP64 scale per output row. |
| Periodic stencil and prepared scatter | Use `zynum_native_periodic_stencil_accumulate_prepared_f64_v1` with a scatter handle and a coefficient panel of the same width. An optional step descriptor advances a Chebyshev recurrence in the same submission. |
| Recurrence and lane products | Use `zynum_native_periodic_stencil_accumulate_products_f64_v1` with a state-only step and width 4, 8, 16 or 32. Return one or three lane-wise product reductions with the new state in the same submission. |
| Reproducible line products | Use `zynum_native_periodic_stencil_accumulate_line_products_f64_v1` for the same inputs with a fixed merge order across worker counts. |
| Multiple complex series | For an even panel width, use `zynum_native_periodic_stencil_accumulate_series_f64_v1` with a required state-only step and 1–16 finite weighted destinations. Each term adds either the real or imaginary multiple of the new state into a disjoint panel of equal size. Products and sums round separately. |
| Periodic Laplacian | Use `zynum_native_laplacian_periodic_3d_f64_v1` for the seven-point operator on a contiguous orthogonal grid. Axis 2 is fastest. Supply three positive finite inverse squared spacings. The physical kinetic factor and local potential belong to the application. |
| Periodic Poisson solve | Query caller workspace with `zynum_native_periodic_neg_laplacian_query_f64_v1`. Use `zynum_native_periodic_neg_laplacian_solve_f64_v1` and consume the staged solution only after OK, CONVERGED and COMPLETE. |
| Exact finite FP64 sum summary | Use `zynum_native_f64_sum_summary_v1` for enclosures and exact sign without a context or resource provider. The declared backing and the output report must be disjoint. |
| Chebyshev series or raw moments | Provide the recurrence workspace, a guard and a synchronous operator callback. [Spectral contract](internals/native-spectral.md) |

Use `ZYNUM_NATIVE_BORROWED_ROWS_F64_V1` to detect the optional
zero-copy prepared scatter declaration. It accepts the same CSR as the
copying preparation function and performs the full offset and index
validation once. The pinned provider lease contains the fixed-size
handle and preserves the context lifetime. The calling application
owns the CSR arrays and keeps them live, stable and immutable until
successful release. Every application checks writable ranges, including
the output, recurrence destinations, reduction results, report and
provider scratch, against both borrowed arrays. The handle supports the
same prepared scatter, stencil, recurrence, series, window and product
operations as a copied scatter. Term order and arithmetic are preserved.
The copying function remains available for source arrays that must be
changed or disposed of after preparation.

For caller-owned compact CSR, `ZYNUM_NATIVE_BORROWED_CSR_U32_F64_V1`
identifies preparation with independent `uint64_t` offsets, `uint32_t`
columns and FP64 weights. Each term occupies 12 bytes in the source arrays.
The input row count can be at most 2³². All three arrays stay live, stable
and immutable through release. As with interleaved borrowed CSR, preparation
validates the full structure once and retains a fixed-size handle. The
same scatter applications retain ordered accumulation, including duplicate
columns, zero weights and empty rows, at widths chosen for each call.

`ZYNUM_NATIVE_BORROWED_CSR_RUN8_U32_F64_V1` adds independent row offsets
for indices. Pass both `uint64_t` tables to
`zynum_native_prepare_borrowed_csr_run8_u32_f64_v1`. A row with eight
weights per column index expands each base into eight consecutive columns.
A row with one weight per index is ordinary compact CSR. For example,
offsets `[0,8,8,10]`, index offsets `[0,1,1,3]` and indices `[2,5,0]`
select columns 2 through 9, an empty row, then columns 5 and 0. Supply
ten FP64 weights in that order. Run bases need no alignment. This format
saves 28 bytes per eight-column run at a cost of eight bytes per offset
in the second table. Choose it when the source already owns this encoding
or can construct it directly. Keep all four arrays immutable and disjoint
from writable storage through successful release.

`ZYNUM_NATIVE_BORROWED_CSR_ROW16_F64_V1` identifies the independent
`zynum_native_prepare_borrowed_csr_row16_f64_v1` entry point. It uses the
same argument order as compact CSR with `uint16_t` indices. Each term
occupies ten bytes (two for its index and eight for its weight) in the
caller-owned arrays, with one `uint64_t` header per row plus a terminal.
The header encodes three fields:

- Bits 0–30 are the term offset into both the indices and weight arrays.
- Bit 31 selects a two-page row.
- Bits 32–63 supply a `uint32_t` base for an ordinary row, or the number
  of low-page terms for a two-page row.

With the tag clear, decode each source column as `base + index`. With the
tag set, decode the first `count` terms as `index` and the remaining terms
as `65536 + index`. Require `0 < count < row_length` for a tagged row.
Use a base row for a single page. Empty rows have no tag or upper bits.
The offsets start at zero, are nondecreasing, and the terminal header
is exactly `term_count`. The term count is at most 2³¹−1, and the input
row count is at most 2³². Each decoded column must be in range, and every
weight must be finite. For example, headers
`[(90000 << 32), (2 << 32) | (1 << 31) | 3, 7, 7]`, indices
`[1,0,2, 1,0, 2,1]` select columns `[90001,90000,90002]`, then
`[1,0,65538,65537]`, then an empty row. Supply the seven weights in that
order. Neither page requires sorted indices. Duplicate columns and zero
weights retain their original positions.

Keep all three source arrays mutually disjoint, live, stable and immutable
through successful release. Preparation validates the entire encoding once
and retains a fixed-size provider-backed handle; it does not allocate or
copy CSR storage. The scatter applications and W8 continuation retain the
same term arithmetic order and logical row/term task partition as compact
CSR. Use the compact or interleaved entry point for an unrepresentable
source layout; no precision or storage fallback occurs inside preparation.

For many scatter rows with a shared set of input channels, check
`ZYNUM_NATIVE_BORROWED_TILED_SCATTER_F64_V1` before calling
`zynum_native_prepare_borrowed_tiled_scatter_f64_v1`. This optional format
groups adjacent input rows and reuses them across output points. The
caller owns the immutable, disjoint arrays until successful release.
The input has at most 2^32 rows. Different groups may reference
overlapping ranges within the weight pool. Every stored weight must
be finite, including any unused entries.

| Array | Contents |
| --- | --- |
| `boundaries` | Cumulative group, point and weight counts at the start of each tile, followed by the three logical totals. The first triple is zero. |
| `groups` | A triple per group giving its first input row, its input count from 1 to 8 and a positive point count. |
| `row_offsets` | A 16-bit offset within the current output tile for each point. |
| `group_weight_offsets` | Optional physical FP64 pool offsets, one per group. Pass null and zero for a contiguous stream. |
| `weights` | FP64 factors in point, then input order for each group. The length is the physical pool element count. |

Pass array lengths in elements. A table of eight groups uses 24 words in
`groups`. Tile height ranges from 1 to 65,536 rows. The last tile can be
short. Each point adds all inputs of its group, in order, to the selected
output row. Repeated offsets are valid. Keep each row's original contribution
order when converting a matrix, including repeated entries and zero factors.

For example, choose two rows per tile and three output rows. Boundaries
`[0,0,0, 1,2,4, 2,3,5]`, groups `[1,2,2, 0,1,1]`, row offsets
`[1,0,0]` and weights `[2,3,4,5,6]` add `2*x[1] + 3*x[2]` to
output row 1, `4*x[1] + 5*x[2]` to row 0 and `6*x[0]` to row 2.
The optional offsets can repeat or reference overlapping read-only spans,
as long as every group's full weight span fits the supplied physical pool.
All boundary weight counts, including the final count, remain logical terms.
For example, a group using factors `[2,3]` may share the same physical pool
offset with a second group that uses the same factors. Work partitioning
still counts both logical contributions. The panel's arithmetic mode applies
to each individual contribution.
Preparation verifies the tables before admitting the handle. Use the same
prepared accumulation and release calls as for borrowed CSR.

Prepared gathers suit fixed sparse projections applied repeatedly to different
right-hand sides. Preparation copies all index prefixes and weights into one
provider-owned host lease. The caller may reuse or dispose of the source rows
after preparation succeeds. Adjacent rows with the same index address and
length can share indices in groups of four or eight. Other rows are stored
individually. The original term order, duplicate indices and zero weights are
preserved. Input indices use 32-bit storage when the input row range fits and
64-bit storage otherwise. Weight values remain FP64.

For large, stable gathers, `ZYNUM_NATIVE_BORROWED_GATHER_F64_V1` identifies
the optional zero-copy preparation entry point. It validates the index
prefixes once and retains the row descriptors by reference. The caller
keeps the descriptor table and every referenced index and weight prefix
alive, stable and immutable through successful release. The provider lease
stores a context pin and up to two half-open address ranges per row plus the
descriptor table range. Sorting and merging these intervals at preparation
allows each application to test all writable ranges, including provider
scratch and reports, by binary search. Disjoint storage between referenced
ranges remains available to the caller. The lease also retains the task
partition for the task count selected at preparation, using at most one row
boundary per task. Applications with a different task count compute the same
load-balancing partition from the descriptors as needed. The lease does not
retain term copies. The borrowed plan uses the ordinary indexed gather kernels
and supports the same gather and scaled gather calls as the copied plan. The
packed-only locality schedule and SME streaming kernels remain available
through copying preparation.

Each application keeps the prepared input and output row counts fixed, selects
a positive panel width and chooses separate or fused FP64 arithmetic. The
gather computes every output row from positive zero, including empty rows.
Separate arithmetic rounds the multiply and add separately. Fused arithmetic
uses one rounded multiply-add for each ordered term. These are the same
arithmetic contracts as the borrowed row gather. The provider executes
disjoint groups with one submitted batch for nonempty work.

A scaled gather computes the ordered sum and then applies
`(+0 + sum) * scale[row]` to each lane. The scale array is borrowed
through synchronous return and can change between applications.
This preserves the explicit positive-zero reduction and separately
rounded scale product of the two operations.

On x86-64 a prepared gather can retain an extra 16 bytes per group for
locality scheduling. This space belongs to the same provider lease as
the packed indices and weights. Building this schedule requires at least 128 groups
of eight rows, each with at least eight terms, and enough input rows
to reach 16 MiB at width 32. The AVX-512 scaled path uses the schedule
only at widths 8, 16 or 32 when the actual input spans at least 16 MiB.
It changes which groups run together. It preserves the output row
numbers and the order of all terms within each row.

On macOS AArch64, portable integrated builds can select an isolated SME2
object when the CPU also supports FP64 outer products. Streaming gathers
require fused arithmetic, one task, eight shared rows with compact indices
and at least 16 MiB of input at width 8 or 16. Multiple workers keep the
non-streaming path. The worker checks the floating-point environment,
streaming state and operand ranges before publishing a result. To compare
with baseline code, set `ZYNUM_MAX_ISA=baseline` before process startup.

For a combined stencil and scatter, the input is the original grid
panel and the coefficient panel supplies the scatter row values.
Each disjoint output partition evaluates the stencil, adds the sparse
terms in stored order and optionally advances the recurrence.
`ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS` contracts stencil neighbor products
while scatter terms use separate multiply and add. The optional
`zynum_native_panel_step_f64_v1` contains the previous state and may also
contain a series destination. The operation replaces each action value
`y` by `2*y - previous`. With a series destination, it either copies
the updated state or adds the weighted updated state. Weighted series
updates round multiplication and addition separately in every arithmetic
mode. Previous and present series panels each cover the full output extent.
The destination and series must be disjoint from each other and all
reader buffers. The header defines the descriptor and signed-zero
requirements for unweighted steps.

For complex panels, adjacent lanes hold the real and imaginary parts.
The series and window operations take a state-only step and update
1 to 16 disjoint destinations, each the size of the output. A series
term adds a weighted copy of the new state. A window term can read
the previous, current and new states, in that order, using bits 0, 1
and 2 of `active`. Set the matching `imaginary` bit to multiply by `i`
before accumulation. For example, `active = 5` and `imaginary = 4` add
`weights[0] * previous` and then `i * weights[2] * next`. The middle
state is skipped. All three weights must be finite. Products and additions
round separately in every mode. Only the caller schedules groups of
steps and decides when to consume the destinations. No extra state
panel is allocated.

The products operation takes a full seed panel and a finite weight. For
width W it overwrites W sums of `(weight * seed) * next`, or 3*W sums
with two additional W-wide groups for `(weight * next) * current` and
`(weight * next) * next`. Here current is the original input and next is
the updated recurrence state. Multiplication and accumulation round
separately. The step cannot also write a series. All output spans are
disjoint from readers, descriptors and each other. Default floating-point
controls are required on the caller and workers. One provider lease holds
tasks, claims and partial sums. Results are published only after successful
synchronous completion. If a callback fails, the state can be partial.

Task products merge one partial per task. Changing the partition can change
the low bits. Line products use `ny * nz` partials of W or 3W doubles each,
with at most 65,536 lines. The lane sums follow increasing x within each
line, then the contiguous device reduction tree. To reproduce that order,
set `ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS` and `parts = ny * nz` on the GPU.

For a time series split over panels, ordered NN accumulation carries the
prior C through each term in increasing k order. Use
`ZYNUM_NATIVE_PANEL_FUSED` for one FMA per term or
`ZYNUM_NATIVE_PANEL_SEPARATE` to round each multiplication and addition
separately. Choose the corresponding device panel policy on each launch.
For either mode, keep the operand order and default floating-point controls
on all threads. A failed submission can invalidate partial output. Check
the status and call report before advancing the series.

Prepared gather and accumulation handles share the opaque handle type and
release operation. Each handle is valid only for its original operation and
context. Preparation retains the provider lease and pins the context through
release. Keep the handle storage inaccessible to caller writes. Serialize
release against every apply and every alias. Release remains available during
context close and clears the handle slot on success. Prepare and release
submit no compute batch. If index structure or weights change, prepare a new
snapshot explicitly. [Panel contracts](../include/zynum_native.h)

Each nonempty FP64 product uses one provider lease for tasks, control
records and any packed operand. With AArch64 ASIMD and the LLVM backend,
long column-major TN products (K at least 4096, both output dimensions
16 to 64, alpha one and beta zero) use one batch and private slabs of at
most 512 rows per worker. Each slab preserves increasing K order across
panel boundaries. Equivalent row-major TN products with output dimensions
8 to 96 can use the original physical columns without a transpose lease.

Other column-major TN products pack A. For short rotations or A with
up to 256 logical elements, the submitting thread
copies the coefficients into the lease and submits one batch. Other
packed products finish a packing batch before submitting the output
batch. Only workers perform arithmetic. Failure before the output batch
leaves C unchanged. Each nonempty periodic Laplacian application uses
one lease for its task records and submission control, including the
stencil applications inside a Poisson solve. A returned stencil lease must be
disjoint from the caller backing and controls, including unused capacity,
the active admission, the provider binding and the Poisson workspace.

For row-major TN, physical A is `k × m`, B is `k × n`, and C is `m × n`.
A nonempty backing must cover `(k-1)*lda+m`, `(k-1)*ldb+n`, or
`(m-1)*ldc+n` elements respectively. Alpha and beta must be finite.
The call completes IEEE arithmetic even when nonfinite matrix values
propagate into the result. Zero alpha or K skips the input reads. Zero beta
skips the read of old C. Keep writable backing, context and report disjoint
from live operands. The two read-only operands may share backing.

### Ordered FP64 device updates

The [device panel planner](../include/zynum_device_panel.h) exposes
`zynum_device_ordered_axpy_f64_v1`. Supply two or three read-only inputs
and a distinct read-write output. The planner fills a Heteris v1 manifest
and invocation without allocating buffers or submitting work. Keep every
buffer alive through completion. The [kernel contract](users/gpu.md#ordered-fp64-panel-accumulation)
describes the update order, rounding, shapes and matching image entries.

## Eigenproblem verification

The generalized eigensolvers stage the result and check the original problem
before writing the caller's arrays. The residual and metric orthogonality
thresholds are `1e-12` and `1e-10`. An inconclusive binary64 certificate
uses the original binary128 verifier. Numerical failure can return OK with a
nonconverged outcome and unchanged arrays. QL uses Householder reduction and
shifted tridiagonal QL with at most `30*n` shifted steps. Lossy block
rescaling can report `NONFINITE_ARITHMETIC` on finite inputs. See the
[Native C header](../include/zynum_native.h) for layouts and pivot reporting.

### Opt-in parallel real QL

`ZYNUM_NATIVE_PARALLEL_EIGEN_QL_F64_V2` announces the v2 entry point.
It takes exactly the v1 arguments and `zynum_native_generalized_symmetric_eigen_ql_report_v1`.
The QL iteration, eigenpair publication and accuracy thresholds are identical.
The v1 call retains caller-lane execution and never submits a task. Its
existing conservative and compensated certificate paths are unchanged.
The v2 caller performs the same factorization and QL iteration. For orders
65 through 4096 and more than one admitted task, three synchronous batches
solve disjoint ranges of complete four-column RHS panels. The two left solves
are separated by the caller's transpose. The third solves the orthonormal
eigenvectors into the original metric. A scalar tail stays with the final
panel; each column retains its original increasing or decreasing index
order, including zero skips and division. With one admitted task the three
triangular solves stay on the caller.

For independent blocks of order at least 256, v2 may submit buffered
Givens replay batches over row strips. The scalar QL recurrence and its
successful descending rotation chains stay on the caller. Every row
replays those rotations in the original order. Each participating task
may use a private aligned tile within the existing reduction workspace;
when the workspace is too small or the touched range is sparse, it
replays directly. Small batches stay on the caller. A Householder
backtransform may submit one additional batch per sufficiently large
block, partitioned at the native dot-product microgroup boundaries.
Each task retains complete 32-column panels where possible and handles
its remaining columns without splitting a microgroup. All reflectors
for each column run in their original reverse order. No callback
requires another to run simultaneously.

For those orders v2 may also submit one synchronous compensated verification
batch. A task checks panels of up to eight eigenvectors.
The nonzero magnitudes of H, S, the staged eigenvalues and the staged
eigenvectors must lie in `[2^-128, 2^128]` for this certificate. An
ineligible or inconclusive certificate uses the binary128 check on the
caller. Other orders follow the serial verification path.
Compensated FMA product residuals and TwoSum bound the residual and metric
Gram errors. The caller folds the Gram contributions in the serial
panel, row and column order, independently of worker completion order.
The x86-64 build uses AVX2/FMA or AVX-512 proof and QL kernels when
available. For the same build, inputs and default controls, successful
v1 and v2 calls publish the same staged eigenpair bits.

The independent Heteris bridge uses the caller's retained RuntimeProvider,
its existing synchronous bulk callback and admitted scratch budget.
It creates no Runtime or thread pool. Let `L` be the context's effective
parallel limit, bounded by the provider's compute workers, maximum bulk
commands and 64. A nonzero policy `max_parallel_tasks` must be within
that bound and further limits it.
Each submitted batch requests `t = min(L, ceil(n/8))` callbacks. A replay
batch may have fewer participating strips or panels; the remaining
callbacks return without arithmetic. With more than one task, a completed
solve has three triangular batches, at most one replay batch per QL
iteration, at most one reflector batch per connected block and at most
one verification batch. For a successful solve the cumulative counts
are equal, a multiple of `t` if nonzero, and bounded by
`t*(4 + iterations + n)`. The C entry uses at most `30*n` iterations
and only submits for orders 65 through 4096, so callers can also use
`t*(4 + 31*n)` when the iteration count is unavailable on failure.
All attempted batches contribute to the counts; on failure a partially
executed batch need not be a multiple of `t`. Status fields retain the
latest batch's diagnostics. QUIESCENT establishes that every started callback
has completed, even when a later batch was rejected without access. A first
batch rejected without access reports REJECTED and zero callbacks. If no batch
was attempted, the operation reports NOT_SUBMITTED and zero callbacks.
A numerical failure or provider error stops the sequence; no subsequent
batch or output publication occurs.

An admitted, valid solve uses one provider scratch lease. The logical workspace
is `16*ceil((4*n*n+n)/2)` bytes. For orders 65 through 4096, v2 also
budgets its checked batch control and `t` reusable phase descriptors in that
lease, including alignment padding, even when the solve stops before submission.
The verifier reuses the three dead matrix workspaces for the metric products,
their error bounds and the Gram terms. No additional square matrix or
per-worker lease is needed. Control records and phase descriptors add only
linear storage in the admitted task count, independent of the matrix order.
These private sizes can change across builds. The bridge's accounted
allocation includes `alignment - 1` bytes beyond the logical size.

V2 requires the default floating-point controls on the caller and any
phase workers (nearest-even, masked traps and gradual underflow).
The caller is checked before the solve, after scratch acquisition and
before and after each synchronous phase and after lease release. Non-default controls
detected by these checks, or by a worker, return UNSUPPORTED with outcome
NONE. A failure before publication, including a rejected or failed
phase batch, preserves both output arrays. If release changes
the caller controls after publication, the call reports PARTIAL_OR_INVALID
and the eigenpairs must be discarded. An earlier resource or execution
error retains its status, quiescence and fail-stop ownership contract. The provider must preserve
the controls across callbacks. There is no automatic solver or provider
retry.
