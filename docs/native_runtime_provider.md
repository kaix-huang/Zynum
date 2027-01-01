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
| Complex128 projections | Use `zynum_native_gemm_c128_row_major_cn_v1` for an adjoint times a normal operand and `zynum_native_gemm_c128_tn_v1` for a column-major transpose times a normal operand. Both take interleaved Complex128, finite scalar components, and capacities and leading dimensions in complex elements. |
| Generalized symmetric or Hermitian eigenproblem | For real data choose `zynum_native_generalized_symmetric_eigen_f64_v1` (Jacobi) or `zynum_native_generalized_symmetric_eigen_ql_f64_v1` (Householder reduction and shifted QL). The QL report records iterations, with a limit of 30 per row in total. Lossy block rescaling can return `NONFINITE_ARITHMETIC` on finite inputs. Both paths retain the original-coordinate residual and metric checks and never switch methods on failure. Use `zynum_native_generalized_hermitian_eigen_c128_v1` for complex data. Supply both finite triangles of H and S. Read the ascending eigenvalues and corresponding coefficient columns only after OK, CONVERGED and COMPLETE. |
| Ordered f64 panels | Use `zynum_native_gather_rows_f64_v1` for weighted sums, `zynum_native_accumulate_rows_f64_v1` to update existing rows, or `zynum_native_periodic_stencil_f64_v1` for an axis-0-fastest grid. See [panel layouts and arithmetic](../include/zynum_native.h). |
| Repeated CSR updates | Start with a null handle. Choose `zynum_native_prepare_rows_f64_v1`, `zynum_native_prepare_borrowed_rows_f64_v1`, or `zynum_native_prepare_borrowed_csr_u32_f64_v1` once, then `zynum_native_accumulate_prepared_f64_v1` for each panel. Release with `zynum_native_release_rows_f64_v1` on the same context. |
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

The generalized eigenproblem solvers stage the result and check the original
problem before writing the caller's arrays. Their residual threshold is
`1e-12` and their metric orthogonality threshold is `1e-10`. Numerical
stops can return OK with a nonconverged outcome and unchanged arrays.
Consult the declarations for precision-specific layout and pivot reporting.
[Native C header](../include/zynum_native.h)

For a real symmetric pencil, validation may finish with a conservative
binary64 bound. Orders 65 through 4096 also have a compensated check. It
uses FMA product residuals and TwoSum. The checker reuses the reduced
matrix and Cholesky storage for up to eight columns of `S C` and their
entrywise error bounds. It verifies one triangle of the symmetric Gram
matrix, counting off-diagonal bounds twice in the Frobenius norm. The
portable x86-64 build dispatches this check and the QL arithmetic to
private AVX2/FMA or AVX-512 kernels when the CPU and OS support them.
Both shortcuts require standard rounding and a bounded exponent range. An inconclusive bound goes to the original binary128 check. The
thresholds, output publication rules and solver algorithm stay the same.
