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
requires the headers and Zig. Executing against Heteris also requires a
provider implementation. Use an external prefix and caches.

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
| FP64 Gram and other row-major TN products | Use `zynum_native_gemm_f64_row_major_tn_ordered_v1` for long reductions or a bounded provider scratch budget. It walks strided inputs in increasing K order with one batch and scratch for task/control records. `zynum_native_gemm_f64_row_major_tn_v1` stages a full packed A through the provider. |
| Complex128 projections | Use `zynum_native_gemm_c128_row_major_cn_v1` for an adjoint times a normal operand and `zynum_native_gemm_c128_tn_v1` for a column-major transpose times a normal operand. Both take interleaved Complex128, finite scalar components, and capacities and leading dimensions in complex elements. |
| Generalized symmetric or Hermitian eigenproblem | Use `zynum_native_generalized_symmetric_eigen_f64_v1` or `zynum_native_generalized_hermitian_eigen_c128_v1`. Supply both finite triangles of H and S. Read the ascending eigenvalues and corresponding coefficient columns only after OK, CONVERGED and COMPLETE. |
| Ordered f64 panels | Use `zynum_native_gather_rows_f64_v1` for weighted sums, `zynum_native_accumulate_rows_f64_v1` to update existing rows, or `zynum_native_periodic_stencil_f64_v1` for an axis-0-fastest grid. See [panel layouts and arithmetic](../include/zynum_native.h). |
| Repeated CSR updates | Start with a null handle. Call `zynum_native_prepare_rows_f64_v1` once, then `zynum_native_accumulate_prepared_f64_v1` for each panel. Release with `zynum_native_release_rows_f64_v1` on the same context. |
| Periodic Laplacian | Use `zynum_native_laplacian_periodic_3d_f64_v1` for the seven-point operator on a contiguous orthogonal grid. Axis 2 is fastest. Supply three positive finite inverse squared spacings. The physical kinetic factor and local potential belong to the application. |
| Periodic Poisson solve | Query caller workspace with `zynum_native_periodic_neg_laplacian_query_f64_v1`. Use `zynum_native_periodic_neg_laplacian_solve_f64_v1` and consume the staged solution only after OK, CONVERGED and COMPLETE. |
| Exact finite FP64 sum summary | Use `zynum_native_f64_sum_summary_v1` for enclosures and exact sign without a context or resource provider. The declared backing and the output report must be disjoint. |
| Chebyshev series or raw moments | Provide the recurrence workspace, a guard and a synchronous operator callback. [Spectral contract](internals/native-spectral.md) |

Each nonempty FP64 product uses one provider lease for tasks, control
records and any packed operand. Column-major TN packs A. For short
rotations or A with up to 256 logical elements, the submitting thread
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
