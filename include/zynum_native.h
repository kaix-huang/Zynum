/* SPDX-License-Identifier: LGPL-3.0-or-later */
#ifndef ZYNUM_NATIVE_H
#define ZYNUM_NATIVE_H
#include <stdint.h>
#include <heteris_runtime_provider.h>
#ifdef __cplusplus
extern "C" {
#endif
#define ZYNUM_NATIVE_ABI_VERSION 1u
typedef int32_t zynum_native_status;
enum {
 ZYNUM_NATIVE_OK=0, ZYNUM_NATIVE_INVALID_ARGUMENT=1, ZYNUM_NATIVE_UNSUPPORTED=2,
 ZYNUM_NATIVE_VIEW_INVALID=3, ZYNUM_NATIVE_CONTEXT_CLOSING=4, ZYNUM_NATIVE_BUDGET_EXCEEDED=5,
 ZYNUM_NATIVE_OUT_OF_MEMORY=6, ZYNUM_NATIVE_BUSY=7, ZYNUM_NATIVE_CLOSED=8,
 ZYNUM_NATIVE_WOULD_DEADLOCK=9, ZYNUM_NATIVE_PROVIDER_REJECTED=10,
 ZYNUM_NATIVE_EXECUTION_FAILURE=11, ZYNUM_NATIVE_CALLBACK_FAILURE=12,
 ZYNUM_NATIVE_OVERFLOW=13, ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE=14,
 ZYNUM_NATIVE_RELEASE_FAILED=15, ZYNUM_NATIVE_COUNTER_OVERFLOW=16
};
/* Fixed ABI values for policy.algorithm and the report state fields. */
enum { ZYNUM_NATIVE_ALGORITHM_PORTABLE_GENERIC=1 };
enum {
 ZYNUM_NATIVE_RESOURCE_STAGE_NONE=0, ZYNUM_NATIVE_RESOURCE_STAGE_DESCRIPTOR=1,
 ZYNUM_NATIVE_RESOURCE_STAGE_RETAIN=2, ZYNUM_NATIVE_RESOURCE_STAGE_QUERY=3,
 ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_ALLOCATE=4, ZYNUM_NATIVE_RESOURCE_STAGE_SUBMIT=5,
 ZYNUM_NATIVE_RESOURCE_STAGE_SCRATCH_RELEASE=6, ZYNUM_NATIVE_RESOURCE_STAGE_PROVIDER_RELEASE=7,
 ZYNUM_NATIVE_RESOURCE_STAGE_ROLLBACK_RELEASE=8
};
enum { ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED=0, ZYNUM_NATIVE_SUBMISSION_REJECTED=1,
 ZYNUM_NATIVE_SUBMISSION_QUIESCENT=2 };
enum { ZYNUM_NATIVE_OUTPUT_UNCHANGED=0, ZYNUM_NATIVE_OUTPUT_COMPLETE=1,
 ZYNUM_NATIVE_OUTPUT_PARTIAL_OR_INVALID=2 };
enum { ZYNUM_NATIVE_CLOSE_OPEN=0, ZYNUM_NATIVE_CLOSE_CLOSING=1, ZYNUM_NATIVE_CLOSE_BUSY=2,
 ZYNUM_NATIVE_CLOSE_WAITING_RESOURCES=3, ZYNUM_NATIVE_CLOSE_RELEASE_FAILED=4, ZYNUM_NATIVE_CLOSE_CLOSED=5 };
typedef struct zynum_native_report_v1 {
 uint32_t abi_version, struct_size;
 uint32_t resource_stage, submission_state, output_state, close_state;
 int32_t provider_status, execution_status, callback_status, cleanup_status;
 uint64_t callbacks_started, callbacks_completed;
 uint64_t reserved[2];
} zynum_native_report_v1;
typedef struct zynum_native_policy_v1 {
 uint32_t abi_version, struct_size, algorithm, max_parallel_tasks;
 uint64_t reserved[2];
} zynum_native_policy_v1;
typedef struct zynum_native_context_requirements_v1 {
 uint32_t abi_version, struct_size;
 uint64_t bytes, alignment, reserved[2];
} zynum_native_context_requirements_v1;
/* Context storage is caller-owned, stable and initialized exactly once. Keep it
   and the implementation image live through close and every returning API call.
   Borrowed provider/policy descriptors must be valid for initialization. Report
   storage must not overlap Context, descriptors, or mutable mathematical data.
   No function constructs a Runtime, default Context, local pool or allocator. */
zynum_native_status zynum_native_context_query_v1(zynum_native_context_requirements_v1 *out);
zynum_native_status zynum_native_context_init_v1(void *storage, uint64_t bytes,
 const heteris_runtime_provider_v1 *provider, const zynum_native_policy_v1 *policy,
 zynum_native_report_v1 *report);
zynum_native_status zynum_native_context_request_close_v1(void *storage, zynum_native_report_v1 *report);
zynum_native_status zynum_native_context_progress_close_v1(void *storage, zynum_native_report_v1 *report);
/* FP64 column-major NN, checked primitive borrowed buffers. Implementation is
   supplied by the original Core numerical seam; never an adapter-local loop. */
zynum_native_status zynum_native_gemm_f64_nn_v1(void *storage,
 uint64_t m, uint64_t n, uint64_t k, double alpha,
 const double *a, uint64_t a_backing_elements, uint64_t lda,
 const double *b, uint64_t b_backing_elements, uint64_t ldb, double beta,
 double *c, uint64_t c_backing_elements, uint64_t ldc, zynum_native_report_v1 *report);
/* Ordered FP64 column-major NN accumulation. alpha must equal 1; beta
   must equal 0 or 1. Starting from +0 for beta=0 (no C read), or the
   previous C value for beta=1, each output receives A(i,p)*B(p,j) in
   increasing p order. ZYNUM_NATIVE_PANEL_SEPARATE rounds the product
   and add separately; ZYNUM_NATIVE_PANEL_FUSED is one rounded FMA.
   With k=0 the starting value is the result. C padding is untouched.
   Dimensions and leading dimensions are LP64 BLAS integers; capacities
   may exceed INT32_MAX provided complete byte ranges are representable.
   Complete declared C storage is disjoint from A, B and control metadata.
   A and B may overlap. Nonempty output uses one admitted provider
   submission and scratch proportional to task count. Default FP controls
   (nearest-even, masked traps, gradual underflow) are required on the
   submitter and all workers. An incompatible worker skips its partition;
   if the call returns UNSUPPORTED after submission, discard the result. */
zynum_native_status zynum_native_gemm_f64_nn_accumulate_v1(void *storage,
 uint64_t m, uint64_t n, uint64_t k, double alpha,
 const double *a, uint64_t a_backing_elements, uint64_t lda,
 const double *b, uint64_t b_backing_elements, uint64_t ldb, double beta,
 double *c, uint64_t c_backing_elements, uint64_t ldc, uint32_t arithmetic,
 zynum_native_report_v1 *report);
/* FP64 column-major TN: physical A(k,m), B(k,n), C(m,n). A requires
   lda >= k when nonempty. All other borrowing and validation rules match NN. */
zynum_native_status zynum_native_gemm_f64_tn_v1(void *storage,
 uint64_t m, uint64_t n, uint64_t k, double alpha,
 const double *a, uint64_t a_backing_elements, uint64_t lda,
 const double *b, uint64_t b_backing_elements, uint64_t ldb, double beta,
 double *c, uint64_t c_backing_elements, uint64_t ldc, zynum_native_report_v1 *report);
/* FP64 row-major TN: C = alpha*transpose(A)*B + beta*C, physical
   A(k,m), B(k,n), C(m,n). Capacities/leading dimensions count doubles.
   Finite alpha/beta and complete declared ranges are validated before report
   writes or borrowing. C is disjoint from A/B; A and B may overlap. Context
   and report are disjoint from each other and all complete declared ranges.
   Invalid/unprovable control metadata returns INVALID_ARGUMENT with report
   untouched. Zero m/n still validates/admit, without allocate/submit/write.
   alpha=0 or k=0 does not read A/B; beta=0 does not read C. Every nonempty
   output uses the explicit provider. Rejected admission/allocation/submission
   preserves C; quiescent execution/callback failure can leave C partial/invalid.
   Scratch-release/provider contract violations preserve fail-stop ownership. */
zynum_native_status zynum_native_gemm_f64_row_major_tn_v1(void *storage,
 uint64_t m, uint64_t n, uint64_t k, double alpha,
 const double *a, uint64_t a_capacity_elements, uint64_t lda,
 const double *b, uint64_t b_capacity_elements, uint64_t ldb, double beta,
 double *c, uint64_t c_capacity_elements, uint64_t ldc,
 zynum_native_report_v1 *report);
/* Same row-major TN contract. One provider submission reads both strided
   inputs directly. Each dot starts at +0 and uses one binary64 FMA per
   element in ascending k order. Scratch depends only on the task count. */
zynum_native_status zynum_native_gemm_f64_row_major_tn_ordered_v1(void *storage,
 uint64_t m, uint64_t n, uint64_t k, double alpha,
 const double *a, uint64_t a_capacity_elements, uint64_t lda,
 const double *b, uint64_t b_capacity_elements, uint64_t ldb, double beta,
 double *c, uint64_t c_capacity_elements, uint64_t ldc,
 zynum_native_report_v1 *report);
/* Same ordered result and provider contract, with optional caller storage.
   Work is a writable array of doubles, borrowed only until synchronous
   return. Its complete declared range must be disjoint from A, B, C,
   context, report and provider scratch. Pass NULL,0 for direct execution.
   A small span is valid. The planner may leave it unused. Otherwise its
   contents are unspecified on return. No extra provider lease or submission. */
#define ZYNUM_NATIVE_GEMM_F64_ORDERED_WORK_V1 1
zynum_native_status zynum_native_gemm_f64_row_major_tn_ordered_work_v1(void *storage,
 uint64_t m, uint64_t n, uint64_t k, double alpha,
 const double *a, uint64_t a_capacity_elements, uint64_t lda,
 const double *b, uint64_t b_capacity_elements, uint64_t ldb, double beta,
 double *c, uint64_t c_capacity_elements, uint64_t ldc,
 double *work, uint64_t work_capacity_elements, zynum_native_report_v1 *report);
/* Complex128 row-major CN: C = alpha*adjoint(A)*B + beta*C, with physical
   A(k,m), B(k,n), C(m,n). Complex values use Heteris Data's interleaved
   double(real,imag) representation (16 bytes, alignment 8). All capacities and
   leading dimensions count complex elements, never doubles or bytes.
   alpha/beta are finite primitive components. Complete declared spans must be
   representable and C disjoint from A/B; A and B may overlap each other.
   Context/report and complete declared spans must be disjoint. Every metadata
   check precedes report writes and borrowing. Unprovable control/span metadata
   returns INVALID_ARGUMENT with report untouched. A zero m/n validates and
   admits without allocation/submission/writes. alpha=0 or k=0 does not read
   A/B; beta=0 does not read C. Every nonempty output uses the explicit provider.
   Rejected admission/allocation/submission preserves C; quiescent execution or
   callback failure may leave C partial or invalid. Scratch-release/provider
   contract violations retain the existing fail-stop ownership policy. */
zynum_native_status zynum_native_gemm_c128_row_major_cn_v1(void *storage,
 uint64_t m, uint64_t n, uint64_t k, double alpha_re, double alpha_im,
 const double *a_ri, uint64_t a_capacity_complex, uint64_t lda_complex,
 const double *b_ri, uint64_t b_capacity_complex, uint64_t ldb_complex,
 double beta_re, double beta_im, double *c_ri, uint64_t c_capacity_complex,
 uint64_t ldc_complex, zynum_native_report_v1 *report);
/* Complex128 column-major TN: C = alpha*transpose(A)*B + beta*C.
   Physical A(k,m), B(k,n), C(m,n). All capacity and stride values count
   complex elements. Scalar layout, borrowing, validation and resource
   behavior follow zynum_native_gemm_c128_row_major_cn_v1. */
zynum_native_status zynum_native_gemm_c128_tn_v1(void *storage,
 uint64_t m, uint64_t n, uint64_t k, double alpha_re, double alpha_im,
 const double *a_ri, uint64_t a_capacity_complex, uint64_t lda_complex,
 const double *b_ri, uint64_t b_capacity_complex, uint64_t ldb_complex,
 double beta_re, double beta_im, double *c_ri, uint64_t c_capacity_complex,
 uint64_t ldc_complex, zynum_native_report_v1 *report);
/* Contiguous periodic 3D FP64 grid, axis 2 fastest. Positive finite inverse
   squared spacings. No in-place operation: full declared X/Y spans are disjoint.
   Control ranges are checked before any report write; an uncheckable declared
   span or control overlap returns INVALID_ARGUMENT with report untouched.
   Any zero axis still validates and admits, but allocates/submits/writes nothing.
   Success describes completed IEEE arithmetic, not finite/scientific validity.
   A quiescent execution/callback failure may leave Y partial or invalid. */
zynum_native_status zynum_native_laplacian_periodic_3d_f64_v1(void *storage,
 uint64_t n0, uint64_t n1, uint64_t n2,
 const double *x, uint64_t x_backing_elements, double *y, uint64_t y_backing_elements,
 double inv_h2_0, double inv_h2_1, double inv_h2_2, zynum_native_report_v1 *report);
enum {
 ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONE=0,
 ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_CONVERGED=1,
 ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NOT_POSITIVE_DEFINITE=2,
 ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_ITERATION_LIMIT=3,
 ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_NONFINITE_ARITHMETIC=4,
 ZYNUM_NATIVE_GENERALIZED_SYMMETRIC_EIGEN_ACCURACY_NOT_MET=5
};
typedef struct zynum_native_generalized_symmetric_eigen_report_v1 {
 uint32_t abi_version, struct_size, outcome, reserved0;
 uint64_t failing_pivot, sweeps;
 zynum_native_report_v1 native;
 uint64_t reserved[2];
} zynum_native_generalized_symmetric_eigen_report_v1;
/* Full real F64 type-1 solve H*C = S*C*diag(eigenvalues), with n > 0 and
   finite bit-symmetric H/S (both triangles supplied, including matching signs
   on mirrored zeros). All matrices are n-by-n column-major, all leading
   dimensions at least n, and backing lengths count doubles. The full H and S
   backing ranges may overlap. Every other pair of declared backing or control
   ranges must be disjoint. The required output-only report is untouched on
   an uncheckable range or alias.
   One admitted operation uses synchronous caller-lane computation and one
   scratch lease from the explicit native Context. No tasks are submitted.
   OK means a completed numerical attempt. Consume outputs only on OK,
   CONVERGED, and native.output_state COMPLETE. In that case eigenvalues are
   ascending and the corresponding columns of C are S-orthonormal. Both
   outputs are written only on that success. Padding and unused backing are
   preserved. ACCURACY_NOT_MET means a finite staged solution failed the
   original-coordinate residual or S-orthogonality check.
   failing_pivot is one-based for NOT_POSITIVE_DEFINITE, zero
   otherwise. sweeps counts complete symmetric eigensolver sweeps. Invalid
   input values return INVALID_ARGUMENT with outcome NONE. Provider scratch
   overlapping a declared backing or control range returns
   PROVIDER_CONTRACT_FAILURE after releasing the lease. Resource failures
   retain native diagnostics and the existing fail-stop ownership policy. */
zynum_native_status zynum_native_generalized_symmetric_eigen_f64_v1(void *context_storage,
 uint64_t n,
 const double *h, uint64_t h_backing_elements, uint64_t ldh,
 const double *s, uint64_t s_backing_elements, uint64_t lds,
 double *eigenvalues, uint64_t eigenvalues_backing_elements,
 double *coefficients, uint64_t coefficients_backing_elements, uint64_t ldc,
 zynum_native_generalized_symmetric_eigen_report_v1 *report);

/* Explicit Householder + shifted tridiagonal QL variant. The matrix,
   lifetime, publication, accuracy and outcome contracts above also apply.
   iterations counts shifted QL steps (budget 30*n), not Jacobi sweeps.
   If rescaling a block would silently discard data, this variant may
   report NONFINITE_ARITHMETIC even for finite inputs. It does not retry
   with Jacobi. Neither entry point selects a different solver by size. */
typedef struct zynum_native_generalized_symmetric_eigen_ql_report_v1 {
 uint32_t abi_version, struct_size, outcome, reserved0;
 uint64_t failing_pivot, iterations;
 zynum_native_report_v1 native;
 uint64_t reserved[2];
} zynum_native_generalized_symmetric_eigen_ql_report_v1;
zynum_native_status zynum_native_generalized_symmetric_eigen_ql_f64_v1(void *context_storage,
 uint64_t n,
 const double *h, uint64_t h_backing_elements, uint64_t ldh,
 const double *s, uint64_t s_backing_elements, uint64_t lds,
 double *eigenvalues, uint64_t eigenvalues_backing_elements,
 double *coefficients, uint64_t coefficients_backing_elements, uint64_t ldc,
 zynum_native_generalized_symmetric_eigen_ql_report_v1 *report);
/* Opt-in QL variant with the same arguments, report layout, accuracy
   checks and publication rules as v1. For orders 65 through 4096, admitted
   synchronous phases may solve independent RHS panels, replay independent
   Givens row strips and Householder column panels, and verify the original
   pencil. Each output retains its original arithmetic order. The batches
   reuse one workspace lease. Let t = min(effective parallel limit, ceil(n/8));
   every submitted batch requests t callbacks. A successful solve has
   started == completed, divisible by t if nonzero, and at most
   t*(4 + iterations + n) callbacks (including the three triangular solves
   and verification). The C entry's default iteration limit is 30*n;
   thus t*(4 + 31*n) is also a bound if iterations are unavailable after
   failure. For other orders it submits no batches. Callback counts are
   cumulative; status fields describe the latest attempted batch. A completed
   run may report NOT_SUBMITTED or QUIESCENT. If a later batch is rejected,
   preceding callbacks remain quiescent and their counts are retained.
   On a provider error do not use the outputs or silently rerun a solver.
   V2 requires default floating-point controls on the caller and workers.
   UNSUPPORTED after a release callback changed the caller's controls
   invalidates any published output (PARTIAL_OR_INVALID).
   V1 remains a caller-lane operation with no submissions. */
#define ZYNUM_NATIVE_PARALLEL_EIGEN_QL_F64_V2 1
zynum_native_status zynum_native_generalized_symmetric_eigen_ql_f64_v2(void *context_storage,
 uint64_t n,
 const double *h, uint64_t h_backing_elements, uint64_t ldh,
 const double *s, uint64_t s_backing_elements, uint64_t lds,
 double *eigenvalues, uint64_t eigenvalues_backing_elements,
 double *coefficients, uint64_t coefficients_backing_elements, uint64_t ldc,
 zynum_native_generalized_symmetric_eigen_ql_report_v1 *report);
enum {
 ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_NONE=0,
 ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_CONVERGED=1,
 ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_NOT_POSITIVE_DEFINITE=2,
 ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_ITERATION_LIMIT=3,
 ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_NONFINITE_ARITHMETIC=4,
 ZYNUM_NATIVE_GENERALIZED_HERMITIAN_EIGEN_ACCURACY_NOT_MET=5
};
typedef struct zynum_native_generalized_hermitian_eigen_report_v1 {
 uint32_t abi_version, struct_size, outcome, reserved0;
 uint64_t failing_pivot, sweeps;
 zynum_native_report_v1 native;
 uint64_t reserved[2];
} zynum_native_generalized_hermitian_eigen_report_v1;
/* Full type-1 solve H*C = S*C*diag(eigenvalues), n > 0. Supply both
   triangles of finite Hermitian H/S with exactly conjugate mirrored entries
   and zero imaginary diagonals. Either sign of zero is accepted. Matrices
   are n-by-n column-major Heteris Data COMPLEX128 (interleaved real,imag).
   Matrix leading dimensions and backing lengths count complex elements.
   Eigenvalues are F64. Only the full H and S backing ranges may overlap.
   Uncheckable declared ranges or aliases leave the output-only report
   untouched. Input value errors return INVALID_ARGUMENT with outcome NONE.
   One admitted operation uses a synchronous caller lane and one provider
   scratch lease. OK means a completed numerical attempt. Both outputs are
   written only on OK, CONVERGED and native.output_state COMPLETE. Padding
   and unused backing are preserved. Successful eigenvalues are ascending
   and their corresponding coefficient columns are S-orthonormal.
   ACCURACY_NOT_MET means a finite staged solution failed the original
   residual (1e-12) or metric orthogonality (1e-10) check. Failing pivot
   is one-based for NOT_POSITIVE_DEFINITE and zero otherwise. Sweeps counts
   complete cyclic Jacobi sweeps. Provider alias/release behavior follows
   the native F64 generalized eigen operation. */
zynum_native_status zynum_native_generalized_hermitian_eigen_c128_v1(void *context_storage,
 uint64_t n,
 const double *h_ri, uint64_t h_backing_complex, uint64_t ldh,
 const double *s_ri, uint64_t s_backing_complex, uint64_t lds,
 double *eigenvalues, uint64_t eigenvalues_backing_elements,
 double *coefficients_ri, uint64_t coefficients_backing_complex, uint64_t ldc,
 zynum_native_generalized_hermitian_eigen_report_v1 *report);
/* Single-grid negative periodic Laplacian solve, axis 2 fastest. All axes
   are positive; singleton axes and repeated neighbors retain stencil semantics.
   Query writes an output-only v1 requirements struct on success. The input
   problem requires the exact v1 struct_size and zero reserved fields. An
   unsupported struct_size leaves query output and solve report untouched.
   Workspace is 12 F64 per point;
   each stencil application also borrows transient Task and Invocation scratch
   from the admitted provider, outside these caller workspace requirements. */
enum {
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_PREFLIGHT=0,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_ADMISSION=1,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_RHS_PROJECTION=2,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_ITERATION=3,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_FINAL_VERIFICATION=4,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_PHASE_PUBLISHED=5
};
enum {
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_NONE=0,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_CONVERGED=1,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_ITERATION_LIMIT=2,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_RHO_BREAKDOWN=3,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_ALPHA_BREAKDOWN=4,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_OMEGA_BREAKDOWN=5,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_FINAL_RESIDUAL_REJECTED=6,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_STOP_NUMERICAL_FAILURE=7
};
enum {
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_RHS_VALID=1,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_SOLVER_VALID=2,
 ZYNUM_NATIVE_PERIODIC_NEG_LAPLACIAN_FINAL_VALID=4
};
typedef struct zynum_native_periodic_neg_laplacian_problem_v1 {
 uint32_t abi_version, struct_size;
 uint64_t shape[3];
 double inv_h2[3];
 uint32_t max_iterations, reserved0;
 double absolute_tolerance_l2, relative_tolerance;
 uint64_t reserved[2];
} zynum_native_periodic_neg_laplacian_problem_v1;
typedef struct zynum_native_periodic_neg_laplacian_requirements_v1 {
 uint32_t abi_version, struct_size;
 uint64_t points, workspace_elements, workspace_bytes, workspace_alignment;
 uint64_t reserved[2];
} zynum_native_periodic_neg_laplacian_requirements_v1;
typedef struct zynum_native_periodic_neg_laplacian_report_v1 {
 uint32_t abi_version, struct_size, phase, stop_reason;
 uint32_t valid_flags, reserved0;
 uint64_t iterations, solver_actions, residual_restarts;
 double rhs_mean, solution_mean, rhs_l2, projected_rhs_l2, residual_l2;
 zynum_native_report_v1 native;
 uint64_t reserved[2];
} zynum_native_periodic_neg_laplacian_report_v1;
zynum_native_status zynum_native_periodic_neg_laplacian_query_f64_v1(
 const zynum_native_periodic_neg_laplacian_problem_v1 *problem,
 zynum_native_periodic_neg_laplacian_requirements_v1 *out);
/* From zero, solve PAP*x=P*b by BiCGStab for A=-Delta_h and P the mean
   projection. Reapply A to the projected F64 candidate and compare the original
   ||b-A*x||_2 with max(absolute_tolerance_l2,relative_tolerance*||b||_2).
   solution is written only on OK + CONVERGED + native.output_state COMPLETE.
   All returning failures preserve solution and its tail. RHS stays read-only.
   The three control ranges and full declared backing ranges must be pairwise
   disjoint. Unprovable control/backing ranges and aliases leave report untouched.
   The report is output-only. Its native diagnostics describe the last provider
   call, with output_state describing caller solution. solver_actions excludes
   the final verification application. Numerical stops return OK, while
   admission/provider failures return their existing native status. */
zynum_native_status zynum_native_periodic_neg_laplacian_solve_f64_v1(
 void *context_storage,
 const zynum_native_periodic_neg_laplacian_problem_v1 *problem,
 const double *rhs, uint64_t rhs_backing_elements,
 double *solution, uint64_t solution_backing_elements,
 double *workspace, uint64_t workspace_backing_elements,
 zynum_native_periodic_neg_laplacian_report_v1 *report);
/* Exact, context-free summary of count finite F64 values, with count > 0.
   scale must be positive finite and limit nonnegative finite. Lower/upper
   fields enclose the exact quantities, and sum_sign is -1, 0 or 1. The
   directional half-width is toward zero relative to the exact sum.
   The complete declared backing and output report must be disjoint and
   remain valid through return. Any rejection leaves the report untouched.
   No allocation, provider, Context or runtime is used. */
enum {
 ZYNUM_NATIVE_F64_SUM_EXACT_ZERO=1,
 ZYNUM_NATIVE_F64_SUM_QUANTIZATION_ZERO_INTERIOR=2,
 ZYNUM_NATIVE_F64_SUM_SCALED_ABS_WITHIN_LIMIT=4
};
typedef struct zynum_native_f64_sum_summary_report_v1 {
 uint32_t abi_version, struct_size;
 uint64_t count;
 int32_t sum_sign;
 uint32_t flags;
 double mean_lower, mean_upper, scaled_sum_lower, scaled_sum_upper;
 double scaled_l1_lower, scaled_l1_upper;
 double scaled_direction_half_width_lower, scaled_direction_half_width_upper;
 double maximum_absolute;
 uint64_t reserved[2];
} zynum_native_f64_sum_summary_report_v1;
zynum_native_status zynum_native_f64_sum_summary_v1(
 const double *values, uint64_t backing_elements, uint64_t count,
 double scale, double limit, zynum_native_f64_sum_summary_report_v1 *out);
#ifdef ZYNUM_NATIVE_IDENTITY_TESTING
const void *zynum_native_core_identity_v1(void);
const void *zynum_native_execution_identity_v1(void);
#endif
/* Packed row-major f64 panels. Use separate for two rounded operations,
   fused for one rounded multiply-add, or (stencil only) fuse neighbors
   while rounding the final correction product separately. Workers require
   default floating-point controls (nearest-even, masked traps, gradual
   underflow). On x86-64 and AArch64 an incompatible worker skips its rows
   and the call returns UNSUPPORTED. Missing or repeated partitions violate
   the provider contract. Discard the entire result in either case. */
enum {
 ZYNUM_NATIVE_PANEL_SEPARATE=1, ZYNUM_NATIVE_PANEL_FUSED=2,
 ZYNUM_NATIVE_PANEL_FUSED_NEIGHBORS=3
};
typedef struct zynum_native_panel_f64_v1 {
 uint32_t abi_version, struct_size, arithmetic, reserved;
 uint64_t width;
 const double *input;
 uint64_t input_elements;
 double *output;
 uint64_t output_elements;
} zynum_native_panel_f64_v1;
typedef struct zynum_native_indexed_row_f64_v1 {
 const int64_t *indices;
 const double *weights;
 uint64_t count;
} zynum_native_indexed_row_f64_v1;
typedef struct zynum_native_row_term_f64_v1 {
 uint64_t index;
 double weight;
} zynum_native_row_term_f64_v1;

/* Each element count is exact. Width is positive. Indices are zero-based.
   Storage is borrowed and stable until synchronous return. Context, report
   and output must be mutually disjoint and separate from all input spans
   and descriptors. A zero-length span permits NULL. An invalid policy, extent,
   index or alias leaves both output and report untouched. Each nonempty
   action submits one provider batch. On execution failure discard output.
   Gather computes sum(weights[j] * input[indices[j]]) from +0, including
   for empty rows. Accumulate starts at the existing output instead. Its
   offsets contain output_rows + 1 entries, from 0 to term_count. Both
   visit every stored term in order, including zero weights and duplicates. */
zynum_native_status zynum_native_gather_rows_f64_v1(void *storage,
 const zynum_native_panel_f64_v1 *panel, const zynum_native_indexed_row_f64_v1 *rows,
 uint64_t row_count, zynum_native_report_v1 *report);
zynum_native_status zynum_native_accumulate_rows_f64_v1(void *storage,
 const zynum_native_panel_f64_v1 *panel, const uint64_t *offsets, uint64_t offset_count,
 const zynum_native_row_term_f64_v1 *terms, uint64_t term_count,
 zynum_native_report_v1 *report);

/* A prepared scatter copies the CSR into one provider-owned host lease.
   Its context stays pinned until release. Prepare reads offsets and terms
   only until return. Supply offset_count = output_rows + 1. A later apply
   may change the width and arithmetic, keeping both row counts fixed.
   Prepare and release report NOT_SUBMITTED, OUTPUT_UNCHANGED and zero
   callbacks. Initialize *out to NULL. Only a successful prepare writes
   *out and it never replaces a live handle. Context, report and
   handle slot must be writable and disjoint from one another and the CSR.
   The handle is opaque. Keep it live and its storage inaccessible to caller
   writes. Pass the original context to every operation. Serialize release
   against all uses and aliases. Successful release clears *handle and is
   allowed during context close. Invalid calls leave outputs unchanged. */
typedef struct zynum_native_prepared_rows_f64_v1 zynum_native_prepared_rows_f64_v1;

zynum_native_status zynum_native_prepare_rows_f64_v1(void *storage,
 uint64_t input_rows, const uint64_t *offsets, uint64_t offset_count,
 const zynum_native_row_term_f64_v1 *terms, uint64_t term_count,
 zynum_native_prepared_rows_f64_v1 **out, zynum_native_report_v1 *report);
/* Optional zero-copy prepared scatter with the same handle, applications,
   row counts and release contract. Prepare validates the entire CSR once.
   Keep both caller-owned arrays live, stable and immutable until successful
   release. They must not overlap any writable control, output, report or
   temporary provider storage used by an operation on the handle. The
   provider lease retains only the opaque plan and its context pin, never a
   copy of the CSR. A caller must prevent unrelated writes to the arrays for
   the same lifetime. */
#define ZYNUM_NATIVE_BORROWED_ROWS_F64_V1 1
zynum_native_status zynum_native_prepare_borrowed_rows_f64_v1(void *storage,
 uint64_t input_rows, const uint64_t *offsets, uint64_t offset_count,
 const zynum_native_row_term_f64_v1 *terms, uint64_t term_count,
 zynum_native_prepared_rows_f64_v1 **out, zynum_native_report_v1 *report);
/* Optional compact borrowed CSR. A zero-based uint32_t input row index
   and a double weight represent each term in separate arrays. The input
   row count may be at most UINT32_MAX + 1, and offsets remain uint64_t.
   Both column and weight arrays contain term_count elements. All three
   arrays stay live, stable and immutable through successful release and
   disjoint from writable operation or provider storage, as for the
   interleaved borrowed plan. The handle has the same applications,
   arithmetic and release contract. No CSR data are copied. */
#define ZYNUM_NATIVE_BORROWED_CSR_U32_F64_V1 1
zynum_native_status zynum_native_prepare_borrowed_csr_u32_f64_v1(void *storage,
 uint64_t input_rows, const uint64_t *offsets, uint64_t offset_count,
 const uint32_t *indices, const double *weights, uint64_t term_count,
 zynum_native_prepared_rows_f64_v1 **out, zynum_native_report_v1 *report);
/* Optional zero-copy CSR with full rows and consecutive runs of eight.
   offsets and index_offsets each have offset_count entries, start at zero,
   are nondecreasing and end at term_count and index_count respectively.
   For each row let n and k be the increments of these two tables. If n == k,
   each index gives one column (including empty rows). Otherwise n must equal
   8*k, and each index b represents b..b+7 in increasing order. All expanded
   columns must be in [0,input_rows). Runs can repeat or overlap.
   Weights are never compressed or reordered. All four arrays are borrowed
   under the same size, immutability and disjointness rules as compact CSR. */
#define ZYNUM_NATIVE_BORROWED_CSR_RUN8_U32_F64_V1 1
zynum_native_status zynum_native_prepare_borrowed_csr_run8_u32_f64_v1(
 void *storage, uint64_t input_rows, const uint64_t *offsets,
 const uint64_t *index_offsets, uint64_t offset_count,
 const uint32_t *indices, uint64_t index_count,
 const double *weights, uint64_t term_count,
 zynum_native_prepared_rows_f64_v1 **out, zynum_native_report_v1 *report);
/* Optional borrowed CSR with one uint16_t per term. Each uint64_t row
   header contains a term offset in bits 0..30, a split-page tag in bit 31,
   and a uint32_t base or low-page term count in bits 32..63. If the tag
   is clear, the source row is base + index. If set, the first count terms
   use index alone and the remaining terms use 65536 + index. Both pages
   must be nonempty. Empty rows carry only their offset; the terminal
   header equals term_count, without metadata. Offsets are nondecreasing
   and start at zero. The term count is at most 2^31-1; input_rows is at
   most 2^32. Each decoded row is less than input_rows. All weights must
   be finite. Source arrays are mutually disjoint, immutable and borrowed
   through successful release. Term order, including duplicates, is
   preserved; no CSR data are copied. */
#define ZYNUM_NATIVE_BORROWED_CSR_ROW16_F64_V1 1
zynum_native_status zynum_native_prepare_borrowed_csr_row16_f64_v1(void *storage,
 uint64_t input_rows, const uint64_t *offsets, uint64_t offset_count,
 const uint16_t *indices, const double *weights, uint64_t term_count,
 zynum_native_prepared_rows_f64_v1 **out, zynum_native_report_v1 *report);
/* Borrowed output-tiled sparse accumulation. All counts are array element
   counts, not byte counts. tile_rows is 1..65536. The boundaries array holds
   cumulative (group, point, weight) counts, one uint64 triple per output tile
   plus the end sentinel. The first triple is zero. groups holds consecutive
   uint32 triples (first_input, input_count, point_count). An input interval
   contains 1..8 rows and each group has at least one point. For each point,
   row_offsets gives the zero-based row within its tile. The third boundary
   word always counts logical terms. With zero group_weight_offset_count the
   weights form a stream in group, point and input order. Otherwise one
   group_weight_offsets element per group gives its physical pool offset;
   weight_count is the physical element count. Only the spans of weights
   referenced by different groups may overlap. input_rows is at most 2^32.
   All weights must be finite, including unused elements of a physical pool.
   Contributions to a row (including repeats) follow exactly the logical
   group, point and input order. All five arrays must be disjoint, immutable and
   live until handle release. The same execution and release API applies. */
#define ZYNUM_NATIVE_BORROWED_TILED_SCATTER_F64_V1 1
zynum_native_status zynum_native_prepare_borrowed_tiled_scatter_f64_v1(
 void *storage, uint64_t input_rows, uint64_t output_rows, uint64_t tile_rows,
 const uint64_t *boundaries, uint64_t boundary_word_count,
 const uint32_t *groups, uint64_t group_word_count,
 const uint16_t *row_offsets, uint64_t point_count,
 const uint64_t *group_weight_offsets, uint64_t group_weight_offset_count,
 const double *weights, uint64_t weight_count,
 zynum_native_prepared_rows_f64_v1 **out, zynum_native_report_v1 *report);
/* An ordered gather snapshot uses the same lifetime and release contract.
   Preparation copies all row prefixes and weights. Gather overwrites the full
   output starting at positive zero. Gather and scatter handles are distinct
   operations. Passing the wrong kind is rejected before work is submitted. */
zynum_native_status zynum_native_prepare_gather_f64_v1(void *storage,
 uint64_t input_rows, const zynum_native_indexed_row_f64_v1 *rows,
 uint64_t row_count, zynum_native_prepared_rows_f64_v1 **out,
 zynum_native_report_v1 *report);
/* Optional zero-copy gather plan. Prepare validates the row descriptors and
   index prefixes once. Keep the descriptor array and all referenced index
   and weight prefixes live, stable and immutable until successful release.
   All writable operation and provider ranges must be disjoint from them.
   The lease retains address metadata proportional to the row count, with no
   copies of the index or weight values. The same gather and scaled gather
   applications, arithmetic and release contract access the borrowed plan. */
#define ZYNUM_NATIVE_BORROWED_GATHER_F64_V1 1
zynum_native_status zynum_native_prepare_borrowed_gather_f64_v1(void *storage,
 uint64_t input_rows, const zynum_native_indexed_row_f64_v1 *rows,
 uint64_t row_count, zynum_native_prepared_rows_f64_v1 **out,
 zynum_native_report_v1 *report);
zynum_native_status zynum_native_gather_prepared_f64_v1(void *storage,
 const zynum_native_panel_f64_v1 *panel,
 const zynum_native_prepared_rows_f64_v1 *handle, zynum_native_report_v1 *report);
/* As gather_prepared, followed by out[i,j] = (+0 + out[i,j]) * scale[i]
   within the same submission. One read-only scale element per output row.
   The caller retains the scale array and may change it between calls. */
zynum_native_status zynum_native_gather_scaled_prepared_f64_v1(void *storage,
 const zynum_native_panel_f64_v1 *panel,
 const zynum_native_prepared_rows_f64_v1 *handle, const double *scale,
 uint64_t scale_count, zynum_native_report_v1 *report);
zynum_native_status zynum_native_accumulate_prepared_f64_v1(void *storage,
 const zynum_native_panel_f64_v1 *panel,
 const zynum_native_prepared_rows_f64_v1 *handle, zynum_native_report_v1 *report);
zynum_native_status zynum_native_release_rows_f64_v1(void *storage,
 zynum_native_prepared_rows_f64_v1 **handle, zynum_native_report_v1 *report);

/* Same panel and lifetime rules. Grid rows vary fastest along axis 0.
   For each row, begin with diagonal[row] * input[row]. Visit axes 0..2,
   distances 1..order (1 through 9), positive then negative. Each axis
   has shape[axis] * 2 * order signed periodic row offsets in this order.
   Coefficients have 3 * (order + 1) entries, axis-major with slot 0 unused.
   Finally add (correction[row] / divisor) * input[row]. Both diagonal
   arrays have one entry per grid point. Divisor must be positive and finite. */
typedef struct zynum_native_stencil_f64_v1 {
 uint32_t abi_version, struct_size;
 uint64_t shape[3], order;
 const int64_t *offsets[3];
 uint64_t offset_counts[3];
 const double *diagonal, *coefficients, *correction;
 uint64_t diagonal_count, coefficient_count, correction_count;
 double divisor;
} zynum_native_stencil_f64_v1;
/* Optional Chebyshev recurrence on a mapped action. With a nonnull step,
 * replace the action by twice the action minus previous, in each real lane.
 * A null series keeps just the state. Otherwise copy the resulting state to
 * series (accumulate = 0), or add weight times that state (accumulate = 1).
 * weight must be signed zero for accumulate = 0 and finite otherwise.
 * Weighted sums round the product and addition separately in all modes.
 * previous and a present series each have panel.output_elements elements. */
typedef struct zynum_native_panel_step_f64_v1 {
 uint32_t abi_version, struct_size, accumulate, reserved;
 const double *previous;
 uint64_t previous_elements;
 double *series;
 uint64_t series_elements;
 double weight;
} zynum_native_panel_step_f64_v1;

/* One submission. Overwrite each output with its periodic stencil, then
 * accumulate the prepared rows with the given row-major coefficient panel.
 * Both panels share the width. FUSED_NEIGHBORS uses separate row products.
 * As with the separate calls, the destination must not overlap any reader. */
zynum_native_status zynum_native_periodic_stencil_accumulate_prepared_f64_v1(void *storage,
 const zynum_native_panel_f64_v1 *panel, const zynum_native_stencil_f64_v1 *stencil,
 const zynum_native_prepared_rows_f64_v1 *handle, const double *coefficients,
 uint64_t coefficient_elements, const zynum_native_panel_step_f64_v1 *step,
 zynum_native_report_v1 *report);
/* Advance a required state-only step and overwrite sum_elements lane sums.
 * Width is 4, 8, 16 or 32. seed has panel.output_elements elements.
 * For width W, return W sums of (weight * seed) * next, or 3*W sums
 * with the additional consecutive W-wide groups (weight * next) * current
 * and (weight * next) * next. current is panel.input; next is panel.output
 * after the recurrence. Products and additions round separately. Weight
 * must be finite. The sums and new state are disjoint from every reader,
 * descriptor and each other. Partial sums use the same provider lease as
 * the tasks and are merged in task order; sums depend on partitioning.
 * The caller and workers require default floating-point controls. Sums
 * are written only after successful synchronous completion. */
zynum_native_status zynum_native_periodic_stencil_accumulate_products_f64_v1(void *storage,
 const zynum_native_panel_f64_v1 *panel, const zynum_native_stencil_f64_v1 *stencil,
 const zynum_native_prepared_rows_f64_v1 *handle, const double *coefficients,
 uint64_t coefficient_elements, const zynum_native_panel_step_f64_v1 *step,
 const double *seed, uint64_t seed_elements, double weight, double *sums,
 uint64_t sum_elements, zynum_native_report_v1 *report);
/* Same state-only step and product contract, with deterministic physical
 * x-line reductions. Each of the ny*nz lines (1..65536) holds sum_elements
 * doubles in the task lease. Within a line, sum in increasing x order. Merge
 * in the same order as ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS with parts=ny*nz.
 * This order is independent of the worker count and stencil traversal. */
zynum_native_status zynum_native_periodic_stencil_accumulate_line_products_f64_v1(void *storage,
 const zynum_native_panel_f64_v1 *panel, const zynum_native_stencil_f64_v1 *stencil,
 const zynum_native_prepared_rows_f64_v1 *handle, const double *coefficients,
 uint64_t coefficient_elements, const zynum_native_panel_step_f64_v1 *step,
 const double *seed, uint64_t seed_elements, double weight, double *sums,
 uint64_t sum_elements, zynum_native_report_v1 *report);
/* Add weighted complex-state terms after a required state-only step. Width
 * is even, term_count is 1..16, and each destination has output_elements.
 * imaginary = 0 accumulates w times state; 1 accumulates i*w times state.
 * The products and additions round separately. All destinations are disjoint
 * from every input, descriptor and each other. Weights must be finite. */
typedef struct zynum_native_series_term_f64_v1 {
 double *output;
 uint64_t elements;
 double weight;
 uint32_t imaginary, reserved;
} zynum_native_series_term_f64_v1;
zynum_native_status zynum_native_periodic_stencil_accumulate_series_f64_v1(void *storage,
 const zynum_native_panel_f64_v1 *panel, const zynum_native_stencil_f64_v1 *stencil,
 const zynum_native_prepared_rows_f64_v1 *handle, const double *coefficients,
 uint64_t coefficient_elements, const zynum_native_panel_step_f64_v1 *step,
 const zynum_native_series_term_f64_v1 *terms, uint64_t term_count,
 zynum_native_report_v1 *report);
/* Like accumulate_series, but each destination can consume up to three
 * consecutive states. Bits 0,1,2 name step.previous, panel.input and the
 * newly computed state, in that order. Each active bit adds the matching
 * weight times that state, rotated by i if its imaginary bit is set. Skip
 * inactive states entirely. active must be 1..7, imaginary a subset.
 * All three weights must be finite. One disjoint writer per destination. */
typedef struct zynum_native_window_term_f64_v1 {
 double *output;
 uint64_t elements;
 double weights[3];
 uint32_t active, imaginary;
} zynum_native_window_term_f64_v1;
zynum_native_status zynum_native_periodic_stencil_accumulate_window_f64_v1(void *storage,
 const zynum_native_panel_f64_v1 *panel, const zynum_native_stencil_f64_v1 *stencil,
 const zynum_native_prepared_rows_f64_v1 *handle, const double *coefficients,
 uint64_t coefficient_elements, const zynum_native_panel_step_f64_v1 *step,
 const zynum_native_window_term_f64_v1 *terms, uint64_t term_count,
 zynum_native_report_v1 *report);
zynum_native_status zynum_native_periodic_stencil_f64_v1(void *storage,
 const zynum_native_panel_f64_v1 *panel, const zynum_native_stencil_f64_v1 *stencil,
 zynum_native_report_v1 *report);

#ifdef __cplusplus
}
#endif
#include "zynum_native_spectral.h"
#endif
