/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#ifndef ZYNUM_DENSE_H
#define ZYNUM_DENSE_H

#include <zynum/views.h>

#define ZYNUM_DENSE_GENERALIZED_EIGEN_NONE UINT32_C(0)
#define ZYNUM_DENSE_GENERALIZED_EIGEN_CONVERGED UINT32_C(1)
#define ZYNUM_DENSE_GENERALIZED_EIGEN_NOT_POSITIVE_DEFINITE UINT32_C(2)
#define ZYNUM_DENSE_GENERALIZED_EIGEN_ITERATION_LIMIT UINT32_C(3)
#define ZYNUM_DENSE_GENERALIZED_EIGEN_NONFINITE_ARITHMETIC UINT32_C(4)
#define ZYNUM_DENSE_GENERALIZED_EIGEN_ACCURACY_NOT_MET UINT32_C(5)

typedef struct {
    zynum_status_v1 status;
    uint32_t termination_reason;
    uint64_t iterations, failing_pivot;
} zynum_dense_generalized_eigen_report_v1;

#ifdef __cplusplus
#define ZYNUM_LAYOUT_ASSERT static_assert
#define ZYNUM_LAYOUT_ALIGNOF alignof
#else
#define ZYNUM_LAYOUT_ASSERT _Static_assert
#define ZYNUM_LAYOUT_ALIGNOF _Alignof
#endif

ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_dense_generalized_eigen_report_v1) == 24 && ZYNUM_LAYOUT_ALIGNOF(zynum_dense_generalized_eigen_report_v1) == 8 &&
    offsetof(zynum_dense_generalized_eigen_report_v1, status) == 0 &&
    offsetof(zynum_dense_generalized_eigen_report_v1, termination_reason) == 4 &&
    offsetof(zynum_dense_generalized_eigen_report_v1, iterations) == 8 &&
    offsetof(zynum_dense_generalized_eigen_report_v1, failing_pivot) == 16,
    "zynum_dense_generalized_eigen_report_v1 layout");

#undef ZYNUM_LAYOUT_ALIGNOF
#undef ZYNUM_LAYOUT_ASSERT

#ifdef __cplusplus
extern "C" {
#endif

/* GEMM computes C = alpha * op(A) * op(B) + beta * C. N is normal, T is
 * transpose, and C in NC is conjugate transpose. Rows, columns, and leading
 * dimensions are nonnegative and representable in int32_t. The physical
 * extent of C must be disjoint from both input matrix extents. Coefficients
 * follow IEEE arithmetic.
 */
zynum_status_v1 zynum_dense_gemm_f64_nn_v1(
    zynum_const_matrix_view_v1 a, zynum_const_matrix_view_v1 b, zynum_matrix_view_v1 c,
    double alpha, double beta, zynum_workspace_v1 workspace);

zynum_status_v1 zynum_dense_gemm_f64_tn_v1(
    zynum_const_matrix_view_v1 a, zynum_const_matrix_view_v1 b, zynum_matrix_view_v1 c,
    double alpha, double beta, zynum_workspace_v1 workspace);

zynum_status_v1 zynum_dense_gemm_f64_nt_v1(
    zynum_const_matrix_view_v1 a, zynum_const_matrix_view_v1 b, zynum_matrix_view_v1 c,
    double alpha, double beta, zynum_workspace_v1 workspace);

zynum_status_v1 zynum_dense_gemm_c128_tn_v1(
    zynum_const_matrix_view_v1 a, zynum_const_matrix_view_v1 b, zynum_matrix_view_v1 c,
    zynum_complex_f64_v1 alpha, zynum_complex_f64_v1 beta, zynum_workspace_v1 workspace);

zynum_status_v1 zynum_dense_gemm_c128_nc_v1(
    zynum_const_matrix_view_v1 a, zynum_const_matrix_view_v1 b, zynum_matrix_view_v1 c,
    zynum_complex_f64_v1 alpha, zynum_complex_f64_v1 beta, zynum_workspace_v1 workspace);

/* The queries require an order in [1, INT32_MAX]. On success workspace_bytes
 * is sufficient for an arbitrary byte address.
 *
 * Solve A x = lambda B x by implicit QL iteration with positive-definite B.
 * Both inputs are full finite square column-major matrices of the same order.
 * Mirrored F64 entries must be bitwise equal. Mirrored C128 entries must be
 * exact conjugates with real diagonals. C128 matrices and vectors use
 * zynum_complex_f64_v1 elements. The output eigenvalues are doubles in
 * ascending order, with B-orthonormal eigenvectors stored as columns.
 *
 * A and B may overlap each other as read-only inputs. The full declared
 * output and workspace ranges must be disjoint from each other and both
 * inputs, including unused capacity and padding. A failed solve leaves
 * output buffers unchanged.
 *
 * max_iterations == -1 selects the default limit. Zero allows no shifted
 * iterations. Smaller negative values return ZYNUM_STATUS_INVALID_LENGTH.
 * A numerical stop returns ZYNUM_STATUS_NUMERICAL_FAILURE with the
 * termination reason. Validation and workspace failures report
 * ZYNUM_DENSE_GENERALIZED_EIGEN_NONE. failing_pivot is one-based, or zero
 * when no pivot applies.
 */
zynum_workspace_size_v1 zynum_dense_generalized_eigen_requirements_f64_v1(int64_t order);
zynum_workspace_size_v1 zynum_dense_generalized_eigen_requirements_c128_v1(int64_t order);

zynum_dense_generalized_eigen_report_v1 zynum_dense_generalized_eigen_f64_v1(
    zynum_const_matrix_view_v1 a, zynum_const_matrix_view_v1 b,
    zynum_buffer_view_v1 eigenvalues, zynum_matrix_view_v1 eigenvectors,
    int64_t max_iterations, zynum_workspace_v1 workspace);

zynum_dense_generalized_eigen_report_v1 zynum_dense_generalized_eigen_c128_v1(
    zynum_const_matrix_view_v1 a, zynum_const_matrix_view_v1 b,
    zynum_buffer_view_v1 eigenvalues, zynum_matrix_view_v1 eigenvectors,
    int64_t max_iterations, zynum_workspace_v1 workspace);

#ifdef __cplusplus
}
#endif

#endif
