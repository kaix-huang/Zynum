/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#ifndef ZYNUM_SPECTRAL_H
#define ZYNUM_SPECTRAL_H

#include <zynum/views.h>

#define ZYNUM_SPECTRAL_CHEBYSHEV_SERIES UINT32_C(1)
#define ZYNUM_SPECTRAL_CHEBYSHEV_MOMENTS UINT32_C(2)

#define ZYNUM_SPECTRAL_CHEBYSHEV_VALIDATION UINT32_C(0)
#define ZYNUM_SPECTRAL_CHEBYSHEV_ADMISSION UINT32_C(1)
#define ZYNUM_SPECTRAL_CHEBYSHEV_INITIALIZE UINT32_C(2)
#define ZYNUM_SPECTRAL_CHEBYSHEV_APPLY UINT32_C(3)
#define ZYNUM_SPECTRAL_CHEBYSHEV_RECURRENCE UINT32_C(4)
#define ZYNUM_SPECTRAL_CHEBYSHEV_MOMENT UINT32_C(5)
#define ZYNUM_SPECTRAL_CHEBYSHEV_COMMIT UINT32_C(6)
#define ZYNUM_SPECTRAL_CHEBYSHEV_COMPLETE UINT32_C(7)

typedef struct {
    zynum_status_v1 status;
    uint32_t phase;
    uint64_t callbacks_returned;
    int64_t order, callback_order;
    int32_t callback_status;
} zynum_spectral_chebyshev_report_f64_v1;

#ifdef __cplusplus
#define ZYNUM_LAYOUT_ASSERT static_assert
#define ZYNUM_LAYOUT_ALIGNOF alignof
#else
#define ZYNUM_LAYOUT_ASSERT _Static_assert
#define ZYNUM_LAYOUT_ALIGNOF _Alignof
#endif

ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_spectral_chebyshev_report_f64_v1) == 40 && ZYNUM_LAYOUT_ALIGNOF(zynum_spectral_chebyshev_report_f64_v1) == 8 &&
    offsetof(zynum_spectral_chebyshev_report_f64_v1, status) == 0 &&
    offsetof(zynum_spectral_chebyshev_report_f64_v1, phase) == 4 &&
    offsetof(zynum_spectral_chebyshev_report_f64_v1, callbacks_returned) == 8 &&
    offsetof(zynum_spectral_chebyshev_report_f64_v1, order) == 16 &&
    offsetof(zynum_spectral_chebyshev_report_f64_v1, callback_order) == 24 &&
    offsetof(zynum_spectral_chebyshev_report_f64_v1, callback_status) == 32,
    "zynum_spectral_chebyshev_report_f64_v1 layout");

#undef ZYNUM_LAYOUT_ALIGNOF
#undef ZYNUM_LAYOUT_ASSERT

#ifdef __cplusplus
extern "C" {
#endif

/* Apply the original, unscaled operator A to a borrowed compact column-major
 * F64 panel with leading_dimension equal to rows. Empty views have zero
 * elements and a null pointer. Return normally on the calling thread. Return
 * zero only after writing every logical output cell. These views are valid
 * only during the callback. Apart from writing the callback output, keep the
 * declared operands and workspace free of mutations, including through
 * operator_data. A nested call may use the borrowed panels with separate,
 * disjoint workspace.
 */
typedef int32_t (*zynum_spectral_chebyshev_apply_f64_v1)(
    void *operator_data, zynum_const_matrix_view_v1 input, zynum_matrix_view_v1 output);

/* The requirements query takes a SERIES or MOMENTS kind, input rows and
 * columns in [0, INT32_MAX], and an order count in [1, INT32_MAX]. Orders
 * start at zero. On success workspace_bytes is sufficient for any byte
 * alignment.
 *
 * Both operations take a finite increasing interval [lower, upper]. The
 * recurrence uses T_k(S), where S = (A - center I) / half, with the interval
 * midpoint and half-width. The series takes one coefficient per order and
 * returns the weighted sum on the input panel. The moments output has one
 * row per order and one column per input column, with raw inner products
 * <x_j, T_k(S) x_j>.
 *
 * A callback is required. A completed series invokes it orders - 1 times,
 * including for an empty panel. Moments with zero columns skip callbacks.
 * With zero rows and positive columns, completed moments invoke the callback
 * orders - 1 times and write zero moments.
 *
 * Input and output may overlap. The full output range must be disjoint from
 * the coefficients. The full workspace byte range must be disjoint from
 * all operands. Only a completed call writes the logical output elements.
 * Output padding and the unused workspace suffix are preserved.
 *
 * On callback failure status is ZYNUM_STATUS_CALLBACK_FAILURE and
 * callback_status contains the callback's nonzero return value. Otherwise
 * callback_status is zero. Missing or nonfinite callback output after a zero
 * return causes a numerical failure in the recurrence phase.
 * callbacks_returned includes a callback that returns nonzero. order and
 * callback_order are -1 when unavailable.
 */
zynum_workspace_size_v1 zynum_spectral_chebyshev_requirements_f64_v1(
    uint32_t kind, int64_t rows, int64_t columns, int64_t orders);

zynum_spectral_chebyshev_report_f64_v1 zynum_spectral_chebyshev_series_f64_v1(
    zynum_const_matrix_view_v1 input, zynum_matrix_view_v1 output,
    zynum_const_buffer_view_v1 coefficients, double lower, double upper,
    zynum_spectral_chebyshev_apply_f64_v1 apply, void *operator_data, zynum_workspace_v1 workspace);

zynum_spectral_chebyshev_report_f64_v1 zynum_spectral_chebyshev_moments_f64_v1(
    zynum_const_matrix_view_v1 input, zynum_matrix_view_v1 output,
    int64_t orders, double lower, double upper,
    zynum_spectral_chebyshev_apply_f64_v1 apply, void *operator_data, zynum_workspace_v1 workspace);

/* Explicit binary64 variants for x86-64 and AArch64. The original calls
 * above retain widened intermediate arithmetic. Both modes use the same
 * query, callback, reports and storage rules. Native calls round interval
 * parameters, recurrence and products to binary64. Moments use compensated
 * sums. Results may differ under cancellation or on narrow intervals.
 * Native execution requires round-to-nearest, masked exceptions and gradual
 * underflow. Callbacks must preserve these controls. Unsupported controls
 * and nonfinite intermediates can cause ZYNUM_STATUS_NUMERICAL_FAILURE.
 * No output is published on failure. */
zynum_spectral_chebyshev_report_f64_v1 zynum_spectral_chebyshev_series_native_f64_v1(
    zynum_const_matrix_view_v1 input, zynum_matrix_view_v1 output,
    zynum_const_buffer_view_v1 coefficients, double lower, double upper,
    zynum_spectral_chebyshev_apply_f64_v1 apply, void *operator_data, zynum_workspace_v1 workspace);

zynum_spectral_chebyshev_report_f64_v1 zynum_spectral_chebyshev_moments_native_f64_v1(
    zynum_const_matrix_view_v1 input, zynum_matrix_view_v1 output,
    int64_t orders, double lower, double upper,
    zynum_spectral_chebyshev_apply_f64_v1 apply, void *operator_data, zynum_workspace_v1 workspace);

#ifdef __cplusplus
}
#endif

#endif
