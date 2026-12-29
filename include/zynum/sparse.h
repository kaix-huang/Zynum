/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#ifndef ZYNUM_SPARSE_H
#define ZYNUM_SPARSE_H

#include <zynum/views.h>

#define ZYNUM_ROW_MAJOR INT32_C(101)
#define ZYNUM_COLUMN_MAJOR INT32_C(102)
#define ZYNUM_NO_TRANSPOSE INT32_C(111)
#define ZYNUM_TRANSPOSE INT32_C(112)
#define ZYNUM_CONJ_TRANSPOSE INT32_C(113)

/* CSR row offsets are zero-based, nonnegative, and nondecreasing. Their
 * length is rows + 1 and their last element equals values.elements.
 * Column indices are zero-based, nonnegative and less than columns.
 * column_indices.elements equals values.elements.
 * Offsets and indices independently contain signed int32_t or int64_t
 * elements, as selected by row_offset_bits and column_index_bits.
 * Unsorted columns, duplicates and explicit zeros are valid.
 */
typedef struct {
    zynum_const_buffer_view_v1 row_offsets, column_indices, values;
    int64_t rows, columns;
    int32_t row_offset_bits, column_index_bits;
} zynum_const_csr_view_v1;

/* Dense storage is row-major or column-major as selected by layout.
 * For nonempty panels the leading dimension is at least the minor dimension;
 * storage includes the full bounding span but trailing padding is optional.
 * Empty panels have no required backing elements. reserved must be zero.
 */
typedef struct {
    zynum_const_buffer_view_v1 storage;
    int64_t rows, columns, leading_dimension;
    int32_t layout, reserved;
} zynum_const_panel_v1;

typedef struct {
    zynum_buffer_view_v1 storage;
    int64_t rows, columns, leading_dimension;
    int32_t layout, reserved;
} zynum_panel_v1;

#ifdef __cplusplus
#define ZYNUM_LAYOUT_ASSERT static_assert
#define ZYNUM_LAYOUT_ALIGNOF alignof
#else
#define ZYNUM_LAYOUT_ASSERT _Static_assert
#define ZYNUM_LAYOUT_ALIGNOF _Alignof
#endif

ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_const_csr_view_v1) == 72 && ZYNUM_LAYOUT_ALIGNOF(zynum_const_csr_view_v1) == 8 &&
    offsetof(zynum_const_csr_view_v1, row_offsets) == 0 &&
    offsetof(zynum_const_csr_view_v1, column_indices) == 16 &&
    offsetof(zynum_const_csr_view_v1, values) == 32 &&
    offsetof(zynum_const_csr_view_v1, rows) == 48 &&
    offsetof(zynum_const_csr_view_v1, columns) == 56 &&
    offsetof(zynum_const_csr_view_v1, row_offset_bits) == 64 &&
    offsetof(zynum_const_csr_view_v1, column_index_bits) == 68,
    "zynum_const_csr_view_v1 layout");

#define ZYNUM_CHECK_PANEL_LAYOUT(type) \
    ZYNUM_LAYOUT_ASSERT( \
        sizeof(type) == 48 && ZYNUM_LAYOUT_ALIGNOF(type) == 8 && \
        offsetof(type, storage) == 0 && offsetof(type, rows) == 16 && \
        offsetof(type, columns) == 24 && offsetof(type, leading_dimension) == 32 && \
        offsetof(type, layout) == 40 && offsetof(type, reserved) == 44, #type " layout")
ZYNUM_CHECK_PANEL_LAYOUT(zynum_const_panel_v1);
ZYNUM_CHECK_PANEL_LAYOUT(zynum_panel_v1);
#undef ZYNUM_CHECK_PANEL_LAYOUT
#undef ZYNUM_LAYOUT_ALIGNOF
#undef ZYNUM_LAYOUT_ASSERT

#ifdef __cplusplus
extern "C" {
#endif

/* y = alpha * op(A) * x + beta * y
 * SpMV requires contiguous vectors of the exact effective column and row
 * counts. SpMM takes regular panels with matching right-hand-side counts.
 * The complete declared output buffer must be disjoint from all input
 * buffers; padding and unused output capacity are left unchanged.
 * Structural and alias checks precede any mutation, even when alpha is zero.
 * beta of zero avoids reading old y, and alpha of zero avoids reading input
 * numerical values. These calls are synchronous, serial and allocate no
 * memory or workspace.
 */
zynum_status_v1 zynum_csr_spmv_f32_v1(zynum_const_csr_view_v1 a, int32_t op, float alpha,
    zynum_const_buffer_view_v1 x, float beta, zynum_buffer_view_v1 y);
zynum_status_v1 zynum_csr_spmv_f64_v1(zynum_const_csr_view_v1 a, int32_t op, double alpha,
    zynum_const_buffer_view_v1 x, double beta, zynum_buffer_view_v1 y);
zynum_status_v1 zynum_csr_spmv_c128_v1(zynum_const_csr_view_v1 a, int32_t op, zynum_complex_f64_v1 alpha,
    zynum_const_buffer_view_v1 x, zynum_complex_f64_v1 beta, zynum_buffer_view_v1 y);
zynum_status_v1 zynum_csr_spmm_f32_v1(zynum_const_csr_view_v1 a, int32_t op, float alpha,
    zynum_const_panel_v1 x, float beta, zynum_panel_v1 y);
zynum_status_v1 zynum_csr_spmm_f64_v1(zynum_const_csr_view_v1 a, int32_t op, double alpha,
    zynum_const_panel_v1 x, double beta, zynum_panel_v1 y);
zynum_status_v1 zynum_csr_spmm_c128_v1(zynum_const_csr_view_v1 a, int32_t op, zynum_complex_f64_v1 alpha,
    zynum_const_panel_v1 x, zynum_complex_f64_v1 beta, zynum_panel_v1 y);

#ifdef __cplusplus
}
#endif

#endif
