/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#ifndef ZYNUM_VIEWS_H
#define ZYNUM_VIEWS_H

#include <stddef.h>
#include <zynum/status.h>

/* Operations are synchronous. The caller owns all declared buffers and
 * keeps them valid until the operation returns. Buffer lengths count elements
 * of the operation's scalar type. A null pointer is valid for an empty buffer.
 * zynum_workspace_v1 lengths count bytes. Operations taking typed buffer
 * views for scratch specify their element counts and alignment separately.
 *
 * A zynum_workspace_v1 needs no special alignment and can be stack storage. Each call
 * has exclusive access to the entire declared workspace range, which must
 * be disjoint from all declared operands, including unused capacity and
 * padding. Scratch allocations may consume alignment padding. A call
 * returning ZYNUM_STATUS_WORKSPACE_TOO_SMALL can be retried with more bytes.
 * Validation and workspace failures leave numerical outputs unchanged.
 */
typedef struct {
    const void *data;
    int64_t elements;
} zynum_const_buffer_view_v1;

typedef struct {
    void *data;
    int64_t elements;
} zynum_buffer_view_v1;

typedef struct {
    void *data;
    int64_t bytes;
} zynum_workspace_v1;

/* Physical column-major shapes. For a nonempty matrix, leading_dimension
 * is at least rows, and storage holds at least
 * (columns - 1) * leading_dimension + rows elements.
 */
typedef struct {
    zynum_const_buffer_view_v1 storage;
    int64_t rows, columns, leading_dimension;
} zynum_const_matrix_view_v1;

typedef struct {
    zynum_buffer_view_v1 storage;
    int64_t rows, columns, leading_dimension;
} zynum_matrix_view_v1;

typedef struct {
    double re, im;
} zynum_complex_f64_v1;

typedef struct {
    zynum_status_v1 status;
    int64_t workspace_bytes;
} zynum_workspace_size_v1;

#ifdef __cplusplus
#define ZYNUM_LAYOUT_ASSERT static_assert
#define ZYNUM_LAYOUT_ALIGNOF alignof
#else
#define ZYNUM_LAYOUT_ASSERT _Static_assert
#define ZYNUM_LAYOUT_ALIGNOF _Alignof
#endif

ZYNUM_LAYOUT_ASSERT(sizeof(void *) == 8, "Zynum CPU ABI requires 64-bit pointers");

ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_const_buffer_view_v1) == 16 && ZYNUM_LAYOUT_ALIGNOF(zynum_const_buffer_view_v1) == 8 &&
    offsetof(zynum_const_buffer_view_v1, data) == 0 &&
    offsetof(zynum_const_buffer_view_v1, elements) == 8,
    "zynum_const_buffer_view_v1 layout");
ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_buffer_view_v1) == 16 && ZYNUM_LAYOUT_ALIGNOF(zynum_buffer_view_v1) == 8 &&
    offsetof(zynum_buffer_view_v1, data) == 0 &&
    offsetof(zynum_buffer_view_v1, elements) == 8,
    "zynum_buffer_view_v1 layout");
ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_workspace_v1) == 16 && ZYNUM_LAYOUT_ALIGNOF(zynum_workspace_v1) == 8 &&
    offsetof(zynum_workspace_v1, data) == 0 &&
    offsetof(zynum_workspace_v1, bytes) == 8,
    "zynum_workspace_v1 layout");
ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_const_matrix_view_v1) == 40 && ZYNUM_LAYOUT_ALIGNOF(zynum_const_matrix_view_v1) == 8 &&
    offsetof(zynum_const_matrix_view_v1, storage) == 0 &&
    offsetof(zynum_const_matrix_view_v1, rows) == 16 &&
    offsetof(zynum_const_matrix_view_v1, columns) == 24 &&
    offsetof(zynum_const_matrix_view_v1, leading_dimension) == 32,
    "zynum_const_matrix_view_v1 layout");
ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_matrix_view_v1) == 40 && ZYNUM_LAYOUT_ALIGNOF(zynum_matrix_view_v1) == 8 &&
    offsetof(zynum_matrix_view_v1, storage) == 0 &&
    offsetof(zynum_matrix_view_v1, rows) == 16 &&
    offsetof(zynum_matrix_view_v1, columns) == 24 &&
    offsetof(zynum_matrix_view_v1, leading_dimension) == 32,
    "zynum_matrix_view_v1 layout");
ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_complex_f64_v1) == 16 && ZYNUM_LAYOUT_ALIGNOF(zynum_complex_f64_v1) == 8 &&
    offsetof(zynum_complex_f64_v1, re) == 0 &&
    offsetof(zynum_complex_f64_v1, im) == 8,
    "zynum_complex_f64_v1 layout");
ZYNUM_LAYOUT_ASSERT(
    sizeof(zynum_workspace_size_v1) == 16 && ZYNUM_LAYOUT_ALIGNOF(zynum_workspace_size_v1) == 8 &&
    offsetof(zynum_workspace_size_v1, status) == 0 &&
    offsetof(zynum_workspace_size_v1, workspace_bytes) == 8,
    "zynum_workspace_size_v1 layout");

#undef ZYNUM_LAYOUT_ALIGNOF
#undef ZYNUM_LAYOUT_ASSERT

#endif
