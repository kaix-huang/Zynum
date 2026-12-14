/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#ifndef ZYNUM_REFERENCE_SUITE_H
#define ZYNUM_REFERENCE_SUITE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <zynum/cpu.h>

static inline void reference_check(int passed, const char *function, int line, const char *condition) {
    if (!passed) {
        fprintf(stderr, "%s:%d: %s\n", function, line, condition);
        exit(EXIT_FAILURE);
    }
}

#define REFERENCE_CHECK(condition) reference_check(!!(condition), __func__, __LINE__, #condition)

static inline void *reference_alloc(size_t count, size_t size) {
    REFERENCE_CHECK(size != 0 && count <= SIZE_MAX / size);
    void *data = calloc(count == 0 ? 1 : count, size);
    REFERENCE_CHECK(data != NULL);
    return data;
}

static inline zynum_const_matrix_view_v1 reference_const_matrix(
        const void *data, int64_t elements, int64_t rows, int64_t columns, int64_t leading_dimension) {
    const zynum_const_matrix_view_v1 view = {{data, elements}, rows, columns, leading_dimension};
    return view;
}

static inline zynum_matrix_view_v1 reference_matrix(
        void *data, int64_t elements, int64_t rows, int64_t columns, int64_t leading_dimension) {
    const zynum_matrix_view_v1 view = {{data, elements}, rows, columns, leading_dimension};
    return view;
}

void verify_dense(void);
void verify_eigen(void);
void verify_grid_spectral(void);

#endif
