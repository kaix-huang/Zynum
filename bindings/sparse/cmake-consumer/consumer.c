/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 *
 * A single C11/C++ translation unit for the LP64 provider intersection.
 * Use only conventional declarations so the object can be relinked unchanged. */
/* Legacy C++ callers may wrap C library includes. */
#ifdef __cplusplus
extern "C" {
#endif
#include <mkl_spblas.h>
#ifdef __cplusplus
}
#endif
#include <stdio.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "failed at line %d: %s\n", __LINE__, #expr); return 1; \
} } while (0)
#define CALL(expr) CHECK((expr) == SPARSE_STATUS_SUCCESS)

static int real_csr(void) {
    /* [2 0 -1; 0 3 0] and a row-major two-column panel with padding. */
    MKL_INT row[] = {0, 2, 3}, col[] = {0, 2, 1};
    double values[] = {2, -1, 3};
    sparse_matrix_t a = NULL;
    const struct matrix_descr general = {
        SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_LOWER, SPARSE_DIAG_NON_UNIT
    };
    CALL(mkl_sparse_d_create_csr(&a, SPARSE_INDEX_BASE_ZERO, 2, 3, row, row + 1, col, values));
    sparse_index_base_t base;
    MKL_INT rows, cols, *starts, *ends, *indices;
    double *data;
    CALL(mkl_sparse_d_export_csr(a, &base, &rows, &cols, &starts, &ends, &indices, &data));
    CHECK(base == SPARSE_INDEX_BASE_ZERO && rows == 2 && cols == 3);
    CHECK(starts[0] == 0 && ends[0] == 2 && starts[1] == 2 && ends[1] == 3);
    CHECK(indices[1] == 2 && data[1] == -1);
    const double x[] = {1, 2, 101, 3, 4, 102, 5, 6, 103};
    double y[] = {5, 6, 201, 202, 7, 8, 203, 204};
    CALL(mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 2.0, a, general,
                         SPARSE_LAYOUT_ROW_MAJOR, x, 2, 3, -1.0, y, 4));
    CHECK(y[0] == -11 && y[1] == -10 && y[4] == 11 && y[5] == 16);
    CHECK(y[2] == 201 && y[3] == 202 && y[6] == 203 && y[7] == 204);
    const double v[] = {3, 4};
    double w[] = {1, 1, 1};
    CALL(mkl_sparse_d_mv(SPARSE_OPERATION_TRANSPOSE, 1.0, a, general, v, 0.0, w));
    CHECK(w[0] == 6 && w[1] == 12 && w[2] == -3);
    CALL(mkl_sparse_destroy(a));
    CHECK(row[2] == 3 && values[1] == -1);
    return 0;
}

static int complex_csc(void) {
    /* One-based CSC. A = [1+2i  0; -i  3-i]. */
    MKL_INT starts[] = {1, 3}, ends[] = {3, 4}, row[] = {1, 2, 2};
    MKL_Complex16 values[] = {{1, 2}, {0, -1}, {3, -1}};
    const MKL_Complex16 one = {1, 0}, zero = {0, 0};
    const struct matrix_descr general = {
        SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_LOWER, SPARSE_DIAG_NON_UNIT
    };
    sparse_matrix_t a = NULL;
    CALL(mkl_sparse_z_create_csc(&a, SPARSE_INDEX_BASE_ONE, 2, 2, starts, ends, row, values));
    const MKL_Complex16 x[] = {{1, 1}, {2, -1}};
    MKL_Complex16 y[] = {{0, 0}, {0, 0}};
    CALL(mkl_sparse_z_mv(SPARSE_OPERATION_NON_TRANSPOSE, one, a, general, x, zero, y));
    CHECK(y[0].real == -1 && y[0].imag == 3);
    CHECK(y[1].real == 6 && y[1].imag == -6);
    CALL(mkl_sparse_destroy(a));
    return 0;
}

int main(void) {
    CHECK(real_csr() == 0);
    CHECK(complex_csc() == 0);
    return 0;
}
