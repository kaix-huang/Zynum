/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

/* Conventional LP64 names, with optional _64 sparse calls. Relink with a
 * compatible external BLAS + LAPACKE + FFTW installation. */
#include <cblas.h>
#include <lapacke.h>
#include <fftw3.h>
#ifdef ZYNUM_TEST_WITH_SPARSE
#include <mkl_spblas.h>
#include <zynum/standard/mkl_spblas.h>
#if ZYNUM_SPARSE_ABI_VERSION != 1
#error "Expected the LP64 sparse header"
#endif
#endif
#if ZYNUM_CBLAS_ABI_VERSION != 1 || ZYNUM_LAPACKE_ABI_VERSION != 1 || ZYNUM_FFTW_ABI_VERSION != 1
#error "A different provider supplied the compatibility headers"
#endif
/* Fully qualified and conventional includes in one target must agree. */
#include <zynum/standard/cblas.h>
#include <zynum/standard/lapacke.h>
#include <zynum/standard/fftw3.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

#define REQUIRE(expr) do { if (!(expr)) { \
    fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); return 1; \
} } while (0)

static int close_value(double a, double b) {
    return isfinite(a) && fabs(a - b) <= 2e-12 * (1 + fabs(b));
}

int main(void) {
    const double a[] = {2, 1, -4, 1, 2, -4};
    double g[6] = {0, 0, 71, 0, 0, 91};
    double w[2] = {0, 0};
    fftw_complex *out = fftw_alloc_complex(2);
    REQUIRE(sizeof(lapack_int) == 4 && sizeof(*out) == 2 * sizeof(double));
    REQUIRE(out != NULL);
    fftw_plan plan = fftw_plan_dft_r2c_1d(2, w, out, FFTW_ESTIMATE);
    REQUIRE(plan != NULL);
#ifdef ZYNUM_TEST_WITH_SPARSE
    /* Keep one CSR handle alive across the full dense and FFT pipeline. */
    MKL_INT row[] = {0, 2, 4}, col[] = {0, 1, 0, 1};
    double values[] = {5, 4, 4, 5};
    sparse_matrix_t csr = NULL;
    const struct matrix_descr general = {
        SPARSE_MATRIX_TYPE_GENERAL, SPARSE_FILL_MODE_LOWER, SPARSE_DIAG_NON_UNIT
    };
    REQUIRE(mkl_sparse_d_create_csr(&csr, SPARSE_INDEX_BASE_ZERO, 2, 2,
                                    row, row + 1, col, values) == SPARSE_STATUS_SUCCESS);
#endif
#ifdef ZYNUM_TEST_WITH_EXPLICIT64
    /* Keep both handles live. The eigenvectors below use the LP64 drivers. */
    REQUIRE(sizeof(MKL_INT) == 4 && sizeof(MKL_INT64) == 8);
    MKL_INT64 rows64[] = {0, 2, 4}, cols64[] = {0, 1, 0, 1};
    sparse_matrix_t wide = NULL;
    REQUIRE(mkl_sparse_d_create_csr_64(&wide, SPARSE_INDEX_BASE_ZERO, 2, 2,
                                       rows64, rows64 + 1, cols64, values) == SPARSE_STATUS_SUCCESS);
#endif
    for (int i = 0; i < 3; ++i) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, 2, 2, 2,
                    1.0, a, 3, a, 3, 0.0, g, 3);
        REQUIRE(g[0] == 5 && g[1] == 4 && g[3] == 4 && g[4] == 5);
        REQUIRE(LAPACKE_dsyevd(LAPACK_ROW_MAJOR, 'V', 'U', 2, g, 3, w) == 0);
        REQUIRE(close_value(w[0], 1) && close_value(w[1], 9));
        REQUIRE(g[2] == 71 && g[5] == 91);
        REQUIRE(cblas_idamax(2, w, 1) == 1);
        for (int k = 0; k < 2; ++k) {
            REQUIRE(close_value(5 * g[k] + 4 * g[3 + k], w[k] * g[k]));
            REQUIRE(close_value(4 * g[k] + 5 * g[3 + k], w[k] * g[3 + k]));
        }
#ifdef ZYNUM_TEST_WITH_SPARSE
        double y[] = {-1, -1, 17, -1, -1, 19};
        REQUIRE(mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, csr, general,
                                SPARSE_LAYOUT_ROW_MAJOR, g, 2, 3, 0.0, y, 3)
                == SPARSE_STATUS_SUCCESS);
#ifdef ZYNUM_TEST_WITH_EXPLICIT64
        double other[] = {0, 0, 23, 0, 0, 29};
        REQUIRE(mkl_sparse_d_mm_64(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, wide, general,
                                   SPARSE_LAYOUT_ROW_MAJOR, g, 2, 3, 0.0, other, 3)
                == SPARSE_STATUS_SUCCESS);
        REQUIRE(other[2] == 23 && other[5] == 29);
        for (int k = 0; k < 2; ++k) {
            REQUIRE(close_value(y[k], other[k]) && close_value(y[3 + k], other[3 + k]));
        }
#endif
        for (int k = 0; k < 2; ++k) {
            REQUIRE(close_value(y[k], w[k] * g[k]));
            REQUIRE(close_value(y[3 + k], w[k] * g[3 + k]));
        }
        REQUIRE(y[2] == 17 && y[5] == 19 && g[2] == 71 && g[5] == 91);
#endif
        fftw_execute(plan);
        double z[4];
        memcpy(z, out, sizeof(z));
        REQUIRE(close_value(z[0], 10) && close_value(z[1], 0));
        REQUIRE(close_value(z[2], -8) && close_value(z[3], 0));
    }
    fftw_destroy_plan(plan);
    fftw_free(out);
#ifdef ZYNUM_TEST_WITH_EXPLICIT64
    REQUIRE(mkl_sparse_destroy_64(wide) == SPARSE_STATUS_SUCCESS);
#endif
#ifdef ZYNUM_TEST_WITH_SPARSE
    REQUIRE(mkl_sparse_destroy(csr) == SPARSE_STATUS_SUCCESS);
    puts("BLAS, LAPACKE, Sparse and FFTW pipeline passed");
#else
    puts("BLAS, LAPACKE and FFTW pipeline passed");
#endif
    return 0;
}
