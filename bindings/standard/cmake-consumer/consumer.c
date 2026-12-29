/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

/* Conventional LP64 only. This same object must run when linked to a
 * compatible external BLAS + LAPACKE + FFTW installation. */
#include <cblas.h>
#include <lapacke.h>
#include <fftw3.h>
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
        fftw_execute(plan);
        double z[4];
        memcpy(z, out, sizeof(z));
        REQUIRE(close_value(z[0], 10) && close_value(z[1], 0));
        REQUIRE(close_value(z[2], -8) && close_value(z[3], 0));
    }
    fftw_destroy_plan(plan);
    fftw_free(out);
    puts("BLAS, LAPACKE and FFTW pipeline passed");
    return 0;
}
