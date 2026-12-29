/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

/* This translation unit uses only conventional LP64 CBLAS. Its object
 * file is intentionally reused unchanged with each selected library. */
#include <cblas.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

static int equivalent(double a, double b) {
    return isfinite(a) && fabs(a - b) <= 2e-12 * (1.0 + fabs(b));
}

int main(void) {
    const double a[] = {1, 2, 3, -7, -7, 4, 5, 6, -7, -7};
    const double b[] = {2, -3, 4, -7, 5, 2, 1, -7};
    double c[] = {NAN, NAN, -7, NAN, NAN, -7};
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                2, 2, 3, 1, a, 5, b, 4, 0, c, 3);
    if (!equivalent(c[0], 8) || !equivalent(c[1], 12) ||
        !equivalent(c[3], 17) || !equivalent(c[4], 36) ||
        c[2] != -7 || c[5] != -7) return 1;

    const double v[] = {1, -2, 3};
    double y[] = {1, -9, 2, -9};
    cblas_dgemv(CblasRowMajor, CblasNoTrans, 2, 3, 0.5, a, 5, v, 1, -1, y, 2);
    if (!equivalent(y[0], 2) || !equivalent(y[2], 4) || y[1] != -9 || y[3] != -9) return 2;
    const double values[] = {-1, 300, 7, 900, -7};
    if (cblas_idamax(3, values, 2) != 1) return 3;

    double gram[] = {NAN, -37, NAN, NAN};
    cblas_dsyrk(CblasColMajor, CblasUpper, CblasTrans, 2, 3, 1, a, 5, 0, gram, 2);
    if (!equivalent(gram[0], 14) || !equivalent(gram[2], 32) ||
        !equivalent(gram[3], 77) || gram[1] != -37) return 4;
    const double upper[] = {2, -101, 3, 4};
    double x[] = {8, 8};
    cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans,
                CblasNonUnit, 2, 1, 1, upper, 2, x, 2);
    if (!equivalent(x[0], 1) || !equivalent(x[1], 2)) return 5;

    const double u[] = {1, 2, 3, -1};
    const double w[] = {2, 1, 0, -1};
    const double one[] = {1, 0}, zero[] = {0, 0};
    double z[] = {NAN, NAN};
    cblas_zgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                1, 1, 2, one, u, 2, w, 2, zero, z, 1);
    if (!equivalent(z[0], 5) || !equivalent(z[1], -6)) return 6;
    puts("LP64 CBLAS numerical checks passed");
    return 0;
}
