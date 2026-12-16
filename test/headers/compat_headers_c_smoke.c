// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <zynum/blas/blas.h>
#include <zynum/blas/cblas.h>

int main(void) {
    zynum_blas_int n = 1;
    zynum_blas_complex_float alpha = {1.0f, 0.0f};
    zynum_blas_complex_float x[1] = {{1.0f, 0.0f}};
    zynum_blas_complex_float y[1] = {{0.0f, 0.0f}};
    zynum_blas_complex_float out = {0.0f, 0.0f};

    cblas_caxpy(n, &alpha, x, 1, y, 1);
    cblas_cdotu_sub(n, x, 1, y, 1, &out);
    if (out.real != 1.0f || out.imag != 0.0f) return 1;
    caxpy_(&n, &alpha, x, &n, y, &n);
    cdotu_sub_(&n, x, &n, y, &n, &out);
    return out.real != 2.0f || out.imag != 0.0f;
}
