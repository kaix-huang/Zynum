// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <stdio.h>

#ifdef SOLVE_MKL
#include <mkl.h>
typedef MKL_INT pivot_index;
#else
#include <cblas.h>
#include <lapacke.h>
typedef lapack_int pivot_index;
#ifdef SOLVE_OPENBLAS
_Static_assert(sizeof(blasint) == 4, "Select LP64 OpenBLAS");
#elif ZYNUM_CBLAS_ABI_VERSION != 1 || ZYNUM_LAPACKE_ABI_VERSION != 1
#error "Expected the Zynum Standard headers"
#endif
#endif
_Static_assert(sizeof(pivot_index) == 4 && (pivot_index)-1 < 0, "Select LP64 LAPACKE");

int main(void) {
    // The first pivot swaps the two equations. All operations are exact in binary64.
    const double a[] = {0, 2, 1, 3};
    double lu[] = {0, 2, 1, 3};
    double x[] = {4, 7};
    double residual[] = {4, 7};
    pivot_index ipiv[2] = {0, 0};
    const pivot_index info = LAPACKE_dgesv(LAPACK_ROW_MAJOR, 2, 1, lu, 2, ipiv, x, 1);
    if (info != 0 || ipiv[0] != 2 || ipiv[1] != 2) {
        fprintf(stderr, "Unexpected solver status or pivots (%d, %d, %d)\n",
                (int)info, (int)ipiv[0], (int)ipiv[1]);
        return 1;
    }
    cblas_dgemv(CblasRowMajor, CblasNoTrans, 2, 2, 1.0, a, 2, x, 1, -1.0, residual, 1);
    printf("x = [%g, %g], Ax - b = [%g, %g]\n", x[0], x[1], residual[0], residual[1]);
    return !(x[0] == 1 && x[1] == 2 && residual[0] == 0 && residual[1] == 0);
}
