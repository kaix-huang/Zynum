// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <zynum/blas/blas.h>
#include <zynum/blas/cblas.h>

_Static_assert(sizeof("%" CBLAS_IFMT) >= 3, "integer format");

/* The function types must match a standard LP64 CBLAS client. */
typedef size_t (*iamax_real32)(int32_t, const float *, int32_t);
typedef size_t (*iamax_real64)(int32_t, const double *, int32_t);
typedef size_t (*iamax_complex)(int32_t, const void *, int32_t);
typedef void (*complex_axpy)(int32_t, const void *, const void *, int32_t, void *, int32_t);
typedef void (*complex_dot)(int32_t, const void *, int32_t, const void *, int32_t, void *);
typedef void (*complex_gemm)(CBLAS_ORDER, CBLAS_TRANSPOSE, CBLAS_TRANSPOSE, int32_t, int32_t, int32_t,
                             const void *, const void *, int32_t, const void *, int32_t, const void *, void *, int32_t);
typedef void (*complex_rotg)(void *, void *, float *, void *);
typedef void (*complex_rot)(int32_t, void *, int32_t, void *, int32_t, float, float);
#define CHECK_SIGNATURE(function, type) _Static_assert(_Generic(&(function), type: 1, default: 0), #function)
CHECK_SIGNATURE(cblas_isamax, iamax_real32);
CHECK_SIGNATURE(cblas_idamax, iamax_real64);
CHECK_SIGNATURE(cblas_icamax, iamax_complex);
CHECK_SIGNATURE(cblas_izamax, iamax_complex);
CHECK_SIGNATURE(cblas_caxpy, complex_axpy);
CHECK_SIGNATURE(cblas_zaxpy, complex_axpy);
CHECK_SIGNATURE(cblas_cdotu_sub, complex_dot);
CHECK_SIGNATURE(cblas_zdotc_sub, complex_dot);
CHECK_SIGNATURE(cblas_cgemm, complex_gemm);
CHECK_SIGNATURE(cblas_zgemm, complex_gemm);
CHECK_SIGNATURE(cblas_crotg, complex_rotg);
CHECK_SIGNATURE(cblas_csrot, complex_rot);
#undef CHECK_SIGNATURE

_Static_assert(_Generic((enum CBLAS_LAYOUT)CblasRowMajor, enum CBLAS_ORDER: 1, default: 0), "CBLAS layout tag alias");
_Static_assert(CblasRowMajor == 101 && CblasColMajor == 102, "CBLAS layout values");
_Static_assert(CblasNoTrans == 111 && CblasTrans == 112 && CblasConjTrans == 113, "CBLAS transpose values");
_Static_assert(CblasUpper == 121 && CblasLower == 122, "CBLAS triangle values");
_Static_assert(CblasNonUnit == 131 && CblasUnit == 132, "CBLAS diagonal values");
_Static_assert(CblasLeft == 141 && CblasRight == 142, "CBLAS side values");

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
