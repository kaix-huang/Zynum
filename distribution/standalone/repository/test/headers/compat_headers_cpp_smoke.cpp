// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <zynum/blas/blas.h>
#include <zynum/blas/cblas.h>

static_assert(sizeof("%" CBLAS_IFMT) >= 3, "integer format");

#include <type_traits>

/* The function types must match a standard LP64 CBLAS client. */
using iamax_real32 = size_t (*)(int32_t, const float *, int32_t);
using iamax_real64 = size_t (*)(int32_t, const double *, int32_t);
using iamax_complex = size_t (*)(int32_t, const void *, int32_t);
using complex_axpy = void (*)(int32_t, const void *, const void *, int32_t, void *, int32_t);
using complex_dot = void (*)(int32_t, const void *, int32_t, const void *, int32_t, void *);
using complex_gemm = void (*)(CBLAS_LAYOUT, CBLAS_TRANSPOSE, CBLAS_TRANSPOSE, int32_t, int32_t, int32_t,
                              const void *, const void *, int32_t, const void *, int32_t, const void *, void *, int32_t);
using complex_rotg = void (*)(void *, void *, double *, void *);
using complex_rot = void (*)(int32_t, void *, int32_t, void *, int32_t, double, double);
#define CHECK_SIGNATURE(function, type) static_assert(std::is_same<decltype(&(function)), type>::value, #function)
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
CHECK_SIGNATURE(cblas_zrotg, complex_rotg);
CHECK_SIGNATURE(cblas_zdrot, complex_rot);
#undef CHECK_SIGNATURE

static_assert(std::is_same<enum CBLAS_LAYOUT, enum CBLAS_ORDER>::value, "CBLAS layout tag alias");
static_assert(CblasNoTrans == 111 && CblasTrans == 112 && CblasConjTrans == 113, "CBLAS transpose values");

static_assert(CblasRowMajor == 101, "CBLAS enum value drifted");
static_assert(sizeof(zynum_blas_int) == 4, "Zynum BLAS currently uses LP64 BLAS integers");

int main() {
    zynum_blas_int n = 1;
    zynum_blas_complex_double alpha{1.0, 0.0};
    zynum_blas_complex_double x[1]{{1.0, 0.0}};
    zynum_blas_complex_double y[1]{{0.0, 0.0}};
    zynum_blas_complex_double out{0.0, 0.0};

    cblas_zaxpy(n, &alpha, x, 1, y, 1);
    cblas_zdotc_sub(n, x, 1, y, 1, &out);
    if (out.real != 1.0 || out.imag != 0.0) return 1;
    zaxpy_(&n, &alpha, x, &n, y, &n);
    zdotc_sub_(&n, x, &n, y, &n, &out);
    return out.real != 2.0 || out.imag != 0.0;
}
