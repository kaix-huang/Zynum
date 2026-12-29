/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */
#include <fftw3.h>
#include <stdint.h>

/* This translation unit is compiled by the SDK producer for its actual
 * target, independently of the Zig implementation. */
_Static_assert(INT32_MAX == 2147483647, "32-bit integer ABI");
_Static_assert(sizeof(ptrdiff_t) == 8, "signed 64-bit guru ABI");
_Static_assert((ptrdiff_t)-1 < 0, "signed guru ABI");
_Static_assert(FFTW_FORWARD == -1 && FFTW_BACKWARD == 1, "FFT direction ABI");
_Static_assert(FFTW_DHT == 2 && FFTW_ESTIMATE == 64 && FFTW_UNALIGNED == 2,
               "Hartley plan ABI");

/* A compiler can reject a change in a declaration independently of the
 * numerical implementation. Top-level qualifiers on parameters do not alter
 * C function types. */
_Static_assert(_Generic(&fftw_plan_guru64_r2r,
    fftw_plan (*)(int, const fftw_iodim64 *, int, const fftw_iodim64 *, double *, double *, const fftw_r2r_kind *, unsigned): 1,
    default: 0), "guru64 r2r C signature");
_Static_assert(_Generic(&fftw_plan_dft_r2c_3d,
    fftw_plan (*)(int, int, int, double *, fftw_complex *, unsigned): 1,
    default: 0), "3D r2c C signature");
_Static_assert(_Generic(&fftw_plan_dft_c2r_3d,
    fftw_plan (*)(int, int, int, fftw_complex *, double *, unsigned): 1,
    default: 0), "3D c2r C signature");
_Static_assert(_Generic(&fftw_execute_r2r,
    void (*)(fftw_plan, double *, double *): 1,
    default: 0), "new-array R2R C signature");
