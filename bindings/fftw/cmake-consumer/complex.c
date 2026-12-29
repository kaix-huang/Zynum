/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */
#include <complex.h>
#include <fftw3.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* The C99 complex representation selected by the conventional FFTW header
 * has the same underlying layout as the two-double arrays used by C++. */
int main(void) {
    fftw_complex *in = fftw_alloc_complex(3), *out = fftw_alloc_complex(3);
    if (in == NULL || out == NULL) return EXIT_FAILURE;
    in[0] = 1.0 + 2.0 * I;
    in[1] = 3.0 - 1.0 * I;
    in[2] = -4.0 + 3.0 * I;
    fftw_plan plan = fftw_plan_dft_1d(3, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    if (plan == NULL) return EXIT_FAILURE;
    fftw_execute(plan);
    for (int k = 0; k < 3; ++k) {
        double complex expected = 0.0;
        for (int x = 0; x < 3; ++x)
            expected += in[x] * cexp(-2.0 * acos(-1.0) * I * (double)(x * k) / 3.0);
        if (!isfinite(creal(out[k])) || !isfinite(cimag(out[k])) || cabs(out[k] - expected) > 1e-12)
            return EXIT_FAILURE;
    }
    fftw_destroy_plan(plan);
    fftw_free(in);
    fftw_free(out);
    puts("C99 complex ABI passed");
    return EXIT_SUCCESS;
}
