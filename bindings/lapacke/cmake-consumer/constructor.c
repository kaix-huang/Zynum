/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 *
 * Model a client already compiled with an external C99 complex constructor.
 * Deliberately independent of the SDK's inline definition. */
#include <complex.h>
#include <math.h>
#include <string.h>

extern double _Complex lapack_make_complex_double(double, double);

int main(void) {
    const double inputs[][2] = {
        { 1.25, -7.5 }, { -0.0, 0.0 }, { 0.0, -0.0 },
        { INFINITY, -2.0 }, { 3.0, -INFINITY }
    };
    for (size_t i = 0; i < sizeof(inputs) / sizeof(inputs[0]); ++i) {
        const double _Complex z = lapack_make_complex_double(inputs[i][0], inputs[i][1]);
        if (memcmp(&z, inputs[i], sizeof(z)) != 0) return 1;
    }
    return 0;
}
