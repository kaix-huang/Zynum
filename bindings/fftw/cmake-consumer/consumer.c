/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */
#define FFTW_NO_Complex
#include <fftw3.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(condition) do {                                                    \
    if (!(condition)) {                                                          \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #condition);             \
        exit(EXIT_FAILURE);                                                      \
    }                                                                            \
} while (0)

static const double tau = 6.283185307179586476925286766559;
static void near(double actual, double expected) {
    if (fabs(actual - expected) > 5e-11 * (1.0 + fabs(expected)) || !isfinite(actual)) {
        fprintf(stderr, "actual %.17g, expected %.17g\n", actual, expected);
        exit(EXIT_FAILURE);
    }
}

static void one_dimensional(void) {
    enum { length = 17 };
    fftw_complex *input = fftw_alloc_complex(length);
    fftw_complex *spectrum = fftw_alloc_complex(length);
    fftw_complex *restored = fftw_alloc_complex(length);
    CHECK(input != NULL && spectrum != NULL && restored != NULL);
    for (int index = 0; index < length; ++index) {
        input[index][0] = 0.3 * index - cos(index * 0.8);
        input[index][1] = 0.1 * index + sin(index * 0.6);
    }
    fftw_complex original[length];
    memcpy(original, input, sizeof(original));
    fftw_plan forward = fftw_plan_dft_1d(length, input, spectrum, FFTW_FORWARD, FFTW_ESTIMATE);
    fftw_plan backward = fftw_plan_dft_1d(length, spectrum, restored, FFTW_BACKWARD, FFTW_ESTIMATE);
    CHECK(forward != NULL && backward != NULL);
    CHECK(memcmp(original, input, sizeof(original)) == 0);
    fftw_execute(forward);
    for (int k = 0; k < length; ++k) {
        double real = 0.0, imag = 0.0;
        for (int x = 0; x < length; ++x) {
            const double theta = -tau * (double)(k * x) / (double)length;
            real += original[x][0] * cos(theta) - original[x][1] * sin(theta);
            imag += original[x][0] * sin(theta) + original[x][1] * cos(theta);
        }
        near(spectrum[k][0], real);
        near(spectrum[k][1], imag);
    }
    fftw_execute(backward);
    for (int x = 0; x < length; ++x) {
        near(restored[x][0], (double)length * original[x][0]);
        near(restored[x][1], (double)length * original[x][1]);
    }
    fftw_destroy_plan(backward);
    fftw_destroy_plan(forward);
    fftw_free(restored);
    fftw_free(spectrum);
    fftw_free(input);
}

static void volume(void) {
    enum { n0 = 3, n1 = 4, n2 = 5, total = n0 * n1 * n2, half = n2 / 2 + 1, complex_count = n0 * n1 * half };
    double original[total];
    double *input = fftw_alloc_real(total);
    fftw_complex *frequency = fftw_alloc_complex(complex_count);
    double *output = fftw_alloc_real(total);
    CHECK(input != NULL && frequency != NULL && output != NULL);
    for (int x = 0; x < total; ++x) original[x] = input[x] = sin(0.51 * x) + cos(0.21 * x) + 0.01 * x;
    fftw_plan forward = fftw_plan_dft_r2c_3d(n0, n1, n2, input, frequency, FFTW_ESTIMATE);
    fftw_plan backward = fftw_plan_dft_c2r_3d(n0, n1, n2, frequency, output, FFTW_ESTIMATE);
    CHECK(forward != NULL && backward != NULL);
    fftw_execute(forward);
    for (int k0 = 0; k0 < n0; ++k0) for (int k1 = 0; k1 < n1; ++k1) for (int k2 = 0; k2 < half; ++k2) {
        double real = 0.0, imag = 0.0;
        for (int x0 = 0; x0 < n0; ++x0) for (int x1 = 0; x1 < n1; ++x1) for (int x2 = 0; x2 < n2; ++x2) {
            const double theta = -tau * ((double)(k0 * x0) / (double)n0 + (double)(k1 * x1) / (double)n1 + (double)(k2 * x2) / (double)n2);
            const double value = original[(x0 * n1 + x1) * n2 + x2];
            real += value * cos(theta);
            imag += value * sin(theta);
        }
        const int index = (k0 * n1 + k1) * half + k2;
        near(frequency[index][0], real);
        near(frequency[index][1], imag);
    }
    fftw_execute(backward);
    for (int x = 0; x < total; ++x) near(output[x], (double)total * original[x]);
    fftw_destroy_plan(backward);
    fftw_destroy_plan(forward);
    fftw_free(output);
    fftw_free(frequency);
    fftw_free(input);
}

/* A panel can be processed by strided Hartley axes, with a cached 64-column
 * plan, a shorter tail plan, and new-array in-place execution per slab. */
enum { lines = 67, axis_length = 7, slabs = 3, slab_size = lines * axis_length, panel_size = slabs * slab_size, tile_columns = 64 };
typedef struct {
    fftw_plan full;
    fftw_plan tail;
    double *slab;
} HartleyTask;

static void *run_hartley(void *opaque) {
    HartleyTask *task = (HartleyTask *)opaque;
    fftw_execute_r2r(task->full, task->slab, task->slab);
    fftw_execute_r2r(task->tail, task->slab + tile_columns, task->slab + tile_columns);
    return NULL;
}

static void hartley(void) {
    double original[panel_size];
    double *data = (double *)fftw_malloc(panel_size * sizeof(double));
    CHECK(data != NULL);
    for (int i = 0; i < panel_size; ++i) original[i] = data[i] = sin(0.08 * i) + 0.03 * (i % 13);
    const fftw_iodim64 axis = { axis_length, lines, lines };
    const fftw_iodim64 full = { tile_columns, 1, 1 };
    const fftw_iodim64 tail = { lines - tile_columns, 1, 1 };
    const fftw_r2r_kind kind = FFTW_DHT;
    const unsigned flags = FFTW_ESTIMATE | FFTW_UNALIGNED;
    fftw_plan full_plan = fftw_plan_guru64_r2r(1, &axis, 1, &full, data, data, &kind, flags);
    fftw_plan tail_plan = fftw_plan_guru64_r2r(1, &axis, 1, &tail, data, data, &kind, flags);
    CHECK(full_plan != NULL && tail_plan != NULL);
    CHECK(memcmp(original, data, sizeof(original)) == 0);
    pthread_t thread[slabs];
    HartleyTask tasks[slabs];
    for (int s = 0; s < slabs; ++s) {
        tasks[s].full = full_plan;
        tasks[s].tail = tail_plan;
        tasks[s].slab = data + s * slab_size;
        CHECK(pthread_create(&thread[s], NULL, run_hartley, &tasks[s]) == 0);
    }
    for (int s = 0; s < slabs; ++s) CHECK(pthread_join(thread[s], NULL) == 0);
    for (int s = 0; s < slabs; ++s) for (int k = 0; k < axis_length; ++k) for (int col = 0; col < lines; ++col) {
        double expected = 0.0;
        for (int x = 0; x < axis_length; ++x) {
            double theta = tau * (double)(k * x) / (double)axis_length;
            expected += original[s * slab_size + x * lines + col] * (cos(theta) + sin(theta));
        }
        near(data[s * slab_size + k * lines + col], expected);
    }
    /* A second inverse Hartley transform needs the usual 1/N normalization. */
    for (int s = 0; s < slabs; ++s) run_hartley(&tasks[s]);
    for (int i = 0; i < panel_size; ++i) near(data[i] / (double)axis_length, original[i]);
    fftw_destroy_plan(tail_plan);
    fftw_destroy_plan(full_plan);
    fftw_free(data);
}

int main(void) {
    one_dimensional();
    volume();
    hartley();
    puts("FFTW serial double-precision SDK: DFT, real 3D and concurrent in-place guru64 Hartley passed");
    return 0;
}
