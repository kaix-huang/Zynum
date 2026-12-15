/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#include "suite.h"

#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    size_t nx, ny, nz;
    int mixed;
} grid_case;

static const double weights[] = {0.5, 1.25, 2.125};
static const double padding = -119.25;

enum { workspace_guard = 16, workspace_offset = workspace_guard + 1 };

typedef struct {
    unsigned char *storage;
    zynum_workspace_v1 view;
} guarded_workspace;

static guarded_workspace make_workspace(int64_t bytes) {
    REFERENCE_CHECK(bytes > 0 && (uint64_t)bytes <= SIZE_MAX - workspace_guard - workspace_offset);
    unsigned char *storage = reference_alloc((size_t)bytes + workspace_offset + workspace_guard, 1);
    memset(storage, 0xa5, workspace_offset);
    memset(storage + workspace_offset + (size_t)bytes, 0x5a, workspace_guard);
    /* An odd offset from allocator-aligned storage exercises byte alignment. */
    const guarded_workspace work = {storage, {storage + workspace_offset, bytes}};
    return work;
}

static void check_workspace(guarded_workspace work) {
    for (size_t i = 0; i < workspace_offset; ++i)
        REFERENCE_CHECK(work.storage[i] == 0xa5);
    const unsigned char *tail = work.storage + workspace_offset + (size_t)work.view.bytes;
    for (size_t i = 0; i < workspace_guard; ++i)
        REFERENCE_CHECK(tail[i] == 0x5a);
}

static size_t grid_points(grid_case grid) {
    return grid.nx * grid.ny * grid.nz;
}

static long double negative_laplacian(grid_case grid, const double *x, size_t index) {
    const size_t extents[] = {grid.nx, grid.ny, grid.nz};
    const size_t strides[] = {grid.ny * grid.nz, grid.nz, 1};
    long double value = 0;
    for (size_t axis = 0; axis < 3; ++axis) {
        const size_t extent = extents[axis];
        const size_t stride = strides[axis];
        const size_t coordinate = (index / stride) % extent;
        const size_t origin = index - coordinate * stride;
        const size_t left = origin + ((coordinate + extent - 1) % extent) * stride;
        const size_t right = origin + ((coordinate + 1) % extent) * stride;
        value += weights[axis] * (2.0L * x[index] - x[left] - x[right]);
    }
    return value;
}

static void verify_stencil(grid_case grid) {
    const size_t count = grid_points(grid);
    double *original = reference_alloc(count + 1, sizeof *original);
    double *input = reference_alloc(count + 1, sizeof *input);
    double *output = reference_alloc(count + 2, sizeof *output);
    for (size_t i = 0; i < count; ++i)
        original[i] = ((double)((i * 17 + 3) % 41) - 20) / 16;
    original[count] = padding;
    memcpy(input, original, (count + 1) * sizeof *input);
    for (size_t i = 0; i < count + 2; ++i)
        output[i] = padding;
    const guarded_workspace work = make_workspace(4096);
    const zynum_const_buffer_view_v1 source = {input, (int64_t)(count + 1)};
    const zynum_buffer_view_v1 destination = {output, (int64_t)(count + 2)};
    REFERENCE_CHECK(zynum_grid_periodic_laplacian_f64_v1(
        source, destination, (int64_t)grid.nx, (int64_t)grid.ny, (int64_t)grid.nz,
        weights[0], weights[1], weights[2], work.view) == ZYNUM_STATUS_OK);
    check_workspace(work);
    REFERENCE_CHECK(memcmp(input, original, (count + 1) * sizeof *input) == 0);
    for (size_t i = 0; i < count; ++i) {
        /* Dyadic data and weights make these small integer-scaled sums exact. */
        REFERENCE_CHECK(output[i] == -(double)negative_laplacian(grid, original, i));
    }
    REFERENCE_CHECK(output[count] == padding && output[count + 1] == padding);
    free(work.storage);
    free(output);
    free(input);
    free(original);
}

static double ordered_laplacian(grid_case grid, const double *x, size_t index,
                                const double coefficients[3]) {
    const size_t shape[] = {grid.nx, grid.ny, grid.nz};
    const size_t stride[] = {grid.ny * grid.nz, grid.nz, 1};
    volatile double twice_center = 2 * x[index];
    volatile double sum = 0;
    for (size_t axis = 0; axis < 3; ++axis) {
        const size_t coord = (index / stride[axis]) % shape[axis];
        const size_t origin = index - coord * stride[axis];
        const size_t left = (coord + shape[axis] - 1) % shape[axis];
        const size_t right = (coord + 1) % shape[axis];
        volatile double left_difference = x[origin + left * stride[axis]] - twice_center;
        volatile double difference = left_difference + x[origin + right * stride[axis]];
        volatile double weighted = coefficients[axis] * difference;
        sum += weighted;
    }
    return sum;
}

static void verify_ordered_stencil(void) {
    const size_t widths[] = {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 33, 65};
    const int rounds[] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
    const double coefficients[] = {0x1.e000000000001p-1, 0x1.0000000000001p+0, 0x1.c000000000001p-3};
    const double finite[] = {
        -0.0, 0.0, 1, -1, 0x1.0000000000001p-12, -0x1.fffffffffffffp-50,
        0x1.3f05a7b9d158cp+48, -0x1.1000000000003p+49, DBL_MIN, -DBL_MIN,
        0x1p-1074, -0x1p-1074,
    };
    const double special[] = {DBL_MAX, -DBL_MAX, INFINITY, NAN, -INFINITY, -0.0, 0.0, 1};
    fenv_t environment;
    REFERENCE_CHECK(feholdexcept(&environment) == 0);
    const guarded_workspace work = make_workspace(4096);
    for (size_t mode = 0; mode < sizeof rounds / sizeof rounds[0]; ++mode) {
        REFERENCE_CHECK(fesetround(rounds[mode]) == 0);
        for (size_t w = 0; w < sizeof widths / sizeof widths[0]; ++w) {
            for (size_t variant = 0; variant < 2; ++variant) {
                const grid_case grid = {variant == 0 ? 3u : 1u, 2, widths[w], 0};
                const size_t count = grid_points(grid);
                double *input = reference_alloc(count + 2, sizeof *input);
                double *saved = reference_alloc(count + 2, sizeof *saved);
                double *output = reference_alloc(count + 2, sizeof *output);
                input[0] = input[count + 1] = padding;
                for (size_t i = 0; i < count; ++i)
                    input[i + 1] = variant == 0 ? finite[(5 * i + w) % (sizeof finite / sizeof finite[0])]
                                               : special[(5 * i + w) % (sizeof special / sizeof special[0])];
                memcpy(saved, input, (count + 2) * sizeof *input);
                for (size_t i = 0; i < count + 2; ++i)
                    output[i] = padding;
                const zynum_const_buffer_view_v1 source = {input + 1, (int64_t)(count + 1)};
                const zynum_buffer_view_v1 destination = {output + 1, (int64_t)(count + 1)};
                REFERENCE_CHECK(zynum_grid_periodic_laplacian_f64_v1(
                    source, destination, (int64_t)grid.nx, (int64_t)grid.ny, (int64_t)grid.nz,
                    coefficients[0], coefficients[1], coefficients[2], work.view) == ZYNUM_STATUS_OK);
                REFERENCE_CHECK(fegetround() == rounds[mode]);
                REFERENCE_CHECK(memcmp(input, saved, (count + 2) * sizeof *input) == 0);
                for (size_t i = 0; i < count; ++i) {
                    const double expected = ordered_laplacian(grid, saved + 1, i, coefficients);
                    REFERENCE_CHECK(isnan(expected) ? isnan(output[i + 1])
                                                     : memcmp(&expected, output + i + 1, sizeof expected) == 0);
                }
                REFERENCE_CHECK(output[0] == padding && output[count + 1] == padding);
                check_workspace(work);
                free(output);
                free(saved);
                free(input);
            }
        }
    }
    REFERENCE_CHECK(fesetenv(&environment) == 0);
    free(work.storage);
    puts("ordered stencil: 96 cases across four rounding modes passed");
}

typedef struct {
    long double residual_ratio, forward_error, mean;
} poisson_errors;

static long double mean(const double *x, size_t count) {
    long double total = 0;
    for (size_t i = 0; i < count; ++i)
        total += x[i];
    return total / count;
}

static void make_solution(grid_case grid, double *x) {
    const long double tau = 2 * acosl(-1.0L);
    const size_t count = grid_points(grid);
    const size_t extents[] = {grid.nx, grid.ny, grid.nz};
    const size_t frequencies[][3] = {{1, 1, 1}, {1, 2, 0}, {0, 1, 2}};
    const long double amplitude[] = {1.0L, -0.375L, 0.25L};
    for (size_t index = 0; index < count; ++index) {
        const size_t coordinates[] = {
            index / (grid.ny * grid.nz), (index / grid.nz) % grid.ny, index % grid.nz
        };
        long double value = 0;
        for (size_t k = 0; k < (grid.mixed ? 3u : 1u); ++k) {
            long double phase = 0;
            for (size_t axis = 0; axis < 3; ++axis)
                phase += (long double)((frequencies[k][axis] * coordinates[axis]) % extents[axis]) /
                         extents[axis];
            value += amplitude[k] * cosl(tau * phase);
        }
        x[index] = (double)value;
    }
    const long double offset = mean(x, count);
    for (size_t i = 0; i < count; ++i)
        x[i] = (double)(x[i] - offset);
}

static void verify_poisson(grid_case grid, int reject_shift, poisson_errors *maximum) {
    const size_t count = grid_points(grid);
    const zynum_grid_periodic_poisson_options_f64_v1 options = {
        (int64_t)grid.nx, (int64_t)grid.ny, (int64_t)grid.nz,
        weights[0], weights[1], weights[2], 1e-11, 1e-10, 100
    };
    const zynum_grid_periodic_poisson_size_f64_v1 size =
        zynum_grid_periodic_poisson_requirements_f64_v1(options);
    REFERENCE_CHECK(size.status == ZYNUM_STATUS_OK && size.points == (int64_t)count);
    const guarded_workspace work = make_workspace(size.workspace_bytes);
    double *expected = reference_alloc(count, sizeof *expected);
    double *original_rhs = reference_alloc(count, sizeof *original_rhs);
    double *rhs = reference_alloc(count, sizeof *rhs);
    double *solution = reference_alloc(count + 2, sizeof *solution);
    make_solution(grid, expected);
    long double rhs_sq = 0;
    for (size_t i = 0; i < count; ++i) {
        original_rhs[i] = (double)negative_laplacian(grid, expected, i);
        rhs_sq += (long double)original_rhs[i] * original_rhs[i];
    }
    memcpy(rhs, original_rhs, count * sizeof *rhs);
    for (size_t i = 0; i < count + 2; ++i)
        solution[i] = padding;

    const zynum_const_buffer_view_v1 source = {rhs, (int64_t)count};
    const zynum_buffer_view_v1 destination = {solution, (int64_t)(count + 2)};
    zynum_grid_periodic_poisson_report_f64_v1 report =
        zynum_grid_periodic_poisson_f64_v1(source, destination, options, work.view);
    check_workspace(work);
    REFERENCE_CHECK(memcmp(rhs, original_rhs, count * sizeof *rhs) == 0);
    REFERENCE_CHECK(report.status == ZYNUM_STATUS_OK && report.has_final == 1);
    REFERENCE_CHECK(isfinite(report.residual_l2) && report.residual_l2 >= 0);
    REFERENCE_CHECK(report.termination_reason == ZYNUM_GRID_PERIODIC_POISSON_CONVERGED);
    REFERENCE_CHECK(solution[count] == padding && solution[count + 1] == padding);

    long double residual_sq = 0, error_sq = 0, expected_sq = 0;
    for (size_t i = 0; i < count; ++i) {
        REFERENCE_CHECK(isfinite(solution[i]));
        const long double residual = original_rhs[i] - negative_laplacian(grid, solution, i);
        const long double error = (long double)solution[i] - expected[i];
        residual_sq += residual * residual;
        error_sq += error * error;
        expected_sq += (long double)expected[i] * expected[i];
    }
    const long double target = fmaxl(options.absolute_tolerance_l2,
                                    options.relative_tolerance * sqrtl(rhs_sq));
    const long double ratio = sqrtl(residual_sq) / target;
    const long double forward_error = sqrtl(error_sq) / fmaxl(1.0L, sqrtl(expected_sq));
    const long double gauge = fabsl(mean(solution, count));
    REFERENCE_CHECK(ratio <= 1.001L && report.residual_l2 <= 1.001L * target);
    REFERENCE_CHECK(forward_error <= 1e-8L);
    REFERENCE_CHECK(gauge <= 1e-12L && fabs(report.solution_mean) <= 1e-12);
    maximum->residual_ratio = fmaxl(maximum->residual_ratio, ratio);
    maximum->forward_error = fmaxl(maximum->forward_error, forward_error);
    maximum->mean = fmaxl(maximum->mean, gauge);

    if (reject_shift) {
        for (size_t i = 0; i < count; ++i)
            original_rhs[i] += 1;
        memcpy(rhs, original_rhs, count * sizeof *rhs);
        for (size_t i = 0; i < count + 2; ++i)
            solution[i] = padding;
        /* Every periodic Laplacian image sums to zero. A nonzero mean in
         * the original RHS imposes an L2 residual floor of sqrt(n)*|mean|. */
        long double shifted_sq = 0;
        for (size_t i = 0; i < count; ++i)
            shifted_sq += (long double)original_rhs[i] * original_rhs[i];
        const long double floor = sqrtl((long double)count) * fabsl(mean(original_rhs, count));
        REFERENCE_CHECK(floor > fmaxl(options.absolute_tolerance_l2,
                                     options.relative_tolerance * sqrtl(shifted_sq)));
        report = zynum_grid_periodic_poisson_f64_v1(source, destination, options, work.view);
        check_workspace(work);
        REFERENCE_CHECK(memcmp(rhs, original_rhs, count * sizeof *rhs) == 0);
        REFERENCE_CHECK(report.status == ZYNUM_STATUS_NUMERICAL_FAILURE && report.has_final == 1);
        REFERENCE_CHECK(isfinite(report.residual_l2) && report.residual_l2 >= 0);
        REFERENCE_CHECK(report.termination_reason == ZYNUM_GRID_PERIODIC_POISSON_FINAL_RESIDUAL_REJECTED);
        REFERENCE_CHECK(report.residual_l2 >= floor * (1 - 8 * DBL_EPSILON));
        for (size_t i = 0; i < count + 2; ++i)
            REFERENCE_CHECK(solution[i] == padding);
    }
    free(solution);
    free(rhs);
    free(original_rhs);
    free(expected);
    free(work.storage);
}

static void verify_related_poisson(void) {
    const grid_case grid = {7, 5, 8, 1};
    const size_t count = grid_points(grid);
    const zynum_grid_periodic_poisson_options_f64_v1 options = {
        (int64_t)grid.nx, (int64_t)grid.ny, (int64_t)grid.nz,
        weights[0], weights[1], weights[2], 1e-12, 1e-10, 100
    };
    const zynum_grid_periodic_poisson_size_f64_v1 size =
        zynum_grid_periodic_poisson_requirements_f64_v1(options);
    REFERENCE_CHECK(size.status == ZYNUM_STATUS_OK && size.points == (int64_t)count);
    const guarded_workspace work = make_workspace(size.workspace_bytes);
    double *expected = reference_alloc(count, sizeof *expected);
    double *rhs = reference_alloc(count, sizeof *rhs);
    double *warm = reference_alloc(count + 1, sizeof *warm);
    double *cold = reference_alloc(count + 1, sizeof *cold);
    make_solution(grid, expected);
    for (size_t i = 0; i < count; ++i)
        rhs[i] = (double)negative_laplacian(grid, expected, i);
    const zynum_const_buffer_view_v1 source = {rhs, (int64_t)count};
    const zynum_buffer_view_v1 warm_view = {warm, (int64_t)(count + 1)};
    const zynum_buffer_view_v1 cold_view = {cold, (int64_t)(count + 1)};
    warm[count] = cold[count] = padding;
    const zynum_grid_periodic_poisson_report_f64_v1 first =
        zynum_grid_periodic_poisson_f64_v1(source, warm_view, options, work.view);
    REFERENCE_CHECK(first.status == ZYNUM_STATUS_OK && first.has_final);

    /* Perturb one Fourier mode while keeping the other modes and stencil. */
    const long double tau = 2 * acosl(-1.0L);
    for (size_t i = 0; i < count; ++i) {
        const size_t x = i / (grid.ny * grid.nz);
        expected[i] += (double)(0.125L * cosl(tau * x / grid.nx));
    }
    const long double expected_mean = mean(expected, count);
    long double rhs_sq = 0;
    for (size_t i = 0; i < count; ++i) {
        rhs[i] = (double)negative_laplacian(grid, expected, i);
        rhs_sq += (long double)rhs[i] * rhs[i];
    }
    const zynum_grid_periodic_poisson_report_f64_v1 baseline =
        zynum_grid_periodic_poisson_f64_v1(source, cold_view, options, work.view);
    const zynum_const_buffer_view_v1 previous = {warm, (int64_t)(count + 1)};
    const zynum_grid_periodic_poisson_report_f64_v1 continued =
        zynum_grid_periodic_poisson_with_initial_f64_v1(source, previous, warm_view, options, work.view);
    REFERENCE_CHECK(baseline.status == ZYNUM_STATUS_OK && baseline.has_final);
    REFERENCE_CHECK(continued.status == ZYNUM_STATUS_OK && continued.has_final);
    const long double target = fmaxl(options.absolute_tolerance_l2,
                                     options.relative_tolerance * sqrtl(rhs_sq));
    const double *solutions[] = {cold, warm};
    for (size_t variant = 0; variant < 2; ++variant) {
        const double *values = solutions[variant];
        long double residual_sq = 0;
        for (size_t i = 0; i < count; ++i) {
            const double reference_rhs = (double)negative_laplacian(grid, expected, i);
            REFERENCE_CHECK(rhs[i] == reference_rhs);
            const long double residual = reference_rhs - negative_laplacian(grid, values, i);
            residual_sq += residual * residual;
            REFERENCE_CHECK(fabsl((long double)values[i] - (expected[i] - expected_mean)) <= 1e-8L);
        }
        REFERENCE_CHECK(sqrtl(residual_sq) <= 1.001L * target);
        REFERENCE_CHECK(fabsl(mean(values, count)) <= 1e-12L && values[count] == padding);
    }
    REFERENCE_CHECK(continued.iterations > 0 && continued.action_count < baseline.action_count);
    check_workspace(work);
    printf("related Poisson: cold actions=%llu, reused initial actions=%llu\n",
           (unsigned long long)baseline.action_count, (unsigned long long)continued.action_count);
    free(cold);
    free(warm);
    free(rhs);
    free(expected);
    free(work.storage);
}

enum { spectral_rows = 257, spectral_max_orders = 128 };

typedef struct {
    const double *diagonal;
    int64_t width, calls;
} diagonal_operator;

static int32_t apply_diagonal(void *opaque, zynum_const_matrix_view_v1 input,
                              zynum_matrix_view_v1 output) {
    diagonal_operator *op = opaque;
    REFERENCE_CHECK(input.rows == spectral_rows && input.columns == op->width);
    REFERENCE_CHECK(input.leading_dimension == input.rows);
    REFERENCE_CHECK(input.storage.elements == input.rows * input.columns);
    REFERENCE_CHECK(output.rows == input.rows && output.columns == input.columns);
    REFERENCE_CHECK(output.leading_dimension == output.rows);
    REFERENCE_CHECK(output.storage.elements == input.storage.elements);
    REFERENCE_CHECK(input.storage.data != NULL && output.storage.data != NULL);
    const double *x = input.storage.data;
    double *y = output.storage.data;
    for (int64_t j = 0; j < input.columns; ++j)
        for (int64_t i = 0; i < input.rows; ++i)
            y[i + j * output.leading_dimension] = op->diagonal[i] * x[i + j * input.leading_dimension];
    ++op->calls;
    return 0;
}

typedef struct {
    long double absolute, fraction;
} spectral_errors;

static void check_spectral_value(double output, long double exact, long double scale,
                                 size_t orders, spectral_errors *maximum) {
    const long double limit = 16.0L * DBL_EPSILON * orders * orders * fmaxl(1.0L, scale);
    const long double error = fabsl(output - exact);
    REFERENCE_CHECK(isfinite(output) && error <= limit);
    maximum->absolute = fmaxl(maximum->absolute, error);
    maximum->fraction = fmaxl(maximum->fraction, error / limit);
}

static void verify_chebyshev(int64_t width, int64_t orders, const double *diagonal,
                             const long double *basis, spectral_errors *maximum) {
    enum { input_ld = spectral_rows + 3 };
    const size_t input_count = (size_t)(input_ld * width) + 1;
    double *original = reference_alloc(input_count, sizeof *original);
    double *input = reference_alloc(input_count, sizeof *input);
    for (size_t i = 0; i < input_count; ++i)
        original[i] = padding;
    for (int64_t j = 0; j < width; ++j)
        for (int64_t i = 0; i < spectral_rows; ++i)
            original[i + j * input_ld] = ((double)((i * 13 + j * 7) % 31) - 15) / 16;
    memcpy(input, original, input_count * sizeof *input);
    const zynum_const_matrix_view_v1 x =
        reference_const_matrix(input, (int64_t)input_count, spectral_rows, width, input_ld);

    double original_coefficients[spectral_max_orders], coefficients[spectral_max_orders];
    long double coefficient_norm = 0;
    long double polynomial[spectral_rows];
    for (int64_t k = 0; k < orders; ++k) {
        original_coefficients[k] = (k % 2 == 0 ? 1.0 : -1.0) / (16u << (k % 5));
        coefficient_norm += fabs(original_coefficients[k]);
    }
    const size_t coefficient_bytes = (size_t)orders * sizeof coefficients[0];
    memcpy(coefficients, original_coefficients, coefficient_bytes);
    for (size_t i = 0; i < spectral_rows; ++i) {
        polynomial[i] = 0;
        for (int64_t k = 0; k < orders; ++k)
            polynomial[i] += original_coefficients[k] * basis[k * spectral_rows + i];
    }

    for (uint32_t kind = ZYNUM_SPECTRAL_CHEBYSHEV_SERIES;
         kind <= ZYNUM_SPECTRAL_CHEBYSHEV_MOMENTS; ++kind) {
        const int series = kind == ZYNUM_SPECTRAL_CHEBYSHEV_SERIES;
        const int64_t rows = series ? spectral_rows : orders;
        const int64_t ld = rows + 2;
        const int64_t elements = ld * width + 1;
        const zynum_workspace_size_v1 size =
            zynum_spectral_chebyshev_requirements_f64_v1(kind, spectral_rows, width, orders);
        REFERENCE_CHECK(size.status == ZYNUM_STATUS_OK);
        const guarded_workspace work = make_workspace(size.workspace_bytes);
        double *output = reference_alloc((size_t)elements, sizeof *output);
        for (int64_t i = 0; i < elements; ++i)
            output[i] = padding;
        const zynum_matrix_view_v1 y = reference_matrix(output, elements, rows, width, ld);
        diagonal_operator op = {diagonal, width, 0};
        const zynum_const_buffer_view_v1 weights_view = {coefficients, orders};
        const zynum_spectral_chebyshev_report_f64_v1 report = series
            ? zynum_spectral_chebyshev_series_f64_v1(
                  x, y, weights_view, -0.5, 2.0, apply_diagonal, &op, work.view)
            : zynum_spectral_chebyshev_moments_f64_v1(
                  x, y, orders, -0.5, 2.0, apply_diagonal, &op, work.view);
        check_workspace(work);
        REFERENCE_CHECK(memcmp(input, original, input_count * sizeof *input) == 0);
        REFERENCE_CHECK(memcmp(coefficients, original_coefficients, coefficient_bytes) == 0);
        REFERENCE_CHECK(report.status == ZYNUM_STATUS_OK && report.phase == ZYNUM_SPECTRAL_CHEBYSHEV_COMPLETE);
        REFERENCE_CHECK(report.callback_status == 0 && op.calls == orders - 1);
        REFERENCE_CHECK(report.callbacks_returned == (uint64_t)op.calls);
        REFERENCE_CHECK(report.order == orders - 1 && report.callback_order == orders - 1);
        REFERENCE_CHECK(output[ld * width] == padding);
        for (int64_t j = 0; j < width; ++j) {
            const double *column = original + j * input_ld;
            REFERENCE_CHECK(output[rows + j * ld] == padding && output[rows + 1 + j * ld] == padding);
            if (series) {
                for (size_t i = 0; i < spectral_rows; ++i)
                    check_spectral_value(output[i + j * ld], column[i] * polynomial[i],
                                         fabs(column[i]) * coefficient_norm, (size_t)orders, maximum);
            } else {
                long double energy = 0;
                for (size_t i = 0; i < spectral_rows; ++i)
                    energy += (long double)column[i] * column[i];
                for (int64_t k = 0; k < orders; ++k) {
                    long double moment = 0;
                    for (size_t i = 0; i < spectral_rows; ++i)
                        moment += (long double)column[i] * column[i] * basis[k * spectral_rows + i];
                    check_spectral_value(output[k + j * ld], moment, energy, (size_t)(k + 1), maximum);
                }
            }
        }
        free(output);
        free(work.storage);
    }
    free(input);
    free(original);
}

void verify_grid_spectral(void) {
    const grid_case grids[] = {
        {1, 1, 1, 0}, {1, 2, 3, 1}, {2, 3, 1, 1}, {3, 1, 2, 1}, {2, 2, 2, 1},
        {3, 5, 7, 1}, {21, 16, 19, 1}, {17, 17, 17, 1}, {32, 32, 32, 0},
        {56, 56, 56, 0}, {72, 72, 72, 0},
    };
    const size_t grid_count = sizeof grids / sizeof grids[0];
    poisson_errors poisson = {0};
    for (size_t i = 0; i < grid_count; ++i) {
        verify_stencil(grids[i]);
        verify_poisson(grids[i], i == 1, &poisson);
    }
    printf("grid: %zu stencils exact; %zu Poisson solves and 1 inconsistent RHS rejection; "
           "max residual/target=%.3e forward=%.3e |mean|=%.3e\n",
           grid_count, grid_count, (double)poisson.residual_ratio,
           (double)poisson.forward_error, (double)poisson.mean);
    verify_ordered_stencil();
    verify_related_poisson();

    double diagonal[spectral_rows];
    long double *basis = reference_alloc(spectral_max_orders * spectral_rows, sizeof *basis);
    for (size_t i = 0; i < spectral_rows; ++i) {
        const long double scaled = ((long double)i - 128) / 128;
        diagonal[i] = (double)(0.75L + 1.25L * scaled);
        const long double theta = acosl(scaled);
        for (size_t k = 0; k < spectral_max_orders; ++k) {
            long double value;
            if (i == 0)
                value = k % 2 == 0 ? 1 : -1;
            else if (i == 128) {
                const int cycle[] = {1, 0, -1, 0};
                value = cycle[k % 4];
            } else if (i == 256)
                value = 1;
            else
                value = cosl(k * theta);
            basis[k * spectral_rows + i] = value;
        }
    }
    const int64_t widths[] = {1, 8, 32};
    const int64_t orders[] = {32, 64, 128};
    spectral_errors spectral = {0};
    for (size_t w = 0; w < sizeof widths / sizeof widths[0]; ++w)
        for (size_t n = 0; n < sizeof orders / sizeof orders[0]; ++n)
            verify_chebyshev(widths[w], orders[n], diagonal, basis, &spectral);
    printf("spectral: 18 Chebyshev cases; max absolute error=%.3e error/bound=%.3e\n",
           (double)spectral.absolute, (double)spectral.fraction);
    free(basis);
}
