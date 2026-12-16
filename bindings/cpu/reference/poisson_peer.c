/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

/* Paired periodic Poisson fixtures using the installed Zynum and FFTW C APIs. */

#define _POSIX_C_SOURCE 200809L
#ifdef ZYNUM_PEER_FOURIER
#include <zynum/fourier.h>
#define WORKLOAD_GROUP "fourier"
#else
#include <zynum/grid.h>
#define WORKLOAD_GROUP "poisson"
#endif

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <fftw3.h>

_Static_assert(FLT_RADIX == 2 && DBL_MANT_DIG == 53 && sizeof(double) == 8,
               "the fixture requires binary64");

typedef struct {
    const char *name;
    int extent[3];
    double inverse_spacing_squared[3];
    bool broadband;
} grid;

typedef struct {
    long double rhs_mean;
    long double rhs_norm;
    long double limit;
    long double residual_norm;
    long double relative_solution_error;
    long double absolute_mean;
} accuracy;

static const double absolute_tolerance = 1e-11;
static const double relative_tolerance = 2e-10;
static const long double relative_solution_limit = 2e-8L;
static const long double absolute_mean_limit = 1e-12L;
static const double output_guard = 0x1.ab56p+17;

static void require(bool condition, const char *case_name, const char *detail) {
    if (!condition) {
        fprintf(stderr, "%s: %s\n", case_name, detail);
        exit(EXIT_FAILURE);
    }
}

static void *allocate(size_t bytes) {
    void *result = malloc(bytes);
    require(result != NULL, "setup", "allocation failed");
    return result;
}

static size_t point_count(grid mesh) {
    return (size_t)mesh.extent[0] * (size_t)mesh.extent[1] * (size_t)mesh.extent[2];
}

static size_t axis_stride(grid mesh, size_t axis) {
    if (axis == 0)
        return (size_t)mesh.extent[1] * (size_t)mesh.extent[2];
    if (axis == 1)
        return (size_t)mesh.extent[2];
    return 1;
}

static long double average(const double *values, size_t count) {
    long double sum = 0;
#ifdef ZYNUM_PEER_FOURIER
    long double correction = 0;
    for (size_t index = 0; index < count; ++index) {
        const long double term = (long double)values[index] - correction;
        const long double next = sum + term;
        correction = (next - sum) - term;
        sum = next;
    }
#else
    for (size_t index = 0; index < count; ++index)
        sum += values[index];
#endif
    return sum / (long double)count;
}

static long double apply_negative_laplacian(grid mesh, const double *values, size_t point) {
    const long double center = values[point];
    long double sum = 0;
    for (size_t axis = 0; axis < 3; ++axis) {
        const size_t stride = axis_stride(mesh, axis);
        const size_t length = (size_t)mesh.extent[axis];
        const size_t coordinate = (point / stride) % length;
        const size_t previous = coordinate == 0
            ? point + stride * (length - 1) : point - stride;
        const size_t next = coordinate == length - 1
            ? point - stride * (length - 1) : point + stride;
        sum += (long double)mesh.inverse_spacing_squared[axis] *
            ((center - values[previous]) + (center - values[next]));
    }
    return sum;
}

static long double fixed_noise(size_t point) {
    uint32_t x = (uint32_t)point + UINT32_C(0x9e3779b9);
    x = (x ^ (x >> 16)) * UINT32_C(0x7feb352d);
    x = (x ^ (x >> 15)) * UINT32_C(0x846ca68b);
    x ^= x >> 16;
    return ((long double)(x & UINT32_C(1023)) - 512) / 4096;
}

static void manufacture(grid mesh, bool related, double *solution, double *rhs) {
    const size_t count = point_count(mesh);
    const long double tau = 2 * acosl(-1.0L);
    for (size_t point = 0; point < count; ++point) {
        long double phase[3];
        for (size_t axis = 0; axis < 3; ++axis) {
            const size_t length = (size_t)mesh.extent[axis];
            const size_t coordinate = (point / axis_stride(mesh, axis)) % length;
            phase[axis] = tau * (long double)coordinate / (long double)length;
        }
        long double value = cosl(phase[0] + phase[1] + phase[2])
            - 0.375L * sinl(2 * phase[0] + phase[2])
            + 0.25L * cosl(phase[0] - 2 * phase[1]);
        if (mesh.broadband)
            value += fixed_noise(point);
        if (related)
            value += 0.00390625L * cosl(2 * phase[0] + phase[1] - phase[2]);
        solution[point] = (double)value;
    }
    const long double offset = average(solution, count);
    for (size_t point = 0; point < count; ++point)
        solution[point] = (double)((long double)solution[point] - offset);
    /* Exercise the direct solver's explicit DC projection on both RHS values. */
#ifdef ZYNUM_PEER_FOURIER
    const long double rhs_offset = related ? -1.375L : 0.75L;
    for (size_t point = 0; point < count; ++point)
        rhs[point] = (double)(apply_negative_laplacian(mesh, solution, point) + rhs_offset);
#else
    for (size_t point = 0; point < count; ++point)
        rhs[point] = (double)apply_negative_laplacian(mesh, solution, point);
#endif
}

static accuracy assess(grid mesh, const double *rhs, const double *expected,
                       const double *solution) {
    long double rhs_square = 0;
    long double residual_square = 0;
    long double expected_square = 0;
    long double error_square = 0;
    const size_t count = point_count(mesh);
#ifdef ZYNUM_PEER_FOURIER
    const long double rhs_mean = average(rhs, count);
#else
    const long double rhs_mean = 0;
#endif
    for (size_t point = 0; point < count; ++point) {
        require(isfinite(solution[point]), mesh.name, "nonfinite solution");
        const long double source = (long double)rhs[point] - rhs_mean;
        const long double residual = source - apply_negative_laplacian(mesh, solution, point);
        const long double error = (long double)expected[point] - solution[point];
        rhs_square += source * source;
        residual_square += residual * residual;
        expected_square += (long double)expected[point] * expected[point];
        error_square += error * error;
    }
    const long double rhs_norm = sqrtl(rhs_square);
    return (accuracy){
        .rhs_mean = rhs_mean,
        .rhs_norm = rhs_norm,
        .limit = fmaxl(absolute_tolerance, relative_tolerance * rhs_norm),
        .residual_norm = sqrtl(residual_square),
        .relative_solution_error = sqrtl(error_square) / fmaxl(1.0L, sqrtl(expected_square)),
        .absolute_mean = fabsl(average(solution, count)),
    };
}

static uint64_t rhs_digest(const double *rhs, size_t count) {
    const unsigned char *bytes = (const unsigned char *)rhs;
    uint64_t digest = UINT64_C(14695981039346656037);
    for (size_t index = 0; index < count * sizeof(double); ++index) {
        digest ^= bytes[index];
        digest *= UINT64_C(1099511628211);
    }
    return digest;
}

static long double axis_eigenvalue(grid mesh, size_t axis, size_t frequency) {
    const long double n = mesh.extent[axis];
    const size_t mirrored = (size_t)n - frequency;
    if (frequency > mirrored)
        frequency = mirrored;
    const long double sine = sinl(acosl(-1.0L) * (long double)frequency / n);
    return 4 * (long double)mesh.inverse_spacing_squared[axis] * sine * sine;
}

static double *inverse_eigenvalues(grid mesh, size_t stored_z, long double scale) {
    const size_t frequency_count =
        (size_t)mesh.extent[0] * (size_t)mesh.extent[1] * stored_z;
    double *result = allocate(frequency_count * sizeof(*result));
    for (size_t x = 0; x < (size_t)mesh.extent[0]; ++x) {
        for (size_t y = 0; y < (size_t)mesh.extent[1]; ++y) {
            const long double xy = axis_eigenvalue(mesh, 0, x) + axis_eigenvalue(mesh, 1, y);
            for (size_t z = 0; z < stored_z; ++z) {
                const long double eigenvalue = xy + axis_eigenvalue(mesh, 2, z);
                const size_t index = (x * (size_t)mesh.extent[1] + y) * stored_z + z;
                result[index] = index == 0 ? 0 : (double)(scale / eigenvalue);
            }
        }
    }
    return result;
}

typedef struct {
    size_t points, frequencies, workspace_bytes;
    double *input, *output, *inverse;
    fftw_complex *frequency, *frequency_storage;
    fftw_plan forward, backward;
} spectral_reference;

static spectral_reference prepare_reference(grid mesh, double *rhs, double *solution) {
    spectral_reference plan = {0};
    const size_t stored_z = (size_t)mesh.extent[2] / 2 + 1;
    plan.points = point_count(mesh);
    plan.frequencies = (size_t)mesh.extent[0] * (size_t)mesh.extent[1] * stored_z;
#ifdef ZYNUM_PEER_FOURIER
    /* The source and destination are already FFTW-aligned. Keep that alignment
       by reserving four complex slots before the frequency scratch. */
    plan.input = rhs;
    plan.output = solution;
    plan.frequency_storage = fftw_alloc_complex(plan.frequencies + 5);
    const int fftw_flags = FFTW_MEASURE;
    const long double scale = 1.0L / (long double)plan.points;
    plan.workspace_bytes = plan.frequencies * sizeof(fftw_complex);
#else
    (void)rhs;
    (void)solution;
    plan.input = fftw_alloc_real(plan.points);
    plan.output = fftw_alloc_real(plan.points);
    plan.frequency_storage = fftw_alloc_complex(plan.frequencies);
    const int fftw_flags = FFTW_ESTIMATE;
    const long double scale = 1.0L;
    plan.workspace_bytes = 2 * plan.points * sizeof(double) +
        plan.frequencies * (sizeof(fftw_complex) + sizeof(double));
#endif
    require(plan.input && plan.output && plan.frequency_storage, mesh.name, "FFTW array allocation failed");
    plan.frequency = plan.frequency_storage;
#ifdef ZYNUM_PEER_FOURIER
    plan.frequency += 4;
    plan.frequency[-1][0] = plan.frequency[-1][1] = output_guard;
    plan.frequency[plan.frequencies][0] = plan.frequency[plan.frequencies][1] = output_guard;
#endif
    plan.inverse = inverse_eigenvalues(mesh, stored_z, scale);
    /* Prepare transforms and the discrete operator symbol outside the sample interval. */
    plan.forward = fftw_plan_dft_r2c_3d(mesh.extent[0], mesh.extent[1], mesh.extent[2],
                                       plan.input, plan.frequency, fftw_flags);
    plan.backward = fftw_plan_dft_c2r_3d(mesh.extent[0], mesh.extent[1], mesh.extent[2],
                                        plan.frequency, plan.output, fftw_flags);
    require(plan.forward && plan.backward, mesh.name, "FFTW plan creation failed");
    return plan;
}

static void execute_reference(spectral_reference *plan, const double *rhs, double *solution) {
#ifdef ZYNUM_PEER_FOURIER
    (void)rhs;
    (void)solution;
#else
    memcpy(plan->input, rhs, plan->points * sizeof(double));
#endif
    fftw_execute(plan->forward);
    /* DC elimination is equivalent to subtracting the constant source mean.
       The direct peer folds inverse normalization into the operator symbol. */
    plan->frequency[0][0] = 0;
    plan->frequency[0][1] = 0;
    for (size_t index = 1; index < plan->frequencies; ++index) {
        plan->frequency[index][0] *= plan->inverse[index];
        plan->frequency[index][1] *= plan->inverse[index];
    }
    fftw_execute(plan->backward);
#ifndef ZYNUM_PEER_FOURIER
    const double scale = 1.0 / (double)plan->points;
    for (size_t index = 0; index < plan->points; ++index)
        solution[index] = plan->output[index] * scale;
#endif
}

static void release_reference(spectral_reference *plan) {
    fftw_destroy_plan(plan->backward);
    fftw_destroy_plan(plan->forward);
    fftw_free(plan->frequency_storage);
#ifndef ZYNUM_PEER_FOURIER
    fftw_free(plan->output);
    fftw_free(plan->input);
#endif
    free(plan->inverse);
    fftw_cleanup();
}

typedef enum {
    cold_base,
    cold_related,
    previous_initial,
} solve_variant;

typedef struct {
    grid mesh;
    solve_variant variant;
    const char *label;
    size_t calls;
} workload;

#ifdef ZYNUM_PEER_FOURIER
static const workload workloads[] = {
    {{"singleton-axis", {1, 5, 8}, {0.75, 2.0, 1.25}, true}, cold_base, "reused-singleton", 1024},
    {{"odd-smooth", {7, 9, 13}, {0.75, 2.0, 1.25}, true}, cold_base, "reused-odd-smooth", 48},
    {{"anisotropic", {18, 25, 32}, {0.125, 2.0, 16.0}, true}, cold_base, "reused-anisotropic", 8},
    {{"odd-rectangular", {27, 15, 45}, {2.0, 0.25, 1.25}, true}, cold_base, "reused-odd-rectangular", 8},
    {{"power-of-two-32", {32, 32, 32}, {1.0, 1.0, 1.0}, true}, cold_base, "reused-power-of-two", 4},
    {{"power-of-two-64", {64, 64, 64}, {1.0, 1.0, 1.0}, true}, cold_base, "reused-power-of-two", 2},
};
_Static_assert(sizeof(workloads) / sizeof(workloads[0]) == 6, "match the fourier comparison case count");
#else
static const workload workloads[] = {
    {{"nullspace", {1, 1, 1}, {0.75, 2.0, 1.25}, false}, cold_base, "cold-nullspace", 512},
    {{"singleton-axis", {1, 5, 8}, {0.75, 2.0, 1.25}, false}, cold_base, "cold-singleton-axis", 128},
    {{"odd-even", {7, 6, 9}, {0.75, 2.0, 1.25}, false}, cold_base, "cold-odd-even", 32},
    {{"broadband", {16, 13, 12}, {0.75, 2.0, 1.25}, true}, cold_base, "cold-broadband", 8},
    {{"larger-broadband", {36, 28, 32}, {0.75, 2.0, 1.25}, true}, cold_base, "cold-larger-broadband", 2},
    {{"larger-broadband", {36, 28, 32}, {0.75, 2.0, 1.25}, true}, cold_related, "related-cold", 2},
    {{"larger-broadband", {36, 28, 32}, {0.75, 2.0, 1.25}, true}, previous_initial, "related-previous-initial", 2},
};
#endif

typedef struct {
    grid mesh;
#ifdef ZYNUM_PEER_FOURIER
    zynum_grid_fourier_plan_f64_v1 plan;
    zynum_grid_fourier_report_f64_v1 report;
    zynum_complex_f64_v1 *table, *table_snapshot, *lines;
    double *multipliers, *multiplier_snapshot, *scratch_grid;
    size_t table_count, line_count;
#else
    zynum_grid_periodic_poisson_options_f64_v1 options;
    zynum_grid_periodic_poisson_report_f64_v1 report;
    unsigned char *workspace;
    double *initial;
    double *original_initial;
#endif
    spectral_reference fftw;
    size_t workspace_bytes;
    double *solution;
    const double *rhs;
    const char *backend;
    bool use_zynum;
} prepared_solve;

#ifdef ZYNUM_PEER_FOURIER
static void guard_complex(zynum_complex_f64_v1 *values, size_t count) {
    values[-1] = (zynum_complex_f64_v1){output_guard, output_guard};
    values[count] = values[-1];
}

static void require_complex_guards(const zynum_complex_f64_v1 *values, size_t count,
                                   const char *name) {
    require(values[-1].re == output_guard && values[-1].im == output_guard &&
            values[count].re == output_guard && values[count].im == output_guard,
            name, "Fourier complex buffer guard overwritten");
}

static void prepare_direct(prepared_solve *solve, size_t points) {
    const grid mesh = solve->mesh;
    const zynum_fourier_shape_v1 shape = {mesh.extent[0], mesh.extent[1], mesh.extent[2]};
    const zynum_grid_fourier_size_f64_v1 size = zynum_grid_fourier_requirements_f64_v1(shape);
    require(size.status == ZYNUM_STATUS_OK && size.points == (int64_t)points &&
            size.table_elements > 0 && size.table_elements < INT32_MAX &&
            size.line_elements > 0 && size.line_elements < INT32_MAX,
            mesh.name, "invalid direct workspace requirements");
    solve->table_count = (size_t)size.table_elements;
    solve->line_count = (size_t)size.line_elements;
    solve->table = (zynum_complex_f64_v1 *)allocate((solve->table_count + 2) * sizeof(*solve->table)) + 1;
    solve->lines = (zynum_complex_f64_v1 *)allocate((solve->line_count + 2) * sizeof(*solve->lines)) + 1;
    solve->multipliers = (double *)allocate((points + 2) * sizeof(*solve->multipliers)) + 1;
    solve->scratch_grid = (double *)allocate((points + 2) * sizeof(*solve->scratch_grid)) + 1;
    solve->table_snapshot = allocate(solve->table_count * sizeof(*solve->table_snapshot));
    solve->multiplier_snapshot = allocate(points * sizeof(*solve->multiplier_snapshot));
    guard_complex(solve->table, solve->table_count);
    guard_complex(solve->lines, solve->line_count);
    solve->multipliers[-1] = solve->multipliers[points] = output_guard;
    solve->scratch_grid[-1] = solve->scratch_grid[points] = output_guard;
    solve->plan = zynum_grid_fourier_init_f64_v1(
        shape, mesh.inverse_spacing_squared[0], mesh.inverse_spacing_squared[1],
        mesh.inverse_spacing_squared[2],
        (zynum_buffer_view_v1){solve->table, size.table_elements},
        (zynum_buffer_view_v1){solve->multipliers, size.points});
    require(solve->plan.status == ZYNUM_STATUS_OK, mesh.name, "Fourier plan creation failed");
    require_complex_guards(solve->table, solve->table_count, mesh.name);
    require(solve->multipliers[-1] == output_guard && solve->multipliers[points] == output_guard,
            mesh.name, "Fourier multiplier guard overwritten at init");
    memcpy(solve->table_snapshot, solve->table, solve->table_count * sizeof(*solve->table));
    memcpy(solve->multiplier_snapshot, solve->multipliers, points * sizeof(*solve->multipliers));
    solve->workspace_bytes = points * sizeof(double) + solve->line_count * sizeof(*solve->lines);
}

static zynum_grid_fourier_report_f64_v1 direct_solve(prepared_solve *solve, size_t count,
                                                    size_t grid_elements, size_t line_elements) {
    return zynum_grid_fourier_poisson_f64_v1(
        solve->plan,
        (zynum_const_buffer_view_v1){solve->rhs, (int64_t)count},
        (zynum_buffer_view_v1){solve->solution, (int64_t)count},
        (zynum_buffer_view_v1){solve->scratch_grid, (int64_t)grid_elements},
        (zynum_buffer_view_v1){solve->lines, (int64_t)line_elements},
        absolute_tolerance, relative_tolerance);
}

static void verify_exact_workspace(prepared_solve *solve, size_t points) {
    const zynum_grid_fourier_report_f64_v1 short_grid =
        direct_solve(solve, points, points - 1, solve->line_count);
    const zynum_grid_fourier_report_f64_v1 short_lines =
        direct_solve(solve, points, points, solve->line_count - 1);
    require(short_grid.status == ZYNUM_STATUS_WORKSPACE_TOO_SMALL &&
            short_lines.status == ZYNUM_STATUS_WORKSPACE_TOO_SMALL,
            solve->mesh.name, "undersized direct workspace was not rejected with the required status");
    for (size_t point = 0; point < points; ++point) {
        require(isnan(solve->solution[point]), solve->mesh.name,
                "undersized direct workspace published output");
    }
}

static void release_direct(prepared_solve *solve) {
    free(solve->multiplier_snapshot);
    free(solve->table_snapshot);
    free(solve->scratch_grid - 1);
    free(solve->multipliers - 1);
    free(solve->lines - 1);
    free(solve->table - 1);
}
#else
static zynum_grid_periodic_poisson_options_f64_v1 make_options(grid mesh) {
    return (zynum_grid_periodic_poisson_options_f64_v1){
        .nx = mesh.extent[0], .ny = mesh.extent[1], .nz = mesh.extent[2],
        .inv_hx2 = mesh.inverse_spacing_squared[0],
        .inv_hy2 = mesh.inverse_spacing_squared[1],
        .inv_hz2 = mesh.inverse_spacing_squared[2],
        .absolute_tolerance_l2 = absolute_tolerance,
        .relative_tolerance = relative_tolerance,
        .max_iterations = 512,
    };
}
#endif

static void execute_solve(prepared_solve *solve, size_t count) {
    if (!solve->use_zynum) {
        execute_reference(&solve->fftw, solve->rhs, solve->solution);
        return;
    }

#ifdef ZYNUM_PEER_FOURIER
    solve->report = direct_solve(solve, count, count, solve->line_count);
#else
    const zynum_const_buffer_view_v1 source = {solve->rhs, (int64_t)count};
    const zynum_buffer_view_v1 destination = {solve->solution, (int64_t)count + 1};
    const zynum_workspace_v1 workspace = {solve->workspace, (int64_t)solve->workspace_bytes};
    if (solve->initial) {
        const zynum_const_buffer_view_v1 initial = {solve->initial, (int64_t)count};
        solve->report = zynum_grid_periodic_poisson_with_initial_f64_v1(
            source, initial, destination, solve->options, workspace);
    } else {
        solve->report = zynum_grid_periodic_poisson_f64_v1(
            source, destination, solve->options, workspace);
    }
#endif
    require(solve->report.status == ZYNUM_STATUS_OK, solve->mesh.name, "Zynum solve failed");
}

static void verify_solution(prepared_solve *solve, size_t index, const char *phase,
                            const double *expected, const double *original_rhs) {
    const grid mesh = solve->mesh;
    const size_t count = point_count(mesh);
    const size_t bytes = count * sizeof(double);
    require(memcmp(solve->rhs, original_rhs, bytes) == 0, mesh.name, "RHS changed");
    require(solve->solution[count] == output_guard, mesh.name, "solution suffix overwritten");
#ifdef ZYNUM_PEER_FOURIER
    require(solve->rhs[-1] == output_guard && solve->rhs[count] == output_guard &&
            solve->solution[-1] == output_guard, mesh.name, "input or output guard overwritten");
#endif
    const accuracy result = assess(mesh, solve->rhs, expected, solve->solution);
    bool passed = result.residual_norm <= result.limit &&
        result.relative_solution_error <= relative_solution_limit &&
        result.absolute_mean <= absolute_mean_limit;
    fprintf(stderr,
            "accuracy," WORKLOAD_GROUP ",%s,%zu,%s,%016" PRIx64
            ",%.17Le,%.17Le,%.17Le,%.17Le,%.17Le,%zu",
            solve->backend, index, phase, rhs_digest(solve->rhs, count), result.rhs_norm,
            result.limit, result.residual_norm, result.relative_solution_error,
            result.absolute_mean, solve->workspace_bytes);
    if (solve->use_zynum) {
#ifdef ZYNUM_PEER_FOURIER
        const zynum_grid_fourier_report_f64_v1 report = solve->report;
        require_complex_guards(solve->table, solve->table_count, mesh.name);
        require_complex_guards(solve->lines, solve->line_count, mesh.name);
        require(memcmp(solve->table, solve->table_snapshot, solve->table_count * sizeof(*solve->table)) == 0 &&
                memcmp(solve->multipliers, solve->multiplier_snapshot, bytes) == 0,
                mesh.name, "persistent Fourier plan data changed");
        require(solve->scratch_grid[-1] == output_guard && solve->scratch_grid[count] == output_guard &&
                solve->multipliers[-1] == output_guard && solve->multipliers[count] == output_guard,
                mesh.name, "Fourier real buffer guard overwritten");
        const long double mean_error = fabsl((long double)report.rhs_mean - result.rhs_mean);
        const long double norm_error = fabsl((long double)report.projected_rhs_l2 - result.rhs_norm);
        passed = passed && report.status == ZYNUM_STATUS_OK && report.has_residual == 1 &&
            mean_error <= 8 * DBL_EPSILON * fmaxl(1, fabsl(result.rhs_mean)) &&
            norm_error <= 5e-13L * fmaxl(1, result.rhs_norm) &&
            report.residual_l2 >= 0 && report.residual_l2 <= report.tolerance_l2 &&
            fabsl((long double)report.tolerance_l2 - result.limit) <= 5e-13L * result.limit &&
            fabs(report.solution_mean) <= absolute_mean_limit;
        fprintf(stderr, ",%.17g,%.17g,%.17g,%.17g",
                report.rhs_mean, report.projected_rhs_l2, report.residual_l2, report.solution_mean);
#else
        const zynum_grid_periodic_poisson_report_f64_v1 report = solve->report;
        require(solve->workspace[solve->workspace_bytes] == 0x69,
                mesh.name, "workspace suffix overwritten");
        if (solve->initial) {
            require(memcmp(solve->initial, solve->original_initial, bytes) == 0,
                    mesh.name, "initial value changed");
        }
        passed = passed && report.status == ZYNUM_STATUS_OK && report.has_final == 1 &&
            report.termination_reason == ZYNUM_GRID_PERIODIC_POISSON_CONVERGED &&
            isfinite(report.residual_l2) && report.residual_l2 >= 0 &&
            report.residual_l2 <= result.limit && isfinite(report.solution_mean) &&
            fabs(report.solution_mean) <= absolute_mean_limit;
        fprintf(stderr, ",%" PRIu64 ",%" PRIu64 ",%.17g,%.17g",
                report.iterations, report.action_count, report.residual_l2, report.solution_mean);
#endif
    } else {
#ifdef ZYNUM_PEER_FOURIER
        const fftw_complex *freq = (const fftw_complex *)solve->fftw.frequency;
        const size_t n = solve->fftw.frequencies;
        require(freq[-1][0] == output_guard && freq[-1][1] == output_guard &&
                freq[n][0] == output_guard && freq[n][1] == output_guard, mesh.name,
                "FFTW frequency buffer guard overwritten");
#endif
        fputs(",,,,", stderr);
    }
    fprintf(stderr, ",%d\n", passed);
    require(passed, mesh.name, "common accuracy gate failed");
}

static uint64_t monotonic_ns(void) {
    struct timespec instant;
    require(clock_gettime(CLOCK_MONOTONIC, &instant) == 0, "clock", "clock_gettime failed");
    return (uint64_t)instant.tv_sec * UINT64_C(1000000000) + (uint64_t)instant.tv_nsec;
}

static size_t parse_index(const char *text, size_t end, const char *label) {
    require(*text != '\0', label, "expected an unsigned decimal");
    size_t value = 0;
    for (const char *digit = text; *digit != '\0'; ++digit) {
        require(*digit >= '0' && *digit <= '9', label, "expected an unsigned decimal");
        const size_t next = (size_t)(*digit - '0');
        require(value < end && value <= (SIZE_MAX - next) / 10, label, "out of range");
        value = value * 10 + next;
    }
    require(value < end, label, "out of range");
    return value;
}

int main(int argc, char **argv) {
    require(argc == 5 && strcmp(argv[1], WORKLOAD_GROUP) == 0, "usage",
            "worker " WORKLOAD_GROUP " <zynum|fftw> INDEX COUNT");
    const bool use_zynum = strcmp(argv[2], "zynum") == 0;
    require(use_zynum || strcmp(argv[2], "fftw") == 0, "backend", "expected zynum or fftw");
    const size_t index = parse_index(argv[3], sizeof(workloads) / sizeof(workloads[0]), "index");
    const size_t samples = parse_index(argv[4], 100001, "count");
    const workload case_spec = workloads[index];
    const grid mesh = case_spec.mesh;
    const size_t points = point_count(mesh);
    const size_t bytes = points * sizeof(double);
#ifdef ZYNUM_PEER_FOURIER
    double *rhs_storage = fftw_alloc_real(points + 9);
    double *solution_storage = fftw_alloc_real(points + 9);
    require(rhs_storage && solution_storage, mesh.name, "FFTW-aligned I/O allocation failed");
    double *rhs = rhs_storage + 8;
    double *solution = solution_storage + 8;
    rhs[-1] = rhs[points] = solution[-1] = output_guard;
#else
    double *rhs = allocate(bytes);
    double *solution = allocate(bytes + sizeof(double));
#endif
    double *original_rhs = allocate(bytes);
    double *expected = allocate(bytes);
    solution[points] = output_guard;
    for (size_t point = 0; point < points; ++point)
        solution[point] = NAN;

    prepared_solve solve = {
        .mesh = mesh, .solution = solution, .rhs = rhs, .backend = argv[2], .use_zynum = use_zynum,
#ifndef ZYNUM_PEER_FOURIER
        .options = make_options(mesh),
#endif
    };
    if (use_zynum) {
#ifdef ZYNUM_PEER_FOURIER
        prepare_direct(&solve, points);
        fprintf(stderr, "plan," WORKLOAD_GROUP ",zynum,%zu,caller-persistent-bytes,%zu,caller-workspace-bytes,%zu\n",
                index, solve.table_count * sizeof(*solve.table) + bytes, solve.workspace_bytes);
#else
        const zynum_grid_periodic_poisson_size_f64_v1 requirements =
            zynum_grid_periodic_poisson_requirements_f64_v1(solve.options);
        require(requirements.status == ZYNUM_STATUS_OK && requirements.points == (int64_t)points &&
                requirements.workspace_bytes > 0 && (uint64_t)requirements.workspace_bytes < SIZE_MAX,
                mesh.name, "invalid workspace requirements");
        solve.workspace_bytes = (size_t)requirements.workspace_bytes;
        solve.workspace = allocate(solve.workspace_bytes + 1);
        solve.workspace[solve.workspace_bytes] = 0x69;
        if (case_spec.variant == previous_initial) {
            /* Retain one independently verified solution for the preceding RHS. */
            manufacture(mesh, false, expected, rhs);
            memcpy(original_rhs, rhs, bytes);
            execute_solve(&solve, points);
            verify_solution(&solve, index, "seed", expected, original_rhs);
            solve.initial = allocate(bytes);
            solve.original_initial = allocate(bytes);
            memcpy(solve.initial, solution, bytes);
            memcpy(solve.original_initial, solution, bytes);
        }
#endif
    } else {
#ifdef ZYNUM_PEER_FOURIER
        /* FFTW_MEASURE may overwrite both arrays during plan selection. */
        memset(rhs, 0, bytes);
        memset(solution, 0, bytes);
#endif
        solve.fftw = prepare_reference(mesh, rhs, solution);
        solve.workspace_bytes = solve.fftw.workspace_bytes;
#ifdef ZYNUM_PEER_FOURIER
        fprintf(stderr, "plan," WORKLOAD_GROUP ",fftw,%zu,FFTW_MEASURE,%s,caller-persistent-bytes,%zu,caller-workspace-bytes,%zu\n",
                index, fftw_version, solve.fftw.frequencies * sizeof(*solve.fftw.inverse), solve.workspace_bytes);
#endif
    }

    manufacture(mesh, case_spec.variant != cold_base, expected, rhs);
    memcpy(original_rhs, rhs, bytes);
#ifdef ZYNUM_PEER_FOURIER
    for (size_t point = 0; point < points; ++point)
        solution[point] = NAN;
    if (use_zynum)
        verify_exact_workspace(&solve, points);
#endif
    execute_solve(&solve, points);
    verify_solution(&solve, index, "before", expected, original_rhs);

    uint64_t *elapsed = NULL;
    /* Zero samples still exercise the prepared inputs and both accuracy checks. */
    if (samples > 0) {
        elapsed = allocate(samples * sizeof(*elapsed));
        for (size_t sample = 0; sample < samples; ++sample) {
            const uint64_t start = monotonic_ns();
            for (size_t call = 0; call < case_spec.calls; ++call)
                execute_solve(&solve, points);
            const uint64_t end = monotonic_ns();
            require(end > start, mesh.name, "clock did not advance");
            elapsed[sample] = end - start;
        }
    } else {
        execute_solve(&solve, points);
    }
    verify_solution(&solve, index, "after", expected, original_rhs);

#ifdef ZYNUM_PEER_FOURIER
    /* Reuse identical tables and plans with a second related, offset source. */
    manufacture(mesh, true, expected, rhs);
    memcpy(original_rhs, rhs, bytes);
    for (size_t point = 0; point < points; ++point)
        solution[point] = NAN;
    execute_solve(&solve, points);
    verify_solution(&solve, index, "reuse", expected, original_rhs);
#endif
    printf("case," WORKLOAD_GROUP ",%s,%zu,%s,%d,%d,%d\n",
           argv[2], index, case_spec.label, mesh.extent[0], mesh.extent[1], mesh.extent[2]);
    for (size_t sample = 0; sample < samples; ++sample)
        printf("sample,%zu,%" PRIu64 ",%zu,%zu\n",
               sample, elapsed[sample], case_spec.calls, solve.workspace_bytes);
    puts("pass");

    if (!use_zynum)
        release_reference(&solve.fftw);
#ifdef ZYNUM_PEER_FOURIER
    else
        release_direct(&solve);
    fftw_free(solution_storage);
    fftw_free(rhs_storage);
#else
    free(solve.original_initial);
    free(solve.initial);
    free(solve.workspace);
    free(solution);
    free(rhs);
#endif
    free(elapsed);
    free(expected);
    free(original_rhs);
    return EXIT_SUCCESS;
}
