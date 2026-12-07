/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

/* Paired periodic Poisson fixture using the installed Zynum and FFTW C APIs. */

#define _POSIX_C_SOURCE 200809L
#include <zynum/grid.h>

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
    for (size_t index = 0; index < count; ++index)
        sum += values[index];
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
    for (size_t point = 0; point < count; ++point)
        rhs[point] = (double)apply_negative_laplacian(mesh, solution, point);
}

static accuracy assess(grid mesh, const double *rhs, const double *expected,
                       const double *solution) {
    long double rhs_square = 0;
    long double residual_square = 0;
    long double expected_square = 0;
    long double error_square = 0;
    const size_t count = point_count(mesh);
    for (size_t point = 0; point < count; ++point) {
        require(isfinite(solution[point]), mesh.name, "nonfinite solution");
        const long double residual = (long double)rhs[point] - apply_negative_laplacian(mesh, solution, point);
        const long double error = (long double)expected[point] - solution[point];
        rhs_square += (long double)rhs[point] * rhs[point];
        residual_square += residual * residual;
        expected_square += (long double)expected[point] * expected[point];
        error_square += error * error;
    }
    const long double rhs_norm = sqrtl(rhs_square);
    return (accuracy){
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

static double *inverse_eigenvalues(grid mesh, size_t stored_z) {
    const size_t frequency_count =
        (size_t)mesh.extent[0] * (size_t)mesh.extent[1] * stored_z;
    double *result = allocate(frequency_count * sizeof(*result));
    for (size_t x = 0; x < (size_t)mesh.extent[0]; ++x) {
        for (size_t y = 0; y < (size_t)mesh.extent[1]; ++y) {
            const long double xy = axis_eigenvalue(mesh, 0, x) + axis_eigenvalue(mesh, 1, y);
            for (size_t z = 0; z < stored_z; ++z) {
                const long double eigenvalue = xy + axis_eigenvalue(mesh, 2, z);
                const size_t index = (x * (size_t)mesh.extent[1] + y) * stored_z + z;
                result[index] = index == 0 ? 0 : (double)(1.0L / eigenvalue);
            }
        }
    }
    return result;
}

typedef struct {
    size_t points, frequencies, workspace_bytes;
    double *input, *output, *inverse;
    fftw_complex *frequency;
    fftw_plan forward, backward;
} spectral_reference;

static spectral_reference prepare_reference(grid mesh) {
    spectral_reference plan = {0};
    const size_t stored_z = (size_t)mesh.extent[2] / 2 + 1;
    plan.points = point_count(mesh);
    plan.frequencies = (size_t)mesh.extent[0] * (size_t)mesh.extent[1] * stored_z;
    plan.input = fftw_alloc_real(plan.points);
    plan.output = fftw_alloc_real(plan.points);
    plan.frequency = fftw_alloc_complex(plan.frequencies);
    require(plan.input && plan.output && plan.frequency, mesh.name, "FFTW array allocation failed");
    plan.inverse = inverse_eigenvalues(mesh, stored_z);
    plan.workspace_bytes = 2 * plan.points * sizeof(double) +
        plan.frequencies * (sizeof(fftw_complex) + sizeof(double));
    /* Prepare transforms and the discrete operator symbol outside the sample interval. */
    plan.forward = fftw_plan_dft_r2c_3d(mesh.extent[0], mesh.extent[1], mesh.extent[2],
                                       plan.input, plan.frequency, FFTW_ESTIMATE);
    plan.backward = fftw_plan_dft_c2r_3d(mesh.extent[0], mesh.extent[1], mesh.extent[2],
                                        plan.frequency, plan.output, FFTW_ESTIMATE);
    require(plan.forward && plan.backward, mesh.name, "FFTW ESTIMATE plan creation failed");
    return plan;
}

static void execute_reference(spectral_reference *plan, const double *rhs, double *solution) {
    memcpy(plan->input, rhs, plan->points * sizeof(double));
    fftw_execute(plan->forward);
    plan->frequency[0][0] = 0;
    plan->frequency[0][1] = 0;
    for (size_t index = 1; index < plan->frequencies; ++index) {
        plan->frequency[index][0] *= plan->inverse[index];
        plan->frequency[index][1] *= plan->inverse[index];
    }
    fftw_execute(plan->backward);
    const double scale = 1.0 / (double)plan->points;
    for (size_t index = 0; index < plan->points; ++index)
        solution[index] = plan->output[index] * scale;
}

static void release_reference(spectral_reference *plan) {
    fftw_destroy_plan(plan->backward);
    fftw_destroy_plan(plan->forward);
    fftw_free(plan->frequency);
    fftw_free(plan->output);
    fftw_free(plan->input);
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

static const workload workloads[] = {
    {{"nullspace", {1, 1, 1}, {0.75, 2.0, 1.25}, false}, cold_base, "cold-nullspace", 512},
    {{"singleton-axis", {1, 5, 8}, {0.75, 2.0, 1.25}, false}, cold_base, "cold-singleton-axis", 128},
    {{"odd-even", {7, 6, 9}, {0.75, 2.0, 1.25}, false}, cold_base, "cold-odd-even", 32},
    {{"broadband", {16, 13, 12}, {0.75, 2.0, 1.25}, true}, cold_base, "cold-broadband", 8},
    {{"larger-broadband", {36, 28, 32}, {0.75, 2.0, 1.25}, true}, cold_base, "cold-larger-broadband", 2},
    {{"larger-broadband", {36, 28, 32}, {0.75, 2.0, 1.25}, true}, cold_related, "related-cold", 2},
    {{"larger-broadband", {36, 28, 32}, {0.75, 2.0, 1.25}, true}, previous_initial, "related-previous-initial", 2},
};

typedef struct {
    grid mesh;
    zynum_grid_periodic_poisson_options_f64_v1 options;
    zynum_grid_periodic_poisson_report_f64_v1 report;
    spectral_reference fftw;
    unsigned char *workspace;
    size_t workspace_bytes;
    double *solution;
    double *initial;
    double *original_initial;
    const double *rhs;
    const char *backend;
    bool use_zynum;
} prepared_solve;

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

static void execute_solve(prepared_solve *solve, size_t count) {
    if (!solve->use_zynum) {
        execute_reference(&solve->fftw, solve->rhs, solve->solution);
        return;
    }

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
    require(solve->report.status == ZYNUM_STATUS_OK, solve->mesh.name, "Zynum solve failed");
}

static void verify_solution(prepared_solve *solve, size_t index, const char *phase,
                            const double *expected, const double *original_rhs) {
    const grid mesh = solve->mesh;
    const size_t count = point_count(mesh);
    const size_t bytes = count * sizeof(double);
    require(memcmp(solve->rhs, original_rhs, bytes) == 0, mesh.name, "RHS changed");
    require(solve->solution[count] == output_guard, mesh.name, "solution suffix overwritten");
    const accuracy result = assess(mesh, solve->rhs, expected, solve->solution);
    bool passed = result.residual_norm <= result.limit &&
        result.relative_solution_error <= relative_solution_limit &&
        result.absolute_mean <= absolute_mean_limit;
    fprintf(stderr,
            "accuracy,poisson,%s,%zu,%s,%016" PRIx64
            ",%.17Le,%.17Le,%.17Le,%.17Le,%.17Le,%zu",
            solve->backend, index, phase, rhs_digest(solve->rhs, count), result.rhs_norm,
            result.limit, result.residual_norm, result.relative_solution_error,
            result.absolute_mean, solve->workspace_bytes);
    if (solve->use_zynum) {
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
    } else {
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
    require(argc == 5 && strcmp(argv[1], "poisson") == 0, "usage",
            "worker poisson <zynum|fftw> INDEX COUNT");
    const bool use_zynum = strcmp(argv[2], "zynum") == 0;
    require(use_zynum || strcmp(argv[2], "fftw") == 0, "backend", "expected zynum or fftw");
    const size_t index = parse_index(argv[3], sizeof(workloads) / sizeof(workloads[0]), "index");
    const size_t samples = parse_index(argv[4], 100001, "count");
    const workload case_spec = workloads[index];
    const grid mesh = case_spec.mesh;
    const size_t points = point_count(mesh);
    const size_t bytes = points * sizeof(double);
    double *rhs = allocate(bytes);
    double *original_rhs = allocate(bytes);
    double *expected = allocate(bytes);
    double *solution = allocate(bytes + sizeof(double));
    solution[points] = output_guard;
    for (size_t point = 0; point < points; ++point)
        solution[point] = NAN;

    prepared_solve solve = {
        .mesh = mesh, .options = make_options(mesh), .solution = solution,
        .rhs = rhs, .backend = argv[2], .use_zynum = use_zynum,
    };
    if (use_zynum) {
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
    } else {
        solve.fftw = prepare_reference(mesh);
        solve.workspace_bytes = solve.fftw.workspace_bytes;
    }

    manufacture(mesh, case_spec.variant != cold_base, expected, rhs);
    memcpy(original_rhs, rhs, bytes);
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

    printf("case,poisson,%s,%zu,%s,%d,%d,%d\n",
           argv[2], index, case_spec.label, mesh.extent[0], mesh.extent[1], mesh.extent[2]);
    for (size_t sample = 0; sample < samples; ++sample)
        printf("sample,%zu,%" PRIu64 ",%zu,%zu\n",
               sample, elapsed[sample], case_spec.calls, solve.workspace_bytes);
    puts("pass");

    if (!use_zynum)
        release_reference(&solve.fftw);
    free(solve.original_initial);
    free(solve.initial);
    free(solve.workspace);
    free(elapsed);
    free(solution);
    free(expected);
    free(original_rhs);
    free(rhs);
    return EXIT_SUCCESS;
}
