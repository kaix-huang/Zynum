// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

/* Compare the public spectral API with a recurrence using OpenBLAS vector
 * operations. The shared input is a synthetic periodic stencil workload.
 * The accuracy oracle evaluates its known eigenmodes in long double. */

#define _POSIX_C_SOURCE 200809L

#include <zynum/spectral.h>
#include <cblas.h>

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef ZYNUM_PEER_SPECTRAL_NATIVE
#define SPECTRAL_GROUP "spectral-native"
#define RUN_SERIES zynum_spectral_chebyshev_series_native_f64_v1
#define RUN_MOMENTS zynum_spectral_chebyshev_moments_native_f64_v1
#else
#define SPECTRAL_GROUP "spectral"
#define RUN_SERIES zynum_spectral_chebyshev_series_f64_v1
#define RUN_MOMENTS zynum_spectral_chebyshev_moments_f64_v1
#endif

_Static_assert(sizeof(blasint) == 4, "the OpenBLAS reference requires LP64");
_Static_assert(LDBL_MANT_DIG > DBL_MANT_DIG, "the oracle requires wider precision");

typedef struct {
    int period;
    double phase_cosine;
    double samples[6];
} mode;

/* Exact orthogonal samples on the twelve-site ring. */
static const mode modes[] = {
    {1, 1.0, {1}},
    {2, -1.0, {1, -1}},
    {3, -0.5, {1, -0.5, -0.5}},
    {3, -0.5, {0, 1, -1}},
    {4, 0.0, {1, 0, -1, 0}},
    {4, 0.0, {0, 1, 0, -1}},
    {6, 0.5, {1, 0.5, -0.5, -1, -0.5, 0.5}},
    {6, 0.5, {0, 1, 1, 0, -1, -1}},
};
enum { mode_count = sizeof(modes) / sizeof(modes[0]), fundamental_period = 12 };

typedef struct {
    const char *name;
    int rows, columns, orders;
    double lower, upper;
} test_case;

typedef struct {
    int rows, columns;
    uint64_t calls;
} ring_operator;

typedef struct {
    const test_case *spec;
    double *input, *input_snapshot, *coefficients, *coefficient_snapshot;
    int input_ld, input_elements;
    long double *terms;
    long double mode_norm[mode_count], series_multiplier[mode_count], coefficient_norm;
} problem;

typedef struct {
    double *workspace;
    size_t bytes;
    int output_rows;
    int panel_count;
} openblas_plan;

typedef struct {
    unsigned char *allocation;
    zynum_workspace_v1 view;
} zynum_plan;

typedef struct {
    long double max_error, max_limit, max_ratio, scaled_l2;
    int passed;
} accuracy;

static const double diagonal = 0.75;
static const double adjacent = -0.3125;
static const double padding = 0x1.6a5bp+17;

static void require(int condition, const char *name, const char *detail) {
    if (!condition) {
        fprintf(stderr, "%s: %s\n", name, detail);
        exit(EXIT_FAILURE);
    }
}

static void *allocate(size_t bytes) {
    void *memory = malloc(bytes);
    require(memory != NULL, "setup", "allocation failed");
    return memory;
}

static zynum_const_matrix_view_v1 const_panel(const double *data, int elements,
                                              int rows, int columns, int ld) {
    return (zynum_const_matrix_view_v1){{data, elements}, rows, columns, ld};
}

static zynum_matrix_view_v1 panel(double *data, int elements, int rows, int columns, int ld) {
    return (zynum_matrix_view_v1){{data, elements}, rows, columns, ld};
}

static int32_t apply_ring(void *opaque, zynum_const_matrix_view_v1 input,
                          zynum_matrix_view_v1 output) {
    ring_operator *op = opaque;
    const int rows = op->rows;
    const int columns = op->columns;
    const int count = rows * columns;
    if (input.rows != rows || input.columns != columns || input.leading_dimension != rows ||
        output.rows != rows || output.columns != columns || output.leading_dimension != rows ||
        input.storage.elements != count || output.storage.elements != count ||
        input.storage.data == NULL || output.storage.data == NULL)
        return 41;

    const double *x = input.storage.data;
    double *y = output.storage.data;
    for (int column = 0; column < columns; ++column) {
        const int first = column * rows;
        for (int row = 0; row < rows; ++row) {
            const int previous = row == 0 ? rows - 1 : row - 1;
            const int next = row == rows - 1 ? 0 : row + 1;
            y[first + row] = diagonal * x[first + row] +
                adjacent * (x[first + previous] + x[first + next]);
        }
    }
    ++op->calls;
    return 0;
}

static double amplitude(int column, int mode_index) {
    return (double)((column * 13 + mode_index * 7 + 9) % 53 - 26) / 32;
}

static long double mode_value(int mode_index, int row) {
    const mode *pattern = &modes[mode_index];
    return pattern->samples[row % pattern->period];
}

static long double mode_eigenvalue(int index) {
    return diagonal + 2 * (long double)adjacent * modes[index].phase_cosine;
}

static long double analytic_term(long double scaled_eigenvalue, int order) {
    if (scaled_eigenvalue == 1)
        return 1;
    if (scaled_eigenvalue == -1)
        return order % 2 ? -1 : 1;
    return cosl((long double)order * acosl(scaled_eigenvalue));
}

static void verify_ring_modes(void) {
    for (int m = 0; m < mode_count; ++m) {
        for (int row = 0; row < fundamental_period; ++row) {
            const int previous = (row + fundamental_period - 1) % fundamental_period;
            const int next = (row + 1) % fundamental_period;
            const long double stencil = diagonal * mode_value(m, row) +
                adjacent * (mode_value(m, previous) + mode_value(m, next));
            require(stencil == mode_eigenvalue(m) * mode_value(m, row),
                    "oracle", "sample pattern does not solve the ring eigenproblem");
        }
        for (int other = 0; other < m; ++other) {
            long double overlap = 0;
            for (int row = 0; row < fundamental_period; ++row)
                overlap += mode_value(m, row) * mode_value(other, row);
            require(overlap == 0, "oracle", "mode patterns are not orthogonal");
        }
    }
}

static problem prepare_problem(const test_case *spec) {
    require(spec->rows % fundamental_period == 0, spec->name, "nonperiodic test data");
    problem data = {.spec = spec, .input_ld = spec->rows + 3};
    data.input_elements = data.input_ld * spec->columns + 1;
    const size_t input_bytes = (size_t)data.input_elements * sizeof(double);
    const size_t coefficient_bytes = (size_t)spec->orders * sizeof(double);
    data.input = allocate(input_bytes);
    data.input_snapshot = allocate(input_bytes);
    data.coefficients = allocate(coefficient_bytes);
    data.coefficient_snapshot = allocate(coefficient_bytes);
    data.terms = allocate((size_t)mode_count * (size_t)spec->orders * sizeof(long double));
    for (int i = 0; i < data.input_elements; ++i)
        data.input[i] = padding;
    for (int column = 0; column < spec->columns; ++column) {
        for (int row = 0; row < spec->rows; ++row) {
            long double sum = 0;
            for (int m = 0; m < mode_count; ++m)
                sum += amplitude(column, m) * mode_value(m, row);
            const double stored = (double)sum;
            require((long double)stored == sum, spec->name, "input mode sum is not exact in F64");
            data.input[row + column * data.input_ld] = stored;
        }
    }
    /* The reference uses T_n(cos(theta)) = cos(n theta). */
    const long double span = (long double)spec->upper - spec->lower;
    for (int order = 0; order < spec->orders; ++order) {
        const int numerator = (order % 2 ? -1 : 1) * (1 + order % 3);
        data.coefficients[order] = (double)numerator / (double)(16u << (order % 7));
        data.coefficient_norm += fabsl(data.coefficients[order]);
    }
    for (int m = 0; m < mode_count; ++m) {
        long double norm = 0;
        for (int row = 0; row < modes[m].period; ++row) {
            const long double value = mode_value(m, row);
            norm += value * value;
        }
        data.mode_norm[m] = norm * (spec->rows / modes[m].period);
        const long double scaled = 2 * (mode_eigenvalue(m) - spec->lower) / span - 1;
        require(scaled >= -1 && scaled <= 1, spec->name, "mode outside scaling interval");
        for (int order = 0; order < spec->orders; ++order) {
            const long double term = analytic_term(scaled, order);
            data.terms[m * spec->orders + order] = term;
            data.series_multiplier[m] += (long double)data.coefficients[order] * term;
        }
    }
    memcpy(data.input_snapshot, data.input, input_bytes);
    memcpy(data.coefficient_snapshot, data.coefficients, coefficient_bytes);
    return data;
}

static void release_problem(problem *data) {
    free(data->terms);
    free(data->coefficient_snapshot);
    free(data->coefficients);
    free(data->input_snapshot);
    free(data->input);
}

static openblas_plan prepare_openblas(const test_case *spec, int output_rows) {
    /* Keep the three consecutive terms needed by the recurrence. */
    const int panels = spec->orders < 3 ? spec->orders : 3;
    const size_t elements = (size_t)spec->columns *
        ((size_t)panels * (size_t)spec->rows + (size_t)output_rows);
    const size_t bytes = elements * sizeof(double);
    return (openblas_plan){allocate(bytes), bytes, output_rows, panels};
}

static void execute_openblas(const problem *data, openblas_plan plan, int series,
                             zynum_matrix_view_v1 output, ring_operator *op) {
    const test_case *spec = data->spec;
    const int rows = spec->rows;
    const int columns = spec->columns;
    const int elements = rows * columns;
    const double half = (spec->upper - spec->lower) * 0.5;
    const double center = spec->lower + half;
    double *const staged_output = plan.workspace + plan.panel_count * elements;
    for (int column = 0; column < columns; ++column) {
        cblas_dcopy(rows, data->input + column * data->input_ld, 1,
                    plan.workspace + column * rows, 1);
    }
    for (int order = 0; order < spec->orders; ++order) {
        double *const current = plan.workspace + (order % plan.panel_count) * elements;
        if (order > 0) {
            const double *const previous =
                plan.workspace + ((order - 1) % plan.panel_count) * elements;
            const int32_t status = apply_ring(op, const_panel(previous, elements, rows, columns, rows),
                                              panel(current, elements, rows, columns, rows));
            require(status == 0, spec->name, "peer operator rejected a panel");
            if (center != 0)
                cblas_daxpy(elements, -center, previous, 1, current, 1);
            cblas_dscal(elements, (order == 1 ? 1.0 : 2.0) / half, current, 1);
            if (order > 1) {
                const double *const before_previous =
                    plan.workspace + ((order - 2) % plan.panel_count) * elements;
                cblas_daxpy(elements, -1, before_previous, 1, current, 1);
            }
        }
        if (series && order == 0) {
            cblas_dcopy(elements, current, 1, staged_output, 1);
            cblas_dscal(elements, data->coefficients[0], staged_output, 1);
        } else if (series) {
            cblas_daxpy(elements, data->coefficients[order], current, 1, staged_output, 1);
        } else {
            for (int column = 0; column < columns; ++column) {
                staged_output[order + column * spec->orders] =
                    cblas_ddot(rows, data->input + column * data->input_ld, 1,
                               current + column * rows, 1);
            }
        }
    }
    double *const destination = output.storage.data;
    for (int column = 0; column < columns; ++column) {
        cblas_dcopy(plan.output_rows, staged_output + column * plan.output_rows, 1,
                    destination + column * output.leading_dimension, 1);
    }
}

static zynum_plan prepare_zynum(const test_case *spec, uint32_t kind) {
    const zynum_workspace_size_v1 requested = zynum_spectral_chebyshev_requirements_f64_v1(
        kind, spec->rows, spec->columns, spec->orders);
    require(requested.status == ZYNUM_STATUS_OK && requested.workspace_bytes > 0,
            spec->name, "Zynum workspace query failed");
    /* Deliberately offset the workspace and guard both sides. */
    unsigned char *memory = allocate((size_t)requested.workspace_bytes + 2);
    memory[0] = 0x95;
    memory[(size_t)requested.workspace_bytes + 1] = 0x69;
    return (zynum_plan){memory, {memory + 1, requested.workspace_bytes}};
}

static zynum_spectral_chebyshev_report_f64_v1 execute_zynum(
    const problem *data, zynum_plan plan, int series, zynum_matrix_view_v1 output,
    ring_operator *op) {
    const test_case *spec = data->spec;
    const zynum_const_matrix_view_v1 input = const_panel(
        data->input, data->input_elements, spec->rows, spec->columns, data->input_ld);
    if (!series)
        return RUN_MOMENTS(input, output, spec->orders,
            spec->lower, spec->upper, apply_ring, op, plan.view);
    const zynum_const_buffer_view_v1 weights = {data->coefficients, spec->orders};
    return RUN_SERIES(input, output, weights, spec->lower,
        spec->upper, apply_ring, op, plan.view);
}

static uint64_t fingerprint(const double *values, size_t count) {
    const unsigned char *bytes = (const unsigned char *)values;
    uint64_t state = UINT64_C(14695981039346656037);
    for (size_t byte = 0; byte < count * sizeof(double); ++byte) {
        state ^= bytes[byte];
        state *= UINT64_C(1099511628211);
    }
    return state;
}

static accuracy score(const problem *data, int series, zynum_matrix_view_v1 output) {
    const test_case *spec = data->spec;
    const double *const values = output.storage.data;
    accuracy result = {.passed = 1};
    long double error_square = 0, exact_square = 0;
    for (int column = 0; column < spec->columns; ++column) {
        for (int row = 0; row < output.rows; ++row) {
            long double exact = 0, bound_scale = 0;
            for (int m = 0; m < mode_count; ++m) {
                const long double weight = amplitude(column, m);
                if (series) {
                    const long double contribution = weight * mode_value(m, row);
                    exact += contribution * data->series_multiplier[m];
                    bound_scale += fabsl(contribution) * data->coefficient_norm;
                } else {
                    const long double energy = weight * weight * data->mode_norm[m];
                    exact += energy * data->terms[m * spec->orders + row];
                    bound_scale += energy;
                }
            }
            const int orders = series ? spec->orders : row + 1;
            const long double limit =
                16.0L * DBL_EPSILON * orders * orders * fmaxl(1.0L, bound_scale);
            const double actual = values[row + column * output.leading_dimension];
            const long double error = fabsl((long double)actual - exact);
            result.passed &= isfinite(actual) && error <= limit;
            result.max_error = fmaxl(result.max_error, error);
            result.max_limit = fmaxl(result.max_limit, limit);
            result.max_ratio = fmaxl(result.max_ratio, error / limit);
            error_square += error * error;
            exact_square += exact * exact;
        }
        for (int row = (int)output.rows; row < output.leading_dimension; ++row) {
            require(values[row + column * output.leading_dimension] == padding,
                    spec->name, "output column padding changed");
        }
    }
    require(values[output.storage.elements - 1] == padding, spec->name, "output suffix changed");
    result.scaled_l2 = sqrtl(error_square) / fmaxl(1.0L, sqrtl(exact_square));
    return result;
}

typedef struct {
    zynum_matrix_view_v1 output;
    ring_operator operator_state;
    int series, use_zynum;
    union {
        zynum_plan native;
        openblas_plan peer;
    } workspace;
} execution;

static unsigned parse_argument(const char *text, unsigned limit, const char *detail) {
    unsigned value = 0;
    require(*text != '\0', "arguments", detail);
    for (; *text != '\0'; ++text) {
        require(*text >= '0' && *text <= '9', "arguments", detail);
        value = value * 10 + (unsigned)(*text - '0');
        require(value <= limit, "arguments", detail);
    }
    return value;
}

static void reset_batch(execution *run) {
    const zynum_matrix_view_v1 output = run->output;
    double *const values = output.storage.data;
    for (int64_t i = 0; i < output.storage.elements; ++i)
        values[i] = padding;
    for (int64_t column = 0; column < output.columns; ++column)
        for (int64_t row = 0; row < output.rows; ++row)
            values[row + column * output.leading_dimension] = NAN;
    run->operator_state.calls = 0;
}

static int call_backend(const problem *data, execution *run) {
    const uint64_t previous_calls = run->operator_state.calls;
    const uint64_t expected_calls = (uint64_t)(data->spec->orders - 1);
    int success = 1;
    if (run->use_zynum) {
        const zynum_spectral_chebyshev_report_f64_v1 report = execute_zynum(
            data, run->workspace.native, run->series, run->output, &run->operator_state);
        success = report.status == ZYNUM_STATUS_OK &&
            report.phase == ZYNUM_SPECTRAL_CHEBYSHEV_COMPLETE &&
            report.callbacks_returned == expected_calls &&
            report.order == data->spec->orders - 1 &&
            report.callback_order == (data->spec->orders == 1 ? -1 : data->spec->orders - 1) &&
            report.callback_status == 0;
    } else {
        execute_openblas(data, run->workspace.peer, run->series, run->output, &run->operator_state);
    }
    return success && run->operator_state.calls - previous_calls == expected_calls;
}

static accuracy verify_batch(const problem *data, const execution *run, unsigned calls) {
    const test_case *spec = data->spec;
    require(run->operator_state.calls == (uint64_t)calls * (uint64_t)(spec->orders - 1),
            spec->name, "batch callback count mismatch");
    require(memcmp(data->input, data->input_snapshot,
                   (size_t)data->input_elements * sizeof(double)) == 0,
            spec->name, "input panel changed");
    require(memcmp(data->coefficients, data->coefficient_snapshot,
                   (size_t)spec->orders * sizeof(double)) == 0,
            spec->name, "coefficient vector changed");
    if (run->use_zynum) {
        const zynum_plan plan = run->workspace.native;
        require(plan.allocation[0] == 0x95 && plan.allocation[plan.view.bytes + 1] == 0x69,
                spec->name, "Zynum exceeded workspace byte range");
    }
    const accuracy result = score(data, run->series, run->output);
    require(result.passed, spec->name, "output failed the common accuracy gate");
    return result;
}

static accuracy verify_once(const problem *data, execution *run) {
    reset_batch(run);
    require(call_backend(data, run), data->spec->name, "call report or callback cadence failed");
    return verify_batch(data, run, 1);
}

static unsigned batch_length(const test_case *spec) {
    const unsigned panel_terms = (unsigned)spec->rows * (unsigned)spec->columns * (unsigned)spec->orders;
    const unsigned estimated_calls = 1048576u / panel_terms;
    if (estimated_calls == 0)
        return 1;
    return estimated_calls > 4096u ? 4096u : estimated_calls;
}

static uint64_t clock_ns(void) {
    struct timespec now;
    require(clock_gettime(CLOCK_MONOTONIC, &now) == 0, "timing", "clock_gettime failed");
    return (uint64_t)now.tv_sec * UINT64_C(1000000000) + (uint64_t)now.tv_nsec;
}

static void measure_samples(const problem *data, execution *run, unsigned samples, size_t bytes) {
    const unsigned calls = batch_length(data->spec);
    for (unsigned ordinal = 0; ordinal < samples; ++ordinal) {
        if (ordinal != 0)
            (void)verify_once(data, run);
        reset_batch(run);
        int passed = 1;
        const uint64_t start = clock_ns();
        for (unsigned call = 0; call < calls; ++call)
            passed &= call_backend(data, run);
        const uint64_t end = clock_ns();
        require(passed, data->spec->name, "timed call report or callback cadence failed");
        (void)verify_batch(data, run, calls);
        require(end > start, "timing", "nonpositive elapsed time");
        printf("sample,%u,%" PRIu64 ",%u,%zu\n", ordinal, end - start, calls, bytes);
    }
}

int main(int argc, char **argv) {
    const test_case cases[] = {
        {"order-zero", 12, 1, 1, -2, 2},
        {"two-orders", 12, 2, 2, -2, 2},
        {"symmetric-panel", 252, 4, 17, -2, 2},
        {"asymmetric-panel", 1032, 8, 33, -0.1875, 1.5},
        {"endpoint-panel", 3072, 16, 65, 0.125, 1.375},
        {"wider-panel", 6144, 24, 129, -0.1875, 1.5},
        {"symmetric-nondyadic-scale", 3072, 8, 65, -1.5, 1.5},
    };
    require(argc == 5 && strcmp(argv[1], SPECTRAL_GROUP) == 0, "arguments",
            "usage: worker " SPECTRAL_GROUP " <zynum|openblas> INDEX COUNT");
    const char *backend = argv[2];
    const int use_zynum = strcmp(backend, "zynum") == 0;
    require(use_zynum || strcmp(backend, "openblas") == 0, "arguments", "unknown backend");
    const unsigned index = parse_argument(argv[3], 2 * (sizeof(cases) / sizeof(cases[0])) - 1,
                                           "case index is outside the registered spectral cases");
    const unsigned samples = parse_argument(argv[4], 64, "sample count is outside [0, 64]");
    /* Each fixture contributes one series index and one moments index. */
    const int series = index % 2 == 0;
    const test_case *spec = &cases[index / 2];
    const char *variant = series ? "series" : "moments";

    openblas_set_num_threads(1);
    require(openblas_get_num_threads() == 1, "OpenBLAS", "expected one BLAS thread");
    verify_ring_modes();
    problem data = prepare_problem(spec);
    const int output_rows = series ? spec->rows : spec->orders;
    const int output_ld = output_rows + 2;
    const int output_elements = output_ld * spec->columns + 1;
    double *const values = allocate((size_t)output_elements * sizeof(double));
    execution run = {
        .output = panel(values, output_elements, output_rows, spec->columns, output_ld),
        .operator_state = {spec->rows, spec->columns, 0},
        .series = series,
        .use_zynum = use_zynum,
    };
    size_t bytes;
    if (use_zynum) {
        const uint32_t kind = series ? ZYNUM_SPECTRAL_CHEBYSHEV_SERIES : ZYNUM_SPECTRAL_CHEBYSHEV_MOMENTS;
        run.workspace.native = prepare_zynum(spec, kind);
        bytes = (size_t)run.workspace.native.view.bytes;
    } else {
        run.workspace.peer = prepare_openblas(spec, output_rows);
        bytes = run.workspace.peer.bytes;
    }

    const accuracy acceptance = verify_once(&data, &run);
    fprintf(stderr, "verified,%s,%u,%s,%s,%016" PRIx64 ",%016" PRIx64
            ",%.17Le,%" PRIu64 ",%u,%zu\n", backend, index, variant, spec->name,
            fingerprint(data.input, (size_t)data.input_elements),
            fingerprint(data.coefficients, (size_t)spec->orders), acceptance.max_ratio,
            run.operator_state.calls, batch_length(spec), bytes);
    printf("case," SPECTRAL_GROUP ",%s,%u,%s,%d,%d,%d\n", backend, index, variant,
           spec->rows, spec->columns, spec->orders);
    if (samples != 0)
        measure_samples(&data, &run, samples, bytes);
    puts("pass");

    if (use_zynum)
        free(run.workspace.native.allocation);
    else
        free(run.workspace.peer.workspace);
    free(values);
    release_problem(&data);
    return EXIT_SUCCESS;
}
