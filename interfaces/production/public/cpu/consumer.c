// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <zynum/cpu.h>

#define CHECK(condition)                                                       \
    do {                                                                       \
        if (!(condition)) {                                                     \
            fprintf(stderr, "line %d: %s\n", __LINE__, #condition);             \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static zynum_const_matrix_view_v1 const_matrix(const void *data, int64_t length,
                                             int64_t rows, int64_t cols, int64_t ld) {
    zynum_const_matrix_view_v1 view = {{data, length}, rows, cols, ld};
    return view;
}

static zynum_matrix_view_v1 matrix(void *data, int64_t length, int64_t rows,
                                 int64_t cols, int64_t ld) {
    zynum_matrix_view_v1 view = {{data, length}, rows, cols, ld};
    return view;
}

static int real_products(zynum_workspace_v1 work) {
    const double a_values[] = {1, 4, 2, 5, 3, 6};
    const double at_values[] = {1, 2, 3, 4, 5, 6};
    const double b_values[] = {7, 9, 11, 8, 10, 12};
    const double bt_values[] = {7, 8, 9, 10, 11, 12};
    const double expected[] = {58, 139, -71, 64, 154, -71};
    double c_values[] = {NAN, NAN, -71, NAN, NAN, -71};
    const zynum_const_matrix_view_v1 a = const_matrix(a_values, 6, 2, 3, 2);
    const zynum_const_matrix_view_v1 at = const_matrix(at_values, 6, 3, 2, 3);
    const zynum_const_matrix_view_v1 b = const_matrix(b_values, 6, 3, 2, 3);
    const zynum_const_matrix_view_v1 bt = const_matrix(bt_values, 6, 2, 3, 2);
    const zynum_matrix_view_v1 c = matrix(c_values, 6, 2, 2, 3);

    zynum_status_v1 status = zynum_dense_gemm_f64_nn_v1(a, b, c, 1, 0, work);
    CHECK(status == ZYNUM_STATUS_OK);
    CHECK(memcmp(c_values, expected, sizeof expected) == 0);
    status = zynum_dense_gemm_f64_tn_v1(at, b, c, -0.5, 1.5, work);
    CHECK(status == ZYNUM_STATUS_OK);
    CHECK(memcmp(c_values, expected, sizeof expected) == 0);
    status = zynum_dense_gemm_f64_nt_v1(a, bt, c, 2, -1, work);
    CHECK(status == ZYNUM_STATUS_OK);
    CHECK(memcmp(c_values, expected, sizeof expected) == 0);
    return 0;
}

typedef zynum_complex_f64_v1 complex64;

static complex64 plus(complex64 a, complex64 b) {
    complex64 value = {a.re + b.re, a.im + b.im};
    return value;
}

static complex64 times(complex64 a, complex64 b) {
    complex64 value = {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
    return value;
}

static int complex_products(zynum_workspace_v1 work) {
    enum { m = 3, n = 5, k = 129, lda = m + 2, ldb = n + 1, ldc = m + 3 };
    complex64 a[lda * k], t[(k + 1) * m], b[ldb * k], r[(k + 1) * n];
    complex64 c[ldc * n];
    const complex64 alpha = {0.5, -0.25};
    const complex64 beta = {-0.125, 0.75};
    const complex64 initial = {2, -3};
    const complex64 pad = {77, -991};
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < m; ++i) {
            complex64 value = {((j * 3 + i * 7) % 11 - 5) * 0.125,
                               ((i * 5 + j * 7) % 13 - 6) * 0.25};
            a[j * lda + i] = value;
            t[i * (k + 1) + j] = value;
        }
        for (int i = 0; i < n; ++i) {
            complex64 value = {((j * 11 + i * 5) % 17 - 8) * 0.25,
                               ((j * 5 + i * 9) % 19 - 9) * 0.125};
            b[j * ldb + i] = value;
            r[i * (k + 1) + j] = value;
        }
    }
    const zynum_matrix_view_v1 output = matrix(c, ldc * n, m, n, ldc);
    for (int conjugate = 0; conjugate <= 1; ++conjugate) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < ldc; ++i)
                c[j * ldc + i] = i < m ? initial : pad;
        const zynum_status_v1 status = conjugate
            ? zynum_dense_gemm_c128_nc_v1(
                const_matrix(a, lda * k, m, k, lda), const_matrix(b, ldb * k, n, k, ldb),
                output, alpha, beta, work)
            : zynum_dense_gemm_c128_tn_v1(
                const_matrix(t, (k + 1) * m, k, m, k + 1), const_matrix(r, (k + 1) * n, k, n, k + 1),
                output, alpha, beta, work);
        CHECK(status == ZYNUM_STATUS_OK);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                complex64 sum = {0, 0};
                for (int p = 0; p < k; ++p) {
                    complex64 rhs = b[p * ldb + j];
                    if (conjugate) rhs.im = -rhs.im;
                    sum = plus(sum, times(a[p * lda + i], rhs));
                }
                const complex64 expected = plus(times(alpha, sum), times(beta, initial));
                CHECK(c[j * ldc + i].re == expected.re && c[j * ldc + i].im == expected.im);
            }
            for (int i = m; i < ldc; ++i) {
                CHECK(c[j * ldc + i].re == pad.re && c[j * ldc + i].im == pad.im);
            }
        }
    }
    return 0;
}

static int periodic_grid(zynum_workspace_v1 work) {
    const double source[] = {1, -2, 3, 7, -8, 9};
    double destination[] = {NAN, NAN, NAN, NAN, NAN, NAN, -97};
    const zynum_const_buffer_view_v1 input = {source, 6};
    const zynum_buffer_view_v1 output = {destination, 7};
    CHECK(zynum_grid_periodic_laplacian_f64_v1(input, output, 2, 1, 3, 0.5, 1.25, 2.125, work) == ZYNUM_STATUS_OK);
    for (int x = 0; x < 2; ++x) {
        for (int z = 0; z < 3; ++z) {
            const double center = source[3 * x + z];
            const double left = source[3 * x + (z + 2) % 3];
            const double right = source[3 * x + (z + 1) % 3];
            const double other_x = source[3 * (1 - x) + z];
            const double ref = 0.5 * (other_x - 2 * center + other_x)
                             + 2.125 * (left - 2 * center + right);
            CHECK(destination[3 * x + z] == ref);
        }
    }
    CHECK(destination[6] == -97);
    double saved[7];
    memcpy(saved, destination, sizeof saved);
    CHECK(zynum_grid_periodic_laplacian_f64_v1(input, output, 2, 1, 3, 0.5, NAN, 2.125, work) == ZYNUM_STATUS_INVALID_COEFFICIENT);
    CHECK(memcmp(saved, destination, sizeof saved) == 0);
    return 0;
}

static int periodic_poisson(zynum_workspace_v1 work) {
    /* With two x points and inv_hx2 = 1/2, the zero-mean mode has eigenvalue 2. */
    const double rhs[] = {2, -2};
    const double initial[] = {-91, 173, -701, 313};
    double solution[4];
    memcpy(solution, initial, sizeof initial);
    const zynum_const_buffer_view_v1 input = {rhs, 2};
    const zynum_buffer_view_v1 output = {solution, 4};
    zynum_grid_periodic_poisson_options_f64_v1 options = {
        2, 1, 1, 0.5, 1, 1, 1e-12, 0, 8
    };

    const zynum_grid_periodic_poisson_size_f64_v1 size =
        zynum_grid_periodic_poisson_requirements_f64_v1(options);
    CHECK(size.status == ZYNUM_STATUS_OK);
    CHECK(size.points == 2 && size.workspace_bytes > 1 && size.workspace_bytes < work.bytes);
    const zynum_workspace_v1 unaligned = {(unsigned char *)work.data + 1, size.workspace_bytes};
    zynum_grid_periodic_poisson_report_f64_v1 result =
        zynum_grid_periodic_poisson_f64_v1(input, output, options, unaligned);
    CHECK(result.status == ZYNUM_STATUS_OK);
    CHECK(result.termination_reason == ZYNUM_GRID_PERIODIC_POISSON_CONVERGED && result.has_final == 1);
    CHECK(fabs(solution[0] - 1) <= 1e-12 && fabs(solution[1] + 1) <= 1e-12);
    CHECK(solution[2] == initial[2] && solution[3] == initial[3]);
    CHECK(result.residual_l2 <= options.absolute_tolerance_l2 && fabs(result.solution_mean) <= 1e-12);

    memcpy(solution, initial, sizeof initial);
    const zynum_workspace_v1 short_work = {unaligned.data, 1};
    result = zynum_grid_periodic_poisson_f64_v1(input, output, options, short_work);
    CHECK(result.status == ZYNUM_STATUS_WORKSPACE_TOO_SMALL);
    CHECK(memcmp(solution, initial, sizeof initial) == 0);

    const zynum_const_buffer_view_v1 overlapped_input = {solution + 2, 2};
    result = zynum_grid_periodic_poisson_f64_v1(overlapped_input, output, options, unaligned);
    CHECK(result.status == ZYNUM_STATUS_ALIASING_NOT_ALLOWED);
    CHECK(memcmp(solution, initial, sizeof initial) == 0);

    const double invalid_rhs[] = {NAN, -2};
    const zynum_const_buffer_view_v1 invalid_input = {invalid_rhs, 2};
    result = zynum_grid_periodic_poisson_f64_v1(invalid_input, output, options, unaligned);
    CHECK(result.status == ZYNUM_STATUS_NONFINITE_INPUT);
    CHECK(memcmp(solution, initial, sizeof initial) == 0);

    options.max_iterations = 0;
    result = zynum_grid_periodic_poisson_f64_v1(input, output, options, unaligned);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE);
    CHECK(result.termination_reason == ZYNUM_GRID_PERIODIC_POISSON_ITERATION_LIMIT);
    CHECK(result.iterations == 0 && result.has_final == 0);
    CHECK(memcmp(solution, initial, sizeof initial) == 0);

    /* The active initial values are the exact solution plus a constant.
     * The two declared views alias exactly and leave the padding untouched. */
    solution[0] = 8;
    solution[1] = 6;
    const zynum_const_buffer_view_v1 previous = {solution, 4};
    result = zynum_grid_periodic_poisson_with_initial_f64_v1(input, previous, output, options, unaligned);
    CHECK(result.status == ZYNUM_STATUS_OK && result.has_final == 1);
    CHECK(result.termination_reason == ZYNUM_GRID_PERIODIC_POISSON_CONVERGED && result.iterations == 0);
    CHECK(result.action_count == 1);
    CHECK(solution[0] == 1 && solution[1] == -1);
    CHECK(solution[2] == initial[2] && solution[3] == initial[3]);

    memcpy(solution, initial, sizeof initial);
    result = zynum_grid_periodic_poisson_with_initial_f64_v1(input, previous, output, options, unaligned);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE);
    CHECK(result.termination_reason == ZYNUM_GRID_PERIODIC_POISSON_ITERATION_LIMIT);
    CHECK(memcmp(solution, initial, sizeof initial) == 0);

    /* Both RHS and initial are read-only until publication. */
    result = zynum_grid_periodic_poisson_with_initial_f64_v1(input, input, output, options, unaligned);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE);
    CHECK(result.termination_reason == ZYNUM_GRID_PERIODIC_POISSON_ITERATION_LIMIT);
    CHECK(memcmp(solution, initial, sizeof initial) == 0);

    result = zynum_grid_periodic_poisson_with_initial_f64_v1(input, overlapped_input, output, options, unaligned);
    CHECK(result.status == ZYNUM_STATUS_ALIASING_NOT_ALLOWED);
    const zynum_const_buffer_view_v1 short_initial = {rhs, 1};
    result = zynum_grid_periodic_poisson_with_initial_f64_v1(input, short_initial, output, options, unaligned);
    CHECK(result.status == ZYNUM_STATUS_BUFFER_TOO_SMALL);
    result = zynum_grid_periodic_poisson_with_initial_f64_v1(input, invalid_input, output, options, unaligned);
    CHECK(result.status == ZYNUM_STATUS_NONFINITE_INPUT);
    double guess[] = {8, 6};
    const zynum_const_buffer_view_v1 guess_view = {guess, 2};
    const zynum_workspace_v1 overlapping_work = {guess, sizeof guess};
    result = zynum_grid_periodic_poisson_with_initial_f64_v1(input, guess_view, output, options, overlapping_work);
    CHECK(result.status == ZYNUM_STATUS_ALIASING_NOT_ALLOWED);
    CHECK(memcmp(solution, initial, sizeof initial) == 0 && guess[0] == 8 && guess[1] == 6);
    return 0;
}

static int real_generalized_eigen(zynum_workspace_v1 work) {
    /* The symmetric and antisymmetric modes have generalized eigenvalues 3 and 1. */
    const double a_values[] = {5, 4, 4, 5};
    const double b_values[] = {2, 1, 1, 2};
    const double indefinite_values[] = {2, 1, 1, 0};
    const double value_canaries[] = {-71, -73, -79};
    const double vector_canaries[] = {-89, -97, -101, -103, -107, -109};
    double values[3], vectors[6];
    memcpy(values, value_canaries, sizeof values);
    memcpy(vectors, vector_canaries, sizeof vectors);
    const zynum_const_matrix_view_v1 a = const_matrix(a_values, 4, 2, 2, 2);
    const zynum_const_matrix_view_v1 b = const_matrix(b_values, 4, 2, 2, 2);
    const zynum_buffer_view_v1 eigenvalues = {values, 3};
    const zynum_matrix_view_v1 eigenvectors = matrix(vectors, 6, 2, 2, 3);
    const zynum_workspace_size_v1 size =
        zynum_dense_generalized_eigen_requirements_f64_v1(2);
    CHECK(size.status == ZYNUM_STATUS_OK);
    CHECK(size.workspace_bytes > 0 && size.workspace_bytes < work.bytes);
    const zynum_workspace_v1 unaligned = {(unsigned char *)work.data + 1, size.workspace_bytes};
    zynum_dense_generalized_eigen_report_v1 result =
        zynum_dense_generalized_eigen_f64_v1(a, b, eigenvalues, eigenvectors, -1, unaligned);
    CHECK(result.status == ZYNUM_STATUS_OK);
    CHECK(result.termination_reason == ZYNUM_DENSE_GENERALIZED_EIGEN_CONVERGED && result.failing_pivot == 0);
    CHECK(fabs(values[0] - 1) <= 1e-12 && fabs(values[1] - 3) <= 1e-12);
    CHECK(values[2] == value_canaries[2]);
    for (int j = 0; j < 2; ++j) {
        const double *v = vectors + 3 * j;
        double bv[2];
        CHECK(v[2] == vector_canaries[3 * j + 2]);
        for (int i = 0; i < 2; ++i) {
            const double av = a_values[i] * v[0] + a_values[i + 2] * v[1];
            bv[i] = b_values[i] * v[0] + b_values[i + 2] * v[1];
            CHECK(fabs(av - values[j] * bv[i]) <= 1e-12);
        }
        for (int k = 0; k < 2; ++k) {
            const double *u = vectors + 3 * k;
            CHECK(fabs(u[0] * bv[0] + u[1] * bv[1] - (k == j)) <= 1e-12);
        }
    }

    result = zynum_dense_generalized_eigen_f64_v1(a, a, eigenvalues, eigenvectors, -1, unaligned);
    CHECK(result.status == ZYNUM_STATUS_OK);
    CHECK(result.termination_reason == ZYNUM_DENSE_GENERALIZED_EIGEN_CONVERGED);
    CHECK(fabs(values[0] - 1) <= 1e-12 && fabs(values[1] - 1) <= 1e-12);
    CHECK(values[2] == value_canaries[2] && vectors[2] == vector_canaries[2] && vectors[5] == vector_canaries[5]);

    memcpy(values, value_canaries, sizeof values);
    memcpy(vectors, vector_canaries, sizeof vectors);
    const zynum_buffer_view_v1 overlapped_values = {vectors + 2, 2};
    result = zynum_dense_generalized_eigen_f64_v1(a, b, overlapped_values, eigenvectors, -1, unaligned);
    CHECK(result.status == ZYNUM_STATUS_ALIASING_NOT_ALLOWED);
    CHECK(result.termination_reason == ZYNUM_DENSE_GENERALIZED_EIGEN_NONE);
    CHECK(memcmp(values, value_canaries, sizeof values) == 0);
    CHECK(memcmp(vectors, vector_canaries, sizeof vectors) == 0);

    const zynum_workspace_v1 empty = {NULL, 0};
    result = zynum_dense_generalized_eigen_f64_v1(a, b, eigenvalues, eigenvectors, -1, empty);
    CHECK(result.status == ZYNUM_STATUS_WORKSPACE_TOO_SMALL);
    CHECK(memcmp(values, value_canaries, sizeof values) == 0);
    CHECK(memcmp(vectors, vector_canaries, sizeof vectors) == 0);

    const zynum_const_matrix_view_v1 indefinite = const_matrix(indefinite_values, 4, 2, 2, 2);
    result = zynum_dense_generalized_eigen_f64_v1(a, indefinite, eigenvalues, eigenvectors, -1, unaligned);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE);
    CHECK(result.termination_reason == ZYNUM_DENSE_GENERALIZED_EIGEN_NOT_POSITIVE_DEFINITE);
    CHECK(result.failing_pivot == 2 && result.iterations == 0);
    CHECK(memcmp(values, value_canaries, sizeof values) == 0);
    CHECK(memcmp(vectors, vector_canaries, sizeof vectors) == 0);

    result = zynum_dense_generalized_eigen_f64_v1(a, b, eigenvalues, eigenvectors, -2, unaligned);
    CHECK(result.status == ZYNUM_STATUS_INVALID_LENGTH);
    CHECK(memcmp(values, value_canaries, sizeof values) == 0);
    CHECK(memcmp(vectors, vector_canaries, sizeof vectors) == 0);
    return 0;
}

static int complex_generalized_eigen(zynum_workspace_v1 work) {
    const complex64 a_values[] = {{5, 0}, {0, 4}, {0, -4}, {5, 0}};
    const complex64 b_values[] = {{2, 0}, {0, 1}, {0, -1}, {2, 0}};
    const double value_canaries[] = {-71, -73, -79};
    const complex64 vector_canaries[] = {
        {-89, 91}, {-97, 99}, {-101, 103}, {-107, 109}, {-113, 127}, {-131, 137}
    };
    double values[3];
    complex64 vectors[6];
    memcpy(values, value_canaries, sizeof values);
    memcpy(vectors, vector_canaries, sizeof vectors);
    const zynum_const_matrix_view_v1 a = const_matrix(a_values, 4, 2, 2, 2);
    const zynum_const_matrix_view_v1 b = const_matrix(b_values, 4, 2, 2, 2);
    const zynum_buffer_view_v1 eigenvalues = {values, 3};
    const zynum_matrix_view_v1 eigenvectors = matrix(vectors, 6, 2, 2, 3);
    const zynum_workspace_size_v1 size =
        zynum_dense_generalized_eigen_requirements_c128_v1(2);
    CHECK(size.status == ZYNUM_STATUS_OK);
    CHECK(size.workspace_bytes > 0 && size.workspace_bytes < work.bytes);
    const zynum_workspace_v1 unaligned = {(unsigned char *)work.data + 1, size.workspace_bytes};
    zynum_dense_generalized_eigen_report_v1 result =
        zynum_dense_generalized_eigen_c128_v1(a, b, eigenvalues, eigenvectors, -1, unaligned);
    CHECK(result.status == ZYNUM_STATUS_OK);
    CHECK(result.termination_reason == ZYNUM_DENSE_GENERALIZED_EIGEN_CONVERGED && result.failing_pivot == 0);
    CHECK(fabs(values[0] - 1) <= 1e-12 && fabs(values[1] - 3) <= 1e-12);
    CHECK(values[2] == value_canaries[2]);
    for (int j = 0; j < 2; ++j) {
        const complex64 *v = vectors + 3 * j;
        complex64 bv[2];
        CHECK(memcmp(v + 2, vector_canaries + 3 * j + 2, sizeof *v) == 0);
        for (int i = 0; i < 2; ++i) {
            const complex64 av = plus(times(a_values[i], v[0]), times(a_values[i + 2], v[1]));
            bv[i] = plus(times(b_values[i], v[0]), times(b_values[i + 2], v[1]));
            CHECK(fabs(av.re - values[j] * bv[i].re) <= 1e-12);
            CHECK(fabs(av.im - values[j] * bv[i].im) <= 1e-12);
        }
        for (int k = 0; k < 2; ++k) {
            const complex64 *u = vectors + 3 * k;
            const complex64 u0 = {u[0].re, -u[0].im};
            const complex64 u1 = {u[1].re, -u[1].im};
            const complex64 gram = plus(times(u0, bv[0]), times(u1, bv[1]));
            CHECK(fabs(gram.re - (k == j)) <= 1e-12 && fabs(gram.im) <= 1e-12);
        }
    }

    memcpy(values, value_canaries, sizeof values);
    memcpy(vectors, vector_canaries, sizeof vectors);
    complex64 invalid_values[4];
    memcpy(invalid_values, a_values, sizeof invalid_values);
    const zynum_const_matrix_view_v1 invalid = const_matrix(invalid_values, 4, 2, 2, 2);
    invalid_values[2].im = 4;
    result = zynum_dense_generalized_eigen_c128_v1(invalid, b, eigenvalues, eigenvectors, -1, unaligned);
    CHECK(result.status == ZYNUM_STATUS_NOT_SELF_ADJOINT);
    CHECK(memcmp(values, value_canaries, sizeof values) == 0);
    CHECK(memcmp(vectors, vector_canaries, sizeof vectors) == 0);

    invalid_values[2].im = NAN;
    result = zynum_dense_generalized_eigen_c128_v1(invalid, b, eigenvalues, eigenvectors, -1, unaligned);
    CHECK(result.status == ZYNUM_STATUS_NONFINITE_INPUT);
    CHECK(memcmp(values, value_canaries, sizeof values) == 0);
    CHECK(memcmp(vectors, vector_canaries, sizeof vectors) == 0);

    result = zynum_dense_generalized_eigen_c128_v1(a, b, eigenvalues, eigenvectors, 0, unaligned);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE);
    CHECK(result.termination_reason == ZYNUM_DENSE_GENERALIZED_EIGEN_ITERATION_LIMIT);
    CHECK(result.iterations == 0 && result.failing_pivot == 0);
    CHECK(memcmp(values, value_canaries, sizeof values) == 0);
    CHECK(memcmp(vectors, vector_canaries, sizeof vectors) == 0);
    return 0;
}

typedef struct {
    int calls;
    int reject_on;
    int omit_on;
} chebyshev_operator_state;

#ifdef __cplusplus
extern "C" {
#endif
static int32_t chebyshev_diagonal(void *operator_data, zynum_const_matrix_view_v1 input,
                                  zynum_matrix_view_v1 output) {
    chebyshev_operator_state *state = (chebyshev_operator_state *)operator_data;
    const double diagonal[] = {0, 1, 4};
    const double *x = (const double *)input.storage.data;
    double *y = (double *)output.storage.data;
    ++state->calls;
    if (x == NULL || y == NULL || input.rows != 3 || input.columns != 2 || input.leading_dimension != 3 ||
        output.rows != 3 || output.columns != 2 || output.leading_dimension != 3 ||
        input.storage.elements != 6 || output.storage.elements != 6)
        return -98;
    /* Omit the last cell on the selected call after scratch buffers rotate. */
    const int cells = state->calls == state->omit_on ? 5 : 6;
    for (int i = 0; i < cells; ++i)
        y[i] = diagonal[i % 3] * x[i];
    if (state->calls == state->reject_on)
        return INT32_MIN;
    return 0;
}
#ifdef __cplusplus
}
#endif

static int chebyshev(zynum_workspace_v1 work) {
    /* A = diag(0, 1, 4) maps to diag(-1, -1/2, 1) on [0, 4]. */
    const double initial[] = {1, 2, 3, -71, -2, 4, -1, -73};
    const double coefficients[] = {1, 2, -0.5, 0.25};
    const double expected_series[] = {-1.75, 1, 8.25, -71, 3.5, 2, -2.75, -73};
    const double expected_moments[] = {14, 6, 8, 12, -89, 21, -11, -3, 13, -97};
    const double moment_canaries[] = {-11, -13, -17, -31, -89, -19, -23, -29, -37, -97};
    double series[8], moments[10];
    const zynum_const_matrix_view_v1 x = const_matrix(initial, 8, 3, 2, 4);
    const zynum_const_matrix_view_v1 series_input = const_matrix(series, 8, 3, 2, 4);
    const zynum_matrix_view_v1 series_output = matrix(series, 8, 3, 2, 4);
    const zynum_matrix_view_v1 moments_output = matrix(moments, 10, 4, 2, 5);
    const zynum_const_buffer_view_v1 coeff = {coefficients, 4};
    const zynum_workspace_size_v1 series_size =
        zynum_spectral_chebyshev_requirements_f64_v1(ZYNUM_SPECTRAL_CHEBYSHEV_SERIES, 3, 2, 4);
    const zynum_workspace_size_v1 moments_size =
        zynum_spectral_chebyshev_requirements_f64_v1(ZYNUM_SPECTRAL_CHEBYSHEV_MOMENTS, 3, 2, 4);
    CHECK(series_size.status == ZYNUM_STATUS_OK);
    CHECK(series_size.workspace_bytes > 0 && series_size.workspace_bytes < work.bytes);
    CHECK(moments_size.status == ZYNUM_STATUS_OK);
    CHECK(moments_size.workspace_bytes > 0 && moments_size.workspace_bytes < work.bytes);
    unsigned char *unaligned = (unsigned char *)work.data + 1;
    const zynum_workspace_v1 series_work = {unaligned, series_size.workspace_bytes};
    const zynum_workspace_v1 moments_work = {unaligned, moments_size.workspace_bytes};

    chebyshev_operator_state state = {0, 0, 0};
    memcpy(series, initial, sizeof series);
    zynum_spectral_chebyshev_report_f64_v1 result = zynum_spectral_chebyshev_series_f64_v1(
        series_input, series_output, coeff, 0, 4, chebyshev_diagonal, &state, series_work);
    CHECK(result.status == ZYNUM_STATUS_OK);
    CHECK(result.phase == ZYNUM_SPECTRAL_CHEBYSHEV_COMPLETE && result.callback_status == 0);
    CHECK(state.calls == 3 && result.callbacks_returned == 3);
    CHECK(result.order == 3 && result.callback_order == 3);
    CHECK(memcmp(series, expected_series, sizeof series) == 0);

    state.calls = 0;
    memcpy(moments, moment_canaries, sizeof moments);
    result = zynum_spectral_chebyshev_moments_f64_v1(
        x, moments_output, 4, 0, 4, chebyshev_diagonal, &state, moments_work);
    CHECK(result.status == ZYNUM_STATUS_OK);
    CHECK(result.phase == ZYNUM_SPECTRAL_CHEBYSHEV_COMPLETE && result.callback_status == 0);
    CHECK(state.calls == 3 && result.callbacks_returned == 3);
    CHECK(result.order == 3 && result.callback_order == 3);
    CHECK(memcmp(moments, expected_moments, sizeof moments) == 0);

    state.calls = 0;
    state.reject_on = 3;
    memcpy(series, initial, sizeof series);
    result = zynum_spectral_chebyshev_series_f64_v1(
        series_input, series_output, coeff, 0, 4, chebyshev_diagonal, &state, series_work);
    CHECK(result.status == ZYNUM_STATUS_CALLBACK_FAILURE);
    CHECK(result.phase == ZYNUM_SPECTRAL_CHEBYSHEV_APPLY && result.callback_status == INT32_MIN);
    CHECK(state.calls == 3 && result.callbacks_returned == 3);
    CHECK(result.order == 3 && result.callback_order == 3);
    CHECK(memcmp(series, initial, sizeof series) == 0);

    state.calls = 0;
    state.reject_on = 0;
    state.omit_on = 3;
    memcpy(moments, moment_canaries, sizeof moments);
    result = zynum_spectral_chebyshev_moments_f64_v1(
        x, moments_output, 4, 0, 4, chebyshev_diagonal, &state, moments_work);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE);
    CHECK(result.phase == ZYNUM_SPECTRAL_CHEBYSHEV_RECURRENCE && result.callback_status == 0);
    CHECK(state.calls == 3 && result.callbacks_returned == 3);
    CHECK(result.order == 3 && result.callback_order == 3);
    CHECK(memcmp(moments, moment_canaries, sizeof moments) == 0);
    return 0;
}

static int rejection_paths(zynum_workspace_v1 work) {
    double a_values[] = {1, 2, 3, 4};
    const double b_values[] = {2, 5, 7, 9};
    const double initial[] = {-17, 42, 211, 8192};
    double c_values[4];
    memcpy(c_values, initial, sizeof initial);
    const zynum_const_matrix_view_v1 a = const_matrix(a_values, 4, 2, 2, 2);
    const zynum_const_matrix_view_v1 b = const_matrix(b_values, 4, 2, 2, 2);
    const zynum_matrix_view_v1 c = matrix(c_values, 4, 2, 2, 2);
    zynum_const_matrix_view_v1 invalid = a;
    invalid.storage.data = NULL;
    CHECK(zynum_dense_gemm_f64_nn_v1(invalid, b, c, 1, 0, work) == ZYNUM_STATUS_NULL_POINTER);
    invalid = a;
    invalid.storage.elements = INT64_MAX;
    CHECK(zynum_dense_gemm_f64_nn_v1(invalid, b, c, 1, 0, work) == ZYNUM_STATUS_SIZE_OVERFLOW);
    invalid.storage.elements = 4;
    invalid.storage.data = (const unsigned char *)a_values + 1;
    CHECK(zynum_dense_gemm_f64_nn_v1(invalid, b, c, 1, 0, work) == ZYNUM_STATUS_MISALIGNED_POINTER);
    invalid = a;
    invalid.leading_dimension = 1;
    CHECK(zynum_dense_gemm_f64_nn_v1(invalid, b, c, 1, 0, work) == ZYNUM_STATUS_INVALID_LEADING_DIMENSION);
    invalid = a;
    invalid.storage.elements = 3;
    CHECK(zynum_dense_gemm_f64_nn_v1(invalid, b, c, 1, 0, work) == ZYNUM_STATUS_BUFFER_TOO_SMALL);
    const zynum_workspace_v1 overlap = {a_values, sizeof a_values};
    CHECK(zynum_dense_gemm_f64_nn_v1(a, b, c, 1, 0, overlap) == ZYNUM_STATUS_ALIASING_NOT_ALLOWED);
    const zynum_workspace_v1 empty = {NULL, 0};
    CHECK(zynum_dense_gemm_f64_nn_v1(a, b, c, 1, 0, empty) == ZYNUM_STATUS_WORKSPACE_TOO_SMALL);
    CHECK(zynum_dense_gemm_f64_tn_v1(a, b, c, 1, 0, empty) == ZYNUM_STATUS_WORKSPACE_TOO_SMALL);
    CHECK(memcmp(c_values, initial, sizeof initial) == 0);
    return 0;
}

int main(void) {
    uint64_t scratch[8192];
    const zynum_workspace_v1 workspace = {scratch, sizeof scratch};
    CHECK(real_products(workspace) == 0);
    CHECK(complex_products(workspace) == 0);
    CHECK(periodic_grid(workspace) == 0);
    CHECK(periodic_poisson(workspace) == 0);
    CHECK(real_generalized_eigen(workspace) == 0);
    CHECK(complex_generalized_eigen(workspace) == 0);
    CHECK(chebyshev(workspace) == 0);
    CHECK(rejection_paths(workspace) == 0);
    puts("Zynum CPU v1: 16 operations and rejection checks passed");
    return 0;
}
