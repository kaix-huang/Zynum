// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <zynum/cpu.h>
#include <zynum/fourier.h>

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

static zynum_const_buffer_view_v1 const_buffer(const void *data, int64_t elements) {
    zynum_const_buffer_view_v1 view = {data, elements};
    return view;
}

static zynum_buffer_view_v1 buffer(void *data, int64_t elements) {
    zynum_buffer_view_v1 view = {data, elements};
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

static int fourier_line(void) {
    const zynum_fourier_shape_v1 axis = {1, 1, 4};
    const zynum_fft_size_v1 size = zynum_fft_requirements_v1(axis, ZYNUM_FFT_C64);
    CHECK(size.status == ZYNUM_STATUS_OK && size.points == 4 && size.spectrum_elements == 3);
    CHECK(size.table_elements > 0 && size.table_elements <= 4);
    CHECK(size.real_workspace_elements > 0 && size.real_workspace_elements <= 16);
    CHECK(size.complex_workspace_elements > 0 && size.complex_workspace_elements <= 16);

    zynum_complex_f32_v1 table[5], scratch[16], spectrum[4];
    table[4].re = -88;
    table[4].im = 99;
    const zynum_fft_plan_v1 plan = zynum_fft_init_v1(axis, ZYNUM_FFT_C64, buffer(table, 5));
    CHECK(plan.status == ZYNUM_STATUS_OK && table[4].re == -88 && table[4].im == 99);
    const float input[] = {0, 1, 2, 3};
    const zynum_complex_f32_v1 expected[] = {{6, 0}, {-2, 2}, {-2, 0}};
    spectrum[3].re = spectrum[3].im = 123;
    const zynum_buffer_view_v1 real_scratch = buffer(scratch, size.real_workspace_elements);
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_REAL_FORWARD, const_buffer(input, 4),
                               buffer(spectrum, 4), real_scratch) == ZYNUM_STATUS_OK);
    for (int k = 0; k < 3; ++k) {
        CHECK(spectrum[k].re == expected[k].re && spectrum[k].im == expected[k].im);
    }
    CHECK(spectrum[3].re == 123 && spectrum[3].im == 123);

    float restored[5] = {NAN, NAN, NAN, NAN, -27};
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_REAL_BACKWARD, const_buffer(spectrum, 4),
                               buffer(restored, 5), real_scratch) == ZYNUM_STATUS_OK);
    for (int k = 0; k < 4; ++k)
        CHECK(restored[k] == 4 * input[k]);
    CHECK(restored[4] == -27);

    /* Every input is finite, but the DC bin overflows binary32. */
    const zynum_complex_f32_v1 huge[] = {{FLT_MAX, 0}, {FLT_MAX, 0}, {FLT_MAX, 0}, {FLT_MAX, 0}};
    zynum_complex_f32_v1 saved[4];
    memcpy(saved, spectrum, sizeof saved);
    const zynum_buffer_view_v1 complex_scratch = buffer(scratch, size.complex_workspace_elements);
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_FORWARD, const_buffer(huge, 4),
                               buffer(spectrum, 4), complex_scratch) == ZYNUM_STATUS_NUMERICAL_FAILURE);
    CHECK(memcmp(saved, spectrum, sizeof saved) == 0);

    const zynum_fourier_shape_v1 singleton = {1, 1, 1};
    const zynum_fft_size_v1 scalar = zynum_fft_requirements_v1(singleton, ZYNUM_FFT_C64);
    CHECK(scalar.status == ZYNUM_STATUS_OK && scalar.points == 1 && scalar.spectrum_elements == 1);
    CHECK(scalar.table_elements == 0 && scalar.ieee_workspace_elements <= 16);
    const zynum_fft_plan_v1 identity = zynum_fft_init_v1(singleton, ZYNUM_FFT_C64, buffer(NULL, 0));
    CHECK(identity.status == ZYNUM_STATUS_OK);
    const zynum_complex_f32_v1 nonfinite = {NAN, 7};
    const zynum_buffer_view_v1 ieee_work = buffer(scratch, scalar.ieee_workspace_elements);
    CHECK(zynum_fft_execute_v1(identity, ZYNUM_FFT_IEEE_FORWARD, const_buffer(&nonfinite, 1),
                               buffer(spectrum, 4), ieee_work) == ZYNUM_STATUS_OK);
    CHECK(isnan(spectrum[0].re) && spectrum[0].im == 7);
    CHECK(memcmp(spectrum + 1, saved + 1, 3 * sizeof saved[0]) == 0);
    return 0;
}

/* The same fixed shape exercises all three axes and an odd reduced axis. */
enum { fourier_nx = 2, fourier_ny = 3, fourier_nz = 5 };
enum { fourier_points = fourier_nx * fourier_ny * fourier_nz };
enum { fourier_bins = fourier_nx * fourier_ny * (fourier_nz / 2 + 1) };
static const zynum_fourier_shape_v1 fourier_shape = {fourier_nx, fourier_ny, fourier_nz};

static int fourier_index(int x, int y, int z) {
    return (x * fourier_ny + y) * fourier_nz + z;
}

static complex64 reference_bin(const complex64 *data, int kx, int ky, int kz) {
    complex64 sum = {0, 0};
    const double angle_scale = -2 * acos(-1.0);
    for (int x = 0; x < fourier_nx; ++x) {
        for (int y = 0; y < fourier_ny; ++y) {
            for (int z = 0; z < fourier_nz; ++z) {
                const double phase = angle_scale * ((double)(kx * x) / (double)fourier_nx
                                                    + (double)(ky * y) / (double)fourier_ny
                                                    + (double)(kz * z) / (double)fourier_nz);
                const complex64 twiddle = {cos(phase), sin(phase)};
                sum = plus(sum, times(twiddle, data[fourier_index(x, y, z)]));
            }
        }
    }
    return sum;
}

static int fourier_volume(void) {
    const zynum_fourier_shape_v1 zero = {0, 1, 4};
    const zynum_fourier_shape_v1 prime = {1, 17, 1};
    CHECK(zynum_fft_requirements_v1(zero, ZYNUM_FFT_C128).status == ZYNUM_STATUS_INVALID_DIMENSION);
    CHECK(zynum_fft_requirements_v1(prime, ZYNUM_FFT_C128).status == ZYNUM_STATUS_UNSUPPORTED_FACTOR);
    CHECK(zynum_fft_requirements_v1(fourier_shape, 0).status == ZYNUM_STATUS_INVALID_FLAG);

    const zynum_fft_size_v1 size = zynum_fft_requirements_v1(fourier_shape, ZYNUM_FFT_C128);
    CHECK(size.status == ZYNUM_STATUS_OK && size.points == fourier_points && size.spectrum_elements == fourier_bins);
    CHECK(size.table_elements > 0 && size.table_elements <= 16);
    CHECK(size.complex_workspace_elements > 0 && size.complex_workspace_elements <= 64);
    CHECK(size.real_workspace_elements > 0 && size.real_workspace_elements <= 64);
    CHECK(size.ieee_workspace_elements >= 0 && size.ieee_workspace_elements <= 64);
    complex64 table[16], scratch[64], input[fourier_points + 1], output[fourier_points + 1];
    complex64 alternate[fourier_points];
    const zynum_fft_plan_v1 rejected =
        zynum_fft_init_v1(fourier_shape, ZYNUM_FFT_C128, buffer(table, size.table_elements - 1));
    CHECK(rejected.status == ZYNUM_STATUS_BUFFER_TOO_SMALL);
    const zynum_fft_plan_v1 plan =
        zynum_fft_init_v1(fourier_shape, ZYNUM_FFT_C128, buffer(table, size.table_elements));
    CHECK(plan.status == ZYNUM_STATUS_OK);

    for (int i = 0; i < fourier_points; ++i) {
        input[i].re = (13 * i % 17 - 8) * 0.25;
        input[i].im = (11 * i % 13 - 6) * 0.5;
    }
    input[fourier_points].re = 100;
    input[fourier_points].im = -101;
    output[fourier_points] = input[fourier_points];
    const zynum_const_buffer_view_v1 source = const_buffer(input, fourier_points + 1);
    const zynum_buffer_view_v1 destination = buffer(output, fourier_points + 1);
    const zynum_buffer_view_v1 ieee_scratch = buffer(scratch, size.ieee_workspace_elements);
    const zynum_buffer_view_v1 complex_scratch = buffer(scratch, size.complex_workspace_elements);
    const zynum_buffer_view_v1 separate = buffer(alternate, fourier_points);
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_IEEE_FORWARD, source, destination, ieee_scratch) == ZYNUM_STATUS_OK);
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_FORWARD, source, separate, complex_scratch) == ZYNUM_STATUS_OK);
    for (int x = 0; x < fourier_nx; ++x) {
        for (int y = 0; y < fourier_ny; ++y) {
            for (int z = 0; z < fourier_nz; ++z) {
                const complex64 ref = reference_bin(input, x, y, z);
                const int i = fourier_index(x, y, z);
                const complex64 got = output[i];
                CHECK(fabs(got.re - ref.re) < 1e-11 && fabs(got.im - ref.im) < 1e-11);
                CHECK(fabs(alternate[i].re - ref.re) < 1e-11 && fabs(alternate[i].im - ref.im) < 1e-11);
            }
        }
    }
    const zynum_const_buffer_view_v1 inverse_input = const_buffer(output, fourier_points + 1);
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_IEEE_BACKWARD, inverse_input,
                               separate, ieee_scratch) == ZYNUM_STATUS_OK);
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_IEEE_BACKWARD, inverse_input,
                               destination, ieee_scratch) == ZYNUM_STATUS_ALIASING_NOT_ALLOWED);
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_BACKWARD, inverse_input,
                               destination, complex_scratch) == ZYNUM_STATUS_OK);
    for (int i = 0; i < fourier_points; ++i) {
        const double expected_re = (double)fourier_points * input[i].re;
        const double expected_im = (double)fourier_points * input[i].im;
        CHECK(fabs(output[i].re - expected_re) < 1e-11 && fabs(output[i].im - expected_im) < 1e-11);
        CHECK(fabs(alternate[i].re - expected_re) < 1e-11 && fabs(alternate[i].im - expected_im) < 1e-11);
    }
    CHECK(output[fourier_points].re == 100 && output[fourier_points].im == -101);

    complex64 saved[fourier_points + 1];
    memcpy(saved, output, sizeof saved);
    const zynum_const_buffer_view_v1 overlap = const_buffer(output + 1, fourier_points);
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_FORWARD, overlap,
                               destination, complex_scratch) == ZYNUM_STATUS_ALIASING_NOT_ALLOWED);
    CHECK(zynum_fft_execute_v1(rejected, ZYNUM_FFT_FORWARD, source,
                               destination, complex_scratch) == ZYNUM_STATUS_INVALID_FLAG);
    CHECK(zynum_fft_execute_v1(plan, 0, source, destination, complex_scratch) == ZYNUM_STATUS_INVALID_FLAG);
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_FORWARD, source, destination,
                               buffer(scratch, size.complex_workspace_elements - 1)) == ZYNUM_STATUS_WORKSPACE_TOO_SMALL);
    input[0].im = INFINITY;
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_FORWARD, source,
                               destination, complex_scratch) == ZYNUM_STATUS_NONFINITE_INPUT);
    CHECK(memcmp(saved, output, sizeof saved) == 0);

    double real_input[fourier_points], real_output[fourier_points + 1];
    for (int i = 0; i < fourier_points; ++i) {
        real_input[i] = input[i].re;
        input[i].im = 0;
    }
    const zynum_buffer_view_v1 real_scratch = buffer(scratch, size.real_workspace_elements);
    const zynum_buffer_view_v1 spectrum = buffer(output, fourier_bins + 1);
    output[fourier_bins].re = 17;
    output[fourier_bins].im = -19;
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_REAL_FORWARD, const_buffer(real_input, fourier_points),
                               spectrum, real_scratch) == ZYNUM_STATUS_OK);
    int bin = 0;
    for (int x = 0; x < fourier_nx; ++x) {
        for (int y = 0; y < fourier_ny; ++y) {
            for (int z = 0; z <= fourier_nz / 2; ++z, ++bin) {
                const complex64 ref = reference_bin(input, x, y, z);
                CHECK(fabs(output[bin].re - ref.re) < 1e-11 && fabs(output[bin].im - ref.im) < 1e-11);
            }
        }
    }
    CHECK(output[fourier_bins].re == 17 && output[fourier_bins].im == -19);
    real_output[fourier_points] = 73;
    CHECK(zynum_fft_execute_v1(plan, ZYNUM_FFT_REAL_BACKWARD, const_buffer(output, fourier_bins),
                               buffer(real_output, fourier_points + 1), real_scratch) == ZYNUM_STATUS_OK);
    for (int i = 0; i < fourier_points; ++i)
        CHECK(fabs(real_output[i] - (double)fourier_points * real_input[i]) < 1e-11);
    CHECK(real_output[fourier_points] == 73);
    return 0;
}

static double negative_laplacian(const double *grid, int x, int y, int z) {
    const double center = grid[fourier_index(x, y, z)];
    const double xm = grid[fourier_index((x + fourier_nx - 1) % fourier_nx, y, z)];
    const double xp = grid[fourier_index((x + 1) % fourier_nx, y, z)];
    const double ym = grid[fourier_index(x, (y + fourier_ny - 1) % fourier_ny, z)];
    const double yp = grid[fourier_index(x, (y + 1) % fourier_ny, z)];
    const double zm = grid[fourier_index(x, y, (z + fourier_nz - 1) % fourier_nz)];
    const double zp = grid[fourier_index(x, y, (z + 1) % fourier_nz)];
    return 0.5 * (2 * center - xm - xp) + 2.125 * (2 * center - ym - yp)
           + 3.25 * (2 * center - zm - zp);
}

static int fourier_poisson(void) {
    const zynum_fourier_shape_v1 negative = {1, -2, 3};
    const zynum_fourier_shape_v1 prime = {17, 1, 1};
    CHECK(zynum_grid_fourier_requirements_f64_v1(negative).status == ZYNUM_STATUS_INVALID_DIMENSION);
    CHECK(zynum_grid_fourier_requirements_f64_v1(prime).status == ZYNUM_STATUS_UNSUPPORTED_FACTOR);
    const zynum_grid_fourier_size_f64_v1 size = zynum_grid_fourier_requirements_f64_v1(fourier_shape);
    CHECK(size.status == ZYNUM_STATUS_OK && size.points == fourier_points);
    CHECK(size.table_elements > 0 && size.table_elements <= 16);
    CHECK(size.line_elements > 0 && size.line_elements <= 64);
    complex64 table[16], lines[64];
    double multipliers[fourier_points], grid[fourier_points], rhs[fourier_points];
    double reference[fourier_points], output[fourier_points + 1];
    const zynum_buffer_view_v1 tables = buffer(table, size.table_elements);
    const zynum_buffer_view_v1 factors = buffer(multipliers, size.points);
    const zynum_grid_fourier_plan_f64_v1 invalid =
        zynum_grid_fourier_init_f64_v1(fourier_shape, 0, 2.125, 3.25, tables, factors);
    CHECK(invalid.status == ZYNUM_STATUS_INVALID_COEFFICIENT);
    const zynum_grid_fourier_plan_f64_v1 plan =
        zynum_grid_fourier_init_f64_v1(fourier_shape, 0.5, 2.125, 3.25, tables, factors);
    CHECK(plan.status == ZYNUM_STATUS_OK);

    const double mode_x[] = {1, -1}, mode_y[] = {-2, 0, 2}, mode_z[] = {0, 1, 2, -1, -2};
    const double dc = 17;
    for (int x = 0; x < fourier_nx; ++x)
        for (int y = 0; y < fourier_ny; ++y)
            for (int z = 0; z < fourier_nz; ++z)
                reference[fourier_index(x, y, z)] = mode_x[x] + mode_y[y] + mode_z[z];
    double projected_sq = 0;
    for (int x = 0; x < fourier_nx; ++x) {
        for (int y = 0; y < fourier_ny; ++y) {
            for (int z = 0; z < fourier_nz; ++z) {
                const double value = negative_laplacian(reference, x, y, z);
                rhs[fourier_index(x, y, z)] = dc + value;
                projected_sq += value * value;
            }
        }
    }
    output[fourier_points] = -327;
    const zynum_const_buffer_view_v1 input = const_buffer(rhs, size.points);
    const zynum_buffer_view_v1 dest = buffer(output, fourier_points + 1);
    const zynum_buffer_view_v1 grid_work = buffer(grid, size.points);
    const zynum_buffer_view_v1 line_work = buffer(lines, size.line_elements);
    const double relative = 1e-12;
    zynum_grid_fourier_report_f64_v1 result =
        zynum_grid_fourier_poisson_f64_v1(plan, input, dest, grid_work, line_work, 0, relative);
    CHECK(result.status == ZYNUM_STATUS_OK && result.has_residual == 1);
    CHECK(fabs(result.rhs_mean - dc) < 1e-12 && fabs(result.solution_mean) < 1e-12);
    CHECK(fabs(result.projected_rhs_l2 - sqrt(projected_sq)) < 1e-12);
    CHECK(fabs(result.tolerance_l2 - relative * sqrt(projected_sq)) < 1e-22);
    CHECK(result.residual_l2 >= 0 && result.residual_l2 <= result.tolerance_l2);
    double actual_sum = 0;
    double residual_sq = 0;
    for (int x = 0; x < fourier_nx; ++x) {
        for (int y = 0; y < fourier_ny; ++y) {
            for (int z = 0; z < fourier_nz; ++z) {
                const int i = fourier_index(x, y, z);
                CHECK(fabs(output[i] - reference[i]) < 1e-11);
                actual_sum += output[i];
                const double residual = negative_laplacian(output, x, y, z) - (rhs[i] - dc);
                residual_sq += residual * residual;
            }
        }
    }
    CHECK(fabs(actual_sum) < 1e-11 && sqrt(residual_sq) <= result.tolerance_l2);
    CHECK(output[fourier_points] == -327);

    double saved[fourier_points + 1];
    memcpy(saved, output, sizeof saved);
    result = zynum_grid_fourier_poisson_f64_v1(plan, input, dest, grid_work, line_work, NAN, relative);
    CHECK(result.status == ZYNUM_STATUS_INVALID_COEFFICIENT);
    result = zynum_grid_fourier_poisson_f64_v1(invalid, input, dest, grid_work, line_work, 0, relative);
    CHECK(result.status == ZYNUM_STATUS_INVALID_FLAG);
    result = zynum_grid_fourier_poisson_f64_v1(plan, input, dest, grid_work,
                                              buffer(lines, size.line_elements - 1), 0, relative);
    CHECK(result.status == ZYNUM_STATUS_WORKSPACE_TOO_SMALL);
    result = zynum_grid_fourier_poisson_f64_v1(plan, input, dest, dest, line_work, 0, relative);
    CHECK(result.status == ZYNUM_STATUS_ALIASING_NOT_ALLOWED);
    rhs[0] = INFINITY;
    result = zynum_grid_fourier_poisson_f64_v1(plan, input, dest, grid_work, line_work, 0, relative);
    CHECK(result.status == ZYNUM_STATUS_NONFINITE_INPUT);
    CHECK(memcmp(saved, output, sizeof saved) == 0);

    /* The mode has eigenvalue 2^102. Dividing a normal binary64 RHS by
     * that eigenvalue underflows to zero and leaves a measurable residual. */
    const zynum_fourier_shape_v1 pair = {1, 1, 2};
    const zynum_grid_fourier_plan_f64_v1 stiff =
        zynum_grid_fourier_init_f64_v1(pair, 1, 1, 0x1p100, tables, factors);
    CHECK(stiff.status == ZYNUM_STATUS_OK);
    const double small[] = {DBL_MIN, -DBL_MIN};
    result = zynum_grid_fourier_poisson_f64_v1(stiff, const_buffer(small, 2), dest,
                                              grid_work, line_work, 0, 0);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE && result.has_residual == 1);
    CHECK(result.rhs_mean == 0 && result.tolerance_l2 == 0);
    CHECK(result.residual_l2 > 0 && result.residual_l2 == result.projected_rhs_l2);
    CHECK(memcmp(saved, output, sizeof saved) == 0);

    /* On a two-point grid the nonconstant mode has eigenvalue 4*w.
     * At w=5/16 the candidate +/-tiny gives an exact relative residual
     * of 1/4, even though the binary64 stencil rounds back to the RHS. */
    const double tiny[] = {DBL_TRUE_MIN, -DBL_TRUE_MIN};
    const zynum_grid_fourier_plan_f64_v1 fractional =
        zynum_grid_fourier_init_f64_v1(pair, 1, 1, 5.0 / 16, tables, factors);
    CHECK(fractional.status == ZYNUM_STATUS_OK);
    result = zynum_grid_fourier_poisson_f64_v1(fractional, const_buffer(tiny, 2), dest,
                                              grid_work, line_work, 0, 1e-12);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE && result.has_residual == 1);
    CHECK(result.residual_l2 > 0 && memcmp(saved, output, sizeof saved) == 0);

    const zynum_grid_fourier_plan_f64_v1 unit =
        zynum_grid_fourier_init_f64_v1(pair, 1, 1, 1, tables, factors);
    CHECK(unit.status == ZYNUM_STATUS_OK);
    result = zynum_grid_fourier_poisson_f64_v1(unit, const_buffer(tiny, 2), dest,
                                              grid_work, line_work, DBL_TRUE_MIN, 0);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE && result.has_residual == 1);
    result = zynum_grid_fourier_poisson_f64_v1(unit, const_buffer(tiny, 2), dest,
                                              grid_work, line_work, 0, 0.75);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE && result.has_residual == 1);
    CHECK(memcmp(saved, output, sizeof saved) == 0);

    const zynum_fourier_shape_v1 square = {1, 2, 2};
    const zynum_grid_fourier_plan_f64_v1 anisotropic =
        zynum_grid_fourier_init_f64_v1(square, 1, 0x1p-113, 1, tables, factors);
    CHECK(anisotropic.status == ZYNUM_STATUS_OK);
    const double alternating[] = {1, -1, -1, 1};
    result = zynum_grid_fourier_poisson_f64_v1(anisotropic, const_buffer(alternating, 4),
                                              dest, grid_work, line_work, 0, 0);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE && result.has_residual == 1);
    CHECK(result.residual_l2 == 0x1p-112);
    CHECK(memcmp(saved, output, sizeof saved) == 0);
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

static int chebyshev(zynum_workspace_v1 work, int native_f64) {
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

    zynum_spectral_chebyshev_report_f64_v1 (*const run_series)(
        zynum_const_matrix_view_v1, zynum_matrix_view_v1, zynum_const_buffer_view_v1, double, double,
        zynum_spectral_chebyshev_apply_f64_v1, void *, zynum_workspace_v1) =
        native_f64 ? zynum_spectral_chebyshev_series_native_f64_v1 : zynum_spectral_chebyshev_series_f64_v1;
    zynum_spectral_chebyshev_report_f64_v1 (*const run_moments)(
        zynum_const_matrix_view_v1, zynum_matrix_view_v1, int64_t, double, double,
        zynum_spectral_chebyshev_apply_f64_v1, void *, zynum_workspace_v1) =
        native_f64 ? zynum_spectral_chebyshev_moments_native_f64_v1 : zynum_spectral_chebyshev_moments_f64_v1;
    chebyshev_operator_state state = {0, 0, 0};
    memcpy(series, initial, sizeof series);
    zynum_spectral_chebyshev_report_f64_v1 result = run_series(
        series_input, series_output, coeff, 0, 4, chebyshev_diagonal, &state, series_work);
    CHECK(result.status == ZYNUM_STATUS_OK);
    CHECK(result.phase == ZYNUM_SPECTRAL_CHEBYSHEV_COMPLETE && result.callback_status == 0);
    CHECK(state.calls == 3 && result.callbacks_returned == 3);
    CHECK(result.order == 3 && result.callback_order == 3);
    CHECK(memcmp(series, expected_series, sizeof series) == 0);

    state.calls = 0;
    memcpy(moments, moment_canaries, sizeof moments);
    result = run_moments(
        x, moments_output, 4, 0, 4, chebyshev_diagonal, &state, moments_work);
    CHECK(result.status == ZYNUM_STATUS_OK);
    CHECK(result.phase == ZYNUM_SPECTRAL_CHEBYSHEV_COMPLETE && result.callback_status == 0);
    CHECK(state.calls == 3 && result.callbacks_returned == 3);
    CHECK(result.order == 3 && result.callback_order == 3);
    CHECK(memcmp(moments, expected_moments, sizeof moments) == 0);

    state.calls = 0;
    state.reject_on = 3;
    memcpy(series, initial, sizeof series);
    result = run_series(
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
    result = run_moments(
        x, moments_output, 4, 0, 4, chebyshev_diagonal, &state, moments_work);
    CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE);
    CHECK(result.phase == ZYNUM_SPECTRAL_CHEBYSHEV_RECURRENCE && result.callback_status == 0);
    CHECK(state.calls == 3 && result.callbacks_returned == 3);
    CHECK(result.order == 3 && result.callback_order == 3);
    CHECK(memcmp(moments, moment_canaries, sizeof moments) == 0);

    /* The reciprocal half-width exceeds DBL_MAX. The zero eigenmode
     * still has exact scaled eigenvalue -1 under widened arithmetic. */
    const double narrow_input[] = {1, 0, 0, -71, 0, 0, 0, -73};
    memcpy(series, narrow_input, sizeof series);
    state.calls = 0;
    state.omit_on = 0;
    result = run_series(series_input, series_output, coeff, 0, DBL_MIN * 0.25,
                        chebyshev_diagonal, &state, series_work);
    if (native_f64) {
        CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE && state.calls == 0);
        CHECK(memcmp(series, narrow_input, sizeof series) == 0);
        result = run_moments(series_input, moments_output, 4, 0, DBL_MIN * 0.25,
                             chebyshev_diagonal, &state, moments_work);
        CHECK(result.status == ZYNUM_STATUS_NUMERICAL_FAILURE && state.calls == 0);
        CHECK(memcmp(moments, moment_canaries, sizeof moments) == 0);
    } else {
        CHECK(result.status == ZYNUM_STATUS_OK && state.calls == 3);
        CHECK(series[0] == -1.75 && series[3] == -71 && series[7] == -73);
        CHECK(series[1] == 0 && series[2] == 0 && series[4] == 0 && series[5] == 0 && series[6] == 0);
    }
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
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
    /* A bundled compiler runtime must never shadow the host CPU detector. */
    CHECK(__builtin_cpu_supports("sse2") != 0);
#endif
    uint64_t scratch[8192];
    const zynum_workspace_v1 workspace = {scratch, sizeof scratch};
    CHECK(real_products(workspace) == 0);
    CHECK(complex_products(workspace) == 0);
    CHECK(periodic_grid(workspace) == 0);
    CHECK(periodic_poisson(workspace) == 0);
    CHECK(fourier_line() == 0);
    CHECK(fourier_volume() == 0);
    CHECK(fourier_poisson() == 0);
    CHECK(real_generalized_eigen(workspace) == 0);
    CHECK(complex_generalized_eigen(workspace) == 0);
    CHECK(chebyshev(workspace, 0) == 0);
    CHECK(chebyshev(workspace, 1) == 0);
    CHECK(rejection_paths(workspace) == 0);
    puts("Zynum CPU v1: dense, grid, transform and spectral checks passed");
    return 0;
}
