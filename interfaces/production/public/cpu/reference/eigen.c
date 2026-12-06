/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#include "suite.h"

#ifdef ZYNUM_REFERENCE_MEASURE
#include "measure.h"
#endif

#include <math.h>
#include <stdbool.h>
#include <string.h>

#ifdef ZYNUM_REFERENCE_OPENBLAS
#include <cblas.h>
#include <lapacke.h>
_Static_assert(sizeof(lapack_int) == 4, "the OpenBLAS peer requires LP64 LAPACK");
#endif

enum { maximum_order = 64 };

typedef struct {
    long double re, im;
} wide_complex;

typedef struct {
    long double eigenvalue_error, residual, orthogonality, leakage;
} eigen_metrics;

static const wide_complex matrix_canary = {41, -67};
static const double value_canary = -91;

static wide_complex add(wide_complex a, wide_complex b) {
    return (wide_complex){a.re + b.re, a.im + b.im};
}

static wide_complex scale(wide_complex z, long double x) {
    return (wide_complex){z.re * x, z.im * x};
}

static wide_complex conjugate(wide_complex z) {
    return (wide_complex){z.re, -z.im};
}

static wide_complex product(wide_complex a, wide_complex b) {
    return (wide_complex){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

static long double norm_squared(wide_complex z) {
    return z.re * z.re + z.im * z.im;
}

static wide_complex get_element(const void *data, size_t index, bool complex_values) {
    if (complex_values) {
        const zynum_complex_f64_v1 z = ((const zynum_complex_f64_v1 *)data)[index];
        return (wide_complex){z.re, z.im};
    }
    return (wide_complex){((const double *)data)[index], 0};
}

static void put_element(void *data, size_t index, bool complex_values, wide_complex z) {
    if (complex_values) {
        ((zynum_complex_f64_v1 *)data)[index] = (zynum_complex_f64_v1){(double)z.re, (double)z.im};
    } else {
        ((double *)data)[index] = (double)z.re;
    }
}

static wide_complex unit_phase(size_t tag, bool complex_values) {
    static const wide_complex phases[] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    return phases[complex_values ? tag % 4 : 2 * (tag % 2)];
}

static void make_unitary(wide_complex *q, size_t n, bool complex_values) {
    /* In each stage, the stride is coprime to 16, 33 and 64. The groups
       of four are disjoint, so each stage adds at most one fractional bit. */
    static const size_t strides[] = {1, 5, 7, 13};
    for (size_t col = 0; col < n; ++col) q[col + col * n].re = 1;
    for (size_t stage = 0; stage < sizeof strides / sizeof strides[0]; ++stage) {
        for (size_t group = 0; group + 4 <= n; group += 4) {
            size_t rows[4];
            wide_complex v[4];
            for (size_t k = 0; k < 4; ++k) {
                rows[k] = (3 * stage + strides[stage] * (group + k)) % n;
                v[k] = unit_phase(rows[k] + 2 * k + stage, complex_values);
            }
            for (size_t col = 0; col < n; ++col) {
                wide_complex dot = {0, 0};
                wide_complex *column = q + col * n;
                for (size_t k = 0; k < 4; ++k) {
                    dot = add(dot, product(conjugate(v[k]), column[rows[k]]));
                }
                /* H = I - vv^H/2 for v^H v = 4. */
                for (size_t k = 0; k < 4; ++k) {
                    column[rows[k]] = add(column[rows[k]], scale(product(v[k], dot), -0.5L));
                }
            }
        }
    }
}

static void put_self_adjoint(void *data, size_t ld, size_t row, size_t col,
                             bool complex_values, wide_complex z) {
    if (row == col) {
        REFERENCE_CHECK(z.im == 0);
        z.im = 0;
    }
    REFERENCE_CHECK((long double)(double)z.re == z.re && (long double)(double)z.im == z.im);
    put_element(data, row + col * ld, complex_values, z);
    if (row != col) put_element(data, col + row * ld, complex_values, conjugate(z));
}

static void make_pencil(void *a, void *b, wide_complex *l, wide_complex *q, double *spectrum,
                        size_t n, size_t ld, bool complex_values, bool clustered) {
    make_unitary(q, n, complex_values);
    for (size_t row = 0; row < n; ++row) {
        l[row + row * n].re = 1 + (long double)(row % 4) / 16;
        for (size_t col = 0; col < row; ++col) {
            l[row + col * n] = scale(unit_phase(5 * row + 7 * col + row * col, complex_values), 0x1p-8L);
        }
    }
    for (size_t col = 0; col < n; ++col) {
        if (clustered) {
            spectrum[col] = ((int)(col / 3) - (int)(n / 6)) / 8.0;
            if (col % 3 == 2) spectrum[col] += 0x1p-25;
        } else {
            spectrum[col] = ((int)col - (int)(n / 2)) / 16.0;
        }
    }

    /* B = LL^H and A = (LQ) Lambda (LQ)^H. Their exact eigenbasis is
       L^(-H)Q. The largest denominator in A is 2^49, and |A_ij| < 8
       by the bound ||L||_2 <= 1 + 3/16 + (n - 1)/256 and |lambda| <= 2.
       Each entry is exactly representable in binary64. */
    wide_complex *lq = reference_alloc(n * n, sizeof *lq);
    for (size_t col = 0; col < n; ++col) {
        for (size_t row = 0; row < n; ++row) {
            wide_complex dot = {0, 0};
            for (size_t k = 0; k <= row; ++k) {
                dot = add(dot, product(l[row + k * n], q[k + col * n]));
            }
            lq[row + col * n] = dot;
        }
    }
    for (size_t col = 0; col < n; ++col) {
        for (size_t row = col; row < n; ++row) {
            wide_complex av = {0, 0};
            wide_complex bv = {0, 0};
            for (size_t k = 0; k < n; ++k) {
                av = add(av, scale(product(lq[row + k * n], conjugate(lq[col + k * n])), spectrum[k]));
                bv = add(bv, product(l[row + k * n], conjugate(l[col + k * n])));
            }
            put_self_adjoint(a, ld, row, col, complex_values, av);
            put_self_adjoint(b, ld, row, col, complex_values, bv);
        }
    }
    free(lq);
}

static size_t group_of(size_t col, bool clustered) {
    return clustered ? col / 3 : col;
}

static void score(const void *a, const void *b, const wide_complex *l, const wide_complex *q,
                  const double *spectrum, const double *values, const void *vectors,
                  size_t n, size_t ld, bool complex_values, bool clustered, eigen_metrics *maxima) {
    long double a_squared = 0;
    long double b_squared = 0;
    long double gram_squared = 0;
    long double leakage_squared[maximum_order] = {0};
    for (size_t col = 0; col < n; ++col) {
        for (size_t row = 0; row < n; ++row) {
            a_squared += norm_squared(get_element(a, row + col * ld, complex_values));
            b_squared += norm_squared(get_element(b, row + col * ld, complex_values));
        }
    }
    const long double a_norm = sqrtl(a_squared);
    const long double b_norm = sqrtl(b_squared);

    for (size_t col = 0; col < n; ++col) {
        REFERENCE_CHECK(isfinite(values[col]));
        REFERENCE_CHECK(col == 0 || values[col - 1] <= values[col]);
        const long double eigenvalue_error = fabsl((long double)values[col] - spectrum[col]);
        REFERENCE_CHECK(eigenvalue_error <= 1e-10L);
        maxima->eigenvalue_error = fmaxl(maxima->eigenvalue_error, eigenvalue_error);

        wide_complex x[maximum_order];
        wide_complex bx[maximum_order];
        wide_complex whitened[maximum_order];
        long double x_squared = 0;
        long double residual_squared = 0;
        for (size_t row = 0; row < n; ++row) {
            x[row] = get_element(vectors, row + col * ld, complex_values);
            REFERENCE_CHECK(isfinite(x[row].re) && isfinite(x[row].im));
            x_squared += norm_squared(x[row]);
        }
        REFERENCE_CHECK(isfinite(x_squared) && x_squared > 0);
        for (size_t row = 0; row < n; ++row) {
            wide_complex ax = {0, 0};
            bx[row] = (wide_complex){0, 0};
            whitened[row] = (wide_complex){0, 0};
            for (size_t k = 0; k < n; ++k) {
                ax = add(ax, product(get_element(a, row + k * ld, complex_values), x[k]));
                bx[row] = add(bx[row], product(get_element(b, row + k * ld, complex_values), x[k]));
                whitened[row] = add(whitened[row], product(conjugate(l[k + row * n]), x[k]));
            }
            residual_squared += norm_squared(add(ax, scale(bx[row], -values[col])));
        }
        const long double residual_scale = (a_norm + fabsl(values[col]) * b_norm) * sqrtl(x_squared);
        REFERENCE_CHECK(isfinite(residual_scale) && residual_scale > 0);
        const long double residual = sqrtl(residual_squared) / residual_scale;
        REFERENCE_CHECK(residual <= 1e-12L);
        maxima->residual = fmaxl(maxima->residual, residual);

        const size_t group = group_of(col, clustered);
        for (size_t other = 0; other < n; ++other) {
            wide_complex gram = {other == col ? -1 : 0, 0};
            wide_complex projection = {0, 0};
            for (size_t k = 0; k < n; ++k) {
                const wide_complex y = get_element(vectors, k + other * ld, complex_values);
                gram = add(gram, product(conjugate(y), bx[k]));
                projection = add(projection, product(conjugate(q[k + other * n]), whitened[k]));
            }
            gram_squared += norm_squared(gram);
            /* This Frobenius norm of Q_outside^H L^H X_group is invariant
               under phase and unitary basis changes within the cluster. */
            if (group_of(other, clustered) != group) leakage_squared[group] += norm_squared(projection);
        }
    }
    const long double orthogonality = sqrtl(gram_squared);
    REFERENCE_CHECK(orthogonality <= 1e-10L);
    maxima->orthogonality = fmaxl(maxima->orthogonality, orthogonality);
    for (size_t group = 0; group <= group_of(n - 1, clustered); ++group) {
        const long double leakage = sqrtl(leakage_squared[group]);
        REFERENCE_CHECK(leakage <= 1e-7L);
        maxima->leakage = fmaxl(maxima->leakage, leakage);
    }
}

typedef struct {
    const char *name;
    bool complex_values, clustered;
} eigen_variant;

static const size_t eigen_orders[] = {16, 33, 64};
static const eigen_variant eigen_variants[] = {
    {"f64-separated", false, false},
    {"f64-clustered", false, true},
    {"c128-separated", true, false},
    {"c128-clustered", true, true},
};

typedef struct {
    size_t n, ld, elements, element_size;
    eigen_variant variant;
    void *a, *b, *a_before, *b_before, *vectors;
    double *values, *spectrum;
    wide_complex *l, *q;
} eigen_case;

static eigen_case create_case(size_t n, eigen_variant variant) {
    eigen_case pencil = {
        .n = n,
        .ld = n + 3,
        .elements = n * (n + 3),
        .element_size = variant.complex_values ? sizeof(zynum_complex_f64_v1) : sizeof(double),
        .variant = variant,
    };
    pencil.a = reference_alloc(pencil.elements, pencil.element_size);
    pencil.b = reference_alloc(pencil.elements, pencil.element_size);
    pencil.a_before = reference_alloc(pencil.elements, pencil.element_size);
    pencil.b_before = reference_alloc(pencil.elements, pencil.element_size);
    pencil.vectors = reference_alloc(pencil.elements, pencil.element_size);
    pencil.values = reference_alloc(n + 2, sizeof *pencil.values);
    pencil.spectrum = reference_alloc(n, sizeof *pencil.spectrum);
    pencil.l = reference_alloc(n * n, sizeof *pencil.l);
    pencil.q = reference_alloc(n * n, sizeof *pencil.q);
    for (size_t i = 0; i < pencil.elements; ++i) {
        put_element(pencil.a, i, variant.complex_values, matrix_canary);
        put_element(pencil.b, i, variant.complex_values, matrix_canary);
    }
    make_pencil(pencil.a, pencil.b, pencil.l, pencil.q, pencil.spectrum,
                n, pencil.ld, variant.complex_values, variant.clustered);
    memcpy(pencil.a_before, pencil.a, pencil.elements * pencil.element_size);
    memcpy(pencil.b_before, pencil.b, pencil.elements * pencil.element_size);
    return pencil;
}

static void destroy_case(eigen_case *pencil) {
    free(pencil->q);
    free(pencil->l);
    free(pencil->spectrum);
    free(pencil->values);
    free(pencil->vectors);
    free(pencil->b_before);
    free(pencil->a_before);
    free(pencil->b);
    free(pencil->a);
}

static bool is_matrix_canary(wide_complex z, bool complex_values) {
    return z.re == matrix_canary.re && z.im == (complex_values ? matrix_canary.im : 0);
}

static void reset_outputs(const eigen_case *pencil) {
    for (size_t i = 0; i < pencil->elements; ++i) {
        put_element(pencil->vectors, i, pencil->variant.complex_values, matrix_canary);
    }
    for (size_t i = 0; i < pencil->n + 2; ++i) pencil->values[i] = value_canary;
}

static void check_case(const eigen_case *pencil, eigen_metrics *maxima) {
    const size_t n = pencil->n;
    const size_t ld = pencil->ld;
    const bool complex_values = pencil->variant.complex_values;
    const size_t matrix_bytes = pencil->elements * pencil->element_size;
    REFERENCE_CHECK(memcmp(pencil->a, pencil->a_before, matrix_bytes) == 0);
    REFERENCE_CHECK(memcmp(pencil->b, pencil->b_before, matrix_bytes) == 0);
    REFERENCE_CHECK(pencil->values[n] == value_canary && pencil->values[n + 1] == value_canary);
    for (size_t col = 0; col < n; ++col) {
        for (size_t row = n; row < ld; ++row) {
            REFERENCE_CHECK(is_matrix_canary(get_element(pencil->vectors, row + col * ld, complex_values),
                                             complex_values));
        }
    }
    score(pencil->a_before, pencil->b_before, pencil->l, pencil->q, pencil->spectrum,
          pencil->values, pencil->vectors, n, ld, complex_values, pencil->variant.clustered, maxima);
}

typedef zynum_dense_generalized_eigen_report_v1 (*eigen_solve)(
    zynum_const_matrix_view_v1, zynum_const_matrix_view_v1, zynum_buffer_view_v1,
    zynum_matrix_view_v1, int64_t, zynum_workspace_v1);

static void expect_rejected_triangle(eigen_solve solve, zynum_const_matrix_view_v1 a,
                                     zynum_const_matrix_view_v1 b, zynum_buffer_view_v1 values,
                                     zynum_matrix_view_v1 vectors, zynum_workspace_v1 work,
                                     void *changed_matrix, size_t changed_index,
                                     bool complex_values) {
    const wide_complex original = get_element(changed_matrix, changed_index, complex_values);
    put_element(changed_matrix, changed_index, complex_values, add(original, (wide_complex){1, 0}));
    const zynum_dense_generalized_eigen_report_v1 result = solve(a, b, values, vectors, -1, work);
    REFERENCE_CHECK(result.status == ZYNUM_STATUS_NOT_SELF_ADJOINT);
    REFERENCE_CHECK(result.termination_reason == ZYNUM_DENSE_GENERALIZED_EIGEN_NONE);
    for (size_t col = 0; col < (size_t)values.elements; ++col) {
        REFERENCE_CHECK(((const double *)values.data)[col] == value_canary);
    }
    for (size_t index = 0; index < (size_t)vectors.storage.elements; ++index) {
        REFERENCE_CHECK(is_matrix_canary(get_element(vectors.storage.data, index, complex_values),
                                         complex_values));
    }
    put_element(changed_matrix, changed_index, complex_values, original);
}

#ifdef ZYNUM_REFERENCE_MEASURE
static void record_eigen_interval(unsigned attempt, uint64_t start, uint64_t end, size_t bytes) {
    if (attempt != 0) {
        REFERENCE_CHECK(end > start);
        reference_measure_sample(attempt - 1, end - start, 1, bytes);
    }
}
#endif

static void exercise_zynum(const eigen_case *pencil, eigen_metrics *maxima, unsigned samples) {
    const int64_t n = (int64_t)pencil->n;
    const int64_t ld = (int64_t)pencil->ld;
    const int64_t count = (int64_t)pencil->elements;
    const bool complex_values = pencil->variant.complex_values;
    const zynum_workspace_size_v1 size = complex_values
        ? zynum_dense_generalized_eigen_requirements_c128_v1(n)
        : zynum_dense_generalized_eigen_requirements_f64_v1(n);
    REFERENCE_CHECK(size.status == ZYNUM_STATUS_OK && size.workspace_bytes > 0);
    REFERENCE_CHECK((uint64_t)size.workspace_bytes <= SIZE_MAX - 2);
    const size_t bytes = (size_t)size.workspace_bytes;
    unsigned char *workspace = reference_alloc(bytes + 2, 1);
    workspace[0] = workspace[bytes + 1] = 0xa7;
    const zynum_workspace_v1 work = {workspace + 1, size.workspace_bytes};
    const zynum_const_matrix_view_v1 a = reference_const_matrix(pencil->a, count, n, n, ld);
    const zynum_const_matrix_view_v1 b = reference_const_matrix(pencil->b, count, n, n, ld);
    const zynum_matrix_view_v1 vectors = reference_matrix(pencil->vectors, count, n, n, ld);
    const zynum_buffer_view_v1 values = {pencil->values, n + 2};
    const eigen_solve solve = complex_values ? zynum_dense_generalized_eigen_c128_v1
                                             : zynum_dense_generalized_eigen_f64_v1;
    if (n == 16 && !pencil->variant.clustered) {
        reset_outputs(pencil);
        expect_rejected_triangle(solve, a, b, values, vectors, work, pencil->a, pencil->ld, complex_values);
        expect_rejected_triangle(solve, a, b, values, vectors, work, pencil->b, 1, complex_values);
    }

    /* The initial attempt is a scored warm-up and does not read the clock. */
    for (unsigned attempt = 0;; ++attempt) {
        reset_outputs(pencil);
#ifdef ZYNUM_REFERENCE_MEASURE
        const uint64_t start = attempt != 0 ? reference_measure_now() : 0;
#endif
        const zynum_dense_generalized_eigen_report_v1 result = solve(a, b, values, vectors, -1, work);
#ifdef ZYNUM_REFERENCE_MEASURE
        const uint64_t end = attempt != 0 ? reference_measure_now() : 0;
#endif
        if (result.status != ZYNUM_STATUS_OK) {
            fprintf(stderr, "Zynum n=%zu %s: status=%d reason=%u\n", pencil->n, pencil->variant.name,
                    (int)result.status, (unsigned)result.termination_reason);
        }
        REFERENCE_CHECK(result.status == ZYNUM_STATUS_OK);
        REFERENCE_CHECK(result.termination_reason == ZYNUM_DENSE_GENERALIZED_EIGEN_CONVERGED);
        REFERENCE_CHECK(result.failing_pivot == 0);
        REFERENCE_CHECK(workspace[0] == 0xa7 && workspace[bytes + 1] == 0xa7);
        check_case(pencil, maxima);
#ifdef ZYNUM_REFERENCE_MEASURE
        record_eigen_interval(attempt, start, end, bytes);
#endif
        if (attempt == samples) break;
    }
    free(workspace);
}

#ifdef ZYNUM_REFERENCE_OPENBLAS
typedef struct {
    void *a, *b;
    lapack_int n, ld;
} openblas_copies;

static void prepare_openblas(const eigen_case *pencil, openblas_copies copies) {
    const size_t count = pencil->elements;
    if (pencil->variant.complex_values) {
        const zynum_complex_f64_v1 *const a = pencil->a_before;
        const zynum_complex_f64_v1 *const b = pencil->b_before;
        lapack_complex_double *const copy_a = copies.a;
        lapack_complex_double *const copy_b = copies.b;
        for (size_t i = 0; i < count; ++i) {
            copy_a[i] = lapack_make_complex_double(a[i].re, a[i].im);
            copy_b[i] = lapack_make_complex_double(b[i].re, b[i].im);
        }
    } else {
        memcpy(copies.a, pencil->a_before, count * sizeof(double));
        memcpy(copies.b, pencil->b_before, count * sizeof(double));
    }
}

static wide_complex unpack_complex(lapack_complex_double z) {
    return (wide_complex){lapack_complex_double_real(z), lapack_complex_double_imag(z)};
}

static void finish_openblas(const eigen_case *pencil, openblas_copies copies) {
    const size_t ld = pencil->ld;
    const size_t n = pencil->n;
    if (pencil->variant.complex_values) {
        const lapack_complex_double *const a = copies.a;
        const lapack_complex_double *const b = copies.b;
        for (size_t col = 0; col < n; ++col) {
            for (size_t row = 0; row < n; ++row) {
                const size_t i = row + col * ld;
                put_element(pencil->vectors, i, true, unpack_complex(a[i]));
            }
            for (size_t row = n; row < ld; ++row) {
                const size_t i = row + col * ld;
                REFERENCE_CHECK(is_matrix_canary(unpack_complex(a[i]), true));
                REFERENCE_CHECK(is_matrix_canary(unpack_complex(b[i]), true));
            }
        }
    } else {
        const double *const a = copies.a;
        const double *const b = copies.b;
        double *const vectors = pencil->vectors;
        for (size_t col = 0; col < n; ++col) {
            memcpy(vectors + col * ld, a + col * ld, n * sizeof *vectors);
            for (size_t row = n; row < ld; ++row) {
                const size_t i = row + col * ld;
                REFERENCE_CHECK(a[i] == (double)matrix_canary.re && b[i] == (double)matrix_canary.re);
            }
        }
    }
}

static void require_openblas_peer(void) {
    const char *const config = openblas_get_config();
    REFERENCE_CHECK(config != NULL && strstr(config, "USE64BITINT") == NULL);
    openblas_set_num_threads(1);
    REFERENCE_CHECK(openblas_get_num_threads() == 1);
}

static void check_openblas_status(const eigen_case *pencil, lapack_int info) {
    if (info != 0) {
        fprintf(stderr, "OpenBLAS n=%zu %s: info=%d\n", pencil->n, pencil->variant.name, (int)info);
    }
    REFERENCE_CHECK(info == 0);
}

#ifdef ZYNUM_REFERENCE_MEASURE
typedef struct {
    void *work;
    double *rwork;
    lapack_int *iwork;
    lapack_int lwork, lrwork, liwork;
    size_t bytes;
} openblas_workspace;

static lapack_int openblas_work_call(const eigen_case *pencil, openblas_copies copies,
                                     const openblas_workspace *work) {
    const lapack_int n = copies.n;
    const lapack_int ld = copies.ld;
    if (pencil->variant.complex_values) {
        return LAPACKE_zhegvd_work(LAPACK_COL_MAJOR, 1, 'V', 'L', n, copies.a, ld, copies.b, ld,
                                  pencil->values, work->work, work->lwork, work->rwork, work->lrwork,
                                  work->iwork, work->liwork);
    }
    return LAPACKE_dsygvd_work(LAPACK_COL_MAJOR, 1, 'V', 'L', n, copies.a, ld, copies.b, ld,
                              pencil->values, work->work, work->lwork, work->iwork, work->liwork);
}

static lapack_int workspace_count(double value) {
    REFERENCE_CHECK(isfinite(value) && value >= 1 && value <= INT32_MAX && trunc(value) == value);
    return (lapack_int)value;
}

static openblas_workspace query_openblas_workspace(const eigen_case *pencil, openblas_copies copies) {
    lapack_complex_double complex_query;
    double real_query, rwork_query;
    lapack_int iwork_query;
    const bool complex_values = pencil->variant.complex_values;
    const openblas_workspace query = {
        .work = complex_values ? (void *)&complex_query : (void *)&real_query,
        .rwork = &rwork_query,
        .iwork = &iwork_query,
        .lwork = -1, .lrwork = -1, .liwork = -1,
    };
    prepare_openblas(pencil, copies);
    check_openblas_status(pencil, openblas_work_call(pencil, copies, &query));
    REFERENCE_CHECK(iwork_query > 0);
    openblas_workspace result = {
        .lwork = workspace_count(complex_values ? lapack_complex_double_real(complex_query) : real_query),
        .lrwork = complex_values ? workspace_count(rwork_query) : 0,
        .liwork = iwork_query,
    };
    const size_t width = complex_values ? sizeof(lapack_complex_double) : sizeof(double);
    const uint64_t bytes = (uint64_t)result.lwork * width + (uint64_t)result.lrwork * sizeof(double) +
                           (uint64_t)result.liwork * sizeof(lapack_int);
    REFERENCE_CHECK(bytes <= SIZE_MAX);
    result.bytes = (size_t)bytes;
    result.work = reference_alloc((size_t)result.lwork + 1, width);
    if (complex_values) {
        ((lapack_complex_double *)result.work)[result.lwork] =
            lapack_make_complex_double((double)matrix_canary.re, (double)matrix_canary.im);
        result.rwork = reference_alloc((size_t)result.lrwork + 1, sizeof *result.rwork);
        result.rwork[result.lrwork] = value_canary;
    } else {
        ((double *)result.work)[result.lwork] = value_canary;
    }
    result.iwork = reference_alloc((size_t)result.liwork + 1, sizeof *result.iwork);
    result.iwork[result.liwork] = -91;
    return result;
}

static void check_openblas_workspace(const eigen_case *pencil, const openblas_workspace *work) {
    if (pencil->variant.complex_values) {
        const wide_complex guard = unpack_complex(((const lapack_complex_double *)work->work)[work->lwork]);
        REFERENCE_CHECK(is_matrix_canary(guard, true) && work->rwork[work->lrwork] == value_canary);
    } else {
        REFERENCE_CHECK(((const double *)work->work)[work->lwork] == value_canary);
    }
    REFERENCE_CHECK(work->iwork[work->liwork] == -91);
}
#endif

static lapack_int openblas_call(const eigen_case *pencil, openblas_copies copies) {
    const lapack_int n = copies.n;
    const lapack_int ld = copies.ld;
    if (pencil->variant.complex_values) {
        return LAPACKE_zhegvd(LAPACK_COL_MAJOR, 1, 'V', 'L', n, copies.a, ld, copies.b, ld,
                             pencil->values);
    }
    return LAPACKE_dsygvd(LAPACK_COL_MAJOR, 1, 'V', 'L', n, copies.a, ld, copies.b, ld,
                         pencil->values);
}

static void exercise_openblas(const eigen_case *pencil, eigen_metrics *maxima,
                              bool explicit_workspace, unsigned samples) {
    const size_t width = pencil->variant.complex_values ? sizeof(lapack_complex_double) : sizeof(double);
    const openblas_copies copies = {
        .a = reference_alloc(pencil->elements, width),
        .b = reference_alloc(pencil->elements, width),
        .n = (lapack_int)pencil->n,
        .ld = (lapack_int)pencil->ld,
    };
#ifdef ZYNUM_REFERENCE_MEASURE
    openblas_workspace work = {0};
    if (explicit_workspace) work = query_openblas_workspace(pencil, copies);
#else
    REFERENCE_CHECK(!explicit_workspace && samples == 0);
#endif
    for (unsigned attempt = 0;; ++attempt) {
        reset_outputs(pencil);
        prepare_openblas(pencil, copies);
#ifdef ZYNUM_REFERENCE_MEASURE
        const uint64_t start = attempt != 0 ? reference_measure_now() : 0;
        const lapack_int info = explicit_workspace ? openblas_work_call(pencil, copies, &work)
                                                   : openblas_call(pencil, copies);
        const uint64_t end = attempt != 0 ? reference_measure_now() : 0;
#else
        const lapack_int info = openblas_call(pencil, copies);
#endif
        check_openblas_status(pencil, info);
        finish_openblas(pencil, copies);
        check_case(pencil, maxima);
#ifdef ZYNUM_REFERENCE_MEASURE
        if (explicit_workspace) check_openblas_workspace(pencil, &work);
        record_eigen_interval(attempt, start, end, work.bytes);
#endif
        if (attempt == samples) break;
    }
#ifdef ZYNUM_REFERENCE_MEASURE
    free(work.iwork);
    free(work.rwork);
    free(work.work);
#endif
    free(copies.b);
    free(copies.a);
}
#endif

static void print_metrics(const char *backend, size_t count, const eigen_metrics *metrics) {
    printf("Generalized eigen %s: %zu pencils passed, max eigenvalue error %.3e, residual %.3e, "
           "metric orthogonality %.3e, subspace leakage %.3e\n",
           backend, count, (double)metrics->eigenvalue_error, (double)metrics->residual,
           (double)metrics->orthogonality, (double)metrics->leakage);
}

void verify_eigen(void) {
    eigen_metrics zynum = {0};
#ifdef ZYNUM_REFERENCE_OPENBLAS
    eigen_metrics openblas = {0};
    require_openblas_peer();
#endif
    const size_t order_count = sizeof eigen_orders / sizeof eigen_orders[0];
    const size_t variant_count = sizeof eigen_variants / sizeof eigen_variants[0];
    for (size_t i = 0; i < order_count; ++i) {
        for (size_t j = 0; j < variant_count; ++j) {
            eigen_case pencil = create_case(eigen_orders[i], eigen_variants[j]);
            exercise_zynum(&pencil, &zynum, 0);
#ifdef ZYNUM_REFERENCE_OPENBLAS
            exercise_openblas(&pencil, &openblas, false, 0);
#endif
            destroy_case(&pencil);
        }
    }
    print_metrics("Zynum", order_count * variant_count, &zynum);
#ifdef ZYNUM_REFERENCE_OPENBLAS
    print_metrics("OpenBLAS peer (LP64, one thread)", order_count * variant_count, &openblas);
#endif
}

#ifdef ZYNUM_REFERENCE_MEASURE
void measure_eigen(const reference_measurement *run) {
    const size_t order_count = sizeof eigen_orders / sizeof eigen_orders[0];
    const size_t variant_count = sizeof eigen_variants / sizeof eigen_variants[0];
    REFERENCE_CHECK(run->case_index < order_count * variant_count);
    const size_t n = eigen_orders[run->case_index / variant_count];
    const eigen_variant variant = eigen_variants[run->case_index % variant_count];
    eigen_case pencil = create_case(n, variant);
    eigen_metrics maxima = {0};
    reference_measure_case(run, "eigen", variant.name, (int64_t)n, (int64_t)n, 0);
    switch (run->backend) {
        case REFERENCE_ZYNUM:
            exercise_zynum(&pencil, &maxima, run->samples);
            break;
#ifdef ZYNUM_REFERENCE_OPENBLAS
        case REFERENCE_OPENBLAS:
            require_openblas_peer();
            exercise_openblas(&pencil, &maxima, true, run->samples);
            break;
#endif
        default:
            REFERENCE_CHECK(false);
    }
    destroy_case(&pencil);
}
#endif
