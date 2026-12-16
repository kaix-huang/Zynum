// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

#include "suite.h"

#ifdef ZYNUM_REFERENCE_MEASURE
#include "measure.h"
#endif

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef ZYNUM_REFERENCE_OPENBLAS
#include <cblas.h>
_Static_assert(sizeof(blasint) == 4, "the OpenBLAS peer requires LP64");
#endif

_Static_assert(FLT_RADIX == 2 && DBL_MANT_DIG == 53, "the fixtures require binary64");

enum family { f64_nn, f64_tn, f64_nt, c128_tn, c128_nc };
enum { guard_lanes = 8, workspace_guard = 64, workspace_bytes = 8 * 1024 * 1024 };
static const double pad = -0x1.27p36;
static const unsigned char workspace_canary = 0x5a;

struct problem {
    enum family family;
    int m, n, k;
    bool cancellation;
};

struct codes {
    int64_t re, im;
};

struct panel {
    double *allocation;
    double *data;
    size_t cells, lanes;
    int rows, columns, ld;
};

struct fixture {
    const struct problem *problem;
    struct panel a, b, c;
    double *a_snapshot, *b_snapshot;
    unsigned char *work;
};

typedef zynum_status_v1 (*gemm_call)(const struct fixture *, zynum_complex_f64_v1, zynum_complex_f64_v1);

static const struct problem cases[] = {
    {f64_nn, 16, 16, 16, false},     {f64_tn, 33, 33, 33, false},
    {f64_nt, 64, 64, 64, false},     {c128_tn, 33, 33, 33, false},
    {c128_nc, 64, 64, 64, false},    {f64_nn, 4096, 5, 17, false},
    {f64_tn, 9, 7, 4096, false},    {f64_nt, 5, 7, 65536, false},
    {c128_tn, 5, 7, 4096, false},   {c128_nc, 3, 4, 65536, false},
    {f64_nn, 3, 5, 16, true},       {c128_nc, 3, 5, 16, true},
};

static unsigned char *workspace_create(void) {
    const size_t bytes = workspace_bytes + 2 * workspace_guard + 1;
    unsigned char *const work = reference_alloc(bytes, sizeof *work);
    memset(work, workspace_canary, bytes);
    return work;
}

static struct panel panel_create(int rows, int columns, int padding, size_t lanes) {
    const int ld = rows + padding;
    const size_t cells = (size_t)ld * (size_t)columns;
    const size_t length = cells * lanes + 2 * guard_lanes;
    double *const memory = reference_alloc(length, sizeof *memory);
    for (size_t lane = 0; lane < length; ++lane) memory[lane] = pad;
    return (struct panel){memory, memory + guard_lanes, cells, lanes, rows, columns, ld};
}

static size_t panel_index(const struct panel *panel, int row, int column) {
    return ((size_t)column * (size_t)panel->ld + (size_t)row) * panel->lanes;
}

static void panel_set(const struct panel *panel, int row, int column, struct codes code) {
    const size_t index = panel_index(panel, row, column);
    panel->data[index] = (double)code.re * 0x1p-15;
    if (panel->lanes == 2) panel->data[index + 1] = (double)code.im * 0x1p-15;
}

static void panel_check(const struct panel *panel) {
    const size_t active_end = panel->cells * panel->lanes;
    for (size_t i = 0; i < guard_lanes; ++i) {
        REFERENCE_CHECK(panel->allocation[i] == pad);
        REFERENCE_CHECK(panel->data[active_end + i] == pad);
    }
    for (int column = 0; column < panel->columns; ++column)
        for (int row = panel->rows; row < panel->ld; ++row)
            for (size_t lane = 0; lane < panel->lanes; ++lane)
                REFERENCE_CHECK(panel->data[panel_index(panel, row, column) + lane] == pad);
}

static int64_t component(int row, int column, uint32_t seed) {
    uint32_t bits = seed ^ ((uint32_t)row * UINT32_C(0x9e3779b9)) ^ ((uint32_t)column * UINT32_C(0x85ebca6b));
    bits ^= bits >> 16;
    bits *= UINT32_C(0x7feb352d);
    bits ^= bits >> 15;
    return (int64_t)(bits >> 16) - INT64_C(32768);
}

static struct codes element(int row, int column, uint32_t seed, bool complex_values) {
    return (struct codes){component(row, column, seed),
                          complex_values ? component(row, column, seed ^ UINT32_C(0x3fec4ed9)) : 0};
}

static struct codes lhs_code(const struct problem *problem, int row, int term) {
    return element(row, problem->cancellation ? term / 2 : term, UINT32_C(21), problem->family >= c128_tn);
}

static struct codes rhs_code(const struct problem *problem, int term, int column) {
    struct codes value = element(problem->cancellation ? term / 2 : term, column, UINT32_C(43),
                                 problem->family >= c128_tn);
    if (problem->cancellation && (term % 2 != 0)) {
        value.re = -value.re;
        value.im = -value.im;
    }
    return value;
}

static struct codes initial_code(const struct problem *problem, int row, int column) {
    return element(row, column, UINT32_C(99), problem->family >= c128_tn);
}

static void output_initialize(const struct problem *problem, const struct panel *c, bool mixed) {
    for (int j = 0; j < problem->n; ++j) {
        for (int i = 0; i < problem->m; ++i) {
            if (mixed) {
                panel_set(c, i, j, initial_code(problem, i, j));
            } else {
                const size_t index = panel_index(c, i, j);
                for (size_t lane = 0; lane < c->lanes; ++lane) c->data[index + lane] = NAN;
            }
        }
    }
}

static struct codes multiply(struct codes a, struct codes b) {
    return (struct codes){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

static int64_t magnitude(struct codes z) {
    return (z.re < 0 ? -z.re : z.re) + (z.im < 0 ? -z.im : z.im);
}

static zynum_status_v1 invoke_zynum(const struct fixture *fixture, zynum_complex_f64_v1 alpha,
                                    zynum_complex_f64_v1 beta) {
    const struct panel *a = &fixture->a;
    const struct panel *b = &fixture->b;
    const struct panel *c = &fixture->c;
    const zynum_const_matrix_view_v1 left =
        reference_const_matrix(a->data, (int64_t)a->cells, a->rows, a->columns, a->ld);
    const zynum_const_matrix_view_v1 right =
        reference_const_matrix(b->data, (int64_t)b->cells, b->rows, b->columns, b->ld);
    const zynum_matrix_view_v1 result =
        reference_matrix(c->data, (int64_t)c->cells, c->rows, c->columns, c->ld);
    const zynum_workspace_v1 workspace = {fixture->work + workspace_guard + 1, workspace_bytes};
    switch (fixture->problem->family) {
    case f64_nn: return zynum_dense_gemm_f64_nn_v1(left, right, result, alpha.re, beta.re, workspace);
    case f64_tn: return zynum_dense_gemm_f64_tn_v1(left, right, result, alpha.re, beta.re, workspace);
    case f64_nt: return zynum_dense_gemm_f64_nt_v1(left, right, result, alpha.re, beta.re, workspace);
    case c128_tn: return zynum_dense_gemm_c128_tn_v1(left, right, result, alpha, beta, workspace);
    case c128_nc: return zynum_dense_gemm_c128_nc_v1(left, right, result, alpha, beta, workspace);
    }
    return ZYNUM_STATUS_INTERNAL_ERROR;
}

/* Inputs are integers times 2^-15 and coefficients are integer quarters.
 * With k <= 65536 the exact output numerators and the component scales
 * fit below 2^52. Integer accumulation and conversion are exact in binary64,
 * including for the deliberately cancelling inputs. */
static void check_oracle(const struct problem *problem, const struct panel *c,
                         struct codes alpha, struct codes beta) {
    double error2 = 0;
    double reference2 = 0;
    double scale2 = 0;
    for (int j = 0; j < problem->n; ++j) {
        for (int i = 0; i < problem->m; ++i) {
            struct codes dot = {0, 0};
            int64_t dot_scale = 0;
            for (int p = 0; p < problem->k; ++p) {
                const struct codes left = lhs_code(problem, i, p);
                struct codes right = rhs_code(problem, p, j);
                if (problem->family == c128_nc) right.im = -right.im;
                const struct codes term = multiply(left, right);
                dot.re += term.re;
                dot.im += term.im;
                dot_scale += magnitude(left) * magnitude(right);
            }
            const struct codes scaled_dot = multiply(alpha, dot);
            const struct codes c_old = initial_code(problem, i, j);
            const struct codes scaled_old = multiply(beta, c_old);
            const double expected_re = (double)(scaled_dot.re + scaled_old.re * INT64_C(32768)) * 0x1p-32;
            const double expected_im = (double)(scaled_dot.im + scaled_old.im * INT64_C(32768)) * 0x1p-32;
            const double scale = (double)(magnitude(alpha) * dot_scale +
                                 magnitude(beta) * magnitude(c_old) * INT64_C(32768)) * 0x1p-32;
            const size_t index = panel_index(c, i, j);
            const double actual_re = c->data[index];
            const double actual_im = c->lanes == 2 ? c->data[index + 1] : 0;
            REFERENCE_CHECK(isfinite(actual_re) && isfinite(actual_im));
            const double real_error = actual_re - expected_re;
            const double imag_error = actual_im - expected_im;
            REFERENCE_CHECK(fabs(real_error) + fabs(imag_error) <= 1e-12 * scale);
            error2 += real_error * real_error + imag_error * imag_error;
            reference2 += expected_re * expected_re + expected_im * expected_im;
            scale2 += scale * scale;
        }
    }
    REFERENCE_CHECK(error2 <= 1e-20 * (reference2 == 0 ? scale2 : reference2));
}

static void check_workspace(const unsigned char *allocation) {
    for (size_t i = 0; i < workspace_guard; ++i) {
        REFERENCE_CHECK(allocation[i] == workspace_canary);
        REFERENCE_CHECK(allocation[workspace_guard + 1 + workspace_bytes + i] == workspace_canary);
    }
    REFERENCE_CHECK(allocation[workspace_guard] == workspace_canary);
}

#ifdef ZYNUM_REFERENCE_OPENBLAS
static const char *configure_openblas(void) {
    const char *config = openblas_get_config();
    REFERENCE_CHECK(config != NULL && strstr(config, "USE64BITINT") == NULL);
    openblas_set_num_threads(1);
    REFERENCE_CHECK(openblas_get_num_threads() == 1);
    return config;
}

static zynum_status_v1 invoke_peer(const struct fixture *fixture, zynum_complex_f64_v1 alpha,
                                  zynum_complex_f64_v1 beta) {
    const struct problem *problem = fixture->problem;
    const struct panel *a = &fixture->a;
    const struct panel *b = &fixture->b;
    const struct panel *c = &fixture->c;
    const enum CBLAS_TRANSPOSE left =
        problem->family == f64_tn || problem->family == c128_tn ? CblasTrans : CblasNoTrans;
    const enum CBLAS_TRANSPOSE right =
        problem->family == c128_nc ? CblasConjTrans : (problem->family == f64_nt ? CblasTrans : CblasNoTrans);
    if (c->lanes == 2) {
        cblas_zgemm(CblasColMajor, left, right, problem->m, problem->n, problem->k,
                    &alpha, a->data, a->ld, b->data, b->ld, &beta, c->data, c->ld);
    } else {
        cblas_dgemm(CblasColMajor, left, right, problem->m, problem->n, problem->k,
                    alpha.re, a->data, a->ld, b->data, b->ld, beta.re, c->data, c->ld);
    }
    return ZYNUM_STATUS_OK;
}
#endif

static struct fixture fixture_create(const struct problem *problem, unsigned char *work) {
    REFERENCE_CHECK(problem->k <= 65536);
    const bool transposed_a = problem->family == f64_tn || problem->family == c128_tn;
    const bool transposed_b = problem->family == f64_nt || problem->family == c128_nc;
    const size_t lanes = problem->family >= c128_tn ? 2 : 1;
    const struct panel a = panel_create(transposed_a ? problem->k : problem->m,
                                        transposed_a ? problem->m : problem->k, 1, lanes);
    const struct panel b = panel_create(transposed_b ? problem->n : problem->k,
                                        transposed_b ? problem->k : problem->n, 2, lanes);
    const struct panel c = panel_create(problem->m, problem->n, 3, lanes);
    for (int p = 0; p < problem->k; ++p) {
        for (int i = 0; i < problem->m; ++i)
            panel_set(&a, transposed_a ? p : i, transposed_a ? i : p, lhs_code(problem, i, p));
        for (int j = 0; j < problem->n; ++j)
            panel_set(&b, transposed_b ? j : p, transposed_b ? p : j, rhs_code(problem, p, j));
    }
    const size_t a_size = a.cells * a.lanes;
    const size_t b_size = b.cells * b.lanes;
    double *const a_snapshot = reference_alloc(a_size, sizeof *a_snapshot);
    double *const b_snapshot = reference_alloc(b_size, sizeof *b_snapshot);
    memcpy(a_snapshot, a.data, a_size * sizeof *a_snapshot);
    memcpy(b_snapshot, b.data, b_size * sizeof *b_snapshot);
    return (struct fixture){problem, a, b, c, a_snapshot, b_snapshot, work};
}

static void fixture_destroy(const struct fixture *fixture) {
    free(fixture->b_snapshot);
    free(fixture->a_snapshot);
    free(fixture->c.allocation);
    free(fixture->b.allocation);
    free(fixture->a.allocation);
}

static void check_result(const struct fixture *fixture, gemm_call call, struct codes alpha, struct codes beta) {
    const struct panel *a = &fixture->a;
    const struct panel *b = &fixture->b;
    check_oracle(fixture->problem, &fixture->c, alpha, beta);
    panel_check(&fixture->c);
    panel_check(a);
    panel_check(b);
    REFERENCE_CHECK(memcmp(fixture->a_snapshot, a->data, a->cells * a->lanes * sizeof *a->data) == 0);
    REFERENCE_CHECK(memcmp(fixture->b_snapshot, b->data, b->cells * b->lanes * sizeof *b->data) == 0);
#ifdef ZYNUM_REFERENCE_OPENBLAS
    if (call == invoke_peer) {
        REFERENCE_CHECK(openblas_get_num_threads() == 1);
        return;
    }
#else
    (void)call;
#endif
    check_workspace(fixture->work);
}

static void audit_call(const struct fixture *fixture, gemm_call call, bool mixed) {
    const bool complex_values = fixture->c.lanes == 2;
    const struct codes a_code = {mixed ? 3 : 4, mixed && complex_values ? -1 : 0};
    const struct codes b_code = {mixed ? (complex_values ? 2 : -1) : 0, mixed && complex_values ? 1 : 0};
    const zynum_complex_f64_v1 alpha = {(double)a_code.re * 0.25, (double)a_code.im * 0.25};
    const zynum_complex_f64_v1 beta = {(double)b_code.re * 0.25, (double)b_code.im * 0.25};
    output_initialize(fixture->problem, &fixture->c, mixed);
    REFERENCE_CHECK(call(fixture, alpha, beta) == ZYNUM_STATUS_OK);
    check_result(fixture, call, a_code, b_code);
}

void verify_dense(void) {
    const size_t count = sizeof cases / sizeof cases[0];
    unsigned char *const work = workspace_create();
#ifdef ZYNUM_REFERENCE_OPENBLAS
    const char *config = configure_openblas();
#endif
    for (size_t i = 0; i < count; ++i) {
        const struct fixture fixture = fixture_create(&cases[i], work);
        for (int mixed = 0; mixed <= 1; ++mixed) {
            audit_call(&fixture, invoke_zynum, mixed != 0);
#ifdef ZYNUM_REFERENCE_OPENBLAS
            audit_call(&fixture, invoke_peer, mixed != 0);
#endif
        }
        fixture_destroy(&fixture);
    }
    free(work);
    printf("Dense reference: %zu cases, two coefficient sets, passed\n", count);
#ifdef ZYNUM_REFERENCE_OPENBLAS
    printf("Dense OpenBLAS peer: %zu cases, two coefficient sets, one thread, passed (%s)\n", count, config);
#endif
}

#ifdef ZYNUM_REFERENCE_MEASURE
static uint64_t measure_batch(const struct fixture *fixture, gemm_call call, size_t calls) {
    const zynum_complex_f64_v1 alpha = {1, 0};
    const zynum_complex_f64_v1 beta = {0, 0};
    zynum_status_v1 status = ZYNUM_STATUS_OK;
    const uint64_t begin = reference_measure_now();
    for (size_t i = 0; i < calls; ++i) {
        status |= call(fixture, alpha, beta);
    }
    const uint64_t end = reference_measure_now();
    REFERENCE_CHECK(status == ZYNUM_STATUS_OK && end >= begin);
    check_result(fixture, call, (struct codes){4, 0}, (struct codes){0, 0});
    return end - begin;
}

void measure_dense(const reference_measurement *run) {
    static const char *const variants[] = {"f64_nn", "f64_tn", "f64_nt", "c128_tn", "c128_nc"};
    const size_t count = sizeof cases / sizeof cases[0];
    REFERENCE_CHECK(run != NULL && run->case_index < count);
    REFERENCE_CHECK(run->backend == REFERENCE_ZYNUM || run->backend == REFERENCE_OPENBLAS);
    const struct problem *problem = &cases[run->case_index];
    gemm_call call = invoke_zynum;
    size_t caller_bytes = workspace_bytes;
    if (run->backend == REFERENCE_OPENBLAS) {
#ifdef ZYNUM_REFERENCE_OPENBLAS
        REFERENCE_CHECK(openblas_get_num_threads() == 1);
        call = invoke_peer;
        caller_bytes = 0;
#else
        REFERENCE_CHECK(run->backend == REFERENCE_ZYNUM);
#endif
    }
    unsigned char *const work = caller_bytes == 0 ? NULL : workspace_create();
    const struct fixture fixture = fixture_create(problem, work);
    audit_call(&fixture, call, true);
    /* The unit preflight also warms the fixed buffers for the recorded calls. */
    audit_call(&fixture, call, false);

    const char *variant = variants[problem->family];
    if (problem->cancellation)
        variant = problem->family == f64_nn ? "f64_nn_cancellation" : "c128_nc_cancellation";
    reference_measure_case(run, "gemm", variant, problem->m, problem->n, problem->k);
    if (run->samples != 0) {
        const size_t max_calls = 65536;
        const uint64_t target_terms = UINT64_C(1048576);
        REFERENCE_CHECK(problem->m > 0 && problem->n > 0 && problem->k > 0);
        /* Divide one dimension at a time to avoid overflowing their product. */
        const uint64_t required_calls = 1 + (target_terms - 1) /
            (uint64_t)problem->m / (uint64_t)problem->n / (uint64_t)problem->k;
        const size_t calls = required_calls < max_calls ? (size_t)required_calls : max_calls;
        for (unsigned sample = 0; sample < run->samples; ++sample) {
            const uint64_t elapsed = measure_batch(&fixture, call, calls);
            REFERENCE_CHECK(elapsed > 0);
            reference_measure_sample(sample, elapsed, calls, caller_bytes);
        }
    }
    fixture_destroy(&fixture);
    free(work);
}
#endif
