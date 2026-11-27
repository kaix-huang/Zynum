/* SPDX-License-Identifier: LGPL-3.0-or-later */

static void c128_tn_death_cases(void) {
    death_operation = DEATH_C128_TN;
    for (uint32_t limit = 1; limit <= 2; ++limit) {
        expect_tn_death(DEATH_MALFORMED, 1, 0, limit);
        expect_tn_death(DEATH_NONQUIESCENT, 1, 0, limit);
        for (unsigned site = 1; site <= 2; ++site)
            expect_tn_death(DEATH_RELEASE, 0, site, limit);
    }
    death_operation = DEATH_TN;
    printf("native complex128 TN fail-stop cases passed: 8 real-Runtime child processes\n");
}

static void test_c128_tn(void *context) {
    const uint64_t m = 2, n = 3, k = 4, lda = 5, ldb = 6, ldc = 4;
    const uint64_t a_len = 9, b_len = 16, c_len = 10;
    double a[24], b[36], output[24], expected[24];
    for (size_t i = 0; i < 24; ++i) a[i] = (double)(i % 7) - 2;
    for (size_t i = 0; i < 36; ++i) b[i] = (double)(i % 5) - 1;
    for (size_t i = 0; i < 24; i += 2) {
        output[i] = expected[i] = 7;
        output[i + 1] = expected[i + 1] = -3;
    }

    /* Reference indexes stored A(q,i) and B(q,j) independently.
       Nonzero imaginary components distinguish transpose from adjoint. */
    for (uint64_t j = 0; j < n; ++j) {
        for (uint64_t i = 0; i < m; ++i) {
            double sr = 0, si = 0;
            for (uint64_t q = 0; q < k; ++q) {
                const double ar = a[2 * (i * lda + q)], ai = a[2 * (i * lda + q) + 1];
                const double br = b[2 * (j * ldb + q)], bi = b[2 * (j * ldb + q) + 1];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            const uint64_t offset = 2 * (j * ldc + i);
            expected[offset] = 1.25 * sr + 0.75 * si - 2.75;
            expected[offset + 1] = 1.25 * si - 0.75 * sr + 3.25;
        }
    }
    zynum_native_report_v1 report;
    const unsigned before = atomic_load(&bulk_calls);
#define C128_TN_CALL(aa, alen, astride, bb, blen, bstride, cc, clen, cstride, rr) \
    zynum_native_gemm_c128_tn_v1(context, m, n, k, 1.25, -0.75, aa, alen, astride, \
                               bb, blen, bstride, -0.5, 0.25, cc, clen, cstride, rr)
    assert(C128_TN_CALL(a, a_len, lda, b, b_len, ldb, output, c_len, ldc, &report) == ZYNUM_NATIVE_OK);
    equals(output, expected, 24);
    assert(report.abi_version == 1 && report.struct_size == sizeof report);
    assert(report.output_state == ZYNUM_NATIVE_OUTPUT_COMPLETE);
    assert(report.submission_state == ZYNUM_NATIVE_SUBMISSION_QUIESCENT);
    assert(report.callbacks_started == report.callbacks_completed && report.callbacks_completed == 2);
    const unsigned submitted = atomic_load(&bulk_calls);
    assert(submitted == before + 1);

    double saved_a[24], saved_b[36];
    memcpy(saved_a, a, sizeof a);
    memcpy(saved_b, b, sizeof b);
#define C128_TN_REJECT(code, call) do { \
    memset(&report, 0xa5, sizeof report); \
    const zynum_native_report_v1 saved_report = report; \
    assert((call) == (code)); \
    assert(memcmp(&report, &saved_report, sizeof report) == 0); \
} while (0)
    C128_TN_REJECT(ZYNUM_NATIVE_VIEW_INVALID, C128_TN_CALL(a, a_len - 1, lda, b, b_len, ldb, output, c_len, ldc, &report));
    C128_TN_REJECT(ZYNUM_NATIVE_VIEW_INVALID, C128_TN_CALL(a, a_len, lda, b, b_len - 1, ldb, output, c_len, ldc, &report));
    C128_TN_REJECT(ZYNUM_NATIVE_VIEW_INVALID, C128_TN_CALL(a, a_len, lda, b, b_len, ldb, output, c_len - 1, ldc, &report));
    C128_TN_REJECT(ZYNUM_NATIVE_VIEW_INVALID, C128_TN_CALL(a, a_len, k - 1, b, b_len, ldb, output, c_len, ldc, &report));
    C128_TN_REJECT(ZYNUM_NATIVE_VIEW_INVALID, C128_TN_CALL(NULL, a_len, lda, b, b_len, ldb, output, c_len, ldc, &report));
    C128_TN_REJECT(ZYNUM_NATIVE_VIEW_INVALID, C128_TN_CALL((const double *)((uintptr_t)a + 1), a_len, lda, b, b_len, ldb, output, c_len, ldc, &report));
    C128_TN_REJECT(ZYNUM_NATIVE_VIEW_INVALID, C128_TN_CALL(a, a_len, lda, b, b_len, ldb, b, c_len, ldc, &report));
    C128_TN_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT, C128_TN_CALL(a, UINT64_MAX, lda, b, b_len, ldb, output, c_len, ldc, &report));
    C128_TN_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT, C128_TN_CALL(a, a_len, lda, b, b_len, ldb, output, c_len, ldc, (zynum_native_report_v1 *)(output + 4)));
    C128_TN_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT, C128_TN_CALL((const double *)context, a_len, lda, b, b_len, ldb, output, c_len, ldc, &report));
    C128_TN_REJECT(ZYNUM_NATIVE_INVALID_ARGUMENT,
        zynum_native_gemm_c128_tn_v1(context, m, n, k, 1, NAN, a, a_len, lda, b, b_len, ldb, 0, 0, output, c_len, ldc, &report));
    C128_TN_REJECT(ZYNUM_NATIVE_OVERFLOW,
        zynum_native_gemm_c128_tn_v1(context, m, n, UINT64_MAX, 1, 0, a, a_len, lda, b, b_len, ldb, 0, 0, output, c_len, ldc, &report));
    /* The active 1x1 outputs overlap only A's declared tail. */
    C128_TN_REJECT(ZYNUM_NATIVE_VIEW_INVALID,
        zynum_native_gemm_c128_tn_v1(context, 1, 1, 1, 1, 0, a, 12, 1, b, 1, 1, 0, 0, a + 18, 1, 1, &report));
    assert(memcmp(a, saved_a, sizeof a) == 0 && memcmp(b, saved_b, sizeof b) == 0);
    equals(output, expected, 24);
    assert(atomic_load(&bulk_calls) == submitted);
#undef C128_TN_CALL
#undef C128_TN_REJECT

    const double shared[2] = {2, 3};
    output[0] = output[1] = NAN;
    assert(zynum_native_gemm_c128_tn_v1(context, 1, 1, 1, 1, 0, shared, 1, 1, shared, 1, 1, 0, 0, output, 1, 1, &report) == ZYNUM_NATIVE_OK);
    assert(output[0] == -5 && output[1] == 12);
    for (size_t i = 0; i < 24; ++i) a[i] = output[i] = NAN;
    for (size_t i = 0; i < 36; ++i) b[i] = NAN;
    assert(zynum_native_gemm_c128_tn_v1(context, m, n, k, 0, 0, a, a_len, lda, b, b_len, ldb, 0, 0, output, c_len, ldc, &report) == ZYNUM_NATIVE_OK);
    for (uint64_t j = 0; j < n; ++j) {
        for (uint64_t i = 0; i < m; ++i) {
            assert(output[2 * (j * ldc + i)] == 0 && output[2 * (j * ldc + i) + 1] == 0);
        }
        assert(isnan(output[2 * (j * ldc + m)]));
    }
    output[0] = 2;
    output[1] = -3;
    assert(zynum_native_gemm_c128_tn_v1(context, 1, 1, 0, 1, 2, NULL, 0, 0, NULL, 0, 0, 2, -1, output, 1, 1, &report) == ZYNUM_NATIVE_OK);
    assert(output[0] == 1 && output[1] == -8);
    assert(zynum_native_gemm_c128_tn_v1(context, 0, n, 0, 1, 0, NULL, 0, 0, NULL, 0, 0, 0, 0, NULL, 0, 0, &report) == ZYNUM_NATIVE_OK);
    assert(report.output_state == ZYNUM_NATIVE_OUTPUT_UNCHANGED);
    assert(report.submission_state == ZYNUM_NATIVE_SUBMISSION_NOT_SUBMITTED);
    assert(atomic_load(&bulk_calls) == before + 4);
    printf("native complex128 TN C ABI transpose, padding, metadata and zero cases passed\n");
}
