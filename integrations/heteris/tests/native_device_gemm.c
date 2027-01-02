/* SPDX-License-Identifier: LGPL-3.0-or-later */
#include <stdio.h>
#include <string.h>
#include <zynum_device.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

static uint64_t span(uint32_t rows, uint32_t columns, uint32_t ld) {
    return ((uint64_t)(columns - 1) * ld + rows) * sizeof(double);
}

static int buffer_is(heteris_kernel_arg_v1 arg, uint32_t binding, uint64_t offset, uint64_t bytes) {
    return arg.binding == binding && arg.reserved == 0 && arg.value == offset && arg.bytes == bytes;
}

static int transposed_plans(zynum_device_gemm_desc_v1 d) {
    heteris_kernel_manifest_v1 manifest;
    heteris_kernel_invocation_v1 calls[80];
    uint32_t count = 0;
    const uint32_t widths[] = {16, 24, 32, 40, 48, 64};
    d.alignment[0] = d.alignment[1] = d.alignment[2] = 8;
    d.lda = d.k + 2;
    d.ldb = d.k + 3;
    for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); ++i) {
        char symbol[32];
        d.m = d.ldc = widths[i];
        d.c_bytes = span(d.m, d.n, d.ldc);
        snprintf(symbol, sizeof(symbol), "zynum_gemm_tn_f64_%u", (unsigned)d.m);
        if (zynum_device_gemm_tn_f64_v1(&d, 1.0, 0.0, &manifest, calls, 1, &count) !=
                ZYNUM_DEVICE_GEMM_OK ||
            count != 1 || strncmp((const char *)manifest.symbol, symbol, sizeof(manifest.symbol)) != 0 ||
            manifest.params[2].kind != HETERIS_KERNEL_OVERWRITE ||
            !buffer_is(calls[0].args[0], 0, 0, span(d.k, d.m, d.lda)) ||
            !buffer_is(calls[0].args[1], 1, 0, span(d.k, d.n, d.ldb)))
            return 4;
    }

    d.m = 17; d.n = 65535u * 64u + 13u;
    d.lda = d.m + 2; d.ldb = d.n + 3; d.ldc = d.m + 5;
    d.c_bytes = (uint64_t)d.n * d.ldc * sizeof(double);
    const uint32_t capacity = sizeof(calls) / sizeof(calls[0]);
    if (zynum_device_gemm_nt_f64_v1(&d, 1.0, 0.0, &manifest, calls, capacity, &count) !=
            ZYNUM_DEVICE_GEMM_OK ||
        count < 2 || count > capacity ||
        strncmp((const char *)manifest.symbol, "zynum_gemm_nt_f64", sizeof(manifest.symbol)) != 0 ||
        manifest.params[2].kind != HETERIS_KERNEL_READ_WRITE)
        return 5;
    uint32_t first = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t columns = calls[i].args[4].value;
        if (columns == 0 || columns > d.n - first ||
            !buffer_is(calls[i].args[0], 0, 0, span(d.m, d.k, d.lda)) ||
            !buffer_is(calls[i].args[1], 1, (uint64_t)first * sizeof(double),
                       span((uint32_t)columns, d.k, d.ldb)) ||
            !buffer_is(calls[i].args[2], 2, (uint64_t)first * d.ldc * sizeof(double),
                       span(d.m, (uint32_t)columns, d.ldc)))
            return 6;
        first += (uint32_t)columns;
    }
    return first == d.n ? 0 : 7;
}

static int params_are(const heteris_kernel_manifest_v1 *manifest,
                      const heteris_kernel_param_v1 *expected, size_t count) {
    if (manifest->param_count != count) return 0;
    for (size_t i = 0; i < count; ++i)
        if (manifest->params[i].kind != expected[i].kind ||
            manifest->params[i].alignment != expected[i].alignment)
            return 0;
    return 1;
}

static int split_plan(zynum_device_gemm_desc_v1 d) {
    const heteris_kernel_param_v1 partial_params[] = {
        {HETERIS_KERNEL_READ, 8}, {HETERIS_KERNEL_READ, 8}, {HETERIS_KERNEL_OVERWRITE, 8},
        {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4},
        {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4},
    };
    const heteris_kernel_param_v1 merge_params[] = {
        {HETERIS_KERNEL_READ, 8}, {HETERIS_KERNEL_READ_WRITE, 8},
        {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4},
        {HETERIS_KERNEL_F64, 8}, {HETERIS_KERNEL_F64, 8},
    };
    d.m = 17; d.n = 9; d.k = 4096;
    d.lda = 19; d.ldb = 11; d.ldc = 21;
    d.bindings[1] = 0; d.bindings[2] = 1;
    d.alignment[0] = d.alignment[1] = d.alignment[2] = 8;
    d.policy = ZYNUM_DEVICE_GEMM_FP64_SPLIT;
    d.c_bytes = (uint64_t)d.n * d.ldc * sizeof(double);
    zynum_device_gemm_split_plan_v1 plan;
    if (zynum_device_gemm_nt_split_f64_v1(&d, 0.75, -0.5, &plan) != ZYNUM_DEVICE_GEMM_OK ||
        plan.parts < 2 || plan.workspace_binding != 2 || plan.reserved != 0 ||
        plan.workspace_alignment < 8 || (plan.workspace_alignment & (plan.workspace_alignment - 1)) ||
        plan.workspace_bytes != (uint64_t)plan.parts * d.m * d.n * sizeof(double) ||
        !params_are(&plan.partials, partial_params, sizeof(partial_params) / sizeof(partial_params[0])) ||
        !params_are(&plan.merge, merge_params, sizeof(merge_params) / sizeof(merge_params[0])) ||
        !buffer_is(plan.partials_call.args[0], 0, 0, span(d.m, d.k, d.lda)) ||
        !buffer_is(plan.partials_call.args[1], 0, 0, span(d.n, d.k, d.ldb)) ||
        !buffer_is(plan.partials_call.args[2], 2, 0, plan.workspace_bytes) ||
        !buffer_is(plan.merge_call.args[0], 2, 0, plan.workspace_bytes) ||
        !buffer_is(plan.merge_call.args[1], 1, 0, span(d.m, d.n, d.ldc)))
        return 8;
    const uint64_t partial[] = {d.m, d.n, d.k, d.lda, d.ldb, plan.parts};
    const uint64_t merge[] = {d.m, d.n, d.ldc, plan.parts,
        UINT64_C(0x3fe8000000000000), UINT64_C(0xbfe0000000000000)};
    for (size_t i = 0; i < sizeof(partial) / sizeof(partial[0]); ++i)
        if (!buffer_is(plan.partials_call.args[3 + i], HETERIS_KERNEL_NO_BINDING, partial[i], 0) ||
            !buffer_is(plan.merge_call.args[2 + i], HETERIS_KERNEL_NO_BINDING, merge[i], 0))
            return 9;

    unsigned char before[sizeof(plan)];
    memset(&plan, 0xa5, sizeof(plan));
    memcpy(before, &plan, sizeof(plan));
    const zynum_device_gemm_desc_v1 valid = d;
    const zynum_device_gemm_status errors[] = {ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT,
        ZYNUM_DEVICE_GEMM_VIEW_INVALID, ZYNUM_DEVICE_GEMM_OVERFLOW};
    for (size_t i = 0; i < sizeof(errors) / sizeof(errors[0]); ++i) {
        d = valid;
        if (i == 0) d.bindings[2] = 0;
        if (i == 1) d.ldb = d.n - 1;
        if (i == 2) d.k = d.lda = UINT32_MAX;
        if (zynum_device_gemm_nt_split_f64_v1(&d, 0.75, 0.0, &plan) != errors[i] ||
            memcmp(&plan, before, sizeof(plan)) != 0)
            return 10;
    }
    return 0;
}

static int stencil_block8_plan(void) {
    const heteris_kernel_param_v1 params[] = {
        {HETERIS_KERNEL_READ, 16}, {HETERIS_KERNEL_OVERWRITE, 16},
        {HETERIS_KERNEL_READ, 8}, {HETERIS_KERNEL_READ, 8}, {HETERIS_KERNEL_READ, 8},
        {HETERIS_KERNEL_READ, 4}, {HETERIS_KERNEL_READ, 4}, {HETERIS_KERNEL_READ, 16},
        {HETERIS_KERNEL_READ, 16}, {HETERIS_KERNEL_READ, 16},
        {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4},
        {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_F64, 8}
    };
    enum { rows = 13 * 15 * 17, panel = rows * 32 * 8 };
    uint32_t offsets[rows + 1] = {0}, indices[] = {1, 0, 1};
    offsets[rows] = 3;
    zynum_device_stencil_block8_desc_v1 d = {
        ZYNUM_DEVICE_STENCIL_ABI_VERSION, (uint32_t)sizeof(d), 13, 15, 17, 32, 6, 16, 3, 0, 1.5
    };
    heteris_kernel_manifest_v1 m;
    heteris_kernel_invocation_v1 call;
    if (zynum_device_stencil_block8_f64_v1(&d, offsets, rows + 1, indices, 3, &m, &call) !=
            ZYNUM_DEVICE_STENCIL_OK ||
        !params_are(&m, params, 16) || m.policy != ZYNUM_DEVICE_STENCIL_CHEBYSHEV_BLOCK8 ||
        strncmp((const char *)m.symbol, "zynum_stencil_f64_chebyshev_block8_w32", sizeof(m.symbol)) ||
        m.block[0] != 128 || m.block[1] != 1 || m.block[2] != 1 ||
        call.grid[0] != 1 || call.grid[1] != 15 || call.grid[2] != 17)
        return 91;
    const uint64_t bytes[] = {panel, panel, rows * 8, 21 * 8, rows * 8, sizeof(offsets),
                              sizeof(indices), 3 * 8 * 8, 16 * 32 * 8, panel};
    for (uint32_t i = 0; i < 10; ++i)
        if (!buffer_is(call.args[i], i, 0, bytes[i])) return 92;
    const uint64_t scalars[] = {13, 15, 17, 16, 3, UINT64_C(0x3ff8000000000000)};
    for (size_t i = 0; i < 6; ++i)
        if (!buffer_is(call.args[10 + i], HETERIS_KERNEL_NO_BINDING, scalars[i], 0)) return 93;

    unsigned char before_m[sizeof(m)], before_call[sizeof(call)];
    memcpy(before_m, &m, sizeof(m));
    memcpy(before_call, &call, sizeof(call));
    indices[2] = 2;  /* Only columns 0..15 are present. */
    if (zynum_device_stencil_block8_f64_v1(&d, offsets, rows + 1, indices, 3, &m, &call) !=
            ZYNUM_DEVICE_STENCIL_INVALID_ARGUMENT ||
        memcmp(before_m, &m, sizeof(m)) || memcmp(before_call, &call, sizeof(call)))
        return 94;
    indices[2] = 1;
    if (ZYNUM_DEVICE_STENCIL_BLOCK8_W4_V1 != 1u) return 95;
    d.width = 4;
    if (zynum_device_stencil_block8_f64_v1(&d, offsets, rows + 1, indices, 3, &m, &call) !=
            ZYNUM_DEVICE_STENCIL_OK || !params_are(&m, params, 16) ||
        m.policy != ZYNUM_DEVICE_STENCIL_CHEBYSHEV_BLOCK8 ||
        strncmp((const char *)m.symbol, "zynum_stencil_f64_chebyshev_block8_w4", sizeof(m.symbol)) ||
        m.block[0] != 128 || m.block[1] != 1 || m.block[2] != 1 ||
        call.grid[0] != 1 || call.grid[1] != 15 || call.grid[2] != 17)
        return 96;
    const uint64_t w4_panel = (uint64_t)rows * 4 * 8;
    const uint64_t w4_bytes[] = {w4_panel, w4_panel, rows * 8, 21 * 8, rows * 8,
                                 sizeof(offsets), sizeof(indices), 3 * 8 * 8, 16 * 4 * 8, w4_panel};
    for (uint32_t i = 0; i < 10; ++i)
        if (!buffer_is(call.args[i], i, 0, w4_bytes[i])) return 97;
    for (size_t i = 0; i < 6; ++i)
        if (!buffer_is(call.args[10 + i], HETERIS_KERNEL_NO_BINDING, scalars[i], 0)) return 98;
    memcpy(before_m, &m, sizeof(m));
    memcpy(before_call, &call, sizeof(call));
    d.width = 2;
    if (zynum_device_stencil_block8_f64_v1(&d, offsets, rows + 1, indices, 3, &m, &call) !=
            ZYNUM_DEVICE_STENCIL_UNSUPPORTED ||
        memcmp(before_m, &m, sizeof(m)) || memcmp(before_call, &call, sizeof(call)))
        return 99;
    return 0;
}

static int stencil_plan(void) {
    const heteris_kernel_param_v1 params[] = {
        {HETERIS_KERNEL_READ, 8}, {HETERIS_KERNEL_OVERWRITE, 8},
        {HETERIS_KERNEL_READ, 8}, {HETERIS_KERNEL_READ, 8}, {HETERIS_KERNEL_READ, 8},
        {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4},
        {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_F64, 8}
    };
    const uint64_t rows = 19 * 8 * 9;
    zynum_device_stencil_desc_v1 d = {
        ZYNUM_DEVICE_STENCIL_ABI_VERSION, (uint32_t)sizeof(d),
        19, 8, 9, 33, 6, ZYNUM_DEVICE_STENCIL_FUSED, 1.5,
        {0, 1, 2, 2, 2}, 0, {0, 0, 0, rows * 8, (rows + 21) * 8}, rows * 33 * 8
    };
    heteris_kernel_manifest_v1 m;
    heteris_kernel_invocation_v1 call;
    if (zynum_device_stencil_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_STENCIL_OK ||
        !params_are(&m, params, 11) || m.policy != d.arithmetic ||
        strncmp((const char *)m.symbol, "zynum_stencil_f64_fused6", sizeof(m.symbol)) != 0 ||
        m.block[0] != 256 || m.block[1] != 1 || m.block[2] != 1 ||
        call.grid[0] != 3 || call.grid[1] != 8 || call.grid[2] != 9 ||
        !buffer_is(call.args[0], 0, 0, rows * 33 * 8) ||
        !buffer_is(call.args[1], 1, 0, d.output_bytes) ||
        !buffer_is(call.args[2], 2, 0, rows * 8) ||
        !buffer_is(call.args[3], 2, rows * 8, 21 * 8) ||
        !buffer_is(call.args[4], 2, (rows + 21) * 8, rows * 8))
        return 11;
    const uint64_t scalars[] = {19, 8, 9, 33, 6, UINT64_C(0x3ff8000000000000)};
    for (size_t i = 0; i < 6; ++i)
        if (!buffer_is(call.args[5 + i], HETERIS_KERNEL_NO_BINDING, scalars[i], 0))
            return 11;
    d.arithmetic = ZYNUM_DEVICE_STENCIL_SEPARATE;
    d.ny = 1;
    d.offsets[1] = 16;
    if (zynum_device_stencil_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_STENCIL_OK ||
        strncmp((const char *)m.symbol, "zynum_stencil_f64_separate", sizeof(m.symbol)) != 0 ||
        m.params[1].kind != HETERIS_KERNEL_READ_WRITE ||
        !buffer_is(call.args[1], 1, 16, 19 * 9 * 33 * 8))
        return 12;
    d.bindings[3] = d.bindings[1];
    if (zynum_device_stencil_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_STENCIL_INVALID_ARGUMENT)
        return 13;
    return 0;
}

static int csr_plan(void) {
    const uint32_t offsets[] = {0, 2, 2, 3};
    const uint32_t columns[] = {3, 3, 1};
    const heteris_kernel_param_v1 params[] = {
        {HETERIS_KERNEL_READ, 4}, {HETERIS_KERNEL_READ, 4}, {HETERIS_KERNEL_READ, 8},
        {HETERIS_KERNEL_READ, 8}, {HETERIS_KERNEL_OVERWRITE, 8}, {HETERIS_KERNEL_READ, 8},
        {HETERIS_KERNEL_READ, 8}, {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4}
    };
    zynum_device_csr_desc_v1 d = {
        ZYNUM_DEVICE_CSR_ABI_VERSION, (uint32_t)sizeof(d),
        3, 4, 3, 17, 1, ZYNUM_DEVICE_CSR_CHEBYSHEV,
        {0, 1, 2, 3, 4, 5, 6}, 0, {0}, 3 * 17 * 8
    };
    heteris_kernel_manifest_v1 m;
    heteris_kernel_invocation_v1 call;
    if (zynum_device_csr_f64_v1(&d, offsets, 4, columns, 3, &m, &call) != ZYNUM_DEVICE_CSR_OK ||
        !params_are(&m, params, 9) || m.policy != d.operation ||
        strncmp((const char *)m.symbol, "zynum_csr_panel_f64_chebyshev", sizeof(m.symbol)) != 0 ||
        m.block[0] != 128 || call.grid[0] != 1 ||
        !buffer_is(call.args[0], 0, 0, sizeof(offsets)) ||
        !buffer_is(call.args[1], 1, 0, sizeof(columns)) ||
        !buffer_is(call.args[2], 2, 0, 3 * 8) ||
        !buffer_is(call.args[3], 3, 0, 4 * 17 * 8) ||
        !buffer_is(call.args[4], 4, 0, d.output_bytes) ||
        !buffer_is(call.args[5], 5, 0, d.output_bytes) ||
        !buffer_is(call.args[6], 6, 0, d.output_bytes) ||
        !buffer_is(call.args[7], HETERIS_KERNEL_NO_BINDING, 3, 0) ||
        !buffer_is(call.args[8], HETERIS_KERNEL_NO_BINDING, 17, 0))
        return 21;
    d.operation = ZYNUM_DEVICE_CSR_SCALED;
    d.group_rows = 8;
    d.rows *= 8;
    d.output_bytes *= 8;
    d.bindings[6] = HETERIS_KERNEL_NO_BINDING;
    if (zynum_device_csr_f64_v1(&d, offsets, 4, columns, 3, &m, &call) != ZYNUM_DEVICE_CSR_OK ||
        strncmp((const char *)m.symbol, "zynum_csr_panel_f64_scaled8", sizeof(m.symbol)) != 0 ||
        !buffer_is(call.args[2], 2, 0, 3 * 8 * 8) ||
        !buffer_is(call.args[5], 5, 0, d.rows * 8))
        return 22;
    unsigned char saved_m[sizeof(m)], saved_call[sizeof(call)];
    memcpy(saved_m, &m, sizeof(m));
    memcpy(saved_call, &call, sizeof(call));
    d.output_bytes--;
    if (zynum_device_csr_f64_v1(&d, offsets, 4, columns, 3, &m, &call) != ZYNUM_DEVICE_CSR_VIEW_INVALID ||
        memcmp(&m, saved_m, sizeof(m)) || memcmp(&call, saved_call, sizeof(call)))
        return 23;
    d.operation = ZYNUM_DEVICE_CSR_ADD_BLOCK8;
    d.group_rows = 1;
    d.rows = 3;
    d.width = 2;
    d.columns = 32;
    d.output_bytes = d.rows * d.width * sizeof(double);
    if (zynum_device_csr_f64_v1(&d, offsets, 4, columns, 3, &m, &call) != ZYNUM_DEVICE_CSR_OK ||
        strncmp((const char *)m.symbol, "zynum_csr_panel_f64_add_block8", sizeof(m.symbol)) ||
        m.param_count != 8 || m.policy != d.operation || m.params[2].alignment != 16 ||
        !buffer_is(call.args[2], 2, 0, 3 * 8 * 8) ||
        !buffer_is(call.args[3], 3, 0, 32 * 2 * 8))
        return 24;
    d.operation = ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8;
    d.bindings[6] = 6;
    if (zynum_device_csr_f64_v1(&d, offsets, 4, columns, 3, &m, &call) != ZYNUM_DEVICE_CSR_OK ||
        strncmp((const char *)m.symbol, "zynum_csr_panel_f64_chebyshev_block8", sizeof(m.symbol)) ||
        m.param_count != 9 || m.policy != d.operation || m.params[6].alignment != 16 ||
        !buffer_is(call.args[6], 6, 0, d.output_bytes))
        return 25;
    d.columns = 31;
    if (zynum_device_csr_f64_v1(&d, offsets, 4, columns, 3, &m, &call) != ZYNUM_DEVICE_CSR_INVALID_ARGUMENT)
        return 26;

    /* Same descriptor, distinct schedules on either side of a full tile.
       Include an empty group, repeated columns and a partial final tile. */
    uint32_t shared_offsets[] = {0, 17, 17, 32, 63};
    uint32_t shared_columns[64] = {0};
    zynum_device_csr_desc_v1 shared = {
        ZYNUM_DEVICE_CSR_ABI_VERSION, (uint32_t)sizeof(shared),
        32, 4, 63, 32, 8, ZYNUM_DEVICE_CSR_SCALED,
        {0, 1, 2, 3, 4, 5, HETERIS_KERNEL_NO_BINDING}, 0, {0}, 32 * 32 * 8
    };
    for (uint32_t scaled = 0; scaled < 2; ++scaled) {
        shared.operation = scaled ? ZYNUM_DEVICE_CSR_SCALED : ZYNUM_DEVICE_CSR_PRODUCT;
        shared.bindings[5] = scaled ? 5 : HETERIS_KERNEL_NO_BINDING;
        for (uint32_t n = 63; n <= 64; ++n) {
            shared.entries = shared_offsets[4] = n;
            if (zynum_device_csr_f64_v1(&shared, shared_offsets, 5, shared_columns, n, &m, &call) !=
                    ZYNUM_DEVICE_CSR_OK ||
                strncmp((const char *)m.symbol, scaled ? "zynum_csr_panel_f64_scaled8"
                                                      : "zynum_csr_panel_f64_product8",
                        sizeof(m.symbol)) ||
                m.block[0] != 128 || call.grid[0] != (n == 64 ? 4u : 1u) ||
                call.grid[1] != 1 || call.grid[2] != 1 ||
                !buffer_is(call.args[2], 2, 0, n * 8 * 8) ||
                !buffer_is(call.args[4], 4, 0, shared.output_bytes))
                return 27;
        }
    }
    return 0;
}

static int resident_scalar_vector_plan(void) {
    zynum_device_vector_desc_v1 desc = {
        ZYNUM_DEVICE_VECTOR_ABI_VERSION, (uint32_t)sizeof(desc),
        ZYNUM_DEVICE_VECTOR_SUBTRACT_SCALED, 0, 257
    };
    heteris_kernel_manifest_v1 manifest;
    heteris_kernel_invocation_v1 call;
    if (zynum_device_vector_f64_v1(&desc, &manifest, &call) != ZYNUM_DEVICE_VECTOR_OK ||
        strcmp((const char *)manifest.symbol, "zynum_device_vector_subtract_scaled_f64") ||
        manifest.param_count != 4 || call.grid[0] != 2 ||
        manifest.params[0].kind != HETERIS_KERNEL_READ_WRITE ||
        manifest.params[1].kind != HETERIS_KERNEL_READ ||
        manifest.params[2].kind != HETERIS_KERNEL_READ ||
        manifest.params[3].kind != HETERIS_KERNEL_U64 ||
        !buffer_is(call.args[0], 0, 0, 257 * 8) ||
        !buffer_is(call.args[1], 1, 0, 257 * 8) ||
        !buffer_is(call.args[2], 2, 0, 8) || call.args[3].value != 257)
        return 61;
    desc.operation = ZYNUM_DEVICE_VECTOR_DIVIDE;
    if (zynum_device_vector_f64_v1(&desc, &manifest, &call) != ZYNUM_DEVICE_VECTOR_OK ||
        strcmp((const char *)manifest.symbol, "zynum_device_vector_divide_f64") ||
        manifest.param_count != 3 ||
        !buffer_is(call.args[0], 0, 0, 257 * 8) ||
        !buffer_is(call.args[1], 1, 0, 8) || call.args[2].value != 257)
        return 62;
    heteris_kernel_manifest_v1 saved_manifest = manifest;
    heteris_kernel_invocation_v1 saved_call = call;
    desc.count = UINT64_MAX;
    if (zynum_device_vector_f64_v1(&desc, &manifest, &call) != ZYNUM_DEVICE_VECTOR_OVERFLOW ||
        memcmp(&manifest, &saved_manifest, sizeof(manifest)) ||
        memcmp(&call, &saved_call, sizeof(call)))
        return 63;
    return 0;
}

static int product_plan(void) {
    zynum_device_products_desc_v1 d = {
        ZYNUM_DEVICE_PRODUCTS_ABI_VERSION, (uint32_t)sizeof(d),
        32769, 16, ZYNUM_DEVICE_PRODUCTS_TRIPLE, 4096,
        ZYNUM_DEVICE_PRODUCTS_STRIPED, 0,
        {0, 1, 2, 3, 4}, 0, 1.25, 0, 3 * 16 * 8
    };
    heteris_kernel_manifest_v1 m[2];
    heteris_kernel_invocation_v1 calls[2];
    if (zynum_device_products_f64_v1(&d, m, calls) != ZYNUM_DEVICE_PRODUCTS_OK ||
        strncmp((const char *)m[0].symbol, "zynum_column_products_f64", sizeof(m[0].symbol)) != 0 ||
        strncmp((const char *)m[1].symbol, "zynum_column_products_reduce_f64", sizeof(m[1].symbol)) != 0 ||
        calls[0].grid[0] != 256 || calls[1].grid[0] != 48 ||
        !buffer_is(calls[0].args[3], 3, 0, 4096 * 16 * 3 * 8) ||
        !buffer_is(calls[1].args[0], 3, 0, 4096 * 16 * 3 * 8) ||
        !buffer_is(calls[1].args[1], 4, 0, d.output_bytes) ||
        m[1].params[1].kind != HETERIS_KERNEL_OVERWRITE)
        return 31;
    d.output_bytes *= 2;
    d.output_offset = d.output_bytes / 2;
    if (zynum_device_products_f64_v1(&d, m, calls) != ZYNUM_DEVICE_PRODUCTS_OK ||
        m[1].params[1].kind != HETERIS_KERNEL_READ_WRITE ||
        !buffer_is(calls[1].args[1], 4, d.output_offset, d.output_offset))
        return 32;
    d.bindings[3] = 2;
    if (zynum_device_products_f64_v1(&d, m, calls) != ZYNUM_DEVICE_PRODUCTS_INVALID_ARGUMENT)
        return 33;

    d.bindings[3] = 3;
    d.policy = ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS;
    d.rows = 32768;
    if (zynum_device_products_f64_v1(&d, m, calls) != ZYNUM_DEVICE_PRODUCTS_OK ||
        strncmp((const char *)m[0].symbol, "zynum_column_products_contiguous_f64", sizeof(m[0].symbol)) != 0 ||
        strncmp((const char *)m[1].symbol, "zynum_column_products_reduce_f64", sizeof(m[1].symbol)) != 0 ||
        m[0].policy != d.policy || m[1].policy != d.policy ||
        calls[0].grid[0] != 256 || calls[1].grid[0] != 48 ||
        !buffer_is(calls[0].args[3], 3, 0, 4096 * 16 * 3 * 8) ||
        !buffer_is(calls[1].args[0], 3, 0, 4096 * 16 * 3 * 8) ||
        !buffer_is(calls[1].args[1], 4, d.output_offset, d.output_offset) ||
        m[1].params[1].kind != HETERIS_KERNEL_READ_WRITE)
        return 34;

    d.fields = ZYNUM_DEVICE_PRODUCTS_DIRECT;
    d.bindings[2] = 0;
    d.bindings[3] = 2;
    d.bindings[4] = 3;
    d.output_offset = 0;
    d.output_bytes = 16 * 8;
    if (zynum_device_products_f64_v1(&d, m, calls) != ZYNUM_DEVICE_PRODUCTS_OK ||
        calls[1].grid[0] != 16 ||
        !buffer_is(calls[0].args[3], 2, 0, 4096 * 16 * 8) ||
        !buffer_is(calls[1].args[1], 3, 0, d.output_bytes) ||
        m[1].params[1].kind != HETERIS_KERNEL_OVERWRITE)
        return 35;
    unsigned char saved_m[sizeof(m)], saved_calls[sizeof(calls)];
    memcpy(saved_m, m, sizeof(m));
    memcpy(saved_calls, calls, sizeof(calls));
    d.rows++;
    if (zynum_device_products_f64_v1(&d, m, calls) != ZYNUM_DEVICE_PRODUCTS_INVALID_ARGUMENT ||
        memcmp(m, saved_m, sizeof(m)) || memcmp(calls, saved_calls, sizeof(calls)))
        return 36;
    d.rows--;
    d.fields = ZYNUM_DEVICE_PRODUCTS_PAIRED;
    d.output_bytes *= 2;
    if (zynum_device_products_f64_v1(&d, m, calls) != ZYNUM_DEVICE_PRODUCTS_UNSUPPORTED ||
        memcmp(m, saved_m, sizeof(m)) || memcmp(calls, saved_calls, sizeof(calls)))
        return 37;
    d.fields = ZYNUM_DEVICE_PRODUCTS_DIRECT;
    d.parts = 0;
    if (zynum_device_products_f64_v1(&d, m, calls) != ZYNUM_DEVICE_PRODUCTS_INVALID_ARGUMENT ||
        memcmp(m, saved_m, sizeof(m)) || memcmp(calls, saved_calls, sizeof(calls)))
        return 38;
    d.rows = 32769;
    d.width = 16;
    d.parts = 4096;
    d.policy = ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED;
    d.fields = ZYNUM_DEVICE_PRODUCTS_DIRECT;
    d.output_bytes = d.width * 8;
    if (zynum_device_products_f64_v1(&d, m, calls) != ZYNUM_DEVICE_PRODUCTS_OK ||
        strcmp((const char *)m[0].symbol, "zynum_column_products_hermitian_f64") ||
        strcmp((const char *)m[1].symbol, "zynum_column_products_reduce_f64") ||
        m[0].param_count != 9 || m[1].param_count != 4 ||
        m[0].policy != d.policy || m[1].policy != d.policy ||
        calls[0].grid[0] != 128 || calls[1].grid[0] != 16 ||
        !buffer_is(calls[0].args[0], 0, 0, 32769 * 16 * 8) ||
        !buffer_is(calls[0].args[2], 0, 0, 32769 * 16 * 8) ||
        !buffer_is(calls[0].args[3], 2, 0, 4096 * 16 * 8) ||
        !buffer_is(calls[1].args[0], 2, 0, 4096 * 16 * 8) ||
        !buffer_is(calls[1].args[1], 3, 0, d.output_bytes) ||
        m[1].params[1].kind != HETERIS_KERNEL_OVERWRITE)
        return 39;
    d.output_bytes *= 2;
    d.output_offset = d.output_bytes / 2;
    if (zynum_device_products_f64_v1(&d, m, calls) != ZYNUM_DEVICE_PRODUCTS_OK ||
        m[1].params[1].kind != HETERIS_KERNEL_READ_WRITE ||
        !buffer_is(calls[1].args[1], 3, d.output_offset, d.output_offset))
        return 40;

    memcpy(saved_m, m, sizeof(m));
    memcpy(saved_calls, calls, sizeof(calls));
    for (unsigned i = 0; i < 8; ++i) {
        zynum_device_products_desc_v1 bad = d;
        switch (i) {
        case 0: bad.width = 15; break;
        case 1: bad.width = 34; break;
        case 2: bad.fields = ZYNUM_DEVICE_PRODUCTS_PAIRED; break;
        case 3: bad.fields = ZYNUM_DEVICE_PRODUCTS_TRIPLE; break;
        case 4: bad.bindings[2] = 1; break;
        case 5: bad.bindings[3] = 0; break;
        case 6: bad.bindings[4] = 2; break;
        default: bad.output_bytes--; break;
        }
        if (zynum_device_products_f64_v1(&bad, m, calls) == ZYNUM_DEVICE_PRODUCTS_OK ||
            memcmp(m, saved_m, sizeof(m)) || memcmp(calls, saved_calls, sizeof(calls)))
            return 41;
    }
    return 0;
}

static int panel_plan(void) {
    const heteris_kernel_param_v1 params[] = {
        {HETERIS_KERNEL_READ, 8}, {HETERIS_KERNEL_OVERWRITE, 8},
        {HETERIS_KERNEL_U32, 4}, {HETERIS_KERNEL_U32, 4},
        {HETERIS_KERNEL_F64, 8}, {HETERIS_KERNEL_F64, 8}
    };
    zynum_device_panel_desc_v1 d = {
        ZYNUM_DEVICE_PANEL_ABI_VERSION, (uint32_t)sizeof(d), 257, 3,
        ZYNUM_DEVICE_PANEL_SCALE, ZYNUM_DEVICE_PANEL_SEPARATE,
        {1, 0}, -0.0, 1.5, {16, 0}, 257 * 3 * sizeof(double)
    };
    heteris_kernel_manifest_v1 m;
    heteris_kernel_invocation_v1 call;
    uint64_t even_bits, odd_bits;
    memcpy(&even_bits, &d.even, sizeof(even_bits));
    memcpy(&odd_bits, &d.odd, sizeof(odd_bits));
    if (zynum_device_panel_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_OK ||
        !params_are(&m, params, 6) || m.policy != ZYNUM_DEVICE_PANEL_SEPARATE ||
        strcmp((const char *)m.symbol, "zynum_panel_f64_scale") != 0 ||
        m.block[0] != 256 || call.grid[0] != 4 ||
        !buffer_is(call.args[0], 1, 16, d.output_bytes) ||
        !buffer_is(call.args[1], 0, 0, d.output_bytes) ||
        call.args[2].value != d.rows || call.args[3].value != d.width ||
        call.args[4].value != even_bits || call.args[5].value != odd_bits)
        return 41;

    const uint64_t panel_bytes = d.output_bytes;
    d.output_bytes += 16;
    d.offsets[1] = 8;
    const heteris_kernel_manifest_v1 saved_manifest = m;
    const heteris_kernel_invocation_v1 saved_invocation = call;
    if (zynum_device_panel_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_VIEW_INVALID ||
        memcmp(&m, &saved_manifest, sizeof(m)) ||
        memcmp(&call, &saved_invocation, sizeof(call)))
        return 42;

    d.operation = ZYNUM_DEVICE_PANEL_AXPY;
    if (zynum_device_panel_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_OK ||
        m.params[1].kind != HETERIS_KERNEL_READ_WRITE ||
        strcmp((const char *)m.symbol, "zynum_panel_f64_axpy") != 0 ||
        !buffer_is(call.args[1], 0, 8, panel_bytes))
        return 43;
    d.policy = ZYNUM_DEVICE_PANEL_FUSED;
    if (zynum_device_panel_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_OK ||
        m.params[1].kind != HETERIS_KERNEL_READ_WRITE ||
        m.policy != ZYNUM_DEVICE_PANEL_FUSED ||
        strcmp((const char *)m.symbol, "zynum_panel_f64_axpy_fused") != 0 ||
        !buffer_is(call.args[1], 0, 8, panel_bytes))
        return 44;
    d.operation = ZYNUM_DEVICE_PANEL_SCALE;
    d.output_bytes = panel_bytes;
    d.offsets[1] = 0;
    if (zynum_device_panel_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_OK ||
        m.params[1].kind != HETERIS_KERNEL_OVERWRITE ||
        m.policy != ZYNUM_DEVICE_PANEL_FUSED ||
        strcmp((const char *)m.symbol, "zynum_panel_f64_scale_fused") != 0 ||
        !buffer_is(call.args[1], 0, 0, panel_bytes))
        return 45;
    const heteris_kernel_manifest_v1 fused_manifest = m;
    const heteris_kernel_invocation_v1 fused_invocation = call;
    d.operation = ZYNUM_DEVICE_PANEL_SWAP_AXPY;
    d.width = 4;
    d.output_bytes = (uint64_t)d.rows * d.width * sizeof(double);
    if (zynum_device_panel_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_UNSUPPORTED ||
        memcmp(&m, &fused_manifest, sizeof(m)) ||
        memcmp(&call, &fused_invocation, sizeof(call)))
        return 46;
    return 0;
}

static int rademacher_plan(void) {
    zynum_device_rademacher_desc_v1 d = {
        ZYNUM_DEVICE_RADEMACHER_ABI_VERSION, (uint32_t)sizeof(d),
        257, 7, UINT64_MAX - 256, {1, 2, 3, UINT64_MAX}, 0x1p-1074
    };
    heteris_kernel_manifest_v1 m;
    heteris_kernel_invocation_v1 call;
    if (zynum_device_rademacher_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_OK ||
        strcmp((const char *)m.symbol, "zynum_rademacher_f64") ||
        m.param_count != 10 || m.min_sm != 80 || m.block[0] != 256 ||
        m.params[0].kind != HETERIS_KERNEL_OVERWRITE ||
        m.params[1].kind != HETERIS_KERNEL_READ ||
        m.params[9].kind != HETERIS_KERNEL_U64 ||
        call.grid[0] != 8 || call.grid[1] != 1 || call.grid[2] != 1 ||
        !buffer_is(call.args[0], 0, 0, (uint64_t)d.rows * d.width * sizeof(double)) ||
        !buffer_is(call.args[1], 1, 0, (uint64_t)d.width * sizeof(uint64_t)) ||
        call.args[4].value != d.first_index || call.args[8].value != UINT64_MAX ||
        call.args[9].value != 1)
        return 57;
    const heteris_kernel_manifest_v1 saved_manifest = m;
    const heteris_kernel_invocation_v1 saved_invocation = call;
    ++d.first_index;
    if (zynum_device_rademacher_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_OVERFLOW ||
        memcmp(&m, &saved_manifest, sizeof(m)) ||
        memcmp(&call, &saved_invocation, sizeof(call)))
        return 58;
    return 0;
}

static int mix_plan(void) {
    zynum_device_mix_desc_v1 d = {
        ZYNUM_DEVICE_MIX_ABI_VERSION, (uint32_t)sizeof(d), 257, 3,
        ZYNUM_DEVICE_MIX_ASSIGN, 4, ZYNUM_DEVICE_PANEL_SEPARATE, 0, 16, 0.0
    };
    heteris_kernel_manifest_v1 m;
    heteris_kernel_invocation_v1 call;
    const uint64_t panel_bytes = (uint64_t)d.rows * d.width * sizeof(double);
    const uint32_t operations[] = {
        ZYNUM_DEVICE_MIX_ASSIGN, ZYNUM_DEVICE_MIX_ADD,
        ZYNUM_DEVICE_MIX_ASSIGN4, ZYNUM_DEVICE_MIX_ADD4
    };
    for (size_t k = 0; k < sizeof(operations) / sizeof(operations[0]); ++k) {
        const uint32_t mode = operations[k];
        const uint32_t inputs = k < 2 ? 8 : 4;
        const uint32_t reads = inputs + 1;
        const int overwrite = mode == ZYNUM_DEVICE_MIX_ASSIGN || mode == ZYNUM_DEVICE_MIX_ASSIGN4;
        d.operation = mode;
        for (d.outputs = 1; d.outputs <= 4; ++d.outputs) {
            for (uint32_t policy = ZYNUM_DEVICE_PANEL_SEPARATE; policy <= ZYNUM_DEVICE_PANEL_FUSED; ++policy) {
                char symbol[48];
                d.policy = policy;
                snprintf(symbol, sizeof(symbol), "zynum_mix_f64_%s%s%u%s",
                         overwrite ? "assign" : "add", inputs == 4 ? "4x" : "",
                         (unsigned)d.outputs, policy == ZYNUM_DEVICE_PANEL_FUSED ? "_fused" : "");
                const uint32_t buffers = reads + d.outputs;
                if (zynum_device_mix_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_OK ||
                    strcmp((const char *)m.symbol, symbol) != 0 ||
                    m.param_count != buffers + 2 || m.policy != policy ||
                    m.block[0] != 256 || call.grid[0] != 4 ||
                    call.args[buffers].value != d.rows || call.args[buffers + 1].value != d.width)
                    return 51;
                for (uint32_t i = 0; i < buffers; ++i) {
                    const uint32_t kind = i < reads ? HETERIS_KERNEL_READ :
                        (overwrite ? HETERIS_KERNEL_OVERWRITE : HETERIS_KERNEL_READ_WRITE);
                    if (m.params[i].kind != kind || m.params[i].alignment != 8 ||
                        !buffer_is(call.args[i], i, i == inputs ? d.coefficient_offset : 0,
                                   i == inputs ? (uint64_t)d.outputs * inputs * sizeof(double) : panel_bytes))
                        return 52;
                }
            }
        }
    }
    d.outputs = 1;
    d.coefficient_offset = 0;
    d.policy = ZYNUM_DEVICE_PANEL_SEPARATE;
    d.operation = ZYNUM_DEVICE_MIX_SQUARE;
    if (zynum_device_mix_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_OK ||
        strcmp((const char *)m.symbol, "zynum_mix_f64_square") != 0 ||
        m.param_count != 4 || m.params[1].kind != HETERIS_KERNEL_OVERWRITE ||
        !buffer_is(call.args[1], 1, 0, panel_bytes))
        return 53;
    d.operation = ZYNUM_DEVICE_MIX_ADD_NORMSQ;
    d.weight = -0.25;
    uint64_t weight_bits;
    memcpy(&weight_bits, &d.weight, sizeof(weight_bits));
    if (zynum_device_mix_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_OK ||
        strcmp((const char *)m.symbol, "zynum_mix_f64_add_normsq") != 0 ||
        m.param_count != 6 || m.params[2].kind != HETERIS_KERNEL_READ_WRITE ||
        !buffer_is(call.args[2], 2, 0, panel_bytes) ||
        call.args[5].value != weight_bits)
        return 54;
    const heteris_kernel_manifest_v1 saved_manifest = m;
    const heteris_kernel_invocation_v1 saved_invocation = call;
    d.policy = ZYNUM_DEVICE_PANEL_FUSED;
    if (zynum_device_mix_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_UNSUPPORTED ||
        memcmp(&m, &saved_manifest, sizeof(m)) || memcmp(&call, &saved_invocation, sizeof(call)))
        return 58;
    d.operation = ZYNUM_DEVICE_MIX_SQUARE;
    d.weight = 0.0;
    if (zynum_device_mix_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_UNSUPPORTED ||
        memcmp(&m, &saved_manifest, sizeof(m)) || memcmp(&call, &saved_invocation, sizeof(call)))
        return 59;
    d.operation = ZYNUM_DEVICE_MIX_ADD_NORMSQ;
    d.weight = -0.25;
    d.policy = ZYNUM_DEVICE_PANEL_SEPARATE;
    d.outputs = 2;
    if (zynum_device_mix_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_INVALID_ARGUMENT ||
        memcmp(&m, &saved_manifest, sizeof(m)) ||
        memcmp(&call, &saved_invocation, sizeof(call)))
        return 55;
    d.weight = 0;
    d.coefficient_offset = UINT64_MAX - 7;
    for (size_t k = 0; k < sizeof(operations) / sizeof(operations[0]); ++k) {
        d.operation = operations[k];
        if (zynum_device_mix_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_OVERFLOW ||
            memcmp(&m, &saved_manifest, sizeof(m)) ||
            memcmp(&call, &saved_invocation, sizeof(call)))
            return 56;
    }
    return 0;
}

static int ordered_axpy_plan(void) {
    zynum_device_ordered_axpy_desc_v1 d = {
        ZYNUM_DEVICE_ORDERED_AXPY_V1, (uint32_t)sizeof(d), 257, 3, 2, 0,
        {1.0, -2.0, 0.0}, {-0.0, 0.0, 0.5}
    };
    const uint64_t tiny = 1;
    memcpy(&d.even[2], &tiny, sizeof(tiny));
    heteris_kernel_manifest_v1 m;
    heteris_kernel_invocation_v1 call;
    const uint64_t bytes = UINT64_C(257) * 3u * sizeof(double);
    for (uint32_t n = 2; n <= 3; ++n) {
        d.count = n;
        if (zynum_device_ordered_axpy_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_OK ||
            m.param_count != (n == 2 ? 9u : 12u) ||
            m.policy != ZYNUM_DEVICE_PANEL_SEPARATE ||
            strcmp((const char *)m.symbol, n == 2 ? "zynum_panel_f64_ordered_axpy2" : "zynum_panel_f64_ordered_axpy3") ||
            m.block[0] != 256 || call.grid[0] != 4)
            return 111;
        for (uint32_t j = 0; j <= n; ++j)
            if (m.params[j].kind != (j == n ? HETERIS_KERNEL_READ_WRITE : HETERIS_KERNEL_READ) ||
                m.params[j].alignment != 8 || !buffer_is(call.args[j], j, 0, bytes))
                return 112;
        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t at = n + 3 + 2*j;
            uint64_t e, o;
            memcpy(&e, &d.even[j], 8); memcpy(&o, &d.odd[j], 8);
            if (m.params[at].kind != HETERIS_KERNEL_F64 || m.params[at+1].kind != HETERIS_KERNEL_F64 ||
                call.args[at].binding != HETERIS_KERNEL_NO_BINDING || call.args[at+1].binding != HETERIS_KERNEL_NO_BINDING ||
                call.args[at].value != e || call.args[at+1].value != o)
                return 113;
        }
    }
    const heteris_kernel_manifest_v1 before_m = m;
    const heteris_kernel_invocation_v1 before_call = call;
    d.count = 4;
    if (zynum_device_ordered_axpy_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_INVALID_ARGUMENT)
        return 114;
    d.count = 3;
    d.struct_size--;
    if (zynum_device_ordered_axpy_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_INVALID_ARGUMENT)
        return 115;
    d.struct_size++;
    d.width = 33;
    if (zynum_device_ordered_axpy_f64_v1(&d, &m, &call) != ZYNUM_DEVICE_PANEL_UNSUPPORTED)
        return 116;
    d.width = 3;
    // An ordinary AXPY descriptor is no substitute for the new descriptor.
    // These are equal-sized v1 records, but their operation/policy fields
    // cannot satisfy the ordered descriptor's count/reserved contract.
    zynum_device_panel_desc_v1 ordinary = {
        ZYNUM_DEVICE_PANEL_ABI_VERSION, (uint32_t)sizeof(ordinary), 257, 3,
        ZYNUM_DEVICE_PANEL_AXPY, ZYNUM_DEVICE_PANEL_SEPARATE, {0, 1},
        1.0, -1.0, {0, 0}, bytes
    };
    if (sizeof(ordinary) != sizeof(d) ||
        zynum_device_ordered_axpy_f64_v1((const zynum_device_ordered_axpy_desc_v1 *)(const void *)&ordinary, &m, &call) != ZYNUM_DEVICE_PANEL_INVALID_ARGUMENT)
        return 118;
    if (zynum_device_ordered_axpy_f64_v1(&d, &m, (heteris_kernel_invocation_v1 *)(void *)&m) != ZYNUM_DEVICE_PANEL_INVALID_ARGUMENT ||
        zynum_device_ordered_axpy_f64_v1((const zynum_device_ordered_axpy_desc_v1 *)(const void *)&call, &m, &call) != ZYNUM_DEVICE_PANEL_INVALID_ARGUMENT ||
        memcmp(&m, &before_m, sizeof(m)) || memcmp(&call, &before_call, sizeof(call)))
        return 117;
    return 0;
}

int main(void) {
    const int panel = panel_plan();
    if (panel) return panel;
    const int ordered = ordered_axpy_plan();
    if (ordered) return ordered;
    const int rademacher = rademacher_plan();
    if (rademacher) return rademacher;
    /* The magnitude is a binary64 payload for the GPU. Recheck the minimum
       subnormal while the caller flushes denormals, then restore its mode. */
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned saved = _mm_getcsr();
    _mm_setcsr(saved | 0x8040u);
    const int flushed = rademacher_plan();
    _mm_setcsr(saved);
    if (flushed) return flushed;
#elif (defined(__aarch64__) || defined(__arm64__)) && defined(__GNUC__)
    uint64_t saved;
    __asm__ volatile("mrs %0, fpcr" : "=r"(saved) : : "memory");
    const uint64_t flush = saved | (UINT64_C(1) << 24);
    __asm__ volatile("msr fpcr, %0" : : "r"(flush) : "memory");
    const int flushed = rademacher_plan();
    __asm__ volatile("msr fpcr, %0" : : "r"(saved) : "memory");
    if (flushed) return flushed;
#endif
    const int mix = mix_plan();
    if (mix) return mix;
    const int vector = resident_scalar_vector_plan();
    if (vector) return vector;
    const int products = product_plan();
    if (products) return products;
    const int csr = csr_plan();
    if (csr) return csr;
    const int stencil = stencil_plan();
    if (stencil) return stencil;
    const int fused = stencil_block8_plan();
    if (fused) return fused;
    zynum_device_gemm_desc_v1 desc = {
        ZYNUM_DEVICE_GEMM_ABI_VERSION, (uint32_t)sizeof(desc),
        7, 11, 5, 7, 5, 7, ZYNUM_DEVICE_GEMM_ORDERED_FMA, 80,
        {0, 1, 2}, {16, 16, 4}, 7 * 11 * sizeof(float)
    };
    heteris_kernel_manifest_v1 manifest;
    heteris_kernel_invocation_v1 invocation;
    uint32_t count = 0;
    memset(&manifest, 0, sizeof(manifest));
    if (zynum_device_gemm_f32_v1(&desc, 1.0f, 0.0f, &manifest, NULL, 0, &count) !=
            ZYNUM_DEVICE_GEMM_INSUFFICIENT_CAPACITY ||
        count != 1 || manifest.abi_version != 0)
        return 1;
    if (zynum_device_gemm_f32_v1(&desc, 1.0f, 0.0f, &manifest, &invocation, 1, &count) !=
            ZYNUM_DEVICE_GEMM_OK ||
        count != 1 || manifest.abi_version != HETERIS_KERNEL_ABI_VERSION ||
        manifest.struct_size != sizeof(manifest) ||
        strcmp((const char *)manifest.symbol, "zynum_gemm_nn_f32") != 0 ||
        manifest.params[2].kind != HETERIS_KERNEL_OVERWRITE ||
        invocation.struct_size != sizeof(invocation) ||
        invocation.args[2].binding != 2 || invocation.args[2].value != 0 ||
        invocation.args[2].bytes != desc.c_bytes)
        return 2;

    desc.alignment[2] = 8;
    desc.c_bytes = 7 * 11 * sizeof(double);
    if (zynum_device_gemm_f64_v1(&desc, 1.0, 0.5, &manifest, &invocation, 1, &count) !=
            ZYNUM_DEVICE_GEMM_OK ||
        count != 1 || strcmp((const char *)manifest.symbol, "zynum_gemm_nn_f64") != 0 ||
        manifest.params[2].kind != HETERIS_KERNEL_READ_WRITE ||
        invocation.args[2].bytes != desc.c_bytes)
        return 3;
    const int transposed = transposed_plans(desc);
    return transposed != 0 ? transposed : split_plan(desc);
}
