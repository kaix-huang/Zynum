/* SPDX-License-Identifier: LGPL-3.0-or-later */
#include <stdio.h>
#include <string.h>
#include <zynum_device.h>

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

int main(void) {
    const int stencil = stencil_plan();
    if (stencil) return stencil;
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
