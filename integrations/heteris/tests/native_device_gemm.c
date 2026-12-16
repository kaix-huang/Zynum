/* SPDX-License-Identifier: LGPL-3.0-or-later */
#include <string.h>
#include <zynum_device_gemm.h>

int main(void) {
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
    return 0;
}
