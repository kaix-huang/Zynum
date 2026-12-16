/* SPDX-License-Identifier: LGPL-3.0-or-later */
#ifndef ZYNUM_DEVICE_STENCIL_H
#define ZYNUM_DEVICE_STENCIL_H
#include <stdint.h>
#include <heteris_device_kernel.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZYNUM_DEVICE_STENCIL_ABI_VERSION 1u
#define ZYNUM_DEVICE_STENCIL_SEPARATE 1u
#define ZYNUM_DEVICE_STENCIL_FUSED 2u
#define ZYNUM_DEVICE_STENCIL_FUSED_NEIGHBORS 3u

typedef int32_t zynum_device_stencil_status;
enum {
 ZYNUM_DEVICE_STENCIL_OK=0, ZYNUM_DEVICE_STENCIL_INVALID_ARGUMENT=1,
 ZYNUM_DEVICE_STENCIL_UNSUPPORTED=2, ZYNUM_DEVICE_STENCIL_VIEW_INVALID=3,
 ZYNUM_DEVICE_STENCIL_OVERFLOW=13
};

/* Packed f64 panels with width values per point, x varying fastest.
   Buffer order is input, output, diagonal, coefficients, correction.
   Diagonal and correction have one value per point. Each of the three
   axes has order+1 coefficients, starting with an unused slot.
   Number distinct resources consecutively from zero. Only readers may
   share a binding. Offsets are bytes, aligned to eight. output_bytes is
   the full output binding length, including any prefix or suffix. */
typedef struct zynum_device_stencil_desc_v1 {
 uint32_t abi_version, struct_size, nx, ny, nz, width, order, arithmetic;
 double divisor;
 uint32_t bindings[5], reserved;
 uint64_t offsets[5], output_bytes;
} zynum_device_stencil_desc_v1;

/* Emit one ordered stencil for the matching trusted image. Start with
   diagonal * input, add +d then -d for d=1..order on x, y and z, then
   add (correction / divisor) * input. The grid is periodic on every axis.
   Use order 1..9 and a positive finite divisor. SEPARATE rounds each
   product, FUSED_NEIGHBORS fuses just the taps and FUSED also fuses
   the final correction. Use OVERWRITE for a complete output binding and
   READ_WRITE for a partial output. All host objects must be live, aligned
   and disjoint. On error the two output objects remain unchanged. */
zynum_device_stencil_status zynum_device_stencil_f64_v1(
 const zynum_device_stencil_desc_v1 *,
 heteris_kernel_manifest_v1 *, heteris_kernel_invocation_v1 *);

#ifdef __cplusplus
}
#endif
#endif
