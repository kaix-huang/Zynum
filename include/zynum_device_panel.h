/* SPDX-License-Identifier: LGPL-3.0-or-later */
#ifndef ZYNUM_DEVICE_PANEL_H
#define ZYNUM_DEVICE_PANEL_H
#include <stdint.h>
#include <heteris_device_kernel.h>
#ifdef __cplusplus
extern "C" {
#endif

#define ZYNUM_DEVICE_PANEL_ABI_VERSION 1u
#define ZYNUM_DEVICE_PANEL_SCALE 1u
#define ZYNUM_DEVICE_PANEL_AXPY 2u
#define ZYNUM_DEVICE_PANEL_SWAP_AXPY 3u
#define ZYNUM_DEVICE_PANEL_SEPARATE 1u
#define ZYNUM_DEVICE_PANEL_FUSED 2u

typedef int32_t zynum_device_panel_status;
enum {
 ZYNUM_DEVICE_PANEL_OK=0, ZYNUM_DEVICE_PANEL_INVALID_ARGUMENT=1,
 ZYNUM_DEVICE_PANEL_UNSUPPORTED=2, ZYNUM_DEVICE_PANEL_VIEW_INVALID=3,
 ZYNUM_DEVICE_PANEL_OVERFLOW=13
};

/* Packed row-major FP64 panels with rows>0 and width=1..32.
   Weight is even for even column indices and odd for odd column indices.
   Both weights must be finite; column parity starts again at each row.

   SCALE writes Y=weight*X without reading Y, using a whole-output overwrite
   grant (offsets[1]=0 and output_bytes=rows*width*sizeof(double)).
   AXPY writes Y=Y+(weight*X) using a read-write grant for the indicated view.
   SWAP_AXPY requires even width and uses X[row, column XOR 1] in place of
   X[row, column]. With adjacent real/imaginary pairs the weights (-b, b)
   accumulate i*b*X into Y. Weights always refer to the output columns.
   SEPARATE rounds the multiplication and addition separately in FP64.
   FUSED explicitly performs fma(weight,X,+0) for SCALE and
   fma(weight,X,Y) for AXPY. FUSED SWAP_AXPY is unsupported.

   Bind X and Y to distinct allocations with binding numbers zero and one,
   in either order. Offsets are byte offsets, aligned to eight bytes.
   output_bytes is the actual extent of the entire Y allocation. Heteris
   validates the supplied allocations and the referenced byte ranges. */
typedef struct zynum_device_panel_desc_v1 {
 uint32_t abi_version, struct_size, rows, width, operation, policy, bindings[2];
 double even, odd;
 uint64_t offsets[2], output_bytes;
} zynum_device_panel_desc_v1;

/* Descriptor, manifest and invocation must occupy distinct valid storage.
   Errors leave the manifest and invocation untouched. */
zynum_device_panel_status zynum_device_panel_f64_v1(
 const zynum_device_panel_desc_v1 *,
 heteris_kernel_manifest_v1 *, heteris_kernel_invocation_v1 *);

/* Ordered sum of two or three packed row-major FP64 panels into Y.
   rows>0, width=1..32, count=2 or 3, reserved=0. Only the first count
   entries of even and odd are used; all active coefficients must be finite.
   Starting with the prior Y, accumulate each even/odd coefficient times
   the corresponding X in ascending term order. Column parity restarts at
   every row. Every term participates, including zero. Each multiplication
   and addition rounds separately in FP64.

   Bind the distinct full input allocations in term order to bindings
   0..count-1, and the distinct read-write output allocation to count.
   All start at byte zero. Heteris validates the actual allocations and
   referenced spans. Descriptor, manifest and invocation must occupy
   distinct valid storage. Errors leave both outputs untouched. The
   planner neither allocates device memory nor submits work. */
#define ZYNUM_DEVICE_ORDERED_AXPY_V1 1u
typedef struct zynum_device_ordered_axpy_desc_v1 {
 uint32_t abi_version, struct_size, rows, width, count, reserved;
 double even[3], odd[3];
} zynum_device_ordered_axpy_desc_v1;

zynum_device_panel_status zynum_device_ordered_axpy_f64_v1(
 const zynum_device_ordered_axpy_desc_v1 *,
 heteris_kernel_manifest_v1 *, heteris_kernel_invocation_v1 *);

#define ZYNUM_DEVICE_RADEMACHER_ABI_VERSION 1u

/* Generate a packed row-major FP64 panel of signed magnitudes. rows>0,
   width=1..32, first_index+rows-1 representable as uint64_t, magnitude
   positive and finite. The caller supplies one uint64_t prefix per column
   and four round constants. For row r and column c, initialize x by
   applying SplitMix64 to prefix[c] XOR (first_index+r), then apply it
   four times in order to x XOR round_xor[i]. A set low bit gives positive
   magnitude, a clear bit gives negative magnitude. The sign is assigned
   directly so even subnormal magnitudes retain all their binary64 bits.

   Bind the entire output allocation (rows*width*8 bytes, whole-overwrite)
   to binding 0, and the prefix table (width*8 bytes, read-only) to binding
   1. Both begin at byte zero and have eight-byte alignment. The allocations
   must be distinct. Heteris validates the actual allocations and spans.
   Descriptor, manifest and invocation must occupy distinct valid storage.
   Errors leave both outputs untouched. The planner neither allocates
   device memory nor submits work. */
typedef struct zynum_device_rademacher_desc_v1 {
 uint32_t abi_version, struct_size, rows, width;
 uint64_t first_index, round_xor[4];
 double magnitude;
} zynum_device_rademacher_desc_v1;

zynum_device_panel_status zynum_device_rademacher_f64_v1(
 const zynum_device_rademacher_desc_v1 *,
 heteris_kernel_manifest_v1 *, heteris_kernel_invocation_v1 *);

#define ZYNUM_DEVICE_MIX_ABI_VERSION 1u
#define ZYNUM_DEVICE_MIX_ASSIGN 1u
#define ZYNUM_DEVICE_MIX_ADD 2u
#define ZYNUM_DEVICE_MIX_SQUARE 3u
#define ZYNUM_DEVICE_MIX_ADD_NORMSQ 4u
#define ZYNUM_DEVICE_MIX_ASSIGN4 5u
#define ZYNUM_DEVICE_MIX_ADD4 6u

/* Packed row-major FP64 panels with rows>0 and width=1..32. Reserved must
   be zero. ASSIGN, ADD, ASSIGN4 and ADD4 support SEPARATE and FUSED.
   SEPARATE rounds the multiplication and addition independently. FUSED
   computes each ordered term as fma(coefficient,input,accumulator).
   Both policies start ASSIGN at positive zero and ADD at the prior value.
   Every coefficient, including zero, participates in the specified order.

   ASSIGN and ADD use bindings 0..7 for eight distinct full read panels,
   binding 8 for an immutable FP64 coefficient table of shape [outputs][8],
   and bindings 9..(8+outputs) for distinct full output panels. The table
   begins at coefficient_offset bytes (eight-byte aligned). Outputs=1..4,
   weight=0. Each element of Y starts at positive zero (ASSIGN, overwrite)
   or its prior value (ADD, read-write), then accumulates c[y][i]*X[i]
   in increasing i=0..7 order, including zero coefficients.

   ASSIGN4 and ADD4 use four distinct full inputs (bindings 0..3),
   an immutable coefficient table of shape [outputs][4] (binding 4),
   and distinct full outputs (bindings 5..(4+outputs)). They use the same
   offset, output count, weight, overwrite/read-write and strict FP64
   accumulation rules as ASSIGN and ADD, with exactly four terms i=0..3.

   SQUARE uses binding 0 for X and binding 1 for Y (overwrite),
   computing Y=X*X. Outputs=1, coefficient_offset=0, weight=0.
   ADD_NORMSQ uses bindings 0 and 1 for X and Z, binding 2 for Y
   (read-write), computing Y=Y+weight*(X*X+Z*Z). Outputs=1,
   coefficient_offset=0, weight finite. SQUARE and ADD_NORMSQ require
   SEPARATE and round each FP64 multiplication and addition separately.

   Every panel binding names a distinct full allocation starting at byte
   zero. Only the coefficient table may occupy a subrange of its allocation.
   Heteris validates the actual bindings and the referenced byte ranges. */
typedef struct zynum_device_mix_desc_v1 {
 uint32_t abi_version, struct_size, rows, width, operation, outputs, policy, reserved;
 uint64_t coefficient_offset;
 double weight;
} zynum_device_mix_desc_v1;

/* Descriptor, manifest and invocation must occupy distinct valid storage.
   Errors leave the manifest and invocation untouched. */
zynum_device_panel_status zynum_device_mix_f64_v1(
 const zynum_device_mix_desc_v1 *,
 heteris_kernel_manifest_v1 *, heteris_kernel_invocation_v1 *);

#ifdef __cplusplus
}
#endif
#endif
