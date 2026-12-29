/* SPDX-License-Identifier: LGPL-3.0-or-later */
#ifndef ZYNUM_DEVICE_PRODUCTS_H
#define ZYNUM_DEVICE_PRODUCTS_H
#include <stdint.h>
#include <heteris_device_kernel.h>
#ifdef __cplusplus
extern "C" {
#endif

#define ZYNUM_DEVICE_PRODUCTS_ABI_VERSION 1u
#define ZYNUM_DEVICE_PRODUCTS_DIRECT 1u
#define ZYNUM_DEVICE_PRODUCTS_PAIRED 2u
#define ZYNUM_DEVICE_PRODUCTS_TRIPLE 3u
#define ZYNUM_DEVICE_PRODUCTS_STRIPED 1u
#define ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS 2u
#define ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED 3u
typedef int32_t zynum_device_products_status;
enum {
 ZYNUM_DEVICE_PRODUCTS_OK=0, ZYNUM_DEVICE_PRODUCTS_INVALID_ARGUMENT=1,
 ZYNUM_DEVICE_PRODUCTS_UNSUPPORTED=2, ZYNUM_DEVICE_PRODUCTS_VIEW_INVALID=3,
 ZYNUM_DEVICE_PRODUCTS_OVERFLOW=13
};

/* For each column of packed row-major FP64 panels, sum (weight*A)*B.
   TRIPLE also sums (weight*B)*C and (weight*B)*B, in that order. DIRECT
   and PAIRED require C bound to A. PAIRED requires width divisible by four.
   Split each row into two equal halves of interleaved real/imaginary
   pairs. For column j let k=(j+width/2) mod width. Output fields 0 and 1
   are sums of (weight*A[j])*B[k] and (weight*A[j])*B[k XOR 1]. For an
   even j, the sum of field 0 at j and j+1 and the difference of field 1
   at j and j+1 form the real and imaginary parts of a complex inner
   product with the A operand conjugated. Both directions are retained.
   The three panels are
   rows by width. Require rows>0, width=1..32, 1<=parts<=min(rows,65536).

   Binding order: A, B, C, temporary, output. Number distinct bindings
   consecutively from zero. Only read operands may share a binding.
   Temporary is an exact parts*fields*width array of doubles, overwritten
   before use. Output is fields*width doubles beginning at output_offset
   bytes within the output_bytes allocation, with a read-write grant
   for a subrange. Bind all other arrays at byte offset zero.

   STRIPED explicitly selects separately rounded FP64 multiplies and
   adds. Partial p visits rows p,p+parts,... in increasing order. A CTA
   of 256 threads sums the partials in stripes of 256, performs a full
   warp XOR reduction at distances 16,8,4,2,1, then adds the eight
   lane-zero results in warp order. The result is reproducible for a
   fixed part count. This policy differs from serial dot accumulation.
   CONTIGUOUS uses the same arithmetic and finish tree, but requires
   rows divisible by parts. Partial p visits the rows beginning at
   p * (rows/parts), in increasing order, for rows/parts elements.
   Only DIRECT and TRIPLE support CONTIGUOUS. Both policies use the
   same scratch and output layout; changing policy can change rounding.
   HERMITIAN_STRIPED requires DIRECT and even width 2..32, and retains
   the DIRECT scratch and output sizes. For adjacent real/imaginary
   pairs in A and B, it sums (weight*Ar)*Br + (weight*Ai)*Bi and
   (weight*Ar)*Bi - (weight*Ai)*Br, respectively, in interleaved output
   order. Each multiply, add and subtract is separately rounded in FP64;
   row stripes and the finish tree are identical to STRIPED. */
typedef struct zynum_device_products_desc_v1 {
 uint32_t abi_version, struct_size, rows, width, fields, parts, policy, reserved;
 uint32_t bindings[5], reserved_tail;
 double weight;
 uint64_t output_offset, output_bytes;
} zynum_device_products_desc_v1;

/* Supply two-element arrays for the manifests and invocations, distinct
   from each other and the descriptor. Submit both stages as one ordered
   Heteris sequence. Errors leave both arrays untouched. */
zynum_device_products_status zynum_device_products_f64_v1(
 const zynum_device_products_desc_v1 *,
 heteris_kernel_manifest_v1 *, heteris_kernel_invocation_v1 *);

#ifdef __cplusplus
}
#endif
#endif
