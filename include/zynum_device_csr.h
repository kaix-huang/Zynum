/* SPDX-License-Identifier: LGPL-3.0-or-later */
#ifndef ZYNUM_DEVICE_CSR_H
#define ZYNUM_DEVICE_CSR_H

#include <stddef.h>
#include <stdint.h>
#include <heteris_device_kernel.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZYNUM_DEVICE_CSR_ABI_VERSION 1u
#define ZYNUM_DEVICE_CSR_PRODUCT 1u
#define ZYNUM_DEVICE_CSR_SCALED 2u
#define ZYNUM_DEVICE_CSR_ADD 3u
#define ZYNUM_DEVICE_CSR_CHEBYSHEV 4u
#define ZYNUM_DEVICE_CSR_ADD_BLOCK8 5u
#define ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8 6u

typedef int32_t zynum_device_csr_status;
enum {
 ZYNUM_DEVICE_CSR_OK=0, ZYNUM_DEVICE_CSR_INVALID_ARGUMENT=1,
 ZYNUM_DEVICE_CSR_UNSUPPORTED=2, ZYNUM_DEVICE_CSR_VIEW_INVALID=3,
 ZYNUM_DEVICE_CSR_OVERFLOW=13
};

/* Apply a zero-based sparse matrix to packed row-major FP64 panels.
   rows and columns describe the sparse operator. width is the number
   of independent real right-hand sides (1..32). Both extents, width and
   entries must be positive. Input order and repeated indices are preserved.

   For operations 1..4, group_rows=1 uses ordinary CSR. With group_rows=8,
   each group of eight rows has exactly the same ordered indices.
   Store each index stream once.
   entries counts STORED indices, offset_count = rows / group_rows + 1,
   index_count = entries. Keep all entries * group_rows weights in their
   original CSR row order. For a group with begin b and length n, the
   weights of local row j start at b * group_rows + j * n.

   ADD_BLOCK8 and CHEBYSHEV_BLOCK8 take a 1-by-8 block CSR matrix.
   group_rows must be 1. rows and columns are scalar dimensions. entries
   counts blocks, row offsets count blocks and each stored index q denotes
   columns 8*q through 8*q+7 (all eight must exist). Block k uses values
   8*k through 8*k+7 in that order. No sorting, padding or merging occurs.
   Width must be 1, 2, 4, 8, 16 or 32. These two operations require 16-byte
   alignment of FP64 device buffers and their byte offsets.

   Buffer order is row offsets (u32), indices (u32), values, X, Y, optional
   scale or initial panel, optional previous panel. Y is always distinct.
   Number distinct bindings consecutively from zero. Only read operands
   may share a binding. Offsets are bytes. For absent operands pass
   HETERIS_KERNEL_NO_BINDING and offset zero. output_bytes is the length
   of the entire Y binding, including any unused prefix and suffix. */
typedef struct zynum_device_csr_desc_v1 {
 uint32_t abi_version, struct_size, rows, columns, entries, width, group_rows, operation;
 uint32_t bindings[7], reserved;
 uint64_t offsets[7], output_bytes;
} zynum_device_csr_desc_v1;

/* One invocation, without an intermediate dense conversion. Each lane
   accumulates FMA in storage order, starting from positive zero for
   PRODUCT and SCALED or from the initial panel for ADD and CHEBYSHEV.
   SCALED multiplies each completed row by its own scale after adding +0.
   CHEBYSHEV writes 2 * sum - previous with separate rounding. ADD and
   CHEBYSHEV accept group_rows=1. The BLOCK8 variants perform the same
   arithmetic as their scalar counterparts. No device access during planning.

   Provide disjoint, naturally aligned, live host objects, with the stated
   counts readable at row_offsets and indices. The exact validated arrays
   must back the two immutable device views for the entire plan lifetime.
   Heteris validates the grants and backing extents at submission. On error
   both output descriptors are unchanged. */
zynum_device_csr_status zynum_device_csr_f64_v1(
 const zynum_device_csr_desc_v1 *,
 const uint32_t *row_offsets, size_t offset_count,
 const uint32_t *indices, size_t index_count,
 heteris_kernel_manifest_v1 *, heteris_kernel_invocation_v1 *);

#ifdef __cplusplus
}
#endif
#endif
