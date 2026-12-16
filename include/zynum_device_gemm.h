/* SPDX-License-Identifier: LGPL-3.0-or-later */
#ifndef ZYNUM_DEVICE_GEMM_H
#define ZYNUM_DEVICE_GEMM_H
#include <stdint.h>
#include <heteris_device_kernel.h>

#ifdef __cplusplus
extern "C" {
#endif
#define ZYNUM_DEVICE_GEMM_ABI_VERSION 1u
#define ZYNUM_DEVICE_GEMM_ORDERED_FMA 1u
#define ZYNUM_DEVICE_GEMM_FP64_MMA 2u
#define ZYNUM_DEVICE_GEMM_FP64_SPLIT 3u

typedef int32_t zynum_device_gemm_status;
enum {
 ZYNUM_DEVICE_GEMM_OK=0, ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT=1,
 ZYNUM_DEVICE_GEMM_UNSUPPORTED=2, ZYNUM_DEVICE_GEMM_VIEW_INVALID=3,
 ZYNUM_DEVICE_GEMM_INSUFFICIENT_CAPACITY=4, ZYNUM_DEVICE_GEMM_OVERFLOW=13
};

/* Column-major op(A)[m,k] * op(B)[k,n]. The entry point specifies
   the stored orientation. bindings and alignment are in A, B, C order.
   Number distinct resources consecutively from zero. A and B may share a
   read-only resource. C must be separate. When k or alpha is zero only C
   is used, with index 0. Zero-work requests need no bindings.
   An alignment is a guaranteed base-address alignment in bytes.
   c_bytes is the complete byte length of the logical C binding. */
typedef struct zynum_device_gemm_desc_v1 {
 uint32_t abi_version, struct_size, m, n, k, lda, ldb, ldc, policy, multiprocessors;
 uint32_t bindings[3], alignment[3];
 uint64_t c_bytes;
} zynum_device_gemm_desc_v1;

/* The planner owns no device resources. Submit these descriptors only with
   the matching trusted kernel image and the stated logical bindings.
   Inputs and outputs must refer to aligned, live, disjoint host objects.
   The invocation pointer may be null only when capacity is zero.
   A zero-work request writes count=0 and leaves the manifest and array intact.
   INSUFFICIENT_CAPACITY writes the required count and leaves the manifest and
   array intact. Other errors leave every output untouched. A successful
   nonempty plan fills one manifest and exactly count invocations. */
zynum_device_gemm_status zynum_device_gemm_f32_v1(
 const zynum_device_gemm_desc_v1 *, float alpha, float beta,
 heteris_kernel_manifest_v1 *, heteris_kernel_invocation_v1 *, uint32_t capacity,
 uint32_t *count);
zynum_device_gemm_status zynum_device_gemm_f64_v1(
 const zynum_device_gemm_desc_v1 *, double alpha, double beta,
 heteris_kernel_manifest_v1 *, heteris_kernel_invocation_v1 *, uint32_t capacity,
 uint32_t *count);

/* Ordered binary64 products. TN stores A[k,m], B[k,n]. NT stores
   A[m,k], B[n,k]. Use the same pointers and strides over row-major
   scientific panels to compute rotations and Grams without a transpose. */
zynum_device_gemm_status zynum_device_gemm_tn_f64_v1(
 const zynum_device_gemm_desc_v1 *, double alpha, double beta,
 heteris_kernel_manifest_v1 *, heteris_kernel_invocation_v1 *, uint32_t capacity,
 uint32_t *count);
zynum_device_gemm_status zynum_device_gemm_nt_f64_v1(
 const zynum_device_gemm_desc_v1 *, double alpha, double beta,
 heteris_kernel_manifest_v1 *, heteris_kernel_invocation_v1 *, uint32_t capacity,
 uint32_t *count);

/* Explicit FP64_SPLIT policy for active NT products, 1 <= m,n <= 64,
   k >= 8. Four-term matrix instructions and a fixed reduction tree can
   round differently from ORDERED_FMA. Provide a distinct workspace at
   workspace_binding (the next index), exactly workspace_bytes long.
   Submit both stages in order on one stream. The first overwrites the
   workspace, the second reads it and applies alpha and beta once.
   Both host objects must be live, aligned and disjoint. On error the
   output is unchanged. No workspace or device resource is allocated. */
typedef struct zynum_device_gemm_split_plan_v1 {
 uint64_t workspace_bytes;
 uint32_t workspace_binding, workspace_alignment, parts, reserved;
 heteris_kernel_manifest_v1 partials, merge;
 heteris_kernel_invocation_v1 partials_call, merge_call;
} zynum_device_gemm_split_plan_v1;
zynum_device_gemm_status zynum_device_gemm_nt_split_f64_v1(
 const zynum_device_gemm_desc_v1 *, double alpha, double beta,
 zynum_device_gemm_split_plan_v1 *);

#ifdef __cplusplus
}
#endif
#endif
