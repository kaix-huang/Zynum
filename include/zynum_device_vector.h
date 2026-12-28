/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */
#ifndef ZYNUM_DEVICE_VECTOR_H
#define ZYNUM_DEVICE_VECTOR_H

#include <stdint.h>
#include <heteris_device_kernel.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZYNUM_DEVICE_VECTOR_ABI_VERSION 1u
#define ZYNUM_DEVICE_VECTOR_SUBTRACT_SCALED 1u
#define ZYNUM_DEVICE_VECTOR_DIVIDE 2u

typedef int32_t zynum_device_vector_status;
enum {
    ZYNUM_DEVICE_VECTOR_OK = 0,
    ZYNUM_DEVICE_VECTOR_INVALID_ARGUMENT = 1,
    ZYNUM_DEVICE_VECTOR_UNSUPPORTED = 2,
    ZYNUM_DEVICE_VECTOR_OVERFLOW = 13
};

typedef struct zynum_device_vector_desc_v1 {
    uint32_t abi_version, struct_size, operation, reserved;
    uint64_t count;
} zynum_device_vector_desc_v1;

/* Packed IEEE FP64 vectors and one device-resident FP64 scalar.
   SUBTRACT_SCALED: Y[i] = fma(-s[0], X[i], Y[i]).
   Bindings in order: Y (read-write), X (read), s (read).
   DIVIDE: Y[i] = Y[i] / s[0], rounded to nearest, ties to even.
   Bindings in order: Y (read-write), s (read).
   All binding regions must be distinct and correctly aligned. Vector regions
   have exactly count elements, scalar has exactly one element. The caller
   owns storage, ensures a finite scalar (nonzero for division) and checks
   data/results if required. The planner never reads device data. Count must
   be positive and fit CUDA's one-dimensional grid. Reserved must be zero.
   On an error the descriptor and output objects are unchanged. */
zynum_device_vector_status zynum_device_vector_f64_v1(
    const zynum_device_vector_desc_v1 *,
    heteris_kernel_manifest_v1 *,
    heteris_kernel_invocation_v1 *);

#ifdef __cplusplus
}
#endif
#endif
