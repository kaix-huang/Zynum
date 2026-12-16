/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#ifndef ZYNUM_REFERENCE_MEASURE_H
#define ZYNUM_REFERENCE_MEASURE_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    REFERENCE_ZYNUM,
    REFERENCE_OPENBLAS,
} reference_backend;

typedef struct {
    reference_backend backend;
    size_t case_index;
    unsigned samples;
} reference_measurement;

void measure_dense(const reference_measurement *run);
void measure_eigen(const reference_measurement *run);

uint64_t reference_measure_now(void);
void reference_measure_case(const reference_measurement *run, const char *group,
                            const char *variant, int64_t m, int64_t n, int64_t k);
void reference_measure_sample(unsigned ordinal, uint64_t elapsed_ns, size_t calls,
                              size_t workspace_bytes);

#endif
