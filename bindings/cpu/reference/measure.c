/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "measure.h"
#include "suite.h"

#include <errno.h>
#include <inttypes.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

#ifdef ZYNUM_REFERENCE_OPENBLAS
#include <cblas.h>
#endif

static const uint64_t nanoseconds_per_second = UINT64_C(1000000000);

uint64_t reference_measure_now(void) {
#ifdef _WIN32
    static uint64_t frequency;
    LARGE_INTEGER counter;
    if (frequency == 0) {
        LARGE_INTEGER result;
        REFERENCE_CHECK(QueryPerformanceFrequency(&result) && result.QuadPart > 0);
        frequency = (uint64_t)result.QuadPart;
        REFERENCE_CHECK(frequency <= UINT64_MAX / nanoseconds_per_second);
    }
    REFERENCE_CHECK(QueryPerformanceCounter(&counter) && counter.QuadPart >= 0);
    const uint64_t ticks = (uint64_t)counter.QuadPart;
    const uint64_t seconds = ticks / frequency;
    const uint64_t nanos = (ticks % frequency) * nanoseconds_per_second / frequency;
#else
    struct timespec result;
    REFERENCE_CHECK(clock_gettime(CLOCK_MONOTONIC, &result) == 0);
    REFERENCE_CHECK(result.tv_sec >= 0 && result.tv_nsec >= 0 && result.tv_nsec < 1000000000L);
    const uint64_t seconds = (uint64_t)result.tv_sec;
    const uint64_t nanos = (uint64_t)result.tv_nsec;
#endif
    REFERENCE_CHECK(seconds <= (UINT64_MAX - nanos) / nanoseconds_per_second);
    return seconds * nanoseconds_per_second + nanos;
}

void reference_measure_case(const reference_measurement *run, const char *group,
                            const char *variant, int64_t m, int64_t n, int64_t k) {
    printf("case,%s,%s,%zu,%s,%" PRId64 ",%" PRId64 ",%" PRId64 "\n",
           group, run->backend == REFERENCE_ZYNUM ? "zynum" : "openblas",
           run->case_index, variant, m, n, k);
}

void reference_measure_sample(unsigned ordinal, uint64_t elapsed_ns, size_t calls,
                              size_t workspace_bytes) {
    REFERENCE_CHECK(elapsed_ns > 0 && calls > 0);
    printf("sample,%u,%" PRIu64 ",%zu,%zu\n", ordinal, elapsed_ns, calls, workspace_bytes);
}

static unsigned parse_count(const char *text, unsigned maximum) {
    REFERENCE_CHECK(text[0] != '\0' && text[strspn(text, "0123456789")] == '\0');
    char *end;
    errno = 0;
    const unsigned long value = strtoul(text, &end, 10);
    REFERENCE_CHECK(errno == 0 && *end == '\0' && value <= maximum);
    return (unsigned)value;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "Usage: cpu-measure <gemm|eigen> <zynum|openblas> <case-index> <samples>\n");
        return EXIT_FAILURE;
    }

    void (*measure)(const reference_measurement *);
    if (strcmp(argv[1], "gemm") == 0)
        measure = measure_dense;
    else if (strcmp(argv[1], "eigen") == 0)
        measure = measure_eigen;
    else {
        fprintf(stderr, "Unknown workload %s\n", argv[1]);
        return EXIT_FAILURE;
    }

    reference_backend backend;
    if (strcmp(argv[2], "zynum") == 0)
        backend = REFERENCE_ZYNUM;
    else if (strcmp(argv[2], "openblas") == 0)
        backend = REFERENCE_OPENBLAS;
    else {
        fprintf(stderr, "Unknown backend %s\n", argv[2]);
        return EXIT_FAILURE;
    }
    const reference_measurement run = {backend, parse_count(argv[3], 11), parse_count(argv[4], 64)};

#ifdef ZYNUM_REFERENCE_OPENBLAS
    if (backend == REFERENCE_OPENBLAS) {
        const char *config = openblas_get_config();
        REFERENCE_CHECK(config != NULL && strstr(config, "USE64BITINT") == NULL);
        openblas_set_num_threads(1);
        REFERENCE_CHECK(openblas_get_num_threads() == 1);
    }
#else
    if (backend == REFERENCE_OPENBLAS) {
        fprintf(stderr, "OpenBLAS must be selected at build time\n");
        return EXIT_FAILURE;
    }
#endif
    measure(&run);
#ifdef ZYNUM_REFERENCE_OPENBLAS
    if (backend == REFERENCE_OPENBLAS) REFERENCE_CHECK(openblas_get_num_threads() == 1);
#endif
    puts("pass");
    return fflush(stdout) == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
