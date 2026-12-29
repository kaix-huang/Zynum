/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

static int same_file(const char *path, const char *expected) {
    struct stat actual, wanted;
    return path && stat(path, &actual) == 0 && stat(expected, &wanted) == 0 &&
           actual.st_dev == wanted.st_dev && actual.st_ino == wanted.st_ino;
}

/* This executable loads no other math provider. Check provenance for each
 * published entry using the dynamic loader, including a second local open. */
int main(int argc, char **argv) {
    if (argc < 3) return 2;
    void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    void *again = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!handle || !again) {
        fprintf(stderr, "loading %s failed: %s\n", argv[1], dlerror());
        return 1;
    }
    for (int i = 2; i < argc; ++i) {
        void *symbol = dlsym(handle, argv[i]);
        Dl_info info;
        if (!symbol || symbol != dlsym(again, argv[i]) || !dladdr(symbol, &info) ||
            !same_file(info.dli_fname, argv[1])) {
            fprintf(stderr, "wrong symbol origin for %s\n", argv[i]);
            return 1;
        }
    }
    printf("Verified %d symbols in one shared library\n", argc - 2);
    /* Compatibility contexts and library workers live until process exit. */
    return 0;
}
