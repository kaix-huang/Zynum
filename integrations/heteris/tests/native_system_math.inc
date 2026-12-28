/* SPDX-License-Identifier: LGPL-3.0-or-later */
#if defined(__APPLE__) && defined(__aarch64__) && defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__)
#include <dlfcn.h>
#include <math.h>

/* A private extern in a static archive can still replace a host symbol.
 * Compare addresses to avoid constant folding or a coincidental value match. */
static void check_system_math(void) {
    void *system_lib = dlopen("/usr/lib/libSystem.B.dylib", RTLD_NOW | RTLD_LOCAL);
    assert(system_lib != NULL);
    const char *names[] = {"cos", "sin", "exp", "log"};
    double (*const functions[])(double) = {cos, sin, exp, log};
    for (size_t i = 0; i < sizeof functions / sizeof functions[0]; ++i) {
        assert((const void *)functions[i] == dlsym(system_lib, names[i]));
    }
    assert(dlclose(system_lib) == 0);
}
#else
static void check_system_math(void) {}
#endif
