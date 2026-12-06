/* Copyright (C) 2026 Zynum contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later */

#include "suite.h"

int main(void) {
    verify_dense();
    verify_eigen();
    verify_grid_spectral();
    puts("Zynum CPU reference checks passed");
    return EXIT_SUCCESS;
}
