# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

include("${CMAKE_CURRENT_LIST_DIR}/ZynumSDKTargets.cmake")
_zynum_sdk_targets(ZynumCPU CPU
    PORTABLE PORTABLE_TARGET "@ZYNUM_TARGET@" EXPLICIT
    @ZYNUM_MACOS_DEPLOYMENT_TARGET@
    INCLUDES .
    HEADERS zynum/cpu.h zynum/dense.h zynum/fourier.h zynum/grid.h
            zynum/sparse.h zynum/spectral.h zynum/status.h zynum/views.h
    HEADER_DIGESTS @ZYNUM_HEADER_DIGESTS@
    PROPERTIES ZYNUM_CPU_CSR_ABI 1)
