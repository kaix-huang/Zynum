# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

include("${CMAKE_CURRENT_LIST_DIR}/ZynumSDKTargets.cmake")
_zynum_sdk_targets(ZynumBLAS BLAS
    PORTABLE PORTABLE_TARGET "@ZYNUM_TARGET@" UNVERSIONED LP64
    @ZYNUM_MACOS_DEPLOYMENT_TARGET@
    INCLUDES zynum/blas .
    HEADERS zynum/blas/cblas.h zynum/blas/blas.h
            zynum/blas/blas.f90 zynum/blas/abi_manifest.json
    HEADER_DIGESTS @ZYNUM_HEADER_DIGESTS@
    PROPERTIES ZYNUM_BLAS_INTEGER_BITS 32 ZYNUM_CBLAS_INDEX_TYPE size_t)
