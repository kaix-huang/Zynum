# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

include("${CMAKE_CURRENT_LIST_DIR}/ZynumSDKTargets.cmake")
_zynum_sdk_targets(ZynumSparse SPARSE
    LP64
    INCLUDES zynum/sparse .
    HEADERS zynum/sparse/mkl_spblas.h zynum/sparse/abi_manifest.json
    HEADER_DIGESTS @ZYNUM_HEADER_DIGESTS@
    @ZYNUM_MACOS_DEPLOYMENT_TARGET@
    TARGET_MANIFEST zynum/sparse/abi_manifest.json
    PROPERTIES ZYNUM_SPARSE_INTEGER_BITS 32 ZYNUM_SPARSE_PROFILE sparse.csr-csc.mv-mm.lp64-v1
               ZYNUM_SPARSE_EXPLICIT64 1)
