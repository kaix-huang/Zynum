# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

include("${CMAKE_CURRENT_LIST_DIR}/ZynumSDKTargets.cmake")
_zynum_sdk_targets(ZynumSparseILP64 SPARSE_ILP64
    ILP64
    INCLUDES zynum/sparse/ilp64 .
    HEADERS zynum/sparse/ilp64/mkl_spblas.h zynum/sparse/ilp64/abi_manifest.json
    HEADER_DIGESTS @ZYNUM_HEADER_DIGESTS@
    @ZYNUM_MACOS_DEPLOYMENT_TARGET@
    TARGET_MANIFEST zynum/sparse/ilp64/abi_manifest.json
    COMPILE_DEFINITIONS MKL_ILP64
    PROPERTIES ZYNUM_SPARSE_ABI 1 ZYNUM_SPARSE_INTEGER_BITS 64
               ZYNUM_SPARSE_PROFILE sparse.csr-csc.mv-mm.ilp64-v1)
