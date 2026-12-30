# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

include("${CMAKE_CURRENT_LIST_DIR}/ZynumSDKTargets.cmake")
_zynum_sdk_targets(ZynumLAPACKE LAPACKE
    LP64
    INCLUDES zynum/lapacke
    HEADERS zynum/lapacke/lapacke.h zynum/lapacke/abi_manifest.json
    HEADER_DIGESTS @ZYNUM_HEADER_DIGESTS@
    @ZYNUM_MACOS_DEPLOYMENT_TARGET@
    TARGET_MANIFEST zynum/lapacke/abi_manifest.json
    PROPERTIES ZYNUM_LAPACKE_INTEGER_BITS 32 ZYNUM_LAPACKE_FACTOR_REUSE 1)
