# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

include("${CMAKE_CURRENT_LIST_DIR}/ZynumSDKTargets.cmake")
_zynum_sdk_targets(ZynumFFTW FFTW
    INCLUDES zynum/fftw
    HEADERS zynum/fftw/fftw3.h zynum/fftw/fftw3.f03 zynum/fftw/abi_manifest.json
    HEADER_DIGESTS @ZYNUM_HEADER_DIGESTS@
    @ZYNUM_MACOS_DEPLOYMENT_TARGET@
    TARGET_MANIFEST zynum/fftw/abi_manifest.json
    PROPERTIES ZYNUM_FFTW_PROFILE fftw3.f64.serial-v1)
