# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

include("${CMAKE_CURRENT_LIST_DIR}/ZynumSDKTargets.cmake")
_zynum_sdk_targets(ZynumStandard STANDARD
    LP64
    INCLUDES zynum/standard .
    HEADERS zynum/standard/cblas.h zynum/standard/blas.h zynum/standard/blas.f90
            zynum/standard/lapacke.h zynum/standard/lapack.f90
            zynum/standard/fftw3.h zynum/standard/fftw3.f03
            zynum/standard/mkl_spblas.h zynum/standard/abi_manifest.json
    HEADER_DIGESTS @ZYNUM_HEADER_DIGESTS@
    @ZYNUM_MACOS_DEPLOYMENT_TARGET@
    TARGET_MANIFEST zynum/standard/abi_manifest.json
    PROPERTIES ZYNUM_BLAS_ABI 1 ZYNUM_BLAS_INTEGER_BITS 32 ZYNUM_CBLAS_INDEX_TYPE size_t
               ZYNUM_STANDARD_GEMM_CONCURRENT 1
               ZYNUM_LAPACKE_ABI 1 ZYNUM_LAPACKE_INTEGER_BITS 32 ZYNUM_LAPACKE_FACTOR_REUSE 1
               ZYNUM_FFTW_ABI 1
               ZYNUM_LAPACK_FORTRAN_PROFILE lapack.gnu.lp64-v1
               ZYNUM_FFTW_PROFILE fftw3.f64.serial-v1
               ZYNUM_SPARSE_ABI 1 ZYNUM_SPARSE_INTEGER_BITS 32
               ZYNUM_SPARSE_PROFILE sparse.csr-csc.mv-mm.lp64-v1
               ZYNUM_SPARSE_EXPLICIT64 1)
