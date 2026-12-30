! Copyright (C) 2026 Zynum contributors
! SPDX-License-Identifier: LGPL-3.0-or-later
!
! This mismatched 64-bit integer LAPACK call must fail to compile.
program reject_int8
  use, intrinsic :: iso_c_binding, only: c_int64_t, c_double
  use zynum_lapack_fortran, only: dgesv
  implicit none
  integer(c_int64_t) :: n, nrhs, lda, ldb, ipiv(1), info
  real(c_double) :: a(1,1), b(1,1)
  n = 1
  nrhs = 1
  lda = 1
  ldb = 1
  call dgesv(n, nrhs, a, lda, ipiv, b, ldb, info)
end program reject_int8
