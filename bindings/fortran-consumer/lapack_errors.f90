! Copyright (C) 2026 Zynum contributors
! SPDX-License-Identifier: LGPL-3.0-or-later
!
! These argument failures exercise Zynum's returning error policy.
! An external provider's XERBLA may stop the process instead.
program lapack_errors
  use, intrinsic :: iso_fortran_env, only: real64
  implicit none
  integer, parameter :: dp = real64
  integer :: info, ipiv(2), rank, iwork(128)
  real(dp) :: a(2, 2), b(2), d(2), e(1), w(2), work(128), u(2, 2), vt(2, 2)
  complex(dp) :: z(2, 2), zb(2), cwork(128)
  external :: dgesv, dpotrf, zpotrf, dstev, dgelsd, dgesvd, dsyevd, zheev
  external :: dgetrf, zgetrf, dgetrs, zgetrs, dpotrs, zpotrs

  a = 7
  b = 8
  d = 9
  e = 10
  z = (11, 12)
  zb = (13, 14)
  ipiv = -1

  call dgesv(2, 1, a, 1, ipiv, b, 2, info)
  if (info /= -4) error stop 'DGESV LDA'
  call dpotrf('X', 2, a, 2, info)
  if (info /= -1) error stop 'DPOTRF UPLO'
  call zpotrf('L', -1, z, 2, info)
  if (info /= -2) error stop 'ZPOTRF N'
  call dstev('N', 2, d, e, a, 0, work, info)
  if (info /= -6) error stop 'DSTEV LDZ'
  call dgelsd(2, 2, 1, a, 2, b, 2, w, -1.0_dp, rank, work, 0, iwork, info)
  if (info /= -12) error stop 'DGELSD LWORK'
  call dgesvd('O', 'O', 2, 2, a, 2, w, u, 2, vt, 2, work, 128, info)
  if (info /= -2) error stop 'DGESVD JOBVT'
  call dgesvd('S', 'S', 2, 2, a, 2, w, u, 2, vt, 2, work, 0, info)
  if (info /= -13) error stop 'DGESVD LWORK'
  call dsyevd('V', 'L', 2, a, 2, w, work, 128, iwork, 1, info)
  if (info /= -10) error stop 'DSYEVD LIWORK'
  call zheev('N', 'U', 2, z, 2, w, cwork, 0, work, info)
  if (info /= -8) error stop 'ZHEEV LWORK'
  call dgetrf(-1, 2, a, 2, ipiv, info)
  if (info /= -1) error stop 'DGETRF M'
  call zgetrf(2, 2, z, 1, ipiv, info)
  if (info /= -4) error stop 'ZGETRF LDA'
  call dgetrs('X', 2, 1, a, 2, ipiv, b, 2, info)
  if (info /= -1) error stop 'DGETRS TRANS'
  call zgetrs('C', 2, 1, z, 2, ipiv, zb, 1, info)
  if (info /= -8) error stop 'ZGETRS LDB'
  call dpotrs('U', 2, -1, a, 2, b, 2, info)
  if (info /= -3) error stop 'DPOTRS NRHS'
  call zpotrs('L', 2, 1, z, 1, zb, 2, info)
  if (info /= -5) error stop 'ZPOTRS LDA'

  ! Single-character selectors still pass a native GNU hidden length.
  ! Empty column-major work returns without reading the invalid pivots.
  call dgetrs('N', 2, 0, a, 2, ipiv, b, 2, info)
  if (info /= 0) error stop 'DGETRS empty RHS'
  call zpotrs('L', 0, 1, z, 2, zb, 2, info)
  if (info /= 0) error stop 'ZPOTRS empty N'
  if (any(a /= 7) .or. any(b /= 8) .or. any(d /= 9) .or. any(e /= 10)) error stop 'real input changed'
  if (any(ipiv /= -1) .or. any(z /= (11, 12)) .or. any(zb /= (13, 14))) error stop 'pivot or complex input changed'
end program lapack_errors
