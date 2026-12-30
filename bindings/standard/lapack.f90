! Copyright (C) 2026 Zynum contributors
! SPDX-License-Identifier: LGPL-3.0-or-later
!
! Optional GNU Fortran 8+ interface for the Zynum LP64 LAPACK subset.
! These are ordinary external procedures using the native GNU Fortran ABI,
! including trailing hidden CHARACTER lengths. Integer arguments and results
! use INTEGER(C_INT) regardless of the caller's default integer kind.
! Matrices use column-major leading dimensions, and arrays are assumed-size.
! Pass contiguous storage and query workspace from the selected provider.
module zynum_lapack_fortran
  use, intrinsic :: iso_c_binding, only: c_int, c_double, c_double_complex
  implicit none
  private
  public :: dgesv, dpotrf, zpotrf, dstev, dgesvd, dgelsd, dsyevd, zheev
  public :: dgetrf, zgetrf, dgetrs, zgetrs, dpotrs, zpotrs

  ! Mutable data uses INTENT(INOUT) because a query, quick return or scalar
  ! argument error may leave it unchanged. INFO is defined on normal return.
  interface
    subroutine dgesv(n, nrhs, a, lda, ipiv, b, ldb, info)
      import :: c_int, c_double
      integer(c_int), intent(in) :: n, nrhs, lda, ldb
      real(c_double), intent(inout) :: a(lda,*), b(ldb,*)
      integer(c_int), intent(inout) :: ipiv(*)
      integer(c_int), intent(out) :: info
    end subroutine dgesv

    subroutine dpotrf(uplo, n, a, lda, info)
      import :: c_int, c_double
      character(len=1), intent(in) :: uplo
      integer(c_int), intent(in) :: n, lda
      real(c_double), intent(inout) :: a(lda,*)
      integer(c_int), intent(out) :: info
    end subroutine dpotrf

    subroutine zpotrf(uplo, n, a, lda, info)
      import :: c_int, c_double_complex
      character(len=1), intent(in) :: uplo
      integer(c_int), intent(in) :: n, lda
      complex(c_double_complex), intent(inout) :: a(lda,*)
      integer(c_int), intent(out) :: info
    end subroutine zpotrf

    subroutine dgetrf(m, n, a, lda, ipiv, info)
      import :: c_int, c_double
      integer(c_int), intent(in) :: m, n, lda
      real(c_double), intent(inout) :: a(lda,*)
      integer(c_int), intent(inout) :: ipiv(*)
      integer(c_int), intent(out) :: info
    end subroutine dgetrf

    subroutine dgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb, info)
      import :: c_int, c_double
      character(len=1), intent(in) :: trans
      integer(c_int), intent(in) :: n, nrhs, lda, ldb, ipiv(*)
      real(c_double), intent(in) :: a(lda,*)
      real(c_double), intent(inout) :: b(ldb,*)
      integer(c_int), intent(out) :: info
    end subroutine dgetrs

    subroutine dpotrs(uplo, n, nrhs, a, lda, b, ldb, info)
      import :: c_int, c_double
      character(len=1), intent(in) :: uplo
      integer(c_int), intent(in) :: n, nrhs, lda, ldb
      real(c_double), intent(in) :: a(lda,*)
      real(c_double), intent(inout) :: b(ldb,*)
      integer(c_int), intent(out) :: info
    end subroutine dpotrs

    subroutine zgetrf(m, n, a, lda, ipiv, info)
      import :: c_int, c_double_complex
      integer(c_int), intent(in) :: m, n, lda
      complex(c_double_complex), intent(inout) :: a(lda,*)
      integer(c_int), intent(inout) :: ipiv(*)
      integer(c_int), intent(out) :: info
    end subroutine zgetrf

    subroutine zgetrs(trans, n, nrhs, a, lda, ipiv, b, ldb, info)
      import :: c_int, c_double_complex
      character(len=1), intent(in) :: trans
      integer(c_int), intent(in) :: n, nrhs, lda, ldb, ipiv(*)
      complex(c_double_complex), intent(in) :: a(lda,*)
      complex(c_double_complex), intent(inout) :: b(ldb,*)
      integer(c_int), intent(out) :: info
    end subroutine zgetrs

    subroutine zpotrs(uplo, n, nrhs, a, lda, b, ldb, info)
      import :: c_int, c_double_complex
      character(len=1), intent(in) :: uplo
      integer(c_int), intent(in) :: n, nrhs, lda, ldb
      complex(c_double_complex), intent(in) :: a(lda,*)
      complex(c_double_complex), intent(inout) :: b(ldb,*)
      integer(c_int), intent(out) :: info
    end subroutine zpotrs

    subroutine dstev(jobz, n, d, e, z, ldz, work, info)
      import :: c_int, c_double
      character(len=1), intent(in) :: jobz
      integer(c_int), intent(in) :: n, ldz
      real(c_double), intent(inout) :: d(*), e(*), z(ldz,*), work(*)
      integer(c_int), intent(out) :: info
    end subroutine dstev

    subroutine dgesvd(jobu, jobvt, m, n, a, lda, s, u, ldu, vt, ldvt, work, lwork, info)
      import :: c_int, c_double
      character(len=1), intent(in) :: jobu, jobvt
      integer(c_int), intent(in) :: m, n, lda, ldu, ldvt, lwork
      real(c_double), intent(inout) :: a(lda,*), s(*), u(ldu,*), vt(ldvt,*), work(*)
      integer(c_int), intent(out) :: info
    end subroutine dgesvd

    subroutine dgelsd(m, n, nrhs, a, lda, b, ldb, s, rcond, rank, work, lwork, iwork, info)
      import :: c_int, c_double
      integer(c_int), intent(in) :: m, n, nrhs, lda, ldb, lwork
      real(c_double), intent(in) :: rcond
      real(c_double), intent(inout) :: a(lda,*), b(ldb,*), s(*), work(*)
      integer(c_int), intent(inout) :: rank, iwork(*)
      integer(c_int), intent(out) :: info
    end subroutine dgelsd

    subroutine dsyevd(jobz, uplo, n, a, lda, w, work, lwork, iwork, liwork, info)
      import :: c_int, c_double
      character(len=1), intent(in) :: jobz, uplo
      integer(c_int), intent(in) :: n, lda, lwork, liwork
      real(c_double), intent(inout) :: a(lda,*), w(*), work(*)
      integer(c_int), intent(inout) :: iwork(*)
      integer(c_int), intent(out) :: info
    end subroutine dsyevd

    subroutine zheev(jobz, uplo, n, a, lda, w, work, lwork, rwork, info)
      import :: c_int, c_double, c_double_complex
      character(len=1), intent(in) :: jobz, uplo
      integer(c_int), intent(in) :: n, lda, lwork
      complex(c_double_complex), intent(inout) :: a(lda,*), work(*)
      real(c_double), intent(inout) :: w(*), rwork(*)
      integer(c_int), intent(out) :: info
    end subroutine zheev
  end interface
end module zynum_lapack_fortran
