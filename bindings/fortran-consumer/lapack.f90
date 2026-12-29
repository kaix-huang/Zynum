! Copyright (C) 2026 Zynum contributors
! SPDX-License-Identifier: LGPL-3.0-or-later
program lapack_consumer
  use, intrinsic :: iso_c_binding, only: c_int, c_double, c_double_complex
  implicit none
  integer, parameter :: dp = c_double
  real(dp), parameter :: tol = 2e-10_dp, guard = -777.0_dp
  complex(c_double_complex), parameter :: zguard = (-777.0_dp, 333.0_dp)
  real(dp), parameter :: eye(3,3) = reshape([1.0_dp,0.0_dp,0.0_dp, &
    0.0_dp,1.0_dp,0.0_dp,0.0_dp,0.0_dp,1.0_dp], [3,3])
  external :: dgesv, dpotrf, zpotrf, dstev, dgesvd, dsyevd, zheev, dgelsd

  call solve()
  call cholesky()
  call complex_cholesky()
  call tridiagonal()
  call singular_values()
  call symmetric_eigen()
  call hermitian_eigen()
  call least_squares()
  print '(a)', 'LAPACK Fortran consumer passed'

contains
  subroutine require(ok, label)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: label
    if (.not. ok) then
      print '(a)', 'failed: '//label
      stop 1
    end if
  end subroutine
  integer(c_int) function work_size(query)
    real(dp), intent(in) :: query
    call require(query >= 1 .and. query <= 1000000, 'real workspace query')
    work_size = ceiling(query, kind=c_int)
  end function
  subroutine real_eigen(original, z, w)
    real(dp), intent(in) :: original(3,3), z(:,:), w(3)
    call require(all(w(2:3)>=w(1:2)), 'ordered eigenvalues')
    call require(maxval(abs(matmul(original,z)-z*spread(w,1,3)))<tol, 'eigen residual')
    call require(maxval(abs(matmul(transpose(z),z)-eye))<tol, 'orthogonal eigenvectors')
  end subroutine

  subroutine solve()
    integer(c_int), parameter :: n=3, nrhs=2, lda=5, ldb=6
    real(dp) :: a(lda,n), b(ldb,nrhs), original(n,n), x(n,nrhs), rhs(n,nrhs)
    integer(c_int) :: ipiv(n), info
    original = reshape([0.0_dp,2.0_dp,1.0_dp, 3.0_dp,-1.0_dp,2.0_dp, &
      1.0_dp,1.0_dp,4.0_dp], [n,n])
    x = reshape([1.0_dp,-2.0_dp,3.0_dp, -1.0_dp,4.0_dp,2.0_dp], [n,nrhs])
    rhs = matmul(original,x)
    a=guard; b=guard
    a(1:n,:)=original; b(1:n,:)=rhs
    call dgesv(n,nrhs,a,lda,ipiv,b,ldb,info)
    call require(info==0, 'dgesv info')
    call require(all(ipiv>=1 .and. ipiv<=n), 'dgesv pivots')
    call require(maxval(abs(b(1:n,:)-x))<tol, 'dgesv solution')
    call require(maxval(abs(matmul(original,b(1:n,:))-rhs))<tol, 'dgesv residual')
    call require(all(a(n+1:,:)==guard).and.all(b(n+1:,:)==guard), 'dgesv padding')
    a=guard
    a(1:n,:)=eye
    a(2,2)=0
    call dgesv(n,nrhs,a,lda,ipiv,b,ldb,info)
    call require(info==2, 'dgesv singular info')
  end subroutine

  subroutine cholesky()
    integer(c_int), parameter :: n=3, lda=5
    real(dp) :: a(lda,n), l(n,n), original(n,n)
    integer(c_int) :: info
    integer :: j
    l=0
    l(:,1)=[2.0_dp,0.5_dp,-1.0_dp]
    l(2:3,2)=[1.5_dp,0.75_dp]
    l(3,3)=3
    original=matmul(l,transpose(l))
    a=guard
    do j=1,n
      a(j:n,j)=original(j:n,j)
    end do
    call dpotrf('L',n,a,lda,info)
    call require(info==0, 'dpotrf info')
    do j=1,n
      call require(maxval(abs(a(j:n,j)-l(j:n,j)))<tol, 'dpotrf factor')
      call require(all(a(1:j-1,j)==guard), 'dpotrf triangle')
    end do
    call require(all(a(n+1:,:)==guard), 'dpotrf padding')
    a(1:n,:)=eye
    a(2,2)=-1
    call dpotrf('L',n,a,lda,info)
    call require(info==2, 'dpotrf non-positive-definite info')
  end subroutine
  subroutine complex_cholesky()
    integer(c_int), parameter :: n=3, lda=5
    complex(c_double_complex) :: a(lda,n), u(n,n), original(n,n)
    integer(c_int) :: info
    integer :: j
    u=0
    u(1,:)=[(2.0_dp,0.0_dp),(0.5_dp,-1.0_dp),(0.25_dp,0.5_dp)]
    u(2,2:3)=[(1.5_dp,0.0_dp),(-0.75_dp,0.25_dp)]
    u(3,3)=3
    original=matmul(conjg(transpose(u)),u)
    a=zguard
    do j=1,n
      a(1:j,j)=original(1:j,j)
    end do
    call zpotrf('U',n,a,lda,info)
    call require(info==0, 'zpotrf info')
    do j=1,n
      call require(maxval(abs(a(1:j,j)-u(1:j,j)))<tol, 'zpotrf factor')
      call require(all(a(j+1:n,j)==zguard), 'zpotrf triangle')
    end do
    call require(all(a(n+1:,:)==zguard), 'zpotrf padding')
  end subroutine
  subroutine tridiagonal()
    integer(c_int), parameter :: n=3, ldz=5
    real(dp) :: d(n), e(n-1), z(ldz,n), work(2*n-2), original(n,n)
    integer(c_int) :: info
    d=[2.0_dp,3.0_dp,4.0_dp]
    e=[0.5_dp,-0.75_dp]
    original=reshape([d(1),e(1),0.0_dp, e(1),d(2),e(2), 0.0_dp,e(2),d(3)], [n,n])
    z=guard
    call dstev('V',n,d,e,z,ldz,work,info)
    call require(info==0, 'dstev info')
    call real_eigen(original,z(1:n,:),d)
    call require(all(z(n+1:,:)==guard), 'dstev padding')
  end subroutine

  subroutine singular_values()
    integer(c_int), parameter :: m=4, n=3, lda=6, ldu=7, ldvt=5
    real(dp) :: a(lda,n), original(m,n), s(n), u(ldu,n), vt(ldvt,n), q(1)
    real(dp), allocatable :: work(:)
    integer(c_int) :: info, lwork
    original=reshape([1.0_dp,2.0_dp,0.0_dp,1.0_dp, 0.0_dp,1.0_dp,2.0_dp,-1.0_dp, &
      2.0_dp,0.0_dp,-1.0_dp,3.0_dp], [m,n])
    a=guard; a(1:m,:)=original; u=guard; vt=guard; q=-1
    call dgesvd('S','S',m,n,a,lda,s,u,ldu,vt,ldvt,q,-1_c_int,info)
    call require(info==0, 'dgesvd workspace query')
    lwork=work_size(q(1))
    allocate(work(lwork))
    a=guard; a(1:m,:)=original; u=guard; vt=guard
    call dgesvd('S','S',m,n,a,lda,s,u,ldu,vt,ldvt,work,lwork,info)
    call require(info==0, 'dgesvd info')
    call require(all(s>=0).and.all(s(1:n-1)>=s(2:n)), 'dgesvd singular values')
    call require(maxval(abs(matmul(u(1:m,:)*spread(s,1,m),vt(1:n,:))-original))<tol, 'dgesvd residual')
    call require(maxval(abs(matmul(transpose(u(1:m,:)),u(1:m,:))-eye))<tol, 'dgesvd orthogonal U')
    call require(maxval(abs(matmul(vt(1:n,:),transpose(vt(1:n,:)))-eye))<tol, 'dgesvd orthogonal VT')
    call require(all(a(m+1:,:)==guard).and.all(u(m+1:,:)==guard).and.all(vt(n+1:,:)==guard), 'dgesvd padding')
  end subroutine
  subroutine symmetric_eigen()
    integer(c_int), parameter :: n=3, lda=5
    real(dp) :: a(lda,n), original(n,n), w(n), q(1)
    integer(c_int) :: iq(1), info, lwork, liwork
    real(dp), allocatable :: work(:)
    integer(c_int), allocatable :: iwork(:)
    integer :: j
    original=reshape([3.0_dp,1.0_dp,-0.5_dp,1.0_dp,4.0_dp,0.75_dp,-0.5_dp,0.75_dp,2.0_dp], [n,n])
    a=guard; q=-1; iq=0
    do j=1,n
      a(1:j,j)=original(1:j,j)
    end do
    call dsyevd('V','U',n,a,lda,w,q,-1_c_int,iq,-1_c_int,info)
    call require(info==0, 'dsyevd workspace query')
    lwork=work_size(q(1)); liwork=iq(1)
    call require(liwork>=1.and.liwork<=1000000, 'dsyevd integer workspace query')
    allocate(work(lwork),iwork(liwork))
    a=guard
    do j=1,n
      a(1:j,j)=original(1:j,j)
    end do
    call dsyevd('V','U',n,a,lda,w,work,lwork,iwork,liwork,info)
    call require(info==0, 'dsyevd info')
    call real_eigen(original,a(1:n,:),w)
    call require(all(a(n+1:,:)==guard), 'dsyevd padding')
  end subroutine
  subroutine hermitian_eigen()
    integer(c_int), parameter :: n=3, lda=5
    complex(c_double_complex) :: a(lda,n), original(n,n), q(1)
    complex(c_double_complex), allocatable :: work(:)
    real(dp) :: w(n), rwork(3*n-2)
    integer(c_int) :: info, lwork
    integer :: j
    original=reshape([(3.0_dp,0.0_dp),(1.0_dp,-0.5_dp),(-0.5_dp,0.75_dp), &
      (1.0_dp,0.5_dp),(4.0_dp,0.0_dp),(0.75_dp,-0.25_dp), &
      (-0.5_dp,-0.75_dp),(0.75_dp,0.25_dp),(2.0_dp,0.0_dp)], [n,n])
    a=zguard; q=(-1.0_dp,0.0_dp)
    do j=1,n
      a(j:n,j)=original(j:n,j)
    end do
    call zheev('V','L',n,a,lda,w,q,-1_c_int,rwork,info)
    call require(info==0, 'zheev workspace query')
    lwork=work_size(real(q(1),dp))
    allocate(work(lwork))
    a=zguard
    do j=1,n
      a(j:n,j)=original(j:n,j)
    end do
    call zheev('V','L',n,a,lda,w,work,lwork,rwork,info)
    call require(info==0, 'zheev info')
    call require(all(w(2:n)>=w(1:n-1)), 'zheev ordered eigenvalues')
    call require(maxval(abs(matmul(original,a(1:n,:))-a(1:n,:)*spread(w,1,n)))<tol, 'zheev residual')
    call require(maxval(abs(matmul(conjg(transpose(a(1:n,:))),a(1:n,:))-eye))<tol, 'zheev orthogonality')
    call require(all(a(n+1:,:)==zguard), 'zheev padding')
  end subroutine

  subroutine least_squares()
    integer(c_int), parameter :: m=4, n=3, nrhs=2, lda=6, ldb=7
    real(dp) :: a(lda,n), b(ldb,nrhs), original(m,n), rhs(m,nrhs), x(n,nrhs), residual(m,nrhs), s(n), q(1)
    integer(c_int) :: iq(1), rank, info, lwork
    real(dp), allocatable :: work(:)
    integer(c_int), allocatable :: iwork(:)
    original=reshape([1.0_dp,0.0_dp,1.0_dp,0.0_dp, 0.0_dp,1.0_dp,0.0_dp,1.0_dp, &
      1.0_dp,1.0_dp,1.0_dp,1.0_dp], [m,n])
    x=reshape([1.0_dp,2.0_dp,3.0_dp,-2.0_dp,1.0_dp,-1.0_dp], [n,nrhs])
    residual=reshape([0.25_dp,-0.5_dp,-0.25_dp,0.5_dp,0.5_dp,0.25_dp,-0.5_dp,-0.25_dp], [m,nrhs])
    rhs=matmul(original,x)+residual
    a=guard; b=guard; a(1:m,:)=original; b(1:m,:)=rhs; q=-1; iq=0
    call dgelsd(m,n,nrhs,a,lda,b,ldb,s,1e-10_dp,rank,q,-1_c_int,iq,info)
    call require(info==0, 'dgelsd workspace query')
    lwork=work_size(q(1))
    call require(iq(1)>=1.and.iq(1)<=1000000, 'dgelsd integer workspace query')
    allocate(work(lwork),iwork(iq(1)))
    a=guard; b=guard; a(1:m,:)=original; b(1:m,:)=rhs
    call dgelsd(m,n,nrhs,a,lda,b,ldb,s,1e-10_dp,rank,work,lwork,iwork,info)
    call require(info==0.and.rank==2, 'dgelsd rank')
    call require(maxval(abs(b(1:n,:)-x))<tol, 'dgelsd minimum-norm solution')
    call require(maxval(abs(rhs-matmul(original,b(1:n,:))-residual))<tol, 'dgelsd residual')
    call require(all(a(m+1:,:)==guard).and.all(b(m+1:,:)==guard), 'dgelsd padding')
  end subroutine
end program lapack_consumer
