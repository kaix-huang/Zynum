! Copyright (C) 2026 Zynum contributors
! SPDX-License-Identifier: LGPL-3.0-or-later
program fftw_f03_consumer
  use, intrinsic :: iso_c_binding
  implicit none
  include 'fftw3.f03'

  real(c_double), parameter :: pi = acos(-1.0_c_double)
  real(c_double), parameter :: tol = 2.0e-11_c_double

  call test_complex_2d()
  call test_inplace()
  call test_real_2d()
  call test_hartley()
  call test_strided()
  call test_split()
  call test_alloc()
  print '(a)', 'FFTW Fortran consumer passed'

contains
  subroutine require(ok, label)
    logical, intent(in) :: ok
    character(len=*), intent(in) :: label
    if (.not. ok) then
      print '(a)', 'failed: '//label
      stop 1
    end if
  end subroutine

  subroutine test_complex_2d()
    complex(c_double_complex) :: x(2,3), y(2,3), expected
    type(c_ptr) :: p
    integer :: i,j,k,l
    real(c_double) :: theta
    p = fftw_plan_dft_2d(3_c_int, 2_c_int, x, y, FFTW_FORWARD, FFTW_ESTIMATE)
    call require(c_associated(p), 'non-square complex plan')
    do j=1,3
      do i=1,2
        x(i,j) = cmplx(0.2_c_double*i + j, 0.4_c_double*j-i, kind=c_double)
      end do
    end do
    call fftw_execute_dft(p, x, y)
    do l=1,3
      do k=1,2
        expected = cmplx(0.0_c_double, 0.0_c_double, kind=c_double)
        do j=1,3
          do i=1,2
            theta = -2*pi*(real((i-1)*(k-1),c_double)/2 + real((j-1)*(l-1),c_double)/3)
            expected = expected + x(i,j)*cmplx(cos(theta),sin(theta),kind=c_double)
          end do
        end do
        call require(abs(y(k,l)-expected)<tol, 'non-square complex DFT')
      end do
    end do
    call fftw_destroy_plan(p)
  end subroutine

  subroutine test_inplace()
    complex(c_double_complex), pointer :: a(:), a_view(:)
    complex(c_double_complex) :: original(8), expected
    type(c_ptr) :: storage, p
    integer :: i,k
    real(c_double) :: theta
    storage = fftw_alloc_complex(8_c_size_t)
    call require(c_associated(storage), 'complex allocation')
    call c_f_pointer(storage,a,[8])
    call c_f_pointer(storage,a_view,[8])
    p = fftw_plan_dft_1d(8_c_int, a, a_view, FFTW_FORWARD, FFTW_ESTIMATE)
    call require(c_associated(p), 'complex in-place plan')
    do i=1,8
      original(i) = cmplx(real(i,c_double),0.25_c_double*i,kind=c_double)
      a(i) = original(i)
    end do
    call fftw_execute_dft(p, a, a_view)
    do k=1,8
      expected = cmplx(0.0_c_double,0.0_c_double,kind=c_double)
      do i=1,8
        theta = -2*pi*real((i-1)*(k-1),c_double)/8
        expected = expected + original(i)*cmplx(cos(theta),sin(theta),kind=c_double)
      end do
      call require(abs(a(k)-expected)<tol, 'complex in-place result')
    end do
    call fftw_destroy_plan(p)
    call fftw_free(storage)
    nullify(a,a_view)
  end subroutine

  subroutine test_real_2d()
    real(c_double) :: x(4,3), y(4,3), original(4,3)
    complex(c_double_complex) :: spec(3,3)
    type(c_ptr) :: p,q
    integer :: i,j
    p = fftw_plan_dft_r2c_2d(3_c_int,4_c_int,x,spec,FFTW_ESTIMATE)
    q = fftw_plan_dft_c2r_2d(3_c_int,4_c_int,spec,y,FFTW_ESTIMATE)
    call require(c_associated(p).and.c_associated(q), 'non-square real plans')
    do j=1,3
      do i=1,4
        original(i,j) = 0.17_c_double*i + j
      end do
    end do
    x = original
    call fftw_execute_dft_r2c(p,x,spec)
    call require(abs(real(spec(1,1),c_double)-sum(original))<tol, 'real DC')
    call fftw_execute_dft_c2r(q,spec,y)
    call require(maxval(abs(y-12*original))<tol, 'real non-square roundtrip')
    call fftw_destroy_plan(p)
    call fftw_destroy_plan(q)
  end subroutine

  subroutine test_hartley()
    real(c_double) :: x(5), y(5), expected, theta
    type(c_ptr) :: p
    integer :: i,k
    p = fftw_plan_r2r_1d(5_c_int,x,y,FFTW_DHT,FFTW_ESTIMATE)
    call require(c_associated(p), 'r2r plan')
    do i=1,5
      x(i) = 0.3_c_double*i + 1
    end do
    call fftw_execute_r2r(p,x,y)
    do k=1,5
      expected=0
      do i=1,5
        theta=2*pi*real((k-1)*(i-1),c_double)/5
        expected=expected+x(i)*(cos(theta)+sin(theta))
      end do
      call require(abs(y(k)-expected)<tol, 'Hartley transform')
    end do
    call fftw_destroy_plan(p)
  end subroutine

  subroutine test_strided()
    complex(c_double_complex) :: x(8), y(8), expected
    integer(c_int) :: lengths(1), embed(1)
    type(fftw_iodim64) :: dims(1), batches(1)
    type(c_ptr) :: p
    integer :: i,k,b,trial
    real(c_double) :: theta
    lengths = [4_c_int]
    embed = lengths
    dims(1)=fftw_iodim64(4_c_intptr_t,2_c_intptr_t,2_c_intptr_t)
    batches(1)=fftw_iodim64(2_c_intptr_t,1_c_intptr_t,1_c_intptr_t)
    do trial=1,2
      if (trial==1) then
        p=fftw_plan_many_dft(1_c_int,lengths,2_c_int,x,embed,2_c_int,1_c_int, &
                            y,embed,2_c_int,1_c_int,FFTW_FORWARD,FFTW_ESTIMATE)
      else
        p=fftw_plan_guru64_dft(1_c_int,dims,1_c_int,batches,x,y,FFTW_FORWARD,FFTW_ESTIMATE)
      end if
      call require(c_associated(p), 'strided plan')
      do i=1,8
        x(i)=cmplx(real(i,c_double),0.125_c_double*i,kind=c_double)
      end do
      call fftw_execute_dft(p,x,y)
      do b=1,2
        do k=1,4
          expected=cmplx(0.0_c_double,0.0_c_double,kind=c_double)
          do i=1,4
            theta=-2*pi*real((i-1)*(k-1),c_double)/4
            expected=expected+x(2*(i-1)+b)*cmplx(cos(theta),sin(theta),kind=c_double)
          end do
          call require(abs(y(2*(k-1)+b)-expected)<tol, 'strided DFT')
        end do
      end do
      call fftw_destroy_plan(p)
    end do
  end subroutine

  subroutine test_split()
    real(c_double) :: ri(5),ii(5),ro(5),io(5),theta
    complex(c_double_complex) :: expected
    type(fftw_iodim) :: dims(1),batches(1)
    type(c_ptr) :: p
    integer :: i,k
    dims(1)=fftw_iodim(5_c_int,1_c_int,1_c_int)
    batches(1)=fftw_iodim(1_c_int,1_c_int,1_c_int)
    p=fftw_plan_guru_split_dft(1_c_int,dims,0_c_int,batches,ri,ii,ro,io,FFTW_ESTIMATE)
    call require(c_associated(p), 'split complex plan')
    do i=1,5
      ri(i)=i
      ii(i)=-0.3_c_double*i
    end do
    call fftw_execute_split_dft(p,ri,ii,ro,io)
    do k=1,5
      expected=cmplx(0.0_c_double,0.0_c_double,kind=c_double)
      do i=1,5
        theta=-2*pi*real((i-1)*(k-1),c_double)/5
        expected=expected+cmplx(ri(i),ii(i),kind=c_double)*cmplx(cos(theta),sin(theta),kind=c_double)
      end do
      call require(abs(cmplx(ro(k),io(k),kind=c_double)-expected)<tol, 'split complex DFT')
    end do
    call fftw_destroy_plan(p)
  end subroutine

  subroutine test_alloc()
    type(c_ptr) :: p,q
    real(c_double), pointer :: a(:)
    integer(c_int) :: alignment
    p=fftw_alloc_real(7_c_size_t)
    q=fftw_malloc(128_c_size_t)
    call require(c_associated(p).and.c_associated(q), 'real and byte allocation')
    call c_f_pointer(p,a,[7])
    alignment=fftw_alignment_of(a)
    call require(alignment>=0_c_int, 'alignment getter')
    a=2.0_c_double
    call require(abs(sum(a)-14.0_c_double)<tol, 'allocated real buffer')
    call fftw_free(p)
    call fftw_free(q)
    nullify(a)
  end subroutine
end program
