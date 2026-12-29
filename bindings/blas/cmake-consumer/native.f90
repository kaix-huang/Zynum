! Copyright (C) 2026 Zynum contributors
! SPDX-License-Identifier: LGPL-3.0-or-later

! Deliberately use native GNU Fortran calls, including the compiler's
! complex return convention and hidden character lengths.
program blas_native_caller
    use, intrinsic :: iso_fortran_env, only: int32, real32, real64
    implicit none
    real(real64), external :: dasum, ddot, dnrm2
    real(real32), external :: sdot
    integer(int32), external :: idamax
    complex(real32), external :: cdotu, cdotc
    complex(real64), external :: zdotu, zdotc
    external :: dscal, dgemm, zdscal

    integer(int32) :: n(2), pos(2), rev(2)
    real(real64) :: x(5), y(3), a(3,2), b(2,2), c(3,2)
    complex(real64) :: u(3), v(3), before(3)
    complex(real32) :: s(3), t(3)

    ! The second word detects a caller/callee integer width mismatch.
    if (storage_size(0) /= 32) error stop 1
    n = [3, -17]
    pos = [2, -19]
    rev = [-2, -23]
    x = [3, -101, 4, -103, 12]
    y = [2, 3, 5]
    if (idamax(n(1), x, pos(1)) /= 3) error stop 2
    if (ddot(n(1), x, rev(1), y, 1) /= 51) error stop 3
    if (abs(dnrm2(n(1), x, rev(1)) - 13.0_real64) > 1.e-13_real64) error stop 4
    if (dasum(n(1), x, pos(1)) /= 19) error stop 5
    if (sdot(n(1), real(x,real32), pos(1), real(y,real32), 1) /= 78) error stop 6

    u = [(1.0_real64,2.0_real64),(-3.0_real64,4.0_real64),(5.0_real64,-6.0_real64)]
    v = [(-2.0_real64,3.0_real64),(4.0_real64,5.0_real64),(6.0_real64,-7.0_real64)]
    s = cmplx(u,kind=real32)
    t = cmplx(v,kind=real32)
    before = u
    if (zdotu(n(1), u, -1, v, 1) /= sum(u(3:1:-1)*v)) error stop 7
    if (zdotc(n(1), u, 1, v, -1) /= dot_product(u,v(3:1:-1))) error stop 8
    if (cdotu(n(1), s, 1, t, 1) /= sum(s*t)) error stop 9
    if (cdotc(n(1), s, 1, t, 1) /= dot_product(s,t)) error stop 10
    if (any(u /= before)) error stop 11
    call zdscal(2, -2.0_real64, u, pos(1))
    if (any(u /= before * [-2, 1, -2])) error stop 12
    call dscal(n(1), 2.0_real64, x, pos(1))
    if (any(x /= [6, -101, 8, -103, 24])) error stop 13

    a = reshape([1, 2, -11, 3, 4, -13], shape(a))
    b = reshape([5, 6, 7, 8], shape(b))
    c = -1
    call dgemm('T', 'N', 2, 2, 2, 1.0_real64, a, 3, b, 2, 0.0_real64, c, 3)
    if (any(c(:2,:) /= matmul(transpose(a(:2,:)), b)) .or. any(c(3,:) /= -1)) error stop 14
    if (any(n /= [3, -17]) .or. any(pos /= [2, -19]) .or. any(rev /= [-2, -23])) error stop 15
end program blas_native_caller
