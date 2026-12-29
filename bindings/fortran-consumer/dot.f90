! Copyright (C) 2026 Zynum contributors
! SPDX-License-Identifier: LGPL-3.0-or-later
program blas_dot
  use, intrinsic :: iso_c_binding, only: c_int, c_double
  use zynum_blas_fortran, only: ddot, idamax
  implicit none
  real(c_double) :: x(5), y(3), value

  x = [3, 999, -7, 999, 2]
  y = [2, 1, 4]
  value = ddot(3_c_int, x, 2_c_int, y, 1_c_int)
  if (.not. (abs(value - 7.0_c_double) <= epsilon(value))) stop 1
  if (idamax(3_c_int, x, 2_c_int) /= 2) stop 2
end program blas_dot
