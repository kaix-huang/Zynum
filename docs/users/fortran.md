# Fortran and CBLAS ABI

Link `zynum_blas` and use the declarations installed under
`include/zynum/blas/`. The compatibility ABI uses 32-bit BLAS integers.

| Caller | Declaration | Example |
| --- | --- | --- |
| C or C++ using CBLAS | `<zynum/blas/cblas.h>` | [C matrix product](../../examples/cblas/README.md) |
| C or C++ using Fortran symbols | `<zynum/blas/blas.h>` | `dgemm_` takes scalar arguments by address |
| Fortran 2003 or newer | `blas.f90` defines `zynum_blas_fortran` | [Build and link the module](../../examples/fortran/README.md) |

## Moving from the earlier preview

Keep signed 32-bit dimensions, increments and leading dimensions. The four
CBLAS index-of-maximum routines return a zero-based `CBLAS_INDEX` of type
`size_t`. The previous preview used a signed 32-bit result. Recompile C and
C++ objects against the matching header and update foreign declarations
and function pointers before changing libraries. The Fortran `i?amax_`
entry points still return a one-based 32-bit index, or zero for invalid
input. A provider built for ILP64 needs a separate caller.

## Level 1 increments

For portable [ASUM](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/BLAS/SRC/dasum.f),
[SCAL](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/BLAS/SRC/dscal.f)
and IAMAX calls, use positive increments. The CBLAS and Fortran interfaces
return zero for ASUM and IAMAX and leave the vector unchanged for SCAL
when the increment is nonpositive. This includes CSSCAL and ZDSCAL.
The native Zig vector operations still support signed strides.
[NRM2](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/BLAS/SRC/dnrm2.f90),
DOT and AXPY support negative increments. Pass the low-address end of the
storage to BLAS. Avoid zero increments when switching providers.

## Fortran calls

The [matrix product](../../examples/fortran/dgemm.f90) shows storage order
and leading dimensions. The module binds external names explicitly with
`bind(C, name="dgemm_")`. Use `integer(blasint)` for dimensions and strides.
The current `blasint` is `c_int`.

Older code can call the traditional entry points directly.

```fortran
      external dgemm
      call dgemm('N', 'N', m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)
```

This requires lowercase external symbols with one trailing underscore,
arguments passed by reference and compatible integer widths. Avoid
`-fdefault-integer-8` with the published ABI.

### Check an existing GNU Fortran installation

Configure the [installed consumer](../../bindings/blas/cmake-consumer/CMakeLists.txt)
with `-DZYNUM_BLAS_CHECK_FORTRAN=ON` and the installed prefix. Set
`FC=gfortran` on the first configure if another compiler is the default.
The consumer builds
[one Fortran object](../../bindings/blas/cmake-consumer/native.f90) and
links it against each library. Supply `-DZYNUM_BLAS_PEER_LIBRARY=/absolute/path/to/libopenblas.so`
to include a compatible LP64 provider. Build the consumer and run CTest.
The test exercises native complex function returns, character arguments,
padded matrices, strides and one-based indices. Use GNU Fortran's default
return and integer conventions. Flags such as `-ff2c` change that ABI.

### CMake with Fortran only

For a GNU Fortran program that uses both BLAS and serial double-precision
FFTW routines, compile the installed BLAS module with the same compiler as
the application. Set `CMAKE_PREFIX_PATH` to the SDK prefix.

```cmake
cmake_minimum_required(VERSION 3.22)
project(Spectrum LANGUAGES Fortran)
find_package(ZynumStandard 0.0.1 CONFIG REQUIRED COMPONENTS shared)
add_executable(spectrum main.f90 "${ZynumStandard_BLAS_FORTRAN_SOURCE}")
target_link_libraries(spectrum PRIVATE ZynumStandard::shared)
```

`ZynumBLAS` provides `ZynumBLAS_BLAS_FORTRAN_SOURCE` for a BLAS-only
application. Keep compiler-specific `.mod` files in the build directory.
For transforms alone, link `ZynumFFTW::shared`. Both FFT packages install
`fftw3.f03` in the target's include path. Use this declaration order.

```fortran
use, intrinsic :: iso_c_binding
implicit none
include 'fftw3.f03'
```

Initialize the input samples **after** creating the plan. Fortran planner
interfaces declare their buffers `intent(out)`, even with `FFTW_ESTIMATE`.
Use an explicit execution routine such as `fftw_execute_dft` with the
original plan buffers or compatible replacements. The include file omits
the plan-only call `fftw_execute(plan)` so the compiler can see
which arrays change. See [FFTW's Fortran execution guidance](https://www.fftw.org/fftw3_doc/Plan-execution-in-Fortran.html)
and the [multidimensional and strided example](../../bindings/fortran-consumer/transforms.f90).

Test the static and shared targets from a Fortran-only CMake project.

```sh
FC=gfortran cmake -S bindings/fortran-consumer -B "$build" -G Ninja \
  -DCMAKE_PREFIX_PATH="$prefix" -DZYNUM_FORTRAN_PACKAGE=ZynumStandard
cmake --build "$build"
ctest --test-dir "$build" --output-on-failure
```

Choose `ZynumBLAS` or `ZynumFFTW` for individual packages. Optionally
set `ZYNUM_FORTRAN_PEER_LIBRARIES` to a semicolon-separated list of
absolute library paths. The test relinks the numerical clients unchanged.
The invalid-argument client runs only against Zynum.
On GNU/Linux the static target supplies `-pthread` and the math library
for GNU Fortran when no C or C++ compiler is enabled.

### GNU Fortran LAPACK

`ZynumStandard::shared` and `ZynumStandard::static` supply the following
traditional LP64 subroutines. Existing Fortran code calls them by name.
No module or C layout argument is needed.

| Task | Calls |
| --- | --- |
| Solve a real linear system | `DGESV` |
| Factor and solve general systems with one-based row pivots | `DGETRF`, `ZGETRF`, `DGETRS`, `ZGETRS` |
| Factor and solve positive definite systems | `DPOTRF`, `ZPOTRF`, `DPOTRS`, `ZPOTRS` |
| Least squares and singular values | `DGELSD`, `DGESVD` |
| Real tridiagonal or symmetric eigenproblem, complex Hermitian eigenproblem | `DSTEV`, `DSYEVD`, `ZHEEV` |

Use GNU Fortran 8 or later with its [default calling conventions](https://gcc.gnu.org/onlinedocs/gfortran/Argument-passing-conventions.html),
32-bit integers, column-major arrays and one-based pivot indices.
Avoid `-fdefault-integer-8`, `-ff2c` and symbol-renaming flags. Passing
64-bit pivot or `INFO` storage to an implicit LP64 interface can leave
stale bits even when the floating-point answer looks correct.
Link the same caller object with one provider at a time. The CMake target
property `ZYNUM_LAPACK_FORTRAN_PROFILE` identifies `lapack.gnu.lp64-v1`.
The installed ABI manifest lists the lowercase names with trailing
underscores under `interfaces.fortran_lapack`. To [reuse the factors](../../bindings/lapacke/README.md#reuse-a-factorization),
keep the overwritten matrix and any pivot array after a successful
factorization. Pass fresh right-hand sides to each solve. Fortran uses
a leading dimension of at least `max(1,n)` for each right-hand side array.

For new code, compile the installed `lapack.f90` with the application.
Its `zynum_lapack_fortran` module provides explicit interfaces to the same
symbols. The compiler can then catch an accidental 64-bit dimension or
pivot array at the call site. Existing calls without a module remain valid.

```cmake
find_package(ZynumStandard 0.0.1 CONFIG REQUIRED COMPONENTS shared)
add_executable(solve main.f90 "${ZynumStandard_LAPACK_FORTRAN_SOURCE}")
target_link_libraries(solve PRIVATE ZynumStandard::shared)
```

```fortran
program solve
  use, intrinsic :: iso_c_binding, only: c_int, c_double
  use zynum_lapack_fortran, only: dgesv
  implicit none
  integer(c_int) :: info, ipiv(2)
  real(c_double) :: a(2,2), b(2,1)
  a = reshape([3.0_c_double, 1.0_c_double, 1.0_c_double, 2.0_c_double], [2,2])
  b(:,1) = [5.0_c_double, 5.0_c_double]
  call dgesv(2_c_int, 1_c_int, a, 2_c_int, ipiv, b, 2_c_int, info)
  if (info /= 0) error stop 'DGESV failed'
  print *, b(:,1)  ! 1 and 2
end program solve
```

**Query workspace from the provider in use.** Pass `LWORK = -1` where
supported. Check `INFO` before using `WORK(1)` and any corresponding
`IWORK(1)`. Keep the other required buffers, such as `ZHEEV`'s
`RWORK`, at their documented sizes. A fixed workspace calculated for
another implementation can be too small. For example, a 64 by 64
`DGELSD` with one right-hand side currently requires 33,025 doubles in
Zynum. The 5,732 doubles accepted by OpenBLAS in the same test give
`INFO = -12` here. The extra space holds higher-precision intermediates.
See the [caller with workspace queries](../../bindings/fortran-consumer/lapack.f90).

Zero `INFO` indicates success. A negative argument result identifies the
one-based Fortran parameter. A positive value retains the driver's numerical
meaning. The [LAPACKE subset](../../bindings/lapacke/README.md#contract)
documents numerical limits and Zynum's additional `-1010` resource error.
Zynum returns `INFO` for invalid scalar arguments. Other libraries'
error handlers can stop the process. Avoid relying on a custom `XERBLA`.
Pass valid storage with disjoint active matrices and a separate pivot
array. For `GETRS` use the pivots from a successful `GETRF`, with
`i <= IPIV(i) <= n`. Invalid pivots or forbidden overlaps can terminate
the process before the routine returns.

### Selecting the Linux oneMKL interface

With a GNU Fortran object and `libmkl_rt.so`, select
`MKL_INTERFACE_LAYER=GNU,LP64` before the process starts. The layered
alternative uses `libmkl_gf_lp64` with the chosen threading and core
libraries. The Intel and GNU interfaces can both use 32-bit integers while
returning complex values differently. Test `zdotu` and `cdotc` in addition
to real matrix multiplication. See Intel's
[interface layer table](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2026-2/dynamic-select-the-interface-and-threading-layer.html).

## Complex scalars

Zynum names complex types by the precision of each component. C uses two
consecutive fields, `real` followed by `imag`. CBLAS uses `void *` and
`const void *` for compatible complex storage.

| Zig | C | Fortran module | NumPy |
| --- | --- | --- | --- |
| `ComplexF32` | `zynum_blas_complex_float` | `complex(blas_complex_float)` | `complex64` |
| `ComplexF64` | `zynum_blas_complex_double` | `complex(blas_complex_double)` | `complex128` |

The Fortran kinds map to `c_float_complex` and `c_double_complex`. Check
the compiler ABI before using legacy `complex` or `double complex`
declarations. For complex dot products from C, prefer a subroutine such
as `cdotc_sub_` with an explicit output pointer to avoid compiler-specific
return conventions. Check these helper symbols before relinking. For a
portable C client, prefer the [CBLAS](c-interfaces.md#cblas-and-fortran-blas)
entries `cblas_cdotc_sub` and `cblas_zdotc_sub` when available.

Older names remain available. C provides `zynum_blas_complexF32` and
`zynum_blas_complexF64`. Fortran provides `blas_int`, `blas_complex_f32`
and `blas_complex_f64`.

## Invalid parameters

Classic BLAS reports invalid scalar parameters through `xerbla_`.
Treat direct calls to this error hook as provider-specific. Zynum's C
declaration returns `void` and accepts two pointers. Other providers
may use an integer return type and an extra string length. A successful
link alone cannot distinguish those declarations.
An invalid CBLAS enum or layout leaves output unchanged and returns
without calling `xerbla_`. Callers must supply valid storage in either ABI.

The variadic `cblas_xerbla` reports a diagnostic and returns. On Windows
and Linux arm64 the diagnostic prints the unexpanded format string. Treat
diagnostics as provider-specific and validate the arguments before calling
an external implementation.

## Shared library lifetime

Ordinary process exit needs no shutdown hook. To release caches earlier,
stop submissions and wait for all calls to return. Call
`zynum_blas_shutdown()` from `<zynum/blas/blas.h>` on each thread retaining
caches. The Fortran entry is `zynum_blas_shutdown_`. Each call clears the
calling thread's caches and resets the shared worker service.

A worker can still be returning through library code when shutdown returns.
Keep the library mapped until process exit unless you can independently
establish that every caller and worker has left it before `dlclose` or
`FreeLibrary`.

For interface changes, see the [contributor checks](../contributors/README.md)
and [declaration generator](../../tools/generate_compat_headers.zig).
