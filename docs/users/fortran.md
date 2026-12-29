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
return conventions.

Older names remain available. C provides `zynum_blas_complexF32` and
`zynum_blas_complexF64`. Fortran provides `blas_int`, `blas_complex_f32`
and `blas_complex_f64`.

## Invalid parameters

Classic BLAS reports invalid scalar parameters through `xerbla_`.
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
