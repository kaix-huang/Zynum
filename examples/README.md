# Zynum Examples

Use these commands from the standalone package root. Choose the smallest example that exercises
the interface you need.

| Task | Example | Command |
| --- | --- | --- |
| Inspect the explicit CPU context and checked matrix views | [Matrix multiplication](zig/matrix_multiply.zig) | `zig build example` |
| Combine a polynomial filter, FFT and periodic solve | [Operator patterns](operator_patterns.zig) | `zig build example-patterns` |
| Apply a Chebyshev series to a sparse matrix on a GPU | [Three-site chain](gpu_chebyshev.zig) | `zig build example-gpu` |
| Measure a sequence of related CPU operations | [Numerical sequence](numerical_sequence.zig) | `zig build bench-sequence -Doptimize=fast` |

See the [package guide](../README.md) for prerequisites and hardware-specific
checks. The Zig and Fortran matrix examples use BLAS column-major storage.
The CBLAS example uses `CblasRowMajor`. All three compute the same product.

```text
C = A x B
    58.0    64.0
   139.0   154.0
```

## Zig Typed API

`examples/zig/matrix_multiply.zig` uses `zynum.dense.matrixMultiplyF64NN` with checked
matrix views. The example has its own small Zig build file that consumes this
repository as a local package dependency.

```sh
zig build --build-file examples/zig/build.zig run
```

## C / CBLAS

`examples/cblas/dgemm.c` calls the BLAS-compatible `cblas_dgemm` symbol from the
installed `zynum_blas` library.

```sh
zig build
mkdir -p zig-out/examples
cc -std=c11 examples/cblas/dgemm.c \
  -I zig-out/include -L zig-out/lib -lzynum_blas \
  -Wl,-rpath,zig-out/lib \
  -o zig-out/examples/cblas-dgemm
zig-out/examples/cblas-dgemm
```

## Fortran

`examples/fortran/dgemm.f90` uses the generated Fortran 2003
`zynum_blas_fortran` module and calls `dgemm`.

```sh
zig build
mkdir -p zig-out/examples/fortran-mod
gfortran -std=f2008 -J zig-out/examples/fortran-mod \
  -c zig-out/include/zynum/blas/blas.f90 \
  -o zig-out/examples/zynum_blas_fortran.o
gfortran -std=f2008 -I zig-out/examples/fortran-mod \
  examples/fortran/dgemm.f90 zig-out/examples/zynum_blas_fortran.o \
  -L zig-out/lib -lzynum_blas -Wl,-rpath,zig-out/lib \
  -o zig-out/examples/fortran-dgemm
zig-out/examples/fortran-dgemm
```

If you install Zynum with a custom `--prefix`, adjust the `-I`, `-L`, module
output, and runtime library search paths accordingly.
