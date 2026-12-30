# Examples

Run the Zig steps from the standalone package root. The language guides
show how to link a separate application against an installed library.

| Task | Example | How to run |
| --- | --- | --- |
| Multiply checked CPU matrices | [Zig](zig/matrix_multiply.zig) | `zig build example` or [use a package dependency](zig/README.md) |
| Call CBLAS with row-major matrices | [C](cblas/dgemm.c) | [Compile and link](cblas/README.md) |
| Switch BLAS and LAPACKE providers | [C11](providers/solve.c) | [Select Zynum, OpenBLAS or oneMKL](providers/README.md) |
| Use the generated BLAS module | [Fortran](fortran/dgemm.f90) | [Build the module and example](fortran/README.md) |
| Compose Chebyshev, dense and iterative solves, and FFTs | [Operator patterns](operator_patterns.zig) | `zig build example-patterns` |
| Apply a Chebyshev series to a sparse matrix on a GPU | [Three-site chain](gpu_chebyshev.zig) | `zig build example-gpu` |

The Zig and Fortran matrix examples use column-major storage. All three
matrix products give the same result.

```text
C = A x B
    58.0    64.0
   139.0   154.0
```

For timing and reference comparisons, see [benchmarks](../docs/performance/README.md).
