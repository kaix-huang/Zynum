# Zynum

Zynum is a numerical library written in Zig. It provides BLAS, LAPACK,
sparse products, FFTs, periodic Poisson solvers and eigensolvers. Compose
polynomial filters and iterative solvers over matrices, stencils or your
own matrix-free operators.

The CPU library builds with Zig 0.17.1 and has no Rust, MPI, CUDA or external
numerical library dependency. The optional GPU module uses Zig kernels and
an explicit driver session.

## Quick start

From the package root, run a matrix product with caller-owned resources.

```sh
zig build example -Dcompatibility=false --release=fast
```

The example forms column-major views and calls the checked F64 product.
In the example, `context` borrows the scratch allocator and `report`
records output and provider diagnostics. [Complete Zig example](examples/zig/matrix_multiply.zig)

```zig
const dense = @import("zynum").dense;
try dense.matrixMultiplyF64NN(&context, .{
    .left_matrix = a,
    .right_matrix = b,
    .result_matrix = c,
}, &report);
```

## Find your task

- Add Zynum to a Zig project and choose a CPU build profile. [Using Zynum from Zig](docs/users/README.md)
- Multiply matrices, factor a system or compute eigenpairs. [Linear algebra](docs/users/linear-algebra.md)
- Reuse a transform plan or solve a periodic grid problem. [FFT and Poisson](docs/users/transforms.md)
- Build a matrix-free filter, preconditioner or Krylov solve. [Operator patterns](docs/users/patterns.md)
- Choose CBLAS, GNU Fortran BLAS and LAPACK, LAPACKE, FFTW, Sparse BLAS or the checked CPU API. [C, C++ and Fortran](docs/users/c-interfaces.md)
- Run kernels on an NVIDIA GPU. [GPU guide](docs/users/gpu.md)
- Verify a change or reproduce a measurement.
  [Documentation index](docs/README.md) · [Performance](docs/performance/README.md)

Zynum is in beta. Pin a source revision when integrating the Zig API.
[Changelog](CHANGELOG.md) · [LGPL-3.0-or-later](LICENSE)
