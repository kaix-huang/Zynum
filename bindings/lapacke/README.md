# Zynum LAPACKE compatibility SDK

This CPU SDK provides 14 LP64 LAPACKE routines and their `_work` entries.

| Routine | Operation |
| --- | --- |
| `LAPACKE_dgesv` | Real general solve with one-based pivots |
| `LAPACKE_dgetrf`, `LAPACKE_zgetrf` | Real and complex LU factorization with row pivoting |
| `LAPACKE_dgetrs`, `LAPACKE_zgetrs` | Solve with existing LU factors |
| `LAPACKE_dpotrs`, `LAPACKE_zpotrs` | Solve with existing Cholesky factors |
| `LAPACKE_dpotrf`, `LAPACKE_zpotrf` | Real and complex Cholesky |
| `LAPACKE_dstev` | Real symmetric tridiagonal eigenproblem |
| `LAPACKE_dgelsd` | Real rank-revealing least squares |
| `LAPACKE_dgesvd` | Real singular value decomposition |
| `LAPACKE_dsyevd`, `LAPACKE_zheev` | Real symmetric and complex Hermitian eigenproblems |

Supports Apple arm64 and GNU Linux x86-64. Scalars use signed 32-bit
LAPACKE integers and signed C char. Complex matrices contain adjacent
doubles in real, imaginary order with eight-byte alignment. C uses
`double _Complex` by default, C++ uses `std::complex<double>`. Clients may
select `LAPACK_COMPLEX_STRUCTURE`. In C++ on GCC or Clang, explicitly
define `LAPACK_COMPLEX_C99` to select the compiler's native complex extension.
With `LAPACK_COMPLEX_CUSTOM`, provide your own `lapack_complex_double` type
and any required access macros before including the header. Store the real part first, followed
by the imaginary part, with eight-byte alignment.
The standard constructor
`lapack_make_complex_double` is exported using the accepted C complex
return ABI. The header inlines construction for C, C++ and structure
complex modes, so the same objects can also link to LP64 providers without
an exported constructor. The conventional `<lapacke.h>` is scoped
to the installed package.

## Build and use

```sh
prefix="$PWD/../zynum-lapacke-install"
zig build --build-file "$PWD/bindings/lapacke/build.zig" --release=fast --prefix "$prefix"
```

The default build selects CPU kernels at runtime. See
[CPU build options](../standard/README.md#choose-a-cpu-build) before
supplying `-Dcpu` or `-Ddispatch`.

Use Zig and Python 3.9 or newer. Select the host interpreter with
`-Dhost-python=/path/to/python3` if `python3` is older.
The macOS build uses the native Clang linker,
and Linux uses GNU objcopy for archive isolation (select it using
`-Dobjcopy=...`). No vendor numerical library runtime is required.

```cmake
find_package(ZynumLAPACKE 0.0.1 CONFIG REQUIRED COMPONENTS shared)
target_link_libraries(myapp PRIVATE ZynumLAPACKE::shared)
```

Set `CMAKE_PREFIX_PATH` to the installation. Select the `static` component
to link its archive and platform dependencies instead. pkg-config clients
can use `zynum_lapacke` with `PKG_CONFIG_PATH=$prefix/lib/pkgconfig`. Use one
provider for these LAPACKE symbols in the executable.

## Reuse a factorization

Use [LAPACKE](https://www.netlib.org/lapack/lapacke.html) with the same
layout for the factorization and each solve. For example, solve two
systems with the same coefficients as their right-hand sides arrive.

```c
#include <lapacke.h>

int main(void) {
    double a[] = {0, 1, 2, 3};
    lapack_int piv[2];
    if (LAPACKE_dgetrf(LAPACK_ROW_MAJOR, 2, 2, a, 2, piv) != 0) return 1;

    double first[] = {2, 8};
    if (LAPACKE_dgetrs(LAPACK_ROW_MAJOR, 'N', 2, 1, a, 2, piv, first, 1) != 0)
        return 2;
    double next[] = {-1, 3};
    if (LAPACKE_dgetrs(LAPACK_ROW_MAJOR, 'N', 2, 1, a, 2, piv, next, 1) != 0)
        return 3;
    return first[0] != 1 || first[1] != 2 || next[0] != 3 || next[1] != -1;
}
```

`GETRF` overwrites the input with LU factors. Save the original matrix
if you need it for residuals. On a rectangular matrix, reserve
`min(m,n)` one-based pivots. A positive `INFO` identifies a zero diagonal
entry of U. Only use a successful square factorization with `GETRS`.
Use `'T'` for a transpose or `'C'` for a conjugate transpose.

For `GETRS`, `POTRS` and `DGESV` the active rectangles of A and B
must not overlap. They may occupy different parts of a padded array.
For example, in a row-major augmented matrix `[A | B]` with `n` rows,
pass `a = data`, `b = data + n` and `lda = ldb = n + nrhs`.
Keep pivot storage separate from both arrays, including their padding.
A pivot at one-based step `i` must satisfy `i <= ipiv[i-1] <= n`
for a square solve. Invalid pivots or forbidden overlaps are caller
errors and can terminate the process.

For a positive definite matrix, pass the same triangle to `POTRF` and
`POTRS`. Each solve overwrites the right-hand sides and preserves the
factors. With several right-hand sides already available, pass them as
columns of an `n` by `nrhs` matrix. For a compact nonempty matrix,
`ldb` is `nrhs` in row-major order and `n` in column-major order.

Both ZynumLAPACKE and ZynumStandard expose
`ZYNUM_LAPACKE_FACTOR_REUSE` as a header macro and CMake target property.
For an older installation, [check the linked functions](../standard/README.md#check-a-required-function)
before calling them. The individual LAPACKE shared library keeps its
unversioned symbols on Linux.

## Contract

Foreign callers supply valid backing storage and leading dimensions.
The package preserves existing bridge validation, work queries, cleanup
and numerical INFO. The standalone reference context owns internal
allocations and execution. The work interface may request additional
internal staging workspace. Query recommendations can differ across
providers. Only the queried lengths and INFO are portable query outputs.

For complex workspace queries, `LAPACK_Z2INT` evaluates its argument once
and converts the real component to `lapack_int`. It accepts a variable or
a complex value expression. First check INFO and ensure the recommendation is
representable. The client-side `LAPACKE_malloc` and `LAPACKE_free` macros
default to C `malloc` and `free`. Define them before including the header
to supply your own client allocator. These helpers do not configure the
library's own allocator or add exported symbols.

Zynum preserves the supplied rank and singular values on a GELSD query.
Use rank and singular values from a successful solve for numerical work.

For a full-column-rank overdetermined solve, the sum of squares of the
trailing entries of each output column of B gives its squared residual
norm. Compare that sum across providers. The individual coordinates
depend on the orthogonal basis. For tall real systems with one right-hand
side, Zynum can reuse the leading coordinates of Qᵀb in the existing
workspace. When the two projection orders may round differently, it
forms the left singular vectors as before.

For a portable `LAPACKE_dgelsd` solve, supply at least one right-hand side.
Zynum accepts `nrhs == 0` and computes rank and singular values. The
[DGELSD contract](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dgelsd.f#L79-L82)
allows zero, but some implementations call
[DLALSD](https://github.com/Reference-LAPACK/lapack/blob/v3.12.1/SRC/dlalsd.f#L219-L224)
on nonzero matrices and return an argument error. To compute only singular
values across providers, use `LAPACKE_dgesvd` with both vector jobs set to
`'N'`.

An unrepresentable LP64 work request returns
`LAPACK_WORK_MEMORY_ERROR` (−1010). Query the selected provider before
allocating work, including after a backend change. Invalid scalar arguments follow LAPACKE INFO conventions, and
high-level functions perform the existing NaN checks. Resource or invariant
faults outside the bridge's INFO contract can terminate the call after
managed cleanup. GELSD and GESVD retain existing finite representability
and convergence limits. ILP64 and other LAPACKE drivers are
outside this subset. For traditional GNU Fortran calls, use the
[Standard package](../../docs/users/fortran.md#gnu-fortran-lapack). The explicit provider API
uses the separate native explicit-resource interfaces.

## Consumer verification

```sh
cmake -S bindings/lapacke/cmake-consumer -B /tmp/zynum-lapacke-consumer \
    -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/zynum-lapacke-consumer
ctest --test-dir /tmp/zynum-lapacke-consumer --output-on-failure
```

Set `ZYNUM_LAPACKE_PEER_LIBRARY` to an OpenBLAS library with LAPACKE to
relink the same C and C++ object files with an independent implementation.
Checks cover signatures, residuals, rank, one-based pivots, eigenvectors,
singular vectors, padding, work queries, and selected rejection paths.
The ABI manifest records the target contract and reviewed forwarding
source identities.
