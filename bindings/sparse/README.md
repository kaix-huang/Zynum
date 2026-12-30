# Zynum Sparse

Use the oneMKL Sparse BLAS interface for a matrix times a vector or a
dense panel. Choose the integer width your caller uses. The LP64
package exports 25 ordinary names and their 25 explicitly suffixed variants.
The separate ILP64 package exports the 25 ordinary names.
Each supports `s`, `d`, `c` and `z` CSR and CSC creation and export, `mv`
and `mm`, plus `mkl_sparse_destroy`. See the exact names, integer width
and profile in `abi_manifest.json` beside the installed header.

| Caller | CMake package | pkg-config | `MKL_INT` |
| --- | --- | --- | --- |
| LP64 (default) | `ZynumSparse` | `zynum_sparse` | 32 bits |
| ILP64 | `ZynumSparseILP64` | `zynum_sparse_ilp64` | 64 bits |

For an LP64 application that also uses BLAS, LAPACK or FFTW, choose
[Zynum Standard](../standard/README.md). It supplies the same LP64
operations with a single execution context.

## Build and use

From the source root, install to a dedicated prefix on x86-64 GNU/Linux
or arm64 macOS. Use Zig and a host Python interpreter.

```sh
prefix="$PWD/../zynum-sparse"
(cd bindings/sparse && zig build -Doptimize=ReleaseFast --prefix "$prefix")
```

Configure the application with `-DCMAKE_PREFIX_PATH="$prefix"`.

```cmake
find_package(ZynumSparse 0.0.1 CONFIG REQUIRED COMPONENTS shared)
target_link_libraries(my_program PRIVATE ZynumSparse::shared)
```

For archive linkage use `COMPONENTS static` and `ZynumSparse::static`.
For pkg-config, add `$prefix/lib/pkgconfig` to `PKG_CONFIG_PATH` and use
`pkg-config --cflags --libs zynum_sparse`. Add `--static` for private
link dependencies. Either build system exposes `<mkl_spblas.h>` and
`<zynum/sparse/mkl_spblas.h>`. Keep the original provider's include
directory off the search path when selecting this header.

### Keep dense calls LP64 and use 64-bit sparse indices

Choose [Zynum Standard](../standard/README.md) to call `cblas_dgemm` with
32-bit dimensions and `mkl_sparse_d_mm_64` with 64-bit indices in the
[same program](../standard/cmake-consumer/consumer.c). For sparse-only
applications, `ZynumSparse` provides the same 25 functions with the
oneMKL `_64` suffix. It supplies no CBLAS symbols. Leave `MKL_ILP64`
undefined for either package.

```c
#include <mkl_spblas.h>

sparse_status_t create_wide(sparse_matrix_t *matrix, MKL_INT64 m,
                            MKL_INT64 n, MKL_INT64 *offsets,
                            MKL_INT64 *columns, double *values) {
    return mkl_sparse_d_create_csr_64(matrix, SPARSE_INDEX_BASE_ZERO,
                                      m, n, offsets, offsets + 1,
                                      columns, values);
}
```

Use `MKL_INT64` for dimensions and index arrays. A C `int64_t` need
not be the same type. Match the width throughout each handle's lifetime,
including `mkl_sparse_d_export_csr_64` and `mkl_sparse_destroy_64`.
The opaque handle type alone cannot distinguish the two families.

Check `ZYNUM_SPARSE_EXPLICIT64` in the header or on the CMake target.
With an older or externally supplied library, [probe the linked symbols](../standard/README.md#verify-a-consumer)
you need. The sparse manifest separates these names under `explicit64`.

### Use existing ILP64 code

Select this package if the application already calls the ordinary names
with 64-bit integers. Install into a fresh prefix. An older Apple-only
package with optional sparse solves has a different operation set.

```sh
prefix="$PWD/../zynum-sparse-ilp64"
(cd bindings/sparse && zig build -Dinteger-bits=64 -Doptimize=ReleaseFast --prefix "$prefix")
```

```cmake
find_package(ZynumSparseILP64 0.0.1 CONFIG REQUIRED COMPONENTS shared)
target_link_libraries(my_program PRIVATE ZynumSparseILP64::shared)
```

The target and `zynum_sparse_ilp64.pc` define `MKL_ILP64`. Use
`<mkl_spblas.h>` or `<zynum/sparse/ilp64/mkl_spblas.h>`.
`BLA_SIZEOF_INTEGER`, if fixed, must be `8`. Both packages expose
`ZYNUM_SPARSE_INTEGER_BITS` on the imported targets.

**Keep the integer ABI consistent.** Both widths export the same ordinary
symbol names. Recompile every affected object when changing width.
A successful link and the order of archives cannot verify an object's
integer width. Never combine both sets of ordinary symbols in a process.
To keep an **external** LP64 dense library that exports no Sparse BLAS
symbols, isolate the ILP64 adapter in a subdirectory. For example, the
parent can use `BLA_SIZEOF_INTEGER=4` with LP64 OpenBLAS and call
`add_subdirectory(wide)`. In `wide/CMakeLists.txt` use a directory-local
integer width before finding the sparse package.

```cmake
set(BLA_SIZEOF_INTEGER 8)
find_package(ZynumSparseILP64 0.0.1 CONFIG REQUIRED COMPONENTS shared)
add_library(adapter STATIC sparse_adapter.c)
target_link_libraries(adapter PRIVATE ZynumSparseILP64::shared)
```

Link the main program to `adapter` and `BLAS::BLAS`. Use fixed-width types
such as `int64_t` in the adapter's public header and include `mkl_spblas.h`
only in the adapter implementation. The main program keeps its LP64
declarations. Check the index types before borrowing arrays. For example,
`int64_t` can be `long` while the provider uses `long long` for `MKL_INT`.
If the types differ, convert the offsets and indices element by element to
adapter-owned `MKL_INT` arrays. Keep them and the values alive until the
handle is destroyed. Casting pointers based on width alone is unsafe.

Do not combine separate ZynumBLAS and ZynumSparseILP64
implementations in one process. For Zynum dense calls, use
[Zynum Standard with the explicit 64-bit names](#keep-dense-calls-lp64-and-use-64-bit-sparse-indices).
See the
[oneMKL integer interface guide](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-linux/2026-0/using-the-ilp64-interface-vs-lp64-interface.html)
for the corresponding provider settings.

## Apply a sparse matrix to a panel

The [C11 and C++17 example](cmake-consumer/consumer.c) creates a 2 by 3
CSR matrix with a single offset array. Pass `row` and `row + 1` as the
start and end arrays. For two right-hand sides, `X` has three rows and
`Y` has two. The example computes `Y = 2 A X - Y` with one call.

```c
sparse_status_t status = mkl_sparse_d_mm(
    SPARSE_OPERATION_NON_TRANSPOSE, 2.0, a, general,
    SPARSE_LAYOUT_ROW_MAJOR, x, 2, 3, -1.0, y, 4);
```

The leading dimensions 3 and 4 include padding and count elements. Both
matrices use the same layout. With zero beta, the old active values of
`Y` are ignored. Keep output storage disjoint from the input and sparse
arrays, including padding. Check the return status after each operation.

| Index base and dense layout for `mm` | Supported descriptors |
| --- | --- |
| Zero with row-major or one with column-major | General CSR/CSC, square symmetric, Hermitian, triangular and diagonal |
| Zero with column-major or one with row-major | General CSR only |

Normal, transpose and conjugate transpose apply within those combinations.
For a stored triangle select upper or lower. Use the selected `MKL_INT`,
default complex types, enum widths and struct alignment. For mixed-width
offsets or explicit buffer capacities use the
[checked sparse API](../../docs/users/c-interfaces.md#sparse-products).

## Switch libraries safely

Keep the borrowed indices, offsets and values live and stable. Export
returns views into those arrays. Destroy each live handle once, with the
provider that created it, before freeing its arrays. A handle cannot cross
provider versions, libraries or processes. Choose one provider per executable
and relink it. Recreate handles when loading a new library.

The package excludes inspection hints, optimization, sparse solves and
formats other than CSR and CSC. Error precedence for invalid arguments can
differ across providers. To check an existing application, build this
consumer and repeat its calculation with a provider of the same integer width.

```sh
build="$PWD/../zynum-sparse-client"
cmake -S bindings/sparse/cmake-consumer -B "$build" -G Ninja \
  -DCMAKE_PREFIX_PATH="$prefix"
cmake --build "$build"
ctest --test-dir "$build" --output-on-failure
```

For ILP64, add `-DSPARSE_INTEGER_BITS=64` to the CMake configuration in
a separate build directory. The ILP64 tests include CSR and CSC indices
above `INT32_MAX` with a single stored entry.

Set `-DZYNUM_SPARSE_PEER_LIBRARY=/absolute/path/to/libmkl_rt.so` to
link the same objects to the external library. An optional
`-DZYNUM_SPARSE_PEER_HEADER=/absolute/path/to/mkl_spblas.h` also checks
inclusion after the original header in C and C++. For `libmkl_rt` select
the matching `MKL_INTERFACE_LAYER=LP64` or `MKL_INTERFACE_LAYER=ILP64` before
running the peer. Ensure the loader can find the provider and its dependencies.
