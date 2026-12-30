# C, C++ and Fortran

Choose the smallest interface that covers the application. All of these
CPU interfaces borrow the caller's input and output storage.

| Requirement | CMake package and shared target | Header |
| --- | --- | --- |
| Conventional CBLAS and GNU Fortran BLAS | `ZynumBLAS::shared` | `<cblas.h>`, `<blas.h>` |
| Eight real or complex LAPACKE drivers | [ZynumLAPACKE::shared](../../bindings/lapacke/README.md) | `<lapacke.h>` |
| Serial double-precision transforms | [ZynumFFTW::shared](../../bindings/fftw/README.md) | `<fftw3.h>` |
| [Eight GNU Fortran LAPACK drivers](fortran.md#gnu-fortran-lapack) | `ZynumStandard::shared` | External calls or `lapack.f90` |
| LP64 or ILP64 Sparse BLAS, SpMV and SpMM | [ZynumSparse or ZynumSparseILP64](../../bindings/sparse/README.md) | `<mkl_spblas.h>` |
| BLAS, LAPACK, FFTW and Sparse BLAS together | [ZynumStandard::shared](../../bindings/standard/README.md) | All five C headers |
| Versioned views, checked sparse products, grids and spectral operations | `ZynumCPU::shared` | `<zynum/cpu.h>` |

Use the package name before `::` in `find_package`. Choose `COMPONENTS static`
and the corresponding `::static` target for archive linkage. The LAPACKE,
FFTW, Sparse and combined Standard packages target GNU/Linux x86-64 and macOS arm64.
BLAS and CPU also support Windows x86-64 GNU. Install separate builds in
separate prefixes. Select one provider for each numerical symbol and keep
a single execution owner in a process. For private dependencies of static
libraries, [check the final link target](../../bindings/standard/README.md#check-a-static-wrapper).

Each installed CMake package verifies that the SDK headers, Fortran source
and ABI manifest it provides match the declarations from that build. This
check covers misplaced development files. A nonempty import library or
archive still needs a real link and execution test with the selected provider.
When cross-compiling, use a compiler target that identifies the intended OS
and ABI. Keep C, C++, and Fortran targets consistent. On macOS select
an explicit minimum deployment version for redistributable builds, for
example `-Dtarget=aarch64-macos.15.0` with
`-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0` for the consumer. A host-native
build may inherit the current OS patch level.

All installed CMake packages check the explicit macOS
deployment setting (or `MACOSX_DEPLOYMENT_TARGET` when empty) and
versioned targets of enabled Apple compilers when you call
`find_package`. Check custom flags and compiler defaults separately.
For example, run `pkg-config --variable=macos_deployment_target zynum_blas`
or query `ZYNUM_BLAS_MACOS_DEPLOYMENT_TARGET` on `ZynumBLAS::shared`.
Each package uses its family name in the
[CMake target property](../../bindings/standard/README.md#macos-deployment).

## Relink a conventional application

To select a library without changing the calculation, run the
[CMake example with Zynum, OpenBLAS or oneMKL](../../examples/providers/README.md).

The combined Standard library is a serial LP64 option. Its installed manifest
lists the supported names. For ordinary BLAS, LAPACK and Sparse BLAS,
keep dimensions within signed 32-bit limits. For large sparse matrices,
[use the explicit `_64` functions](../../bindings/sparse/README.md#keep-dense-calls-lp64-and-use-64-bit-sparse-indices)
without changing the dense ABI. Use the selected provider's headers and
query that implementation for workspace sizes. A vendor extension is portable only if the other
provider implements it with the same calling convention. The
[consumer verification](../../bindings/standard/README.md#verify-a-consumer)
relinks C11 and C++20 objects without recompilation. Review
[provider-specific symbols, sparse handles and FFTW plans](../../bindings/standard/README.md#before-changing-providers)
before using the same object with a new library.

```cmake
find_package(ZynumStandard 0.0.1 CONFIG REQUIRED COMPONENTS shared)
target_link_libraries(myapp PRIVATE ZynumStandard::shared)
```

To detect missing functions at configure time, use
[`zynum_check_linked_symbol`](../../bindings/standard/README.md#check-a-required-function)
with any of the imported Zynum C library targets. It requires a C or C++
toolchain that can link an executable.

If dependencies add other BLAS headers before the SDK, select
`<zynum/standard/cblas.h>` and the corresponding qualified LAPACKE,
Sparse BLAS and FFTW headers. Check the linked image separately. A successful compile alone
does not establish which provider defines a symbol at runtime.

GNU Fortran projects can use the installed `blas.f90` and `fftw3.f03`.
[Configure a Fortran-only consumer](fortran.md#cmake-with-fortran-only).

## CBLAS and Fortran BLAS

From the standalone root, install the default compatibility build.

```sh
prefix="$(mktemp -d)/install"
zig build install-libraries --release=fast --prefix "$prefix"
PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
  pkg-config --cflags --libs zynum_blas
```

The BLAS-only package exports 157 CBLAS and 161 Fortran-compatible
symbols. With CMake use `find_package(ZynumBLAS CONFIG REQUIRED COMPONENTS shared)`
and link `ZynumBLAS::shared`. Keep signed 32-bit `CBLAS_INT` dimensions,
`size_t` index results and the standard enum sizes. The variadic
`cblas_xerbla` entry reports a diagnostic and returns. On Windows and Linux
arm64 the diagnostic includes the unexpanded format string. Code should
not depend on a provider-specific error message or termination policy.

Use the [reference CBLAS transpose values](https://github.com/Reference-LAPACK/lapack/blob/master/CBLAS/include/cblas.h)
accepted by each routine. The [OpenBLAS extension](https://github.com/OpenMathLib/OpenBLAS/blob/develop/cblas.h)
`CblasConjNoTrans` (114) is outside this interface. A caller compiled with
that extension can link successfully and leave the destination unchanged.
For a complex product requiring conjugation without transposition, conjugate
a separate input buffer and pass `CblasNoTrans`. `CblasConjTrans` would
also transpose the matrix.

C and C++ callers include `<zynum/blas/cblas.h>` or
`<zynum/blas/blas.h>`. GNU Fortran callers can compile
`include/zynum/blas/blas.f90` from the SDK. Use the published integer widths,
strides and leading dimensions. Foreign callers must provide valid backing
storage. [Fortran ABI reference](fortran.md).
Use `-DZYNUM_BLAS_CHECK_FORTRAN=ON` in the
[BLAS consumer](../../bindings/blas/cmake-consumer/CMakeLists.txt) to
relink a GNU Fortran object with both variants and an optional LP64 peer.

Linux and macOS install `libzynum_blas.a` and a shared library in `lib`.
The macOS archive installation requires Python 3. Use
`-Dcompat-headers=false` to omit the generated declarations and pkg-config
metadata. See the [C example](../../examples/cblas/README.md) and
[GNU Fortran example](../../examples/fortran/README.md) for compilation.
Adjust their paths to your prefix. On GNU/Linux, use an ELF runpath of
`$ORIGIN/../lib` for example executables installed in `bin` beside the
library directory. Static linkage on x86-64 GNU/Linux uses
`"$prefix/lib/libzynum_blas.a" -lm -pthread`.

### Windows CBLAS example

In PowerShell from the standalone root, use the GNU ABI and deploy the DLL
next to the executable.

```powershell
$work = Join-Path $env:TEMP ("zynum-" + [Guid]::NewGuid().ToString("N"))
$prefix = Join-Path $work "install"
zig build install-libraries -Dtarget=x86_64-windows-gnu --release=fast --prefix $prefix
zig cc -target x86_64-windows-gnu -std=c11 -I "$prefix/include" `
  examples/cblas/dgemm.c "$prefix/lib/zynum_blas.lib" -o "$work/dgemm.exe"
Copy-Item -LiteralPath "$prefix/bin/zynum_blas.dll" -Destination $work
& "$work/dgemm.exe"
```

For static linkage, specify the full path to
`lib/static/zynum_blas.lib` in place of the import library.

### Unload the BLAS shared library

Keep the library mapped until process exit unless you can independently
verify that all workers have exited. Calling `zynum_blas_shutdown()` alone
cannot establish this. [Shared library lifetime](fortran.md#shared-library-lifetime)

## CPU SDK

Install from the standalone root. The x86-64 GNU/Linux SDK build requires
GNU `objcopy`.

```sh
build_root=$(mktemp -d)
prefix="$build_root/cpu"
zig build --build-file bindings/cpu/build.zig \
  -Dexplicit-core=true -Doptimize=ReleaseFast --prefix "$prefix"
```

The SDK runs synchronously. Link `zynum_cpu` and include `<zynum/cpu.h>`
or the relevant domain header. View capacities count elements.
`zynum_workspace_v1` counts bytes and the call borrows the workspace
exclusively. The SDK preserves the calling thread's floating-point controls.
Software binary128 follows the bundled Zig runtime's rounding behavior.
[Complete installed-consumer examples](../../bindings/cpu/consumer.c)

| Header | Available calls |
| --- | --- |
| [`<zynum/dense.h>`](../../include/zynum/dense.h) | F64 NN/TN/NT and C128 TN/NC GEMM. Generalized symmetric F64 and Hermitian C128 eigensolvers. |
| [`<zynum/grid.h>`](../../include/zynum/grid.h) | F64 periodic stencil and iterative Poisson, with optional initial guess. |
| [`<zynum/fourier.h>`](../../include/zynum/fourier.h) | Native real and complex FFT plans and direct F64 Poisson. |
| [`<zynum/spectral.h>`](../../include/zynum/spectral.h) | F64 Chebyshev series and raw moments, widened by default with explicit binary64 variants. |
| [`<zynum/sparse.h>`](../../include/zynum/sparse.h) | F32, F64 and C128 CSR SpMV and SpMM. |

GEMM and the periodic stencil return a status. The larger solvers and
spectral operations also return reports. Consult the installed headers for
the layout, aliasing conditions and reporting fields before allocating. For
a generalized eigensolve, query the byte workspace and supply a full symmetric
or Hermitian matrix and a positive-definite metric. Read-only inputs may
overlap. Outputs and workspace must be separate from each other and both
inputs, including padding. F64 mirrors must be bitwise equal. C128 mirrors
must be exact conjugates with real diagonals. A failed solve preserves its
outputs. Set `max_iterations = -1` for the default QL limit or `0` for a
zero limit. Positive failing pivots use one-based numbering.

### Sparse products

`zynum_csr_spmv_{f32,f64,c128}_v1` accepts contiguous vectors.
`zynum_csr_spmm_{f32,f64,c128}_v1` applies one CSR operator to several
right-hand sides. Use one column per right-hand side in either storage
layout. For example, a row-major block of 16 probes has 16 columns and a
leading dimension of at least 16. The operation is
`Y = alpha * op(A) * X + beta * Y`. Select no transpose, transpose or
conjugate transpose. The constants for layout and operation match CBLAS.

Provide zero-based CSR offsets and column indices. Each array may use
signed 32-bit or 64-bit elements independently. Include the terminal row
offset. Duplicates, explicit zeros and unsorted columns are permitted.
Keep the entire declared output span separate from all inputs. The serial
calls check structure and aliasing before writing and allocate no workspace.
Keep leading dimensions nonnegative even for empty panels. Success reports
valid inputs and a completed operation. Computation uses the chosen scalar
precision, so a nonfinite input or an out-of-range intermediate can still
produce a nonfinite value. Rescale extreme inputs before the call.

[Complete SpMV and SpMM examples](../../bindings/cpu/sparse_consumer.c)

### CMake consumers

Linux, macOS and Windows install the `ZynumCPU` CMake package. Point
`CMAKE_PREFIX_PATH` to the installed or relocated prefix.

```cmake
find_package(ZynumCPU CONFIG REQUIRED COMPONENTS shared)
add_executable(example example.c)
target_compile_features(example PRIVATE c_std_11)
target_link_libraries(example PRIVATE ZynumCPU::shared)
```

Choose the `static` component and `ZynumCPU::static` for the archive.
The imported target supplies include paths and required Linux static
dependencies. For Windows shared linkage, locate the installed DLL via the
process DLL search path or put it alongside the executable.

The included fixture tests both linkage modes in C11 and C++20 with CMake
3.22 or newer. Use a GNU-target toolchain on Windows.
[Consumer project](../../bindings/cpu/cmake-consumer/CMakeLists.txt)

```sh
interface=bindings/cpu
cmake -S "$interface/cmake-consumer" -B "$build_root/consumer" \
  "-DCMAKE_PREFIX_PATH=$prefix"
cmake --build "$build_root/consumer"
ctest --test-dir "$build_root/consumer" --output-on-failure
```

### Reusable C transforms

Pass shape `{1, 1, n}` for a line or `{1, m, n}` for a matrix.
The FFT query reports table and workspace sizes in complex elements of
the selected precision. Check each returned status before using its data.
This runnable function transforms a four-point impulse.

```c
#include <zynum/fourier.h>

int main(void) {
    const zynum_fourier_shape_v1 shape = {1, 1, 4};
    zynum_fft_size_v1 size = zynum_fft_requirements_v1(shape, ZYNUM_FFT_C128);
    if (size.status != ZYNUM_STATUS_OK) return 1;

    zynum_complex_f64_v1 table[4], scratch[8], spectrum[4];
    const zynum_complex_f64_v1 samples[4] = {{1.0, 0.0}};
    if (size.table_elements > 4 || size.complex_workspace_elements > 8) return 2;
    zynum_fft_plan_v1 plan = zynum_fft_init_v1(
        shape, ZYNUM_FFT_C128, (zynum_buffer_view_v1){table, 4});
    if (plan.status != ZYNUM_STATUS_OK) return 3;

    zynum_status_v1 status = zynum_fft_execute_v1(
        plan, ZYNUM_FFT_FORWARD, (zynum_const_buffer_view_v1){samples, 4},
        (zynum_buffer_view_v1){spectrum, 4}, (zynum_buffer_view_v1){scratch, 8});
    if (status != ZYNUM_STATUS_OK) return 4;
    for (int i = 0; i < 4; ++i)
        if (spectrum[i].re != 1.0 || spectrum[i].im != 0.0) return 5;
    return 0;
}
```

Keep plans and tables live and immutable. Concurrent calls need separate
workspaces and destinations. Checked complex FFT supports exact in-place
execution. IEEE calls require distinct ranges and write directly.
[Transform normalization and Poisson algorithms](transforms.md)

For direct Poisson, use `zynum_grid_fourier_requirements_f64_v1` and
`zynum_grid_fourier_init_f64_v1` to size and prepare the table and multipliers.
Each solve needs separate RHS, solution and scratch grids of `points` doubles
and `line_elements` complex doubles. It projects out the source mean. Use
gradual underflow. A rejected residual sets `has_residual` and leaves the
solution intact.

For iterative Poisson, query
`zynum_grid_periodic_poisson_requirements_f64_v1` with the same options
used by the solve. `points` counts doubles per grid and `workspace_bytes`
covers any byte alignment. Declare disjoint full input, solution and workspace
ranges. A warm start can share read-only RHS storage or exactly match the
declared solution range, and it remains disjoint from the workspace. Read
`termination_reason` on numerical failure and read final residual and mean
fields only when `has_final` is set. The solver's action count excludes
the final verification.

### Spectral panels

Query `zynum_spectral_chebyshev_requirements_f64_v1` with the operation,
panel dimensions and number of orders, including order zero. Match the
result shape to the operation. A series returns the input shape. Moments
return one row per order and one column per input column. The
`_native_f64_v1` variants expose the same workspace and callback with
binary64 arithmetic. Check the shared
[interval and floating-point contract](patterns.md#interval-chebyshev-series-and-moments).

The callback applies the unscaled operator synchronously. Empty views
carry a null data pointer. A series calls the operator once per order above
zero, including an empty panel. Moments with zero columns skip callbacks.
Moments with zero rows and positive columns still run callbacks and publish
zero moments. A callback failure preserves the destination and reports its
nonzero return code and progress.

### Binary archives

Follow the same CPU SDK build with a fresh prefix and separate Zig caches.
Use Zig 0.17.1, Python 3 and GNU binutils. For Linux choose
`-Dtarget=x86_64-linux-gnu.2.31 -Dcpu=baseline -Ddispatch=dynamic`.
For Windows choose `-Dtarget=x86_64-windows-gnu -Dcpu=baseline
-Ddispatch=dynamic -Dstrip=true`. The Windows packager requires AMD64 COFF
support and can run from the mounted source and install paths in WSL.

After verifying the source manifest, pass its digest to the chosen packager.
Replace the Linux script and output suffix with the Windows script and
`.zip` for a Windows installation.
[Linux packager](../../bindings/cpu/package_linux.py) · [Windows packager](../../bindings/cpu/package_windows.py)

```sh
sha256sum --strict --check SOURCE-SHA256SUMS
source_digest=$(sha256sum SOURCE-SHA256SUMS | cut -d ' ' -f 1)
python3 bindings/cpu/package_linux.py \
  --prefix "$prefix" --source-sha256 "$source_digest" \
  --output "$build_root/zynum-cpu-linux-x86_64.tar.gz"
```

To verify reproducibility, build and package two extractions from distinct
absolute paths using separate caches and identical tools and options.
Compare archive hashes. Inspect `SHA256SUMS` if they differ. The SDK archive
contains headers, libraries, metadata and notices. `SOURCE.json` records
the source manifest digest. Windows includes the DLL, import library and
normalized static archive.
