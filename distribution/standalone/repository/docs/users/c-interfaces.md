# C, C++ and Fortran

Use the BLAS library for the conventional CBLAS or Fortran interface.
Use the separate CPU SDK for the versioned dense, grid, FFT and spectral
interfaces. Both use caller-owned data.

## CBLAS and Fortran BLAS

From the standalone root, install the default compatibility build.

```sh
prefix="$(mktemp -d)/install"
zig build install-libraries --release=fast --prefix "$prefix"
PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
  pkg-config --cflags --libs zynum_blas
```

C and C++ callers include `<zynum/blas/cblas.h>` or
`<zynum/blas/blas.h>`. GNU Fortran callers can compile
`include/zynum/blas/blas.f90` from the SDK. Use the published integer widths,
strides and leading dimensions. Foreign callers must provide valid backing
storage. [Fortran ABI reference](fortran.md)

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
