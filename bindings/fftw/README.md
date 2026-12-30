# Zynum serial FFTW compatibility SDK

This opt-in SDK exports the 48 double-precision FFTW3 functions in
`fftw3.f64.serial-v1`. It covers serial complex, real and real-to-real FFTs,
including 3-D real FFTs and batched guru64 Hartley transforms. It
uses Zynum's existing FFT plans and reference-compatible Core. The installed
manifest identifies the target ABI. Supported producer targets are Apple
arm64 and GNU/Linux x86-64 SysV LP64.

## Install

From the Zynum source root with Zig 0.17.1 and Python 3 installed:

```sh
(cd bindings/fftw && zig build -Doptimize=fast --prefix /path/to/sdk)
```

The default build selects CPU kernels at runtime. See
[CPU build options](../standard/README.md#choose-a-cpu-build) before
supplying `-Dcpu` or `-Ddispatch`.

For GNU/Linux x86-64 static archives the producer additionally uses GNU or
LLVM `objcopy`. Supply `-Dobjcopy=/path/to/llvm-objcopy` when needed.
Apple arm64 static archives use the Apple Command Line Tools to isolate the
public FFTW symbols from the bundled compiler runtime.

The install contains `include/zynum/fftw/fftw3.h`, `fftw3.f03`, the ABI manifest,
static and shared `libzynum_fftw`, CMake and pkg-config metadata, and license
notices. Use `-I/path/to/sdk/include/zynum/fftw` to compile `<fftw3.h>`.

## Use with CMake or pkg-config

```cmake
find_package(ZynumFFTW 0.0.1 CONFIG REQUIRED COMPONENTS shared)
target_link_libraries(my_program PRIVATE ZynumFFTW::shared)
```

Set `CMAKE_PREFIX_PATH` to the installation directory. Alternatively select
`COMPONENTS static` and link `ZynumFFTW::static`. On Linux the static target
carries its math and thread dependencies. The imported targets expose
`ZYNUM_FFTW_ABI=1`, `ZYNUM_FFTW_PROFILE=fftw3.f64.serial-v1` and
`ZYNUM_FFTW_TARGET_CONTRACT` metadata.

The conventional header name is scoped to the selected target's include path.
For GNU Fortran, use the installed `fftw3.f03`.
[Build a Fortran-only application](../../docs/users/fortran.md#cmake-with-fortran-only).

An external FFTW provider can be selected in another build instead. For ELF
and static applications select one provider for all `fftw_*` functions and
keep each plan and allocated buffer within that provider. In particular, a
plan created by one provider may never be executed or freed by another.
Applications selecting several Zynum compatibility families should use a
qualified unified compatibility artifact so those families share one Core
owner.

The shell example assumes an installation path without spaces. For paths
with spaces use the CMake target above.

```sh
export PKG_CONFIG_PATH=/path/to/sdk/lib/pkgconfig
cc $(pkg-config --cflags zynum_fftw) main.c \
  $(pkg-config --libs zynum_fftw) -o my_program
```

Provide a runtime library path for a shared executable, as with other installed
shared numerical libraries.

## Contract and limits

- The FFTW forward sign is negative. Forward and inverse transforms are
  unnormalized. A round trip requires division by its transform size.
- Use valid FFTW dimensions, buffer spans, strides, aliases, and live plans.
  Release plans with `fftw_destroy_plan` and allocated arrays with `fftw_free`.
  The SDK does not export `fftw_cleanup`. If the application also targets a
  library with that optional shutdown step, check for the function at link
  time and guard the call. Always destroy individual plans first.
- Treat the spectrum passed to a complex-to-real transform as scratch,
  even for separate input and output arrays. `FFTW_ESTIMATE` controls
  planning. It does not preserve the input during execution. If you need
  the spectrum again, keep a copy or regenerate it. A multidimensional
  [input-preserving plan](https://www.fftw.org/fftw3_doc/Planner-Flags.html)
  may be unavailable.
- `FFTW_ESTIMATE` and `FFTW_UNALIGNED` are supported for the tiled Hartley
  path. The planner uses fixed internal algorithms and does not persist wisdom
  or expose FFTW's complete planner, thread-control, MPI or single-precision
  interfaces. Unsupported plan parameters can return a null plan. Execution
  calls with invalid plan/buffer contracts or failed resource admission may
  fail-stop because the FFTW API has no status return for execution.
- Keep the library mapped until process exit. The underlying standalone Core
  owns a process-lifetime execution context. Explicit resource providers
  are available through the native Zynum interfaces.

## Reusing a complex one-dimensional plan

Create one `fftw_plan_dft_1d` per length, sign and in-place layout. Use
`fftw_execute_dft` for replacement arrays. Concurrent calls may share
the read-only plan when their buffers are disjoint. Wait for all calls to
finish before destroying the plan. The nonzero prefix can change between
calls. Planning does not inspect the samples.

For lengths from 16 through 2²⁰, the double-precision complex planner
retains tables of 16-byte complex values. A length `n` factored entirely
by 2, 3, 5, 7, 11 and 13 takes `n − 1` entries. Otherwise let `m` be the
smallest power of two at least `2n − 1`. Two Bluestein grids and the
shared chirps take `3m − 2 + n` entries, plus `m` temporary entries at
plan creation. Each execution has separate scratch space. For example,
10,239 points require about 1.66 MiB of retained tables.

For power-of-two complex transforms with exact conjugate-reflection
symmetry, execution can use native arithmetic for strongly noncancelling
real spectra or a two- or three-term compensated half-length FFT for
smaller coefficients. Each execution checks symmetry and the magnitude of the
non-axial coefficients before accepting either result. The existing
widened transform remains available for deeper cancellation, extreme
ranges and inputs with a nonzero imaginary spectrum. The checked native
interface retains its own widened policy.

The planner can select a smaller convolution for trailing zeros. A change
of algorithm can alter rounding. Compare a spectrum against a trusted
reference with a normwise bound and check small observables with a
separate absolute tolerance.

## Reusing a Hartley plan

Use `fftw_plan_r2r_1d` with `FFTW_DHT` and run it with
`fftw_execute_r2r`. The Hartley transform uses the sum of the cosine and
sine terms. For a forward DFT of real input, bin `k` equals
`real(X[k]) − imag(X[k])`. Two Hartley transforms return `n` times the
original samples.

At lengths 64 through 2²⁰ the contiguous double-precision plan keeps a
read-only FFT table. Even lengths use a half-length complex transform,
odd lengths a full one. Follow the same lifetime and concurrency rules
as for a complex plan. Planning does not depend on sample values.
Cancellation or a risk of overflow can require wider arithmetic or
direct summation. Allow for quadratic work in these exceptional cases.
This selection applies to the one-dimensional routine. Batched and
strided plans have separate implementations.

The package's installed consumer checks compare against direct DFT and
Hartley formulas and verify normalization, plan reuse and concurrent
new-array execution on disjoint buffers. Optionally use an original FFTW
header and library to check the finite declarations and relink the same C and
C++ caller objects:

```sh
cmake -S bindings/fftw/cmake-consumer -B /path/to/test -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/sdk \
  -DZYNUM_FFTW_PEER_HEADER=/path/to/fftw/include/fftw3.h \
  -DZYNUM_FFTW_PEER_LIBRARY=/path/to/fftw/lib/libfftw3.so
cmake --build /path/to/test
ctest --test-dir /path/to/test --output-on-failure
python3 -B bindings/fftw/cmake-consumer/check_package.py /path/to/sdk
python3 -B bindings/fftw/cmake-consumer/check_exports.py /path/to/sdk
```
