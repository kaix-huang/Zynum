# Zynum Standard

Use this serial CPU library when one application calls several conventional
numerical interfaces. The C and C++ sources use the usual header and function
names. Choose the provider at link time. All families in this library share
a single Zynum Core with a one-thread limit.

| Interface | Implemented surface | Exports |
| --- | --- | ---: |
| `<cblas.h>` | LP64 CBLAS, including GEMMTR and the four AXPBY extensions | 157 |
| `<blas.h>` | GNU Fortran BLAS calling convention and companion entries | 161 |
| `<lapacke.h>` | 14 routines, their work entries and the complex constructor | 29 |
| [Traditional LAPACK](../../docs/users/fortran.md#gnu-fortran-lapack) | GNU Fortran LP64 subroutines | 14 |
| `<fftw3.h>` | Serial double-precision complex, real and real-to-real FFTW3 | 48 |
| `<mkl_spblas.h>` | [LP64 Sparse BLAS](../sparse/README.md) handles, CSR/CSC SpMV and SpMM | 25 |
| `<mkl_spblas.h>` | [Explicit `_64` sparse calls](../sparse/README.md#keep-dense-calls-lp64-and-use-64-bit-sparse-indices) in the same library | 25 |

The installed `include/zynum/standard/abi_manifest.json` lists the 459 exported
names and identifies the target. The supported producer targets are GNU/Linux
x86-64 and macOS arm64. Only the documented subsets are interchangeable.
A program using additional symbols, an ILP64 ABI or another Fortran calling
convention needs a corresponding provider.

## Calling GEMM from worker threads

Each Standard call uses one thread. Independent host threads may call
`cblas_dgemm` and `cblas_zgemm` concurrently, including on first use.
They can share read-only inputs. Give each call its own output elements
and keep them separate from all inputs. Finish the calls before changing
library state or releasing storage. Each call may need packing space, so
budget for all active calls and measure the complete operation.

The CMake targets expose both `ZYNUM_STANDARD_THREAD_LIMIT=1` and
`ZYNUM_STANDARD_GEMM_CONCURRENT=1`. Check both before distributing a
matrix product across workers. Older installations without the second
property make no concurrency promise. For a different provider, check
its own threading and reentrancy contract. The separate BLAS package
can use internal parallelism.

To exercise this contract with a peer in the installed consumer tests, add
`-DZYNUM_STANDARD_COMPARE_CONCURRENT_GEMM=ON` to the peer configuration.
Only enable this test for a library that allows concurrent GEMM calls.

## Before changing providers

Use the manifest as a list of what this package exports. To relink a
client, restrict its dependencies to the intersection of its providers.
For example, a macOS arm64 check against OpenBLAS 0.3.34 and FFTW 3
found no peer definition of `cblas_scabs1`, `cblas_dcabs1`, the four
`cdot[cu]_sub_` and `zdot[cu]_sub_` helpers, or the two Zynum shutdown
hooks. An identical spelling does not establish the calling convention
of a [Fortran error hook](../../docs/users/fortran.md#invalid-parameters).

In C, including `<complex.h>` first can change `fftw_complex` from a pair
of doubles to a native complex value. A LAPACKE header can include that
header indirectly. If your code indexes `v[i][0]` and `v[i][1]`, define
`FFTW_NO_Complex` before the FFTW header. See the
[FFTW complex number convention](https://www.fftw.org/fftw3_doc/Complex-numbers.html).
A compatible declaration permits compilation. Never pass a plan to
another FFTW implementation or link a second provider to supply missing
plan operations.

Apply the same rule to sparse handles. Create, use and destroy each handle
with the same provider. Keep its borrowed arrays alive until destruction.
Link Standard alone when using both dense and sparse calls. The standalone
Sparse LP64 package supplies the same two families for a sparse-only client.
Linking both libraries duplicates execution state. A vendor library added
for unsupported operations can also intercept calls to shared symbols.

## Install and link

Build from the source root with Zig 0.17.1, Python 3.9 or newer and platform
build tools (GNU or LLVM objcopy on Linux, Apple Command Line Tools on macOS).
The build uses `python3` to generate declarations. If needed, pass
`-Dhost-python=/path/to/python3` to `zig build`.

```sh
prefix="$PWD/../zynum-standard"
(cd bindings/standard && zig build -Doptimize=ReleaseFast --prefix "$prefix")
```

Compile clients including the C headers as C11 or C++11 or later. The ABI
checks use C11 generic selection and compile-time assertions. In a legacy
C99 application, a small C11 translation unit can include the headers and
expose only the operations the rest of the application uses.

Pass `-DCMAKE_PREFIX_PATH="$prefix"` when configuring the consumer. For a
C target with CMake 3.22 or newer, select the language standard explicitly.

```cmake
find_package(ZynumStandard 0.0.1 CONFIG REQUIRED COMPONENTS shared)
target_compile_features(myapp PRIVATE c_std_11)
target_link_libraries(myapp PRIVATE ZynumStandard::shared)
```

For a C++ target use `cxx_std_11` in place of `c_std_11`.
For archive linkage use `COMPONENTS static` and `ZynumStandard::static`.
Both imported targets set the include path and platform link dependencies.
When other SDKs add generic headers to the same search path, include
`<zynum/standard/cblas.h>`, `<zynum/standard/lapacke.h>`,
`<zynum/standard/mkl_spblas.h>` and `<zynum/standard/fftw3.h>` to select the provider explicitly. The headers
identify ABI 1 through `ZYNUM_CBLAS_ABI_VERSION`, `ZYNUM_LAPACKE_ABI_VERSION`,
`ZYNUM_SPARSE_ABI_VERSION` and `ZYNUM_FFTW_ABI_VERSION`.
For pkg-config, add `$prefix/lib/pkgconfig` to `PKG_CONFIG_PATH` and use
`pkg-config --cflags --libs zynum_standard`. Use `--static` for private
dependencies when selecting the archive. Configure the runtime search path
when distributing a shared installation.

CMake verifies that the installed declaration files and ABI manifest
match this build before publishing either target. Keep them together when
relocating or upgrading an installation. This detects mixed development
files. Check the linked library and exported symbols separately.
CMake accepts the numeric version as a compatibility request. It rejects
`0.0.1 EXACT` for this beta because the installed version has a suffix.
For a precise release check, compare `pkg-config --modversion zynum_standard`
with the full version including its suffix. Pin the source revision for
reproducible builds.

GNU Fortran clients can call the 14 LAPACK routines by name. Compile
the optional [`lapack.f90` module](../../docs/users/fortran.md#gnu-fortran-lapack)
for argument checks. Use `blas.f90` for BLAS and `fftw3.f03` for FFTW.
[Build a Fortran-only application](../../docs/users/fortran.md#cmake-with-fortran-only).

## Check a required function

When a compiler and linker are available, test the functions you use.
For example, this CMake 3.22 project needs double-precision CSR matrix
multiplication and links one provider.

```cmake
find_package(ZynumStandard CONFIG REQUIRED COMPONENTS shared)
foreach(symbol IN ITEMS mkl_sparse_d_create_csr mkl_sparse_d_mm mkl_sparse_destroy)
    zynum_check_linked_symbol(ZynumStandard::shared ${symbol} zynum/standard/mkl_spblas.h linked)
    if(NOT linked)
        message(FATAL_ERROR "Missing ${symbol} or unable to link the selected SDK")
    endif()
endforeach()
target_link_libraries(myapp PRIVATE ZynumStandard::shared)
```

The optional helper uses [CheckSymbolExists](https://cmake.org/cmake/help/v3.22/module/CheckSymbolExists.html).
It compiles and links an executable with the imported target on every
configure. It never runs the executable. Enable C or C++ and use a
toolchain that reports unresolved symbols. The probe tests ordinary
external functions in the link closure. A macro, a second library or a
linker allowing unresolved references can mask a missing definition.
Check the [defining image](#verify-a-consumer) separately. Fortran-only
projects can link a small caller using the installed declarations.

On GNU/Linux, the Standard shared library retains SONAME
`libzynum_standard.so.1`. The original symbols keep `ZYNUM_STANDARD_1`.
The 25 ordinary Sparse BLAS names keep `ZYNUM_STANDARD_1.1`. The 25
explicit `_64` names use `ZYNUM_STANDARD_1.2`. The real and complex
`GETRF`, `GETRS` and `POTRS` symbols for both C and Fortran use
`ZYNUM_STANDARD_1.3`. This lets the GNU loader detect a missing group at
startup. Object files retain unversioned references for relinking.
See [how to reuse LU or Cholesky factors](../lapacke/README.md#reuse-a-factorization).
On macOS the install name and compatibility version stay unchanged.
Verify the deployed library on each platform.

## Choose a CPU build

The Standard, FFTW, Sparse and LAPACKE packages accept the same CPU options.

| Build flags | Where to run the library |
| --- | --- |
| Default (`-Ddispatch=auto`) without `-Dcpu` | On the selected platform. The library selects available CPU kernels at runtime. |
| `-Ddispatch=dynamic` | Same portable build, even if a parent build supplies CPU features. |
| `-Dcpu=native` or another explicit CPU with automatic dispatch | Only on machines supporting the selected features. |
| `-Ddispatch=specialized` | Fixed CPU, using the baseline if no CPU was specified. |

The manifest identifies the calling convention and platform. It cannot verify
the CPU features of a deployment machine. For a portable binary, leave the CPU
unspecified. To compare dispatched kernels, set `ZYNUM_MAX_ISA=baseline`
before starting a fresh process. This limits the selected kernels and cannot
make a specialized binary portable.

### macOS deployment

The default macOS build uses Zig's platform deployment range. To pin a
minimum version, pass the same value to Zig and the consumer. For example,
use `-Dtarget=aarch64-macos.15.0` for the library and
`-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0` for the application. The explicit
`-Dtarget=native` can require the build host's OS patch version.

Both `ZynumStandard::static` and `ZynumStandard::shared` report the minimum
in `ZYNUM_STANDARD_MACOS_DEPLOYMENT_TARGET` on macOS. For pkg-config, run
`pkg-config --variable=macos_deployment_target zynum_standard`. Check the
final executable and its other libraries before distributing a release.

## Switching providers

The [two-equation example](../../examples/providers/README.md) selects a
provider in CMake and checks both the pivot indices and the residual.

1. Compile against one consistent set of LP64 headers. CBLAS dimensions and
   LAPACKE integers are signed 32-bit. CBLAS index returns use `size_t`.
   Recompile callers of the earlier 32-bit CBLAS index preview against the
   current headers and update foreign declarations and function pointers.
   Match complex representation, enum size and Fortran string conventions.
   For Linux oneMKL, a native GNU Fortran caller requires the
   [GNU LP64 interface](../../docs/users/fortran.md#selecting-the-linux-onemkl-interface).
2. Select a single definition of each symbol in a process. Use this combined
   library on its own, or link the program to the required external providers.
   Do not mix static and shared copies, separate Zynum compatibility libraries
   or another Core owner in that link. If using CMake, check the final
   [link target](#check-a-static-wrapper) as well as the direct dependencies.
3. Query workspace sizes from the selected provider. Check LAPACK or LAPACKE INFO and
   FFTW plan creation. Keep plans, buffers, allocation and destruction with
   the same provider. Keep the library loaded for the lifetime of the process.
   A provider change requires relinking or a compatible replacement at process
   startup. Hot switching a live context is unsupported.
4. Test the [operation flags](../../docs/users/c-interfaces.md#cblas-and-fortran-blas)
   and numerical invariants the application needs. Compare residuals and
   orthogonality for eigensolvers. For repeated eigenvalues compare the
   projector `Q Q^H` of the whole eigenspace. Individual vectors can differ
   by a rotation within that space. Use scale-aware tolerances for reductions
   because summation order and fused arithmetic can vary.

The [LAPACKE](../lapacke/README.md) and [FFTW](../fftw/README.md) contracts
describe matrix storage, work queries, supported flags, normalization and
failure modes. For applications that need explicit execution grants, checked
spans or device storage use the corresponding native APIs separately.

## Check a static wrapper

For an application that includes Zynum headers through a library's public
API, link the library to its provider with `PUBLIC`. That propagates the
headers and the usual compatible interface checks. A static library may
also hide its implementation with `PRIVATE`. In that case, CMake passes
the link dependency on to the final executable but can skip the interface
check. With CMake 3.30 or newer, add the following check in the directory
that defines the executable or shared library.

```cmake
find_package(ZynumStandard CONFIG REQUIRED COMPONENTS shared)
add_library(solver STATIC solver.c)
target_link_libraries(solver PRIVATE ZynumStandard::shared)
add_executable(app main.c)
target_link_libraries(app PRIVATE solver)
zynum_require_single_owner(app)
```

Before linking each configuration, the check requires exactly one distinct
execution owner from participating Zynum targets. Reusing the same owner
through several archives is fine. Two different ones, or none, stop the
link. The check uses CMake's [transitive link properties](https://cmake.org/cmake/help/latest/prop_tgt/TRANSITIVE_LINK_PROPERTIES.html).
A runtime-loaded library, an opaque shared object, an older package without
this metadata or a raw library path can hide additional definitions. Inspect
the final link line and loaded libraries when using those or an older CMake.
The check does not compare a third-party numerical library's ABI.

## Verify a consumer

```sh
build="$PWD/../zynum-standard-client"
cmake -S bindings/standard/cmake-consumer -B "$build" \
  -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_BUILD_TYPE=Release
cmake --build "$build"
ctest --test-dir "$build" --output-on-failure
```

The tests use the same C11 and C++20 objects for both linkage choices and
check the defining image of every shared export. To relink those objects with
an independent provider, configure a fresh build with, for example,
`-DZYNUM_STANDARD_PEER_LIBRARIES="/path/libopenblas.so;/path/libfftw3.so"`.
The peer must supply every entry used by the dense example, including LAPACKE.
The mixed example also checks `A V = V Λ` with sparse multiplication and
reuses the handle across FFT calls. Both Zynum linkage choices run it by
default. Add `-DZYNUM_STANDARD_COMPARE_SPARSE=ON` to run the same object
with a peer that supplies all four interfaces, such as LP64 oneMKL.
For a peer that also exports the `_64` functions, add
`-DZYNUM_STANDARD_COMPARE_EXPLICIT64=ON`. This client holds both sparse
handles simultaneously and checks each product against the dense result.
This exercise verifies the selected calls. Compare numerical results with
problem-specific tolerances when switching a production workload.
