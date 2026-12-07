# Zynum

[![Zig 0.17](https://img.shields.io/badge/Zig-0.17-f7a41d?logo=zig&logoColor=white)](https://ziglang.org/)
[![status: beta](https://img.shields.io/badge/status-beta-orange)](#stability)
[![license: LGPL-3.0-or-later](https://img.shields.io/badge/license-LGPL--3.0--or--later-blue.svg)](LICENSE)

Zynum is a Zig-native CPU numerical library for dense matrix operations,
periodic grids, and spectral recurrences. The standalone package provides
typed Zig views, caller-selected execution resources, and a versioned C SDK
with caller-owned workspace. Start with the [standalone guide](docs/standalone.md)
to stage the package, choose a profile, and verify an independent consumer.

The development checkout also provides BLAS Level 1–3 routines with CBLAS
and Fortran entry points, LAPACK factorizations and solvers, sparse formats
and operations, and FFTW-compatible FFT code. The
[capability map](docs/scientific.md) describes their scope and validation.

## Quick start

Use **Zig 0.17.1** for the standalone package and the commands below.

### Zig

Import `zynum` and use its domain namespaces in either standalone profile.

| Namespace | Operations |
| --- | --- |
| `zynum.dense` | Matrix views, F64 and C128 products, and `generalizedEigen` |
| `zynum.grid` | Periodic Laplacian and Poisson solve, with optional initial grid |
| `zynum.spectral.chebyshev` | F64 series and raw moments |
| `zynum.execution` | Caller-selected serial or concurrent resources and contexts |

Run the [Zig example](examples/zig/README.md) from the development checkout or the
unpacked standalone source root.

```sh
zig build --build-file examples/zig/build.zig run
```

The standalone package accepts `.compatibility = false` in the dependency
options. This profile retains the domain API and excludes the historical BLAS,
LAPACK, and sparse facades and the BLAS compatibility install step. Try the
same example in the unpacked standalone source root.

```sh
zig build example -Dcompatibility=false --release=fast
```

### C and C++

Include `<zynum/cpu.h>` and link `zynum_cpu`. The domain headers also work
individually. The v1 CPU interface takes caller-owned views and workspace.
Use the [CPU C installation and consumer guide](docs/standalone.md#cpu-c-interface)
for the independent install command and the Linux C11 example. CMake consumers
can select `ZynumCPU::static` or `ZynumCPU::shared` from a relocated SDK
prefix. The [standalone validation record](docs/standalone.md#local-beta-milestone)
covers C11, C++20 and both Zig profiles on x86-64 GNU/Linux and Windows GNU.

### BLAS compatibility

The development checkout's default build installs static and shared BLAS
libraries, C headers, Fortran source, and pkg-config metadata under `zig-out/`.
The standalone source package provides the `install-libraries` step in its
default profile for the same compatibility interface.

```sh
zig build --release=fast -Ddispatch=dynamic
```

Dynamic dispatch selects supported CPU kernels. In the compatibility API, set
`ZYNUM_MAXIMUM_THREADS` before the first call to cap workers. To specialize a
build for the local CPU, use `zig build -Dcpu=native --release=fast`.

For the Linux CBLAS example, include `<zynum/blas/cblas.h>` and link
`zynum_blas`.

```sh
cc examples/cblas/dgemm.c -I zig-out/include -L zig-out/lib -lzynum_blas \
  -Wl,-rpath,zig-out/lib -o zig-out/dgemm
./zig-out/dgemm
```

The development checkout also has a separate [checked C/Fortran interface](docs/interop/README.md)
for Cholesky and CSR SpMV. Its install step is `zig build install-checked-abi --release=fast`.
See the [build and API guide](docs/development_and_usage.md) and
[C/Fortran compatibility guide](docs/fortran_compatibility.md) for details.

## Performance

The following charts measure the BLAS module.

Measured on **2026-10-10** at source [`4ef1065`](https://github.com/kaix-huang/Zynum/commit/4ef1065691d80439e9286f2f4d5ff758f0818e05),
using **Zig 0.17.0**, Apple M5, and macOS 27.0.1. The baseline-CPU,
dynamic-dispatch `fast` build is compared with **Accelerate and OpenBLAS 0.3.34**
using six cyclically interleaved fresh-process measurements per case.
**Higher is better.** Zynum uses its default thread policy; comparator thread
caps are 10. The charts show the median statistic for each library.

![Level 1 performance](docs/assets/benchmarks/current/level1.svg)

*Level 1: 46 real/complex vector cases, including 8 KiB and 8 MiB copies;
median process rates in Gops or GB/s as labeled.*

![Level 2 performance](docs/assets/benchmarks/current/level2.svg)

*Level 2: 60 cases at n=128, 256, 512; median process rates in GFLOP/s.
Timings include Python/ctypes call overhead.*

![GEMM performance](docs/assets/benchmarks/current/gemm.svg)

*GEMM: four scalar types across 42 NN column-major shapes; GFLOP/s from
median per-call timings. This covers GEMM, not every Level 3 operation.*

Performance varies by operation, shape, hardware, and thread policy.
See [methodology, data, and reproduction commands](docs/performance/README.md)
for the complete scope and measurement limitations.

## Documentation

| Topic | Guide |
| --- | --- |
| Build, install, and APIs | [User guide](docs/users/README.md) · [Standalone package and CPU SDK](docs/standalone.md) |
| Scientific modules and interfaces | [Capability map](docs/scientific.md) · [LAPACK](docs/lapack/README.md) · [Sparse](docs/sparse/README.md) · [Generated interfaces](docs/interop/README.md) |
| Design and runtime dispatch | [Architecture](docs/architecture.md) |
| Tests and contribution checks | [Contributor guide](docs/contributors/README.md) |
| Benchmarking and kernel design | [Performance guide](docs/performance/README.md) |
| Support and security | [Support](SUPPORT.md) · [Security](SECURITY.md) |

## Stability

Zynum is **0.0.1-beta**. The BLAS module is available for evaluation and
integration; Zig API names, dispatch policy, and internal layout may change.
Initial [LAPACK](docs/lapack/README.md) and [Sparse](docs/sparse/README.md)
modules expose portable checked Zig APIs. [Comparison tools](bench/modules/README.md)
cover real Cholesky/LU and CSR products; broader operation and platform coverage
remain [in progress](docs/roadmap.md). The separate checked C/Fortran ABI is
experimental revision 1.

## License

[LGPL-3.0-or-later](LICENSE). [COPYING](COPYING) contains the incorporated
GPL v3 terms; both license files accompany distributions.
