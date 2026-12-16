# Roadmap

Zynum is a beta Zig numerical library. The standalone package provides typed
BLAS, LAPACK and sparse operations, CBLAS and Fortran BLAS libraries,
Fourier transforms, periodic Poisson solvers, and composable matrix-free
methods. The CPU C SDK exposes versioned descriptors for a subset of native
operations. The optional GPU module documents its own supported devices,
algorithms and limits. See the [package guide](../README.md) for current
interfaces and the [changelog](../CHANGELOG.md) for release history.

## Compatibility and correctness

- Preserve conventional CBLAS and Fortran symbol names, parameter layouts
  and generated declarations. Keep independent installed-consumer checks
  for both library linkage modes.
- Stabilize public Zig facades and document view, workspace, ownership,
  aliasing and error behavior. Continue to exercise both public profiles
  through downstream examples.
- Extend cases for packed, banded and triangular storage, row-major
  CBLAS, complex arithmetic, exceptional values and invalid arguments.
  Cover explicit resource exhaustion and failed submissions alongside
  successful numerical paths.
- Extend reusable plans and shared operator composition with numerical error
  and residual criteria for each covered precision and layout. Retain
  caller control of scratch, arithmetic mode and execution resources.

## CPU kernels and measurement

- Continue tuning small and medium real and complex GEMM, and vector and
  matrix-vector cases with representative shape and stride distributions.
  Use portable fallbacks across AArch64 and x86-64 with explicit feature
  admission for specialized bodies.
- Keep shape policy, task planning and packing in shared code. Describe
  architecture state and hard feasibility in each candidate contract.
  Use native boundary and state-restoration checks before promoting
  experimental SVE, SME, AMX, AVX or AVX-512 routes.
- Retain BLAS reports and probes, the LAPACK and CSR workers, and
  comparison tooling for independently checked measurements. Add small
  deterministic tool fixtures as reporting formats evolve.
- Expand coverage on native Arm, Intel and AMD systems. Track compile
  coverage, native correctness and native benchmark results independently.
  Retain exact flags, representative sweeps and rollback criteria when
  changing a default dispatch rule.

## Domain and device work

- Broaden dense factorizations, linear solves and eigenproblem coverage
  in Zig. Review batched interfaces and additional C interoperability
  where a clear calling and workspace contract exists.
- Expand FFT and sparse plan coverage with explicit layout, precision,
  allocation and lifetime rules. Keep ordinary CPU builds independent
  of external numerical providers.
- Extend device-native dense and sparse operations and composed actions
  using caller-owned GPU state. Establish numerical correctness and
  practical limits on each advertised capability before broadening the
  supported matrix. Compare device measurements at matched precision and
  data placement.

## Stable release criteria

A stable release needs a reviewed Zig API and ABI compatibility policy,
documented threading and runtime controls, a supported target and compiler
matrix, and durable release and downstream consumer checks. Publish
reproducible data for specific performance claims. Include documentation for
redistribution of source and the advertised library artifacts with the
[license texts](../LICENSE) and [release checklist](contributors/release.md).
