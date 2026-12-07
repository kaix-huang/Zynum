# Changelog

All notable changes to Zynum will be documented in this file.

Zynum uses Semantic Versioning after the first stable release. Before 1.0, the
Zig API, package layout, runtime controls, and performance policy may still
change. Standard BLAS ABI compatibility is a core project goal.

## 0.1.x - Unreleased

The `0.1.x` line continues BLAS completion and performance work and introduces
LAPACK and Sparse foundations.

### Added

- Standalone Zig domain APIs and a versioned CPU SDK for F64 and C128 matrix
  products and generalized eigensolves, F64 periodic grid operations, and F64
  Chebyshev series and moments. Both Zig profiles supply the domain APIs.
- Independent numerical fixtures for the installed CPU SDK on Linux and
  Windows, with an optional OpenBLAS preflight and a per-case timing worker
  for dense operations. See the [standalone validation record](docs/standalone.md#local-beta-milestone).
- Relocatable `ZynumCPU` CMake targets for explicit static and shared
  linkage on Linux and Windows.
- Optional Linux peer consumers and a common runner for equal-accuracy
  dense, periodic Poisson and spectral comparisons against an installed
  CPU SDK.
- The spectral peer comparison includes a non-power-of-two symmetric interval
  for both Chebyshev series and raw moments.
- Periodic Poisson solves with a caller-supplied initial grid in Zig and C.
  A repeated solve can reuse the previous solution in the same buffer.

- Scientific integration: finite LP64/ILP64 LAPACKE profiles, complex/mixed-index
  Sparse products and solves, f32/f64 FFTW profiles, Hermitian drivers and common
  operator algorithms over shared Core, Context, workspace and execution owners.
  Optional interfaces remain explicitly selected and finitely qualified.
- Standalone `tools/generate_interfaces.py` entry point for existing profile
  renderers and a read-only drift check of all committed accepted selections.
- Current capability/ownership map and separate interface contracts, historical
  checkpoints and validation record under `docs/`.

- Initial `zynum-lapack` Zig module: checked real/complex single/double-precision
  Cholesky, rectangular pivoted LU and multiple-right-hand-side solves. Real
  operations include compact Householder QR, Q/Qᵀ application, prefactored
  least squares, symmetric Jacobi eigenproblems and thin Jacobi SVD with explicit
  workspace, convergence and numerical-failure contracts.
- Initial `zynum-sparse` Zig module: checked borrowed CSR with signed/unsigned
  32/64-bit indices, real/complex normal/transposed/adjoint SpMV and SpMM,
  borrowed CSC/COO and conversion to sorted CSR using caller-owned buffers.
  Conversions preserve duplicate entries and their relative order. Real CSR
  triangular solves and unpreconditioned CG provide checked caller workspace;
  CG verifies a fresh widened true residual before claiming convergence.
- Top-level `zynum.lapack` and `zynum.sparse` namespaces, independent test roots,
  focused test steps, and module documentation. These portable implementations
  use caller-owned storage and no external computation backend.

- Experimental checked C/Fortran ABI revision 1 in the separate `zynum_checked`
  library: eight real Cholesky factor/solve and CSR SpMV functions, explicit
  lengths and fixed-width status/layout contracts, generated C and ISO_C_BINDING
  interfaces, opt-in installation, and supplemental C/C++/Fortran consumers.
- Source-bound real Cholesky/LU and CSR SpMV/SpMM comparison tools against
  Accelerate and OpenBLAS where applicable, with isolated interleaved processes,
  numerical and storage checks, separate setup costs, raw timing samples and
  explicit comparator-contract limitations.

### Changed

- Organize the internal BLAS entry points around typed operands and pointer
  kernels. Public Zig BLAS, CBLAS and Fortran entry points retain their contracts.
- Vectorize the interior of periodic Laplacian rows while preserving
  per-cell arithmetic order and periodic boundaries.
- Use exact widened arithmetic for normal Chebyshev initial products and
  avoid redundant signed-zero updates without changing callback order.
- Use exact widening for normal Chebyshev recurrence operands on intervals
  centered at zero, avoiding the midpoint product and subtraction.
- Bind the x86-64 GNU/Linux static CPU SDK's binary128 runtime locally.
  Both linkages now use the same arithmetic without exposing these helpers
  to the caller.

- Converge GESVD and complex GELSD on shared bidiagonal SVD mathematics. GESVD
  iteration exhaustion publishes upper bidiagonal factors and unfinished-edge
  INFO; finite/range faults retain their separate failure behavior. Full-U
  staging reuses an existing lease and introduces no additional runtime owner.

- Traverse real dense factorization and forward-solve updates by contiguous columns,
  with portable vector updates and finite-result checks. Preserve factorization
  pivot behavior, per-output subtraction order, and checked argument handling.
- Combine CSR metadata comparisons into reductions, fuse normal output scaling
  with accumulation, and share sparse loads across two right-hand sides in SpMM.
  Borrowed structure and aliasing are still checked on every call.

### Maintenance

- Refresh the README benchmark figures and public evidence bundle from the
  clean `4ef1065` source on 2026-10-10 with Zig 0.17.0, Apple M5, macOS 27.0.1,
  Accelerate, and OpenBLAS 0.3.34. Retain six interleaved process samples per
  case, correctness statuses, artifact identities, and median-based comparison
  summaries for Level 1, Level 2, and GEMM.

- Require Zig 0.17.x and pin CI to 0.17.0. Specialized builds on Apple M5
  now use `-Dcpu=native`; explicit cross-compilation uses `-Dcpu=apple_m5`.
- Migrate build argument forwarding, lazy paths, optimization modes
  (`debug`, `safe`, `fast`, `small`), reflection, and array initialization to
  the Zig 0.17 APIs. Keep native-only test executor checks at build execution
  time, including when the configuration is cached.
- Translate compatibility headers through the build graph for Zig 0.17's C
  import workflow; keep the public C/Fortran interfaces and 311 BLAS exports.
- Preserve complex vector memory order under Zig 0.17's endian-independent
  `@bitCast` semantics, and use overflow-safe `@divCeil` for panel counts.
  Retain the x86 debug-backend workarounds verified to remain necessary.
- Recollect the AArch64 macOS baseline test inventory with Zig 0.17. Linux and
  Windows native observations remain pending; Linux release artifacts retain
  their native inventory gate. Document the
  [platform evidence](docs/development_and_usage.md#test-inventory) and keep
  the retained ABI baseline records labeled with their original compiler
  version.
- Refine single-precision SME AXPY scheduling, double-precision SME GEMM row
  tails, and aligned single-precision GER panels, with boundary and padding
  regression coverage. The refreshed benchmark bundle measures the current
  combined implementation; it does not isolate each kernel change.

- Reject conflicting experimental build profile flags instead of silently
  selecting the first enabled profile. Default and single-profile builds keep
  their existing behavior; exhaustive configuration checks run in host-tool
  smoke tests.

- Remove the redundant LGPL text copy from source and binary packages. Keep
  `LICENSE` (LGPL v3) and `COPYING` (the incorporated GPL v3 terms); project
  licensing remains `LGPL-3.0-or-later`.
- Keep local automation metadata and caches outside the source-package boundary,
  with regression checks for archive contents and license integrity.
- Consolidate documentation navigation and record incremental architecture
  improvements without changing the public API, BLAS ABI, or runtime behavior.

### Planned

- Complete all BLAS Level 1, Level 2, and Level 3 routines across real and
  complex types, including CBLAS, Fortran ABI, generated headers, and generated
  Fortran module coverage.
- Expand ARM and x86 support with portable fallbacks plus feature-aware kernels
  for modern Apple Silicon, AArch64 ASIMD/SVE/SVE2/AMX/SME, and x86_64
  SSE/AVX/AVX2/AVX512 tiers.
- Maintain native performance gates on representative AArch64 and x86_64
  systems, targeting the best eligible comparator across the documented BLAS
  benchmark suite before the 0.1 line is considered complete.
- Keep benchmark claims tied to fresh-process isolation, exact commands, CSV
  artifacts, target features, runtime thread counts, and environment records.

## 0.0.1-beta - 2026-06-22

First public beta release for <https://github.com/kaix-huang/Zynum>.

### Added

- Full Zynum BLAS (`zynum-blas`) module with BLAS Level 1, Level 2, and Level 3
  coverage.
- Typed Zig vector and matrix view APIs with checked dimensions, storage, strides,
  and aliasing in safe build modes.
- Descriptive Zig operations including `matrixMultiply`, `matrixVectorMultiply`,
  `addScaledVector`, `scaleVector`, `scaleVectorInto`, and workspace-oriented
  matrix multiplication helpers.
- Standard Fortran BLAS ABI exports such as `dgemm_`, `zgemm_`, `daxpy_`, and
  `zaxpy_`.
- Standard CBLAS exports such as `cblas_dgemm`, `cblas_zgemm`,
  `cblas_daxpy`, and `cblas_zdotc_sub`.
- Generated compatibility files under `include/zynum/blas/`:
  - `cblas.h`
  - `blas.h`
  - `blas.f90`
- Generated Fortran 2003 `iso_c_binding` module named `zynum_blas_fortran`.
- Portable reference implementations for BLAS correctness and compatibility.
- Architecture-aware GEMM dispatch and optimized no-transpose GEMM paths for
  selected AArch64 and x86_64 targets.
- AArch64 GEMM experiments covering ASIMD, SVE2, SME-oriented assembly paths, and
  Apple AMX internal auto-gates where available.
- x86_64 GEMM experiments covering baseline/SSE-family paths and AVX/AVX2/AVX512
  planning notes.
- Runtime thread cap control via the single `ZYNUM_MAXIMUM_THREADS` environment
  variable; instruction-set and worker strategy are selected internally.
- Benchmark executables for quick BLAS comparisons and full GEMM shape sweeps.
- Fresh-process GEMM sweep helper for cleaner comparisons against Accelerate,
  OpenBLAS, MKL, and other BLAS libraries.
- Python plotting tool for GEMM sweep CSV output.
- Zig, C/CBLAS, and Fortran matrix multiplication examples.
- CI workflow covering formatting, generated-header drift, tests, install build,
  and example smoke checks.
- Compatibility tests for typed Zig APIs, CBLAS wrappers, Fortran wrappers,
  generated headers, row-major CBLAS behavior, complex operations, packed/banded
  cases, triangular routines, and randomized small-matrix reference checks.
- Public documentation for architecture, development and usage, C/Fortran
  compatibility, benchmarking methodology, GEMM optimization notes, release
  preparation, and project roadmap.

### Optimized

- GEMM implementation structure for aggressive optimization while keeping policy,
  dispatch, target-feature detection, packing, and instruction-specific kernels
  separated.
- Selected real no-transpose SGEMM/DGEMM paths on supported AArch64/x86_64 targets.
- Benchmark workflow for reproducible shape sweeps, isolated comparator runs, and
  conservative performance evidence.

### Documented

- Project repository: <https://github.com/kaix-huang/Zynum>.
- LGPL-3.0-or-later licensing and downstream linking considerations.
- Beta stability expectations and pre-1.0 compatibility policy.
- BLAS ABI compatibility goals and generated-header regeneration workflow.
- Target/performance claim rules: native throughput evidence is required for
  reportable performance statements.

### Known limitations

- `0.0.1-beta` is not a stable 1.0 API contract.
- Experimental runtime switches, worker strategies, dispatch thresholds, and
  benchmark output formats may change.
- Architecture-specific GEMM performance depends on target features, CPU, OS,
  thread counts, comparator defaults, and thermal state.
- Future modules such as LAPACK, FFT, sparse, CNN, Transformer, tensor, and random
  number generation are planned but not included in this release.
