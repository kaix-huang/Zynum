# Changelog

All notable changes to Zynum will be documented in this file.

Zynum uses Semantic Versioning after the first stable release. Before 1.0, the
Zig API, package layout, runtime controls, and performance policy may still
change. Standard BLAS ABI compatibility is a core project goal.

## 0.1.x - Unreleased

### Package layout

- Move the installed CPU SDK project to [bindings/cpu](bindings/cpu).
  Run `zig build --build-file bindings/cpu/build.zig` from the package root.
- Move operation guides to [docs/users](docs/users/README.md) and group
  [tests](test/README.md) and [benchmarks](bench/README.md) by workload.
  The public Zig imports and existing build steps remain available.
- Separate the optional [CUDA binding](docs/users/gpu.md#launch-on-an-existing-stream)
  from standalone resource ownership. The GPU can load a matching PTX,
  cubin or fatbin. Image verification checks the host argument types against
  the emitted entry declarations.

### Standalone numerical library

- Require Zig 0.17.1. The package remains at the beta version until a release.
- Add typed BLAS, LAPACK, sparse, FFT, Poisson and eigensolver modules,
  matrix-free operator patterns and an optional CPU SDK.
- Expose [checked LU and Cholesky](docs/users/linear-algebra.md#lu-and-cholesky) with caller
  contexts in both Zig profiles. Process real LU and both Cholesky triangles in
  panels while preserving pivot order and the partial factor on failure.
  Share each factor across multiple right-hand sides in checked real solves.
  Reuse a real Cholesky factor as an operator or a BiCGStab preconditioner.
- Let a square prepared CSR plan serve directly as a polynomial or
  Krylov operator. Preserve duplicate update order in transpose SpMV.
- Add real [GPU matrix-vector products](docs/users/gpu.md#matrix-vector-products)
  with explicit reduction policies, caller-supplied split workspace and a
  composable dense matrix action.
- Chain [GPU Cholesky factorization and solve](docs/users/gpu.md#batched-cholesky-solves)
  on one stream. A failed system keeps its output intact and reports its own
  status. Each system can have one to eight right-hand sides.
- Limit temporary storage for large, shallow complex products in the
  multithreaded compatibility path and vectorize native FFT finite checks.
- Reuse unchanged local residual norms and preserve the binary128
  rounding order of F64 sums of squares.
- Check explicit binary64 Hermitian QL trials against the original
  matrices, including inputs with subnormal components. Keep widened
  QL as the default for complex Hermitian-definite problems.
- Verify all 311 BLAS entry points in the installed shared libraries
  and the Linux and macOS archives.
- Restore the [ABI source classifier](CONTRIBUTING.md#inspect-public-declarations)
  for both Git checkouts and extracted source archives.
- Add explicit, caller-owned GPU execution on Linux x86-64 with Zig
  device kernels for SM 80 and newer. Device tests and benchmarks are
  separate from the CPU build.
- Include the [CPU measurement tools and original BLAS results](docs/performance/README.md)
  in the source package. Build the probes on demand with `bench-cpu-check`.
  Add standalone [LAPACK and CSR workers](bench/modules/README.md).
- Vectorize independent rows of explicit complex transpose and adjoint
  products on x86-64 while preserving each dot product's arithmetic order.
- Reduce the cost of strict residual checks in the direct periodic Poisson
  solver while preserving the binary128 comparison result.
- Reusable native FFT plans for positive dimensions with prime factors up
  to 13 and widened complex, real and multidimensional FFTs.
- A direct F64 periodic Poisson plan with explicit mean removal and
  residual verification, alongside the iterative solver.
- C11 and C++20 access to native one-, two- and three-dimensional FFT
  plans and the direct periodic solver through `<zynum/fourier.h>`.
- Explicit binary64 Chebyshev series and compensated moments for Zig
  and C callers. The original entry points keep widened arithmetic.
- An opt-in certified binary64 trial for Hermitian-definite QL, with
  widened QL for unresolved spectra and a report of the returned path.
- An optional Linux timing gate that checks the median and p95 for each
  registered case and retains evidence on a performance miss.
- Composable Zig operators for arbitrary vector actions, powers, affine
  transforms, sums, Horner polynomials and Chebyshev expansions.
- Matrix-free Lanczos estimates and right-preconditioned BiCGStab on the
  same operator graphs, with caller-owned scratch and explicit stop status.
- Runtime dispatch for compact x86-64 complex GEMM with default floating-point
  controls, Arm matrix kernels and blocked real CSR products.
- Relocatable macOS CPU SDK consumer checks for C11 and C++20.
- Standalone Zig source package with typed dense and sparse numerical APIs.
- Explicit CPU execution resources with a caller-supplied allocator and a
  limit on live scratch memory.
- Optional synchronous CPU concurrency with a caller-supplied `std.Io`, a
  total task limit, and rejection before numerical work if admission fails.
- An explicit-resource-only Zig package profile with typed matrix views and
  build-time exclusion of the default execution owner.
- Shared Zig namespaces for dense operations, grid operations, spectral
  methods and execution resources in both standalone profiles.
- Zig dependency modules expose the public facades. The CPU SDK build
  explicitly selects the C ABI module.
- Zig matrix multiplication, periodic-grid operations, symmetric and
  Hermitian generalized eigensolves, and F64 Chebyshev series and moments.
- Optional CBLAS and Fortran BLAS compatibility libraries.
- CPU C library with caller-owned workspace.
- F64 periodic zero-mean Poisson C solve with a workspace requirements
  query, stop reasons, and residual verification before publication.
- F64 symmetric and C128 Hermitian generalized definite C
  eigensolves with workspace queries and QL stop diagnostics.
- F64 Chebyshev series and raw moments in C with a workspace
  requirements query and synchronous operator callbacks.
- Ordered hardware fused multiply-add for eligible F64 explicit matrix products
  on x86-64 with dynamic dispatch.
- Ordered paired calculations for C128 transpose and adjoint matrix
  products, including zero-coefficient handling and directed-rounding checks.
- Exact integer accumulation for eligible periodic-solve means and
  non-symmetric Chebyshev interval shifts, with the wide arithmetic path
  retained for values outside the exact bounds.
- C128 generalized QL skips provably exact zero products for
  diagonal metrics while preserving signed-zero and exceptional cases.
- C128 generalized eigensolves through order 128 can certify
  residuals and metric orthogonality with bounded error before publication.
- C128 QL uses correctly rounded binary128 products in Cholesky
  factorization, scaling before tridiagonal reduction, phase expansion,
  reflector replay, and the dense metric transform and vector recovery
  for A x = λ B x on supported x86-64 builds.
- On eligible x86-64 builds, default C128 QL rejects an unrepresentable
  extreme transformed spectrum before tridiagonal reduction.
- Bounded binary128 arithmetic for Chebyshev recurrence updates on supported
  x86-64 targets.
- On zero-centered Chebyshev intervals, normal operator results and states
  use an exact widening in place of two binary128 midpoint operations.
  Both series and raw moments retain the wider scale and update.
- Chebyshev series uses an exact widened product for normal initial
  operands and skips adding signed-zero coefficients to normal
  accumulators when the corresponding state is normal. The recurrence
  and callback still run for every applicable order.
- The CPU C API uses separate dense, grid and spectral headers and symbol
  families. Matrix views specify element counts and workspace specifies bytes.
  Iterative and callback-based algorithms return their own reports.
- The x86-64 GNU/Linux CPU archive binds its binary128 helpers locally
  and uses the same Zig compiler runtime as the shared library. Linux
  packaging normalizes generated local labels and checks the static
  and shared export sets.
- The Windows CPU SDK packager strips static debug information and normalizes
  archive member names before writing the ZIP.
- The installed CPU SDK has a C11 reference suite for dense, grid and
  spectral operations. Linux and Windows CI exercise the suite after
  relocation. An optional OpenBLAS preflight shares the dense accuracy
  criteria, and a separate worker supports per-case timing.
- Linux and Windows CPU SDKs include relocatable `ZynumCPU` CMake
  targets for static and shared linkage from C11 and C++20.
- Zig and C periodic Poisson callers can supply a previous solution as an
  initial grid, with the same workspace and residual requirements.
- The F64 periodic Laplacian vectorizes consecutive interior cells and
  preserves its ordered arithmetic at periodic boundaries and vector tails.
- Periodic Poisson stencil tasks apply the sign when storing each completed
  stencil value, eliminating the separate pass over the result grid.
- In-place Poisson projections skip stores for entries whose rounded
  projection is provably identical to the stored value.
- The optional Linux peer consumer builds against a relocated CPU SDK.
  A common runner verifies dense operations against OpenBLAS, periodic
  Poisson solves against FFTW, and spectral recurrences against OpenBLAS
  vector operations. Verification and guarded timing use the same fixtures.

The Zig domain API is in beta. The CPU C interface uses versioned
operation names and descriptor layouts.

### Earlier maintenance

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
  [platform evidence](https://github.com/kaix-huang/Zynum/blob/68dedd42076024dfc46980519ec48763075be49c/docs/development_and_usage.md#test-inventory) and keep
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
