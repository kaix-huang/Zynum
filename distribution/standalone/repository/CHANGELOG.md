# Changelog

## 0.0.1-beta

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
