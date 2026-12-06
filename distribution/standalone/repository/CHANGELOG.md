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
- Faster F64 periodic zero-mean projection for entries inside the proven
  rounding bounds, and bounded binary128 arithmetic for Chebyshev recurrence
  updates on supported x86-64 targets.
- The CPU C API uses separate dense, grid and spectral headers and symbol
  families. Matrix views specify element counts and workspace specifies bytes.
  Iterative and callback-based algorithms return their own reports.
- The Windows CPU SDK packager strips static debug information and normalizes
  archive member names before writing the ZIP.
- The installed CPU SDK has a C11 reference suite for dense, grid and
  spectral operations. Linux and Windows CI exercise the suite after
  relocation. An optional OpenBLAS preflight shares the dense accuracy
  criteria, and a separate worker supports per-case timing.

The Zig domain API is in beta. The CPU C interface uses versioned
operation names and descriptor layouts.
