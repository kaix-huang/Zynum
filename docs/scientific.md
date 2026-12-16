# Scientific coverage

Use this page to distinguish a numerical capability from its public interface
and application coverage. See [architecture](architecture.md) for ownership
and the [implementation guide](internals/README.md) for source locations.

## Capability map

| Area | Implemented scope | External/application qualification boundary |
| --- | --- | --- |
| BLAS | Level 1–3 real/complex; checked views; portable and dispatched kernels | CBLAS/Fortran and existing native suites; platform evidence remains target-specific |
| LAPACK foundation | Four-scalar Cholesky/LU/QR, solves, tridiagonal eigenproblems, SVD and least-squares families | Finite LP64/ILP64 selections; ABPLaS directly uses `dgesv`, `zpotrf`, `dstev`, `dgelsd` |
| LAPACK extensions | Explicit Q, GELS/GELSS, complex GELSD, GESVD, triangular/inverse and symmetric/Hermitian drivers | Optional generated components; installed foreign consumers are separate from application adoption |
| GESVD partial convergence | Upper bidiagonal diagonal/edges and requested factors, actual unfinished-edge INFO; finite/range faults separate | Three native modes exercise failure paths; production C tests exercise normal high/work/query calls, not an injected iteration budget |
| Sparse | Real/complex CSR SpMV/SpMM, independent indices, CSC/COO conversion, triangular solves and operators | Checked mixed-index exports and finite MKL-style same-width profiles; application batching is qualified separately |
| Real panels | Ordered f64 gather, compressed-row accumulation and periodic stencils | [Multiple right-hand sides](../distribution/standalone/repository/docs/users/linear-algebra.md#real-panels) through an explicit context |
| FFT | f32/f64 C2C, real forward/inverse, real-to-real, tensor, strided/batched/guru and split-plane routes | Finite 48-function FFTW profiles per precision; ABPLaS uses its f64 route; complete FFTW and wisdom/planner equivalence remain open |
| Periodic Poisson | [Periodic Laplacian, iterative solves and Fourier plans](../src/poisson) | The iterative and Fourier entry points have different residual and zero-mode contracts. See [grid operations](../distribution/standalone/repository/docs/users/transforms.md#periodic-poisson). |
| Eigenproblems | Complex Hermitian standard/generalized and real symmetric routes | Finite generated drivers and application selection. ELPA is qualified separately. |
| Standalone GPU | [Zig kernels and CUDA launches](architecture.md#gpu-execution) through a borrowed stream or an explicit session | See [device operation limits](../distribution/standalone/repository/docs/users/gpu.md#choose-the-operation). |
| Integrated GPU | [Host GEMM planner](cmake-package.md) for NN (f32/f64), TN and NT (f64) through `Zynum::device` | Heteris binds storage, streams and completion to the selected CUDA module. The caller supplies a matching kernel image. |
| Common operators | Chebyshev, normalized recurrence, Lanczos/chain, subspace projection, BiCGStab, rational filtering and contour composition | Native algorithms and optional checked callback/agreement interfaces; full FEAST compatibility is unqualified |

The exact callable selection is its generated manifest plus the build flags.
There is no universal full-MKL, full-LAPACK, full-Sparse or full-FFTW claim.
Core capability also does not imply that a public Zig facade exposes every
internal algorithm.

### Partial convergence

GESVD and complex GELSD share a bidiagonal SVD implementation. The numerical
core checks orientation and representability in borrowed buffers. The LAPACKE
adapter copies partial S, U, VT, WORK and RWORK results back to the caller.
Full-U staging reuses the existing matrix lease.

## Build and integration

Start with the [interface guide](interop/README.md) for standalone generation,
LP64 scientific installation and profile selection. Keep the existing default
BLAS installation and optional interfaces independently selectable. The
[architecture reference](architecture.md) describes contracts in detail.

The updated ABPLaS integration has used Zynum and ELPA configurations. Earlier
qualified snapshots passed the original 1,289-case regression plus 12 focused
cases, retaining four original skips, with actual SDK image checks. Those
results belong to their recorded source. Static direct-LAPACKE audit found
eight call sites across six names: `dgesv`, `dgelsd`, `zpotrf`, `dstev`, `zheev`
and `zhegv`. It found no direct complex GELSD or GESVD call. This static audit
is not a claim about indirect runtime calls.

The interrupted newer material pipeline and source-closeout job did not leave
complete terminal acceptance receipts. They remain unqualified. Earlier
qualified material runs converged the compact C8 cold SCF in 11 iterations and
passed their density comparisons. The case named `time_evolve` used Moment and
two fixed samples; full TimeEvolution and statistical convergence remain open.

## Measurements and open work

The [performance archive](performance/README.md#historical-lapack-sparse-and-fft-comparison-2026-10-15)
records the SDK, input models and library versions used in earlier comparisons.
A dated result applies only to its recorded build and target.

[Roadmap](roadmap.md) · [Validation](scientific_validation.md) · [Interface history](interop/checkpoints.md) · [Development history](development_history.md)
