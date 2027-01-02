// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Top-level Zynum package facade.
//!
//! The public facades share a single instance of this implementation. The
//! standalone package can also omit the legacy compatibility entry points.

/// Zynum BLAS (`zynum-blas`) module namespace for consumers that import the top-level package.
pub const blas = @import("blas.zig");

/// Checked dense factorizations and linear solves.
pub const lapack = @import("lapack.zig");

/// Checked sparse storage and linear algebra.
pub const sparse = @import("sparse.zig");

/// Caller-owned Fourier transforms and composable numerical actions.
pub const fft = @import("fft/public.zig");
pub const patterns = @import("patterns/root.zig");
pub const periodic_fourier = @import("poisson/periodic_fourier.zig");

/// BLAS scalar, integer, and layout types re-exported for top-level convenience.
pub const types = blas.types;
pub const runtime = blas.runtime;

// Core owns the isolated objects and their existing hidden host bridge even
// when the caller only references LAPACK or Sparse declarations.
comptime {
    _ = runtime;
}
pub const api = blas.api;
/// Explicit mathematical entrypoints, sharing this original Core.
pub const native = @import("blas/api/native_operations.zig");
pub const native_grid = @import("poisson/periodic_laplacian_native.zig");
pub const native_grid_solve = @import("poisson/periodic_laplacian_solve_native.zig");
pub const native_f64_summary = @import("numerics/exact_f64_summary.zig");
pub const native_real_panels = @import("numerics/real_panels.zig");
pub const native_spectral = @import("patterns/spectral/native.zig");

/// Checked CPU operations with caller-selected execution resources.
pub const explicit = struct {
    const execution = @import("zynum-execution");
    const dense = @import("numerics/dense.zig");
    pub const SerialResources = execution.SerialResources;
    pub const ConcurrentResources = execution.ConcurrentResources;
    pub const Context = execution.Context;
    pub const CallReport = execution.CallReport;
    pub const ConstColumnMajorMatrix = dense.ConstMatrix;
    pub const ColumnMajorMatrix = dense.Matrix;
    pub const MatrixProductF64 = native.MatrixProductF64;
    pub const MatrixProductC128 = native.MatrixProductC128;
    pub const matrixMultiplyF64NN = native.matrixMultiplyF64NN;
    pub const matrixMultiplyF64TN = native.matrixMultiplyF64TN;
    pub const matrixMultiplyF64NT = native.matrixMultiplyF64NT;
    pub const matrixMultiplyF64NTOrdered = native.matrixMultiplyF64NTOrdered;
    pub const matrixMultiplyF64NTOrderedWithWork = native.matrixMultiplyF64NTOrderedWithWork;
    pub const matrixMultiplyC128TN = native.matrixMultiplyC128TN;
    pub const matrixMultiplyC128NC = native.matrixMultiplyC128NC;
    pub const PreparedCsrVector = sparse.PreparedCsrVector;
    pub const real_panels = native_real_panels.api;
    pub const PeriodicLaplacianF64 = native_grid.PeriodicLaplacianF64;
    pub const periodicLaplacianF64 = native_grid.periodicLaplacianF64;
    pub const PeriodicSolveF64 = native_grid_solve.Problem;
    pub const PeriodicSolveRequirementsF64 = native_grid_solve.Requirements;
    pub const PeriodicSolveReportF64 = native_grid_solve.Report;
    pub const periodicSolveRequirementsF64 = native_grid_solve.query;
    pub const periodicSolveF64 = native_grid_solve.solve;
    pub const periodicSolveWithInitialF64 = native_grid_solve.solveWithInitial;
    pub const eigen = @import("lapack/explicit_eigen.zig");
    pub const factorization = @import("lapack/explicit_factorization.zig");
    pub const spectral = @import("patterns/spectral/explicit.zig");
};

pub const BlasInt = blas.BlasInt;
pub const ComplexF32 = blas.ComplexF32;
pub const ComplexF64 = blas.ComplexF64;

pub const BlasError = blas.BlasError;
pub const Error = blas.Error;
pub const MatrixTransform = blas.MatrixTransform;
pub const MatrixOperation = blas.MatrixOperation;

pub const ConstVector = blas.ConstVector;
pub const Vector = blas.Vector;
pub const ConstMatrix = blas.ConstMatrix;
pub const Matrix = blas.Matrix;

pub const constVector = blas.constVector;
pub const vector = blas.vector;
pub const constMatrix = blas.constMatrix;
pub const matrix = blas.matrix;

pub const swapVectors = blas.swapVectors;
pub const copyVector = blas.copyVector;
pub const scaleVector = blas.scaleVector;
pub const scaleVectorInto = blas.scaleVectorInto;
pub const addScaledVector = blas.addScaledVector;
pub const addScaledVectorInto = blas.addScaledVectorInto;
pub const combineVectors = blas.combineVectors;
pub const combineVectorsInto = blas.combineVectorsInto;
pub const dotProduct = blas.dotProduct;
pub const conjugatedDotProduct = blas.conjugatedDotProduct;
pub const euclideanNorm = blas.euclideanNorm;
pub const matrixVectorMultiplyWorkspaceLength = blas.matrixVectorMultiplyWorkspaceLength;
pub const matrixVectorMultiply = blas.matrixVectorMultiply;
pub const matrixVectorMultiplyWithWorkspace = blas.matrixVectorMultiplyWithWorkspace;
pub const matrixMultiplyWorkspaceLength = blas.matrixMultiplyWorkspaceLength;
pub const matrixMultiply = blas.matrixMultiply;
pub const matrixMultiplyWithWorkspace = blas.matrixMultiplyWithWorkspace;

/// Internal bindings for adapters and implementation tests. Public package
/// facades explicitly forward their unchanged allowlists, never this namespace.
pub const internal = struct {
    // Module-private address anchor; never mutated. var prevents constant folding.
    var native_identity: u8 = 0;
    pub fn nativeCoreIdentity() *const anyopaque {
        return @ptrCast(&native_identity);
    }
    /// Checked Sparse composition borrows the external caller's Operation.
    pub const sparse_checked = struct {
        pub const TriangularSolveContract = @import("sparse/triangular.zig").Contract;
        pub const triangularSolveWithContractAdmitted = @import("sparse/triangular.zig").triangularSolveWithContractAdmitted;
        pub const triangularSolveInPlaceAdmitted = @import("sparse/triangular.zig").triangularSolveInPlaceAdmitted;
        pub const operator = @import("sparse/operator.zig");
        pub const matrixVectorMultiplyAdmitted = @import("sparse/operations.zig").matrixVectorMultiplyAdmitted;
        pub const matrixMultiplyAdmitted = @import("sparse/operations.zig").matrixMultiplyAdmitted;
    };
    /// Shared native-width providers for internal semantic adapters.
    pub const numerics = struct {
        pub const FFT = @import("fft/managed.zig");
        pub const Hermitian = @import("lapack/hermitian_managed.zig");
        pub const Operator = @import("patterns/operator.zig").Operator;
        pub const Synchronization = @import("numerics/synchronization.zig");
        pub const Chebyshev = @import("patterns/chebyshev.zig");
        pub const NormalizedChebyshev = @import("patterns/normalized_chebyshev.zig");
        pub const Lanczos = @import("patterns/lanczos.zig");
        pub const SubspaceProjection = @import("patterns/subspace_projection.zig");
        pub const BiCGStab = @import("patterns/bicgstab.zig");
        pub const RationalFilter = @import("patterns/rational_filter.zig");
        pub const ContourQuadrature = @import("eigensolver/contour_quadrature.zig");
        pub const RankReducedRitz = @import("eigensolver/rank_reduced_ritz.zig");
        pub const ContourEigensolver = @import("eigensolver/contour_eigensolver.zig");
        pub const Reductions = @import("numerics/reductions.zig");
        pub const LanczosChain = @import("patterns/lanczos_chain.zig");
        pub const Dense = @import("numerics/dense.zig");
        pub const Storage = @import("numerics/storage.zig");
        pub const Scalar = @import("blas/core/shared/scalar.zig");
        pub const PeriodicLaplacian = @import("poisson/periodic_laplacian.zig");
        pub const interval_recurrence = @import("patterns/spectral/interval_recurrence.zig");
        pub const RecurrenceArithmetic = @import("numerics/recurrence_arithmetic.zig");
        pub const Resources = @import("zynum-numerics-resources");
        pub const Execution = @import("zynum-execution");
        pub const RealCholesky = @import("lapack/core/cholesky.zig");
        pub const ComplexCholesky = @import("lapack/core/complex_cholesky.zig");
        pub const LU = @import("lapack/core/lu.zig");
        pub const Triangular = @import("lapack/inverse/triangular_ieee.zig");
        pub const TriangularInverse = @import("lapack/inverse/triangular_inverse.zig");
        pub const LuInverse = @import("lapack/inverse/lu_inverse.zig");
        pub const CholeskyInverse = @import("lapack/inverse/cholesky_inverse.zig");
        pub const BidiagonalSvd = @import("lapack/core/bidiagonal_svd.zig");
        pub const ComplexBidiagonal = @import("lapack/core/complex_bidiagonal.zig");
        pub const ComplexBidiagonalSvd = @import("lapack/core/complex_bidiagonal_svd.zig");
        pub const SvdLeastSquares = @import("lapack/svd_least_squares.zig");
        pub const Bidiagonal = @import("lapack/core/bidiagonal.zig");
        pub const RankLeastSquares = @import("lapack/core/rank_least_squares.zig");
        pub const FullRankLeastSquares = @import("lapack/full_rank_least_squares.zig");
        pub const LQ = @import("lapack/lq.zig");
        pub const MinimumNorm = @import("lapack/core/minimum_norm.zig");
        pub const Svd = @import("lapack/core/svd.zig");
        pub const ComplexSvd = @import("lapack/core/complex_svd.zig");
        pub const OrthonormalCompletion = @import("lapack/core/orthonormal_completion.zig");
        pub const ComplexMinimumNorm = @import("lapack/core/complex_minimum_norm.zig");
        pub const ComplexRankLeastSquares = @import("lapack/core/complex_rank_least_squares.zig");
        pub const TridiagonalEigen = @import("lapack/core/tridiagonal_eigen.zig");
        pub const Pivot = @import("numerics/pivot.zig");
        pub const SparseObject = @import("sparse/object.zig");
        pub const SparsePattern = @import("sparse/pattern.zig");
        pub const SparseScalar = @import("sparse/scalar.zig");
        pub const SparseProduct = @import("sparse/core/product.zig");
    };
    /// Checked frontends borrowing an existing operation, outside the math layer.
    pub const lapack_checked = struct {
        pub const generalized_hermitian_eigen = @import("lapack/generalized_hermitian_eigen.zig");
        pub const generalized_symmetric_eigen = @import("lapack/generalized_symmetric_eigen.zig");
        pub const symmetricEigenDecomposeAdmitted = @import("lapack/symmetric_eigen.zig").decomposeAdmitted;
        pub const qrGenerateQWithContractAdmitted = @import("lapack/qr.zig").generateQWithContractAdmitted;
        pub const qrFactorizeWithContractAdmitted = @import("lapack/qr.zig").factorizeWithContractAdmitted;
        pub const qrApplyQSideWithContractAdmitted = @import("lapack/qr.zig").applyQSideWithContractAdmitted;
        pub const qrFactorizeAdmitted = @import("lapack/qr.zig").factorizeAdmitted;
        pub const qrApplyQAdmitted = @import("lapack/qr.zig").applyQAdmitted;
        pub const qrApplyQSideAdmitted = @import("lapack/qr.zig").applyQSideAdmitted;
        pub const choleskyFactorizeAdmitted = @import("lapack/factorization.zig").choleskyFactorizeAdmitted;
        pub const choleskySolveAdmitted = @import("lapack/factorization.zig").choleskySolveAdmitted;
        pub const luFactorizeAdmitted = @import("lapack/factorization.zig").luFactorizeAdmitted;
        pub const luSolveAdmitted = @import("lapack/factorization.zig").luSolveAdmitted;
    };
    pub const blas_pointer_kernels = @import("blas/core/pointer_kernels.zig");
    pub const testing = struct {
        pub const hardware = @import("blas/cpu/features.zig");
        pub const client = @import("blas/kernels/multiversion/client.zig");
        pub const protocol = @import("blas/kernels/multiversion/protocol.zig");
        pub const vector_binary = @import("blas/kernels/dispatch/vector_binary.zig");
        pub const aarch64_matrix_vector = @import("blas/kernels/arch/aarch64/asm/matrix_vector.zig");
    };
};
