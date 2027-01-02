// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Public Zig operations with caller-selected resources and their view types.
const core = @import("zynum-core");

pub const explicit = core.explicit;
pub const BlasInt = core.BlasInt;
pub const ComplexF32 = core.ComplexF32;
pub const ComplexF64 = core.ComplexF64;
pub const MatrixTransform = core.MatrixTransform;
pub const MatrixOperation = core.MatrixOperation;
pub const ConstMatrix = core.ConstMatrix;
pub const Matrix = core.Matrix;
pub const constMatrix = core.constMatrix;
pub const matrix = core.matrix;

/// Resource providers and context for caller-owned execution.
pub const execution = struct {
    pub const SerialResources = core.explicit.SerialResources;
    pub const ConcurrentResources = core.explicit.ConcurrentResources;
    pub const Context = core.explicit.Context;
    pub const CallReport = core.explicit.CallReport;
};

/// Matrix views, products, factorizations, and eigensolvers.
pub const dense = struct {
    pub const ComplexF32 = core.ComplexF32;
    pub const ComplexF64 = core.ComplexF64;
    pub const MatrixTransform = core.MatrixTransform;
    pub const MatrixOperation = core.MatrixOperation;
    pub const ConstMatrix = core.ConstMatrix;
    pub const Matrix = core.Matrix;
    pub const ConstColumnMajorMatrix = core.explicit.ConstColumnMajorMatrix;
    pub const ColumnMajorMatrix = core.explicit.ColumnMajorMatrix;
    pub const constMatrix = core.constMatrix;
    pub const matrix = core.matrix;

    pub const MatrixProductF64 = core.explicit.MatrixProductF64;
    pub const MatrixProductC128 = core.explicit.MatrixProductC128;
    pub const matrixMultiplyF64NN = core.explicit.matrixMultiplyF64NN;
    pub const matrixMultiplyF64TN = core.explicit.matrixMultiplyF64TN;
    pub const matrixMultiplyF64NT = core.explicit.matrixMultiplyF64NT;
    pub const matrixMultiplyF64NTOrdered = core.explicit.matrixMultiplyF64NTOrdered;
    pub const matrixMultiplyF64NTOrderedWithWork = core.explicit.matrixMultiplyF64NTOrderedWithWork;
    pub const matrixMultiplyC128TN = core.explicit.matrixMultiplyC128TN;
    pub const matrixMultiplyC128NC = core.explicit.matrixMultiplyC128NC;

    pub const eigen = core.explicit.eigen;
    pub const generalizedEigen = eigen;
    pub const factorization = core.explicit.factorization;
};

/// Periodic finite-difference operators and solvers.
pub const grid = struct {
    pub const PeriodicLaplacianF64 = core.explicit.PeriodicLaplacianF64;
    pub const periodicLaplacianF64 = core.explicit.periodicLaplacianF64;
    pub const PeriodicPoissonF64 = core.explicit.PeriodicSolveF64;
    pub const PeriodicPoissonRequirementsF64 = core.explicit.PeriodicSolveRequirementsF64;
    pub const PeriodicPoissonReportF64 = core.explicit.PeriodicSolveReportF64;
    pub const periodicPoissonRequirementsF64 = core.explicit.periodicSolveRequirementsF64;
    pub const periodicPoissonF64 = core.explicit.periodicSolveF64;
    pub const periodicPoissonWithInitialF64 = core.explicit.periodicSolveWithInitialF64;
};

/// Spectral methods with a caller-provided operator.
pub const spectral = struct {
    pub const chebyshev = core.explicit.spectral;
};

/// Checked widened transforms and preplanned native-precision complex FFTs.
pub const fft = core.fft;

/// Standard Hermitian and generalized symmetric or Hermitian eigenproblems.
pub const eigensolver = dense.eigen;

/// Periodic negative-Laplacian solves, with an explicit choice of algorithm.
pub const poisson = struct {
    pub const PeriodicPoissonF64 = grid.PeriodicPoissonF64;
    pub const PeriodicPoissonRequirementsF64 = grid.PeriodicPoissonRequirementsF64;
    pub const PeriodicPoissonReportF64 = grid.PeriodicPoissonReportF64;
    pub const periodicPoissonRequirementsF64 = grid.periodicPoissonRequirementsF64;
    pub const periodicPoissonF64 = grid.periodicPoissonF64;
    pub const periodicPoissonWithInitialF64 = grid.periodicPoissonWithInitialF64;
    pub const FourierPlanF64 = core.periodic_fourier.Plan;
};

/// Compose user actions, powers and Chebyshev expansions with borrowed storage.
pub const patterns = core.patterns;
