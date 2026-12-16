// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Shared BLAS kernel entry points for typed view operands.
//!
//! Public views are validated before the API forms pointer-and-extent operands.
//! Admitted operations borrow the caller's execution resources.

const scalar = @import("shared/scalar.zig");
const operands = @import("structured/operands.zig");
const operations = @import("structured/operations.zig");

pub const TransposeMode = scalar.TransposeMode;
pub const Real = scalar.Real;
pub const isZero = scalar.isZero;
pub const one = scalar.one;
pub const zero = scalar.zero;

pub const ConstVector = operands.ConstVector;
pub const Vector = operands.Vector;
pub const ConstMatrix = operands.ConstMatrix;
pub const Matrix = operands.Matrix;
pub const MatrixProduct = operands.MatrixProduct;
pub const MatrixVectorProduct = operands.MatrixVectorProduct;

pub const swapVectorViews = operations.swapVectors;
pub const swapVectorViewsAdmitted = operations.swapVectorsAdmitted;
pub const copyVectorView = operations.copyVector;
pub const copyVectorViewAdmitted = operations.copyVectorAdmitted;
pub const scaleVectorView = operations.scaleVector;
pub const scaleVectorViewAdmitted = operations.scaleVectorAdmitted;
pub const addScaledVectorView = operations.addScaledVector;
pub const addScaledVectorViewAdmitted = operations.addScaledVectorAdmitted;
pub const combineVectorViews = operations.combineVectors;
pub const combineVectorViewsAdmitted = operations.combineVectorsAdmitted;
pub const dotProductView = operations.dotProduct;
pub const dotProductViewAdmitted = operations.dotProductAdmitted;
pub const euclideanNormView = operations.euclideanNorm;
pub const euclideanNormViewAdmitted = operations.euclideanNormAdmitted;
pub const multiplyMatrixVector = operations.multiplyMatrixVector;
pub const multiplyMatrixVectorAdmitted = operations.multiplyMatrixVectorAdmitted;
pub const multiplyMatrices = operations.multiplyMatrices;
pub const multiplyRealMatricesAdmitted = operations.multiplyRealMatricesAdmitted;
pub const multiplyF64NNExplicit = operations.multiplyF64NNExplicit;
pub const multiplyF64TNExplicit = operations.multiplyF64TNExplicit;
pub const NTMethod = operations.NTMethod;
pub const multiplyF64NTExplicit = operations.multiplyF64NTExplicit;
pub const multiplyComplexMatricesAdmitted = operations.multiplyComplexMatricesAdmitted;

pub const multiplyC128Explicit = operations.multiplyC128Explicit;
