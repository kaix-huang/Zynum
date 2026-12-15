// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Sparse arithmetic uses the common scalar operations without BLAS dispatch.
const numbers = @import("../blas/scalar.zig");
pub const ComplexF32 = numbers.ComplexF32;
pub const ComplexF64 = numbers.ComplexF64;
pub const isComplex = numbers.isComplex;
pub const zero = numbers.zero;
pub const one = numbers.one;
pub const isZero = numbers.isZero;
pub const isOne = numbers.isOne;
pub const add = numbers.add;
pub const multiply = numbers.mul;
pub const maybeConjugate = numbers.maybeConj;
