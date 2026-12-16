// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! BLAS operation modes, option decoding and the scalar names used by kernels.
const std = @import("std");
const types = @import("../../types.zig");
const numbers = @import("../../scalar.zig");

pub const BlasInt = types.BlasInt;
pub const ComplexF32 = types.ComplexF32;
pub const ComplexF64 = types.ComplexF64;

pub const TransposeMode = enum { no_trans, trans, conj_trans };
pub const Triangle = enum { upper, lower };
pub const Diagonal = enum { unit, non_unit };
pub const OperandSide = enum { left, right };

pub const Order = TransposeMode;
pub const Uplo = Triangle;
pub const Diag = Diagonal;
pub const Side = OperandSide;

pub const isComplex = numbers.isComplex;
pub const Real = numbers.Real;
pub const complexF32Lanes = numbers.complexF32Lanes;
pub const complexF32Bits = numbers.complexF32Bits;
pub const zero = numbers.zero;
pub const one = numbers.one;
pub const realScalar = numbers.realScalar;
pub const add = numbers.add;
pub const sub = numbers.sub;
pub const neg = numbers.neg;
pub const mul = numbers.mul;
pub const divv = numbers.divv;
pub const conj = numbers.conj;
pub const maybeConj = numbers.maybeConj;
pub const realPart = numbers.realPart;
pub const imagPart = numbers.imagPart;
pub const isZero = numbers.isZero;
pub const isZeroEncoding = numbers.isZeroEncoding;
pub const isOne = numbers.isOne;
pub const abs1 = numbers.abs1;
pub const abs2 = numbers.abs2;
pub const finiteVector = numbers.finiteVector;
pub const allFinite = numbers.allFinite;

pub fn fromChar(p: [*]const u8) u8 {
    return std.ascii.toUpper(p[0]);
}

pub fn parseTrans(p: [*]const u8) Order {
    return switch (fromChar(p)) {
        'T' => .trans,
        'C' => .conj_trans,
        else => .no_trans,
    };
}

pub fn parseUplo(p: [*]const u8) Uplo {
    return if (fromChar(p) == 'L') .lower else .upper;
}

pub fn parseDiag(p: [*]const u8) Diag {
    return if (fromChar(p) == 'U') .unit else .non_unit;
}

pub fn parseSide(p: [*]const u8) Side {
    return if (fromChar(p) == 'R') .right else .left;
}

pub const fromReal = realScalar;
pub const divide = divv;
pub const conjugate = conj;
pub const conjugateIf = maybeConj;
pub const absoluteSum = abs1;
pub const absoluteMagnitude = abs2;
