// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! One launch contract for preparation, host dispatch and device exports.
//! An explicit serial reduction preserves increasing column order per row.
pub const threads = 128;
pub const Variant = enum {
    scalar,
    subwarp4,
    subwarp8,
    warp,
    tile4,
    subwarp8_tile4,
    warp_tile4,
    scalar_tile8,
    subwarp4_tile4,
    subwarp4_tile8,
    subwarp4_tile9,
    subwarp8_tile8,
    subwarp8_tile9,

    pub fn lanes(v: Variant) u32 {
        return switch (v) {
            .scalar, .tile4, .scalar_tile8 => 1,
            .subwarp4, .subwarp4_tile4, .subwarp4_tile8, .subwarp4_tile9 => 4,
            .subwarp8, .subwarp8_tile4, .subwarp8_tile8, .subwarp8_tile9 => 8,
            .warp, .warp_tile4 => 32,
        };
    }
    pub fn tile(v: Variant) u32 {
        return switch (v) {
            .scalar, .subwarp4, .subwarp8, .warp => 1,
            .tile4, .subwarp4_tile4, .subwarp8_tile4, .warp_tile4 => 4,
            .scalar_tile8, .subwarp4_tile8, .subwarp8_tile8 => 8,
            .subwarp4_tile9, .subwarp8_tile9 => 9,
        };
    }
    pub fn specializedTail(v: Variant) bool {
        return v.tile() >= 8 or v == .subwarp4_tile4;
    }
    pub fn name(comptime v: Variant, comptime T: type) [:0]const u8 {
        return "zynum_gpu_csr_" ++ @tagName(v) ++ "_" ++ @typeName(T);
    }
};

pub fn isIrregular(rows: u32, nonzeros: u32, longest: u32) bool {
    return @as(u64, longest) * rows > @as(u64, nonzeros) * 3;
}

/// Deterministic heuristics. No per-call probing, sorting or allocations.
pub fn select(comptime T: type, average: u32, irregular: bool, rhs: u32) Variant {
    if (rhs == 1) {
        if (irregular) {
            if (average <= 3) return .subwarp4;
            return if (average <= 24) .subwarp8 else .warp;
        }
        if (average <= 7) return .scalar;
        if (T == f32 and average <= 21) return .subwarp4;
        return if (average <= 96) .subwarp8 else .warp;
    }
    if (rhs <= 4) {
        if (irregular) {
            if (average <= 3 and T == f32) return .subwarp4_tile4;
            if (average <= 24) return .subwarp8_tile4;
            return if (T == f64 or average > 96) .warp else .warp_tile4;
        }
        if (average <= 7) return .tile4;
        if (average <= 24) return .subwarp4_tile4;
        return if (average <= 96 or T == f32) .subwarp8_tile4 else .warp_tile4;
    }
    if (!irregular and average <= 7) return .scalar_tile8;
    if (irregular and average > 24) return if (T == f64 and rhs <= 9) .warp else .warp_tile4;
    const narrow = if (irregular) average <= 3 else average <= 32;
    const eight = rhs % 8 == 0;
    if (narrow) return if (eight) .subwarp4_tile8 else .subwarp4_tile9;
    return if (eight) .subwarp8_tile8 else .subwarp8_tile9;
}
