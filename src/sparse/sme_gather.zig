// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Indexed eight-channel gather over eight contiguous binary64 RHS columns.
//! The caller has validated the ordered snapshot, ownership and all spans.
const std = @import("std");
const streaming = @import("../blas/kernels/arch/aarch64/asm/streaming_panel.zig");
const features = @import("../blas/kernels/arch/aarch64/features.zig");
const proof = @import("../blas/kernels/arch/aarch64/matrix_matrix/ordered_proof.zig");
const floating_point = @import("../numerics/floating_point.zig");

// The paired range-screen addition is an SME2 instruction. The runtime
// tier resolver must admit this object before invoking any of its functions.
pub const enabled = streaming.enabled and features.has_sme2;

const min_depth = 128;
const max_depth = 1 << 32;
const prefetch_distance = 16;

const Panel = streaming.Leaf([*]const u32, *u64);

// Match the range-screen representation in the SME NT kernel. Adding
// 0xd000... to either sign of a binary64 encoding in the accepted
// magnitude interval [2^-255, 2^257) leaves bits 61 and 62 clear.
// Ignore both signs of zero; any other out-of-range encoding sets one
// or both of those bits. The screen accumulates with integer OR.
fn term(comptime width: usize) []const u8 {
    const shift = if (width == 8) 6 else 7;
    return std.fmt.comptimePrint(
        \\ldr w8, [x5], #4
        \\add x10, x1, x8, lsl #{d}
        \\ld1d {{ z0.d }}, p7/z, [x0]
        \\ld1d {{ z1.d }}, p7/z, [x10]
        \\
    , .{shift}) ++
        (if (width == 16)
            \\ld1d { z2.d }, p7/z, [x10, #1, mul vl]
            \\
        else
            "") ++
        \\fmopa za0.d, p7/m, p7/m, z1.d, z0.d
        \\
    ++ (if (width == 16)
        \\fmopa za1.d, p7/m, p7/m, z2.d, z0.d
        \\
    else
        "") ++
        \\fcmne p2.d, p7/z, z0.d, #0.0
        \\fcmne p3.d, p7/z, z1.d, #0.0
        \\add { z0.d - z1.d }, { z0.d - z1.d }, z6.d
        \\orr z16.d, p2/m, z16.d, z0.d
        \\orr z17.d, p3/m, z17.d, z1.d
        \\
    ++ (if (width == 16)
        \\fcmne p4.d, p7/z, z2.d, #0.0
        \\add z2.d, z2.d, z6.d
        \\orr z18.d, p4/m, z18.d, z2.d
        \\
    else
        "") ++
        \\add x0, x0, #64
        \\
    ;
}

// x0: weights, x1: translated input base, x2: output, x3: term
// count, x4: unused on entry (loop count), x5: compact indices,
// x6: invalid screen pointer, x7: incoming save-record pointer.
// ZA rows correspond to RHSs, columns to channels. A vertical slice
// therefore publishes a contiguous row of the original output panel.
fn body(comptime width: usize) []const u8 {
    const shift = if (width == 8) 6 else 7;
    return
    \\ptrue p7.d
    \\
    ++ (if (width == 8)
        \\zero { za0.d }
        \\
    else
        \\zero { za0.d, za1.d }
        \\
    ) ++
        \\mov x10, #0xd000000000000000
        \\dup z6.d, x10
        \\mov z16.d, #0
        \\mov z17.d, #0
        \\
    ++ (if (width == 16)
        \\mov z18.d, #0
        \\
    else
        "") ++ std.fmt.comptimePrint(
        \\sub x4, x3, #{d}
        \\1:
        \\ldr w11, [x5, #{d}]
        \\add x11, x1, x11, lsl #{d}
        \\prfm pldl1keep, [x11]
        \\
    , .{ prefetch_distance, prefetch_distance * @sizeOf(u32), shift }) ++ term(width) ++
        \\subs x4, x4, #1
        \\b.ne 1b
        \\
    ++ std.fmt.comptimePrint("mov x4, #{d}\n2:\n", .{prefetch_distance}) ++ term(width) ++
        \\subs x4, x4, #1
        \\b.ne 2b
        \\orr z16.d, z16.d, z17.d
        \\
    ++ (if (width == 16)
        \\orr z16.d, z16.d, z18.d
        \\
    else
        "") ++
        \\and z16.d, z16.d, #0x6000000000000000
        \\cmpne p6.d, p7/z, z16.d, #0
        \\cset x10, ne
        \\str x10, [x6]
        \\cbnz x10, 4f
        \\mov w12, #0
        \\mov x10, x2
        \\3:
        \\st1d { za0v.d[w12, 0] }, p7, [x10]
        \\
    ++ (if (width == 16)
        \\add x11, x10, #64
        \\st1d { za1v.d[w12, 0] }, p7, [x11]
        \\
    else
        "") ++ std.fmt.comptimePrint(
        \\add x10, x10, #{d}
        \\add w12, w12, #1
        \\cmp w12, #8
        \\b.lo 3b
        \\4:
        \\ret
    , .{width * @sizeOf(f64)});
}

/// Attempts one eight-channel, width-eight fused gather. A false return
/// leaves the destination and the incoming floating environment untouched.
///
/// Every product and partial sum of screened operands is an integer
/// multiple of 2^-614 and has magnitude below 2^548 for K <= 2^32.
/// Thus no overflow or nonzero underflow occurs, and only IXC could be
/// newly observable in the ordinary FMA loop. An already sticky IXC
/// suffices; otherwise decline so the ordinary loop determines it.
pub fn tryGather(width: usize, indices: []const u32, weights: [*]const f64, input: [*]const f64, output: [*]f64) bool {
    return switch (width) {
        inline 8, 16 => |w| tryWidth(w, indices, weights, input, output),
        else => false,
    };
}

fn tryWidth(comptime width: usize, indices: []const u32, weights: [*]const f64, input: [*]const f64, output: [*]f64) bool {
    if (comptime !enabled) return false;
    if (indices.len < min_depth or indices.len > max_depth) return false;
    if (!floating_point.defaultControls()) return false;
    if ((streaming.availableWidth() orelse return false) != 8) return false;
    if (proof.readFpsr() & proof.inexact == 0) return false;

    var saved: streaming.SaveWords align(16) = undefined;
    var invalid: u64 = undefined;
    const kernel = comptime Panel.bind(body(width));
    kernel(weights, input, output, indices.len, 0, indices.ptr, &invalid, &saved);
    return invalid == 0;
}

fn expectBits(expected: []const f64, actual: []const f64) !void {
    for (expected, actual) |a, b| {
        try std.testing.expectEqual(@as(u64, @bitCast(a)), @as(u64, @bitCast(b)));
    }
}

fn reference(indices: []const u32, weights: []const f64, input: []const f64, output: []f64) void {
    @setFloatMode(.strict);
    @memset(output, 0);
    for (indices, 0..) |index, k| {
        for (0..8) |j| {
            for (0..8) |rhs| {
                const i = j * 8 + rhs;
                output[i] = @mulAdd(f64, weights[k * 8 + j], input[@as(usize, index) * 8 + rhs], output[i]);
            }
        }
    }
}

fn testAvailable() bool {
    if (comptime !enabled) return false;
    if (!floating_point.defaultControls()) return false;
    return (streaming.availableWidth() orelse return false) == 8;
}

test "SME W8 ordered gather matches increasing FMA with real-sized supports and preserves flags" {
    if (!testAvailable()) return error.SkipZigTest;
    const initial = proof.readFpsr();
    defer proof.writeFpsr(initial);
    const sticky = initial | proof.inexact | 1 | (1 << 3);
    const depth = 1326;
    const rows = 1391;
    const alloc = std.testing.allocator;
    const indices = try alloc.alloc(u32, depth);
    defer alloc.free(indices);
    const weight_storage = try alloc.alloc(f64, 1 + depth * 8);
    defer alloc.free(weight_storage);
    const input_storage = try alloc.alloc(f64, 1 + rows * 8);
    defer alloc.free(input_storage);
    const weights = weight_storage[1..];
    const input = input_storage[1..];
    var expected: [64]f64 = undefined;
    var actual: [66]f64 = @splat(-99);

    for (indices, 0..) |*index, k| index.* = @intCast((depth * 7 - k * 3) % rows);
    for (weights, 0..) |*v, i| {
        v.* = (@as(f64, @floatFromInt((i * 17) % 113)) - 56) / 31;
    }
    for (input, 0..) |*v, i| {
        v.* = (@as(f64, @floatFromInt((i * 19) % 127)) - 63) / 29;
    }
    // Repeat and reverse indices, cancellation which distinguishes separate
    // multiply/add from FMA, both signs of zero and range endpoints.
    indices[0] = 0;
    indices[1] = 1;
    indices[2] = 0;
    weights[0] = -1;
    weights[8] = 1 - 0x1p-27;
    input[0] = 1;
    input[8] = 1 + 0x1p-27;
    weights[16] = -0.0;
    input[1] = -0.0;
    weights[3] = 0x1p-255;
    weights[4] = 0x1.fffffffffffffp256;
    input[3] = -0x1.fffffffffffffp256;
    input[4] = 0x1p-255;

    inline for (.{ 128, 129, 1255, 1326 }) |count| {
        proof.writeFpsr(sticky);
        reference(indices[0..count], weights[0 .. count * 8], input, &expected);
        const expected_flags = proof.readFpsr();
        proof.writeFpsr(sticky);
        const accepted = tryGather(8, indices[0..count], weights.ptr, input.ptr, actual[1..65].ptr);
        const observed_flags = proof.readFpsr();
        try std.testing.expect(accepted);
        try std.testing.expectEqual(expected_flags, observed_flags);
        try expectBits(&expected, actual[1..65]);
        try expectBits(&.{-99}, actual[0..1]);
        try expectBits(&.{-99}, actual[65..66]);
    }
}

test "SME W8 declines unscreened data without any output or FPSR publication" {
    if (!testAvailable()) return error.SkipZigTest;
    const initial = proof.readFpsr();
    defer proof.writeFpsr(initial);
    const sticky = initial | proof.inexact;
    const depth = 128;
    var indices: [depth]u32 = @splat(0);
    indices[depth - 1] = 1;
    var weights: [depth * 8]f64 = @splat(1.25);
    var input: [16]f64 = @splat(-0.75);
    var output: [64]f64 = @splat(-99);
    const sentinel: [64]f64 = @splat(-99);

    // A preexisting inexact flag is required. The flag test is before any
    // scratch or output write; the caller can run its normal FMA path.
    const clear = sticky & ~proof.inexact;
    proof.writeFpsr(clear);
    const clear_accepted = tryGather(8, &indices, &weights, &input, &output);
    const clear_flags = proof.readFpsr();
    try std.testing.expect(!clear_accepted);
    try std.testing.expectEqual(clear, clear_flags);
    try expectBits(&sentinel, &output);

    proof.writeFpsr(sticky);
    const short_accepted = tryGather(8, indices[0 .. depth - 1], &weights, &input, &output);
    const short_flags = proof.readFpsr();
    try std.testing.expect(!short_accepted);
    try std.testing.expectEqual(sticky, short_flags);
    try expectBits(&sentinel, &output);

    // Out-of-range data occur after almost the complete accumulation.
    // Failure must still leave every public output lane untouched.
    const invalids = [_]f64{
        0x1p257,
        -0x1p257,
        0x1p-256,
        -0x1p-256,
        std.math.floatTrueMin(f64),
        -std.math.floatTrueMin(f64),
        std.math.inf(f64),
        -std.math.inf(f64),
        @bitCast(@as(u64, 0x7ff8000000000001)),
        @bitCast(@as(u64, 0x7ff0000000000001)),
    };
    for (invalids) |bad| {
        weights[(depth - 1) * 8 + 7] = bad;
        proof.writeFpsr(sticky);
        const bad_weight = tryGather(8, &indices, &weights, &input, &output);
        const weight_flags = proof.readFpsr();
        try std.testing.expect(!bad_weight);
        try std.testing.expectEqual(sticky, weight_flags);
        try expectBits(&sentinel, &output);

        weights[(depth - 1) * 8 + 7] = 1.25;
        input[15] = bad;
        proof.writeFpsr(sticky);
        const bad_input = tryGather(8, &indices, &weights, &input, &output);
        const input_flags = proof.readFpsr();
        try std.testing.expect(!bad_input);
        try std.testing.expectEqual(sticky, input_flags);
        try expectBits(&sentinel, &output);
        input[15] = -0.75;
    }

    // Zero-rich inputs, including negative zero, are range-valid.
    @memset(&weights, -0.0);
    @memset(&input, 0.0);
    input[15] = -0.0;
    var expected: [64]f64 = undefined;
    proof.writeFpsr(sticky);
    reference(&indices, &weights, &input, &expected);
    proof.writeFpsr(sticky);
    const zeros_accepted = tryGather(8, &indices, &weights, &input, &output);
    const zeros_flags = proof.readFpsr();
    try std.testing.expect(zeros_accepted);
    try std.testing.expectEqual(sticky, zeros_flags);
    try expectBits(&expected, &output);
}

test "SME W16 two-tile direct gather preserves both panels and rejects before store" {
    if (!testAvailable()) return error.SkipZigTest;
    const initial = proof.readFpsr();
    defer proof.writeFpsr(initial);
    const sticky = initial | proof.inexact;
    const depth = 1326;
    const rows = 1381;
    const alloc = std.testing.allocator;
    const indices = try alloc.alloc(u32, depth);
    defer alloc.free(indices);
    const weights = try alloc.alloc(f64, depth * 8);
    defer alloc.free(weights);
    const in_storage = try alloc.alloc(f64, rows * 16 + 1);
    defer alloc.free(in_storage);
    const input = in_storage[1..];
    var expected: [128]f64 = @splat(0);
    var actual: [130]f64 = @splat(-99);
    for (indices, 0..) |*i, k| i.* = @intCast((depth * 17 - 3 * k) % rows);
    for (weights, 0..) |*v, i| v.* = (@as(f64, @floatFromInt((i * 13) % 97)) - 48) / 19;
    for (input, 0..) |*v, i| v.* = (@as(f64, @floatFromInt((i * 37) % 103)) - 51) / 17;
    indices[0] = 0;
    indices[1] = 1;
    indices[depth - 1] = 1;
    weights[0] = -1;
    weights[8] = 1 - 0x1p-27;
    input[0] = 1;
    input[8] = 1;
    input[16] = 1 + 0x1p-27;
    input[24] = 1 + 0x1p-27;
    input[3] = -0.0;
    input[11] = 0.0;
    proof.writeFpsr(sticky);
    for (indices, 0..) |index, k| {
        for (0..8) |j| {
            for (0..16) |rhs| {
                const i = 16 * j + rhs;
                expected[i] = @mulAdd(f64, weights[8 * k + j], input[@as(usize, index) * 16 + rhs], expected[i]);
            }
        }
    }
    const expected_flags = proof.readFpsr();
    proof.writeFpsr(sticky);
    const accepted = tryGather(16, indices, weights.ptr, input.ptr, actual[1..129].ptr);
    const actual_flags = proof.readFpsr();
    try std.testing.expect(accepted);
    try std.testing.expectEqual(expected_flags, actual_flags);
    try expectBits(&expected, actual[1..129]);
    try expectBits(&.{-99}, actual[0..1]);
    try expectBits(&.{-99}, actual[129..130]);
    @memset(&actual, -99);
    input[31] = @bitCast(@as(u64, 0x7ff0000000000001));
    proof.writeFpsr(sticky);
    const rejected = tryGather(16, indices, weights.ptr, input.ptr, actual[1..129].ptr);
    const rejected_flags = proof.readFpsr();
    try std.testing.expect(!rejected);
    try std.testing.expectEqual(sticky, rejected_flags);
    const sentinel: [130]f64 = @splat(-99);
    try expectBits(&sentinel, &actual);
}
