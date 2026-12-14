// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const binary128 = @import("binary128");

test "binary128 multiply retains the carry and rounds gradual underflow once" {
    const one: u128 = 0x3fff0000000000000000000000000000;
    const half: u128 = 0x3ffe0000000000000000000000000000;
    const below_one: u128 = one - 1;
    const min_normal: u128 = @as(u128, 1) << 112;
    const sign: u128 = @as(u128, 1) << 127;
    const infinity: u128 = 0x7fff0000000000000000000000000000;
    const cases = [_][3]u128{
        .{ below_one, 0x3ffefffffffffffffffffffffffe0000, 0x3ffefffffffffffffffffffffffdffff },
        .{ 0x3ffe5a393703aae942c02ef210233592, 0x3ffefd831c1cdbed17a274edd6b39f79, 0x3ffe588a89d75db421963332118d44fc },
        .{ 1, half, 0 },
        .{ sign | 1, half, sign },
        .{ 1, half + 1, 1 },
        .{ min_normal, below_one, min_normal },
        .{ infinity - 1, one + 1, infinity },
    };
    for (cases) |entry| {
        const a: f128 = @bitCast(entry[0]);
        const b: f128 = @bitCast(entry[1]);
        try std.testing.expectEqual(entry[2], @as(u128, @bitCast(binary128.mulNearestEven(a, b))));
        try std.testing.expectEqual(entry[2], @as(u128, @bitCast(binary128.mulNearestEven(b, a))));
    }
}

const wide_hidden: u128 = @as(u128, 1) << 112;

noinline fn stockAdd(a: u128, b: u128) u128 {
    @setFloatMode(.strict);
    return @bitCast(@as(f128, @bitCast(a)) + @as(f128, @bitCast(b)));
}

test "positive quad additions exactly match sequential binary128" {
    const e: u128 = @as(u128, 16383) << 112;
    const exponents = [_]u7{ 0, 1, 2, 3, 44, 60, 111, 112, 113, 114, 115, 116, 127 };
    const fractions = [_]u128{ 0, 1, 2, 3, wide_hidden / 2, wide_hidden - 2, wide_hidden - 1 };
    for (exponents) |d| for (fractions) |a| for (fractions) |b| {
        const x = e + a;
        const y = e - (@as(u128, d) << 112) + b;
        try std.testing.expectEqual(stockAdd(x, y), binary128.addSquares(x, y));
        try std.testing.expectEqual(stockAdd(y, x), binary128.addSquares(y, x));
    };
    var prng = std.Random.DefaultPrng.init(0x9aed384a);
    const random = prng.random();
    var sum: u128 = 0;
    var oracle: u128 = 0;
    for (0..50_000) |i| {
        const exponent = 16383 + random.intRangeAtMost(i32, -2150, 2048);
        const y = (@as(u128, @intCast(exponent)) << 112) | random.int(u112);
        const x = (@as(u128, @intCast(exponent + random.intRangeAtMost(i32, -48, 128))) << 112) | random.int(u112);
        try std.testing.expectEqual(stockAdd(x, y), binary128.addSquares(x, y));
        if (i % 4096 == 0) {
            sum = 0;
            oracle = 0;
        }
        sum = binary128.addSquares(sum, y);
        oracle = stockAdd(oracle, y);
        try std.testing.expectEqual(oracle, sum);
    }
}
