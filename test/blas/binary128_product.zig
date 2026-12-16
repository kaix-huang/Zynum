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

// Keep the complete, unnormalized integer product. This oracle needs
// neither the runtime's quad multiply nor the library's two-word rounding.
fn exactProduct(a: u128, b: u128) u128 {
    const sign = (a ^ b) & (@as(u128, 1) << 127);
    const ea: i32 = @as(u15, @truncate(a >> 112));
    const eb: i32 = @as(u15, @truncate(b >> 112));
    const ma = (a & (wide_hidden - 1)) | if (ea == 0) 0 else wide_hidden;
    const mb = (b & (wide_hidden - 1)) | if (eb == 0) 0 else wide_hidden;
    const product = @as(u256, ma) * mb;
    if (product == 0) return sign;
    const scale = @as(i32, @max(ea, 1)) + @max(eb, 1) - 16383 - 224;
    const exponent: i32 = @max(1, scale + 255 - @as(i32, @clz(product)));
    if (exponent >= 32767) return sign | (32767 * wide_hidden);
    const shift = exponent - 112 - scale;
    if (shift > 226) return sign;
    const rounded = if (shift <= 0) product << @intCast(-shift) else blk: {
        const drop: u8 = @intCast(shift);
        const half = @as(u256, 1) << (drop - 1);
        const parity = (product >> drop) & 1;
        break :blk (product + (half - 1) + parity) >> drop;
    };
    return sign | (@as(u128, @intCast(exponent - 1)) * wide_hidden + @as(u128, @intCast(rounded)));
}

test "binary128 product agrees with a full integer product across exponent boundaries" {
    // Multiplication by 1.5 hits exact midpoints on both sides of the
    // normalization boundary. Exercise both parities of the retained bit.
    const one = 16383 * wide_hidden;
    const a_bits = one + wide_hidden / 2;
    for ([_]u128{ 1, 3, wide_hidden / 2 + 2, wide_hidden / 2 + 6 }) |fraction| {
        const b_bits = one + fraction;
        const expected = exactProduct(a_bits, b_bits);
        try std.testing.expectEqual(expected, @as(u128, @bitCast(binary128.mulNearestEven(@bitCast(a_bits), @bitCast(b_bits)))));
        try std.testing.expectEqual(expected, @as(u128, @bitCast(binary128.mulF64NearestEven(@bitCast(b_bits), 1.5))));
    }
    var prng = std.Random.DefaultPrng.init(0x27e8bf07);
    const random = prng.random();
    const edges = [_]u128{ 0, 1, 2, 16269, 16270, 16271, 16367, 16368, 16369, 16381, 16382, 16383, 16384, 32765, 32766 };
    for (0..24_000) |i| {
        const ea = if (i % 2 == 0) random.intRangeAtMost(u128, 0, 32766) else edges[i % edges.len];
        const eb = if (i % 2 == 0) random.intRangeAtMost(u128, 0, 32766) else edges[(i / edges.len) % edges.len];
        const a = (ea << 112) | random.int(u112) | (@as(u128, random.int(u1)) << 127);
        const b = (eb << 112) | random.int(u112) | (@as(u128, random.int(u1)) << 127);
        const result = binary128.mulNearestEven(@bitCast(a), @bitCast(b));
        try std.testing.expectEqual(exactProduct(a, b), @as(u128, @bitCast(result)));
    }
}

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

noinline fn stockSub(a: u128, b: u128) u128 {
    @setFloatMode(.strict);
    return @bitCast(@as(f128, @bitCast(a)) - @as(f128, @bitCast(b)));
}

fn checkSigned(a: u128, b: u128) !void {
    const x: f128 = @bitCast(a);
    const y: f128 = @bitCast(b);
    try std.testing.expectEqual(stockAdd(a, b), @as(u128, @bitCast(binary128.addNearestEven(x, y))));
    try std.testing.expectEqual(stockSub(a, b), @as(u128, @bitCast(binary128.addNearestEven(x, -y))));
}

test "signed wide sums retain cancellation, the predecessor spacing and sticky bits" {
    const sign = @as(u128, 1) << 127;
    const fractions = [_]u128{ 0, 1, 2, wide_hidden / 2, wide_hidden - 2, wide_hidden - 1 };
    for ([_]u128{ 113, 114, 115, 16383, 32765, 32766 }) |e| {
        for ([_]u7{ 0, 1, 2, 3, 4, 63, 64, 111, 112, 113, 114, 115, 127 }) |gap| {
            if (gap > e) continue;
            for (fractions) |a| for (fractions) |b| {
                const x = e * wide_hidden + a;
                const y = (e - gap) * wide_hidden + b;
                try checkSigned(x, y);
                try checkSigned(y, sign | x);
                try checkSigned(sign | x, sign | y);
            };
        }
    }
    const one: u128 = 16383 * wide_hidden;
    const inf = 32767 * wide_hidden;
    for ([_]u128{ 0, sign, 1, sign | 1, inf, sign | inf, inf | 3, inf | (wide_hidden / 2) | 17 }) |special| {
        try checkSigned(one, special);
        try checkSigned(special, one);
    }
    // The opposite-signed addend is 114 binades below one and still
    // rounds the result to the next representable number below one.
    try std.testing.expectEqual(one - 1, @as(u128, @bitCast(binary128.addNearestEven(1, -0x1.8p-114))));
}

noinline fn stockMixed(a: f128, b: f64) u128 {
    @setFloatMode(.strict);
    return @bitCast(a * @as(f128, b));
}

noinline fn stockNarrow(a: f128) u64 {
    @setFloatMode(.strict);
    return @bitCast(@as(f64, @floatCast(a)));
}

test "mixed products and conversions agree with the ordinary wide operations" {
    const sign = @as(u128, 1) << 127;
    const one: u128 = 16383 * wide_hidden;
    const max = 32767 * wide_hidden - 1;
    const small = std.math.floatTrueMin(f64);
    const large = std.math.floatMax(f64);
    for ([_]u128{ 0, sign, 1, wide_hidden, one - 1, one, one + 1, sign | one, max, sign | max }) |ab| {
        const a: f128 = @bitCast(ab);
        for ([_]f64{ 0, -0.0, small, -small, std.math.floatMin(f64), 0.5, -1, 0x1.0000000000001p0, large, -large }) |b| {
            const got = binary128.mulF64NearestEven(a, b);
            try std.testing.expectEqual(stockMixed(a, b), @as(u128, @bitCast(got)));
            try std.testing.expectEqual(@as(u128, @bitCast(@as(f128, b))), @as(u128, @bitCast(binary128.widenF64(b))));
        }
    }
    const half = @as(u128, 1) << 59;
    for ([_]u128{ 15360, 15361, 16383, 17405, 17406 }) |e| {
        for ([_]u128{ 0, half - 1, half, half + 1, 3 * half, wide_hidden - half, wide_hidden - 1 }) |f| {
            for ([_]u128{ 0, sign }) |s| {
                const x: f128 = @bitCast(s | e * wide_hidden | f);
                try std.testing.expectEqual(stockNarrow(x), @as(u64, @bitCast(binary128.narrowF64NearestEven(x))));
            }
        }
    }
    var prng = std.Random.DefaultPrng.init(0x8882_f365);
    const random = prng.random();
    for (0..16_384) |_| {
        const ab = random.int(u128);
        const b: f64 = @bitCast(random.int(u64));
        const a: f128 = @bitCast(ab);
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) continue;
        try std.testing.expectEqual(stockMixed(a, b), @as(u128, @bitCast(binary128.mulF64NearestEven(a, b))));
        try std.testing.expectEqual(stockNarrow(a), @as(u64, @bitCast(binary128.narrowF64NearestEven(a))));
        try std.testing.expectEqual(@as(u128, @bitCast(@as(f128, b))), @as(u128, @bitCast(binary128.widenF64(b))));
    }
}
