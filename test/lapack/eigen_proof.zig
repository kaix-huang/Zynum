// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const proof = @import("eigen-proof");
const t = std.testing;
fn value(r: std.Random) f64 {
    return std.math.ldexp(r.float(f64) - 0.5, r.intRangeAtMost(i32, -90, 90));
}
test "wider proof batches keep each ordered stream and both tails" {
    const cap = 264;
    const a = t.allocator;
    const h = try a.alloc(f64, cap * (cap + 11));
    defer a.free(h);
    const s = try a.alloc(f64, cap * (cap + 11));
    defer a.free(s);
    const v = try a.alloc(f64, cap * cap);
    defer a.free(v);
    var gen = std.Random.DefaultPrng.init(0x652e9fcb);
    const r = gen.random();
    var words: [cap * 2]f64 = undefined;
    var replica: [cap * 2]f64 = undefined;
    for (65..cap + 1) |n| {
        const ldh = n + n % 7;
        const lds = n + n % 11;
        @memset(h, std.math.nan(f64));
        @memset(s, std.math.nan(f64));
        for (0..n) |j| {
            for (0..n) |i| {
                h[i + j * ldh] = value(r);
                s[i + j * lds] = value(r);
                v[i + j * n] = value(r);
            }
        }
        for ([_]usize{ 0, n / 2, n - 1 }) |index| {
            var p = proof.Column{ .h = h, .s = s, .ldh = ldh, .lds = lds, .vectors = v, .sy = words[0..n], .sy_abs = words[n .. 2 * n], .index = index, .lambda = value(r), .residual_error = 0x1p-43, .gram_error = 0x1p-44, .residual_limit = std.math.inf(f64), .gram_squared = 0.25 };
            const orig = p;
            proof.check(2, 1, 1, &p);
            try t.expect(p.residual_passed);
            try t.expect(std.math.isFinite(p.gram_squared));
            inline for (.{ 2, 4 }) |batch| {
                var q = orig;
                q.sy = replica[0..n];
                q.sy_abs = replica[n .. 2 * n];
                @memset(&replica, std.math.nan(f64));
                proof.check(2, 4, batch, &q);
                try t.expect(q.residual_passed);
                try t.expectEqual(@as(u64, @bitCast(p.gram_squared)), @as(u64, @bitCast(q.gram_squared)));
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(words[0 .. 2 * n]), std.mem.sliceAsBytes(replica[0 .. 2 * n]));
                try t.expect(std.math.isNan(replica[2 * n - 1]) == false);
                q.residual_limit = 0;
                proof.check(2, 4, batch, &q);
                try t.expect(!q.residual_passed);
                try t.expectEqual(@as(u64, @bitCast(p.gram_squared)), @as(u64, @bitCast(q.gram_squared)));
            }
        }
    }
}

// The selected column has exactly two off-diagonal entries, 3/4 and 1.
// Its residual norm is 5/4. With a 1/32 relative envelope the bound is
// exactly 165/128. A second vector overlaps this column by 1/2 so the
// Gram contribution, when evaluated, is exactly 1/4.
test "the residual boundary is inclusive and a rejected column cannot update the Gram sum" {
    const n = 67;
    const ld = 70;
    var h: [n * ld]f64 = undefined;
    var s: [n * ld]f64 = undefined;
    var v: [n * n]f64 = undefined;
    var sy: [n]f64 = undefined;
    var magnitudes: [n]f64 = undefined;
    const boundary: f64 = 165.0 / 128.0;
    const word: u64 = @bitCast(boundary);
    for ([_]usize{ 0, 1, 3, 7, 8, 63, 64, 65, 66 }) |j| {
        @memset(&h, std.math.nan(f64));
        @memset(&s, std.math.nan(f64));
        @memset(&v, 0);
        for (0..n) |i| {
            @memset(h[i * ld ..][0..n], 0);
            @memset(s[i * ld ..][0..n], 0);
            s[i * ld + i] = 1;
            v[i * n + i] = 1;
        }
        const a = (j + 1) % n;
        const b = (j + 3) % n;
        h[j * ld + a] = 0.75;
        h[a * ld + j] = 0.75;
        h[j * ld + b] = 1;
        h[b * ld + j] = 1;
        v[a * n + j] = 0.5;
        inline for (.{ 1, 2, 4 }) |rows| {
            for ([_]u64{ word - 1, word, word + 1 }) |limit| {
                var p = proof.Column{
                    .h = &h,
                    .s = &s,
                    .ldh = ld,
                    .lds = ld,
                    .vectors = &v,
                    .sy = &sy,
                    .sy_abs = &magnitudes,
                    .index = j,
                    .lambda = 0,
                    .residual_error = 0x1p-5,
                    .gram_error = 0,
                    .residual_limit = @bitCast(limit),
                    .gram_squared = 1,
                };
                proof.check(2, if (rows == 1) 1 else 4, rows, &p);
                try t.expectEqual(limit >= word, p.residual_passed);
                try t.expectEqual(if (limit >= word) @as(f64, 1.25) else 1.0, p.gram_squared);
            }
        }
    }
}
