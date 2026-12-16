// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
const std = @import("std");
const kernel = @import("core/matrix_matrix/explicit_c128_kernel.zig");
const C = @import("types.zig").ComplexF64;
const testing = std.testing;

fn fromWord(word: u64) f64 {
    return @bitCast(word);
}

test "bitwise range check ignores inactive outputs and all physical padding" {
    inline for ([_]comptime_int{ 4, 8 }) |lanes| {
        inline for (.{ false, true }) |is_tn| {
            var a: [13 * 21]C = @splat(.{ .re = fromWord(0x7ff0000000000055), .im = 1 });
            var b = a;
            var c = a;
            const n = 9;
            const k = 11;
            const ld = 21;
            for (0..if (is_tn) lanes else k) |col| @memset(a[col * ld ..][0..if (is_tn) k else lanes], .{ .re = -0.25, .im = 0.125 });
            for (0..if (is_tn) n else k) |col| @memset(b[col * ld ..][0..if (is_tn) k else n], .{ .re = 0.5, .im = 0.375 });
            var task: kernel.Task = .{
                .m = lanes + 1,
                .n = n,
                .k = k,
                .alpha = .{ .re = 1, .im = 0 },
                .a = &a,
                .lda = ld,
                .b = &b,
                .ldb = ld,
                .beta = .{ .re = -0.0, .im = 0.0 },
                .c = &c,
                .ldc = ld,
            };
            try testing.expect(kernel.canUseWide(lanes, is_tn, task, lanes));
            task.beta.im = 0.125;
            try testing.expect(!kernel.canUseWide(lanes, is_tn, task, lanes));
            const saved = c;
            var rejected = kernel.Packet{ .task = &task, .is_tn = is_tn };
            kernel.run(lanes, is_tn, &rejected);
            try testing.expectEqual(@as(i32, 0), rejected.rows);
            try testing.expectEqualSlices(u8, std.mem.asBytes(&saved), std.mem.asBytes(&c));
            for (0..n) |col| @memset(c[col * ld ..][0..lanes], .{ .re = 1, .im = 2 });
            c[0].im = -0x1p320;
            try testing.expect(!kernel.canUseWide(lanes, is_tn, task, lanes));
            c[0].im = 0x1.fffffffffffffp319;
            try testing.expect(kernel.canUseWide(lanes, is_tn, task, lanes));
            task.beta.re = 0x1p320;
            try testing.expect(!kernel.canUseWide(lanes, is_tn, task, lanes));
            task.beta.re = -0.0;
            task.alpha.im = fromWord(0x7ff0000000001234);
            try testing.expect(!kernel.canUseWide(lanes, is_tn, task, lanes));
            task.alpha.im = 0.125;
            task.alpha.re = -0x1p320;
            try testing.expect(!kernel.canUseWide(lanes, is_tn, task, lanes));
            task.alpha.re = 0x1.fffffffffffffp319;
            b[0].re = -0x1p320;
            try testing.expect(!kernel.canUseWide(lanes, is_tn, task, lanes));
            b[0].re = -0x1.fffffffffffffp319;
            a[0].im = 0x1p320;
            try testing.expect(!kernel.canUseWide(lanes, is_tn, task, lanes));
            a[0].im = 0x1.fffffffffffffp319;
            try testing.expect(kernel.canUseWide(lanes, is_tn, task, lanes));
        }
    }
}
