// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Screened, increasing-K binary64 NT contraction for SME F64F64.
const std = @import("std");
const streaming = @import("../asm/streaming_panel.zig");
const SaveWords = streaming.SaveWords;
const Tile = @import("../../../shared/matrix_matrix/task.zig").NTPanel;

pub const enabled = streaming.enabled;

const check = @import("ordered_proof.zig");
const fmt = std.fmt.comptimePrint;

fn transfer(comptime rows: usize, comptime cols: usize, comptime isload: bool) []const u8 {
    const op = if (isload) "ld1d" else "st1d";
    const mask = if (isload) "/z" else "";
    comptime var s: []const u8 = "mov x10, x2\nmov x13, x4\n";
    inline for (0..cols) |c| {
        s = s ++ "mov w12, #0\n1:\n";
        inline for (0..rows) |r| {
            if (r > 0) s = s ++ fmt("addvl x11, x10, #{d}\n", .{r});
            s = s ++ fmt("{s} {{ za{d}v.d[w12, 0] }}, p{d}{s}, [x{d}]\n", .{ op, r * cols + c, r, mask, if (r == 0) 10 else 11 });
        }
        s = s ++ "subs x13, x13, #1\nb.eq 2f\nadd x10, x10, x6\nadd w12, w12, #1\ncmp w12, #8\nb.lo 1b\n";
    }
    return s ++ "2:\n";
}

// A read-only strip is screened once per K block, on its first use.
// With an already proven IXC, only a range check is necessary. Otherwise
// both inputs must fit grids fine enough to make every dot product exact.
const Guard = struct {
    sides: u2,
    exact: bool,

    fn checks(g: Guard, side: usize) bool {
        return g.sides & (@as(u2, 1) << @intCast(side)) != 0;
    }
};

fn step(comptime guard: Guard, comptime rows: usize, comptime cols: usize, comptime z: usize) []const u8 {
    comptime var s: []const u8 = "";
    inline for (0..rows + cols) |id| {
        const isb = id >= rows;
        s = s ++ fmt("ld1d {{ z{d}.d }}, p{d}/z, [x{d}, #{d}, mul vl]\n", .{ z + id, id, @intFromBool(isb), if (isb) id - rows else id });
    }
    s = s ++ "add x0, x0, x7\nadd x1, x1, x8\n";
    inline for (0..rows) |r| {
        inline for (0..cols) |c| {
            s = s ++ fmt("fmopa za{d}.d, p{d}/m, p{d}/m, z{d}.d, z{d}.d\n", .{ r * cols + c, r, rows + c, z + r, z + rows + c });
        }
    }
    inline for (0..rows + cols) |id| {
        const side = @intFromBool(id >= rows);
        if (!guard.checks(side)) continue;
        const op = fmt("z{d}.d", .{z + id});
        const low = fmt("z{d}.d", .{16 + id});
        const mask = fmt("p{d}", .{id});
        s = s ++ "lsl " ++ op ++ ", " ++ op ++ ", #1\n";
        s = s ++ "cmpne p6.d, " ++ mask ++ "/z, " ++ op ++ ", #0\n";
        if (guard.exact) {
            const high = fmt("z{d}.d", .{22 + id});
            const bits = fmt("z{d}.d", .{28 + @as(usize, side)});
            s = s ++ "umin " ++ low ++ ", p6/m, " ++ low ++ ", " ++ op ++ "\n";
            s = s ++ "umax " ++ high ++ ", p6/m, " ++ high ++ ", " ++ op ++ "\n";
            s = s ++ "orr " ++ bits ++ ", " ++ bits ++ ", " ++ op ++ "\n";
        } else {
            // Subtracting the first accepted value maps both tails to large unsigned values.
            s = s ++ "sub " ++ op ++ ", " ++ op ++ ", z30.d\n";
            s = s ++ "umax " ++ low ++ ", p6/m, " ++ low ++ ", " ++ op ++ "\n";
        }
    }
    return s;
}

// z16–21 and z22–27 hold independent minima and maxima. z28–29
// collect significand bits. The first vector on each side carries the
// previous panel's extrema. Inactive load lanes are always zero.
fn gridTransfer(comptime guard: Guard, comptime rows: usize, comptime cols: usize, comptime load: bool) []const u8 {
    comptime var s: []const u8 = "";
    inline for (0..2) |side| {
        if (!guard.checks(side)) continue;
        const first = if (side == 0) 0 else rows;
        const end = if (side == 0) rows else rows + cols;
        const lo = 16 + first;
        const hi = 22 + first;
        const bits = 28 + side;
        const base = side * @sizeOf(check.Grid);
        if (load) {
            s = s ++ fmt("ld1rd {{ z{d}.d }}, p7/z, [x15, #{d}]\n", .{ lo, base });
            s = s ++ fmt("ld1rd {{ z{d}.d }}, p7/z, [x15, #{d}]\n", .{ hi, base + 8 });
            s = s ++ fmt("ld1rd {{ z{d}.d }}, p7/z, [x15, #{d}]\n", .{ bits, base + 16 });
            inline for (first + 1..end) |id| {
                s = s ++ fmt("mov z{d}.d, #-1\nmov z{d}.d, #0\n", .{ 16 + id, 22 + id });
            }
        } else {
            inline for (first + 1..end) |id| {
                s = s ++ fmt("umin z{d}.d, p7/m, z{d}.d, z{d}.d\n", .{ lo, lo, 16 + id });
                s = s ++ fmt("umax z{d}.d, p7/m, z{d}.d, z{d}.d\n", .{ hi, hi, 22 + id });
            }
            s = s ++ fmt("uminv d0, p7, z{d}.d\numaxv d1, p7, z{d}.d\norv d2, p7, z{d}.d\n", .{ lo, hi, bits });
            s = s ++ fmt("str d0, [x15, #{d}]\nstr d1, [x15, #{d}]\nstr d2, [x15, #{d}]\n", .{ base, base + 8, base + 16 });
        }
    }
    return s;
}

// Each ZA tile holds eight rows by eight columns. p0–p5 mask the operand tails.
fn code(comptime guard: Guard, comptime rows: usize, comptime cols: usize, comptime u: usize) []const u8 {
    comptime var s: []const u8 = "mov x15, x6\nldp x7, x8, [x5]\nldp x6, x9, [x5, #16]\nldr x16, [x5, #32]\n";
    inline for (0..rows + cols) |id| {
        const isb = id >= rows;
        s = s ++ fmt("mov x14, #{d}\nwhilelo p{d}.d, x14, x{d}\n", .{ 8 * (if (isb) id - rows else id), id, if (isb) 4 else 3 });
    }
    s = s ++ "zero {za}\ncbnz x16, 3f\n" ++ transfer(rows, cols, true) ++ "3:\n";
    if (guard.sides != 0) s = s ++ "ptrue p7.d\n";
    if (guard.exact) {
        s = s ++ gridTransfer(guard, rows, cols, true);
    } else if (guard.sides != 0) {
        s = s ++ "mov z30.d, #0x6000000000000000\nmov z31.d, #0x4000000000000000\n";
        inline for (0..rows + cols) |id| s = s ++ fmt("mov z{d}.d, #0\n", .{16 + id});
    }
    if (u > 1) {
        s = s ++ fmt("cmp x9, #{d}\nb.lo 5f\n4:\n", .{u});
        inline for (0..u) |index| s = s ++ step(guard, rows, cols, (index % 2) * 8);
        s = s ++ fmt("sub x9, x9, #{d}\ncmp x9, #{d}\nb.hs 4b\n5:\n", .{ u, u });
    }
    s = s ++ "cbz x9, 7f\n6:\n" ++ step(guard, rows, cols, 0) ++ "subs x9, x9, #1\nb.ne 6b\n7:\n" ++ transfer(rows, cols, false);
    if (guard.exact) {
        s = s ++ gridTransfer(guard, rows, cols, false);
    } else if (guard.sides != 0) {
        inline for (1..rows + cols) |id| s = s ++ fmt("umax z16.d, p7/m, z16.d, z{d}.d\n", .{16 + id});
        s = s ++ "cmphs p6.d, p7/z, z16.d, z31.d\ncset x10, ne\nstr x10, [x15]\n";
    }
    s = s ++ "ret";
    return s;
}

const Screen = extern union {
    invalid: usize,
    grids: [2]check.Grid,
};

const Strides = extern struct { a: usize, b: usize, c: usize, k: usize, first: usize };
const Panel = streaming.Leaf(*const Strides, *Screen);

fn select(comptime guard: Guard, comptime rows: usize, comptime cols: usize, comptime u: usize, m: usize, n: usize) Panel.Fn {
    if (rows == 4 and m <= 24) return select(guard, 3, cols, u, m, n);
    if (rows == 3 and m <= 16) return select(guard, 2, cols, u, m, n);
    if (rows == 2 and m <= 8) return select(guard, 1, cols, u, m, n);
    if (cols == 2 and n <= 8) return select(guard, rows, 1, u, m, n);
    @setEvalBranchQuota(1_000_000);
    return Panel.bind(comptime code(guard, rows, cols, u));
}

/// A worker with default FPCR passes its saved FPSR and validated, nonempty
/// disjoint output and input spans are required. A and B may overlap.
/// Computes alpha=1, beta=±0 in increasing K. When false, C may need to
/// be fully overwritten. The caller retains its incoming floating state.
///
/// Valid data are signed zeros or have magnitude in [2^-255, 2^257). Every product
/// is a multiple of 2^-614. Nonzero exact differences and partial sums
/// therefore cannot underflow. For K <= 2^32 the partial sum bound
/// p*2^515 is exact for every p and below 2^548. Only IXC can change.
/// An already sticky IXC or a rounded prefix proves the final flag. Otherwise
/// bound all integer partial sums on the product grid by 53 bits. Recompute
/// in the ordinary ordered kernel if any block fails either proof.
pub fn tryContract(tile: Tile, incoming: u64) bool {
    if (comptime !enabled) return false;
    if (tile.depth < 128 or tile.depth > 1 << 32 or tile.m < 8 or tile.n < 4) return false;
    const max_stride = std.math.maxInt(usize) / @sizeOf(f64);
    if (tile.lda > max_stride or tile.ldb > max_stride or tile.ldc > max_stride) return false;
    if ((streaming.availableWidth() orelse return false) != 8) return false;
    const proof = check.prefixProof(tile.a, tile.lda, tile.b, tile.ldb, tile.depth, incoming);
    if (proof == .invalid) return false;
    var screen: Screen = .{ .grids = @splat(.{}) };

    const rows = 4;
    const cols = 2;
    const unroll = 2;
    const chunk = 2048;

    var saved: SaveWords align(16) = undefined;
    var p: usize = 0;
    while (p < tile.depth) {
        const count = @min(tile.depth - p, chunk);
        const strides: Strides = .{ .a = tile.lda * 8, .b = tile.ldb * 8, .c = tile.ldc * 8, .k = count, .first = @intFromBool(p == 0) };
        var j: usize = 0;
        while (j < tile.n) {
            const width = @min(tile.n - j, cols * 8);
            var i: usize = 0;
            while (i < tile.m) {
                const height = @min(tile.m - i, rows * 8);
                // A panel observes all active A rows and B columns. Check A
                // only in the first column strip, and B in the first row strip.
                const sides = @as(u2, @intFromBool(j == 0)) | (@as(u2, @intFromBool(i == 0)) << 1);
                const f = switch (sides) {
                    0 => select(.{ .sides = 0, .exact = false }, rows, cols, unroll, height, width),
                    inline 1...3 => |g| if (proof == .need_grid)
                        select(.{ .sides = g, .exact = true }, rows, cols, unroll, height, width)
                    else
                        select(.{ .sides = g, .exact = false }, rows, cols, unroll, height, width),
                };
                f(tile.a + i + p * tile.lda, tile.b + j + p * tile.ldb, tile.c + i + j * tile.ldc, height, width, &strides, &screen, &saved);
                if (proof == .inexact_set and sides != 0 and screen.invalid != 0) return false;
                i += height;
            }
            j += width;
        }
        p += count;
        if (proof == .need_grid and !check.provesExact(&screen.grids, p)) return false;
    }
    if (proof == .inexact_set and (incoming & check.inexact) == 0) check.writeFpsr(incoming | check.inexact);
    return true;
}
