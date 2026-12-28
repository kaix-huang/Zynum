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

const grouped = @import("../features.zig").has_sme2;

// Only the last vector from each operand can be partial. Use p7 for
// complete vectors and keep p2–p5 available for a four-vector check.
fn predicate(rows: usize, cols: usize, id: usize) usize {
    return if (id + 1 == rows) 0 else if (id + 1 == rows + cols) 1 else 7;
}

fn transfer(comptime rows: usize, comptime cols: usize, comptime isload: bool) []const u8 {
    const op = if (isload) "ld1d" else "st1d";
    const mask = if (isload) "/z" else "";
    comptime var s: []const u8 = "mov x10, x2\nmov x13, x4\n";
    inline for (0..cols) |c| {
        s = s ++ "mov w12, #0\n1:\n";
        inline for (0..rows) |r| {
            if (r > 0) s = s ++ fmt("addvl x11, x10, #{d}\n", .{r});
            s = s ++ fmt("{s} {{ za{d}v.d[w12, 0] }}, p{d}{s}, [x{d}]\n", .{ op, r * cols + c, predicate(rows, cols, r), mask, if (r == 0) 10 else 11 });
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
        s = s ++ fmt("ld1d {{ z{d}.d }}, p{d}/z, [x{d}, #{d}, mul vl]\n", .{ z + id, predicate(rows, cols, id), @intFromBool(isb), if (isb) id - rows else id });
    }
    s = s ++ "add x0, x0, x7\nadd x1, x1, x8\n";
    inline for (0..rows) |r| {
        inline for (0..cols) |c| {
            s = s ++ fmt("fmopa za{d}.d, p{d}/m, p{d}/m, z{d}.d, z{d}.d\n", .{ r * cols + c, predicate(rows, cols, r), predicate(rows, cols, rows + c), z + r, z + rows + c });
        }
    }
    if (!guard.exact) return s ++ rangeStep(guard, rows, cols, z);

    inline for (0..rows + cols) |id| {
        const side = @intFromBool(id >= rows);
        if (!guard.checks(side)) continue;
        const op = fmt("z{d}.d", .{z + id});
        const low = fmt("z{d}.d", .{16 + id});
        const high = fmt("z{d}.d", .{22 + id});
        const bits = fmt("z{d}.d", .{28 + @as(usize, side)});
        s = s ++ "lsl " ++ op ++ ", " ++ op ++ ", #1\n";
        s = s ++ "cmpne p6.d, p7/z, " ++ op ++ ", #0\n";
        s = s ++ "umin " ++ low ++ ", p6/m, " ++ low ++ ", " ++ op ++ "\n";
        s = s ++ "umax " ++ high ++ ", p6/m, " ++ high ++ ", " ++ op ++ "\n";
        s = s ++ "orr " ++ bits ++ ", " ++ bits ++ ", " ++ op ++ "\n";
    }
    return s;
}

// SME2 multi-vector ADD requires aligned groups of two or four.
// Each operand bank begins at a multiple of eight (z0 or z8).
fn checkWidth(first: usize, end: usize) usize {
    if (!grouped) return 1;
    if (first % 4 == 0 and first + 4 <= end) return 4;
    if (first % 2 == 0 and first + 2 <= end) return 2;
    return 1;
}

// Loaded tail lanes are zero. Ignore both signs of zero and subtract
// the lower bound modulo 2^63. Only bits 61–62 of the OR matter.
fn rangeStep(comptime guard: Guard, comptime rows: usize, comptime cols: usize, comptime z: usize) []const u8 {
    if (guard.sides == 0) return "";
    comptime var s: []const u8 = "";
    comptime var i: usize = if (guard.checks(0)) 0 else rows;
    const end = if (guard.checks(1)) rows + cols else rows;
    inline while (i < end) {
        const n = checkWidth(i, end);
        inline for (0..n) |j| s = s ++ fmt("fcmne p{d}.d, p7/z, z{d}.d, #0.0\n", .{ 2 + j, z + i + j });
        const block = if (n == 1) fmt("z{d}.d", .{z + i}) else fmt("{{ z{d}.d - z{d}.d }}", .{ z + i, z + i + n - 1 });
        s = s ++ "add " ++ block ++ ", " ++ block ++ ", z6.d\n";
        inline for (0..n) |j| s = s ++ fmt("orr z{d}.d, p{d}/m, z{d}.d, z{d}.d\n", .{ 16 + i + j, 2 + j, 16 + i + j, z + i + j });
        i += n;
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

// Each ZA tile holds eight rows by eight columns. p0 and p1 mask the operand tails.
fn code(comptime guard: Guard, comptime rows: usize, comptime cols: usize, comptime u: usize) []const u8 {
    comptime var s: []const u8 = "mov x15, x6\nldp x7, x8, [x5]\nldp x6, x9, [x5, #16]\nldr x16, [x5, #32]\n";
    s = s ++ fmt("mov x14, #{d}\nwhilelo p0.d, x14, x3\nmov x14, #{d}\nwhilelo p1.d, x14, x4\nptrue p7.d\n", .{ 8 * (rows - 1), 8 * (cols - 1) });
    s = s ++ "zero {za}\ncbnz x16, 3f\n" ++ transfer(rows, cols, true) ++ "3:\n";
    if (guard.exact) {
        s = s ++ gridTransfer(guard, rows, cols, true);
    } else if (guard.sides != 0) {
        s = s ++ fmt("mov x10, #{d}\ndup z6.d, x10\n", .{0xd000_0000_0000_0000});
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
        inline for (1..rows + cols) |id| s = s ++ fmt("orr z16.d, z16.d, z{d}.d\n", .{16 + id});
        s = s ++ "and z16.d, z16.d, #0x6000000000000000\ncmpne p6.d, p7/z, z16.d, #0\ncset x10, ne\nstr x10, [x15]\n";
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
    var session = Session.begin(tile, tile.depth, incoming) orelse return false;
    if (!session.append(tile)) return false;
    return session.finish();
}

/// One proof and one ascending-K prefix across successive packed slabs.
/// The caller owns disjoint workspace and must restart from physical inputs
/// if any append fails. On success, finish commits the proven FP status.
pub const Session = struct {
    proof: check.Proof,
    incoming: u64,
    total: usize,
    processed: usize = 0,
    screen: Screen = .{ .grids = @splat(.{}) },

    // Keep all slab writes directed to the same validated C rectangle.
    m: usize,
    n: usize,
    c: [*]f64,
    ldc: usize,

    pub fn begin(first: Tile, total: usize, incoming: u64) ?Session {
        if (comptime !enabled) return null;
        if (!first.first or total < 128 or total > 1 << 32 or
            first.depth < 8 or first.depth > total or first.m < 8 or first.n < 4 or
            !validStrides(first)) return null;
        if ((streaming.availableWidth() orelse return null) != 8) return null;
        const proof = check.prefixProof(first.a, first.lda, first.b, first.ldb, first.depth, incoming);
        if (proof == .invalid) return null;
        return .{
            .proof = proof,
            .incoming = incoming,
            .total = total,
            .m = first.m,
            .n = first.n,
            .c = first.c,
            .ldc = first.ldc,
        };
    }

    fn validStrides(tile: Tile) bool {
        const max_stride = std.math.maxInt(usize) / @sizeOf(f64);
        return tile.lda <= max_stride and tile.ldb <= max_stride and tile.ldc <= max_stride;
    }

    pub fn append(self: *Session, tile: Tile) bool {
        if (comptime !enabled) return false;
        if (tile.first != (self.processed == 0) or
            tile.m != self.m or tile.n != self.n or tile.c != self.c or tile.ldc != self.ldc or
            tile.depth == 0 or tile.depth > self.total - self.processed or
            !validStrides(tile)) return false;

        const proof = self.proof;
        const prefix = self.processed;
        const rows = 4;
        const cols = 2;
        const unroll = 2;
        const chunk = 2048;

        var saved: SaveWords align(16) = undefined;
        var p: usize = 0;
        while (p < tile.depth) {
            const count = @min(tile.depth - p, chunk);
            const strides: Strides = .{
                .a = tile.lda * 8,
                .b = tile.ldb * 8,
                .c = tile.ldc * 8,
                .k = count,
                .first = @intFromBool(prefix == 0 and p == 0),
            };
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
                    f(tile.a + i + p * tile.lda, tile.b + j + p * tile.ldb, tile.c + i + j * tile.ldc, height, width, &strides, &self.screen, &saved);
                    if (proof == .inexact_set and sides != 0 and self.screen.invalid != 0) return false;
                    i += height;
                }
                j += width;
            }
            p += count;
            if (proof == .need_grid and !check.provesExact(&self.screen.grids, prefix + p)) return false;
        }
        self.processed += tile.depth;
        return true;
    }

    pub fn finish(self: *const Session) bool {
        if (comptime !enabled) return false;
        if (self.processed != self.total) return false;
        if (self.proof == .inexact_set and (self.incoming & check.inexact) == 0)
            check.writeFpsr(self.incoming | check.inexact);
        return true;
    }
};
