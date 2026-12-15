// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Batched lower Cholesky. A lane owns a row and the group commits a
//! complete factor or a status. Each entry receives its FMAs in pivot order.
const groups = @import("matrix_batch.zig");
const warp = @import("../warp.zig");
const math = @import("../arithmetic.zig");

const name = @import("../../plan/batch.zig").factorName;

fn Kernel(comptime T: type, comptime lanes: u32) type {
    return struct {
        // Through order 16 each lane holds a whole row. A 32-entry row
        // would increase register pressure and duplicate the pivot code.
        const blocked = lanes == warp.width;
        const width = if (blocked) 8 else lanes;
        const Row = [width]T;
        const Triangle = [if (T == f32) lanes * lanes else lanes * (lanes + 1) / 2]T;
        var triangles: [groups.systemsPerBlock(lanes)]Triangle addrspace(.shared) = undefined;

        const Matrix = struct {
            group: warp.Group,
            lane: u32,
            n: u32,
            input: [*]const T,
            output: [*]T,
            lda: u32,
            ldl: u32,

            inline fn load(self: Matrix, column: u32) T {
                return self.input[@as(u64, self.lda) * column + self.lane];
            }

            inline fn store(self: Matrix, column: u32, value: T) void {
                self.output[@as(u64, self.ldl) * column + self.lane] = value;
            }
        };

        const Scan = struct {
            finite: bool = true,
            diagonal: bool = true,
            pivot: T = 1,

            inline fn observe(self: *Scan, value: T, on_diagonal: bool) void {
                self.finite = self.finite and math.finite(T, value);
                if (on_diagonal) {
                    self.pivot = value;
                } else {
                    self.diagonal = self.diagonal and math.sameBits(T, value, 0);
                }
            }

            /// Check the entire lower triangle before choosing the first
            /// failing diagonal. A stored -0 takes the ordinary FMA path.
            inline fn finish(self: Scan, a: Matrix) ?u32 {
                @setFloatMode(.strict);
                if (a.group.any(!self.finite)) return math.status.nonfinite;
                if (a.group.any(!self.diagonal)) return null;
                const failed = a.group.ballot(self.pivot <= 0);
                if (failed != 0) return @as(u32, @ctz(failed)) + 1;
                if (!blocked) {
                    inline for (0..lanes) |j| {
                        if (a.lane >= j and a.lane < a.n) a.store(j, if (a.lane == j) @sqrt(self.pivot) else 0);
                    }
                } else if (a.lane < a.n) {
                    for (0..a.lane) |j| a.store(@intCast(j), 0);
                    a.store(a.lane, @sqrt(self.pivot));
                }
                return math.status.success;
            }
        };

        /// A full f32 tile and a packed f64 triangle each take about
        /// 4 KiB. In the latter, column j omits j upper entries. Both
        /// layouts keep adjacent lanes on adjacent active rows.
        inline fn at(i: u32, j: u32) u32 {
            return if (T == f32) j * lanes + i else j * lanes + i - j * (j + 1) / 2;
        }

        /// Apply preceding columns in increasing order. Each shared load
        /// feeds all panel columns and every named lane takes part.
        inline fn startPanel(a: Matrix, work: *addrspace(.shared) Triangle, first: u32) Row {
            @setFloatMode(.strict);
            var row: Row = undefined;
            inline for (0..width) |p| {
                const column = first + @as(u32, p);
                row[p] = if (a.lane >= column and a.lane < a.n) work[at(a.lane, column)] else 0;
            }
            var j: u32 = 0;
            while (j < first) : (j += 1) {
                const left = if (a.lane >= first and a.lane < a.n) work[at(a.lane, j)] else 0;
                inline for (0..width) |p| {
                    const right = a.group.read(T, left, first + @as(u32, p));
                    row[p] = @mulAdd(T, -left, right, row[p]);
                }
            }
            return row;
        }

        inline fn factor(a: Matrix, slot: u32, info: *u32) void {
            @setFloatMode(.strict);
            const work = if (blocked) &triangles[slot] else {};
            var row: Row = @splat(0);
            var scan: Scan = .{};
            if (blocked) {
                if (a.lane < a.n) {
                    for (0..a.lane + 1) |j| {
                        const value = a.load(@intCast(j));
                        work[at(a.lane, @intCast(j))] = value;
                        scan.observe(value, a.lane == j);
                    }
                }
            } else {
                inline for (0..width) |j| {
                    if (a.lane >= j and a.lane < a.n) {
                        row[j] = a.load(j);
                        scan.observe(row[j], a.lane == j);
                    }
                }
            }
            if (scan.finish(a)) |status| {
                if (status == math.status.success) a.group.sync();
                if (a.lane == 0) info.* = status;
                return;
            }

            var first: u32 = 0;
            while (first < a.n) : (first += width) {
                if (blocked) {
                    // Consume only complete preceding panels.
                    a.group.sync();
                    row = startPanel(a, work, first);
                }
                // Work rightward inside a register panel. Only the diagonal
                // lane supplies the pivot and only lower entries are kept.
                inline for (0..width) |p| {
                    const k = first + @as(u32, p);
                    if (k < a.n) {
                        const d = a.group.read(T, row[p], k);
                        if (!math.finite(T, d) or d <= 0) {
                            if (a.lane == 0) info.* = if (math.finite(T, d)) k + 1 else math.status.arithmetic;
                            return;
                        }
                        const root = @sqrt(d);
                        const value = if (a.lane == k) root else row[p] * (1 / root);
                        if (a.group.any(a.lane > k and a.lane < a.n and !math.finite(T, value))) {
                            if (a.lane == 0) info.* = math.status.arithmetic;
                            return;
                        }
                        if (blocked) {
                            if (a.lane >= k and a.lane < a.n) work[at(a.lane, k)] = value;
                        } else {
                            row[p] = value;
                        }
                        inline for (p + 1..width) |j| {
                            const coefficient = a.group.read(T, value, first + @as(u32, j));
                            row[j] = @mulAdd(T, -value, coefficient, row[j]);
                        }
                    }
                }
                if (!blocked) break;
            }

            if (blocked) {
                if (a.lane < a.n) {
                    for (0..a.lane + 1) |j| a.store(@intCast(j), work[at(a.lane, @intCast(j))]);
                }
            } else {
                inline for (0..width) |j| {
                    if (a.lane >= j and a.lane < a.n) a.store(j, row[j]);
                }
            }
            a.group.sync();
            if (a.lane == 0) info.* = math.status.success;
        }

        fn entry(input: [*]const T, output: [*]T, info: [*]u32, n: u32, lda: u32, ldl: u32, a_stride: u64, l_stride: u64, count: u32) callconv(.nvptx_kernel) void {
            @setEvalBranchQuota(8000);
            const valid = n <= lanes and math.validExtent(T, n, lda, a_stride, count) and math.validExtent(T, n, ldl, l_stride, count);
            const system = groups.locate(lanes, count, info, valid) orelse return;
            const a = Matrix{
                .group = warp.Group.aligned(lanes, system.thread),
                .lane = system.lane,
                .n = n,
                .input = input + system.index * a_stride,
                .output = output + system.index * l_stride,
                .lda = lda,
                .ldl = ldl,
            };
            factor(a, system.thread / lanes, &info[system.index]);
        }
    };
}

comptime {
    if (@import("builtin").target.cpu.arch == .nvptx64) {
        for (.{ f32, f64 }) |T| {
            for (groups.order_groups) |lanes| {
                @export(&Kernel(T, lanes).entry, .{ .name = name(T, lanes) });
            }
        }
    }
}

test "each lower entry has a unique contiguous slot in a packed panel" {
    const t = @import("std").testing;
    const Wide = Kernel(f64, warp.width);
    const Square = Kernel(f32, warp.width);
    var next: u32 = 0;
    for (0..warp.width) |column| {
        for (column..warp.width) |row| {
            try t.expectEqual(next, Wide.at(@intCast(row), @intCast(column)));
            try t.expectEqual(column * warp.width + row, Square.at(@intCast(row), @intCast(column)));
            next += 1;
        }
    }
    try t.expectEqual(@sizeOf(Wide.Triangle), next * @sizeOf(f64));
    try t.expectEqual(@sizeOf(Square.Triangle), warp.width * warp.width * @sizeOf(f32));
}

test "the largest factorization group covers the public order limit" {
    const t = @import("std").testing;
    var previous: u32 = 0;
    for (groups.order_groups) |lanes| {
        try t.expect(lanes > previous and lanes <= warp.width and @popCount(lanes) == 1);
        previous = lanes;
    }
    try t.expectEqual(math.max_order, previous);
}
