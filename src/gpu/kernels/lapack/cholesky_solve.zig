// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Solve L Lᵀ X = B in the supplied precision. The launch tile determines
//! only which lane owns a row. Every column follows the same ordered pair
//! of triangular substitutions, even for a partially filled group.
const warp = @import("../warp.zig");
const groups = @import("matrix_batch.zig");
const math = @import("../arithmetic.zig");
const schedule = @import("../../plan/solve.zig");

inline fn at(ld: u32, row: u32, column: u32) u64 {
    return @as(u64, ld) * column + row;
}

fn Kernel(comptime T: type, comptime tile: schedule.Tile) type {
    const span = tile.rowsPerStep();
    const Registers = [tile.columns]T;
    return struct {
        fn entry(
            l: [*]const T,
            b: [*]const T,
            x: [*]T,
            info: [*]u32,
            factor_info: ?[*]const u32,
            n: u32,
            nrhs: u32,
            ldl: u32,
            ldb: u32,
            ldx: u32,
            l_stride: u64,
            b_stride: u64,
            x_stride: u64,
            count: u32,
        ) callconv(.nvptx_kernel) void {
            const valid = tile.fits(n, nrhs) and math.validExtent(T, n, ldl, l_stride, count) and
                math.validRect(T, n, nrhs, ldb, b_stride, count) and math.validRect(T, n, nrhs, ldx, x_stride, count);
            // count is the first index outside this launch. Missing tail
            // systems participate in the staging barrier without any loads.
            const system = groups.locate(tile.lanes, count, info, valid) orelse
                groups.System{ .index = count, .thread = 0, .lane = 0 };
            const batch = system.index;
            const active = batch < count;
            const upstream = if (active and factor_info != null) factor_info.?[batch] else math.status.success;
            var factor: Factor = undefined;
            var finite = true;
            if (active and upstream == math.status.success) {
                factor = .{ .values = l + batch * l_stride, .ld = ldl, .slot = system.thread / tile.lanes };
                if (staged) finite = factor.prepare(system.lane, n);
            }
            // One uniform barrier publishes all groups' shared entries
            // before any invalid or failed system can leave the warp.
            if (staged) warp.full.sync();
            if (!active) return;
            if (upstream != math.status.success) {
                if (system.lane == 0) info[batch] = upstream;
                return;
            }
            const group = warp.Group.aligned(tile.lanes, system.thread);
            const status = solve(group, system.lane, n, nrhs, factor, finite, b + batch * b_stride, x + batch * x_stride, ldb, ldx);
            group.sync();
            if (system.lane == 0) info[batch] = status;
        }

        // Several RHS columns reuse the lower triangle in both directions.
        // With only one or two columns, direct loads avoid staging overhead.
        const staged = tile.columns >= 4;
        const Triangle = [tile.lanes][tile.lanes + 1]T;
        var factors: [tile.systemsPerBlock()]Triangle align(16) addrspace(.shared) = undefined;

        const Factor = struct {
            values: [*]const T,
            ld: u32,
            slot: u32,

            inline fn prepare(self: Factor, lane: u32, n: u32) bool {
                var finite = true;
                // One lane per row. Pad the column pitch by one so both
                // traversal directions distribute accesses across banks.
                if (lane < n) {
                    for (0..lane) |j| {
                        const value = self.values[at(self.ld, lane, @intCast(j))];
                        finite = finite and math.finite(T, value);
                        factors[self.slot][j][lane] = value;
                    }
                }
                return finite;
            }

            inline fn lower(self: Factor, row: u32, column: u32) T {
                if (staged) return factors[self.slot][column][row];
                return self.values[at(self.ld, row, column)];
            }
        };

        const Direction = enum {
            forward,
            backward,

            inline fn step(comptime self: Direction, comptime i: usize) u32 {
                return if (self == .forward) i else tile.columns - i - 1;
            }
        };

        /// Each lane holds one row per step. The lanes of a column use the
        /// same rounded pivot to update all of its unsolved rows.
        inline fn substitute(
            comptime direction: Direction,
            group: warp.Group,
            lane: u32,
            n: u32,
            factor: Factor,
            diagonal: T,
            values: *Registers,
        ) bool {
            @setFloatMode(.strict);
            const backward = direction == .backward;
            const local = lane % span;
            var finite = true;
            inline for (0..tile.columns) |s| {
                const panel = direction.step(s);
                const start = panel * span;
                const count = @min(span, n -| start);
                for (0..count) |j| {
                    const i = if (backward) count - 1 - @as(u32, @intCast(j)) else @as(u32, @intCast(j));
                    const k = start + i;
                    // Both shuffles are collective. Broadcasting the two
                    // operands lets the whole column follow the same divide
                    // instruction, including when the pivot is subnormal.
                    const numerator = if (span == 1) values[panel] else group.read(T, values[panel], tile.source(lane, i));
                    const pivot = numerator / group.read(T, diagonal, k);
                    if (local == i) values[panel] = pivot;

                    inline for (s..tile.columns) |t| {
                        const p = direction.step(t);
                        const row = tile.row(lane, p);
                        const update = if (backward) row < k else row > k and row < n;
                        if (update) {
                            const a = if (backward) factor.lower(k, row) else factor.lower(row, k);
                            if (!staged and !backward) finite = finite and math.finite(T, a);
                            values[p] = @mulAdd(T, -pivot, a, values[p]);
                        }
                    }
                }
            }
            return finite;
        }

        inline fn solve(
            group: warp.Group,
            lane: u32,
            n: u32,
            nrhs: u32,
            factor: Factor,
            ready: bool,
            b: [*]const T,
            x: [*]T,
            ldb: u32,
            ldx: u32,
        ) u32 {
            @setFloatMode(.strict);
            const column = tile.column(lane);
            const diagonal = if (lane < n) factor.values[at(factor.ld, lane, lane)] else 1;
            const bad = group.ballot(!(diagonal > 0));
            const divisor = if (diagonal > 0) diagonal else 1;
            var finite = math.finite(T, diagonal);
            var values: Registers = undefined;
            inline for (0..tile.columns) |p| {
                const row = tile.row(lane, p);
                values[p] = if (row < n and column < nrhs) b[at(ldb, row, column)] else 0;
                finite = finite and math.finite(T, values[p]);
            }

            // All named lanes participate even on invalid input. Check the
            // complete input before reporting the first bad diagonal.
            const entries = substitute(.forward, group, lane, n, factor, divisor, &values);
            if (group.any(!finite or !ready or !entries)) return math.status.nonfinite;
            if (bad != 0) return @as(u32, @ctz(bad)) + 1;
            _ = substitute(.backward, group, lane, n, factor, divisor, &values);

            // No system publishes a partial column or a partial solution.
            var valid = true;
            inline for (values) |value| valid = valid and math.finite(T, value);
            if (group.any(!valid)) return math.status.arithmetic;
            inline for (0..tile.columns) |p| {
                const row = tile.row(lane, p);
                if (row < n and column < nrhs) x[at(ldx, row, column)] = values[p];
            }
            return math.status.success;
        }
    };
}

comptime {
    if (@import("builtin").target.cpu.arch == .nvptx64) {
        for (.{ f32, f64 }) |T| {
            for (schedule.tiles) |tile| {
                @export(&Kernel(T, tile).entry, .{ .name = tile.name(T) });
            }
        }
    }
}
