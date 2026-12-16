// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! NT Gram products with explicit split-K. Plane s owns the four-term
//! groups s, s+parts, ... . A pair of warps along each output axis
//! consumes shared panels. No transposes or global atomics.
const nvvm = @import("../nvvm.zig");
const Split = @import("../../plan/gemm_split.zig");
const fragment = 8;
const mma_depth = 4;
const warp_size = 32;
const threads = Split.threads;
const stages = 3;

const Matrix = struct {
    data: [*]const f64,
    rows: usize,
    ld: u32,

    inline fn canPair(self: Matrix, comptime side: u32) bool {
        // A 16-byte transfer must fit even at the last allocated column.
        // Padding between columns says nothing about the final allocation.
        return @min(self.rows, side) % 2 == 0 and self.ld % 2 == 0 and @intFromPtr(self.data) % 16 == 0;
    }
};

fn Kernel(comptime width: Split.Width) type {
    const shape = width.tile();
    const rows = shape.rows;
    const cols = shape.columns;
    const depth = shape.depth;
    const row_fragments = (rows / 2) / fragment;
    const col_fragments = (cols / 2) / fragment;
    const panel_groups = depth / mma_depth;
    const Sums = [col_fragments][row_fragments]nvvm.Pair;

    comptime {
        shape.checkMmaCoverage(row_fragments * fragment, col_fragments * fragment);
        if (depth % mma_depth != 0 or depth * rows % (threads * 2) != 0 or depth * cols % (threads * 2) != 0)
            @compileError("each warp needs complete MMA fragments and coalesced pairs");
        if (stages * depth * (rows + cols) * @sizeOf(f64) >= 48 * 1024)
            @compileError("panels exceed the static shared memory budget");
    }

    return struct {
        var left: [stages][depth * rows]f64 align(16) addrspace(.shared) = undefined;
        var right: [stages][depth * cols]f64 align(16) addrspace(.shared) = undefined;

        const Lane = struct {
            row: u32,
            b_col: u32,
            c_col: u32,
            p: u32,
        };

        inline fn laneAt(thread: u32) Lane {
            const warp = thread / warp_size;
            const group = thread % warp_size / mma_depth;
            const p = thread % mma_depth;
            const col = (warp / 2) * (cols / 2);
            return .{
                .row = (warp % 2) * (rows / 2) + group,
                .b_col = col + group,
                .c_col = col + 2 * p,
                .p = p,
            };
        }

        // XOR four-row groups to separate the four K lanes in shared
        // memory without breaking 16-byte pairs or crossing a tile edge.
        inline fn at(comptime side: u32, p: u32, row: u32) u32 {
            return p * side + (row ^ ((p % mma_depth) * 4));
        }

        // Advance the origin once for the entire panel. Relative K
        // offsets remain small even when the matrix spans many GiB.
        inline fn copyOperand(
            comptime side: u32,
            shared: *addrspace(.shared) [depth * side]f64,
            matrix: Matrix,
            first: usize,
            step: usize,
            remaining: usize,
            thread: u32,
        ) void {
            const base = matrix.data + first * matrix.ld;
            // Each operand independently uses pairs or single elements.
            // Inactive lanes zero-fill from a valid aligned address.
            inline for (.{ 2, 1 }) |lanes| {
                if (lanes == 1 or matrix.canPair(side)) {
                    inline for (0..depth * side / (threads * lanes)) |stripe| {
                        const slot = lanes * (@as(u32, @intCast(stripe * threads)) + thread);
                        const p = slot / side;
                        const row = slot % side;
                        const offset = (p / mma_depth) * step + p % mma_depth;
                        const active = row < matrix.rows and offset < remaining;
                        const index = if (active) offset * matrix.ld + row else 0;
                        const src: *addrspace(.global) const f64 = @addrSpaceCast(&base[index]);
                        const dst = &shared[at(side, p, row)];
                        if (lanes == 2) {
                            nvvm.@"llvm.nvvm.cp.async.cg.shared.global.16.s"(dst, src, if (active) 16 else 0);
                        } else {
                            nvvm.@"llvm.nvvm.cp.async.ca.shared.global.8.s"(dst, src, if (active) 8 else 0);
                        }
                    }
                    return;
                }
            }
        }

        const Tile = struct {
            a: Matrix,
            b: Matrix,
            first: usize,
            step: usize,
            k: usize,
            thread: u32,

            inline fn copy(self: Tile, stage: u32, panel: usize) void {
                const first = self.first + panel * panel_groups * self.step;
                const remaining = self.k - first;
                copyOperand(rows, &left[stage], self.a, first, self.step, remaining, self.thread);
                copyOperand(cols, &right[stage], self.b, first, self.step, remaining, self.thread);
                nvvm.@"llvm.nvvm.cp.async.commit.group"();
            }
        };

        const FragmentAddress = struct {
            a: [row_fragments]u32,
            b: [col_fragments]u32,

            fn forLane(lane: Lane) FragmentAddress {
                var out: FragmentAddress = undefined;
                inline for (0..row_fragments) |i| out.a[i] = at(rows, lane.p, lane.row + @as(u32, @intCast(i * fragment)));
                inline for (0..col_fragments) |j| out.b[j] = at(cols, lane.p, lane.b_col + @as(u32, @intCast(j * fragment)));
                return out;
            }

            inline fn update(self: FragmentAddress, sums: *Sums, stage: u32, count: usize) void {
                inline for (0..panel_groups) |group| {
                    if (group < count) {
                        var a: [row_fragments]f64 = undefined;
                        var b: [col_fragments]f64 = undefined;
                        inline for (0..row_fragments) |i| a[i] = left[stage][self.a[i] + group * mma_depth * rows];
                        inline for (0..col_fragments) |j| b[j] = right[stage][self.b[j] + group * mma_depth * cols];
                        inline for (b, 0..) |bv, j| {
                            inline for (a, 0..) |av, i| {
                                const old = sums[j][i];
                                sums[j][i] = nvvm.@"llvm.nvvm.mma.m8n8k4.row.col.f64"(av, bv, old.x, old.y);
                            }
                        }
                    }
                }
            }
        };

        inline fn nextSlot(stage: u32) u32 {
            return if (stage + 1 == stages) 0 else stage + 1;
        }

        inline fn compute(tile: Tile, groups: usize, lane: Lane, sums: *Sums) void {
            const panels = (groups + panel_groups - 1) / panel_groups;
            const address = FragmentAddress.forLane(lane);
            var load: usize = 0;
            var spare: u32 = 0;
            while (load < @min(panels, stages - 1)) : (load += 1) {
                tile.copy(spare, load);
                spare = nextSlot(spare);
            }

            var done: usize = 0;
            var stage: u32 = 0;
            while (load < panels) {
                nvvm.@"llvm.nvvm.cp.async.wait.group"(stages - 2);
                // This barrier publishes the current tile and protects the
                // previous reads before that slot can become the spare.
                nvvm.@"llvm.nvvm.barrier0"();
                tile.copy(spare, load);
                address.update(sums, stage, panel_groups);
                load += 1;
                done += 1;
                spare = nextSlot(spare);
                stage = nextSlot(stage);
            }
            nvvm.@"llvm.nvvm.cp.async.wait.group"(0);
            nvvm.@"llvm.nvvm.barrier0"();
            while (done < panels) : (done += 1) {
                address.update(sums, stage, @min(panel_groups, groups - done * panel_groups));
                stage = nextSlot(stage);
            }
        }

        fn entry(
            a: [*]const f64,
            b: [*]const f64,
            tmp: [*]f64,
            m: u32,
            n: u32,
            k: u32,
            lda: u32,
            ldb: u32,
            parts: u32,
        ) callconv(.nvptx_kernel) void {
            @setEvalBranchQuota(100000);
            @setFloatMode(.strict);
            const thread = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const row0 = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"() * rows;
            const col0 = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"() * cols;
            const split: usize = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.z"();
            const lane = laneAt(thread);
            var sums: Sums = @splat(@splat(.{ .x = 0, .y = 0 }));
            const tile: Tile = .{
                .a = .{ .data = a + row0, .rows = m - row0, .ld = lda },
                .b = .{ .data = b + col0, .rows = n - col0, .ld = ldb },
                .first = split * mma_depth,
                .step = @as(usize, parts) * mma_depth,
                .k = k,
                .thread = thread,
            };
            // The shared plan guarantees at least one live group per plane.
            const count = 1 + ((k - 1) / mma_depth - split) / parts;
            compute(tile, count, lane, &sums);

            inline for (0..col_fragments) |j| {
                inline for (0..row_fragments) |i| {
                    const row = row0 + lane.row + i * fragment;
                    const col = col0 + lane.c_col + j * fragment;
                    if (row < m and col < n) {
                        const index = (split * n + col) * m + row;
                        tmp[index] = sums[j][i].x;
                        if (col + 1 < n) tmp[index + m] = sums[j][i].y;
                    }
                }
            }
        }
    };
}

const outputs = Split.outputs;
const merge_groups = Split.merge_threads / outputs;
var totals: [Split.merge_threads]f64 align(16) addrspace(.shared) = undefined;

fn zynum_nt_merge_f64(tmp: [*]const f64, c: [*]f64, m: u32, n: u32, ldc: u32, parts: u32, alpha: f64, beta: f64) callconv(.nvptx_kernel) void {
    @setFloatMode(.strict);
    const tid: u32 = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const first = @as(u32, nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"()) * outputs;
    const element = first + tid % outputs;
    const area = m * n;
    const part = tid / outputs;
    var sum: f64 = 0;
    if (element < area) {
        // Skip the upper half uniformly when the plan uses fewer planes.
        // Each lane still adds its terms in increasing plane order.
        const half = @divExact(Split.max_parts, 2);
        inline for (0..2) |block| {
            if (block == 0 or parts > half) {
                inline for (0..@divExact(half, merge_groups)) |q| {
                    const at = part + block * half + q * merge_groups;
                    if (at < parts) sum += tmp[element + at * area];
                }
            }
        }
    }
    totals[tid] = sum;
    nvvm.@"llvm.nvvm.barrier0"();
    if (tid >= outputs or element >= area) return;
    inline for (1..merge_groups) |g| sum += totals[tid + g * outputs];
    const index = if (ldc == m) element else @as(usize, element / m) * ldc + element % m;
    const dst = &c[index];
    dst.* = if (beta == 0) (if (alpha == 1) sum else @mulAdd(f64, alpha, sum, 0)) else @mulAdd(f64, alpha, sum, if (beta == 1) dst.* else beta * dst.*);
}

comptime {
    if (Split.merge_threads % outputs != 0)
        @compileError("the reduction must cover complete output groups");
    if (@import("builtin").target.cpu.arch == .nvptx64) {
        for (@import("std").enums.values(Split.Width)) |width| {
            @export(&Kernel(width).entry, .{ .name = width.name() });
        }
        @export(&zynum_nt_merge_f64, .{ .name = Split.merge });
    }
}
