// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Real CSR SpMV and column-major SpMM. The CUDA host checks allocation
//! extents, row offsets, ordinal geometry, lifetimes and launch parameters.

const nvvm = @import("../nvvm.zig");
const warp_ops = @import("../warp.zig");
const std = @import("std");

const policy = @import("../../plan/csr.zig");
const block_threads = policy.threads;

inline fn storeProduct(comptime T: type, y: *allowzero T, alpha: T, sum: T, beta: T) void {
    @setFloatMode(.strict);
    const product = alpha * sum;
    if (beta == 0) {
        y.* = @as(T, 0) + product;
    } else if (beta == 1) {
        y.* += product;
    } else {
        y.* = @mulAdd(T, beta, y.*, product);
    }
}

fn Module(comptime T: type, comptime lanes: u32, comptime tile: u32, comptime specialized: bool) type {
    return struct {
        fn entry(row_offsets_address: u64, columns_address: u64, values_address: u64, x_address: u64, y_address: u64, rows: u32, rhs: u32, ldx: u32, ldy: u32, alpha: T, beta: T) callconv(.nvptx_kernel) void {
            const thread = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            const rhs_block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"();
            const lane = thread & (lanes - 1);
            const row = @as(u64, block) * (block_threads / lanes) + thread / lanes;
            const first_rhs = @as(u64, rhs_block) * tile;
            if (first_rhs >= rhs) return; // All lanes in the CTA agree.
            if (!specialized) {
                return runTile(tile, false, row_offsets_address, columns_address, values_address, x_address, y_address, rows, rhs, ldx, ldy, alpha, beta, lane, row, first_rhs);
            }
            const remaining = rhs - first_rhs;
            if (remaining >= tile) {
                runTile(tile, true, row_offsets_address, columns_address, values_address, x_address, y_address, rows, rhs, ldx, ldy, alpha, beta, lane, row, first_rhs);
            } else if (remaining == 1) {
                runTile(1, true, row_offsets_address, columns_address, values_address, x_address, y_address, rows, rhs, ldx, ldy, alpha, beta, lane, row, first_rhs);
            } else if (remaining == tile - 1) {
                runTile(tile - 1, true, row_offsets_address, columns_address, values_address, x_address, y_address, rows, rhs, ldx, ldy, alpha, beta, lane, row, first_rhs);
            } else {
                runTile(tile, false, row_offsets_address, columns_address, values_address, x_address, y_address, rows, rhs, ldx, ldy, alpha, beta, lane, row, first_rhs);
            }
        }

        inline fn runTile(comptime width: u32, comptime full: bool, row_offsets_address: u64, columns_address: u64, values_address: u64, x_address: u64, y_address: u64, rows: u32, rhs: u32, ldx: u32, ldy: u32, alpha: T, beta: T, lane: u32, row: u64, first_rhs: u64) void {
            @setFloatMode(.strict);
            const valid = row < rows;
            if ((lanes == 1 or lanes == 32) and !valid) return; // Whole logical warp or no shuffle.

            if (alpha == 0) {
                // No sparse metadata, values or X access, even for a
                // partially occupied final warp. The update is independent.
                if (!valid or lane != 0 or beta == 1) return;
                const y: [*]allowzero T = @ptrFromInt(y_address);
                inline for (0..width) |i| {
                    if (full or first_rhs + i < rhs) {
                        const at = (first_rhs + i) * ldy + row;
                        if (beta == 0) y[at] = 0 else y[at] *= beta;
                    }
                }
                return;
            }

            var sums: [width]T = @splat(0);
            if (valid) {
                const row_offsets: [*]allowzero const u32 = @ptrFromInt(row_offsets_address);
                const columns: [*]allowzero const u32 = @ptrFromInt(columns_address);
                const values: [*]allowzero const T = @ptrFromInt(values_address);
                const x: [*]allowzero const T = @ptrFromInt(x_address);
                // Widen before adding a lane or walking the row; the last
                // valid u32 offset may be close to the arithmetic limit.
                var entry_index = @as(u64, row_offsets[row]) + lane;
                const end: u64 = row_offsets[row + 1];
                if (full) {
                    while (entry_index < end) : (entry_index += lanes) {
                        const column = columns[entry_index];
                        const value = values[entry_index];
                        inline for (0..width) |i| {
                            sums[i] = @mulAdd(T, value, x[(first_rhs + i) * ldx + column], sums[i]);
                        }
                    }
                } else {
                    while (entry_index < end) : (entry_index += lanes) {
                        const column = columns[entry_index];
                        const value = values[entry_index];
                        inline for (0..width) |i| {
                            if (first_rhs + i < rhs) {
                                sums[i] = @mulAdd(T, value, x[(first_rhs + i) * ldx + column], sums[i]);
                            }
                        }
                    }
                }
            }
            // For subwarps, invalid tail rows contribute zeros and all CUDA
            // lanes reach each shuffle before any lane exits.
            if (lanes > 1) {
                inline for (0..@ctz(lanes)) |i| {
                    const distance = lanes >> @as(u5, @intCast(i + 1));
                    // All physical lanes participate. XOR distances below
                    // the aligned row-group width keep partners in that row.
                    inline for (0..width) |column| sums[column] += warp_ops.readXor(T, sums[column], distance);
                }
            }

            if (valid and lane == 0) {
                const y: [*]allowzero T = @ptrFromInt(y_address);
                inline for (0..width) |i| {
                    if (full or first_rhs + i < rhs)
                        storeProduct(T, &y[(first_rhs + i) * ldy + row], alpha, sums[i], beta);
                }
            }
        }
    };
}

comptime {
    @setEvalBranchQuota(10_000);
    for (.{ f32, f64 }) |T| for (std.enums.values(policy.Variant)) |v| {
        const module = Module(T, v.lanes(), v.tile(), v.specializedTail());
        @export(&module.entry, .{ .name = v.name(T) });
    };
}

inline fn panelInput(comptime kind: policy.PanelKernel, x: [*]const f64, column: u32, width: u32, lane: u64) f64 {
    if (kind != .product and kind != .scaled) return x[@as(u64, column) * width + lane];
    // For the single-row product kernels, expose the uniform byte stride
    // to NVPTX so each gather can use a wide multiply-add. Both launch
    // paths bound width to 32. The offset stays 64-bit and f64-aligned.
    const byte_width = width * @sizeOf(f64);
    const bytes: [*]const u8 = @ptrCast(x);
    const input: *const f64 = @ptrCast(@alignCast(bytes + @as(u64, column) * byte_width + lane * @sizeOf(f64)));
    return input.*;
}

/// Keep the nonzero order, including repeated columns. Each accumulator
/// uses an independent FMA chain. Narrow shared-index products split rows
/// across threads, while aligned scatter can pair adjacent columns.
fn Panel(comptime kind: policy.PanelKernel) type {
    const group = kind.group();
    const op = kind.operation();
    const depth = if (group == 8) 2 else 8;
    return struct {
        fn product(offsets: [*]const u32, indices: [*]const u32, values: [*]const f64, x: [*]const f64, y: [*]f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            run(offsets, indices, values, x, y, null, null, rows, width);
        }

        fn withAux(offsets: [*]const u32, indices: [*]const u32, values: [*]const f64, x: [*]const f64, y: [*]f64, aux: [*]const f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            run(offsets, indices, values, x, y, aux, null, rows, width);
        }

        fn recurrence(offsets: [*]const u32, indices: [*]const u32, values: [*]const f64, x: [*]const f64, y: [*]f64, bias: [*]const f64, previous: [*]const f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            run(offsets, indices, values, x, y, bias, previous, rows, width);
        }

        const Pair = @Vector(2, f64);

        inline fn loadPair(source: [*]const f64, offset: u64) Pair {
            const pair: *const Pair = @ptrCast(@alignCast(source + offset));
            return pair.*;
        }

        const shared_tile = 32;
        var shared_input: [shared_tile][16]Pair align(16) addrspace(.shared) = undefined;
        var shared_weight: [8][shared_tile]f64 align(16) addrspace(.shared) = undefined;

        // One CTA owns all eight rows of a shared-index W32 group.
        // Each half-warp owns one row, two consecutive columns per lane.
        // The entire block loads each input and each coefficient once per
        // tile. Synchronize before use and before the next tile overwrites it.
        inline fn gatherShared32(offsets: [*]const u32, indices: [*]const u32, values: [*]const f64, x: [*]const f64, y: [*]f64, aux: ?[*]const f64, tid: u32, group_id: u32) void {
            @setFloatMode(.strict);
            const tile = shared_tile;
            const row = tid / 16;
            const lane = tid % 16;
            const first = offsets[group_id];
            const count = offsets[group_id + 1] - first;
            const base_weights = values + @as(u64, first) * 8;
            var sums: Pair = @splat(0);
            var k: u32 = 0;
            while (k < count) {
                const remaining = @min(tile, count - k);
                // Cooperative input-pair loads cover every term once.
                inline for (0..tile / 8) |step| {
                    const term = row + 8 * step;
                    if (term < remaining) {
                        const column = indices[first + k + term];
                        shared_input[term][lane] = loadPair(x, @as(u64, column) * 32 + 2 * lane);
                    }
                }
                // Coalesced coefficients, with one owner for each term.
                inline for (0..tile / 16) |step| {
                    const term = lane + 16 * step;
                    if (term < remaining)
                        shared_weight[row][term] = base_weights[@as(u64, row) * count + k + term];
                }
                nvvm.@"llvm.nvvm.barrier0"();
                if (remaining == tile) {
                    inline for (0..tile) |term| {
                        const input = shared_input[term][lane];
                        const weight = shared_weight[row][term];
                        inline for (0..2) |j| sums[j] = @mulAdd(f64, weight, input[j], sums[j]);
                    }
                } else {
                    for (0..remaining) |term| {
                        const input = shared_input[term][lane];
                        const weight = shared_weight[row][term];
                        inline for (0..2) |j| sums[j] = @mulAdd(f64, weight, input[j], sums[j]);
                    }
                }
                nvvm.@"llvm.nvvm.barrier0"();
                k += remaining;
            }
            const output_row = @as(u64, group_id) * 8 + row;
            if (comptime op == .scaled) {
                const factor = aux.?[output_row];
                inline for (0..2) |j| sums[j] = (0.0 + sums[j]) * factor;
            }
            const output: *Pair = @ptrCast(@alignCast(y + output_row * 32 + 2 * lane));
            output.* = sums;
        }

        // One index describes eight consecutive columns. Width one pairs
        // input columns, wider panels pair RHS. The FMA order on each RHS
        // is always that of the original eight scalar entries.
        inline fn scatterBlocks(comptime width: u32, offsets: [*]const u32, indices: [*]const u32, values: [*]const f64, x: [*]const f64, y: [*]f64, bias: [*]const f64, previous: ?[*]const f64, rows: u32, thread: u64) void {
            @setFloatMode(.strict);
            const paired = width > 1;
            const at = if (paired) thread * 2 else thread;
            if (at >= @as(u64, rows) * width) return;
            const row = at / width;
            const lane = at % width;
            var sum = if (paired) loadPair(bias, at) else bias[at];
            var block = offsets[row];
            const end = offsets[row + 1];
            while (block < end) : (block += 1) {
                const first = @as(u64, block) * 8;
                const base = @as(u64, indices[block]) * 8 * width + lane;
                var weights: [4]Pair = undefined;
                inline for (0..4) |j| weights[j] = loadPair(values, first + 2 * j);
                if (paired) {
                    var inputs: [8]Pair = undefined;
                    inline for (0..8) |j| inputs[j] = loadPair(x, base + j * width);
                    inline for (0..8) |j| {
                        inline for (0..2) |r| sum[r] = @mulAdd(f64, weights[j / 2][j % 2], inputs[j][r], sum[r]);
                    }
                } else {
                    var inputs: [4]Pair = undefined;
                    inline for (0..4) |j| inputs[j] = loadPair(x, base + 2 * j);
                    inline for (0..8) |j| sum = @mulAdd(f64, weights[j / 2][j % 2], inputs[j / 2][j % 2], sum);
                }
            }
            if (paired) {
                if (comptime op == .chebyshev) {
                    const prev = loadPair(previous.?, at);
                    inline for (0..2) |r| sum[r] = 2.0 * sum[r] - prev[r];
                }
                const output: *Pair = @ptrCast(@alignCast(y + at));
                output.* = sum;
            } else {
                y[at] = if (comptime op == .chebyshev) 2.0 * sum - previous.?[at] else sum;
            }
        }

        // For aligned widths 8, 16 and 32, each thread owns two adjacent
        // columns. The original launch geometry is deliberately retained;
        // the excess threads return before accessing the operator.
        inline fn scatterPairs(comptime width: u32, offsets: [*]const u32, indices: [*]const u32, values: [*]const f64, x: [*]const f64, y: [*]f64, bias: [*]const f64, previous: ?[*]const f64, rows: u32, thread: u64) void {
            @setFloatMode(.strict);
            const at = 2 * thread;
            if (at >= @as(u64, rows) * width) return;
            const row: u32 = @intCast(at / width);
            const lane = at % width;
            const first: u64 = offsets[row];
            const end: u64 = offsets[row + 1];
            var sums = loadPair(bias, at);
            var k = first;
            const lookahead = 4;
            while (k + lookahead <= end) : (k += lookahead) {
                var inputs: [lookahead]Pair = undefined;
                inline for (0..lookahead) |d| inputs[d] = loadPair(x, @as(u64, indices[k + d]) * width + lane);
                inline for (0..lookahead) |d| {
                    const weight = values[k + d];
                    inline for (0..2) |j| sums[j] = @mulAdd(f64, weight, inputs[d][j], sums[j]);
                }
            }
            while (k < end) : (k += 1) {
                const input = loadPair(x, @as(u64, indices[k]) * width + lane);
                const weight = values[k];
                inline for (0..2) |j| sums[j] = @mulAdd(f64, weight, input[j], sums[j]);
            }
            if (comptime op == .chebyshev) {
                const prev = loadPair(previous.?, at);
                inline for (0..2) |j| sums[j] = 2.0 * sums[j] - prev[j];
            }
            const output: *Pair = @ptrCast(@alignCast(y + at));
            output.* = sums;
        }

        // An expanded grid assigns each thread one output row and RHS.
        // Keep the shared CSR offsets/indices and the existing packed weights.
        // This spends more input loads to expose eight independent rows,
        // which is useful when the probe count is too small to fill the GPU.
        inline fn narrowRow(comptime width: u32, offsets: [*]const u32, indices: [*]const u32, values: [*]const f64, x: [*]const f64, y: [*]f64, aux: ?[*]const f64, rows: u32, at: u64) void {
            @setFloatMode(.strict);
            if (at >= @as(u64, rows) * width) return;
            const row: u32 = @intCast(at / width);
            const lane = at % width;
            const shared_row = row / group;
            const row_in_group = row % group;
            const first = offsets[shared_row];
            const count = offsets[shared_row + 1] - first;
            const cols = indices + first;
            const weights = values + @as(u64, first) * group + @as(u64, row_in_group) * count;
            var sum: f64 = 0;
            var k: u32 = 0;
            // The ABI permits 8-byte alignment. Peel exactly one term if
            // this row starts on the second half of a 16-byte transaction.
            if (count != 0 and @intFromPtr(weights) % @alignOf(Pair) != 0) {
                sum = @mulAdd(f64, weights[0], x[@as(u64, cols[0]) * width + lane], sum);
                k = 1;
            }
            const lookahead = 8;
            const full = k + ((count - k) & ~@as(u32, lookahead - 1));
            while (k < full) : (k += lookahead) {
                var weight_batch: [lookahead / 2]Pair = undefined;
                var inputs: [lookahead]f64 = undefined;
                inline for (0..lookahead / 2) |d| weight_batch[d] = loadPair(weights, @as(u64, k) + 2 * d);
                inline for (0..lookahead) |d| inputs[d] = x[@as(u64, cols[k + d]) * width + lane];
                inline for (0..lookahead) |d| sum = @mulAdd(f64, weight_batch[d / 2][d % 2], inputs[d], sum);
            }
            while (k < count) : (k += 1)
                sum = @mulAdd(f64, weights[k], x[@as(u64, cols[k]) * width + lane], sum);
            y[at] = if (op == .scaled) (0.0 + sum) * aux.?[row] else sum;
        }

        inline fn run(offsets: [*]const u32, indices: [*]const u32, values: [*]const f64, x: [*]const f64, y: [*]f64, aux: ?[*]const f64, previous: ?[*]const f64, rows: u32, width: u32) void {
            @setFloatMode(.strict);
            const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const bid = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            const at = @as(u64, bid) * block_threads + tid;
            if (comptime group == 8 and (op == .scaled or op == .product)) {
                // Exact cooperative W32 grids use one CTA per group.
                // For 8-byte-aligned operands the scalar path remains valid:
                // the extra blocks return before accessing the operator.
                // Every lane agrees on the path.
                if (width == 32 and nvvm.@"llvm.nvvm.read.ptx.sreg.nctaid.x"() == rows / 8 and
                    (@intFromPtr(x) | @intFromPtr(y)) % 16 == 0)
                {
                    return gatherShared32(offsets, indices, values, x, y, aux, tid, bid);
                }
            }
            if (comptime kind.blockColumns() == 8) {
                switch (width) {
                    inline 1, 2, 4, 8, 16, 32 => |w| return scatterBlocks(w, offsets, indices, values, x, y, aux.?, previous, rows, at),
                    else => return,
                }
            }
            if (comptime op == .add or op == .chebyshev) {
                const bases = @intFromPtr(x) | @intFromPtr(y) | @intFromPtr(aux.?) |
                    (if (comptime op == .chebyshev) @intFromPtr(previous.?) else 0);
                // The raw launch ABI accepts 8-byte alignment. The vector
                // path requires every operand base to be 16-byte aligned.
                if (bases % @alignOf(Pair) == 0) {
                    switch (width) {
                        inline 8, 16, 32 => |w| return scatterPairs(w, offsets, indices, values, x, y, aux.?, previous, rows, at),
                        else => {},
                    }
                }
            }
            if (comptime group == 8) {
                // Older plans launch one lane per group/RHS. Use the row
                // path only when the grid covers every row, including the
                // case where both geometries round up to one block.
                const expanded_blocks = (@as(u64, rows) * width + block_threads - 1) / block_threads;
                if (nvvm.@"llvm.nvvm.read.ptx.sreg.nctaid.x"() >= expanded_blocks) {
                    switch (width) {
                        inline 1, 2, 4 => |w| return narrowRow(w, offsets, indices, values, x, y, aux, rows, at),
                        else => {},
                    }
                }
                switch (width) {
                    inline 8, 16, 32 => |w| return scalarPanel(w, offsets, indices, values, x, y, aux, previous, rows, width, at),
                    else => {},
                }
            }
            return scalarPanel(null, offsets, indices, values, x, y, aux, previous, rows, width, at);
        }

        // Constant widths use a smaller counter for the shared-index
        // panel. Both paths execute the same ordered multiply-add loop.
        inline fn scalarPanel(comptime fixed_width: ?u32, offsets: [*]const u32, indices: [*]const u32, values: [*]const f64, x: [*]const f64, y: [*]f64, aux: ?[*]const f64, previous: ?[*]const f64, rows: u32, runtime_width: u32, at: u64) void {
            @setFloatMode(.strict);
            const width = fixed_width orelse runtime_width;
            const Index = if (fixed_width != null) u32 else u64;
            if (at >= @as(u64, rows / group) * width) return;
            const r: u32 = @intCast(at / width);
            const lane: Index = if (comptime fixed_width != null) @intCast(at % width) else at - @as(u64, r) * width;
            const first: Index = offsets[r];
            const count: Index = offsets[r + 1] - first;
            const cols = indices + first;
            const weights = values + @as(u64, first) * group;
            var sums: [group]f64 = @splat(0);
            if (comptime op == .add or op == .chebyshev) sums[0] = aux.?[at];
            var k: Index = 0;
            // Round down before comparing so the fixed u32 counter cannot
            // wrap near UINT32_MAX.
            const full = if (fixed_width != null) count & ~@as(Index, depth - 1) else count;
            while (if (comptime fixed_width != null) k < full else k + depth <= count) : (k += depth) {
                var inputs: [depth]f64 = undefined;
                inline for (0..depth) |d| inputs[d] = panelInput(kind, x, cols[k + d], width, lane);
                inline for (0..depth) |d| {
                    inline for (0..group) |j| sums[j] = @mulAdd(f64, weights[@as(u64, j) * count + k + d], inputs[d], sums[j]);
                }
            }
            while (k < count) : (k += 1) {
                const input = panelInput(kind, x, cols[k], width, lane);
                inline for (0..group) |j| sums[j] = @mulAdd(f64, weights[@as(u64, j) * count + k], input, sums[j]);
            }
            inline for (0..group) |j| {
                const row = @as(u64, r) * group + j;
                const dst = row * width + lane;
                y[dst] = switch (op) {
                    .product, .add => sums[j],
                    .scaled => (0.0 + sums[j]) * aux.?[row],
                    .chebyshev => 2.0 * sums[j] - previous.?[dst],
                };
            }
        }
    };
}

// One CTA owns two W8 groups or one W16 group. The shared coefficient
// rows are padded to avoid bank conflicts. Independent FMA chains preserve
// every term, including duplicates, with no reduction across threads.
fn SmallCooperative(comptime width: u32, comptime op: policy.PanelOperation) type {
    const tile = 32;
    const scaled = op == .scaled;
    const group_rows = 8;
    const lanes = group_rows * width;
    const units = block_threads / lanes;
    const local_rows = lanes / width;
    const groups_per_block = units;
    return struct {
        var shared_input: [units][tile][width]f64 align(16) addrspace(.shared) = undefined;
        var shared_weight: [units][local_rows][tile + 1]f64 align(16) addrspace(.shared) = undefined;

        fn cooperativeProduct(offsets: [*]const u32, indices: [*]const u32, weights: [*]const f64, x: [*]const f64, y: [*]f64, rows: u32, runtime_width: u32) callconv(.nvptx_kernel) void {
            if (runtime_width != width) return;
            run(offsets, indices, weights, x, y, null, rows);
        }

        fn cooperativeScaled(offsets: [*]const u32, indices: [*]const u32, weights: [*]const f64, x: [*]const f64, y: [*]f64, factors: [*]const f64, rows: u32, runtime_width: u32) callconv(.nvptx_kernel) void {
            if (runtime_width != width) return;
            run(offsets, indices, weights, x, y, factors, rows);
        }

        inline fn run(offsets: [*]const u32, indices: [*]const u32, weights: [*]const f64, x: [*]const f64, y: [*]f64, factors: ?[*]const f64, rows: u32) void {
            @setFloatMode(.strict);
            const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const bid = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            const unit = tid / lanes;
            const local = tid % lanes;
            const row = local / width;
            const lane = local % width;
            const group_id = @as(u64, bid) * groups_per_block + unit;
            const groups = rows / group_rows;
            const valid = group_id < groups;
            const first = if (valid) offsets[group_id] else 0;
            const count = if (valid) offsets[group_id + 1] - first else 0;
            // CTA barriers require both W8 groups to execute the same
            // number of tiles, including partial final groups.
            var limit = count;
            if (groups_per_block > 1) {
                limit = 0;
                inline for (0..groups_per_block) |g| {
                    const i = @as(u64, bid) * groups_per_block + g;
                    if (i < groups) limit = @max(limit, offsets[i + 1] - offsets[i]);
                }
            }
            const w = weights + @as(u64, first) * group_rows;
            var sum: f64 = 0;
            var k: u32 = 0;
            while (k < limit) {
                const remaining = if (k < count) @min(tile, count - k) else 0;
                inline for (0..(tile * width / lanes)) |d| {
                    const i = local + d * lanes;
                    const term = i / width;
                    if (term < remaining) {
                        const col = indices[first + k + term];
                        shared_input[unit][term][i % width] = x[@as(u64, col) * width + i % width];
                    }
                }
                inline for (0..(tile * local_rows / lanes)) |d| {
                    const i = local + d * lanes;
                    const term = i % tile;
                    if (term < remaining) {
                        shared_weight[unit][i / tile][term] = w[@as(u64, i / tile) * count + k + term];
                    }
                }
                nvvm.@"llvm.nvvm.barrier0"();
                if (remaining == tile) {
                    inline for (0..tile) |term| {
                        sum = @mulAdd(f64, shared_weight[unit][row][term], shared_input[unit][term][lane], sum);
                    }
                } else {
                    for (0..remaining) |term| {
                        sum = @mulAdd(f64, shared_weight[unit][row][term], shared_input[unit][term][lane], sum);
                    }
                }
                nvvm.@"llvm.nvvm.barrier0"();
                k += @min(tile, limit - k);
            }
            if (valid) {
                const output_row = group_id * group_rows + row;
                y[output_row * width + lane] = if (scaled) (0.0 + sum) * factors.?[output_row] else sum;
            }
        }
    };
}

comptime {
    for (std.enums.values(policy.PanelKernel)) |k| {
        if (k.smallCooperativeWidth()) |width| {
            const M = SmallCooperative(width, k.operation());
            switch (k.operation()) {
                .product => @export(&M.cooperativeProduct, .{ .name = k.name() }),
                .scaled => @export(&M.cooperativeScaled, .{ .name = k.name() }),
                else => unreachable,
            }
            continue;
        }
        const M = Panel(k);
        switch (k.operation()) {
            .product => @export(&M.product, .{ .name = k.name() }),
            .scaled, .add => @export(&M.withAux, .{ .name = k.name() }),
            .chebyshev => @export(&M.recurrence, .{ .name = k.name() }),
        }
    }
}
