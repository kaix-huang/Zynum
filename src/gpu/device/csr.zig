// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Real CSR SpMV and column-major SpMM. The CUDA host checks allocation
//! extents, row offsets, ordinal geometry, lifetimes and launch parameters.

const nvvm = @import("nvvm.zig");
const std = @import("std");

const policy = @import("csr_policy.zig");
const block_threads = policy.threads;

inline fn xorLane(comptime T: type, a: T, distance: u32) T {
    // The logical row group is aligned to its size in every warp.
    // XOR distances smaller than the group size never escape that row.
    if (T == f32) return @bitCast(nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @bitCast(a), distance, 31));
    const bits: u64 = @bitCast(a);
    const low = nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @truncate(bits), distance, 31);
    const high = nvvm.@"llvm.nvvm.shfl.sync.bfly.i32"(0xffffffff, @truncate(bits >> 32), distance, 31);
    return @bitCast((@as(u64, high) << 32) | low);
}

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
                    inline for (0..width) |column| sums[column] += xorLane(T, sums[column], distance);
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
