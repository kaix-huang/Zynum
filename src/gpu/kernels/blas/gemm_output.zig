// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Shared register-tile epilogue for ordered NN and TN products.
//! Select the beta path before expanding the stores. beta=0 may target
//! an uninitialized allocation, and alpha=1 keeps the accumulator bits.
const Simt = @import("../../plan/gemm.zig").Simt;

pub fn Output(comptime T: type, comptime tile: Simt, comptime column_step: usize) type {
    return struct {
        pub const Sums = [tile.columns_per_thread][tile.row_groups]T;

        pub inline fn scale(
            c: [*]T,
            m: usize,
            n: usize,
            ldc: usize,
            beta: T,
            row_base: usize,
            column_base: usize,
        ) void {
            if (beta == 1) return;
            inline for (0..tile.columns_per_thread) |j| {
                const column = column_base + j * column_step;
                if (column < n) {
                    inline for (0..tile.row_groups) |group| {
                        const row = row_base + group * tile.thread_rows;
                        if (row < m) {
                            const at = (column * ldc + row);
                            c[at] = if (beta == 0) @as(T, 0) else beta * c[at];
                        }
                    }
                }
            }
        }

        const Epilogue = enum { direct, product, accumulate_old, scale_old };

        inline fn storeOutput(
            comptime epilogue: Epilogue,
            comptime full_tile: bool,
            c: [*]T,
            m: usize,
            n: usize,
            ldc: usize,
            alpha: T,
            beta: T,
            row_base: usize,
            column_base: usize,
            sums: Sums,
        ) void {
            inline for (0..tile.columns_per_thread) |j| {
                const column = column_base + j * column_step;
                if (full_tile or column < n) {
                    inline for (0..tile.row_groups) |group| {
                        const row = row_base + group * tile.thread_rows;
                        if (full_tile or row < m) {
                            const dst = c + (column * ldc + row);
                            dst[0] = switch (epilogue) {
                                .direct => sums[j][group],
                                .product => @mulAdd(T, alpha, sums[j][group], 0),
                                .accumulate_old => @mulAdd(T, alpha, sums[j][group], dst[0]),
                                .scale_old => @mulAdd(T, alpha, sums[j][group], beta * dst[0]),
                            };
                        }
                    }
                }
            }
        }

        pub inline fn finish(c: [*]T, m: usize, n: usize, ldc: usize, alpha: T, beta: T, row_base: usize, column_base: usize, interior: bool, sums: Sums) void {
            if (beta == 0) {
                if (alpha == 1) {
                    if (interior)
                        return storeOutput(.direct, true, c, m, n, ldc, alpha, beta, row_base, column_base, sums);
                    return storeOutput(.direct, false, c, m, n, ldc, alpha, beta, row_base, column_base, sums);
                }
                return storeOutput(.product, false, c, m, n, ldc, alpha, beta, row_base, column_base, sums);
            }
            if (beta == 1)
                return storeOutput(.accumulate_old, false, c, m, n, ldc, alpha, beta, row_base, column_base, sums);
            storeOutput(.scale_old, false, c, m, n, ldc, alpha, beta, row_base, column_base, sums);
        }
    };
}
