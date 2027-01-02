// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! One lane transforms one element of a packed real panel.
const std = @import("std");
const nvvm = @import("../nvvm.zig");
const policy = @import("../../plan/panel.zig");

fn Kernel(comptime operation: policy.Operation) type {
    return struct {
        fn entry(x: [*]const f64, y: [*]f64, rows: u32, width: u32, even: f64, odd: f64) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            const at = @as(u64, block) * policy.threads + tid;
            if (at >= @as(u64, rows) * width) return;
            const weight = policy.columnWeight(at, width, even, odd);
            // The whole-overwrite operation never reads the output.
            const previous = if (operation == .scale) 0.0 else y[at];
            const input = if (operation == .swap_axpy) at ^ 1 else at;
            y[at] = policy.update(operation, x[input], previous, weight);
        }
    };
}

comptime {
    for (std.enums.values(policy.Operation)) |operation| {
        const M = Kernel(operation);
        @export(&M.entry, .{ .name = operation.name() });
    }
}

inline fn panelIndex() u64 {
    const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
    return @as(u64, block) * policy.threads + tid;
}

fn rademacher(noalias output: [*]u64, noalias prefixes: [*]const u64, rows: u32, width: u32, first_index: u64, round0: u64, round1: u64, round2: u64, round3: u64, magnitude_bits: u64) callconv(.nvptx_kernel) void {
    const at = panelIndex();
    if (at >= @as(u64, rows) * width) return;
    const row = policy.rademacherRow(at, width);
    const column: u32 = @intCast(at - row * width);
    output[at] = policy.rademacherBits(prefixes[column], first_index + row, .{ round0, round1, round2, round3 }, magnitude_bits);
}

comptime {
    @export(&rademacher, .{ .name = policy.rademacher_name });
}

fn FusedKernel(comptime operation: policy.Operation) type {
    return struct {
        fn fusedEntry(x: [*]const f64, y: [*]f64, rows: u32, width: u32, even: f64, odd: f64) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            const at = panelIndex();
            if (at >= @as(u64, rows) * width) return;
            const weight = policy.columnWeight(at, width, even, odd);
            const previous = if (operation == .scale) 0.0 else y[at];
            y[at] = policy.fusedUpdate(operation, x[at], previous, weight);
        }
    };
}

comptime {
    for (std.enums.values(policy.Operation)) |operation| {
        if (operation.supportsFused()) {
            const M = FusedKernel(operation);
            @export(&M.fusedEntry, .{ .name = operation.fusedName() });
        }
    }
}

fn MixKernel(comptime variant: policy.MixVariant, comptime fused: bool) type {
    const outputs = variant.outputs();
    const inputs = variant.mixInputs();
    return struct {
        inline fn run(xs: [inputs][*]const f64, coefficients: [*]const f64, ys: [outputs][*]f64, rows: u32, width: u32) void {
            @setFloatMode(.strict);
            const at = panelIndex();
            if (at >= @as(u64, rows) * width) return;
            var sums: [outputs]f64 = undefined;
            inline for (0..outputs) |y| {
                sums[y] = if (comptime variant.overwrites()) 0.0 else ys[y][at];
            }
            inline for (0..inputs) |i| {
                // Load each input exactly once per lane, keeping all the
                // independent output accumulators live across the ordered terms.
                const x = xs[i][at];
                inline for (0..outputs) |y| {
                    sums[y] = if (fused)
                        policy.fusedMixTerm(sums[y], coefficients[inputs * y + i], x)
                    else
                        policy.mixTerm(sums[y], coefficients[inputs * y + i], x);
                }
            }
            inline for (0..outputs) |y| ys[y][at] = sums[y];
        }

        fn entry1(noalias x0: [*]const f64, noalias x1: [*]const f64, noalias x2: [*]const f64, noalias x3: [*]const f64, noalias x4: [*]const f64, noalias x5: [*]const f64, noalias x6: [*]const f64, noalias x7: [*]const f64, noalias coefficients: [*]const f64, noalias y0: [*]f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            run(.{ x0, x1, x2, x3, x4, x5, x6, x7 }, coefficients, .{y0}, rows, width);
        }

        fn entry2(noalias x0: [*]const f64, noalias x1: [*]const f64, noalias x2: [*]const f64, noalias x3: [*]const f64, noalias x4: [*]const f64, noalias x5: [*]const f64, noalias x6: [*]const f64, noalias x7: [*]const f64, noalias coefficients: [*]const f64, noalias y0: [*]f64, noalias y1: [*]f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            run(.{ x0, x1, x2, x3, x4, x5, x6, x7 }, coefficients, .{ y0, y1 }, rows, width);
        }

        fn entry3(noalias x0: [*]const f64, noalias x1: [*]const f64, noalias x2: [*]const f64, noalias x3: [*]const f64, noalias x4: [*]const f64, noalias x5: [*]const f64, noalias x6: [*]const f64, noalias x7: [*]const f64, noalias coefficients: [*]const f64, noalias y0: [*]f64, noalias y1: [*]f64, noalias y2: [*]f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            run(.{ x0, x1, x2, x3, x4, x5, x6, x7 }, coefficients, .{ y0, y1, y2 }, rows, width);
        }

        fn entry4(noalias x0: [*]const f64, noalias x1: [*]const f64, noalias x2: [*]const f64, noalias x3: [*]const f64, noalias x4: [*]const f64, noalias x5: [*]const f64, noalias x6: [*]const f64, noalias x7: [*]const f64, noalias coefficients: [*]const f64, noalias y0: [*]f64, noalias y1: [*]f64, noalias y2: [*]f64, noalias y3: [*]f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            run(.{ x0, x1, x2, x3, x4, x5, x6, x7 }, coefficients, .{ y0, y1, y2, y3 }, rows, width);
        }
        fn entry4x1(noalias x0: [*]const f64, noalias x1: [*]const f64, noalias x2: [*]const f64, noalias x3: [*]const f64, noalias coefficients: [*]const f64, noalias y0: [*]f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            run(.{ x0, x1, x2, x3 }, coefficients, .{y0}, rows, width);
        }

        fn entry4x2(noalias x0: [*]const f64, noalias x1: [*]const f64, noalias x2: [*]const f64, noalias x3: [*]const f64, noalias coefficients: [*]const f64, noalias y0: [*]f64, noalias y1: [*]f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            run(.{ x0, x1, x2, x3 }, coefficients, .{ y0, y1 }, rows, width);
        }

        fn entry4x3(noalias x0: [*]const f64, noalias x1: [*]const f64, noalias x2: [*]const f64, noalias x3: [*]const f64, noalias coefficients: [*]const f64, noalias y0: [*]f64, noalias y1: [*]f64, noalias y2: [*]f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            run(.{ x0, x1, x2, x3 }, coefficients, .{ y0, y1, y2 }, rows, width);
        }

        fn entry4x4(noalias x0: [*]const f64, noalias x1: [*]const f64, noalias x2: [*]const f64, noalias x3: [*]const f64, noalias coefficients: [*]const f64, noalias y0: [*]f64, noalias y1: [*]f64, noalias y2: [*]f64, noalias y3: [*]f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            run(.{ x0, x1, x2, x3 }, coefficients, .{ y0, y1, y2, y3 }, rows, width);
        }
    };
}

fn mixSquare(noalias x: [*]const f64, noalias y: [*]f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
    const at = panelIndex();
    if (at < @as(u64, rows) * width) y[at] = policy.square(x[at]);
}

fn mixAddNormsq(noalias x: [*]const f64, noalias z: [*]const f64, noalias y: [*]f64, rows: u32, width: u32, weight: f64) callconv(.nvptx_kernel) void {
    const at = panelIndex();
    if (at < @as(u64, rows) * width) y[at] = policy.addNormsq(x[at], z[at], y[at], weight);
}

comptime {
    for (std.enums.values(policy.MixVariant)) |variant| {
        switch (variant.operation()) {
            .assign, .add => {
                const K = MixKernel(variant, false);
                switch (variant.outputs()) {
                    1 => @export(&K.entry1, .{ .name = variant.name() }),
                    2 => @export(&K.entry2, .{ .name = variant.name() }),
                    3 => @export(&K.entry3, .{ .name = variant.name() }),
                    4 => @export(&K.entry4, .{ .name = variant.name() }),
                    else => unreachable,
                }
            },
            .assign4, .add4 => {
                const K = MixKernel(variant, false);
                switch (variant.outputs()) {
                    1 => @export(&K.entry4x1, .{ .name = variant.name() }),
                    2 => @export(&K.entry4x2, .{ .name = variant.name() }),
                    3 => @export(&K.entry4x3, .{ .name = variant.name() }),
                    4 => @export(&K.entry4x4, .{ .name = variant.name() }),
                    else => unreachable,
                }
            },
            .square => @export(&mixSquare, .{ .name = variant.name() }),
            .add_normsq => @export(&mixAddNormsq, .{ .name = variant.name() }),
        }
    }
}

comptime {
    for (std.enums.values(policy.MixVariant)) |variant| {
        if (!variant.supportsFused()) continue;
        const K = MixKernel(variant, true);
        if (variant.mixInputs() == policy.mix_inputs) {
            switch (variant.outputs()) {
                1 => @export(&K.entry1, .{ .name = variant.fusedName() }),
                2 => @export(&K.entry2, .{ .name = variant.fusedName() }),
                3 => @export(&K.entry3, .{ .name = variant.fusedName() }),
                4 => @export(&K.entry4, .{ .name = variant.fusedName() }),
                else => unreachable,
            }
        } else {
            switch (variant.outputs()) {
                1 => @export(&K.entry4x1, .{ .name = variant.fusedName() }),
                2 => @export(&K.entry4x2, .{ .name = variant.fusedName() }),
                3 => @export(&K.entry4x3, .{ .name = variant.fusedName() }),
                4 => @export(&K.entry4x4, .{ .name = variant.fusedName() }),
                else => unreachable,
            }
        }
    }
}

inline fn orderedAxpy(comptime count: usize, xs: [count][*]const f64, y: [*]f64, rows: u32, width: u32, even: [count]f64, odd: [count]f64) void {
    @setFloatMode(.strict);
    const at = panelIndex();
    if (at >= @as(u64, rows) * width) return;
    const even_column = policy.columnWeight(at, width, 1.0, 0.0) == 1.0;
    var sum = y[at];
    inline for (0..count) |i| {
        sum = policy.update(.axpy, xs[i][at], sum, if (even_column) even[i] else odd[i]);
    }
    y[at] = sum;
}

fn ordered2(noalias x0: [*]const f64, noalias x1: [*]const f64, noalias y: [*]f64, rows: u32, width: u32, e0: f64, o0: f64, e1: f64, o1: f64) callconv(.nvptx_kernel) void {
    orderedAxpy(2, .{ x0, x1 }, y, rows, width, .{ e0, e1 }, .{ o0, o1 });
}

fn ordered3(noalias x0: [*]const f64, noalias x1: [*]const f64, noalias x2: [*]const f64, noalias y: [*]f64, rows: u32, width: u32, e0: f64, o0: f64, e1: f64, o1: f64, e2: f64, o2: f64) callconv(.nvptx_kernel) void {
    orderedAxpy(3, .{ x0, x1, x2 }, y, rows, width, .{ e0, e1, e2 }, .{ o0, o1, o2 });
}

comptime {
    @export(&ordered2, .{ .name = policy.orderedName(2) });
    @export(&ordered3, .{ .name = policy.orderedName(3) });
}
