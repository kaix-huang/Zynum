// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! The standalone build attaches this entry to its existing ISA objects.
//! Integrated builds also attach ordered products and real pencil arithmetic.
//! No provider, BLAS frontend or packing cache may enter this object.
const std = @import("std");
const Task = @import("numerics/panel_task.zig").Task;
const options = @import("zynum-build-options");
const key = options.kernel_entry;
const Product = @import("blas/kernels/shared/matrix_matrix/task.zig").Task(f64);

fn ordered(task: *const Product) callconv(.c) void {
    @import("blas/kernels/shared/matrix_matrix/executor.zig").runOrderedF64(task.*);
}

fn orderedNtWork(task: *const Product, work: [*]f64, count: usize) callconv(.c) void {
    @import("blas/kernels/shared/matrix_matrix/ordered_nt.zig").runWithWork(task.*, work[0..count]);
}

const overlap = @import("blas/kernels/shared/matrix_matrix/ordered_tn.zig");

fn orderedTn(frame: *const overlap.Frame) callconv(.c) void {
    overlap.run(frame);
}

fn certify(raw: *anyopaque) callconv(.c) void {
    @import("blas/kernels/dispatch/transform.zig").checkEigenColumn(raw);
}

fn solveQl(raw: *anyopaque) callconv(.c) void {
    @import("blas/kernels/dispatch/transform.zig").solveBatchedQl(raw);
}

fn execute(raw: *const anyopaque, index: usize) callconv(.c) void {
    Task.execute(raw, index);
}

comptime {
    for (.{ "x86_avx2_fma", "x86_avx512", "aarch64_sme2" }) |tier| {
        const integrated = @hasDecl(options, "ordered_products") and options.ordered_products;
        if (!integrated and std.mem.eql(u8, tier, "aarch64_sme2")) continue;
        if (std.mem.eql(u8, key, "zynum_internal_kernel_" ++ tier)) {
            if (integrated and std.mem.eql(u8, tier, "aarch64_sme2"))
                @export(&orderedTn, .{ .name = "zynum_internal_stream_tn_f64_aarch64_sme2", .visibility = .hidden });
            if (integrated and !std.mem.eql(u8, tier, "aarch64_sme2")) {
                @export(&certify, .{ .name = "zynum_internal_certify_f64_" ++ tier, .visibility = .hidden });
                @export(&solveQl, .{ .name = "zynum_internal_ql_f64_" ++ tier, .visibility = .hidden });
            }
            if (integrated and std.mem.eql(u8, tier, "x86_avx512"))
                @export(&orderedNtWork, .{ .name = "zynum_internal_ordered_nt_work_x86_avx512", .visibility = .hidden });
            if (integrated)
                @export(&ordered, .{ .name = "zynum_internal_ordered_f64_" ++ tier, .visibility = .hidden });
            @export(&execute, .{ .name = "zynum_internal_panels_" ++ tier, .visibility = .hidden });
        }
    }
}
