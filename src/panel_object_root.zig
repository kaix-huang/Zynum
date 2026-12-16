// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! The standalone build attaches this entry to its existing ISA objects.
//! The integrated build adds the ordered product worker here. No provider,
//! BLAS compatibility frontend or packing cache may enter this object.
const std = @import("std");
const Task = @import("numerics/panel_task.zig").Task;
const options = @import("zynum-build-options");
const key = options.kernel_entry;
const Product = @import("blas/kernels/shared/matrix_matrix/task.zig").Task(f64);

fn ordered(task: *const Product) callconv(.c) void {
    @import("blas/kernels/shared/matrix_matrix/executor.zig").runOrderedF64(task.*);
}

fn execute(raw: *const anyopaque, index: usize) callconv(.c) void {
    Task.execute(raw, index);
}

comptime {
    for (.{ "x86_avx2_fma", "x86_avx512" }) |tier| {
        if (std.mem.eql(u8, key, "zynum_internal_kernel_" ++ tier)) {
            if (@hasDecl(options, "ordered_products") and options.ordered_products)
                @export(&ordered, .{ .name = "zynum_internal_ordered_f64_" ++ tier, .visibility = .hidden });
            @export(&execute, .{ .name = "zynum_internal_panels_" ++ tier, .visibility = .hidden });
        }
    }
}
