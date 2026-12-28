// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const nvvm = @import("nvvm.zig");
const policy = @import("../plan/device_vector.zig");

inline fn index() u64 {
    const lane = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
    return @as(u64, block) * policy.threads + lane;
}

fn subtractScaled(y: [*]f64, x: [*]const f64, scalar: *const f64, count: u64) callconv(.nvptx_kernel) void {
    @setFloatMode(.strict);
    const i = index();
    if (i < count) y[i] = @mulAdd(f64, -scalar.*, x[i], y[i]);
}

fn divide(y: [*]f64, scalar: *const f64, count: u64) callconv(.nvptx_kernel) void {
    @setFloatMode(.strict);
    const i = index();
    if (i < count) y[i] /= scalar.*;
}

comptime {
    @export(&subtractScaled, .{ .name = policy.Operation.subtract_scaled.name() });
    @export(&divide, .{ .name = policy.Operation.divide.name() });
}
