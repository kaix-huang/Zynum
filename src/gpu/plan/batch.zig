// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Batch tiling, device status and supported order limits for dense solvers.
pub const threads = 128;
/// Increasing row capacities shared by factorization and substitution.
pub const order_groups = [_]u32{ 8, 16, 32 };

pub fn systemsPerBlock(group: u32) u32 {
    return threads / group;
}

pub fn factorName(comptime T: type, comptime lanes: u32) [:0]const u8 {
    const prefix = switch (lanes) {
        8 => "small_",
        16 => "medium_",
        32 => "",
        else => @compileError("unsupported Cholesky group"),
    };
    return "zynum_gpu_potrf_" ++ prefix ++ @typeName(T);
}

pub const max_order = 32;
pub const default_max_sweeps = 32;
pub const max_sweeps_allowed = 64;
pub const status = struct {
    pub const success: u32 = 0;
    pub const shape: u32 = 0x80000001;
    pub const nonfinite: u32 = 0x80000002;
    pub const asymmetric: u32 = 0x80000003;
    pub const iteration_limit: u32 = 0x80000004;
    pub const arithmetic: u32 = 0x80000005;
    pub const accuracy: u32 = 0x80000006;
};
