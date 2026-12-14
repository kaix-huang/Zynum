// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Typed, dynamically resolved CUDA Driver ABI. There is no link-time
//! dependency on CUDA and no dependency on the CUDA runtime.
const std = @import("std");

pub const Handle = ?*anyopaque;
pub const Address = u64;
const Result = c_int;
pub const Error = error{
    DriverUnavailable,
    DriverSymbolUnavailable,
    NoDevice,
    InvalidDevice,
    OutOfDeviceMemory,
    InvalidContext,
    InvalidModule,
    InvalidDeviceCode,
    InvalidLaunch,
    LaunchFailed,
    DeviceFailure,
    DriverFailure,
};

pub fn check(result: Result) Error!void {
    return switch (result) {
        0 => {},
        2 => error.OutOfDeviceMemory,
        100 => error.NoDevice,
        101 => error.InvalidDevice,
        201, 202, 709 => error.InvalidContext,
        200, 209, 218, 221, 222 => error.InvalidDeviceCode,
        400, 500 => error.InvalidModule,
        1, 701, 702 => error.InvalidLaunch,
        700, 710, 714, 715, 716, 717, 718, 719 => error.LaunchFailed,
        802, 803, 804 => error.DeviceFailure,
        else => error.DriverFailure,
    };
}

pub const Api = struct {
    cuInit: *const fn (u32) callconv(.c) Result,
    cuDriverGetVersion: *const fn (*c_int) callconv(.c) Result,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) Result,
    cuDeviceGet: *const fn (*c_int, c_int) callconv(.c) Result,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, c_int) callconv(.c) Result,
    cuCtxCreate_v2: *const fn (*Handle, u32, c_int) callconv(.c) Result,
    cuCtxDestroy_v2: *const fn (Handle) callconv(.c) Result,
    cuCtxGetCurrent: *const fn (*Handle) callconv(.c) Result,
    cuCtxSynchronize: *const fn () callconv(.c) Result,
    cuModuleLoadData: *const fn (*Handle, *const anyopaque) callconv(.c) Result,
    cuModuleGetFunction: *const fn (*Handle, Handle, [*:0]const u8) callconv(.c) Result,
    cuStreamCreate: *const fn (*Handle, u32) callconv(.c) Result,
    cuStreamDestroy_v2: *const fn (Handle) callconv(.c) Result,
    cuStreamSynchronize: *const fn (Handle) callconv(.c) Result,
    cuMemAlloc_v2: *const fn (*Address, usize) callconv(.c) Result,
    cuMemFree_v2: *const fn (Address) callconv(.c) Result,
    cuMemcpyHtoD_v2: *const fn (Address, *const anyopaque, usize) callconv(.c) Result,
    cuMemcpyDtoH_v2: *const fn (*anyopaque, Address, usize) callconv(.c) Result,
    cuLaunchKernel: *const fn (Handle, u32, u32, u32, u32, u32, u32, u32, Handle, [*]Handle, ?[*]Handle) callconv(.c) Result,
};

pub const Driver = struct {
    library: std.DynLib,
    api: Api,

    pub fn open() Error!Driver {
        if (comptime @import("builtin").os.tag != .linux or @sizeOf(usize) != 8 or !@import("builtin").link_libc)
            return error.DriverUnavailable;
        var lib = std.DynLib.open("libcuda.so.1") catch return error.DriverUnavailable;
        errdefer lib.close();
        var api: Api = undefined;
        inline for (@typeInfo(Api).@"struct".field_names) |name| {
            @field(api, name) = lib.lookup(@FieldType(Api, name), name) orelse return error.DriverSymbolUnavailable;
        }
        try check(api.cuInit(0));
        return .{ .library = lib, .api = api };
    }

    pub fn close(self: *Driver) void {
        self.library.close();
        self.* = undefined;
    }
};

/// Arguments must be concrete ABI scalars, in exact PTX parameter order.
/// cuLaunchKernel copies them before returning.
pub fn launch(api: *const Api, stream: Handle, function: Handle, grid: [3]u32, block: u32, args: anytype) Error!void {
    var copy = args;
    var pointers: [args.len]Handle = undefined;
    inline for (0..args.len) |i| {
        const T = @TypeOf(args[i]);
        if (T != u64 and T != u32 and T != f32 and T != f64) @compileError("kernel arguments must have fixed scalar ABI types, found " ++ @typeName(T) ++ " at " ++ std.fmt.comptimePrint("{d}", .{i}));
        pointers[i] = @ptrCast(&copy[i]);
    }
    try check(api.cuLaunchKernel(function, grid[0], grid[1], grid[2], block, 1, 1, 0, stream, &pointers, null));
}
