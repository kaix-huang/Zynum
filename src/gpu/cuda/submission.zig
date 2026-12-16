// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! The shared CUDA launch binding. It does not own the Driver or CUDA objects.
const std = @import("std");
const cuda = @import("driver.zig");
const kernel_launch = @import("../launch.zig");
const signature = @import("../signature.zig");
const Api = cuda.Api;
const Handle = cuda.Handle;
const Error = cuda.Error;
const Launch = kernel_launch.Launch;
const check = cuda.check;

pub const Image = union(enum) {
    /// Trusted PTX text, terminated by a NUL with no embedded NUL.
    ptx: [:0]const u8,
    /// Trusted cubin or fatbin file. The CUDA Driver reads the file.
    file: [:0]const u8,

    pub fn validate(self: Image) Error!void {
        const bytes = switch (self) {
            .ptx => |text| text,
            .file => |path| path,
        };
        if (bytes.len == 0 or std.mem.indexOfScalar(u8, bytes, 0) != null)
            return error.InvalidDeviceCode;
        if (self == .file and !std.mem.endsWith(u8, bytes, ".cubin") and !std.mem.endsWith(u8, bytes, ".fatbin"))
            return error.InvalidDeviceCode;
    }
};

pub fn requireCurrent(api: *const Api, context: Handle) Error!void {
    if (context == null) return error.InvalidContext;
    var current: Handle = null;
    try check(api.cuCtxGetCurrent(&current));
    if (current != context) return error.InvalidContext;
}

pub const Limits = struct {
    sm: u32,
    multiprocessors: u32,
    grid: [3]u32,
    threads: u32,
};

fn attribute(api: *const Api, device: c_int, key: c_int) Error!u32 {
    var value: c_int = 0;
    try check(api.cuDeviceGetAttribute(&value, key, device));
    return std.math.cast(u32, value) orelse error.InvalidDevice;
}

pub fn computeCapability(api: *const Api, device: c_int) Error!u32 {
    const major = try attribute(api, device, 75);
    const minor = try attribute(api, device, 76);
    if (major > 100 or minor > 9) return error.InvalidDevice;
    return major * 10 + minor;
}

pub fn deviceLimits(api: *const Api, device: c_int) Error!Limits {
    const sm = try computeCapability(api, device);
    const processors = try attribute(api, device, 16); // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
    if (processors == 0) return error.InvalidDevice;
    // CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_{X,Y,Z}, MAX_THREADS_PER_BLOCK,
    // and MAX_BLOCK_DIM_X. Zynum kernels use one-dimensional blocks.
    return .{
        .sm = sm,
        .multiprocessors = processors,
        .grid = .{ try attribute(api, device, 5), try attribute(api, device, 6), try attribute(api, device, 7) },
        .threads = @min(try attribute(api, device, 1), try attribute(api, device, 2)),
    };
}

/// Explicitly load a trusted image into the caller's already-current context.
/// The caller owns the resulting module and must settle its work before unload.
pub fn loadModule(api: *const Api, context: Handle, image: Image) Error!Handle {
    try image.validate();
    try requireCurrent(api, context);
    var module: Handle = null;
    switch (image) {
        .ptx => |text| try check(api.cuModuleLoadData(&module, text.ptr)),
        .file => |path| try check(api.cuModuleLoad(&module, path.ptr)),
    }
    return module orelse error.InvalidModule;
}

/// For modules the caller owns. All bindings must be retired and submitted
/// work must have completed before calling. This performs no synchronization.
pub fn unloadModule(api: *const Api, context: Handle, module: Handle) Error!void {
    try requireCurrent(api, context);
    if (module == null) return error.InvalidModule;
    try check(api.cuModuleUnload(module));
}

const marker_name = signature.module_marker;

fn findFunction(api: *const Api, module: Handle, name: [:0]const u8, comptime allow_missing: bool) Error!Handle {
    if (module == null) return error.InvalidModule;
    var result: Handle = null;
    const status = api.cuModuleGetFunction(&result, module, name);
    if (allow_missing and status == 500) return null; // CUDA_ERROR_NOT_FOUND
    try check(status);
    return result orelse error.InvalidModule;
}

fn function(api: *const Api, module: Handle, name: [:0]const u8) Error!Handle {
    return findFunction(api, module, name, false);
}

/// Inspect the marker in an explicitly supplied, trusted module. A marker
/// identifies the declared Zynum ABI family and does not authenticate code.
pub fn moduleMarker(api: *const Api, context: Handle, module: Handle) Error!Handle {
    try requireCurrent(api, context);
    return function(api, module, marker_name) catch |err| switch (err) {
        error.InvalidModule => error.InvalidImage,
        else => err,
    };
}

const CacheEntry = struct {
    function: Handle = null,
    threads: u32 = 0,
    missing: bool = false,
};

/// Shared by a standalone device and a caller-owned CUDA binding. The
/// managed resources, if any, live outside this object.
pub const Binding = struct {
    context: Handle,
    stream: Handle,
    module: Handle,
    marker: Handle,
    limits: Limits,
    cache: [signature.entries.len]CacheEntry = @splat(.{}),

    pub fn bind(api: *const Api, context: Handle, stream: Handle, module: Handle) Error!Binding {
        try requireCurrent(api, context);
        // CUDA's legacy/per-thread implicit stream handles are small sentinels.
        if (@intFromPtr(stream) <= 2) return error.InvalidStream;
        var owner: Handle = null;
        const stream_status = api.cuStreamGetCtx(stream, &owner);
        if (stream_status == 400) return error.InvalidStream; // CUDA_ERROR_INVALID_HANDLE
        try check(stream_status);
        if (owner != context) return error.InvalidStream;
        var device: c_int = 0;
        try check(api.cuCtxGetDevice(&device));
        const limits = try deviceLimits(api, device);
        if (limits.sm < 80) return error.UnsupportedDevice;
        const marker = function(api, module, marker_name) catch |err| switch (err) {
            error.InvalidModule => return error.InvalidImage,
            else => return err,
        };
        return .{ .context = context, .stream = stream, .module = module, .marker = marker, .limits = limits };
    }

    /// Probe optional symbols only in a newly owned context before any work
    /// can be submitted. CUDA may report earlier asynchronous launch failures
    /// from cuModuleGetFunction, so ordinary launch lookup must stay exact.
    pub fn prepareStandalone(self: *Binding, api: *const Api) Error!void {
        try requireCurrent(api, self.context);
        inline for (signature.entries) |item| {
            if (comptime item.optional) {
                const cached = &self.cache[comptime signature.indexOf(item.name).?];
                if (cached.function == null and !cached.missing) {
                    cached.function = try findFunction(api, self.module, item.name, true);
                    cached.missing = cached.function == null;
                }
            }
        }
    }

    pub fn optionalAvailable(self: *const Binding, comptime name: [:0]const u8) Error!bool {
        const cached = self.cache[comptime signature.indexOf(name).?];
        if (cached.missing) return false;
        if (cached.function == null) return error.InvalidModule;
        return true;
    }

    fn entry(self: *Binding, api: *const Api, comptime name: [:0]const u8) Error!CacheEntry {
        const slot = comptime signature.indexOf(name).?;
        const cached = &self.cache[slot];
        if (cached.missing) return error.InvalidModule;
        if (cached.threads != 0) return cached.*;
        const f = cached.function orelse try function(api, self.module, name);
        // CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK.
        var threads: c_int = 0;
        try check(api.cuFuncGetAttribute(&threads, 0, f));
        if (threads <= 0) return error.InvalidLaunch;
        cached.* = .{ .function = f, .threads = @intCast(threads) };
        return cached.*;
    }

    pub fn launch(self: *Binding, api: *const Api, comptime name: [:0]const u8, geometry: Launch, args: anytype) Error!void {
        return self.sequence(api, &.{name}, .{geometry}, .{args});
    }

    /// Resolve every symbol and check every argument before the first
    /// enqueue. A driver error may still leave work on the caller's stream.
    pub fn sequence(
        self: *Binding,
        api: *const Api,
        comptime names: []const [:0]const u8,
        geometries: [names.len]Launch,
        arguments: anytype,
    ) Error!void {
        if (names.len == 0 or names.len != arguments.len) @compileError("one argument tuple per kernel");
        try requireCurrent(api, self.context);
        var functions: [names.len]Handle = undefined;
        inline for (names, geometries, arguments, 0..) |name, geometry, args, i| {
            comptime signature.validate(name, @TypeOf(args));
            try geometry.validate(self.limits.grid, self.limits.threads);
            if (!signature.validateThreads(name, geometry.threads) or
                !signature.validShape(name, geometry.grid, args)) return error.InvalidLaunch;
            const kernel = try self.entry(api, name);
            if (geometry.threads > kernel.threads) return error.InvalidLaunch;
            functions[i] = kernel.function;
        }
        inline for (functions, geometries, arguments) |function_handle, geometry, args| {
            var copy = kernel_launch.materialize(args);
            var params = kernel_launch.pointers(@TypeOf(copy), &copy);
            try check(api.cuLaunchKernel(function_handle, geometry.grid[0], geometry.grid[1], geometry.grid[2], geometry.threads, 1, 1, 0, self.stream, if (params.len == 0) null else &params, null));
        }
    }
};

/// Borrow an explicitly chosen current CUDA context, concrete stream and
/// trusted Zynum module. The caller keeps them and the Driver table alive,
/// serializes calls through this binding, and protects kernel operands until
/// completion. Retire the binding before releasing any borrowed CUDA handle.
/// Launch only enqueues work, even when the call reports a driver error.
pub const Borrowed = struct {
    api: *const Api,
    binding: Binding,

    pub fn bind(api: *const Api, context: Handle, stream: Handle, module: Handle) Error!Borrowed {
        return .{ .api = api, .binding = try Binding.bind(api, context, stream, module) };
    }

    pub fn marker(self: *const Borrowed) Handle {
        return self.binding.marker;
    }

    /// The grid must describe the selected kernel's exact output extent.
    /// This checks device grid limits and the kernel ABI/thread requirement.
    /// The caller supplies valid device spans and the mathematical grid.
    pub fn launch(self: *Borrowed, comptime name: [:0]const u8, geometry: Launch, args: anytype) Error!void {
        return self.binding.launch(self.api, name, geometry, args);
    }
};

test "image kinds allow trusted PTX and explicit binary paths" {
    const t = std.testing;
    try (Image{ .ptx = ".version 7.0" }).validate();
    try (Image{ .file = "kernels.fatbin" }).validate();
    try (Image{ .file = "kernels.cubin" }).validate();
    try t.expectError(error.InvalidDeviceCode, (Image{ .ptx = "" }).validate());
    try t.expectError(error.InvalidDeviceCode, (Image{ .ptx = "ptx\x00tail" }).validate());
    try t.expectError(error.InvalidDeviceCode, (Image{ .file = "kernels.ptx" }).validate());
    try t.expectError(error.InvalidDeviceCode, (Image{ .file = "hidden\x00kernels.fatbin" }).validate());
}

test "borrowed launch checks owner, symbol, device and function limits and caches the entry" {
    const t = std.testing;
    const Fake = struct {
        const context: Handle = @ptrFromInt(0x1000);
        const stream: Handle = @ptrFromInt(0x2000);
        const module: Handle = @ptrFromInt(0x3000);
        const marker: Handle = @ptrFromInt(0x4000);
        const kernel: Handle = @ptrFromInt(0x5000);
        const foreign: Handle = @ptrFromInt(0x6000);
        const operand: u64 = 0x7000;

        var current: Handle = context;
        var stream_owner: Handle = context;
        var major: c_int = 8;
        var kernel_limit: c_int = 256;
        var with_marker: bool = true;
        var resolutions: u32 = 0;
        var submissions: u32 = 0;
        var submission_error: c_int = 0;

        fn getCurrent(out: *Handle) callconv(.c) c_int {
            out.* = current;
            return 0;
        }
        fn getStreamCtx(handle: Handle, out: *Handle) callconv(.c) c_int {
            if (handle != stream) return 400;
            out.* = stream_owner;
            return 0;
        }
        fn getContextDevice(out: *c_int) callconv(.c) c_int {
            out.* = 3;
            return 0;
        }
        var processors: c_int = 64;
        fn getDeviceAttribute(out: *c_int, key: c_int, device: c_int) callconv(.c) c_int {
            if (device != 3) return 1;
            out.* = switch (key) {
                1, 2 => 1024,
                5, 6, 7 => 16,
                16 => processors,
                75 => major,
                76 => 0,
                else => return 1,
            };
            return 0;
        }
        fn getFunction(out: *Handle, handle: Handle, name: [*:0]const u8) callconv(.c) c_int {
            if (handle != module) return 400;
            if (std.mem.eql(u8, std.mem.span(name), marker_name)) {
                if (!with_marker) return 500;
                out.* = marker;
                return 0;
            }
            if (!std.mem.eql(u8, std.mem.span(name), "zynum_gpu_gemv_scale_f64")) return 500;
            resolutions += 1;
            out.* = kernel;
            return 0;
        }
        fn getFunctionAttribute(out: *c_int, key: c_int, handle: Handle) callconv(.c) c_int {
            if (key != 0 or handle != kernel) return 1;
            out.* = kernel_limit;
            return 0;
        }
        fn launch(
            handle: Handle,
            gx: u32,
            gy: u32,
            gz: u32,
            bx: u32,
            by: u32,
            bz: u32,
            shared: u32,
            queue: Handle,
            params: ?[*]Handle,
            extra: ?[*]Handle,
        ) callconv(.c) c_int {
            if (handle != kernel or queue != stream or gx != 2 or gy != 1 or gz != 1 or
                bx != 256 or by != 1 or bz != 1 or shared != 0 or extra != null) return 1;
            const actual = params orelse return 1;
            if (@as(*const u64, @ptrCast(@alignCast(actual[0].?))).* != operand or
                @as(*const u32, @ptrCast(@alignCast(actual[1].?))).* != 301 or
                @as(*const u32, @ptrCast(@alignCast(actual[2].?))).* != 1 or
                @as(*const f64, @ptrCast(@alignCast(actual[3].?))).* != 0.75) return 1;
            submissions += 1;
            return submission_error;
        }
    };
    var api: Api = undefined;
    api.cuCtxGetCurrent = Fake.getCurrent;
    api.cuStreamGetCtx = Fake.getStreamCtx;
    api.cuCtxGetDevice = Fake.getContextDevice;
    api.cuDeviceGetAttribute = Fake.getDeviceAttribute;
    api.cuModuleGetFunction = Fake.getFunction;
    api.cuFuncGetAttribute = Fake.getFunctionAttribute;
    api.cuLaunchKernel = Fake.launch;
    const name = "zynum_gpu_gemv_scale_f64";
    const geometry: Launch = .{ .grid = .{ 2, 1, 1 }, .threads = 256 };
    const args = .{ Fake.operand, @as(u32, 301), @as(u32, 1), @as(f64, 0.75) };

    try t.expectError(error.InvalidStream, Borrowed.bind(&api, Fake.context, null, Fake.module));
    try t.expectError(error.InvalidStream, Borrowed.bind(&api, Fake.context, @ptrFromInt(1), Fake.module));
    try t.expectError(error.InvalidStream, Borrowed.bind(&api, Fake.context, @ptrFromInt(2), Fake.module));
    try t.expectError(error.InvalidStream, Borrowed.bind(&api, Fake.context, Fake.foreign, Fake.module));
    try t.expectError(error.InvalidContext, Borrowed.bind(&api, Fake.foreign, Fake.stream, Fake.module));
    Fake.stream_owner = Fake.foreign;
    try t.expectError(error.InvalidStream, Borrowed.bind(&api, Fake.context, Fake.stream, Fake.module));
    Fake.stream_owner = Fake.context;
    Fake.major = 7;
    try t.expectError(error.UnsupportedDevice, Borrowed.bind(&api, Fake.context, Fake.stream, Fake.module));
    Fake.major = 8;
    Fake.processors = 0;
    try t.expectError(error.InvalidDevice, Borrowed.bind(&api, Fake.context, Fake.stream, Fake.module));
    Fake.processors = 64;
    Fake.with_marker = false;
    try t.expectError(error.InvalidImage, Borrowed.bind(&api, Fake.context, Fake.stream, Fake.module));
    Fake.with_marker = true;

    var borrowed = try Borrowed.bind(&api, Fake.context, Fake.stream, Fake.module);
    try t.expectEqual(Fake.marker, borrowed.marker());
    try t.expectEqual(@as(u32, 64), borrowed.binding.limits.multiprocessors);
    Fake.current = Fake.foreign;
    try t.expectError(error.InvalidContext, borrowed.launch(name, geometry, args));
    Fake.current = Fake.context;
    try t.expectError(error.InvalidLaunch, borrowed.launch(name, .{ .grid = .{ 17, 1, 1 }, .threads = 256 }, args));
    try t.expectError(error.InvalidLaunch, borrowed.launch(name, .{ .grid = .{ 2, 1, 1 }, .threads = 128 }, args));
    try t.expectEqual(@as(u32, 0), Fake.resolutions);
    Fake.kernel_limit = 0;
    try t.expectError(error.InvalidLaunch, borrowed.launch(name, geometry, args));
    Fake.kernel_limit = 256;
    try borrowed.launch(name, geometry, args);
    Fake.submission_error = 719;
    try t.expectError(error.LaunchFailed, borrowed.launch(name, geometry, args));
    Fake.submission_error = 0;
    try t.expectEqual(@as(u32, 2), Fake.resolutions);
    try t.expectEqual(@as(u32, 2), Fake.submissions);

    Fake.kernel_limit = 128;
    var limited = try Borrowed.bind(&api, Fake.context, Fake.stream, Fake.module);
    try t.expectError(error.InvalidLaunch, limited.launch(name, geometry, args));
    try t.expectEqual(@as(u32, 2), Fake.submissions);
}

test "owner loading uses the explicit CUDA Driver entry for each image format" {
    const t = std.testing;
    const Fake = struct {
        const context: Handle = @ptrFromInt(0x1000);
        const module: Handle = @ptrFromInt(0x2000);
        var text_loads: u32 = 0;
        var file_loads: u32 = 0;
        var unloads: u32 = 0;

        fn getCurrent(out: *Handle) callconv(.c) c_int {
            out.* = context;
            return 0;
        }
        fn loadText(out: *Handle, text: *const anyopaque) callconv(.c) c_int {
            const string: [*:0]const u8 = @ptrCast(text);
            if (!std.mem.eql(u8, std.mem.span(string), ".version 7.0")) return 200;
            text_loads += 1;
            out.* = module;
            return 0;
        }
        fn loadFile(out: *Handle, path: [*:0]const u8) callconv(.c) c_int {
            if (!std.mem.eql(u8, std.mem.span(path), "kernels.fatbin")) return 301;
            file_loads += 1;
            out.* = module;
            return 0;
        }
        fn unload(handle: Handle) callconv(.c) c_int {
            if (handle != module) return 400;
            unloads += 1;
            return 0;
        }
    };
    var api: Api = undefined;
    api.cuCtxGetCurrent = Fake.getCurrent;
    api.cuModuleLoadData = Fake.loadText;
    api.cuModuleLoad = Fake.loadFile;
    api.cuModuleUnload = Fake.unload;

    try t.expectError(error.InvalidContext, loadModule(&api, null, .{ .file = "kernels.fatbin" }));
    try t.expectError(error.InvalidDeviceCode, loadModule(&api, Fake.context, .{ .file = "kernels.ptx" }));
    try t.expectEqual(Fake.module, try loadModule(&api, Fake.context, .{ .ptx = ".version 7.0" }));
    try t.expectEqual(Fake.module, try loadModule(&api, Fake.context, .{ .file = "kernels.fatbin" }));
    try t.expectError(error.DeviceCodeFileNotFound, loadModule(&api, Fake.context, .{ .file = "missing.cubin" }));
    try t.expectError(error.InvalidContext, unloadModule(&api, null, Fake.module));
    try unloadModule(&api, Fake.context, Fake.module);
    try t.expectEqual(@as(u32, 1), Fake.text_loads);
    try t.expectEqual(@as(u32, 1), Fake.file_loads);
    try t.expectEqual(@as(u32, 1), Fake.unloads);
}
