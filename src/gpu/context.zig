// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! A standalone CUDA context owned by the calling thread. The explicit
//! context remains current until deinit. Close nested contexts in LIFO order.
const std = @import("std");
const cuda = @import("driver.zig");
const check = cuda.check;
const Handle = cuda.Handle;
pub const Context = struct {
    driver: cuda.Driver,
    context: Handle,
    thread: std.Thread.Id,
    stream: Handle,
    device: c_int,
    version: c_int,
    sm: u32,
    grid_limit: [3]u32,

    pub fn init(ordinal: u32) cuda.Error!Context {
        const d = std.math.cast(c_int, ordinal) orelse return error.InvalidDevice;
        var drv = try cuda.Driver.open();
        errdefer drv.close();
        const api = &drv.api;
        var count: c_int = 0;
        try check(api.cuDeviceGetCount(&count));
        if (count <= 0) return error.NoDevice;
        if (d >= count) return error.InvalidDevice;
        var device: c_int = 0;
        try check(api.cuDeviceGet(&device, d));
        var version: c_int = 0;
        try check(api.cuDriverGetVersion(&version));
        // CU_DEVICE_ATTRIBUTE_{COMPUTE_CAPABILITY_MAJOR,MINOR,MAX_GRID_DIM_*}.
        var attrs: [5]u32 = undefined;
        for ([_]c_int{ 75, 76, 5, 6, 7 }, 0..) |id, i| {
            var value: c_int = 0;
            try check(api.cuDeviceGetAttribute(&value, id, device));
            attrs[i] = std.math.cast(u32, value) orelse return error.InvalidDevice;
        }
        if (attrs[0] > 100 or attrs[1] > 9) return error.InvalidDevice;
        var ctx: Handle = null;
        try check(api.cuCtxCreate_v2(&ctx, 0, device));
        errdefer _ = api.cuCtxDestroy_v2(ctx);
        var stream: Handle = null;
        try check(api.cuStreamCreate(&stream, 1)); // CU_STREAM_NON_BLOCKING
        return .{ .driver = drv, .context = ctx, .thread = std.Thread.getCurrentId(), .stream = stream, .device = device, .version = version, .sm = attrs[0] * 10 + attrs[1], .grid_limit = attrs[2..5].* };
    }
    pub fn validate(self: *const Context) cuda.Error!void {
        var current: Handle = null;
        try check(self.driver.api.cuCtxGetCurrent(&current));
        if (self.context == null or current != self.context) return error.InvalidContext;
    }
    pub fn sync(self: *const Context) cuda.Error!void {
        try self.validate();
        try check(self.driver.api.cuStreamSynchronize(self.stream));
    }
    pub fn deinit(self: *Context, slots: anytype) cuda.Error!void {
        if (self.thread != std.Thread.getCurrentId() or self.context == null) return error.InvalidContext;
        const api = &self.driver.api;
        var current: Handle = null;
        const query = api.cuCtxGetCurrent(&current);
        if (query == 0 and current != self.context) return error.InvalidContext;
        // The query itself may report an earlier asynchronous failure.
        // If so, avoid stream calls on an unknown current context. Destroying
        // the owned context by handle also releases its stream and buffers.
        const stream_result = if (query == 0) api.cuStreamSynchronize(self.stream) else 0;
        // Explicitly pair each allocation with a free even on an early
        // application exit. Continue cleanup after the first failure.
        var free_result: c_int = 0;
        if (query == 0) {
            for (slots) |slot| {
                if (slot.address == 0) continue;
                const result = api.cuMemFree_v2(slot.address);
                if (free_result == 0) free_result = result;
            }
        }
        const remove_result = if (query == 0) api.cuStreamDestroy_v2(self.stream) else 0;
        const context_result = api.cuCtxDestroy_v2(self.context);
        self.driver.close();
        self.context = null;
        try check(query);
        try check(stream_result);
        try check(free_result);
        try check(remove_result);
        try check(context_result);
    }
    pub fn load(self: *const Context, ptx: [:0]const u8) cuda.Error!Handle {
        try self.validate();
        if (ptx.len == 0 or std.mem.indexOfScalar(u8, ptx, 0) != null) return error.InvalidDeviceCode;
        var module: Handle = null;
        try check(self.driver.api.cuModuleLoadData(&module, ptx.ptr));
        return module;
    }
    pub fn function(self: *const Context, module: Handle, name: [:0]const u8) cuda.Error!Handle {
        var result: Handle = null;
        try check(self.driver.api.cuModuleGetFunction(&result, module, name));
        return result;
    }
    pub fn alloc(self: *const Context, byte_count: usize) cuda.Error!u64 {
        try self.validate();
        var ptr: u64 = 0;
        try check(self.driver.api.cuMemAlloc_v2(&ptr, byte_count));
        return ptr;
    }
    pub fn free(self: *const Context, address: u64) cuda.Error!void {
        try self.sync();
        try check(self.driver.api.cuMemFree_v2(address));
    }
    pub fn upload(self: *const Context, address: u64, bytes: []const u8) cuda.Error!void {
        try self.sync();
        if (bytes.len == 0) return;
        try check(self.driver.api.cuMemcpyHtoD_v2(address, bytes.ptr, bytes.len));
        // A pageable host copy can return after staging. Ensure that this
        // transfer has completed before launching on the non-blocking stream.
        try check(self.driver.api.cuCtxSynchronize());
    }
    pub fn download(self: *const Context, address: u64, bytes: []u8) cuda.Error!void {
        try self.sync();
        if (bytes.len == 0) return;
        try check(self.driver.api.cuMemcpyDtoH_v2(bytes.ptr, address, bytes.len));
    }
};
