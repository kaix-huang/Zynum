// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! A caller-owned standalone device session. All buffer and plan tokens are
//! checked against the original device, allocation generation, type and extent.
//! Keep the session and its slot array at fixed addresses until close returns.
const std = @import("std");
const cuda = @import("../cuda/driver.zig");
const submission = @import("../cuda/submission.zig");
const Launch = @import("../launch.zig").Launch;
const Context = @import("context.zig").Context;
pub const Complex = @import("../plan/fft.zig").Complex;
pub const Error = cuda.Error || error{
    AlreadyOpen,
    Closed,
    MovedDevice,
    InvalidBuffer,
    WrongDevice,
    StaleBuffer,
    AliasingNotAllowed,
    SizeOverflow,
    DimensionMismatch,
    InvalidStride,
    InvalidShape,
    InvalidCoefficient,
    EmptyCoefficients,
    InvalidCsr,
    OutOfSlots,
    MemoryBudgetExceeded,
    UnsupportedLength,
    UnsupportedPrecision,
    BufferTooSmall,
    UnsupportedMode,
};

pub fn real(comptime T: type) void {
    if (T != f32 and T != f64) @compileError("expected f32 or f64");
}
/// The host may flush tiny operands even when the device consumes the
/// original bits. A plain bitCast-and-mask is folded back into a float
/// comparison by LLVM, so keep the scalar load in the integer domain.
fn bitsOf(x: anytype) @Int(.unsigned, @bitSizeOf(@TypeOf(x))) {
    const U = @Int(.unsigned, @bitSizeOf(@TypeOf(x)));
    const word: U = @bitCast(x);
    const integer: *const volatile U = &word;
    return integer.*;
}
pub inline fn isZero(x: anytype) bool {
    const T = @TypeOf(x);
    comptime real(T);
    return bitsOf(x) << 1 == 0;
}
pub inline fn isOne(x: anytype) bool {
    const T = @TypeOf(x);
    comptime real(T);
    const U = if (T == f32) u32 else u64;
    return bitsOf(x) == @as(U, @bitCast(@as(T, 1)));
}
pub fn add(a: usize, b: usize) Error!usize {
    return std.math.add(usize, a, b) catch error.SizeOverflow;
}
pub fn mul(a: usize, b: usize) Error!usize {
    return std.math.mul(usize, a, b) catch error.SizeOverflow;
}
pub fn ceil(n: u32, by: u32) u32 {
    return n / by + @as(u32, @intFromBool(n % by != 0));
}
pub fn blocks(n: usize) Error!u32 {
    if (n == 0) return error.InvalidShape;
    return std.math.cast(u32, 1 + (n - 1) / 256) orelse error.SizeOverflow;
}
/// Column-major span of a possibly padded matrix.
pub fn extent(m: u32, n: u32, ld: u32) Error!usize {
    if (m == 0 or n == 0) return 0;
    if (ld < m) return error.InvalidStride;
    return add(try mul(n - 1, ld), m);
}
pub fn batched(span: usize, stride: usize, batch: u32) Error!usize {
    if (batch == 0 or span == 0) return error.InvalidShape;
    if (batch > 1 and stride < span) return error.InvalidStride;
    return add(try mul(batch - 1, stride), span);
}
const Kind = enum { free, scalar32, scalar64, index, complex32, complex64, csr32, csr64, roots32, roots64, weights32, weights64 };
fn kind(comptime T: type) Kind {
    return switch (T) {
        f32 => .scalar32,
        f64 => .scalar64,
        u32 => .index,
        Complex(f32) => .complex32,
        Complex(f64) => .complex64,
        else => @compileError("device buffers hold f32, f64, u32 or gpu.Complex(T)"),
    };
}
pub const PlanKind = enum { csr, roots, weights };
fn planKind(comptime T: type, comptime family: PlanKind) Kind {
    comptime real(T);
    return switch (family) {
        .csr => if (T == f32) .csr32 else .csr64,
        .roots => if (T == f32) .roots32 else .roots64,
        .weights => if (T == f32) .weights32 else .weights64,
    };
}
/// Internal metadata of a validated immutable upload. Never trust a user
/// editable plan's description when computing a device address or grid.
pub const Geometry = struct {
    sizes: [3]u32 = .{ 0, 0, 0 },
    offsets: [2]usize = .{ 0, 0 },
    nonuniform: bool = false,
};
/// Reserve one slot for each buffer or prepared plan owned at the same time.
/// Its contents belong to the session after open.
pub const Slot = struct {
    address: u64 = 0,
    bytes: usize = 0,
    generation: u64 = 0,
    kind: Kind = .free,
    geometry: Geometry = .{},
};
pub const Token = struct {
    owner: *const Device,
    session: u64,
    index: usize,
    generation: u64,
};
pub fn Buffer(comptime T: type) type {
    _ = comptime kind(T);
    return struct {
        pub const Element = T;
        token: Token,
        offset: usize,
        len: usize,
        pub fn slice(self: @This(), first: usize, end: usize) Error!@This() {
            if (first > end or end > self.len) return error.InvalidBuffer;
            return .{ .token = self.token, .offset = try add(self.offset, first), .len = end - first };
        }
    };
}
pub const Region = struct {
    address: u64,
    bytes: usize,
    pub fn disjoint(a: Region, b: Region) Error!void {
        if (a.bytes == 0 or b.bytes == 0) return;
        if (if (a.address <= b.address) b.address - a.address < a.bytes else a.address - b.address < b.bytes) return error.AliasingNotAllowed;
    }
};
pub fn mutuallyDisjoint(items: []const Region) Error!void {
    for (items, 0..) |a, i| for (items[i + 1 ..]) |b| try a.disjoint(b);
}
pub const Options = struct {
    /// Index in the visible-device list. No process-wide default is selected.
    ordinal: u32,
    /// Legacy spelling for a trusted, NUL-terminated PTX image.
    ptx: ?[:0]const u8 = null,
    /// Preferred typed image input. Set exactly one of image and ptx.
    image: ?submission.Image = null,
    /// Caller-supplied accounting table, not shared with any other device.
    slots: []Slot,
    /// Maximum total bytes of explicit buffers and plans. Driver-private
    /// context, module and JIT resources are independent of this budget.
    byte_limit: usize,

    fn selectImage(self: Options) Error!submission.Image {
        if (self.image) |image| {
            if (self.ptx != null) return error.InvalidImage;
            return image;
        }
        if (self.ptx) |ptx| return .{ .ptx = ptx };
        return error.InvalidImage;
    }
};
pub const Info = struct { ordinal: u32, compute_capability: u32, driver_version: u32, bytes_in_use: usize, live_allocations: usize };

// Only a sequence number is shared. No device pointer, context, selection
// or resource outlives the owning session. A reused stack address and a
// fresh zero-initialized Device must never resurrect earlier allocations.
var last_session = std.atomic.Value(u64).init(0);
fn newSession() Error!u64 {
    var current = last_session.load(.monotonic);
    while (current != std.math.maxInt(u64)) {
        current = last_session.cmpxchgWeak(current, current + 1, .monotonic, .monotonic) orelse return current + 1;
    }
    return error.SizeOverflow;
}
pub const Device = struct {
    owner: ?*const Device = null,
    session: u64 = 0,
    ctx: Context = undefined,
    binding: submission.Binding = undefined,
    slots: []Slot = &.{},
    generation: u64 = 0,
    ordinal: u32 = 0,
    limit: usize = 0,
    used: usize = 0,
    live: usize = 0,

    pub fn open(self: *Device, options: Options) Error!void {
        if (self.owner != null) return error.AlreadyOpen;
        if (options.slots.len == 0) return error.OutOfSlots;
        if (options.byte_limit == 0) return error.MemoryBudgetExceeded;
        const image = try options.selectImage();
        try image.validate();
        const image_bytes = switch (image) {
            .ptx => |text| text,
            .file => |path| path,
        };
        const table = Region{ .address = @intFromPtr(options.slots.ptr), .bytes = try mul(options.slots.len, @sizeOf(Slot)) };
        try table.disjoint(.{ .address = @intFromPtr(self), .bytes = @sizeOf(Device) });
        try table.disjoint(.{ .address = @intFromPtr(image_bytes.ptr), .bytes = try add(image_bytes.len, 1) });
        var ctx = try Context.init(options.ordinal);
        errdefer ctx.deinit(@as([]const Slot, &.{})) catch {};
        if (ctx.sm < 80) return error.UnsupportedDevice;
        const mod = try submission.loadModule(&ctx.driver.api, ctx.context, image);
        const binding = try submission.Binding.bind(&ctx.driver.api, ctx.context, ctx.stream, mod);
        const session = try newSession();
        @memset(options.slots, .{});
        self.* = .{ .owner = self, .ctx = ctx, .binding = binding, .ordinal = options.ordinal, .limit = options.byte_limit, .slots = options.slots, .session = session };
    }
    pub fn check(self: *const Device) Error!void {
        const object = self.owner orelse return error.Closed;
        if (object != self) return error.MovedDevice;
    }
    pub fn info(self: *const Device) Error!Info {
        try self.check();
        return .{ .ordinal = self.ordinal, .compute_capability = self.ctx.sm, .driver_version = @intCast(self.ctx.version), .bytes_in_use = self.used, .live_allocations = self.live };
    }
    pub const CudaBorrow = struct {
        api: *const cuda.Api,
        context: cuda.Handle,
        stream: cuda.Handle,
    };

    /// Borrow the current session's CUDA handles for explicit low-level
    /// calls. Keep the Device and its buffers live through completion.
    /// The returned handles grant no ownership or permission to destroy
    /// resources. Restore the owning context before further Device calls.
    pub fn borrowCuda(self: *const Device) Error!CudaBorrow {
        try self.check();
        try self.ctx.validate();
        return .{
            .api = &self.ctx.driver.api,
            .context = self.ctx.context,
            .stream = self.ctx.stream,
        };
    }

    pub fn synchronize(self: *Device) Error!void {
        try self.check();
        try self.ctx.sync();
    }
    /// Drain outstanding work and revoke every token. The owned CUDA
    /// context releases its allocations even if stream completion failed.
    pub fn close(self: *Device) Error!void {
        try self.check();
        const outcome = self.ctx.deinit(self.slots);
        // An out-of-order close must leave the session intact for retry.
        if (self.ctx.context != null) return outcome;
        @memset(self.slots, .{});
        self.* = .{};
        try outcome;
    }
    fn reserve(self: *Device, tag: Kind, count: usize, geometry: Geometry) Error!Token {
        try self.check();
        const bytes = @max(count, 1);
        if (bytes > self.limit - self.used) return error.MemoryBudgetExceeded;
        if (self.generation == std.math.maxInt(u64)) return error.SizeOverflow;
        const i = for (self.slots, 0..) |slot, i| {
            if (slot.kind == .free) break i;
        } else return error.OutOfSlots;
        const address = try self.ctx.alloc(bytes);
        self.generation += 1;
        self.slots[i] = .{ .address = address, .bytes = bytes, .generation = self.generation, .kind = tag, .geometry = geometry };
        self.used += bytes;
        self.live += 1;
        return .{ .owner = self, .session = self.session, .index = i, .generation = self.generation };
    }
    fn find(self: *const Device, token: Token, tag: Kind) Error!*const Slot {
        try self.check();
        if (self != token.owner) return error.WrongDevice;
        if (token.session != self.session or token.index >= self.slots.len) return error.StaleBuffer;
        const s = &self.slots[token.index];
        if (s.kind == .free or s.generation != token.generation) return error.StaleBuffer;
        if (s.kind != tag) return error.InvalidBuffer;
        return s;
    }
    pub fn alloc(self: *Device, comptime T: type, len: usize) Error!Buffer(T) {
        const token = try self.reserve(comptime kind(T), try mul(len, @sizeOf(T)), .{});
        return .{ .token = token, .offset = 0, .len = len };
    }
    fn release(self: *Device, token: Token, tag: Kind) Error!void {
        const s = try self.find(token, tag);
        try self.ctx.free(s.address);
        self.used -= s.bytes;
        self.live -= 1;
        self.slots[token.index] = .{};
    }
    pub fn free(self: *Device, buffer: anytype) Error!void {
        const T = @TypeOf(buffer).Element;
        const r = try self.region(T, buffer, buffer.len);
        const s = &self.slots[buffer.token.index];
        if (buffer.offset != 0 or @max(1, r.bytes) != s.bytes) return error.InvalidBuffer;
        try self.release(buffer.token, comptime kind(T));
    }
    pub fn region(self: *const Device, comptime T: type, buffer: Buffer(T), needed: usize) Error!Region {
        const s = try self.find(buffer.token, comptime kind(T));
        const total = s.bytes / @sizeOf(T);
        if (buffer.offset > total or buffer.len > total - buffer.offset) return error.InvalidBuffer;
        if (needed > buffer.len) return error.BufferTooSmall;
        const first = try mul(buffer.offset, @sizeOf(T));
        return .{ .address = try add(s.address, first), .bytes = try mul(needed, @sizeOf(T)) };
    }
    fn protect(self: *Device, host: Region) Error!void {
        try host.disjoint(.{ .address = @intFromPtr(self), .bytes = @sizeOf(Device) });
        try host.disjoint(.{ .address = @intFromPtr(self.slots.ptr), .bytes = try mul(self.slots.len, @sizeOf(Slot)) });
    }
    /// Host transfers are blocking. Only a matching full view is accepted.
    pub fn write(self: *Device, buffer: anytype, host: []const @TypeOf(buffer).Element) Error!void {
        if (buffer.len != host.len) return error.DimensionMismatch;
        const r = try self.region(@TypeOf(buffer).Element, buffer, host.len);
        try self.protect(.{ .address = @intFromPtr(host.ptr), .bytes = r.bytes });
        try self.ctx.upload(r.address, std.mem.sliceAsBytes(host));
    }
    pub fn read(self: *Device, buffer: anytype, host: []@TypeOf(buffer).Element) Error!void {
        if (buffer.len != host.len) return error.DimensionMismatch;
        const r = try self.region(@TypeOf(buffer).Element, buffer, host.len);
        try self.protect(.{ .address = @intFromPtr(host.ptr), .bytes = r.bytes });
        try self.ctx.download(r.address, std.mem.sliceAsBytes(host));
    }
};

pub fn launch(self: *Device, comptime name: [:0]const u8, grid: [3]u32, threads: u32, args: anytype) Error!void {
    try self.check();
    const geometry: Launch = .{ .grid = grid, .threads = threads };
    try self.binding.launch(&self.ctx.driver.api, name, geometry, args);
}

/// Opaque plans are uploaded once. No mutable data buffer can address their
/// structural indices, regardless of forged slices or a stale generation.
pub fn uploadPlan(d: *Device, comptime T: type, comptime family: PlanKind, geometry: Geometry, parts: []const []const u8) Error!Token {
    var bytes: usize = 0;
    for (parts) |p| {
        try d.protect(.{ .address = @intFromPtr(p.ptr), .bytes = p.len });
        bytes = try add(bytes, p.len);
    }
    const tag = comptime planKind(T, family);
    const token = try d.reserve(tag, bytes, geometry);
    errdefer d.release(token, tag) catch {};
    var dst = d.slots[token.index].address;
    for (parts) |p| {
        try d.ctx.upload(dst, p);
        dst = try add(dst, p.len);
    }
    return token;
}
pub fn plan(d: *const Device, comptime T: type, comptime family: PlanKind, token: Token) Error!*const Slot {
    return d.find(token, comptime planKind(T, family));
}
pub fn releasePlan(d: *Device, comptime T: type, comptime family: PlanKind, token: Token) Error!void {
    return d.release(token, comptime planKind(T, family));
}

test "standalone image selection accepts exactly one spelling" {
    const t = std.testing;
    var slots: [1]Slot = undefined;
    const options = Options{ .ordinal = 0, .slots = &slots, .byte_limit = 1 };
    try t.expectError(error.InvalidImage, options.selectImage());
    var legacy = options;
    legacy.ptx = "test PTX";
    try t.expectEqualStrings("test PTX", (try legacy.selectImage()).ptx);
    var file = options;
    file.image = .{ .file = "kernels.fatbin" };
    try t.expectEqualStrings("kernels.fatbin", (try file.selectImage()).file);
    file.ptx = "test PTX";
    try t.expectError(error.InvalidImage, file.selectImage());
}
