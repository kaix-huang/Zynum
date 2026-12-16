// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Host-only GEMM planning for the optional Heteris device KernelABI.
const std = @import("std");
// A C caller receives status codes for invalid input. Keep internal
// safety traps independent of the Zig diagnostic and I/O runtime.
pub const panic = std.debug.no_panic;

const math = std.math;
const plan = @import("zynum-gemm-plan");
const c = @import("zynum-device-gemm-c");
const Desc = c.zynum_device_gemm_desc_v1;
const Manifest = c.heteris_kernel_manifest_v1;
const Invocation = c.heteris_kernel_invocation_v1;
const Arg = c.heteris_kernel_arg_v1;
const Status = c.zynum_device_gemm_status;
const no_binding = c.HETERIS_KERNEL_NO_BINDING;

const bits = plan.scalar.bitsOf;

fn isZero(comptime T: type, raw: u64) bool {
    const sign: u64 = 1 << (@bitSizeOf(T) - 1);
    return raw & ~sign == 0;
}

const Range = struct {
    lo: usize,
    hi: usize,

    fn init(address: usize, comptime T: type, count: usize) ?Range {
        if (count == 0) return .{ .lo = 0, .hi = 0 };
        if (address == 0 or address % @alignOf(T) != 0) return null;
        const len = math.mul(usize, count, @sizeOf(T)) catch return null;
        const end = math.add(usize, address, len) catch return null;
        return .{ .lo = address, .hi = end };
    }

    fn overlaps(a: Range, b: Range) bool {
        return a.lo < b.hi and b.lo < a.hi;
    }
};

fn extent(comptime T: type, rows: u32, columns: u32, ld: u32) ?u64 {
    if (rows == 0 or columns == 0) return 0;
    const elements = @as(u64, columns - 1) * ld + rows;
    return math.mul(u64, elements, @sizeOf(T)) catch null;
}

// Heteris accepts a dense list of unique resources. The inputs may
// share one read-only binding. C always names a separate resource.
fn validBindings(bindings: [3]u32, active: bool) bool {
    const a, const b, const out = bindings;
    if (!active) return out == 0;
    const count: u32 = if (a == b) 2 else 3;
    return a < count and b < count and out < count and out != a and out != b;
}

fn validAlignment(comptime T: type, alignment: u32) bool {
    return alignment >= @sizeOf(T) and math.isPowerOfTwo(alignment);
}

fn param(kind: u32, alignment: u32) c.heteris_kernel_param_v1 {
    return .{ .kind = kind, .alignment = alignment };
}
fn value(raw: u64) Arg {
    return .{ .binding = no_binding, .reserved = 0, .value = raw, .bytes = 0 };
}
fn buffer(binding: u32, offset: u64, len: u64) Arg {
    return .{ .binding = binding, .reserved = 0, .value = offset, .bytes = len };
}

const Spans = struct { a: u64, b: u64, c: u64 };

fn validate(comptime T: type, d: Desc, layout: plan.Layout, active: bool, spans: *Spans) Status {
    if (!validBindings(d.bindings, active) or !validAlignment(T, d.alignment[2]))
        return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT;
    if (d.ldc < d.m) return c.ZYNUM_DEVICE_GEMM_VIEW_INVALID;
    spans.* = .{ .a = 0, .b = 0, .c = extent(T, d.m, d.n, d.ldc) orelse return c.ZYNUM_DEVICE_GEMM_OVERFLOW };
    if (spans.c > d.c_bytes) return c.ZYNUM_DEVICE_GEMM_VIEW_INVALID;
    if (active) {
        if (d.multiprocessors == 0 or !validAlignment(T, d.alignment[0]) or !validAlignment(T, d.alignment[1]))
            return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT;
        const left = layout.left(d.m, d.k);
        const right = layout.right(d.n, d.k);
        if (d.lda < left.rows or d.ldb < right.rows) return c.ZYNUM_DEVICE_GEMM_VIEW_INVALID;
        spans.a = extent(T, left.rows, left.columns, d.lda) orelse return c.ZYNUM_DEVICE_GEMM_OVERFLOW;
        spans.b = extent(T, right.rows, right.columns, d.ldb) orelse return c.ZYNUM_DEVICE_GEMM_OVERFLOW;
    }
    return c.ZYNUM_DEVICE_GEMM_OK;
}

fn outputKind(comptime T: type, d: Desc, beta: u64, span: u64) u32 {
    return if (isZero(T, beta) and (d.n == 1 or d.ldc == d.m) and span == d.c_bytes)
        c.HETERIS_KERNEL_OVERWRITE
    else
        c.HETERIS_KERNEL_READ_WRITE;
}

fn initManifest(descriptor: *Manifest, comptime name: []const u8, threads: u32, policy: u32, count: u32) void {
    @memset(std.mem.asBytes(descriptor), 0);
    descriptor.abi_version = c.HETERIS_KERNEL_ABI_VERSION;
    descriptor.struct_size = @sizeOf(Manifest);
    descriptor.param_count = count;
    descriptor.policy = policy;
    descriptor.min_sm = 80;
    descriptor.block = .{ threads, 1, 1 };
    @memcpy(descriptor.symbol[0..name.len], name);
}

fn initInvocation(invocation: *Invocation, grid: [3]u32) void {
    @memset(std.mem.asBytes(invocation), 0);
    invocation.abi_version = c.HETERIS_KERNEL_ABI_VERSION;
    invocation.struct_size = @sizeOf(Invocation);
    invocation.grid = grid;
}

fn build(
    comptime T: type,
    comptime layout: plan.Layout,
    desc_ptr: ?*align(1) const Desc,
    alpha: T,
    beta: T,
    manifest: ?*align(1) Manifest,
    invocations: ?[*]align(1) Invocation,
    capacity: u32,
    count: ?*align(1) u32,
) Status {
    const fields = [_]Range{
        Range.init(@intFromPtr(desc_ptr), Desc, 1) orelse return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT,
        Range.init(@intFromPtr(manifest), Manifest, 1) orelse return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT,
        Range.init(@intFromPtr(invocations), Invocation, capacity) orelse return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT,
        Range.init(@intFromPtr(count), u32, 1) orelse return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT,
    };
    for (fields, 0..) |first, i| {
        for (fields[i + 1 ..]) |second| {
            if (first.overlaps(second)) return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT;
        }
    }
    const d = desc_ptr.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_GEMM_ABI_VERSION or d.struct_size != @sizeOf(Desc))
        return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT;
    const accumulation: plan.Accumulation = switch (d.policy) {
        c.ZYNUM_DEVICE_GEMM_ORDERED_FMA => .ordered_fma,
        c.ZYNUM_DEVICE_GEMM_FP64_MMA => if (T == f64 and layout == .nn) .fp64_mma else return c.ZYNUM_DEVICE_GEMM_UNSUPPORTED,
        else => return c.ZYNUM_DEVICE_GEMM_UNSUPPORTED,
    };
    const alpha_bits = bits(alpha);
    const beta_bits = bits(beta);
    const active = d.k != 0 and !isZero(T, alpha_bits);
    if (d.m == 0 or d.n == 0 or (!active and beta_bits == bits(@as(T, 1)))) {
        count.?.* = 0;
        return c.ZYNUM_DEVICE_GEMM_OK;
    }
    var spans: Spans = undefined;
    const status = validate(T, d, layout, active, &spans);
    if (status != c.ZYNUM_DEVICE_GEMM_OK) return status;
    const variant: plan.Variant = if (active or layout != .nn)
        plan.select(T, .{
            .m = d.m,
            .n = d.n,
            .k = d.k,
            .lda = d.lda,
            .ldb = d.ldb,
            .ldc = d.ldc,
            .layout = layout,
            .accumulation = accumulation,
        }, d.alignment[0], d.alignment[1], d.multiprocessors) catch return c.ZYNUM_DEVICE_GEMM_UNSUPPORTED
    else if (T == f32) .simt32 else .simt64;
    switch (variant) {
        inline else => |v| return emit(T, v, d, active, alpha_bits, beta_bits, spans.a, spans.c, manifest.?, invocations, capacity, count.?),
    }
}

fn emit(
    comptime T: type,
    comptime variant: plan.Variant,
    d: Desc,
    active: bool,
    alpha: u64,
    beta: u64,
    a_bytes: u64,
    c_bytes: u64,
    manifest: *align(1) Manifest,
    invocations: ?[*]align(1) Invocation,
    capacity: u32,
    count: *align(1) u32,
) Status {
    const kernel = variant.kernel();
    if (comptime kernel.scalar != T) return c.ZYNUM_DEVICE_GEMM_UNSUPPORTED;
    const tile = kernel.tile;
    // Slices cover Y. X must fit a single CUDA launch even for a size query.
    if (tile.grid(d.m, 1)[0] > math.maxInt(i32)) return c.ZYNUM_DEVICE_GEMM_UNSUPPORTED;
    const required = tile.sliceCount(d.n);
    if (capacity < required) {
        count.* = required;
        return c.ZYNUM_DEVICE_GEMM_INSUFFICIENT_CAPACITY;
    }
    const operand_alignment = if (comptime variant.needsAlignedInputs()) plan.aligned_copy_bytes else @sizeOf(T);
    const output_kind = outputKind(T, d, beta, c_bytes);
    const scalar_kind = if (T == f32) c.HETERIS_KERNEL_F32 else c.HETERIS_KERNEL_F64;
    const descriptor: *Manifest = @alignCast(manifest);
    initManifest(descriptor, kernel.name, tile.threads, d.policy, 11);
    descriptor.params[0] = param(c.HETERIS_KERNEL_READ, operand_alignment);
    descriptor.params[1] = param(c.HETERIS_KERNEL_READ, operand_alignment);
    descriptor.params[2] = param(output_kind, @sizeOf(T));
    for (descriptor.params[3..9]) |*p| p.* = param(c.HETERIS_KERNEL_U32, 4);
    descriptor.params[9] = param(scalar_kind, @sizeOf(T));
    descriptor.params[10] = descriptor.params[9];

    // All spans were checked at the original dimensions before writing any
    // output. A submatrix's end is bounded by that validated full extent.
    for (0..required) |i| {
        const part = tile.slice(d.m, d.n, @intCast(i));
        const cols = part.columns;
        const invocation: *Invocation = @alignCast(&invocations.?[i]);
        initInvocation(invocation, part.grid);
        const right = variant.layout().right(cols, d.k);
        invocation.args[0] = if (active) buffer(d.bindings[0], 0, a_bytes) else value(0);
        invocation.args[1] = if (active) buffer(d.bindings[1], part.byteOffset(T, variant.layout().rightStep(d.ldb)), extent(T, right.rows, right.columns, d.ldb).?) else value(0);
        invocation.args[2] = buffer(d.bindings[2], part.byteOffset(T, d.ldc), extent(T, d.m, cols, d.ldc).?);
        invocation.args[3..11].* = .{
            value(d.m), value(cols), value(d.k), value(d.lda), value(d.ldb), value(d.ldc), value(alpha), value(beta),
        };
    }
    count.* = required;
    return c.ZYNUM_DEVICE_GEMM_OK;
}

export fn zynum_device_gemm_f32_v1(d: ?*align(1) const Desc, alpha: f32, beta: f32, manifest: ?*align(1) Manifest, invocations: ?[*]align(1) Invocation, capacity: u32, count: ?*align(1) u32) Status {
    return build(f32, .nn, d, alpha, beta, manifest, invocations, capacity, count);
}

export fn zynum_device_gemm_f64_v1(d: ?*align(1) const Desc, alpha: f64, beta: f64, manifest: ?*align(1) Manifest, invocations: ?[*]align(1) Invocation, capacity: u32, count: ?*align(1) u32) Status {
    return build(f64, .nn, d, alpha, beta, manifest, invocations, capacity, count);
}

export fn zynum_device_gemm_tn_f64_v1(d: ?*align(1) const Desc, alpha: f64, beta: f64, manifest: ?*align(1) Manifest, invocations: ?[*]align(1) Invocation, capacity: u32, count: ?*align(1) u32) Status {
    return build(f64, .tn, d, alpha, beta, manifest, invocations, capacity, count);
}
export fn zynum_device_gemm_nt_f64_v1(d: ?*align(1) const Desc, alpha: f64, beta: f64, manifest: ?*align(1) Manifest, invocations: ?[*]align(1) Invocation, capacity: u32, count: ?*align(1) u32) Status {
    return build(f64, .nt, d, alpha, beta, manifest, invocations, capacity, count);
}
const SplitPlan = c.zynum_device_gemm_split_plan_v1;

export fn zynum_device_gemm_nt_split_f64_v1(desc_ptr: ?*align(1) const Desc, alpha: f64, beta: f64, out: ?*align(1) SplitPlan) Status {
    const src = Range.init(@intFromPtr(desc_ptr), Desc, 1) orelse return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT;
    const dest = Range.init(@intFromPtr(out), SplitPlan, 1) orelse return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT;
    if (src.overlaps(dest)) return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT;
    const d = desc_ptr.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_GEMM_ABI_VERSION or d.struct_size != @sizeOf(Desc))
        return c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT;
    if (d.policy != c.ZYNUM_DEVICE_GEMM_FP64_SPLIT or plan.scalar.isZero(alpha)) return c.ZYNUM_DEVICE_GEMM_UNSUPPORTED;
    const Split = plan.Split;
    const config = Split.init(d.m, d.n, d.k) orelse return c.ZYNUM_DEVICE_GEMM_UNSUPPORTED;
    var spans: Spans = undefined;
    const status = validate(f64, d, .nt, true, &spans);
    if (status != c.ZYNUM_DEVICE_GEMM_OK) return status;

    const binding: u32 = if (d.bindings[0] == d.bindings[1]) 2 else 3;
    const bytes = @as(u64, config.workspace_len) * @sizeOf(f64);
    const workspace = buffer(binding, 0, bytes);

    // Validation is complete. Write directly to the caller's aligned
    // storage so even a debug C consumer needs no Zig stack probe.
    const result: *SplitPlan = @alignCast(out.?);
    result.workspace_bytes = bytes;
    result.workspace_binding = binding;
    result.workspace_alignment = 8;
    result.parts = config.parts;
    result.reserved = 0;

    const partials = &result.partials;
    switch (config.width) {
        inline else => |width| initManifest(partials, width.name(), Split.threads, d.policy, 9),
    }
    partials.params[0] = param(c.HETERIS_KERNEL_READ, 8);
    partials.params[1] = partials.params[0];
    partials.params[2] = param(c.HETERIS_KERNEL_OVERWRITE, 8);
    for (partials.params[3..9]) |*p| p.* = param(c.HETERIS_KERNEL_U32, 4);
    const first = &result.partials_call;
    initInvocation(first, config.partial_grid);
    first.args[0..9].* = .{
        buffer(d.bindings[0], 0, spans.a), buffer(d.bindings[1], 0, spans.b), workspace,
        value(d.m),                        value(d.n),                        value(d.k),
        value(d.lda),                      value(d.ldb),                      value(config.parts),
    };

    const merge = &result.merge;
    initManifest(merge, Split.merge, Split.merge_threads, d.policy, 8);
    merge.params[0] = param(c.HETERIS_KERNEL_READ, 8);
    merge.params[1] = param(outputKind(f64, d, bits(beta), spans.c), 8);
    for (merge.params[2..6]) |*p| p.* = param(c.HETERIS_KERNEL_U32, 4);
    merge.params[6] = param(c.HETERIS_KERNEL_F64, 8);
    merge.params[7] = merge.params[6];
    const last = &result.merge_call;
    initInvocation(last, config.merge_grid);
    last.args[0..8].* = .{
        workspace,          buffer(d.bindings[2], 0, spans.c),
        value(d.m),         value(d.n),
        value(d.ldc),       value(config.parts),
        value(bits(alpha)), value(bits(beta)),
    };

    return c.ZYNUM_DEVICE_GEMM_OK;
}

fn fixture() Desc {
    return .{
        .abi_version = c.ZYNUM_DEVICE_GEMM_ABI_VERSION,
        .struct_size = @sizeOf(Desc),
        .m = 1,
        .n = 65535 * 16 + 3,
        .k = 1,
        .lda = 1,
        .ldb = 3,
        .ldc = 1,
        .policy = c.ZYNUM_DEVICE_GEMM_FP64_MMA,
        .multiprocessors = 108,
        .bindings = .{ 0, 0, 1 },
        .alignment = .{ 8, 8, 8 },
        .c_bytes = (65535 * 16 + 3) * 8,
    };
}

test "device GEMM split preserves exact overwrite coverage and typed bytes" {
    const t = std.testing;
    var d = fixture();
    var manifest: Manifest = std.mem.zeroes(Manifest);
    var invocations: [3]Invocation = @splat(std.mem.zeroes(Invocation));
    var count: u32 = 0;
    const first: u64 = 65535 * 16;
    const zero = invocations[0];
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_INSUFFICIENT_CAPACITY, zynum_device_gemm_f64_v1(&d, 1, -0.0, &manifest, &invocations, 1, &count));
    try t.expectEqual(@as(u32, 2), count);
    try t.expectEqual(@as(u32, 0), manifest.abi_version);
    try t.expectEqualDeep(zero, invocations[0]);
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OK, zynum_device_gemm_f64_v1(&d, 1, -0.0, &manifest, &invocations, 3, &count));
    try t.expectEqualStrings("zynum_gemm_nn_f64_mma_8_16", std.mem.sliceTo(&manifest.symbol, 0));
    try t.expectEqual([3]u32{ 32, 1, 1 }, manifest.block);
    try t.expectEqual(c.HETERIS_KERNEL_OVERWRITE, manifest.params[2].kind);
    try t.expectEqual([3]u32{ 1, 65535, 1 }, invocations[0].grid);
    try t.expectEqual([3]u32{ 1, 1, 1 }, invocations[1].grid);
    try t.expectEqualDeep(buffer(0, 0, 8), invocations[1].args[0]);
    try t.expectEqualDeep(buffer(0, first * 3 * 8, 7 * 8), invocations[1].args[1]);
    try t.expectEqualDeep(buffer(1, 0, first * 8), invocations[0].args[2]);
    try t.expectEqualDeep(buffer(1, first * 8, 3 * 8), invocations[1].args[2]);
    try t.expectEqualDeep(value(3), invocations[1].args[4]);
    try t.expectEqualDeep(value(0x8000000000000000), invocations[1].args[10]);
    try t.expectEqualDeep(zero, invocations[2]);
    d.c_bytes += 8;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OK, zynum_device_gemm_f64_v1(&d, 1, -0.0, &manifest, &invocations, 3, &count));
    try t.expectEqual(c.HETERIS_KERNEL_READ_WRITE, manifest.params[2].kind);
    d.ldc = 2;
    d.c_bytes = @as(u64, d.n) * 2 * 8;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OK, zynum_device_gemm_f64_v1(&d, 1, 0, &manifest, &invocations, 3, &count));
    try t.expectEqual(c.HETERIS_KERNEL_READ_WRITE, manifest.params[2].kind);
    try t.expectEqualDeep(buffer(1, first * 2 * 8, 5 * 8), invocations[1].args[2]);
}

test "device GEMM streamed MMA accepts scalar strides and shares the standalone grid" {
    const t = std.testing;
    var d = fixture();
    d.m = 703;
    d.n = 769;
    d.k = 39;
    d.lda = d.m;
    d.ldb = d.k;
    d.ldc = d.m + 2;
    d.c_bytes = @as(u64, d.ldc) * d.n * @sizeOf(f64);
    var manifest: Manifest = undefined;
    var invocations: [1]Invocation = undefined;
    var count: u32 = 0;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OK, zynum_device_gemm_f64_v1(&d, 0.75, 0.5, &manifest, &invocations, 1, &count));
    try t.expectEqual(@as(u32, 1), count);
    try t.expectEqualStrings("zynum_gemm_nn_f64_mma_stream_32_32", std.mem.sliceTo(&manifest.symbol, 0));
    try t.expectEqual([3]u32{ 128, 1, 1 }, manifest.block);
    try t.expectEqual([3]u32{ 22, 25, 1 }, invocations[0].grid);
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_FP64_MMA, manifest.policy);
    for (manifest.params[0..3]) |binding| try t.expectEqual(@as(u32, 8), binding.alignment);
    try t.expectEqual(c.HETERIS_KERNEL_READ_WRITE, manifest.params[2].kind);
}

test "device GEMM inactive products retain policy and null logical inputs" {
    const t = std.testing;
    var d = fixture();
    d.n = 1;
    d.k = 0;
    d.lda = 0;
    d.ldb = 0;
    d.c_bytes = 8;
    d.bindings[0] = no_binding;
    d.bindings[1] = no_binding;
    d.bindings[2] = 0;
    var manifest: Manifest = undefined;
    var invocations: [1]Invocation = undefined;
    var count: u32 = 77;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OK, zynum_device_gemm_f64_v1(&d, 1, 2, &manifest, &invocations, 1, &count));
    try t.expectEqual(@as(u32, 1), count);
    try t.expectEqualStrings("zynum_gemm_nn_f64", std.mem.sliceTo(&manifest.symbol, 0));
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_FP64_MMA, manifest.policy);
    try t.expectEqual(c.HETERIS_KERNEL_READ_WRITE, manifest.params[2].kind);
    try t.expectEqualDeep(value(0), invocations[0].args[0]);
    try t.expectEqualDeep(value(0), invocations[0].args[1]);
    try t.expectEqualDeep(buffer(0, 0, 8), invocations[0].args[2]);
    const previous = manifest;
    const invocation_before = invocations[0];
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OK, zynum_device_gemm_f64_v1(&d, 1, 1, &manifest, null, 0, &count));
    try t.expectEqual(@as(u32, 0), count);
    try t.expectEqualDeep(previous, manifest);
    try t.expectEqualDeep(invocation_before, invocations[0]);
    d.m = 0;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OK, zynum_device_gemm_f64_v1(&d, 1, 2, &manifest, null, 0, &count));
    try t.expectEqual(@as(u32, 0), count);
}

test "device GEMM emits dense bindings and recognizes single-column overwrite" {
    const t = std.testing;
    var d = fixture();
    d.n = 1;
    d.ldc = 4;
    d.c_bytes = 8;
    var manifest: Manifest = std.mem.zeroes(Manifest);
    var calls: [1]Invocation = @splat(std.mem.zeroes(Invocation));
    var count: u32 = 77;
    const before = manifest;
    const original = calls;
    for ([_][3]u32{ .{ 0, 2, 3 }, .{ 0, 0, 2 }, .{ 1, 2, no_binding }, .{ 16, 1, 0 }, .{ 2, 2, 0 } }) |bindings| {
        d.bindings = bindings;
        try t.expectEqual(c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT, zynum_device_gemm_f64_v1(&d, 1, 0, &manifest, &calls, 1, &count));
    }
    d.bindings = .{ 0, 1, 2 };
    for ([_]f64{ 0.0, -0.0 }) |zero| {
        try t.expectEqual(c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT, zynum_device_gemm_f64_v1(&d, zero, 2, &manifest, &calls, 1, &count));
    }
    d.k = 0;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT, zynum_device_gemm_f64_v1(&d, 1, 2, &manifest, &calls, 1, &count));
    try t.expectEqual(@as(u32, 77), count);
    try t.expectEqualDeep(before, manifest);
    try t.expectEqualDeep(original, calls);

    d.k = 1;
    for ([_][3]u32{ .{ 1, 1, 0 }, .{ 2, 1, 0 }, .{ 0, 2, 1 } }) |bindings| {
        d.bindings = bindings;
        try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OK, zynum_device_gemm_f64_v1(&d, 1, -0.0, &manifest, &calls, 1, &count));
        try t.expectEqual(@as(u32, 1), count);
        for (bindings, calls[0].args[0..3]) |id, arg| try t.expectEqual(id, arg.binding);
        try t.expectEqual(c.HETERIS_KERNEL_OVERWRITE, manifest.params[2].kind);
    }
    d.c_bytes += 8;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OK, zynum_device_gemm_f64_v1(&d, 1, 0, &manifest, &calls, 1, &count));
    try t.expectEqual(c.HETERIS_KERNEL_READ_WRITE, manifest.params[2].kind);
}

test "device GEMM rejects overflow aliasing and bitwise nonzero inputs before writes" {
    const t = std.testing;
    var d = fixture();
    var manifest: Manifest = std.mem.zeroes(Manifest);
    var invocations: [1]Invocation = @splat(std.mem.zeroes(Invocation));
    var count: u32 = 77;
    d.bindings[1] = d.bindings[2];
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT, zynum_device_gemm_f64_v1(&d, 1, 0, &manifest, &invocations, 1, &count));
    d = fixture();
    d.k = 0xffffffff;
    d.lda = 0xffffffff;
    d.ldb = 0xffffffff;
    d.m = 0xffffffff;
    d.ldc = d.m;
    d.n = 0xffffffff;
    d.c_bytes = 0xffffffffffffffff;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OVERFLOW, zynum_device_gemm_f64_v1(&d, 1, 0, &manifest, &invocations, 1, &count));
    d = fixture();
    d.policy = c.ZYNUM_DEVICE_GEMM_ORDERED_FMA;
    d.n = 1;
    d.c_bytes = 4;
    const overlapping_count: *u32 = &manifest.abi_version;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT, zynum_device_gemm_f32_v1(&d, 1, 0, &manifest, &invocations, 1, overlapping_count));
    d.bindings[0] = no_binding;
    const subnormal: f32 = @bitCast(@as(u32, 1));
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT, zynum_device_gemm_f32_v1(&d, subnormal, 0, &manifest, &invocations, 1, &count));
    try t.expectEqual(@as(u32, 77), count);
    try t.expectEqual(@as(u32, 0), manifest.struct_size);
    try t.expectEqual(@as(u32, 0), invocations[0].struct_size);
    d.bindings[0] = 0;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OK, zynum_device_gemm_f32_v1(&d, subnormal, -0.0, &manifest, &invocations, 1, &count));
    try t.expectEqual(c.HETERIS_KERNEL_F32, manifest.params[9].kind);
    try t.expectEqualDeep(value(1), invocations[0].args[9]);
    try t.expectEqualDeep(value(0x80000000), invocations[0].args[10]);
}

test "NT grid.x fits before a size query or any write" {
    const t = std.testing;
    var d = fixture();
    d.policy = c.ZYNUM_DEVICE_GEMM_ORDERED_FMA;
    d.m = math.maxInt(u32);
    d.n = 1;
    d.lda = d.m;
    d.ldc = d.m;
    d.c_bytes = @as(u64, d.m) * 8;
    var manifest = std.mem.zeroes(Manifest);
    var calls = [_]Invocation{std.mem.zeroes(Invocation)};
    var count: u32 = 13;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_UNSUPPORTED, zynum_device_gemm_nt_f64_v1(&d, 1, 0, &manifest, null, 0, &count));
    d.bindings[2] = 0;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_UNSUPPORTED, zynum_device_gemm_nt_f64_v1(&d, 0, 0, &manifest, &calls, 1, &count));
    try t.expectEqual(@as(u32, 13), count);
    try t.expectEqualDeep(std.mem.zeroes(Manifest), manifest);
    try t.expectEqualDeep(std.mem.zeroes(Invocation), calls[0]);

    d.m -= 1;
    d.bindings[2] = 1;
    try t.expectEqual(c.ZYNUM_DEVICE_GEMM_OK, zynum_device_gemm_nt_f64_v1(&d, 1, 0, &manifest, &calls, 1, &count));
    try t.expectEqual(@as(u32, 1), count);
    try t.expectEqual(@as(u32, math.maxInt(i32)), calls[0].grid[0]);
}
