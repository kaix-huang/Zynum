// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! End-to-end consumer of the installed public GPU API. This executable
//! requires a real device. Missing hardware or driver is a test failure.
const std = @import("std");
const gpu = @import("zynum-gpu");
const image = @embedFile("zynum-gpu-ptx");
const csr_panel = @import("csr_panel.zig");
const t = std.testing;
const print = std.debug.print;
const Device = gpu.Device;
const Buffer = gpu.Buffer;

fn near(comptime T: type, actual: T, expected: f64, tol: f64) !void {
    if (!std.math.isFinite(actual) or @abs(@as(f64, actual) - expected) > tol * @max(1, @abs(expected))) {
        print("got {e}, expected {e}, tolerance {e}\n", .{ actual, expected, tol });
        return error.NumericalMismatch;
    }
}
fn upload(comptime T: type, d: *Device, data: []const T) !Buffer(T) {
    const b = try d.alloc(T, data.len);
    errdefer d.free(b) catch {};
    try d.write(b, data);
    return b;
}
fn residentScalarVector(d: *Device, borrowed: *gpu.cuda.Borrowed) !void {
    @setFloatMode(.strict);
    const count = 259;
    const source = [_]f64{ 1.0 - 0x1p-27, -0.0, 0x1p-1022, -0x1p-1022, 0x1p-1074, -0x1p-1074, 1.0, -11.0 };
    var initial: [count]f64 = undefined;
    var input: [count]f64 = undefined;
    for (&input, &initial, 0..) |*x, *y, i| {
        x.* = source[i % source.len];
        y.* = source[(i / source.len) % source.len];
    }
    // The leading values distinguish fused subtraction from two separately
    // rounded operations. Include normals, subnormals, signs and a tail block.
    input[0] = 1.0 + 0x1p-27;
    initial[0] = 1.0;
    const coefficient: f64 = 1.0 - 0x1p-27;
    const x = try upload(f64, d, &input);
    defer d.free(x) catch {};
    const y = try upload(f64, d, &initial);
    defer d.free(y) catch {};
    const scalar = try upload(f64, d, &.{coefficient});
    defer d.free(scalar) catch {};
    const xa = (try d.region(f64, x, count)).address;
    const ya = (try d.region(f64, y, count)).address;
    const sa = (try d.region(f64, scalar, 1)).address;
    try borrowed.launch("zynum_device_vector_subtract_scaled_f64", .{ .grid = .{ 2, 1, 1 }, .threads = 256 }, .{ ya, xa, sa, @as(u64, count) });
    var result: [count]f64 = undefined;
    try d.read(y, &result);
    for (initial, input, result) |old, item, actual| {
        const expected = @mulAdd(f64, -coefficient, item, old);
        try t.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
    }
    // Reset the vector before each division to exercise subnormal inputs and
    // non-power-of-two normal divisors without chained rounding.
    for ([_]f64{ 3.0, -13.0, 0x1p-1022, 0x1p+1022 }) |divisor| {
        try d.write(y, &initial);
        try d.write(scalar, &.{divisor});
        try borrowed.launch("zynum_device_vector_divide_f64", .{ .grid = .{ 2, 1, 1 }, .threads = 256 }, .{ ya, sa, @as(u64, count) });
        try d.read(y, &result);
        for (initial, result) |item, actual| {
            const expected = item / divisor;
            try t.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
        }
    }
}

fn ownership(d: *Device) !void {
    const initial = try d.info();
    var copy = d.*;
    try t.expectError(error.MovedDevice, copy.info());
    try t.expectError(error.MovedDevice, copy.borrowCuda());
    try t.expectError(error.MemoryBudgetExceeded, d.alloc(f64, 64 * 1024 * 1024));
    try t.expectError(error.SizeOverflow, d.alloc(f64, std.math.maxInt(usize)));
    const a = try d.alloc(f64, 16);
    const head = try a.slice(0, 8);
    const tail = try a.slice(8, 16);
    try t.expectError(error.InvalidBuffer, d.free(head));
    try t.expectError(error.InvalidBuffer, a.slice(3, 17));
    var forged = head;
    forged.len = 17;
    try t.expectError(error.InvalidBuffer, gpu.blas.axpby(f64, d, 0, forged, 0, forged));
    try t.expectError(error.AliasingNotAllowed, gpu.blas.axpby(f64, d, 1, head, 0, try a.slice(1, 9)));
    try t.expectError(error.DimensionMismatch, d.write(head, &.{ 3, 4 }));
    try d.write(head, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
    try gpu.blas.axpby(f64, d, 3, head, 0, tail);
    try gpu.blas.axpby(f64, d, 2, tail, 1, tail);
    var actual: [8]f64 = undefined;
    try d.read(tail, &actual);
    try t.expectEqualSlices(f64, &.{ 9, 18, 27, 36, 45, 54, 63, 72 }, &actual);
    try d.free(a);
    const b = try d.alloc(f64, 16);
    try t.expectError(error.StaleBuffer, d.free(a));
    try t.expectError(error.StaleBuffer, d.read(tail, &actual));
    try d.free(b);
    const zero = try d.alloc(f32, 0);
    try d.write(zero, &.{});
    try d.free(zero);
    try t.expectEqual(initial.bytes_in_use, (try d.info()).bytes_in_use);
}
// The v1 tensor entry remains callable even if the current planner would
// choose a smaller tile. Offset both operands by one f64 and end each
// allocation on its final active element. Three panels reuse the first
// shared buffer and leave three ordered terms for the scalar tail.
fn borrowedTensor(d: *Device, borrowed: *gpu.cuda.Borrowed) !void {
    const m: u32 = 33;
    const n: u32 = 35;
    const k: u32 = 39;
    const ldc = m + 2;
    var a: [1 + m * k]f64 = undefined;
    var b: [1 + k * n]f64 = undefined;
    var c: [ldc * n]f64 = @splat(-71);
    a[0] = std.math.nan(f64);
    b[0] = std.math.nan(f64);
    for (a[1..], 0..) |*x, i| x.* = (@as(f64, @floatFromInt(i % 23)) - 11) / 16;
    for (b[1..], 0..) |*x, i| x.* = (@as(f64, @floatFromInt(i % 11)) - 5) / 8;

    const left = try upload(f64, d, &a);
    defer d.free(left) catch {};
    const right = try upload(f64, d, &b);
    defer d.free(right) catch {};
    const out = try upload(f64, d, &c);
    defer d.free(out) catch {};
    const lhs = try d.region(f64, try left.slice(1, a.len), m * k);
    const rhs = try d.region(f64, try right.slice(1, b.len), k * n);
    const dst = try d.region(f64, out, c.len);
    try borrowed.launch("zynum_gemm_nn_f64_tensor", .{ .grid = .{ 1, 1, 1 }, .threads = 128 }, .{
        lhs.address, rhs.address, dst.address, m, n, k, m, k, ldc, @as(f64, 0.75), @as(f64, 0.5),
    });
    try d.read(out, &c);
    for (0..n) |j| {
        for (0..m) |i| {
            var sum: f64 = 0;
            for (0..k) |p| sum += a[1 + p * m + i] * b[1 + j * k + p];
            try t.expectEqual(0.75 * sum - 35.5, c[j * ldc + i]);
        }
        try t.expectEqualSlices(f64, &.{ -71, -71 }, c[j * ldc + m ..][0..2]);
    }
}

fn borrowedMix(d: *Device, borrowed: *gpu.cuda.Borrowed) !void {
    @setFloatMode(.strict);
    const rows: u32 = 257;
    const width: u32 = 3;
    const elements = rows * width;
    const geometry: gpu.cuda.Launch = .{ .grid = .{ 4, 1, 1 }, .threads = 256 };
    var sources: [8][elements]f64 = undefined;
    var coeff: [1 + 4 * 8]f64 = undefined;
    coeff[0] = std.math.nan(f64);
    for (0..8) |i| {
        for (&sources[i], 0..) |*x, at| {
            x.* = (@as(f64, @floatFromInt((at * (i + 1) + 3 * i) % 37)) - 18) / 16;
        }
        // The first output at element zero detects accidental fused multiply-add.
        sources[i][0] = if (i == 0) -1.0 else if (i == 1) 1.0 + 0x1p-27 else 0.0;
    }
    for (coeff[1..], 0..) |*c, i| c.* = (@as(f64, @floatFromInt(i % 11)) - 5) / 8;
    coeff[1] = 1.0;
    coeff[2] = 1.0 - 0x1p-27;

    var inputs: [8]Buffer(f64) = undefined;
    var input_count: usize = 0;
    defer for (inputs[0..input_count]) |input| d.free(input) catch {};
    var addresses: [8]u64 = undefined;
    for (&sources, 0..) |*source, i| {
        inputs[i] = try upload(f64, d, source);
        input_count += 1;
        addresses[i] = (try d.region(f64, inputs[i], elements)).address;
    }
    const table = try upload(f64, d, &coeff);
    defer d.free(table) catch {};
    // Check the coefficient byte offset via the effective address of a view.
    const c = (try d.region(f64, try table.slice(1, coeff.len), coeff.len - 1)).address;
    var outputs: [4]Buffer(f64) = undefined;
    var output_count: usize = 0;
    defer for (outputs[0..output_count]) |output| d.free(output) catch {};
    var y: [4]u64 = undefined;
    for (&outputs, 0..) |*output, i| {
        output.* = try d.alloc(f64, elements);
        output_count += 1;
        y[i] = (try d.region(f64, output.*, elements)).address;
    }

    const prefix4 = .{ addresses[0], addresses[1], addresses[2], addresses[3], c };
    const prefix8 = .{ addresses[0], addresses[1], addresses[2], addresses[3], addresses[4], addresses[5], addresses[6], addresses[7], c };
    const assign = .{ "zynum_mix_f64_assign1", "zynum_mix_f64_assign2", "zynum_mix_f64_assign3", "zynum_mix_f64_assign4" };
    const add = .{ "zynum_mix_f64_add1", "zynum_mix_f64_add2", "zynum_mix_f64_add3", "zynum_mix_f64_add4" };
    const assign4 = .{ "zynum_mix_f64_assign4x1", "zynum_mix_f64_assign4x2", "zynum_mix_f64_assign4x3", "zynum_mix_f64_assign4x4" };
    const add4 = .{ "zynum_mix_f64_add4x1", "zynum_mix_f64_add4x2", "zynum_mix_f64_add4x3", "zynum_mix_f64_add4x4" };
    var actual: [elements]f64 = undefined;
    var initial: [elements]f64 = undefined;
    inline for (.{ 4, 8 }) |n| {
        const prefix = if (n == 4) prefix4 else prefix8;
        inline for (1..5) |count| {
            const args = prefix ++ (switch (count) {
                1 => .{y[0]},
                2 => .{ y[0], y[1] },
                3 => .{ y[0], y[1], y[2] },
                4 => .{ y[0], y[1], y[2], y[3] },
                else => unreachable,
            }) ++ .{ rows, width };
            inline for (.{ false, true }) |accumulate| {
                for (&initial, 0..) |*value, at| value.* = if (accumulate)
                    (@as(f64, @floatFromInt(at % 19)) - 9) / 16
                else
                    std.math.nan(f64);
                for (outputs[0..count]) |output| try d.write(output, &initial);
                const name = if (n == 4)
                    (if (accumulate) add4[count - 1] else assign4[count - 1])
                else
                    (if (accumulate) add[count - 1] else assign[count - 1]);
                try borrowed.launch(name, geometry, args);
                for (outputs[0..count], 0..) |output, j| {
                    try d.read(output, &actual);
                    for (&actual, 0..) |*value, at| {
                        var expected: f64 = if (accumulate) initial[at] else 0.0;
                        for (&sources, 0..) |*source, i| {
                            if (i >= n) break;
                            const product = coeff[1 + n * j + i] * source[at];
                            expected += product;
                        }
                        try t.expectEqual(expected, value.*);
                    }
                }
            }
        }
    }
    @memset(&initial, std.math.nan(f64));
    try d.write(outputs[0], &initial);
    try borrowed.launch("zynum_mix_f64_square", geometry, .{ addresses[0], y[0], rows, width });
    try d.read(outputs[0], &actual);
    for (&actual, 0..) |*value, at| try t.expectEqual(sources[0][at] * sources[0][at], value.*);
    @memset(&initial, 2.5);
    try d.write(outputs[0], &initial);
    const weight: f64 = -0.25;
    try borrowed.launch("zynum_mix_f64_add_normsq", geometry, .{ addresses[0], addresses[1], y[0], rows, width, weight });
    try d.read(outputs[0], &actual);
    for (&actual, 0..) |*value, at| {
        const xx = sources[0][at] * sources[0][at];
        const zz = sources[1][at] * sources[1][at];
        const norm = xx + zz;
        try t.expectEqual(initial[at] + weight * norm, value.*);
    }
    try t.expectError(error.InvalidLaunch, borrowed.launch("zynum_mix_f64_add_normsq", geometry, .{ addresses[0], addresses[0], y[0], rows, width, weight }));
    print("Ordered FP64 multi-panel mix and norms passed\n", .{});
}

// Compare the fused raw entry against the independently qualified stencil
// and ordered block8 recurrence, including bytes outside the output view.
fn fusedStencilBlock8(d: *Device, borrowed: *gpu.cuda.Borrowed, shape: [3]u32, comptime width: u32) !void {
    @setFloatMode(.strict);
    const columns: u32 = 24;
    const rows = shape[0] * shape[1] * shape[2];
    const count = rows * width;
    const alloc = std.heap.page_allocator;
    const x = try alloc.alloc(f64, count);
    defer alloc.free(x);
    const previous = try alloc.alloc(f64, count);
    defer alloc.free(previous);
    const diagonal = try alloc.alloc(f64, rows);
    defer alloc.free(diagonal);
    const correction = try alloc.alloc(f64, rows);
    defer alloc.free(correction);
    const offsets = try alloc.alloc(u32, rows + 1);
    defer alloc.free(offsets);
    const indices = try alloc.alloc(u32, rows * 3);
    defer alloc.free(indices);
    const weights = try alloc.alloc(f64, rows * 3 * 8);
    defer alloc.free(weights);
    var coefficients: [21]f64 = undefined;
    var amplitudes: [columns * width]f64 = undefined;
    for (x, previous, 0..) |*a, *b, i| {
        a.* = @as(f64, @floatFromInt(i % 113)) / 109 - 0.47;
        b.* = @as(f64, @floatFromInt(i % 19)) / 23 - 0.36;
    }
    for (diagonal, correction, 0..) |*a, *b, i| {
        a.* = @as(f64, @floatFromInt(i % 11)) / 17 - 0.5;
        b.* = @as(f64, @floatFromInt(i % 31)) / 29 - 0.43;
    }
    for (&coefficients, 0..) |*a, i| a.* = if (i % 7 == 0) std.math.nan(f64) else @as(f64, @floatFromInt(i)) / 29 - 0.4;
    for (&amplitudes, 0..) |*a, i| a.* = @as(f64, @floatFromInt(i % 37)) / 31 - 0.62;
    var entries: u32 = 0;
    for (0..rows) |row| {
        offsets[row] = entries;
        // Empty rows and a nonmonotonic repeated-block row occur in every
        // four rows. Each represented block has eight ordered scalar terms.
        for (0..row % 4) |j| {
            indices[entries] = if (j == 1) 2 else 0;
            for (weights[entries * 8 ..][0..8], 0..) |*w, k| {
                w.* = @as(f64, @floatFromInt((entries * 8 + k) % 23)) / 17 - 0.63;
            }
            entries += 1;
        }
    }
    offsets[rows] = entries;

    const data = .{ x, diagonal, &coefficients, correction, offsets, indices[0..entries], weights[0 .. entries * 8], &amplitudes, previous };
    var read_buffers: [data.len]u64 = undefined;
    // Keep each buffer typed for verification and release.
    var buffers: @Tuple(&.{ Buffer(f64), Buffer(f64), Buffer(f64), Buffer(f64), Buffer(u32), Buffer(u32), Buffer(f64), Buffer(f64), Buffer(f64) }) = undefined;
    var uploaded: usize = 0;
    defer inline for (0..data.len) |i| {
        if (i < uploaded) d.free(buffers[i]) catch {};
    };
    inline for (data, 0..) |source, i| {
        const T = if (i == 4 or i == 5) u32 else f64;
        buffers[i] = try upload(T, d, source);
        uploaded += 1;
        read_buffers[i] = (try d.region(T, buffers[i], source.len)).address;
    }
    const bias = try d.alloc(f64, count);
    defer d.free(bias) catch {};
    const bias_addr = (try d.region(f64, bias, count)).address;
    const output = try d.alloc(f64, count + 4);
    defer d.free(output) catch {};
    const dst = (try d.region(f64, try output.slice(2, count + 2), count)).address;
    const expected = try alloc.alloc(f64, count + 4);
    defer alloc.free(expected);
    const actual = try alloc.alloc(f64, count + 4);
    defer alloc.free(actual);
    const guard: f64 = -71.75;
    const nx, const ny, const nz = shape;
    const grid: [3]u32 = .{ (nx * width + 255) / 256, ny, nz };
    const divisor: f64 = 1.39;
    const a = read_buffers;

    @memset(expected, guard);
    @memset(expected[2..][0..count], std.math.nan(f64));
    try d.write(output, expected);
    try borrowed.launch("zynum_stencil_f64_fused6", .{ .grid = grid, .threads = 256 }, .{
        a[0], bias_addr, a[1], a[2], a[3], nx, ny, nz, width, @as(u32, 6), divisor,
    });
    try borrowed.launch("zynum_csr_panel_f64_chebyshev_block8", .{ .grid = .{ (count / 2 + 127) / 128, 1, 1 }, .threads = 128 }, .{
        a[4], a[5], a[6], a[7], dst, bias_addr, a[8], rows, width,
    });
    try d.read(output, expected);
    try t.expectEqualSlices(f64, &.{ guard, guard }, expected[0..2]);
    try t.expectEqualSlices(f64, &.{ guard, guard }, expected[count + 2 ..]);
    for (expected[2..][0..count]) |v| try t.expect(std.math.isFinite(v));

    @memset(actual, guard);
    @memset(actual[2..][0..count], std.math.nan(f64));
    try d.write(output, actual);
    const args = .{ a[0], dst, a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], nx, ny, nz, columns, entries, divisor };
    if (width == 32) {
        try borrowed.launch("zynum_stencil_f64_chebyshev_block8", .{ .grid = grid, .threads = 128 }, args);
        try d.read(output, actual);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(actual));
        @memset(actual[2..][0..count], std.math.nan(f64));
        try d.write(output, actual);
    }
    const name = std.fmt.comptimePrint("zynum_stencil_f64_chebyshev_block8_w{d}", .{width});
    try borrowed.launch(name, .{ .grid = .{ (nx * width + 511) / 512, ny, nz }, .threads = 128 }, args);
    try d.read(output, actual);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(actual));
    inline for (data, 0..) |source, i| {
        const T = if (i == 4 or i == 5) u32 else f64;
        const check = try alloc.alloc(T, source.len);
        defer alloc.free(check);
        try d.read(buffers[i], check);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(source[0..]), std.mem.sliceAsBytes(check));
    }
}

fn hermitianProducts(d: *Device, borrowed: *gpu.cuda.Borrowed) !void {
    @setFloatMode(.strict);
    const rows: u32 = 1031;
    const width: u32 = 6;
    const parts: u32 = 513;
    const weight: f64 = -0.75;
    const panel_len = rows * width;
    const scratch_len = parts * width;
    const samples = [_]f64{ 1.0 + 0x1p-27, 1.0 - 0x1p-27, -1.0, 0x1p53, -0x1p53, 0.5, -3.0, 0x1p-53 };
    var a: [panel_len + 1]f64 = undefined;
    var b: [panel_len + 1]f64 = undefined;
    a[0] = -111;
    b[0] = -111;
    for (a[1..], b[1..], 0..) |*av, *bv, j| {
        av.* = samples[(j + j / width) % samples.len];
        bv.* = samples[(j * 3 + j / 13) % samples.len];
    }
    const ab = try upload(f64, d, &a);
    defer d.free(ab) catch {};
    const bb = try upload(f64, d, &b);
    defer d.free(bb) catch {};
    const sb = try d.alloc(f64, scratch_len + 1);
    defer d.free(sb) catch {};
    const ob = try upload(f64, d, &(@as([width + 2]f64, @splat(-123))));
    defer d.free(ob) catch {};
    // Deliberately use only eight-byte alignment for all kernel arguments.
    const aa = (try d.region(f64, try ab.slice(1, ab.len), panel_len)).address;
    const ba = (try d.region(f64, try bb.slice(1, bb.len), panel_len)).address;
    const scratch = try sb.slice(1, sb.len);
    const sa = (try d.region(f64, scratch, scratch_len)).address;
    const oa = (try d.region(f64, try ob.slice(1, 1 + width), width)).address;
    const geometry: gpu.cuda.Launch = .{ .grid = .{ (parts * (width / 2) + 255) / 256, 1, 1 }, .threads = 256 };
    const args = .{ aa, ba, aa, sa, rows, width, @as(u32, 1), parts, weight };
    try t.expectError(error.InvalidLaunch, borrowed.launch("zynum_column_products_hermitian_f64", geometry, .{ aa, ba, ba, sa, rows, width, @as(u32, 1), parts, weight }));
    try borrowed.launch("zynum_column_products_hermitian_f64", geometry, args);
    try borrowed.launch("zynum_column_products_reduce_f64", .{ .grid = .{ width, 1, 1 }, .threads = 256 }, .{ sa, oa, width, parts });

    // Independently accumulate one physical row at a time into its stripe.
    var partial: [parts][width]f64 = @splat(@splat(0));
    for (0..rows) |r| {
        for (0..width / 2) |pair| {
            const j = 1 + r * width + 2 * pair;
            const ur = weight * a[j];
            const ui = weight * a[j + 1];
            const rr = ur * b[j];
            const ii = ui * b[j + 1];
            const ri = ur * b[j + 1];
            const ir = ui * b[j];
            partial[r % parts][2 * pair] += rr + ii;
            partial[r % parts][2 * pair + 1] += ri - ir;
        }
    }
    var actual_partial: [scratch_len]f64 = undefined;
    try d.read(scratch, &actual_partial);
    for (partial, 0..) |stripe, p| {
        for (stripe, 0..) |value, j| {
            try t.expectEqual(@as(u64, @bitCast(value)), @as(u64, @bitCast(actual_partial[p * width + j])));
        }
    }
    var output: [width + 2]f64 = undefined;
    try d.read(ob, &output);
    try t.expectEqual(-123, output[0]);
    try t.expectEqual(-123, output[width + 1]);
    for (0..width) |j| {
        var lane: [256]f64 = @splat(0);
        for (partial, 0..) |stripe, p| lane[p % 256] += stripe[j];
        // Lane zero of each warp reduces its lower and upper halves at
        // each successive level. Then sum warp leaders in ascending order.
        var total: f64 = 0;
        for (0..8) |warp_index| {
            const base = warp_index * 32;
            var distance: usize = 16;
            while (distance > 0) : (distance /= 2) {
                for (0..distance) |i| lane[base + i] += lane[base + i + distance];
            }
            if (warp_index == 0) {
                total = lane[base];
            } else {
                total += lane[base];
            }
        }
        try t.expectEqual(@as(u64, @bitCast(total)), @as(u64, @bitCast(output[j + 1])));
    }
}

// Check the raw row-striped partial and final reductions independently of
// the launch planner and the kernel's unrolling. Every active field and
// every stripe is compared before the final fixed tree is checked.
fn realColumnProducts(d: *Device, borrowed: *gpu.cuda.Borrowed, rows: u32, width: u32, fields: u32, parts: u32, alias: bool) !void {
    @setFloatMode(.strict);
    const weight: f64 = 1.0 - 0x1p-27;
    const panel_len = rows * width;
    const guarded_panel = panel_len + 2;
    const scratch_len = parts * width * fields;
    const result_len = width * fields;
    const alloc = std.heap.page_allocator;
    const samples = [_]f64{ 1.0 + 0x1p-27, -1.0, 0x1p26 + 1, -(0x1p26 + 1), 0.5, -3.0 + 0x1p-26, 0x1p-53, -0.0, 0x1p-1022, 0x1p-1074, -0x1p-27 };

    // Guard every input panel and use naturally aligned kernel addresses.
    const inputs = try alloc.alloc(f64, guarded_panel * 3);
    defer alloc.free(inputs);
    @memset(inputs, -111);
    for (0..rows) |r| {
        for (0..width) |j| {
            const at = r * width + j + 1;
            inputs[at] = samples[(r + 3 * j + r / 7) % samples.len];
            inputs[guarded_panel + at] = samples[(5 * r + j + r / 3) % samples.len];
            inputs[2 * guarded_panel + at] = samples[(3 * r + 5 * j + r / 11) % samples.len];
        }
    }
    const x = inputs[1..][0..panel_len];
    const y = if (alias) x else inputs[guarded_panel + 1 ..][0..panel_len];
    const z = inputs[2 * guarded_panel + 1 ..][0..panel_len];

    const partial = try alloc.alloc(f64, scratch_len + 2);
    defer alloc.free(partial);
    @memset(partial, 0);
    partial[0] = -123;
    partial[scratch_len + 1] = 456;
    const result = try alloc.alloc(f64, result_len + 2);
    defer alloc.free(result);
    @memset(result, std.math.nan(f64));
    result[0] = -321;
    result[result_len + 1] = 654;
    const actual = try alloc.alloc(f64, inputs.len);
    defer alloc.free(actual);

    const input = try upload(f64, d, inputs);
    defer d.free(input) catch {};
    const scratch = try d.alloc(f64, partial.len);
    defer d.free(scratch) catch {};
    const output = try upload(f64, d, result);
    defer d.free(output) catch {};
    @memset(actual[0..partial.len], std.math.nan(f64));
    actual[0] = partial[0];
    actual[scratch_len + 1] = partial[scratch_len + 1];
    try d.write(scratch, actual[0..partial.len]);

    const xa = (try d.region(f64, try input.slice(1, panel_len + 1), panel_len)).address;
    const ya = if (alias) xa else (try d.region(f64, try input.slice(guarded_panel + 1, guarded_panel + panel_len + 1), panel_len)).address;
    const za = if (fields != 3) xa else (try d.region(f64, try input.slice(2 * guarded_panel + 1, 2 * guarded_panel + panel_len + 1), panel_len)).address;
    const sa = (try d.region(f64, try scratch.slice(1, scratch_len + 1), scratch_len)).address;
    const oa = (try d.region(f64, try output.slice(1, result_len + 1), result_len)).address;
    const geometry: gpu.cuda.Launch = .{ .grid = .{ (parts * width + 255) / 256, 1, 1 }, .threads = 256 };
    try borrowed.launch("zynum_column_products_f64", geometry, .{ xa, ya, za, sa, rows, width, fields, parts, weight });

    // Visit the original row-major panel once, accumulating into its stripe
    // and field with separately rounded multiplications followed by addition.
    const stripe_len = parts * width;
    for (0..rows) |r| {
        for (0..width) |j| {
            const i = r * width + j;
            const p = (r % parts) * width + j + 1;
            const scaled = weight * x[i];
            if (fields == 2) {
                const j_opposite = (j + width / 2) % width;
                partial[p] += scaled * y[r * width + j_opposite];
                partial[stripe_len + p] += scaled * y[r * width + (j_opposite ^ 1)];
            } else {
                partial[p] += scaled * y[i];
                if (fields == 3) {
                    const scaled_y = weight * y[i];
                    partial[stripe_len + p] += scaled_y * z[i];
                    partial[2 * stripe_len + p] += scaled_y * y[i];
                }
            }
        }
    }
    try d.read(scratch, actual[0..partial.len]);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(partial), std.mem.sliceAsBytes(actual[0..partial.len]));

    try borrowed.launch("zynum_column_products_reduce_f64", .{ .grid = .{ result_len, 1, 1 }, .threads = 256 }, .{ sa, oa, width, parts });
    for (0..result_len) |scalar| {
        const field = scalar / width;
        const j = scalar % width;
        var lanes: [256]f64 = @splat(0);
        for (0..parts) |p| lanes[p % lanes.len] += partial[field * stripe_len + p * width + j + 1];
        for (0..8) |warp_index| {
            const base = warp_index * 32;
            var distance: usize = 16;
            while (distance > 0) : (distance /= 2) {
                for (0..distance) |i| lanes[base + i] += lanes[base + distance + i];
            }
        }
        var total = lanes[0];
        for (1..8) |warp_index| total += lanes[warp_index * 32];
        result[scalar + 1] = total;
    }
    try d.read(output, actual[0..result.len]);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(result), std.mem.sliceAsBytes(actual[0..result.len]));
    try d.read(input, actual);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(inputs), std.mem.sliceAsBytes(actual));
    try d.read(scratch, actual[0..partial.len]);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(partial), std.mem.sliceAsBytes(actual[0..partial.len]));
}

fn orderedRealProducts(d: *Device, borrowed: *gpu.cuda.Borrowed) !void {
    const cases = [_]struct { rows: u32, width: u32, parts: u32 }{
        .{ .rows = 31 * 17 + 16, .width = 1, .parts = 17 },
        .{ .rows = 32 * 17, .width = 7, .parts = 17 },
        // Longer than one finish CTA's lane count, with uneven stripes.
        .{ .rows = 32 * 257 + 7, .width = 8, .parts = 257 },
        .{ .rows = 33 * 33 + 4, .width = 16, .parts = 33 },
        .{ .rows = 34 * 19 + 3, .width = 31, .parts = 19 },
        .{ .rows = 35 * 19 + 3, .width = 32, .parts = 19 },
    };
    for (cases) |shape| {
        // Both direct real products and the aliased norm follow the same
        // stripe order. Triple products have three separate output planes.
        try realColumnProducts(d, borrowed, shape.rows, shape.width, 1, shape.parts, false);
        try realColumnProducts(d, borrowed, shape.rows, shape.width, 1, shape.parts, true);
        try realColumnProducts(d, borrowed, shape.rows, shape.width, 3, shape.parts, false);
        if (shape.width % 4 == 0)
            try realColumnProducts(d, borrowed, shape.rows, shape.width, 2, shape.parts, false);
    }
    print("Ordered FP64 real column products, aliases and stripe tails passed\n", .{});
}

fn orderedAxpyPanel(d: *Device, b: *gpu.cuda.Borrowed, comptime width: u32) !void {
    @setFloatMode(.strict);
    const rows: u32 = 257;
    const n = rows * width;
    const values = [_]f64{ 0, -0.0, 1, -1, 1 + 0x1p-27, 1 - 0x1p-27, 0x1p-1074, -0x1p-1074, 0x1p-1022, -0x1p-1022, 0x1p+100, std.math.inf(f64), -std.math.inf(f64), std.math.nan(f64) };
    const even = [_]f64{ 1 - 0x1p-27, -1, -0.0 };
    const odd = [_]f64{ -0.0, -2, 0.5 };
    var xs: [3][n]f64 = undefined;
    var initial: [n]f64 = undefined;
    for (0..n) |i| {
        initial[i] = values[(i / values.len) % values.len];
        for (0..3) |j| xs[j][i] = values[(i + 3 * j) % values.len];
    }
    const x0 = try upload(f64, d, &xs[0]);
    defer d.free(x0) catch {};
    const x1 = try upload(f64, d, &xs[1]);
    defer d.free(x1) catch {};
    const x2 = try upload(f64, d, &xs[2]);
    defer d.free(x2) catch {};
    const y0 = try upload(f64, d, &initial);
    defer d.free(y0) catch {};
    const y1 = try upload(f64, d, &initial);
    defer d.free(y1) catch {};
    const xa = [_]u64{ (try d.region(f64, x0, n)).address, (try d.region(f64, x1, n)).address, (try d.region(f64, x2, n)).address };
    const a = (try d.region(f64, y0, n)).address;
    const c = (try d.region(f64, y1, n)).address;
    const geometry: gpu.cuda.Launch = .{ .grid = .{ (n + 255) / 256, 1, 1 }, .threads = 256 };
    // One read-write output and exactly two or three distinct wave allocations.
    inline for (.{ 2, 3 }) |count| {
        try d.write(y0, &initial);
        try d.write(y1, &initial);
        for (0..count) |j| {
            try b.launch("zynum_panel_f64_axpy", geometry, .{ xa[j], a, rows, width, even[j], odd[j] });
        }
        if (count == 2) {
            try b.launch("zynum_panel_f64_ordered_axpy2", geometry, .{ xa[0], xa[1], c, rows, width, even[0], odd[0], even[1], odd[1] });
        } else {
            try b.launch("zynum_panel_f64_ordered_axpy3", geometry, .{ xa[0], xa[1], xa[2], c, rows, width, even[0], odd[0], even[1], odd[1], even[2], odd[2] });
        }
        var old: [n]f64 = undefined;
        var new: [n]f64 = undefined;
        try d.read(y0, &old);
        try d.read(y1, &new);
        for (old, new) |x, y| try t.expectEqual(@as(u64, @bitCast(x)), @as(u64, @bitCast(y)));
        for ([_]gpu.Buffer(f64){ x0, x1, x2 }, 0..) |x, j| {
            try d.read(x, &new);
            for (xs[j], new) |u, v| try t.expectEqual(@as(u64, @bitCast(u)), @as(u64, @bitCast(v)));
        }
    }
    try t.expectError(error.InvalidLaunch, b.launch("zynum_panel_f64_ordered_axpy2", geometry, .{ xa[0], xa[1], xa[0], rows, width, even[0], odd[0], even[1], odd[1] }));
    try t.expectError(error.InvalidLaunch, b.launch("zynum_panel_f64_ordered_axpy3", geometry, .{ xa[0], xa[1], xa[1], c, rows, width, even[0], odd[0], even[1], odd[1], even[2], odd[2] }));
}

fn borrowedOperations(d: *Device, code: gpu.cuda.Image) !void {
    const x = try upload(f64, d, &.{ 3, 5, -2, 8 });
    defer d.free(x) catch {};
    const output = try upload(f64, d, &.{ -71, 4, -2, 9, 0, 83 });
    defer d.free(output) catch {};
    const y = try output.slice(1, 5);

    const scope = try d.borrowCuda();
    const module = try gpu.cuda.loadModule(scope.api, scope.context, code);
    var actual: [6]f64 = undefined;
    {
        // If launch/readback fails, unload only after successful stream
        // completion. Otherwise the Device owner must retire the context.
        errdefer {
            if (d.synchronize()) |_| {
                gpu.cuda.unloadModule(scope.api, scope.context, module) catch {};
            } else |_| {}
        }
        const marker = try gpu.cuda.moduleMarker(scope.api, scope.context, module);
        try t.expect(marker != null);
        try t.expectError(error.InvalidStream, gpu.cuda.Borrowed.bind(scope.api, scope.context, null, module));
        var borrowed = try gpu.cuda.Borrowed.bind(scope.api, scope.context, scope.stream, module);
        try t.expect(borrowed.marker() != null);
        const name = "zynum_gpu_axpby_f64";
        const entry = comptime gpu.cuda.signature(name) orelse unreachable;
        try t.expectEqual(@as(u32, 256), entry.threads);
        const src = try d.region(f64, x, x.len);
        const dst = try d.region(f64, y, y.len);
        try t.expectError(error.InvalidLaunch, borrowed.launch("zynum_gpu_gemv_n_row_f64", .{ .grid = .{ 1, 1, 1 }, .threads = 128 }, .{
            src.address, src.address, dst.address, @as(u32, 1), @as(u32, 17), @as(u32, 1), @as(u32, 1), @as(u32, 1), @as(f64, 1), @as(f64, 0),
        }));
        try borrowed.launch(name, .{ .grid = .{ 1, 1, 1 }, .threads = entry.threads }, .{
            src.address, dst.address, @as(u64, x.len), @as(f64, 2), @as(f64, -1),
        });
        try d.read(output, &actual);
        try t.expectEqualSlices(f64, &.{ -71, 2, 12, -13, 16, 83 }, &actual);
        // Inactive SIMT inputs can be absent. Exercise a padded tile with
        // both input addresses zero and no readable A or B allocation.
        try borrowed.launch("zynum_gemm_nn_f64", .{ .grid = .{ 1, 1, 1 }, .threads = 256 }, .{
            @as(u64, 0), @as(u64, 0),  dst.address,
            @as(u32, 1), @as(u32, 2),  @as(u32, 0),
            @as(u32, 0), @as(u32, 0),  @as(u32, 2),
            @as(f64, 1), @as(f64, -2),
        });
        try d.read(output, &actual);
        try t.expectEqualSlices(f64, &.{ -71, -4, 12, 26, 16, 83 }, &actual);
        try d.write(y, &.{ 2, 12, -13, 16 });
        try borrowedTensor(d, &borrowed);
        try borrowedMix(d, &borrowed);
        try residentScalarVector(d, &borrowed);
        inline for (.{ 1, 2, 3, 4, 8, 16, 32 }) |width| try orderedAxpyPanel(d, &borrowed, width);
        print("Ordered FP64 two- and three-term AXPY panels passed\n", .{});
        try hermitianProducts(d, &borrowed);
        try orderedRealProducts(d, &borrowed);
        try csr_panel.run(d, &borrowed);
        print("Ordered FP64 CSR panels passed\n", .{});
        inline for (.{ 4, 8, 16, 32 }) |width| try fusedStencilBlock8(d, &borrowed, .{ 13, 15, 17 }, width);
        try fusedStencilBlock8(d, &borrowed, .{ 129, 6, 7 }, 4);
        // Cross the strip threshold, including partial strips and an odd z tail.
        inline for (.{ 4, 8, 16, 32 }) |width| try fusedStencilBlock8(d, &borrowed, .{ 103, 103, 7 }, width);
        print("Fused periodic stencil and ordered block8 recurrence passed\n", .{});
    }
    try gpu.cuda.unloadModule(scope.api, scope.context, module);

    // The stream, buffers and Device's own module still belong to the
    // standalone session after the borrowed module has been unloaded.
    try gpu.blas.axpby(f64, d, 1, x, 1, y);
    try d.read(output, &actual);
    try t.expectEqualSlices(f64, &.{ -71, 5, 17, -15, 24, 83 }, &actual);
    var source: [4]f64 = undefined;
    try d.read(x, &source);
    try t.expectEqualSlices(f64, &.{ 3, 5, -2, 8 }, &source);
    print("Borrowed CUDA launch and continued standalone execution passed\n", .{});
}

fn patternTest(comptime T: type, d: *Device) !void {
    const diag = try upload(T, d, &.{ -1, -0.5, 0, 0.5, 1 });
    defer d.free(diag) catch {};
    const x = try upload(T, d, &.{ 1, 2, 3, 4, 5 });
    defer d.free(x) catch {};
    const y = try d.alloc(T, 5);
    defer d.free(y) catch {};
    const work = try d.alloc(T, 25);
    defer d.free(work) catch {};
    const scratch = [3]Buffer(T){ try work.slice(0, 5), try work.slice(5, 10), try work.slice(10, 15) };
    const pair = [2]Buffer(T){ try work.slice(15, 20), try work.slice(20, 25) };
    const action = gpu.patterns.Diagonal(T){ .values = diag };
    const cheb = gpu.patterns.Chebyshev(T, @TypeOf(action)){
        .action = action,
        .coefficients = &.{ 0, 0, 1 },
        .scratch = scratch,
    };
    var out: [5]T = undefined;
    try cheb.apply(d, x, y);
    try d.read(y, &out);
    try t.expectEqualSlices(T, &.{ 1, -1, -3, -2, 5 }, &out);
    const twice = gpu.patterns.Power(T, @TypeOf(cheb)){ .action = cheb, .exponent = 2, .scratch = pair };
    try twice.apply(d, x, y);
    try d.read(y, &out);
    try t.expectEqualSlices(T, &.{ 1, 0.5, 3, 1, 5 }, &out);
    const polynomial = gpu.patterns.Horner(T, @TypeOf(action)){
        .action = action,
        .coefficients = &.{ -1, 0, 2 },
        .scratch = pair,
    };
    try polynomial.apply(d, x, y);
    try d.read(y, &out);
    try t.expectEqualSlices(T, &.{ 1, -1, -3, -2, 5 }, &out);

    const Failing = struct {
        calls: usize = 0,
        pub fn apply(self: *@This(), device: *Device, input: Buffer(T), result: Buffer(T)) !void {
            self.calls += 1;
            if (self.calls == 2) return error.OperatorFailed;
            try gpu.blas.axpby(T, device, 1, input, 0, result);
        }
    };
    var failure = Failing{};
    try t.expectError(error.OperatorFailed, gpu.patterns.chebyshev(T, d, &failure, &.{ 3, 4, 5, 6 }, .{}, x, y, scratch));
    try d.read(y, &out);
    try t.expectEqualSlices(T, &.{ 1, -1, -3, -2, 5 }, &out);
    try gpu.patterns.chebyshev(T, d, &failure, &.{ 1, 2, 3 }, .{ .scale = 0, .shift = 0.5 }, x, y, scratch);
    try t.expectEqual(2, failure.calls);
    try d.read(y, &out);
    try t.expectEqualSlices(T, &.{ 0.5, 1, 1.5, 2, 2.5 }, &out);
    try t.expectError(error.AliasingNotAllowed, gpu.patterns.chebyshev(T, d, action, &.{ 1, 2 }, .{}, x, y, .{ scratch[0], x, scratch[2] }));
    try t.expectError(error.InvalidCoefficient, gpu.patterns.chebyshev(T, d, action, &.{ 1, std.math.nan(T) }, .{}, x, y, scratch));
}

fn densePatternTest(comptime T: type, d: *Device) !void {
    // Apply exactly the same three-site filter as the CPU sparse example.
    const pad = std.math.nan(T);
    const weights = try upload(T, d, &.{ 2, -1, 0, pad, -1, 2, -1, pad, 0, -1, 2 });
    defer d.free(weights) catch {};
    const x = try upload(T, d, &.{ 1, 2, 3 });
    defer d.free(x) catch {};
    const y = try d.alloc(T, 3);
    defer d.free(y) catch {};
    const work = try d.alloc(T, 9 + 12);
    defer d.free(work) catch {};
    const scratch = [3]Buffer(T){ try work.slice(0, 3), try work.slice(3, 6), try work.slice(6, 9) };
    const Action = gpu.patterns.Dense(T);
    const actions = [_]Action{
        .{ .matrix = weights, .order = 3, .lda = 4 },
        .{ .matrix = weights, .order = 3, .lda = 4, .transpose = .transpose, .reduction = .block_tree },
        .{ .matrix = weights, .order = 3, .lda = 4, .reduction = .tile_tree, .split = .{ .parts = .four, .workspace = try work.slice(9, 21) } },
    };
    var result: [3]T = undefined;
    for (actions) |action| {
        try gpu.patterns.chebyshev(T, d, action, &.{ 0, 0, 1 }, .{ .scale = -0.5, .shift = 1 }, x, y, scratch);
        try d.read(y, &result);
        try t.expectEqualSlices(T, &.{ 1, 0, -1 }, &result);
    }
    const collision = try work.slice(18, 21);
    try d.write(collision, &.{ 5, 6, 7 });
    try t.expectError(error.AliasingNotAllowed, gpu.patterns.chebyshev(T, d, &actions[2], &.{ 1, 1 }, .{}, x, collision, scratch));
    try d.read(collision, &result);
    try t.expectEqualSlices(T, &.{ 5, 6, 7 }, &result);
}

fn denseSplitY(d: *Device) !void {
    const alloc = std.heap.page_allocator;
    const first_cols: u32 = 65535 * 16;
    const n = first_cols + 3;
    const right = try alloc.alloc(f64, n);
    defer alloc.free(right);
    const output = try alloc.alloc(f64, 2 * n);
    defer alloc.free(output);
    for (right, 0..) |*value, j| value.* = @as(f64, @floatFromInt(j % 97)) - 48;
    right[first_cols - 1] = -97;
    right[first_cols..][0..3].* = .{ 97, -98, 99 };
    for (0..n) |j| {
        output[2 * j] = std.math.nan(f64);
        output[2 * j + 1] = -123;
    }
    const a = try upload(f64, d, &.{3});
    defer d.free(a) catch {};
    const b = try upload(f64, d, right);
    defer d.free(b) catch {};
    const c = try upload(f64, d, output);
    defer d.free(c) catch {};
    try gpu.blas.gemm(f64, d, .{
        .m = 1,
        .n = n,
        .k = 1,
        .lda = 1,
        .ldb = 1,
        .ldc = 2,
        .accumulation = .fp64_mma,
    }, 1, a, b, 0, c);
    try d.read(c, output);
    for (right, 0..) |value, j| {
        try t.expectEqual(3 * value, output[2 * j]);
        try t.expectEqual(@as(f64, -123), output[2 * j + 1]);
    }
    print("FP64 GEMM split Y boundary and three-column tail passed\n", .{});
}

fn denseTest(comptime T: type, d: *Device, m: u32, n: u32, k: u32, mode: gpu.blas.Accumulation) !void {
    @setFloatMode(.strict);
    const Bits = if (T == f32) u32 else u64;
    const alloc = std.heap.page_allocator;
    const a = try alloc.alloc(T, @as(usize, m) * k);
    defer alloc.free(a);
    const b = try alloc.alloc(T, @as(usize, k) * n);
    defer alloc.free(b);
    const c = try alloc.alloc(T, (@as(usize, m) + 1) * n);
    defer alloc.free(c);
    const lda = m;
    const ldb = k;
    const ldc = m + 1;
    const len = @as(usize, ldc) * n;
    const ordered = mode == .ordered_fma;
    const a_divisor: T = if (ordered) 19 else 16;
    const b_divisor: T = if (ordered) 11 else 8;
    for (a, 0..) |*p, i| p.* = (@as(T, @floatFromInt(i % 23)) - 11) / a_divisor;
    for (b, 0..) |*p, i| p.* = (@as(T, @floatFromInt(i % 11)) - 5) / b_divisor;
    @memset(c[0..len], -71);
    for (0..n) |j| @memset(c[j * ldc ..][0..m], std.math.nan(T));
    const left = try upload(T, d, a[0 .. m * k]);
    defer d.free(left) catch {};
    const right = try upload(T, d, b[0 .. k * n]);
    defer d.free(right) catch {};
    const out = try upload(T, d, c[0..len]);
    defer d.free(out) catch {};
    const g = gpu.blas.Gemm{ .m = m, .n = n, .k = k, .lda = lda, .ldb = ldb, .ldc = ldc, .accumulation = mode };
    try gpu.blas.gemm(T, d, g, -0.5, left, right, 0, out);
    try d.read(out, c[0..len]);
    for (0..n) |j| {
        for (0..m) |i| {
            if (ordered) {
                // Exercise rounding in each FMA and the no-read beta=0 epilogue.
                var sum: T = 0;
                for (0..k) |q| sum = @mulAdd(T, a[q * lda + i], b[j * ldb + q], sum);
                const expected: T = @mulAdd(T, -0.5, sum, 0);
                try t.expectEqual(@as(Bits, @bitCast(expected)), @as(Bits, @bitCast(c[j * ldc + i])));
            } else {
                var sum: f64 = 0;
                for (0..k) |q| sum += @as(f64, a[q * lda + i]) * @as(f64, b[j * ldb + q]);
                try near(T, c[j * ldc + i], -0.5 * sum, 0);
            }
        }
        try t.expectEqual(-71, c[j * ldc + m]);
    }
    const empty = try left.slice(0, 0);
    try gpu.blas.gemm(T, d, g, 0, empty, empty, 0, out);
    try d.read(out, c[0..len]);
    for (0..n) |j| {
        for (0..m) |i| try t.expectEqual(0, c[j * ldc + i]);
        try t.expectEqual(-71, c[j * ldc + m]);
    }
    try t.expectError(error.BufferTooSmall, gpu.blas.gemm(T, d, g, 1, empty, right, 0, out));
    if (k <= n) try t.expectError(error.AliasingNotAllowed, gpu.blas.gemm(T, d, g, 1, out, right, 0, out));
    if (T == f32) {
        var bad = g;
        bad.accumulation = .fp64_mma;
        try t.expectError(error.UnsupportedPrecision, gpu.blas.gemm(T, d, bad, 1, left, right, 0, out));
    }
}

const TransposeCase = enum { tn, nt, nt_aligned, split, split_padded, split_mixed };

fn transposedSplit(d: *Device, g: gpu.blas.Gemm, a: Buffer(f64), b: Buffer(f64), c: Buffer(f64), initial: []const f64) !void {
    const alloc = std.heap.page_allocator;
    const len = try gpu.blas.gemmSplitWorkspaceLen(g);
    const guard: f64 = -123456.5;
    const host = try alloc.alloc(f64, len + 4);
    defer alloc.free(host);
    @memset(host, guard);
    const work = try upload(f64, d, host);
    defer d.free(work) catch {};
    const scratch = try work.slice(2, len + 2);
    try t.expectError(error.BufferTooSmall, gpu.blas.gemmSplit(d, g, 0.75, a, b, 0.5, c, try scratch.slice(0, len - 1)));
    const shared = try d.alloc(f64, @max(a.len, len));
    defer d.free(shared) catch {};
    try t.expectError(error.AliasingNotAllowed, gpu.blas.gemmSplit(d, g, 0.75, shared, b, 0.5, c, try shared.slice(0, len)));
    var too_short = g;
    too_short.k = 7;
    if (gpu.blas.gemmSplitWorkspaceLen(too_short)) |_| return error.ExpectedSplitRejection else |_| {}
    try d.read(work, host);
    for (host) |value| try t.expectEqual(guard, value);
    const unchanged = try alloc.alloc(f64, c.len);
    defer alloc.free(unchanged);
    try d.read(c, unchanged);
    try t.expectEqualSlices(f64, initial, unchanged);

    try gpu.blas.gemmSplit(d, g, 0.75, a, b, 0.5, c, scratch);
    try d.read(work, host);
    try t.expectEqualSlices(f64, &.{ guard, guard }, host[0..2]);
    try t.expectEqualSlices(f64, &.{ guard, guard }, host[len + 2 ..]);
    for (host[2 .. len + 2]) |value| try t.expect(std.math.isFinite(value) and value != guard);
}

fn transposedDense(d: *Device, m: u32, n: u32, k: u32, mode: TransposeCase) !void {
    @setFloatMode(.strict);
    const alloc = std.heap.page_allocator;
    const tn = mode == .tn;
    const padded = mode == .split_padded or mode == .split_mixed;
    const split = padded or mode == .split;
    const g: gpu.blas.Gemm = .{
        .layout = if (tn) .tn else .nt,
        .m = m,
        .n = n,
        .k = k,
        .lda = if (padded) (m + 1) & ~@as(u32, 1) else (if (tn) k else m) + 2,
        .ldb = if (padded) (n + 1) & ~@as(u32, 1) else (if (tn) k else n) + 2,
        .ldc = if (padded) m else m + 3,
        .accumulation = if (split) .fp64_split else .ordered_fma,
    };
    const a_offset: usize = if (padded or mode == .nt_aligned or (split and m % 2 == 0)) 0 else 1;
    const b_offset: usize = if (mode == .split_mixed) 1 else a_offset;
    const a_len = @as(usize, (if (tn) m else k) - 1) * g.lda + (if (tn) k else m);
    const b_len = @as(usize, (if (tn) n else k) - 1) * g.ldb + (if (tn) k else n);
    const a = try alloc.alloc(f64, a_offset + a_len);
    defer alloc.free(a);
    const b = try alloc.alloc(f64, b_offset + b_len);
    defer alloc.free(b);
    const c = try alloc.alloc(f64, 2 + @as(usize, g.ldc) * n);
    defer alloc.free(c);
    @memset(a, std.math.nan(f64));
    @memset(b, std.math.nan(f64));
    @memset(c, -71);
    for (0..k) |p| {
        for (0..m) |i| a[a_offset + (if (tn) i * g.lda + p else p * g.lda + i)] =
            if (!split and i == 0) switch (p) {
                0 => -1,
                1 => 1 + 0x1p-27,
                else => 0,
            } else (@as(f64, @floatFromInt((5 * i + 7 * p) % 17)) - 8) / 16;
        for (0..n) |j| b[b_offset + (if (tn) j * g.ldb + p else p * g.ldb + j)] =
            if (!split and j == 0 and p <= 1)
                (if (p == 0) @as(f64, 1) else 1 - 0x1p-27)
            else
                (@as(f64, @floatFromInt((7 * j + 3 * p) % 13)) - 6) / 8;
    }
    for (0..n) |j| @memset(c[1 + j * g.ldc ..][0..m], -6);
    c[1] = 0;
    const left = try upload(f64, d, a);
    defer d.free(left) catch {};
    const right = try upload(f64, d, b);
    defer d.free(right) catch {};
    const out = try upload(f64, d, c);
    defer d.free(out) catch {};
    const av = try left.slice(a_offset, a.len);
    const bv = try right.slice(b_offset, b.len);
    const cv = try out.slice(1, c.len - 1);

    if (split) {
        try transposedSplit(d, g, av, bv, cv, c[1 .. c.len - 1]);
    } else {
        if (m == 16 and tn or m == 7 and !tn) {
            const unused = try av.slice(0, 0);
            try gpu.blas.gemm(f64, d, g, -0.0, unused, unused, -2, cv);
            const scaled = try alloc.alloc(f64, c.len);
            defer alloc.free(scaled);
            try d.read(out, scaled);
            for (scaled, c, 0..) |actual, old, index| {
                const active = index > 0 and index + 1 < c.len and (index - 1) % g.ldc < m;
                const want = if (active) -2 * old else old;
                try t.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(actual)));
            }
            try d.write(out, c);
        }
        try gpu.blas.gemm(f64, d, g, 0.75, av, bv, 0.5, cv);
    }

    try d.read(out, c);
    try t.expectEqual(@as(f64, -71), c[0]);
    try t.expectEqual(@as(f64, -71), c[c.len - 1]);
    for (0..n) |j| {
        for (0..m) |i| {
            var sum: f64 = 0;
            for (0..k) |p| {
                const ai = a_offset + (if (tn) i * g.lda + p else p * g.lda + i);
                const bi = b_offset + (if (tn) j * g.ldb + p else p * g.ldb + j);
                sum = @mulAdd(f64, a[ai], b[bi], sum);
            }
            const prior: f64 = if (i == 0 and j == 0) 0 else -3;
            const want = @mulAdd(f64, 0.75, sum, prior);
            if (!split and i == 0 and j == 0) try t.expectEqual(@as(f64, -0x1.8p-55), want);
            try t.expectEqual(@as(u64, @bitCast(want)), @as(u64, @bitCast(c[1 + j * g.ldc + i])));
        }
        for (c[1 + j * g.ldc + m ..][0 .. g.ldc - m]) |pad| try t.expectEqual(@as(f64, -71), pad);
    }
}

fn splitReductionOrder(d: *Device) !void {
    // At K=1088, group 17 wraps to plane 0 with 17 planes, so the
    // large terms cancel before adding 1. With 32 planes it combines
    // with plane 1 first and rounds away its unit contribution.
    try checkSplitTree(d, 1, 17, 1);
    try checkSplitTree(d, 16, 32, 0);
}

fn checkSplitTree(d: *Device, comptime side: u32, parts: usize, expected: f64) !void {
    const k = 1088;
    var a: [side * k]f64 = @splat(0);
    const b: [side * k]f64 = @splat(1);
    a[0] = 0x1p54;
    a[4 * side] = 1;
    a[68 * side] = -0x1p54;
    const left = try upload(f64, d, &a);
    defer d.free(left) catch {};
    const right = try upload(f64, d, &b);
    defer d.free(right) catch {};
    const out = try d.alloc(f64, side * side);
    defer d.free(out) catch {};

    var g: gpu.blas.Gemm = .{ .layout = .nt, .accumulation = .fp64_split, .m = side, .n = side, .k = k, .lda = side, .ldb = side, .ldc = side };
    const len = try gpu.blas.gemmSplitWorkspaceLen(g);
    try t.expectEqual(parts * side * side, len);
    const work = try d.alloc(f64, len);
    defer d.free(work) catch {};

    var result: [side * side]f64 = undefined;
    try gpu.blas.gemmSplit(d, g, 1, left, right, 0, out, work);
    try d.read(out, &result);
    for (result, 0..) |value, i| try t.expectEqual(if (i % side == 0) expected else 0, value);

    g.accumulation = .ordered_fma;
    try gpu.blas.gemm(f64, d, g, 1, left, right, 0, out);
    try d.read(out, &result);
    for (result) |value| try t.expectEqual(@as(f64, 0), value);
}

fn gemvTest(comptime T: type, d: *Device, comptime m: u32, comptime n: u32, comptime transposed: bool) !void {
    @setFloatMode(.strict);
    const lda = m + 3;
    const input_len = if (transposed) m else n;
    const output_len = if (transposed) n else m;
    const incx = 3;
    const incy = 2;
    const matrix_span = (n - 1) * lda + m;
    const x_span = (input_len - 1) * incx + 1;
    const y_span = (output_len - 1) * incy + 1;
    var a_host: [matrix_span + 3]T = @splat(std.math.nan(T));
    var x_host: [x_span + 3]T = @splat(std.math.nan(T));
    var y_host: [y_span + 3]T = undefined;
    var actual: [y_span + 3]T = undefined;
    for (0..n) |j| for (0..m) |i| {
        a_host[1 + j * lda + i] = (@as(T, @floatFromInt((7 * j + 3 * i) % 23)) - 11) / 16;
    };
    for (0..input_len) |i| x_host[1 + i * incx] = (@as(T, @floatFromInt(i % 13)) - 6) / 8;
    const a = try upload(T, d, &a_host);
    defer d.free(a) catch {};
    const x = try upload(T, d, &x_host);
    defer d.free(x) catch {};
    const y = try d.alloc(T, y_host.len);
    defer d.free(y) catch {};
    var g = gpu.blas.Gemv{ .m = m, .n = n, .lda = lda, .incx = incx, .incy = incy, .transpose = if (transposed) .transpose else .no_transpose };
    const workspace_len = 16 * output_len;
    const workspace_guard = -219;
    const workspace_initial: [workspace_len + 3]T = @splat(workspace_guard);
    var workspace_actual: [workspace_len + 3]T = undefined;
    const workspace: ?Buffer(T) = if (transposed) null else try upload(T, d, &workspace_initial);
    defer if (workspace) |w| d.free(w) catch {};
    const av = try a.slice(1, 1 + matrix_span);
    const xv = try x.slice(1, 1 + x_span);
    const yv = try y.slice(1, 1 + y_span);
    const guard = -73;
    const alpha = -0.75;
    const modes = [_]struct { reduction: @FieldType(gpu.blas.Gemv, "reduction"), parts: ?gpu.blas.GemvSplitParts = null }{
        .{ .reduction = .ordered_fma },
        .{ .reduction = .warp_tree },
        .{ .reduction = .block_tree },
        .{ .reduction = .tile_tree },
        .{ .reduction = .tile_tree, .parts = .four },
        .{ .reduction = .tile_tree, .parts = .eight },
        .{ .reduction = .tile_tree, .parts = .sixteen },
    };
    for (modes) |mode| {
        if ((transposed and mode.reduction == .tile_tree) or
            (!transposed and (mode.reduction == .warp_tree or mode.reduction == .block_tree))) continue;
        g.reduction = mode.reduction;
        for ([_]T{ -0.0, 0.625 }) |beta| {
            @memset(&y_host, guard);
            for (0..output_len) |i| y_host[1 + i * incy] = if (beta == 0) std.math.nan(T) else @as(T, @floatFromInt(i % 11)) / 8;
            try d.write(y, &y_host);
            if (mode.parts) |parts| {
                const w = workspace.?;
                const used = try gpu.blas.gemvSplitWorkspaceLen(g.m, parts);
                try d.write(w, &workspace_initial);
                try gpu.blas.gemvSplit(T, d, g, parts, alpha, av, xv, beta, yv, try w.slice(1, 1 + used));
                try d.read(w, &workspace_actual);
                try t.expectEqual(@as(T, workspace_guard), workspace_actual[0]);
                for (workspace_actual[1 + used ..]) |value| try t.expectEqual(@as(T, workspace_guard), value);
            } else {
                try gpu.blas.gemv(T, d, g, alpha, av, xv, beta, yv);
            }
            try d.read(y, &actual);
            for (0..output_len) |i| {
                var sum: T = 0;
                for (0..input_len) |q| {
                    const a_index = if (transposed) i * lda + q else q * lda + i;
                    sum = @mulAdd(T, a_host[1 + a_index], x_host[1 + q * incx], sum);
                }
                const at = 1 + i * incy;
                const expected = if (beta == 0) alpha * sum else @mulAdd(T, alpha, sum, beta * y_host[at]);
                // The dyadic test data make both reduction orders exact.
                try t.expectEqual(expected, actual[at]);
            }
            try t.expectEqual(@as(T, guard), actual[0]);
            for (actual[2 .. 1 + y_span], 0..) |value, i| {
                if (i % incy == 0) try t.expectEqual(@as(T, guard), value);
            }
            for (actual[1 + y_span ..]) |value| try t.expectEqual(@as(T, guard), value);
        }
    }
}

fn gemvGuards(comptime T: type, d: *Device, reduction: @FieldType(gpu.blas.Gemv, "reduction")) !void {
    const inputs: [42]T = @splat(1);
    const arena = try upload(T, d, &inputs);
    defer d.free(arena) catch {};
    const a = try arena.slice(0, 15);
    const x = try arena.slice(18, 25);
    const y = try arena.slice(25, 30);
    const empty = try arena.slice(0, 0);
    const g = gpu.blas.Gemv{ .m = 3, .n = 4, .lda = 4, .incx = 2, .incy = 2, .reduction = reduction };
    var bad = g;
    bad.lda = g.m - 1;
    try t.expectError(error.InvalidStride, gpu.blas.gemv(T, d, bad, 1, a, x, 0, y));
    bad = g;
    bad.incx = 0;
    try t.expectError(error.InvalidStride, gpu.blas.gemv(T, d, bad, 1, a, x, 0, y));
    bad = g;
    bad.incy = 0;
    try t.expectError(error.InvalidStride, gpu.blas.gemv(T, d, bad, 0, empty, empty, 1, y));
    bad = g;
    bad.reduction = .warp_tree;
    try t.expectError(error.UnsupportedMode, gpu.blas.gemv(T, d, bad, 1, a, x, 0, y));
    bad.reduction = .block_tree;
    try t.expectError(error.UnsupportedMode, gpu.blas.gemv(T, d, bad, 1, a, x, 0, y));
    try t.expectError(error.BufferTooSmall, gpu.blas.gemv(T, d, g, 1, try a.slice(0, 14), x, 0, y));
    try t.expectError(error.BufferTooSmall, gpu.blas.gemv(T, d, g, 1, a, try x.slice(0, 6), 0, y));
    try t.expectError(error.BufferTooSmall, gpu.blas.gemv(T, d, g, 1, a, x, 0, try y.slice(0, 4)));
    try t.expectError(error.AliasingNotAllowed, gpu.blas.gemv(T, d, g, 1, a, x, 0, try a.slice(0, 5)));
    try t.expectError(error.AliasingNotAllowed, gpu.blas.gemv(T, d, g, 1, a, x, 0, try arena.slice(15, 20)));
    const max = std.math.maxInt(u32);
    try t.expectError(error.BufferTooSmall, gpu.blas.gemv(T, d, .{ .m = max, .n = max, .lda = max, .incx = max, .incy = max }, 1, a, x, 0, y));

    var actual: [5]T = undefined;
    try d.read(y, &actual);
    try t.expectEqualSlices(T, &.{ 1, 1, 1, 1, 1 }, &actual);
    // A and x may share reads, and y can be an adjacent view of the allocation.
    try gpu.blas.gemv(T, d, g, 1, a, a, 1, y);
    try d.read(y, &actual);
    try t.expectEqualSlices(T, &.{ 5, 1, 5, 1, 5 }, &actual);

    const nan = std.math.nan(T);
    try d.write(y, &.{ nan, -71, nan, -71, nan });
    bad = g;
    bad.lda = 0;
    bad.incx = 0;
    try gpu.blas.gemv(T, d, bad, -0.0, empty, y, -0.0, y);
    try d.read(y, &actual);
    try t.expectEqualSlices(T, &.{ 0, -71, 0, -71, 0 }, &actual);
    try d.write(y, &.{ 2, -71, 3, -71, 4 });
    try gpu.blas.gemv(T, d, .{ .m = 3, .n = 0, .lda = 0, .incx = 0, .incy = 2, .reduction = reduction }, nan, empty, empty, -2, y);
    try gpu.blas.gemv(T, d, .{ .m = 0, .n = 3, .lda = 0, .incx = 0, .incy = 2, .transpose = .transpose, .reduction = .warp_tree }, nan, empty, empty, 0.5, y);
    try gpu.blas.gemv(T, d, bad, 0, empty, empty, 1, y);
    try gpu.blas.gemv(T, d, .{ .m = 0, .n = 42, .lda = 0, .incx = 0, .incy = 0 }, 1, empty, empty, nan, empty);
    try gpu.blas.gemv(T, d, .{ .m = 42, .n = 0, .lda = 0, .incx = 0, .incy = 0, .transpose = .transpose }, 1, empty, empty, nan, empty);
    try d.read(y, &actual);
    try t.expectEqualSlices(T, &.{ -2, -71, -3, -71, -4 }, &actual);
    if (reduction == .tile_tree) {
        try t.expectError(error.BufferTooSmall, gpu.blas.gemvSplit(T, d, g, .four, 1, a, x, 0, y, try arena.slice(0, 11)));
        try t.expectError(error.AliasingNotAllowed, gpu.blas.gemvSplit(T, d, g, .four, 1, a, x, 0, y, try arena.slice(6, 18)));
        try t.expectError(error.AliasingNotAllowed, gpu.blas.gemvSplit(T, d, g, .four, 1, a, x, 0, y, try arena.slice(18, 30)));
        try t.expectError(error.AliasingNotAllowed, gpu.blas.gemvSplit(T, d, g, .four, 1, a, x, 0, y, try arena.slice(25, 37)));
        try gpu.blas.gemvSplit(T, d, bad, .eight, -0.0, empty, empty, 0.5, y, empty);
        try d.read(y, &actual);
        try t.expectEqualSlices(T, &.{ -1, -71, -1.5, -71, -2 }, &actual);
        var inactive = g;
        inactive.n = 0;
        try gpu.blas.gemvSplit(T, d, inactive, .four, nan, empty, empty, 0, y, empty);
        try d.read(y, &actual);
        try t.expectEqualSlices(T, &.{ 0, -71, 0, -71, 0 }, &actual);
    }
}

fn gemvOrder(comptime T: type, d: *Device) !void {
    const limit: T = if (T == f32) 0x1p24 else 0x1p53;
    const a = try upload(T, d, &.{ limit, 1, -limit, 1 });
    defer d.free(a) catch {};
    const x = try upload(T, d, &.{ 1, 1, 1, 1 });
    defer d.free(x) catch {};
    const y = try d.alloc(T, 1);
    defer d.free(y) catch {};
    var actual: [1]T = undefined;
    const normal = gpu.blas.Gemv{ .m = 1, .n = 4, .lda = 1 };
    var transposed = gpu.blas.Gemv{ .m = 4, .n = 1, .lda = 4, .transpose = .transpose };
    try gpu.blas.gemv(T, d, normal, 1, a, x, 0, y);
    try d.read(y, &actual);
    try t.expectEqual(@as(T, 1), actual[0]);
    try gpu.blas.gemv(T, d, transposed, 1, a, x, 0, y);
    try d.read(y, &actual);
    try t.expectEqual(@as(T, 1), actual[0]);
    transposed.reduction = .warp_tree;
    for (0..2) |_| {
        try gpu.blas.gemv(T, d, transposed, 1, a, x, 0, y);
        try d.read(y, &actual);
        try t.expectEqual(@as(T, 2), actual[0]);
    }
    transposed.reduction = .block_tree;
    try gpu.blas.gemv(T, d, transposed, 1, a, x, 0, y);
    try d.read(y, &actual);
    try t.expectEqual(@as(T, 2), actual[0]);
}

fn gemvTiledOrder(comptime T: type, d: *Device) !void {
    const limit: T = if (T == f32) 0x1p24 else 0x1p53;
    var values: [1026]T = @splat(0);
    values[0..2].* = .{ limit, 1 };
    values[1024..1026].* = .{ -limit, 1 };
    const ones: [values.len]T = @splat(1);
    const a = try upload(T, d, &values);
    defer d.free(a) catch {};
    const x = try upload(T, d, &ones);
    defer d.free(x) catch {};
    const y = try d.alloc(T, 1);
    defer d.free(y) catch {};
    var actual: [1]T = undefined;
    var shape = gpu.blas.Gemv{ .m = 1, .n = values.len, .lda = 1 };
    try gpu.blas.gemv(T, d, shape, 1, a, x, 0, y);
    try d.read(y, &actual);
    try t.expectEqual(@as(T, 1), actual[0]);
    shape.reduction = .tile_tree;
    // Each lane sees columns 1024 apart in the same lane-local FMA chain.
    for (0..2) |_| {
        try gpu.blas.gemv(T, d, shape, 1, a, x, 0, y);
        try d.read(y, &actual);
        try t.expectEqual(@as(T, 2), actual[0]);
    }
}

// Padding to 33 columns forces the shared-memory implementation. Its
// extra positive zeros leave the two reduction trees unchanged.
fn gemvRegisterTree(comptime T: type, d: *Device, m: u32, depths: []const u32) !void {
    const U = if (T == f32) u32 else u64;
    const padded = 33;
    const lda = m + 3;
    const allocator = std.heap.page_allocator;
    const matrix = try allocator.alloc(T, padded * lda);
    defer allocator.free(matrix);
    const expected = try allocator.alloc(T, m * 2);
    defer allocator.free(expected);
    const actual = try allocator.alloc(T, expected.len);
    defer allocator.free(actual);
    var vector: [padded * 3]T = @splat(std.math.nan(T));
    const a = try d.alloc(T, matrix.len);
    defer d.free(a) catch {};
    const x = try d.alloc(T, vector.len);
    defer d.free(x) catch {};
    const y = try d.alloc(T, expected.len);
    defer d.free(y) catch {};
    const nan_bits: U = @bitCast(std.math.nan(T));
    for (depths) |depth| {
        @memset(matrix, std.math.nan(T));
        for (0..padded) |q| {
            vector[3 * q] = if (q < depth) @as(T, @floatFromInt(5 * q + 3)) / 71 else 1;
            for (matrix[q * lda ..][0..m], 0..) |*v, i| {
                v.* = if (q >= depth) 0 else switch (i % 31) {
                    0 => -0.0,
                    1 => @bitCast(@as(U, 1)),
                    2 => @bitCast(nan_bits | @as(U, @intCast(q + 1))),
                    3 => if (q % 2 == 0) std.math.inf(T) else -std.math.inf(T),
                    4 => if (q == 1) @bitCast(nan_bits | 7) else -1.0,
                    else => @as(T, @floatFromInt((19 * i + 47 * q) % 113)) / 37 - 1.5,
                };
            }
        }
        try d.write(a, matrix);
        for ([_]T{ -0.0, 0.625, -1.0, 1.0 }) |beta| {
            if (beta == -1 and depth > 1) vector[3] = -@as(T, @bitCast(nan_bits | 13));
            if (beta == 1) {
                // Exercise competing NaN signs and payloads in A and x.
                for (0..depth) |q| vector[3 * q] = -@as(T, @bitCast(nan_bits | @as(U, @intCast(129 + q))));
            }
            try d.write(x, &vector);
            for ([_]u32{ padded, depth }, [_][]T{ expected, actual }) |n, result| {
                @memset(result, -73);
                for (0..m) |i| result[2 * i] = if (beta == 0) std.math.nan(T) else 0.75;
                try d.write(y, result);
                const g = gpu.blas.Gemv{ .m = m, .n = n, .lda = lda, .incx = 3, .incy = 2, .reduction = .tile_tree };
                try gpu.blas.gemv(T, d, g, -0.75, try a.slice(0, (n - 1) * lda + m), try x.slice(0, (n - 1) * 3 + 1), beta, y);
                try d.read(y, result);
            }
            for (actual, expected, 0..) |got, want, i| {
                if (i % 2 != 0) try t.expectEqual(@as(T, -73), got);
                try t.expectEqual(@as(U, @bitCast(want)), @as(U, @bitCast(got)));
            }
        }
    }
}

// Exact dyadic inputs alone cannot detect a change to the number of
// columns per thread or the two stages of the reduction. In each row
// place three terms so that one unit is either retained or rounded away.
fn gemvCancellation(comptime T: type, d: *Device) !void {
    const m = 2052;
    const n = 513;
    const lda = 2056;
    const limit: T = if (T == f32) 0x1p24 else 0x1p53;
    const stride = if (T == f32) 32 else 64;
    const groups = if (T == f32) 4 else 8;
    const columns = [4][2]usize{
        .{ stride / 2, stride }, // same chain cancels, then add 1
        .{ stride, 2 * stride }, // same chain rounds before cancellation
        .{ 1, groups / 2 }, // first XOR cancels, then add 1
        .{ 1, groups }, // first warp rounds before merging warps
    };
    const allocator = std.heap.page_allocator;
    const host = try allocator.alloc(T, lda * n + 1);
    defer allocator.free(host);
    const ones: [n]T = @splat(1);
    const x = try upload(T, d, &ones);
    defer d.free(x) catch {};
    const y = try d.alloc(T, m);
    defer d.free(y) catch {};
    var actual: [m]T = undefined;
    // The aligned view uses packed loads. The next view starts one
    // element later and must agree through the scalar-row kernel.
    for (0..2) |offset| {
        @memset(host, 0);
        for (0..m) |i| {
            const locations = columns[i % columns.len];
            host[offset + i] = limit;
            host[offset + i + locations[0] * lda] = 1;
            host[offset + i + locations[1] * lda] = -limit;
        }
        const a = try upload(T, d, host);
        defer d.free(a) catch {};
        const g = gpu.blas.Gemv{ .m = m, .n = n, .lda = lda, .reduction = .tile_tree };
        try gpu.blas.gemv(T, d, g, 1, try a.slice(offset, offset + lda * n), x, 0, y);
        try d.read(y, &actual);
        for (actual, 0..) |value, i| try t.expectEqual(@as(T, if (i % 2 == 0) 1 else 0), value);
    }
}

fn sparseTest(comptime T: type, d: *Device) !void {
    var indices = [_]u32{ 0, 1, 2, 0, 1, 2, 3 };
    const source = gpu.sparse.Csr(T){
        .columns = 4,
        .row_offsets = &.{ 0, 3, 3, 6, 7 },
        .column_indices = &indices,
        .values = &.{ 2, -1, 0.25, -1, 2, -1, 0.5 },
    };
    const a = try gpu.sparse.Plan(T).init(d, source);
    indices[0] = 99999;
    const x = try d.alloc(T, 90);
    defer d.free(x) catch {};
    const y = try d.alloc(T, 108);
    defer d.free(y) catch {};
    var xh: [90]T = undefined;
    var yh: [108]T = undefined;
    for (0..18) |j| {
        const col: T = @floatFromInt(j + 1);
        xh[j * 5 ..][0..5].* = .{ col, 2 * col, 3 * col, 4 * col, -433 };
    }
    try d.write(x, &xh);
    for ([_]u32{ 1, 3, 8, 9, 18 }) |k| {
        @memset(&yh, -71);
        try d.write(y, &yh);
        try a.multiply(d, .{ .rhs = k, .ldx = 5, .ldy = 6 }, 1, x, 0, y);
        try d.read(y, &yh);
        for (0..18) |j| {
            const col: T = @floatFromInt(j + 1);
            if (j < k) try t.expectEqualSlices(T, &.{ 0.75 * col, 0, 0, 2 * col, -71, -71 }, yh[j * 6 ..][0..6]) else for (yh[j * 6 ..][0..6]) |v| try t.expectEqual(-71, v);
        }
    }
    try t.expectError(error.InvalidStride, a.multiply(d, .{ .ldx = 3 }, 1, x, 0, y));
    try t.expectError(error.AliasingNotAllowed, a.multiply(d, .{}, 1, x, 0, x));
    const tmp = try d.alloc(T, 12);
    defer d.free(tmp) catch {};
    const scratch = [3]Buffer(T){ try tmp.slice(0, 4), try tmp.slice(4, 8), try tmp.slice(8, 12) };
    const small = try y.slice(0, 4);
    try gpu.patterns.chebyshev(T, d, a, &.{ 0, 1 }, .{ .scale = 2, .shift = 1 }, try x.slice(0, 4), small, scratch);
    try d.read(small, yh[0..4]);
    try t.expectEqualSlices(T, &.{ 2.5, 2, 3, 8 }, yh[0..4]);
    try a.deinit(d);
    try t.expectError(error.StaleBuffer, a.shape(d));
    try t.expectError(error.InvalidCsr, gpu.sparse.Plan(T).init(d, source));
}
// Exercise the last register panel, both halves of a warp, a partial block,
// and the two roundings that can change the very last pivot.
noinline fn potrfGuards(comptime T: type, d: *Device, n: u32) !void {
    @setFloatMode(.strict);
    const count = 17;
    const ld = n + 1;
    const stride = ld * n + 3;
    const span = stride * count;
    const marker: T = -73;
    const capacity = (33 * 32 + 3) * count;
    var input: [capacity]T = undefined;
    var want: [capacity]T = undefined;
    var actual: [capacity]T = undefined;
    var expected: [count]u32 = @splat(0);
    var statuses: [count]u32 = @splat(91);
    @memset(input[0..span], std.math.nan(T));
    @memset(want[0..span], marker);
    @memset(actual[0..span], marker);
    const last = (n - 1) * (ld + 1);
    const prior = last - ld - 1;
    for (0..count) |index| {
        const a = input[index * stride ..][0..stride];
        const l = want[index * stride ..][0..stride];
        for (0..n) |j| {
            a[j * (ld + 1)] = 1;
            @memset(a[j * (ld + 1) + 1 .. j * ld + n], 0);
        }
        switch (index) {
            1 => {
                a[last] = -1;
                expected[index] = n;
            },
            2 => {
                a[0] = -1;
                a[last] = std.math.inf(T);
                expected[index] = gpu.lapack.status.nonfinite;
            },
            3 => {
                a[prior] = std.math.floatTrueMin(T);
                a[prior + 1] = std.math.floatMax(T);
                expected[index] = gpu.lapack.status.arithmetic;
            },
            4 => a[1] = -0.0,
            else => {},
        }
        if (expected[index] != 0) continue;
        for (0..n) |j| @memcpy(l[j * (ld + 1) .. j * ld + n], a[j * (ld + 1) .. j * ld + n]);
        if (index == 8) {
            a[prior] = 9;
            a[prior + 1] = if (T == f32) 1.69 else 1.55;
            a[last] = 8;
            l[prior] = 3;
            l[prior + 1] = a[prior + 1] * (@as(T, 1) / 3);
            try t.expect(l[prior + 1] != a[prior + 1] / 3);
            l[last] = @sqrt(@mulAdd(T, -l[prior + 1], l[prior + 1], a[last]));
        } else if (index == count - 1) {
            // The rounded square is slightly larger than the exact one.
            // An unfused subtraction would reject this positive pivot.
            const edge: T = 0.52;
            a[prior + 1] = edge;
            a[last] = edge * edge;
            l[prior + 1] = edge;
            l[last] = @sqrt(@mulAdd(T, -edge, edge, a[last]));
            try t.expect(l[last] > 0);
        }
    }
    const a = try upload(T, d, input[0..span]);
    defer d.free(a) catch {};
    const l = try upload(T, d, actual[0..span]);
    defer d.free(l) catch {};
    const info = try upload(u32, d, &statuses);
    defer d.free(info) catch {};
    try gpu.lapack.potrf(T, d, .{
        .n = n,
        .count = count,
        .input_ld = ld,
        .output_ld = ld,
        .input_distance = stride,
        .output_distance = stride,
    }, a, l, info);
    try d.read(info, &statuses);
    try d.read(l, actual[0..span]);
    try t.expectEqualSlices(u32, &expected, &statuses);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want[0..span]), std.mem.sliceAsBytes(actual[0..span]));
}

fn lapackTest(comptime T: type, d: *Device, n: u32) !void {
    const count = 5;
    const ld = n + 2;
    const stride = ld * n + 3;
    const span = stride * count;
    const distance = n + 1;
    const marker: T = -77;
    var a: [(34 * 32 + 3) * count]T = undefined;
    var q: [a.len]T = undefined;
    var values: [33 * count]T = undefined;
    var status: [count]u32 = undefined;
    @memset(a[0..span], marker);
    for (0..count) |b| for (0..n) |j| for (0..n) |i| {
        a[b * stride + j * ld + i] = if (i == j) 4 else if (i + 1 == j or j + 1 == i) -1 else 0;
    };
    a[stride] = -1;
    a[2 * stride] = std.math.inf(T);
    if (n > 1) a[3 * stride + ld] = 0.25;
    const left = try upload(T, d, a[0..span]);
    defer d.free(left) catch {};
    const out = try d.alloc(T, span);
    defer d.free(out) catch {};
    const w = try d.alloc(T, distance * count);
    defer d.free(w) catch {};
    const info = try d.alloc(u32, count);
    defer d.free(info) catch {};
    const g = gpu.lapack.MatrixBatch{ .n = n, .count = count, .input_ld = ld, .output_ld = ld, .input_distance = stride, .output_distance = stride };
    @memset(q[0..span], marker);
    try d.write(out, q[0..span]);
    try gpu.lapack.potrf(T, d, g, left, out, info);
    try d.read(out, q[0..span]);
    try d.read(info, &status);
    try t.expectEqualSlices(u32, &.{ 0, 1, gpu.lapack.status.nonfinite, 0, 0 }, &status);
    const tol: f64 = if (T == f32) 2e-4 else 3e-12;
    for (0..count) |b| {
        const base = b * stride;
        for (0..n) |j| for (0..ld) |i| {
            const at = base + j * ld + i;
            if (i >= n or i < j or status[b] != 0) {
                try t.expectEqual(marker, q[at]);
            } else {
                var product: f64 = 0;
                for (0..j + 1) |k| product += @as(f64, q[base + k * ld + i]) * q[base + k * ld + j];
                try near(f64, product, a[at], tol);
            }
        };
        for (q[base + ld * n .. base + stride]) |v| try t.expectEqual(marker, v);
    }
    try t.expectError(error.AliasingNotAllowed, gpu.lapack.potrf(T, d, g, left, left, info));
    @memset(q[0..span], marker);
    @memset(values[0 .. distance * count], marker);
    try d.write(out, q[0..span]);
    try d.write(w, values[0 .. distance * count]);
    try gpu.eigensolver.syev(T, d, .{ .matrix = g, .value_distance = distance }, left, w, out, info);
    try d.read(info, &status);
    try d.read(out, q[0..span]);
    try d.read(w, values[0 .. distance * count]);
    try t.expectEqualSlices(u32, &.{ 0, 0, gpu.lapack.status.nonfinite, if (n > 1) gpu.lapack.status.asymmetric else 0, 0 }, &status);
    for (0..count) |b| {
        const base = b * stride;
        const val = values[b * distance ..][0..distance];
        try t.expectEqual(marker, val[n]);
        if (status[b] != 0) {
            for (val) |v| try t.expectEqual(marker, v);
            for (q[base..][0..stride]) |v| try t.expectEqual(marker, v);
            continue;
        }
        for (0..n) |j| {
            if (j > 0) try t.expect(val[j] >= val[j - 1]);
            if (b == 0) {
                const angle = std.math.pi * @as(f64, @floatFromInt(j + 1)) / @as(f64, @floatFromInt(n + 1));
                try near(T, val[j], 4 - 2 * @cos(angle), tol);
            }
            for (0..n) |i| {
                var product: f64 = 0;
                var gram: f64 = 0;
                for (0..n) |k| {
                    const v: f64 = q[base + j * ld + k];
                    product += @as(f64, a[base + k * ld + i]) * v;
                    gram += @as(f64, q[base + i * ld + k]) * v;
                }
                try near(f64, product, @as(f64, val[j]) * q[base + j * ld + i], tol);
                try near(f64, gram, if (i == j) 1 else 0, tol);
            }
            for (q[base + j * ld + n .. base + (j + 1) * ld]) |v| try t.expectEqual(marker, v);
        }
        for (q[base + ld * n .. base + stride]) |v| try t.expectEqual(marker, v);
    }
    if (n > 1) {
        @memset(q[0..span], marker);
        try d.write(out, q[0..span]);
        try gpu.eigensolver.syev(T, d, .{ .matrix = g, .value_distance = distance, .max_sweeps = 0 }, left, w, out, info);
        try d.read(info, &status);
        try t.expectEqual(gpu.lapack.status.iteration_limit, status[0]);
        try d.read(out, q[0..span]);
        for (q[0..stride]) |v| try t.expectEqual(marker, v);
    }
}

fn solveFactorEntry(row: usize, column: usize, batch: usize) f64 {
    if (row == column) return @floatFromInt(2 + batch % 3);
    const bits: i32 = @intCast((row * 7 + column * 3 + batch * 11) % 9);
    return @as(f64, @floatFromInt(bits - 4)) * 0.0625;
}

fn solveAnswer(row: usize, column: usize, batch: usize) f64 {
    const bits: i32 = @intCast((row * 5 + column * 11 + batch * 13) % 17);
    return @as(f64, @floatFromInt(bits - 8)) * 0.25;
}

noinline fn potrsChain(comptime T: type, d: *Device, n: u32, nrhs: u32, padded: bool) !void {
    const count = 17;
    const a_ld = n + @as(u32, if (padded) 1 else 0);
    const l_ld = n + @as(u32, if (padded) 2 else 0);
    const b_ld = n + @as(u32, if (padded) 3 else 0);
    const x_ld = n + @as(u32, if (padded) 4 else 0);
    const a_stride = a_ld * n + @as(u32, if (padded) 1 else 0);
    const l_stride = l_ld * n + @as(u32, if (padded) 2 else 0);
    const b_stride = b_ld * nrhs + @as(u32, if (padded) 3 else 0);
    const x_stride = x_ld * nrhs + @as(u32, if (padded) 4 else 0);
    const poison = std.math.nan(T);
    const marker: T = -973;
    var matrices: [(33 * 32 + 1) * count]T = undefined;
    var factors: [(34 * 32 + 2) * count]T = undefined;
    var inputs: [(35 * gpu.lapack.max_rhs + 3) * count]T = undefined;
    var outputs: [(36 * gpu.lapack.max_rhs + 4) * count]T = undefined;
    const a = matrices[0 .. a_stride * count];
    const l = factors[0 .. l_stride * count];
    const b = inputs[0 .. b_stride * count];
    const x = outputs[0 .. x_stride * count];
    @memset(a, poison);
    @memset(l, poison);
    @memset(b, poison);
    @memset(x, marker);
    for (0..count) |batch| {
        for (0..n) |j| for (j..n) |i| {
            var entry: f64 = 0;
            for (0..j + 1) |k| entry += solveFactorEntry(i, k, batch) * solveFactorEntry(j, k, batch);
            a[batch * a_stride + j * a_ld + i] = @floatCast(entry);
        };
        for (0..nrhs) |j| for (0..n) |i| {
            var entry: f64 = 0;
            for (0..n) |k| {
                const ai = a[batch * a_stride + @min(k, i) * a_ld + @max(k, i)];
                entry += @as(f64, ai) * solveAnswer(k, j, batch);
            }
            b[batch * b_stride + j * b_ld + i] = @floatCast(entry);
        };
    }
    // A failed POTRF entry takes precedence over this poisoned RHS. Also
    // reject a bad last RHS on a different matrix without committing its
    // earlier columns.
    a[a_stride] = -1;
    b[b_stride] = poison;
    a[2 * a_stride] = std.math.inf(T);
    b[3 * b_stride + (nrhs - 1) * b_ld + n - 1] = poison;
    const ma = try upload(T, d, a);
    defer d.free(ma) catch {};
    const ml = try upload(T, d, l);
    defer d.free(ml) catch {};
    const mb = try upload(T, d, b);
    defer d.free(mb) catch {};
    const mx = try upload(T, d, x);
    defer d.free(mx) catch {};
    const factor_info = try d.alloc(u32, count);
    defer d.free(factor_info) catch {};
    const solve_info = try d.alloc(u32, count);
    defer d.free(solve_info) catch {};
    try gpu.lapack.potrf(T, d, .{
        .n = n,
        .count = count,
        .input_ld = if (padded) a_ld else null,
        .output_ld = if (padded) l_ld else null,
        .input_distance = if (padded) a_stride else null,
        .output_distance = if (padded) l_stride else null,
    }, ma, ml, factor_info);
    try gpu.lapack.potrs(T, d, .{
        .n = n,
        .nrhs = nrhs,
        .count = count,
        .factor_ld = if (padded) l_ld else null,
        .rhs_ld = if (padded) b_ld else null,
        .solution_ld = if (padded) x_ld else null,
        .factor_distance = if (padded) l_stride else null,
        .rhs_distance = if (padded) b_stride else null,
        .solution_distance = if (padded) x_stride else null,
        .factor_info = factor_info,
    }, ml, mb, mx, solve_info);

    var upstream: [count]u32 = undefined;
    var result: [count]u32 = undefined;
    try d.read(factor_info, &upstream);
    try d.read(solve_info, &result);
    try d.read(ml, l);
    try d.read(mx, x);
    const tolerance: f64 = if (T == f32) 3e-5 else 5e-13;
    for (0..count) |batch| {
        const wanted_factor_status: u32 = switch (batch) {
            1 => 1,
            2 => gpu.lapack.status.nonfinite,
            else => gpu.lapack.status.success,
        };
        const wanted_solve_status = if (batch == 3) gpu.lapack.status.nonfinite else wanted_factor_status;
        try t.expectEqual(wanted_factor_status, upstream[batch]);
        try t.expectEqual(wanted_solve_status, result[batch]);
        for (l[batch * l_stride ..][0..l_stride], 0..) |value, at| {
            const row = at % l_ld;
            const column = at / l_ld;
            if (wanted_factor_status == 0 and column < n and row < n and row >= column) {
                try near(T, value, solveFactorEntry(row, column, batch), tolerance);
            } else {
                try t.expect(std.math.isNan(value));
            }
        }
        for (x[batch * x_stride ..][0..x_stride], 0..) |value, at| {
            const row = at % x_ld;
            const column = at / x_ld;
            if (wanted_solve_status == 0 and column < nrhs and row < n) {
                try near(T, value, solveAnswer(row, column, batch), tolerance);
            } else {
                try t.expectEqual(marker, value);
            }
        }
    }
}

fn potrsGuards(comptime T: type, d: *Device, comptime n: u32) !void {
    const lp = gpu.lapack;
    const nrhs = 2;
    const count = 5;
    const marker: T = -547;
    const matrix_size = n * n;
    const rhs_size = n * nrhs;
    var factor: [count * matrix_size]T = @splat(std.math.nan(T));
    var rhs: [count * rhs_size]T = @splat(1);
    const unchanged: [count * rhs_size]T = @splat(marker);
    const untouched_info: [count]u32 = @splat(91);
    for (0..count) |batch| for (0..n) |j| {
        factor[batch * matrix_size + j * (n + 1)] = 1;
        @memset(factor[batch * matrix_size + j * n + j + 1 .. batch * matrix_size + (j + 1) * n], 0);
    };
    // Zero divided by a finite subnormal remains zero in each substitution.
    // Multiplying by its overflowing reciprocal would signal an error.
    factor[0] = std.math.floatTrueMin(T);
    for (0..nrhs) |column| rhs[column * n] = 0;
    factor[matrix_size + 3 * (n + 1)] = 0;
    factor[matrix_size + 4 * (n + 1)] = -1;
    factor[2 * matrix_size + n + n - 1] = std.math.inf(T);
    rhs[3 * rhs_size + rhs_size - 1] = std.math.nan(T);
    factor[4 * matrix_size] = 0.5;
    rhs[4 * rhs_size + n] = std.math.floatMax(T);
    const ml = try upload(T, d, &factor);
    defer d.free(ml) catch {};
    const mb = try upload(T, d, &rhs);
    defer d.free(mb) catch {};
    const mx = try upload(T, d, &unchanged);
    defer d.free(mx) catch {};
    const info = try upload(u32, d, &untouched_info);
    defer d.free(info) catch {};
    const g = lp.CholeskySolve{ .n = n, .nrhs = nrhs, .count = count };
    var invalid = g;
    invalid.n = lp.max_order + 1;
    try t.expectError(error.InvalidShape, lp.potrs(T, d, invalid, ml, mb, mx, info));
    invalid = g;
    invalid.nrhs = lp.max_rhs + 1;
    try t.expectError(error.InvalidShape, lp.potrs(T, d, invalid, ml, mb, mx, info));
    invalid.nrhs = 0;
    try t.expectError(error.InvalidShape, lp.potrs(T, d, invalid, ml, mb, mx, info));
    invalid = g;
    invalid.rhs_ld = n - 1;
    try t.expectError(error.InvalidStride, lp.potrs(T, d, invalid, ml, mb, mx, info));
    invalid = g;
    invalid.solution_distance = rhs_size - 1;
    try t.expectError(error.InvalidStride, lp.potrs(T, d, invalid, ml, mb, mx, info));
    invalid = g;
    invalid.factor_distance = std.math.maxInt(usize);
    try t.expectError(error.SizeOverflow, lp.potrs(T, d, invalid, ml, mb, mx, info));
    invalid = g;
    invalid.factor_info = info;
    try t.expectError(error.AliasingNotAllowed, lp.potrs(T, d, invalid, ml, mb, mx, info));
    invalid.factor_info = try info.slice(0, count - 1);
    try t.expectError(error.BufferTooSmall, lp.potrs(T, d, invalid, ml, mb, mx, info));
    try t.expectError(error.AliasingNotAllowed, lp.potrs(T, d, g, ml, mb, mb, info));
    try t.expectError(error.BufferTooSmall, lp.potrs(T, d, g, ml, mb, try mx.slice(0, rhs_size), info));
    var x: [unchanged.len]T = undefined;
    var status_values: [count]u32 = undefined;
    try d.read(mx, &x);
    try d.read(info, &status_values);
    try t.expectEqualSlices(T, &unchanged, &x);
    try t.expectEqualSlices(u32, &untouched_info, &status_values);

    try lp.potrs(T, d, g, ml, mb, mx, info);
    try d.read(mx, &x);
    try d.read(info, &status_values);
    try t.expectEqualSlices(u32, &.{ lp.status.success, 4, lp.status.nonfinite, lp.status.nonfinite, lp.status.arithmetic }, &status_values);
    for (x[0..rhs_size], 0..) |value, at| try t.expectEqual(@as(T, if (at % n == 0) 0 else 1), value);
    try t.expectEqualSlices(T, unchanged[rhs_size..], x[rhs_size..]);
}
fn fftTest(comptime T: type, d: *Device, n: u32, batch: u32) !void {
    const C = gpu.Complex(T);
    const plan = try gpu.fft.Plan(T).init(d, n);
    try t.expectEqual(n, try plan.length(d));
    const s: usize = if (batch == 3) 2 else 1;
    const dist: usize = n * s + 1;
    const input_len = dist * batch;
    const output_len = @as(usize, n) * (batch + 1);
    const alloc = std.heap.page_allocator;
    var x = try alloc.alloc(C, input_len);
    defer alloc.free(x);
    const y = try alloc.alloc(C, output_len);
    defer alloc.free(y);
    const z = try alloc.alloc(C, input_len);
    defer alloc.free(z);
    const marker = C{ .re = -99, .im = 67 };
    @memset(x, marker);
    @memset(y, marker);
    @memset(z, marker);
    for (0..batch) |b| {
        for (0..n) |i| {
            const re = (@as(T, @floatFromInt((i * 11 + b * 3) % 17)) - 8) / 16;
            const im = (@as(T, @floatFromInt((i * 7 + b * 13) % 19)) - 9) / 16;
            x[b * dist + i * s] = .{ .re = re, .im = im };
        }
    }
    const a = try upload(C, d, x);
    defer d.free(a) catch {};
    const b = try upload(C, d, y);
    defer d.free(b) catch {};
    const inv = try upload(C, d, z);
    defer d.free(inv) catch {};
    const src = gpu.fft.Layout{ .stride = s, .distance = dist };
    const dst = gpu.fft.Layout{ .stride = batch + 1, .distance = 1 };
    if (n > 1) try t.expectError(error.InvalidStride, plan.execute(d, .{ .direction = .forward, .batch = batch, .input = .{ .distance = 1 } }, a, b));
    try t.expectError(error.AliasingNotAllowed, plan.execute(d, .{ .direction = .forward }, a, a));
    try plan.execute(d, .{ .direction = .forward, .batch = batch, .input = src, .output = dst }, a, b);
    try plan.execute(d, .{ .direction = .inverse, .batch = batch, .input = dst, .output = src }, b, inv);
    try d.read(b, y);
    try d.read(inv, z);
    const size: f64 = @floatFromInt(n);
    const tol: f64 = if (T == f32) 2e-5 else 3e-12;
    for (0..n) |i| try t.expectEqual(marker, y[i * (batch + 1) + batch]);
    for (0..batch) |j| {
        for (0..dist) |i| {
            const p = j * dist + i;
            if (i % s != 0 or i / s >= n) try t.expectEqual(marker, z[p]) else {
                try near(f64, @as(f64, z[p].re) / size, x[p].re, tol);
                try near(f64, @as(f64, z[p].im) / size, x[p].im, tol);
            }
        }
        // An independent DFT catches a matching forward/inverse permutation.
        if (j != 0 and j + 1 != batch) continue;
        for ([_]usize{ 0, 1 % n, n / 4, n / 2, n - 1 }) |k| {
            var expected_re: f64 = 0;
            var expected_im: f64 = 0;
            for (0..n) |i| {
                const angle = -std.math.tau * @as(f64, @floatFromInt(k * i % n)) / size;
                const v = x[j * dist + i * s];
                expected_re += v.re * @cos(angle) - v.im * @sin(angle);
                expected_im += v.re * @sin(angle) + v.im * @cos(angle);
            }
            const actual = y[j + k * (batch + 1)];
            try near(T, actual.re, expected_re, tol * @sqrt(size));
            try near(T, actual.im, expected_im, tol * @sqrt(size));
        }
    }
    try plan.deinit(d);
    try t.expectError(error.StaleBuffer, plan.length(d));
}

fn stencilTest(d: *Device, shape: [3]u32, width: u32, order: u32) !void {
    @setFloatMode(.strict);
    const rows = shape[0] * shape[1] * shape[2];
    const count = rows * width;
    const alloc = std.heap.page_allocator;
    const x = try alloc.alloc(f64, count);
    defer alloc.free(x);
    const result = try alloc.alloc(f64, count + 2);
    defer alloc.free(result);
    const diagonal = try alloc.alloc(f64, rows);
    defer alloc.free(diagonal);
    const correction = try alloc.alloc(f64, rows);
    defer alloc.free(correction);
    var c: [30]f64 = undefined;
    for (x, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i % 113)) / 109 - 0.47;
    for (diagonal, correction, 0..) |*a, *b, i| {
        a.* = @as(f64, @floatFromInt(i % 11)) / 17 - 0.5;
        b.* = @as(f64, @floatFromInt(i % 19)) / 23 - 0.36;
    }
    for (&c, 0..) |*v, i| v.* = if (i % (order + 1) == 0) std.math.nan(f64) else @as(f64, @floatFromInt(i)) / 29 - 0.4;

    const src = try upload(f64, d, x);
    defer d.free(src) catch {};
    const storage = try d.alloc(f64, result.len);
    defer d.free(storage) catch {};
    const diag = try upload(f64, d, diagonal);
    defer d.free(diag) catch {};
    const coeff = try upload(f64, d, c[0 .. 3 * (order + 1)]);
    defer d.free(coeff) catch {};
    const corr = try upload(f64, d, correction);
    defer d.free(corr) catch {};
    var buffers: gpu.poisson.StencilBuffers = .{
        .input = src,
        .output = try storage.slice(1, count + 1),
        .diagonal = diag,
        .coefficients = coeff,
        .correction = corr,
    };
    var spec: gpu.poisson.Stencil = .{ .shape = shape, .order = order, .width = width, .divisor = 1.39, .arithmetic = .fused };
    const strides = [_]usize{ 1, shape[0], shape[0] * shape[1] };
    const modes = [_]gpu.poisson.StencilArithmetic{ .separate, .fused_neighbors, .fused };
    const expected = try alloc.alloc([modes.len]u64, count);
    defer alloc.free(expected);
    var distinguishes_modes = false;
    for (x, expected, 0..) |center, *bits, i| {
        const row = i / width;
        var separate = diagonal[row] * center;
        var neighbors = separate;
        for (shape, strides, 0..) |n, step, axis| {
            const pos = row / step % n;
            const base = row - pos * step;
            for (1..order + 1) |j| {
                const weight = c[axis * (order + 1) + j];
                for ([_]usize{ (pos + j) % n, (pos + n - j % n) % n }) |other| {
                    const value = x[(base + other * step) * width + i % width];
                    separate = weight * value + separate;
                    neighbors = @mulAdd(f64, weight, value, neighbors);
                }
            }
        }
        const factor = correction[row] / spec.divisor;
        bits.* = .{
            @bitCast(factor * center + separate),
            @bitCast(factor * center + neighbors),
            @bitCast(@mulAdd(f64, factor, center, neighbors)),
        };
        if (bits[0] != bits[1] and bits[1] != bits[2] and bits[0] != bits[2]) distinguishes_modes = true;
    }
    // Every order-six fixture must expose a wrong neighbor policy and a
    // fused final correction at the same output, including the short-axis case.
    if (order == 6) try t.expect(distinguishes_modes);

    for (modes, 0..) |mode, index| {
        spec.arithmetic = mode;
        var invalid = spec;
        invalid.order = 10;
        try t.expectError(error.InvalidShape, gpu.poisson.applyStencil(d, invalid, buffers));
        invalid = spec;
        invalid.divisor = -0.0;
        try t.expectError(error.InvalidCoefficient, gpu.poisson.applyStencil(d, invalid, buffers));
        buffers.correction = try storage.slice(count, count + 1);
        try t.expectError(error.BufferTooSmall, gpu.poisson.applyStencil(d, spec, buffers));
        buffers.correction = try storage.slice(1, rows + 1);
        try t.expectError(error.AliasingNotAllowed, gpu.poisson.applyStencil(d, spec, buffers));
        buffers.correction = corr;
        @memset(result, -777);
        try d.write(storage, result);
        try gpu.poisson.applyStencil(d, spec, buffers);
        try d.read(storage, result);
        try t.expect(result[0] == -777 and result[count + 1] == -777);
        for (expected, result[1 .. count + 1]) |bits, got| try t.expectEqual(bits[index], @as(u64, @bitCast(got)));
    }
}

fn poissonTest(comptime T: type, d: *Device, dims: [3]u32) !void {
    const grid = gpu.poisson.Grid{ .lengths = dims, .spacing = .{ 1, 0.5, 2 } };
    const count = try grid.points();
    const plan = try gpu.poisson.Plan(T).init(d, grid);
    defer plan.deinit(d) catch {};
    try t.expectEqual(count, try plan.points(d));
    const alloc = std.heap.page_allocator;
    const exact = try alloc.alloc(T, count);
    defer alloc.free(exact);
    const rhs = try alloc.alloc(T, count);
    defer alloc.free(rhs);
    const actual = try alloc.alloc(T, count);
    defer alloc.free(actual);
    var mean: f64 = 0;
    for (exact, 0..) |*v, i| {
        const r = (i * 149 + i / 3 + i / 13) % 61;
        v.* = (@as(T, @floatFromInt(r)) - 30) / 16;
        mean += v.*;
    }
    mean /= @floatFromInt(count);
    // Build f with an independent real-space stencil. Offset by a
    // constant so the incompatible mean must be projected out.
    const steps = [3]usize{ 1, dims[0], dims[0] * dims[1] };
    for (rhs, 0..) |*f, i| {
        var value: f64 = 2;
        for (dims, steps, grid.spacing) |n, step, h| {
            const index = (i / step) % n;
            const prev = if (index == 0) i + (n - 1) * step else i - step;
            const next = if (index + 1 == n) i - (n - 1) * step else i + step;
            value += (2 * @as(f64, exact[i]) - exact[prev] - exact[next]) / (h * h);
        }
        f.* = @floatCast(value);
    }
    const src = try upload(T, d, rhs);
    defer d.free(src) catch {};
    const dst = try d.alloc(T, count);
    defer d.free(dst) catch {};
    const scratch = try d.alloc(gpu.Complex(T), count * 2);
    defer d.free(scratch) catch {};
    const a = try scratch.slice(0, count);
    const b = try scratch.slice(count, count * 2);
    try t.expectError(error.AliasingNotAllowed, plan.solveIeee(d, src, dst, .{ a, a }));
    try t.expectError(error.AliasingNotAllowed, plan.solveIeee(d, src, src, .{ a, b }));
    try plan.solveIeee(d, src, dst, .{ a, b });
    try d.read(dst, actual);
    const tol: f64 = if (T == f32) 2e-4 else 8e-12;
    var sum: f64 = 0;
    for (actual, exact) |v, e| {
        try near(T, v, @as(f64, e) - mean, tol);
        sum += v;
    }
    try near(f64, sum / @as(f64, @floatFromInt(count)), 0, tol);
    @memset(rhs, 3);
    try d.write(src, rhs);
    try plan.solveIeee(d, src, dst, .{ a, b });
    try d.read(dst, actual);
    for (actual) |v| try t.expectEqual(0, v);
}

fn resetAndNesting(d: *Device, options: gpu.Options) !void {
    const old = try d.alloc(f32, 4);
    const old_plan = try gpu.fft.Plan(f32).init(d, 8);
    var inner: Device = .{};
    var table: [2]gpu.Slot = undefined;
    var opts = options;
    opts.slots = &table;
    try inner.open(opts);
    errdefer inner.close() catch {};
    try t.expectError(error.WrongDevice, inner.free(old));
    try t.expectError(error.WrongDevice, old_plan.length(&inner));
    try t.expectError(error.InvalidContext, d.borrowCuda());
    try t.expectError(error.InvalidContext, d.close());
    try t.expectEqual(2, (try d.info()).live_allocations);
    try inner.close();
    try d.close();
    d.* = .{};
    try d.open(options);
    const fresh = try d.alloc(f32, 4);
    const plan = try gpu.fft.Plan(f32).init(d, 8);
    try t.expectError(error.StaleBuffer, d.free(old));
    try t.expectError(error.StaleBuffer, old_plan.deinit(d));
    try t.expectEqual(8, try plan.length(d));
    try d.free(fresh);
    try plan.deinit(d);
    try d.close();
    try d.open(options);
    const again = try d.alloc(f32, 4);
    try t.expectError(error.StaleBuffer, d.free(fresh));
    try d.free(again);
}

fn setMxcsr(value: u32) void {
    if (@import("builtin").zig_backend == .stage2_x86_64) {
        asm volatile ("ldmxcsr %[value]"
            :
            : [value] "m" (value),
            : .{ .memory = true });
    } else {
        asm volatile ("ldmxcsr (%[ptr])"
            :
            : [ptr] "r" (&value),
            : .{ .memory = true });
    }
}

fn tinyScalars(comptime T: type, d: *Device) !void {
    const U = if (T == f32) u32 else u64;
    // Force the minimum subnormal across a runtime/host boundary.
    const one = try upload(T, d, &.{1});
    defer d.free(one) catch {};
    const y = try upload(T, d, &.{@bitCast(@as(U, 1))});
    defer d.free(y) catch {};
    const empty = try one.slice(0, 0);
    const plan = try gpu.sparse.Plan(T).init(d, .{ .columns = 1, .row_offsets = &.{ 0, 1 }, .column_indices = &.{0}, .values = &.{1} });
    defer plan.deinit(d) catch {};
    const g = gpu.blas.Gemm{ .m = 1, .n = 1, .k = 1, .lda = 1, .ldb = 1, .ldc = 1 };
    var host: [1]T = undefined;
    try d.read(y, &host);
    const alpha = host[0];
    var saved: u32 = 0;
    const x86 = @import("builtin").target.cpu.arch == .x86_64;
    if (x86) {
        asm volatile ("stmxcsr %[value]"
            : [value] "=m" (saved),
            :
            : .{ .memory = true });
        setMxcsr(saved | 0x8040);
    }
    defer if (x86) setMxcsr(saved);
    try t.expectError(error.BufferTooSmall, gpu.blas.gemm(T, d, g, alpha, empty, empty, 0, y));
    try t.expectError(error.BufferTooSmall, plan.multiply(d, .{}, alpha, empty, 0, y));
    try gpu.blas.gemm(T, d, g, alpha, one, one, 0, y);
    try d.read(y, &host);
    try t.expectEqual(@as(U, 1), @as(U, @bitCast(host[0])));
    var gemv_shape = gpu.blas.Gemv{ .m = 1, .n = 1, .lda = 1 };
    try t.expectError(error.BufferTooSmall, gpu.blas.gemv(T, d, gemv_shape, alpha, empty, empty, 0, y));
    try gpu.blas.gemv(T, d, gemv_shape, alpha, one, one, 0, y);
    try d.read(y, &host);
    try t.expectEqual(@as(U, 1), @as(U, @bitCast(host[0])));
    gemv_shape.reduction = .tile_tree;
    try gpu.blas.gemv(T, d, gemv_shape, alpha, one, one, 0, y);
    try d.read(y, &host);
    try t.expectEqual(@as(U, 1), @as(U, @bitCast(host[0])));
    try plan.multiply(d, .{}, alpha, one, 0, y);
    try d.read(y, &host);
    try t.expectEqual(@as(U, 1), @as(U, @bitCast(host[0])));
    try gpu.blas.axpby(T, d, alpha, one, 1, y);
    try d.read(y, &host);
    try t.expectEqual(@as(U, 2), @as(U, @bitCast(host[0])));
    const scratch = try d.alloc(T, 3);
    defer d.free(scratch) catch {};
    try gpu.patterns.chebyshev(T, d, plan, &.{ 0, 1 }, .{ .scale = alpha }, one, y, .{ try scratch.slice(0, 1), try scratch.slice(1, 2), try scratch.slice(2, 3) });
    try d.read(y, &host);
    try t.expectEqual(@as(U, 1), @as(U, @bitCast(host[0])));
}

fn splitRhs(d: *Device) !void {
    const n = 65_536;
    const a = try gpu.sparse.Plan(f32).init(d, .{ .columns = 1, .row_offsets = &.{ 0, 1 }, .column_indices = &.{0}, .values = &.{2} });
    defer a.deinit(d) catch {};
    const alloc = std.heap.page_allocator;
    const data = try alloc.alloc(f32, n * 2);
    defer alloc.free(data);
    for (0..n) |i| {
        data[i * 2] = @floatFromInt(i + 1);
        data[i * 2 + 1] = -99;
    }
    const x = try upload(f32, d, data);
    defer d.free(x) catch {};
    const y = try upload(f32, d, data);
    defer d.free(y) catch {};
    try a.multiply(d, .{ .rhs = n, .ldx = 2, .ldy = 2, .reduction = .column_order }, 1, x, 1, y);
    try d.read(y, data);
    for (0..n) |i| {
        try t.expectEqual(@as(f32, @floatFromInt(3 * (i + 1))), data[i * 2]);
        try t.expectEqual(-99, data[i * 2 + 1]);
    }
}

fn extremeDiagonal(comptime T: type, d: *Device, n: u32) !void {
    var a: [32 * 32]T = @splat(0);
    const hi = std.math.floatMax(T);
    const lo = std.math.floatMin(T);
    for (0..n) |i| a[i * n + i] = if (i == 0) hi else if (i + 1 == n) -hi else lo;
    const left = try upload(T, d, a[0 .. n * n]);
    defer d.free(left) catch {};
    const v = try d.alloc(T, n * n);
    defer d.free(v) catch {};
    const w = try d.alloc(T, n);
    defer d.free(w) catch {};
    const info = try d.alloc(u32, 1);
    defer d.free(info) catch {};
    try gpu.eigensolver.syev(T, d, .{ .matrix = .{ .n = n } }, left, w, v, info);
    var stat: [1]u32 = undefined;
    try d.read(info, &stat);
    try t.expectEqual(0, stat[0]);
    try d.read(w, a[0..n]);
    try t.expectEqual(-hi, a[0]);
    try t.expectEqual(hi, a[n - 1]);
    for (a[1 .. n - 1]) |value| try t.expectEqual(lo, value);
    try d.read(v, a[0 .. n * n]);
    for (0..n) |j| for (0..n) |i| {
        const row = if (j == 0) n - 1 else if (j == n - 1) 0 else j;
        try t.expectEqual(@as(T, if (i == row) 1 else 0), a[j * n + i]);
    };
}

pub fn main(init: std.process.Init) !void {
    var args = try init.minimal.args.iterateAllocator(init.arena.allocator());
    defer args.deinit();
    _ = args.skip();
    const file = args.next();
    if (args.next() != null or (file != null and !std.fs.path.isAbsolute(file.?))) {
        print("Usage: zynum-gpu-check [absolute cubin or fatbin path]\n", .{});
        return error.InvalidArguments;
    }

    const code: gpu.cuda.Image = if (file) |path| .{ .file = path } else .{ .ptx = image };
    var d: Device = .{};
    var slots: [20]gpu.Slot = undefined;
    var options = gpu.Options{ .slots = &slots, .ordinal = 0, .byte_limit = 128 * 1024 * 1024 };
    if (file != null) options.image = code else options.ptx = image;
    try d.open(options);
    errdefer d.close() catch {};
    const info = try d.info();
    print("Device {d}, SM{d}, driver {d}\n", .{ info.ordinal, info.compute_capability, info.driver_version });
    try ownership(&d);
    try borrowedOperations(&d, code);
    try resetAndNesting(&d, options);
    try splitRhs(&d);
    for ([_]u32{ 16, 17, 25, 33, 41, 49 }) |m| try transposedDense(&d, m, 13, 19, .tn);
    try transposedDense(&d, 7, 9, 17, .nt);
    try transposedDense(&d, 16, 17, 32769, .nt);
    try transposedDense(&d, 16, 16, 32769, .nt_aligned);
    // Exercise each plane cap with a partial final K group.
    try transposedDense(&d, 16, 16, 8193, .split);
    try transposedDense(&d, 17, 13, 259, .split);
    try transposedDense(&d, 15, 61, 1075, .split);
    try transposedDense(&d, 29, 51, 1031, .split);
    try transposedDense(&d, 32, 32, 1025, .split);
    try transposedDense(&d, 33, 43, 1031, .split);
    // Even leading dimensions with no padding after the final odd row.
    try transposedDense(&d, 1, 2, 8, .split_padded);
    try transposedDense(&d, 33, 43, 1031, .split_padded);
    try transposedDense(&d, 33, 43, 1031, .split_mixed);
    // A and B can use different copy widths within the same tile.
    try transposedDense(&d, 34, 44, 1031, .split_mixed);
    try transposedDense(&d, 48, 48, 12289, .split);
    try transposedDense(&d, 61, 64, 8, .split);
    try transposedDense(&d, 64, 64, 6913, .split);
    try transposedDense(&d, 64, 64, 2048, .split);
    try transposedDense(&d, 33, 49, 32769, .split_mixed);
    try splitReductionOrder(&d);
    print("FP64 TN, NT and explicit split-K GEMM passed\n", .{});
    inline for (.{ f32, f64 }) |T| {
        try tinyScalars(T, &d);
        try extremeDiagonal(T, &d, 4);
        try extremeDiagonal(T, &d, 32);
        try patternTest(T, &d);
        try densePatternTest(T, &d);
        print("{s} patterns passed\n", .{@typeName(T)});
        try denseTest(T, &d, 35, 19, 23, .ordered_fma);
        try denseTest(T, &d, 128, 64, 32, .ordered_fma);
        try gemvTest(T, &d, 35, 11, false);
        try gemvTest(T, &d, 35, 11, true);
        try gemvTest(T, &d, 261, 7, false);
        // Two unrolled iterations, a strided tail, and an incomplete tile.
        try gemvTest(T, &d, 9, 513, false);
        // Cross the short-index dispatch boundary on the same device.
        if (T == f32) try gemvTest(T, &d, 8193, 33, false);
        try gemvTest(T, &d, 7, 259, true);
        try gemvTest(T, &d, 261, 9, true);
        try gemvTest(T, &d, 34, 13, false);
        try gemvGuards(T, &d, .ordered_fma);
        try gemvGuards(T, &d, .tile_tree);
        try gemvOrder(T, &d);
        try gemvTiledOrder(T, &d);
        try gemvCancellation(T, &d);
        try gemvRegisterTree(T, &d, 37, &.{ 1, 4, 7, 8, 9, 15, 16, 17, 25, 31, 32 });
        try gemvRegisterTree(T, &d, 32769, &.{ 16, 17, 32 });
        print("{s} GEMV passed\n", .{@typeName(T)});
        if (T == f64) {
            try denseTest(T, &d, 37, 41, 17, .fp64_mma);
            try denseTest(T, &d, 7, 9, 35, .fp64_mma);
            try denseSplitY(&d);
            try denseTest(T, &d, 509, 511, 35, .fp64_mma);
            try denseTest(T, &d, 641, 769, 5, .fp64_mma);
            try denseTest(T, &d, 703, 769, 39, .fp64_mma);
            try denseTest(T, &d, 64, 64, 32, .fp64_mma);
            try denseTest(T, &d, 288, 256, 16, .fp64_mma);
            try denseTest(T, &d, 2048, 1024, 16, .fp64_mma);
        }
        try sparseTest(T, &d);
        print("{s} GEMM, sparse and CSR as a pattern passed\n", .{@typeName(T)});
        for ([_]u32{ 1, 4, 8, 9, 16, 17, 24, 32 }) |n| try lapackTest(T, &d, n);
        for ([_]u32{ 7, 13, 17, 25, 32 }) |n| try potrfGuards(T, &d, n);
        try potrsChain(T, &d, 1, 1, false);
        try potrsChain(T, &d, 7, 1, true);
        try potrsChain(T, &d, 5, 2, false);
        try potrsChain(T, &d, 8, 3, true);
        try potrsChain(T, &d, 8, gpu.lapack.max_rhs, true);
        try potrsChain(T, &d, 9, 1, false);
        try potrsChain(T, &d, 10, 2, true);
        try potrsChain(T, &d, 15, 4, false);
        try potrsChain(T, &d, 16, 5, true);
        try potrsChain(T, &d, 31, 1, false);
        try potrsChain(T, &d, 19, 2, true);
        try potrsChain(T, &d, 17, 3, true);
        try potrsChain(T, &d, 21, 6, true);
        try potrsChain(T, &d, 29, 7, false);
        try potrsChain(T, &d, 32, gpu.lapack.max_rhs, false);
        // The second small system uses lanes 8–15. Its first bad pivot
        // must be relative to that system, just as for a full warp.
        try potrsGuards(T, &d, 7);
        try potrsGuards(T, &d, 9);
        try potrsGuards(T, &d, 19);
        print("{s} POTRF, POTRS and SYEV passed\n", .{@typeName(T)});
        for (gpu.fft.lengths) |n| {
            try fftTest(T, &d, n, 3);
            if (n >= 64) try fftTest(T, &d, n, 129);
        }
        print("{s} FFT passed\n", .{@typeName(T)});
        for ([_][3]u32{ .{ 1, 1, 1 }, .{ 8, 1, 1 }, .{ 1, 4, 16 }, .{ 2, 8, 4 }, .{ 16, 16, 8 }, .{ 64, 4, 32 } }) |shape|
            try poissonTest(T, &d, shape);
        print("{s} periodic Poisson passed\n", .{@typeName(T)});
        try t.expectEqual(0, (try d.info()).live_allocations);
    }
    try stencilTest(&d, .{ 1, 2, 3 }, 1, 9);
    try stencilTest(&d, .{ 3, 1, 5 }, 7, 1);
    try stencilTest(&d, .{ 2, 3, 4 }, 33, 6);
    try stencilTest(&d, .{ 8, 6, 9 }, 24, 6);
    // Hold the 297-value line fixed while y crosses the six-tap threshold.
    try stencilTest(&d, .{ 9, 5, 6 }, 33, 6);
    try stencilTest(&d, .{ 9, 7, 6 }, 33, 6);
    // Cross the large-plane threshold with an incomplete x block, six
    // complete y strips and a partial strip. Check all rounding policies.
    try stencilTest(&d, .{ 103, 103, 7 }, 32, 6);
    // Exactly the plane-size threshold, with the shortest eligible even z.
    try stencilTest(&d, .{ 1280, 32, 6 }, 8, 6);
    try t.expectEqual(0, (try d.info()).live_allocations);
    print("Ordered periodic stencil passed\n", .{});
    try d.synchronize();
    try d.close();
    try t.expectError(error.Closed, d.synchronize());
    try t.expectError(error.Closed, d.borrowCuda());
    print("GPU consumer passed\n", .{});
}
