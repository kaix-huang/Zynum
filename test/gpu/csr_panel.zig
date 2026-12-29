// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Ordered CSR panel device regression for supported launch geometries.
const std = @import("std");
const gpu = @import("zynum-gpu");
const t = std.testing;
const Device = gpu.Device;

fn upload(comptime T: type, d: *Device, data: []const T) !gpu.Buffer(T) {
    const b = try d.alloc(T, data.len);
    errdefer d.free(b) catch {};
    try d.write(b, data);
    return b;
}

pub fn run(d: *Device, borrowed: *gpu.cuda.Borrowed) !void {
    const live = (try d.info()).live_allocations;
    for ([_]u32{ 1, 2, 4, 7, 8, 16, 31, 32 }) |width| {
        for ([_]Offset{ .aligned, .all, .previous, .output }) |mode| try checkPanel(d, borrowed, width, mode, false);
    }
    for ([_]Offset{ .input, .weights, .auxiliary }) |mode| try checkPanel(d, borrowed, 32, mode, false);
    for ([_]u32{ 8, 16, 32 }) |width| {
        for ([_]Offset{ .aligned, .all, .input, .weights, .auxiliary, .output }) |mode| try checkPanel(d, borrowed, width, mode, true);
    }
    for ([_]u32{ 1, 2, 4, 8, 16, 32 }) |width| {
        try checkBlock8(d, borrowed, 7, width);
        try checkBlock8(d, borrowed, 131, width);
    }
    try t.expectEqual(live, (try d.info()).live_allocations);
}

const Offset = enum { aligned, all, previous, output, input, weights, auxiliary };

// The raw symbols preserve duplicate CSR entries and the minimum alignment.
fn checkPanel(d: *Device, borrowed: *gpu.cuda.Borrowed, width: u32, mode: Offset, comptime single_group: bool) !void {
    @setFloatMode(.strict);
    const input_offset: usize = @intFromBool(mode == .all or mode == .input);
    const weight_offset: usize = @intFromBool(mode == .all or mode == .weights);
    const aux_offset: usize = @intFromBool(mode == .all or mode == .auxiliary);
    const previous_offset: usize = @intFromBool(mode == .all or mode == .previous);
    const output_offset: usize = @intFromBool(mode == .all or mode == .output);
    // Nineteen groups distinguish old and expanded grids even at W1.
    // The last pair (32, 33) crosses a tile boundary on just one side;
    // the unpaired group after it spans three tiles.
    const offsets = if (single_group) [_]u32{ 0, 65 } else [_]u32{ 0, 0, 1, 8, 16, 25, 42, 44, 53, 54, 63, 63, 64, 106, 107, 109, 140, 172, 205, 270 };
    const groups: u32 = offsets.len - 1;
    const entries = offsets[offsets.len - 1];
    const columns: u32 = 13;
    const guard: f64 = -71.75;
    var indices: [entries]u32 = undefined;
    for (&indices, 0..) |*column, k| column.* = @intCast((7 * k + k / 2 + 3) % columns);
    // These two values and repeated columns force a difference from
    // separate multiply/add and catch any sorting/reduction of duplicates.
    indices[0] = 0;
    indices[1] = 1;
    indices[2] = 0;
    indices[3] = indices[2];
    const ro = try upload(u32, d, &offsets);
    defer d.free(ro) catch {};
    const ci = try upload(u32, d, &indices);
    defer d.free(ci) catch {};
    const ro_addr = (try d.region(u32, ro, offsets.len)).address;
    const ci_addr = (try d.region(u32, ci, indices.len)).address;

    inline for (.{ 1, 8 }) |group| {
        if (comptime single_group and group == 1) continue;
        const rows: u32 = groups * group;
        const count = rows * width;
        const input_count = columns * width;
        const aux_count = if (group == 8) rows else count;
        var input_storage: [2 + columns * 32]f64 = @splat(guard);
        var weight_storage: [2 + entries * group]f64 = @splat(guard);
        var aux_storage: [2 + rows * 32]f64 = @splat(guard);
        var previous_storage: [2 + rows * 32]f64 = @splat(guard);
        var result: [2 + rows * 32]f64 = @splat(guard);
        const x = input_storage[input_offset..][0..input_count];
        const weights = weight_storage[weight_offset..][0 .. entries * group];
        const aux = aux_storage[aux_offset..][0..aux_count];
        const previous = previous_storage[previous_offset..][0..count];
        for (x, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i % 31)) / 29 - 0.51;
        for (weights, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i % 23)) / 17 - 0.63;
        for (aux, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i % 17)) / 19 - 0.4;
        for (previous, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i % 19)) / 23 - 0.36;
        x[0] = 1.0 + 0x1p-27;
        x[width] = 1;
        aux[0] = -0.0;
        previous[0] = 0;
        if (group == 1) {
            aux[width] = -1;
            weights[0] = 1.0 - 0x1p-27;
        } else {
            weights[8] = -1;
            weights[9] = 1.0 - 0x1p-27;
            @memset(weights[10..15], 0);
            if (!single_group) aux[2 * group] = 1;
        }
        const ib = try upload(f64, d, input_storage[0 .. input_offset + input_count + 1]);
        defer d.free(ib) catch {};
        const wb = try upload(f64, d, weight_storage[0 .. weight_offset + weights.len + 1]);
        defer d.free(wb) catch {};
        const ab = try upload(f64, d, aux_storage[0 .. aux_offset + aux_count + 1]);
        defer d.free(ab) catch {};
        const pb = try upload(f64, d, previous_storage[0 .. previous_offset + count + 1]);
        defer d.free(pb) catch {};
        const ob = try d.alloc(f64, output_offset + count + 1);
        defer d.free(ob) catch {};
        const x_addr = (try d.region(f64, try ib.slice(input_offset, input_offset + input_count), input_count)).address;
        const w_addr = (try d.region(f64, try wb.slice(weight_offset, weight_offset + weights.len), weights.len)).address;
        const aux_addr = (try d.region(f64, try ab.slice(aux_offset, aux_offset + aux_count), aux_count)).address;
        const prev_addr = (try d.region(f64, try pb.slice(previous_offset, previous_offset + count), count)).address;
        const out_addr = (try d.region(f64, try ob.slice(output_offset, output_offset + count), count)).address;
        try t.expectEqual(@as(u64, input_offset * 8), x_addr % 16);
        try t.expectEqual(@as(u64, weight_offset * 8), w_addr % 16);
        try t.expectEqual(@as(u64, aux_offset * 8), aux_addr % 16);
        try t.expectEqual(@as(u64, previous_offset * 8), prev_addr % 16);
        try t.expectEqual(@as(u64, output_offset * 8), out_addr % 16);
        const prefix = .{ ro_addr, ci_addr, w_addr, x_addr, out_addr };
        const original = (groups * width + 127) / 128;
        const narrow = group == 8 and (width == 1 or width == 2 or width == 4);
        const preferred = if (narrow) (rows * width + 127) / 128 else original;
        const result_view = result[0 .. output_offset + count + 1];
        const cooperative = if (group == 8 and width == 32) groups else original;
        const small_cooperative = group == 8 and (width == 8 or width == 16);
        const expanded = (rows * width + 127) / 128;
        for ([_]u32{ original, preferred, cooperative, expanded }, 0..) |blocks, pass| {
            if (pass == 3 and !small_cooperative) continue;
            if (pass == 1 and blocks == original) continue;
            if (pass == 2 and (blocks == original or blocks == preferred)) continue;
            const geometry: gpu.cuda.Launch = .{ .grid = .{ blocks, 1, 1 }, .threads = 128 };
            inline for (.{ false, true }) |extra| {
                @memset(result_view, guard);
                try d.write(ob, result_view);
                if (group == 1) {
                    if (extra)
                        try borrowed.launch("zynum_csr_panel_f64_chebyshev", geometry, prefix ++ .{ aux_addr, prev_addr, rows, width })
                    else
                        try borrowed.launch("zynum_csr_panel_f64_add", geometry, prefix ++ .{ aux_addr, rows, width });
                } else if (pass == 3) {
                    if (extra) {
                        if (width == 8)
                            try borrowed.launch("zynum_csr_panel_f64_scaled8_cta32_w8", geometry, prefix ++ .{ aux_addr, rows, width })
                        else
                            try borrowed.launch("zynum_csr_panel_f64_scaled8_cta32_w16", geometry, prefix ++ .{ aux_addr, rows, width });
                    } else {
                        if (width == 8)
                            try borrowed.launch("zynum_csr_panel_f64_product8_cta32_w8", geometry, prefix ++ .{ rows, width })
                        else
                            try borrowed.launch("zynum_csr_panel_f64_product8_cta32_w16", geometry, prefix ++ .{ rows, width });
                    }
                } else if (extra) {
                    try borrowed.launch("zynum_csr_panel_f64_scaled8", geometry, prefix ++ .{ aux_addr, rows, width });
                } else {
                    try borrowed.launch("zynum_csr_panel_f64_product8", geometry, prefix ++ .{ rows, width });
                }
                try d.read(ob, result_view);
                if (output_offset != 0) try t.expectEqual(guard, result[0]);
                try t.expectEqual(guard, result[output_offset + count]);
                for (result[output_offset..][0..count], 0..) |actual, at| {
                    const row = at / width;
                    const first = offsets[row / group];
                    const end = offsets[row / group + 1];
                    var sum: f64 = if (group == 1) aux[at] else 0;
                    for (first..end) |k| {
                        const w = (first * group) + (row % group) * (end - first) + k - first;
                        sum = @mulAdd(f64, weights[w], x[indices[k] * width + at % width], sum);
                    }
                    const expected = if (!extra) sum else if (group == 1) 2.0 * sum - previous[at] else (0.0 + sum) * aux[row];
                    try t.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
                }
                if (!extra and !single_group) {
                    const sentinel = if (group == 1) width else 2 * group * width;
                    try t.expectEqual(@as(f64, -0x1p-54), result[output_offset + sentinel]);
                }
            }
        }
        if (group == 8) {
            for ([_][3]u32{ .{ preferred + 1, 1, 1 }, .{ preferred, 2, 1 }, .{ preferred, 1, 2 } }) |grid| {
                const invalid: gpu.cuda.Launch = .{ .grid = grid, .threads = 128 };
                try t.expectError(error.InvalidLaunch, borrowed.launch("zynum_csr_panel_f64_product8", invalid, prefix ++ .{ rows, width }));
                try t.expectError(error.InvalidLaunch, borrowed.launch("zynum_csr_panel_f64_scaled8", invalid, prefix ++ .{ aux_addr, rows, width }));
            }
            const exact: gpu.cuda.Launch = .{ .grid = .{ preferred, 1, 1 }, .threads = 128 };
            for ([_]u32{ 0, 33 }) |bad_width| {
                try t.expectError(error.InvalidLaunch, borrowed.launch("zynum_csr_panel_f64_product8", exact, prefix ++ .{ rows, bad_width }));
                try t.expectError(error.InvalidLaunch, borrowed.launch("zynum_csr_panel_f64_scaled8", exact, prefix ++ .{ aux_addr, rows, bad_width }));
            }
        }
    }
}

fn launchBlock8(borrowed: *gpu.cuda.Borrowed, comptime later: bool, geometry: gpu.cuda.Launch, addresses: [7]u64, rows: u32, width: u32) !void {
    const prefix = .{ addresses[0], addresses[1], addresses[2], addresses[3], addresses[4], addresses[5] };
    if (later)
        return borrowed.launch("zynum_csr_panel_f64_chebyshev_block8", geometry, prefix ++ .{ addresses[6], rows, width });
    return borrowed.launch("zynum_csr_panel_f64_add_block8", geometry, prefix ++ .{ rows, width });
}

fn block8Geometry(rows: u32, width: u32) gpu.cuda.Launch {
    const work = rows * @max(1, width / 2);
    return .{ .grid = .{ (work + 127) / 128, 1, 1 }, .threads = 128 };
}

// Independently expand each encoded block into eight scalar CSR terms.
// Both entry points must retain that exact FMA order, even in mixed rows.
fn checkBlock8(d: *Device, borrowed: *gpu.cuda.Borrowed, comptime rows: u32, width: u32) !void {
    @setFloatMode(.strict);
    const columns = 40;
    const max_blocks = rows * 4;
    const guard: f64 = -71.75;
    const count = rows * width;
    const input_count = columns * width;
    var offsets: [rows + 1]u32 = undefined;
    var indices: [max_blocks]u32 = undefined;
    var weight_storage: [max_blocks * 8]f64 = undefined;
    var entries: u32 = 0;
    for (0..rows) |row| {
        offsets[row] = entries;
        const blocks: usize = switch (row) {
            0 => 0,
            1 => 1,
            2 => 3,
            else => row % 5,
        };
        for (0..blocks) |j| {
            indices[entries] = @intCast((3 * row + 2 * j) % (columns / 8));
            for (weight_storage[entries * 8 ..][0..8], 0..) |*weight, k| {
                weight.* = @as(f64, @floatFromInt((entries * 8 + k) % 23)) / 17 - 0.63;
            }
            entries += 1;
        }
    }
    offsets[rows] = entries;
    const weights = weight_storage[0 .. entries * 8];
    var x_storage: [columns * 32]f64 = undefined;
    var aux_storage: [rows * 32]f64 = undefined;
    var previous_storage: [rows * 32]f64 = undefined;
    const x = x_storage[0..input_count];
    const aux = aux_storage[0..count];
    const previous = previous_storage[0..count];
    for (x, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i % 31)) / 29 - 0.51;
    for (aux, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i % 17)) / 19 - 0.4;
    for (previous, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i % 19)) / 23 - 0.36;
    // Empty row retains negative zero. In row 1 a fused operation yields
    // -2^-54 while separately rounded multiplication and addition yield zero.
    aux[0] = -0.0;
    previous[0] = 0.0;
    indices[0] = 0;
    x[0] = 1.0 + 0x1p-27;
    x[width] = 1;
    x[16 * width] = 1;
    aux[width] = -1;
    previous[width] = 0;
    @memset(weights[0..32], 0);
    weights[0] = 1.0 - 0x1p-27;
    // Row 2 is intentionally unsorted and repeats block 0. Its lane 0
    // follows 2^54, 1, -2^54, losing the unit on the middle addition.
    aux[2 * width] = 0;
    previous[2 * width] = 0;
    indices[1..4].* = .{ 0, 2, 0 };
    weights[9] = 0x1p54;
    weights[16] = 1;
    weights[25] = -0x1p54;

    const ro = try upload(u32, d, &offsets);
    defer d.free(ro) catch {};
    const ci = try upload(u32, d, indices[0..entries]);
    defer d.free(ci) catch {};
    const wb = try upload(f64, d, weights);
    defer d.free(wb) catch {};
    const ib = try upload(f64, d, x);
    defer d.free(ib) catch {};
    const ab = try upload(f64, d, aux);
    defer d.free(ab) catch {};
    const pb = try upload(f64, d, previous);
    defer d.free(pb) catch {};
    // Two guards on either side keep the output vector-aligned and catch
    // writing an extra pair at a partial final CTA.
    var storage: [rows * 32 + 4]f64 = undefined;
    const result = storage[0 .. count + 4];
    const ob = try d.alloc(f64, result.len);
    defer d.free(ob) catch {};
    const addresses = [7]u64{
        (try d.region(u32, ro, offsets.len)).address,
        (try d.region(u32, ci, entries)).address,
        (try d.region(f64, wb, weights.len)).address,
        (try d.region(f64, ib, input_count)).address,
        (try d.region(f64, try ob.slice(2, 2 + count), count)).address,
        (try d.region(f64, ab, count)).address,
        (try d.region(f64, pb, count)).address,
    };
    for (addresses[2..]) |address| try t.expectEqual(@as(u64, 0), address % 16);
    const geometry = block8Geometry(rows, width);
    inline for (.{ false, true }) |later| {
        @memset(result, guard);
        try d.write(ob, result);
        try launchBlock8(borrowed, later, geometry, addresses, rows, width);
        try d.read(ob, result);
        try t.expectEqualSlices(f64, &.{ guard, guard }, result[0..2]);
        try t.expectEqualSlices(f64, &.{ guard, guard }, result[count + 2 ..]);
        const actuals = result[2..][0..count];
        for (actuals, 0..) |actual, at| {
            const row = at / width;
            const lane = at % width;
            var sum = aux[at];
            for (offsets[row]..offsets[row + 1]) |block| {
                const column = indices[block] * 8;
                for (0..8) |j| {
                    sum = @mulAdd(f64, weights[block * 8 + j], x[(column + j) * width + lane], sum);
                }
            }
            const expected = if (later) 2.0 * sum - previous[at] else sum;
            try t.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
        }
        try t.expectEqual(@as(u64, @bitCast(@as(f64, -0.0))), @as(u64, @bitCast(actuals[0])));
        try t.expectEqual(@as(f64, if (later) -0x1p-53 else -0x1p-54), actuals[width]);
        try t.expectEqual(@as(f64, 0), actuals[2 * width]);

        for (0..(if (later) @as(usize, 7) else 6)) |index| {
            var bad = addresses;
            bad[index] += if (index < 2) 2 else 8;
            try t.expectError(error.InvalidLaunch, launchBlock8(borrowed, later, geometry, bad, rows, width));
        }
        for ([_]u32{ 0, 3, 5, 7, 12, 31, 33 }) |bad_width| {
            try t.expectError(error.InvalidLaunch, launchBlock8(borrowed, later, block8Geometry(rows, bad_width), addresses, rows, bad_width));
        }
        const blocks = geometry.grid[0];
        for ([_][3]u32{ .{ blocks - 1, 1, 1 }, .{ blocks + 1, 1, 1 }, .{ blocks, 2, 1 }, .{ blocks, 1, 2 } }) |grid| {
            try t.expectError(error.InvalidLaunch, launchBlock8(borrowed, later, .{ .grid = grid, .threads = 128 }, addresses, rows, width));
        }
        try t.expectError(error.InvalidLaunch, launchBlock8(borrowed, later, .{ .grid = geometry.grid, .threads = 64 }, addresses, rows, width));
    }
}
