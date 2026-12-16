// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Exercise both submission paths with the symbol names of published v1
//! images. The driver stub runs on hosts without a CUDA installation.
const gpu = @import("zynum-gpu");

test "standalone FP64 GEMM resolves old images before selecting the launch geometry" {
    const std = @import("std");
    const t = std.testing;
    const cuda = gpu.cuda;
    const Handle = cuda.Handle;
    const aligned = "zynum_gemm_nn_f64_async_64_32";
    const baseline = "zynum_gemm_nn_f64";
    const Fake = struct {
        const context: Handle = @ptrFromInt(0x1000);
        const module: Handle = @ptrFromInt(0x2000);
        const stream: Handle = @ptrFromInt(0x3000);
        const tuned_fn: Handle = @ptrFromInt(0x4000);
        const simt_fn: Handle = @ptrFromInt(0x5000);
        const streamed_fn: Handle = @ptrFromInt(0xa000);
        const tensor_fn: Handle = @ptrFromInt(0x7000);
        const warp8_fn: Handle = @ptrFromInt(0x8000);
        const warp16_fn: Handle = @ptrFromInt(0x9000);

        var streamed_status: c_int = 0;
        var fail_slice: ?usize = null;
        var product: gpu.blas.Gemm = undefined;
        var lookup_status: c_int = 0;
        var current_status: c_int = 0;
        var zero_handle = false;
        var attr_status: c_int = 0;
        var launch_status: c_int = 0;
        var lookups: [2]u32 = @splat(0);
        var attributes: u32 = 0;
        var launches: u32 = 0;
        var launched: Handle = null;
        const Slice = struct { handle: Handle, grid: [2]u32, block: u32, a: u64, b: u64, c: u64, n: u32 };
        var slices: [2]Slice = undefined;
        var slice_count: ?usize = null;

        fn argument(comptime T: type, argv: [*]Handle, index: usize) T {
            return @as(*const T, @ptrCast(@alignCast(argv[index].?))).*;
        }

        fn current(out: *Handle) callconv(.c) c_int {
            out.* = context;
            return current_status;
        }
        fn function(out: *Handle, handle: Handle, name: [*:0]const u8) callconv(.c) c_int {
            if (handle != module) return 400;
            if (std.mem.eql(u8, std.mem.span(name), aligned)) {
                lookups[0] += 1;
                if (lookup_status == 0 and !zero_handle) out.* = tuned_fn;
                return lookup_status;
            }
            inline for (.{ "zynum_gemm_nn_f64_mma_8_16", "zynum_gemm_nn_f64_mma_16_16" }, .{ warp8_fn, warp16_fn }) |variant, fn_handle| {
                if (std.mem.eql(u8, std.mem.span(name), variant)) {
                    if (lookup_status == 0) out.* = fn_handle;
                    return lookup_status;
                }
            }
            if (std.mem.eql(u8, std.mem.span(name), "zynum_gemm_nn_f64_mma_stream_32_32")) {
                if (streamed_status == 0) out.* = streamed_fn;
                return streamed_status;
            }
            if (std.mem.eql(u8, std.mem.span(name), "zynum_gemm_nn_f64_tensor")) {
                out.* = tensor_fn;
                return 0;
            }
            if (std.mem.eql(u8, std.mem.span(name), baseline)) {
                lookups[1] += 1;
                out.* = simt_fn;
                return 0;
            }
            return 500;
        }
        fn attribute(out: *c_int, key: c_int, handle: Handle) callconv(.c) c_int {
            if (key != 0 or handle == null) return 400;
            attributes += 1;
            out.* = 256;
            return attr_status;
        }
        fn launch(handle: Handle, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, smem: u32, queue: Handle, args: ?[*]Handle, extra: ?[*]Handle) callconv(.c) c_int {
            launches += 1;
            launched = handle;
            if (queue != stream or gz != 1 or by != 1 or bz != 1 or smem != 0 or extra != null) return 1;
            const argv = args orelse return 1;
            if (slice_count) |i| {
                if (i >= slices.len) return 1;
                if (argument(u32, argv, 3) != product.m or argument(u32, argv, 5) != product.k or
                    argument(u32, argv, 6) != product.lda or argument(u32, argv, 7) != product.ldb or argument(u32, argv, 8) != product.ldc or
                    argument(f64, argv, 9) != 1.5 or argument(f64, argv, 10) != -0.5) return 1;
                slices[i] = .{
                    .handle = handle,
                    .grid = .{ gx, gy },
                    .block = bx,
                    .a = argument(u64, argv, 0),
                    .b = argument(u64, argv, 1),
                    .c = argument(u64, argv, 2),
                    .n = argument(u32, argv, 4),
                };
                slice_count = i + 1;
                return if (fail_slice == i) 500 else launch_status;
            }
            const geometry: [3]u32 = switch (@intFromPtr(handle)) {
                @intFromPtr(tuned_fn) => .{ 1, 3, 128 },
                @intFromPtr(simt_fn) => .{ 1, 2, 256 },
                @intFromPtr(tensor_fn) => .{ 1, 2, 128 },
                @intFromPtr(warp8_fn) => .{ 8, 6, 32 },
                @intFromPtr(warp16_fn) => .{ 4, 6, 32 },
                else => return 1,
            };
            if (!std.mem.eql(u32, &geometry, &.{ gx, gy, bx })) return 1;
            if (argument(u32, argv, 4) != 96) return 1;
            return launch_status;
        }
    };

    var slots = [_]gpu.Slot{.{ .address = 4096, .bytes = 8800 * @sizeOf(f64), .generation = 1, .kind = .scalar64 }};
    var d: gpu.Device = .{ .session = 1, .slots = &slots };
    d.owner = &d;
    d.ctx.driver.api.cuCtxGetCurrent = Fake.current;
    d.ctx.driver.api.cuModuleGetFunction = Fake.function;
    d.ctx.driver.api.cuFuncGetAttribute = Fake.attribute;
    d.ctx.driver.api.cuLaunchKernel = Fake.launch;
    const binding: @TypeOf(d.binding) = .{
        .context = Fake.context,
        .module = Fake.module,
        .stream = Fake.stream,
        .marker = @ptrFromInt(0x6000),
        .limits = .{ .sm = 80, .multiprocessors = 64, .grid = .{ 65535, 65535, 1 }, .threads = 1024 },
    };
    d.binding = binding;
    const api = &d.ctx.driver.api;
    const arena = gpu.Buffer(f64){ .token = .{ .owner = &d, .session = 1, .index = 0, .generation = 1 }, .offset = 0, .len = 8800 };
    const a = try arena.slice(0, 1024);
    const b = try arena.slice(1024, 2560);
    const c = try arena.slice(2560, arena.len);
    const empty = try arena.slice(0, 0);
    const g: gpu.blas.Gemm = .{ .m = 64, .n = 96, .k = 16, .lda = 64, .ldb = 16, .ldc = 65 };
    var no_rows = g;
    no_rows.m = 0;
    try gpu.blas.gemm(f64, &d, no_rows, 1, empty, empty, 0, empty);
    try gpu.blas.gemm(f64, &d, g, -0.0, empty, empty, 1, c);
    try t.expectEqual([2]u32{ 0, 0 }, Fake.lookups);
    try t.expectEqual(@as(u32, 0), Fake.launches);

    Fake.lookup_status = 500;
    try d.binding.prepareStandalone(api);
    try d.binding.prepareStandalone(api);
    for (0..2) |_| try gpu.blas.gemm(f64, &d, g, 1, a, b, 0, c);
    try t.expectEqual(Fake.simt_fn, Fake.launched);
    try t.expectEqual([2]u32{ 1, 1 }, Fake.lookups);
    try t.expectEqual(@as(u32, 1), Fake.attributes);
    try t.expectEqual(@as(u32, 2), Fake.launches);

    var raw: cuda.Borrowed = .{ .binding = binding, .api = api };
    const raw_args = .{ @as(u64, 4096), @as(u64, 12288), @as(u64, 24576), g.m, g.n, g.k, g.lda, g.ldb, g.ldc, @as(f64, 1), @as(f64, 0) };
    try t.expectError(error.InvalidModule, raw.launch(aligned, .{ .grid = .{ 1, 3, 1 }, .threads = 128 }, raw_args));
    try t.expectEqual([2]u32{ 2, 1 }, Fake.lookups);
    try t.expectEqual(@as(u32, 2), Fake.launches);

    d.binding = binding;
    d.binding.module = null;
    try t.expectError(error.InvalidModule, d.binding.prepareStandalone(api));
    try t.expectEqual([2]u32{ 2, 1 }, Fake.lookups);
    d.binding = binding;
    for ([_]c_int{ 400, 719, 0 }) |status| {
        Fake.lookup_status = status;
        Fake.zero_handle = status == 0;
        const expected = if (status == 719) error.LaunchFailed else error.InvalidModule;
        try t.expectError(expected, d.binding.prepareStandalone(api));
        try t.expectError(error.InvalidModule, d.binding.optionalAvailable(aligned));
    }

    Fake.zero_handle = false;
    try d.binding.prepareStandalone(api);
    try t.expect(try d.binding.optionalAvailable(aligned));
    Fake.attr_status = 500;
    try t.expectError(error.InvalidModule, gpu.blas.gemm(f64, &d, g, 1, a, b, 0, c));
    try t.expectEqual(@as(u32, 2), Fake.launches);
    Fake.attr_status = 0;
    Fake.launch_status = 500;
    try t.expectError(error.InvalidModule, gpu.blas.gemm(f64, &d, g, 1, a, b, 0, c));
    try t.expectEqual(@as(u32, 3), Fake.launches);
    try t.expectEqual(Fake.tuned_fn, Fake.launched);
    Fake.launch_status = 0;
    Fake.current_status = 719;
    try t.expectError(error.LaunchFailed, gpu.blas.gemm(f64, &d, g, 1, a, b, 0, c));
    try t.expectEqual(@as(u32, 3), Fake.launches);
    Fake.current_status = 0;
    try gpu.blas.gemm(f64, &d, g, 1, a, b, 0, c);
    try t.expectEqual(Fake.tuned_fn, Fake.launched);
    try t.expectEqual([2]u32{ 6, 1 }, Fake.lookups);
    try t.expectEqual(@as(u32, 3), Fake.attributes);
    try t.expectEqual(@as(u32, 4), Fake.launches);

    // Force a partial K stage. Missing entries keep MMA grouping and use
    // the original tensor grid. Both optional symbols resolve independently.
    var edge = g;
    edge.k -= 1;
    edge.accumulation = .fp64_mma;
    for ([_]c_int{ 500, 0 }) |status| {
        d.binding = binding;
        Fake.lookup_status = status;
        try d.binding.prepareStandalone(api);
        for ([_]u32{ 3, 2 }, [_]Handle{ Fake.warp8_fn, Fake.warp16_fn }) |processors, handle| {
            d.binding.limits.multiprocessors = processors;
            const before = Fake.launches;
            try gpu.blas.gemm(f64, &d, edge, 1, a, b, 0, c);
            try t.expectEqual(before + 1, Fake.launches);
            try t.expectEqual(if (status == 0) handle else Fake.tensor_fn, Fake.launched);
        }
    }

    // Synthetic addresses exercise column splitting without allocating
    // device memory. A module must resolve one tile before any launch.
    const Scenario = struct { rows: u32, depth: u32, columns: u32, grid_x: u32, block: u32, handle: Handle };
    const scenarios = [_]Scenario{
        .{ .rows = 1, .depth = 1, .columns = 16, .grid_x = 1, .block = 32, .handle = Fake.warp8_fn },
        .{ .rows = 65, .depth = 17, .columns = 32, .grid_x = 3, .block = 128, .handle = Fake.streamed_fn },
    };
    defer Fake.slice_count = null;
    for (scenarios) |case| {
        const first_cols = 65535 * case.columns;
        const n = first_cols + 3;
        const product: gpu.blas.Gemm = .{
            .m = case.rows,
            .n = n,
            .k = case.depth,
            .lda = case.rows,
            .ldb = case.depth + 2,
            .ldc = case.rows + 4,
            .accumulation = .fp64_mma,
        };
        const b_start: usize = product.m * product.k;
        const c_start = b_start + @as(usize, n) * product.ldb;
        const total = c_start + @as(usize, n) * product.ldc;
        slots[0].bytes = total * @sizeOf(f64);
        var memory = arena;
        memory.len = total;
        const la = try memory.slice(0, b_start);
        const lb = try memory.slice(b_start, c_start);
        const lc = try memory.slice(c_start, total);
        d.binding = binding;
        Fake.product = product;
        Fake.slice_count = 0;
        try d.binding.prepareStandalone(api);
        try gpu.blas.gemm(f64, &d, product, 1.5, la, lb, -0.5, lc);
        try t.expectEqual(@as(?usize, 2), Fake.slice_count);
        const first: Fake.Slice = .{
            .handle = case.handle,
            .grid = .{ case.grid_x, 65535 },
            .block = case.block,
            .a = slots[0].address,
            .b = slots[0].address + b_start * @sizeOf(f64),
            .c = slots[0].address + c_start * @sizeOf(f64),
            .n = first_cols,
        };
        var last = first;
        last.grid[1] = 1;
        last.n = 3;
        last.b += @as(u64, first_cols) * product.ldb * @sizeOf(f64);
        last.c += @as(u64, first_cols) * product.ldc * @sizeOf(f64);
        try t.expectEqualDeep([2]Fake.Slice{ first, last }, Fake.slices);
        if (case.handle != Fake.streamed_fn) continue;

        Fake.slice_count = 0;
        Fake.current_status = 201;
        try t.expectError(error.InvalidContext, gpu.blas.gemm(f64, &d, product, 1.5, la, lb, -0.5, lc));
        try t.expectEqual(@as(?usize, 0), Fake.slice_count);
        Fake.current_status = 0;
        const before = Fake.launches;
        Fake.fail_slice = 1;
        try t.expectError(error.InvalidModule, gpu.blas.gemm(f64, &d, product, 1.5, la, lb, -0.5, lc));
        try t.expectEqual(before + 2, Fake.launches);
        try t.expectEqualDeep([2]Fake.Slice{ first, last }, Fake.slices);
        Fake.fail_slice = null;

        // A missing symbol, unlike a failed enqueue, allows the original
        // v1 geometry. These columns fit a single legacy grid.
        d.binding = binding;
        Fake.streamed_status = 500;
        Fake.slice_count = 0;
        try d.binding.prepareStandalone(api);
        try gpu.blas.gemm(f64, &d, product, 1.5, la, lb, -0.5, lc);
        try t.expectEqual(@as(?usize, 1), Fake.slice_count);
        var legacy = first;
        legacy.handle = Fake.tensor_fn;
        legacy.grid = .{ 2, 32768 };
        legacy.n = n;
        try t.expectEqualDeep(legacy, Fake.slices[0]);
    }
}
