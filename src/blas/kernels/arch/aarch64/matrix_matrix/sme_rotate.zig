// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Rotate a wide, compact basis by a small coefficient matrix.
//! B is transposed in ZA as it is consumed. C stays in caller storage.
const std = @import("std");
const features = @import("../features.zig");
const streaming = @import("../asm/streaming_panel.zig");
const check = @import("ordered_proof.zig");
const SaveWords = streaming.SaveWords;
const task_types = @import("../../../shared/matrix_matrix/task.zig");
const Task = task_types.Task(f64);

const fmt = std.fmt.comptimePrint;
const RotateStrides = extern struct {
    a_bytes: usize,
    b_bytes: usize,
    c_bytes: usize,
    depth: usize,
};

fn rotateStep(comptime a_tiles: usize, comptime b_tiles: usize, comptime slice: ?usize) []const u8 {
    comptime var code: []const u8 = "";
    inline for (0..a_tiles) |i| {
        code = code ++ fmt("ld1d {{ z{d}.d }}, p{d}/z, [x0, #{d}, mul vl]\n", .{ i, i, i });
    }
    if (slice == null) {
        inline for (0..b_tiles) |j| {
            code = code ++ fmt("mova z{d}.d, p7/m, za{d}v.d[w12, 0]\n", .{ 8 + j, 8 - b_tiles + j });
        }
    }
    code = code ++ "add x0, x0, x7\n";
    inline for (0..a_tiles) |i| {
        inline for (0..b_tiles) |j| {
            code = code ++ fmt("fmopa za{d}.d, p{d}/m, p7/m, z{d}.d, z{d}.d\n", .{ i * b_tiles + j, i, i, if (slice) |q| 16 + 4 * j + q else 8 + j });
        }
    }
    return code;
}

// B is transposed in one or two ZA tiles. The rest of ZA holds C.
// With SME2, read four adjacent K slices into Z registers together.
// FMA steps still visit each K in order. The last incomplete group
// uses the single-slice loop so no A or B element is read past K.
fn rotatePanelAsm(comptime a_tiles: usize, comptime b_tiles: usize) []const u8 {
    comptime var s: []const u8 =
        \\ldp x7, x8, [x5]
        \\ldp x6, x9, [x5, #16]
        \\mov x15, x0
        \\
    ;
    inline for (0..a_tiles) |i| {
        s = s ++ fmt("mov x11, #{d}\nwhilelo p{d}.d, x11, x3\n", .{ 8 * i, i });
    }
    s = s ++
        \\1:
        \\zero {za}
        \\mov x0, x15
        \\mov x13, x9
        \\mov x14, x1
        \\2:
        \\whilelo p7.d, xzr, x13
        \\mov x10, x14
        \\
    ;
    inline for (0..8 * b_tiles) |j| {
        s = s ++ fmt(
            "mov w12, #{d}\nld1d {{ za{d}h.d[w12, 0] }}, p7/z, [x10]\nadd x10, x10, x8\n",
            .{ j % 8, 8 - b_tiles + j / 8 },
        );
    }
    if (comptime features.has_sme2) {
        s = s ++ "cmp x13, #8\nb.lo 5f\nptrue p7.d\n";
        inline for (0..2) |half| {
            s = s ++ fmt("mov w12, #{d}\n", .{4 * half});
            inline for (0..b_tiles) |j| {
                s = s ++ fmt("mova {{ z{d}.d - z{d}.d }}, za{d}v.d[w12, 0:3]\n", .{ 16 + 4 * j, 19 + 4 * j, 8 - b_tiles + j });
            }
            inline for (0..4) |q| s = s ++ rotateStep(a_tiles, b_tiles, q);
        }
        s = s ++ "b 6f\n5:\n";
    }
    s = s ++
        \\ptrue p7.d
        \\mov w12, #0
        \\cmp x13, #8
        \\mov x10, #8
        \\csel x10, x13, x10, lo
        \\3:
        \\
    ;
    s = s ++ rotateStep(a_tiles, b_tiles, null);
    s = s ++
        \\add w12, w12, #1
        \\subs x10, x10, #1
        \\b.ne 3b
        \\6:
        \\subs x13, x13, #8
        \\add x14, x14, #64
        \\b.hi 2b
        \\mov x5, x2
        \\
    ;
    inline for (0..b_tiles) |j| {
        s = s ++ "mov w12, #0\n4:\n";
        inline for (0..a_tiles) |i| {
            if (i > 0) s = s ++ fmt("addvl x11, x5, #{d}\n", .{i});
            s = s ++ fmt("st1d {{ za{d}v.d[w12, 0] }}, p{d}, [x{d}]\n", .{ i * b_tiles + j, i, if (i == 0) 5 else 11 });
        }
        s = s ++
            \\add x5, x5, x6
            \\add w12, w12, #1
            \\cmp w12, #8
            \\b.lo 4b
            \\
        ;
    }
    s = s ++ fmt(
        "mov x2, x5\nmov x11, #{d}\nmadd x1, x8, x11, x1\nsubs x4, x4, x11\nb.ne 1b\nret",
        .{b_tiles * 8},
    );
    return s;
}

const Panel = streaming.Leaf(*const RotateStrides, usize);

fn rotatePanel(comptime a_tiles: usize, comptime b_tiles: usize) Panel.Fn {
    comptime if (a_tiles < 1 or a_tiles * b_tiles + b_tiles > 8) @compileError("ZA budget exceeded");
    @setEvalBranchQuota(100_000);
    return Panel.bind(comptime rotatePanelAsm(a_tiles, b_tiles));
}

fn executePanels(comptime b_tiles: usize, a: [*]const f64, b: [*]const f64, c: [*]f64, m: usize, n: usize, strides: *const RotateStrides) usize {
    const max_a_tiles = (8 - b_tiles) / b_tiles;
    const width = 8 * b_tiles;
    const columns = n / width * width;
    if (columns == 0) return 0;
    var save: SaveWords align(16) = undefined;
    var i: usize = 0;
    while (i < m) {
        const height = @min(m - i, 8 * max_a_tiles);
        const panel = switch ((height + 7) / 8) {
            inline 1...max_a_tiles => |tiles| rotatePanel(tiles, b_tiles),
            else => unreachable,
        };
        panel(a + i, b, c + i, height, columns, strides, 0, &save);
        i += height;
    }
    return columns;
}

pub fn prefersRotate(task: Task) bool {
    const alpha: u64 = @bitCast(task.alpha);
    const beta: u64 = @bitCast(task.beta);
    return task.b_layout == .no_trans and task.m >= 16 and task.m <= 64 and
        task.k >= 16 and task.k <= 64 and task.n1 - task.n0 >= 1024 and
        task_types.toUsize(task.ldb) == task.k and
        alpha == 0x3ff0_0000_0000_0000 and beta << 1 == 0;
}

fn rotateDot(a: [*]const f64, b: [*]const f64, k: usize, lda: usize) f64 {
    @setFloatMode(.strict);
    var sum: f64 = 0;
    for (0..k) |p| sum = @mulAdd(f64, a[p * lda], b[p], sum);
    return sum;
}

/// A prepared NN task owns these complete and disjoint C spans. Rejection
/// leaves C and the floating-point environment untouched.
pub fn tryRotate(task: Task) bool {
    if (comptime !streaming.enabled) return false;
    if (!prefersRotate(task)) return false;
    const fpcr = asm volatile ("mrs %[control], fpcr"
        : [control] "=r" (-> u64),
    );
    if (fpcr != 0 or (streaming.availableWidth() orelse return false) != 8) return false;
    const n = task.n1 - task.n0;
    const lda = task_types.toUsize(task.lda);
    const ldb = task_types.toUsize(task.ldb);
    const ldc = task_types.toUsize(task.ldc);
    const a = task.a;
    const b = task.b + task.n0 * ldb;
    const c = task.c + task.n0 * ldc;
    const elements = std.math.mul(usize, n, task.k) catch return false;
    const incoming = check.readFpsr();
    const proof = check.prefixProof(a, lda, b, 1, task.k, incoming);
    switch (proof) {
        .invalid => return false,
        .inexact_set => {
            for (0..task.k) |p| if (!check.normalRange(a + p * lda, task.m)) return false;
            if (!check.contiguousRange(b, elements)) return false;
        },
        .need_grid => {
            var grids: [2]check.Grid = @splat(.{});
            for (0..task.k) |p| grids[0].observe(a + p * lda, task.m);
            grids[1].observeContiguous(b, elements);
            if (!check.provesExact(&grids, task.k)) return false;
        },
    }
    const strides: RotateStrides = .{
        .a_bytes = std.math.mul(usize, lda, @sizeOf(f64)) catch return false,
        .b_bytes = ldb * @sizeOf(f64),
        .c_bytes = std.math.mul(usize, ldc, @sizeOf(f64)) catch return false,
        .depth = task.k,
    };
    // A narrower N tile fits up to 56 rows in ZA. Above 24 rows this
    // reduces repeated B transposes across the row panels.
    const columns = if (features.has_sme2 and task.m > 24)
        executePanels(1, a, b, c, task.m, n, &strides)
    else
        executePanels(2, a, b, c, task.m, n, &strides);
    for (columns..n) |j| {
        for (0..task.m) |r| c[r + j * ldc] = rotateDot(a + r, b + j * ldb, task.k, lda);
    }
    if (proof == .inexact_set) check.writeFpsr(incoming | check.inexact);
    return true;
}
