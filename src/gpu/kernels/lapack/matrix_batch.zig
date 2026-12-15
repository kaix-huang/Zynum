// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! One launch convention for batched matrix kernels. A group owns exactly
//! one system, including its status slot. No group straddles a block.
const nvvm = @import("../nvvm.zig");
const status = @import("../arithmetic.zig").status;

const batch = @import("../../plan/batch.zig");
pub const threads = batch.threads;
pub const order_groups = batch.order_groups;
pub const systemsPerBlock = batch.systemsPerBlock;

pub const System = struct {
    index: u64,
    thread: u32,
    lane: u32,
};

inline fn position(comptime group: u32, block: u32, thread: u32) System {
    if (group == 0 or threads % group != 0) @compileError("a block must contain complete groups");
    return .{
        .index = @as(u64, block) * systemsPerBlock(group) + thread / group,
        .thread = thread,
        .lane = thread % group,
    };
}

/// The layout predicate must be uniform across the grid. For an invalid
/// block, only its origin writes statuses, even for the partial last block.
pub inline fn locate(comptime group: u32, batches: u32, info: [*]u32, valid: bool) ?System {
    if (nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.y"() != 0 or nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.z"() != 0) return null;
    const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
    const thread = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
    const system = position(group, block, thread);
    if (!valid or nvvm.@"llvm.nvvm.read.ptx.sreg.ntid.x"() != threads or
        nvvm.@"llvm.nvvm.read.ptx.sreg.ntid.y"() != 1 or nvvm.@"llvm.nvvm.read.ptx.sreg.ntid.z"() != 1)
    {
        if (thread == 0 and nvvm.@"llvm.nvvm.read.ptx.sreg.tid.y"() == 0 and nvvm.@"llvm.nvvm.read.ptx.sreg.tid.z"() == 0) {
            var i = system.index;
            const end = @min(i + systemsPerBlock(group), batches);
            while (i < end) : (i += 1) info[i] = status.shape;
        }
        return null;
    }
    return if (system.index < batches) system else null;
}

test "thread ownership covers complete groups without wrapping a large batch" {
    const t = @import("std").testing;
    inline for (.{ 8, 16, 32, threads }) |group| {
        for ([_]u32{ 0, 1, 0x7fffffff }) |block| {
            for (0..threads) |thread| {
                const system = position(group, block, @intCast(thread));
                try t.expectEqual(@as(u64, block) * threads + thread, system.index * group + system.lane);
                try t.expect(system.lane < group);
            }
        }
    }
}
