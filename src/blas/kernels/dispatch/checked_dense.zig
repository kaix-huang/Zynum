// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const builtin = @import("builtin");
const kernel = @import("../../core/matrix_matrix/explicit_c128_kernel.zig");

pub fn gemmC128(raw: *anyopaque) void {
    const packet: *kernel.Packet = @ptrCast(@alignCast(raw));
    const use_avx512 = comptime std.Target.x86.featureSetHas(builtin.target.cpu.features, .avx512f);
    if (packet.is_tn) {
        kernel.run(if (use_avx512) 8 else 4, true, packet);
    } else {
        kernel.run(if (use_avx512) 8 else 4, false, packet);
    }
}
