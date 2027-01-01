// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Operation bodies for private, same-build transform packets.
const ComplexF64 = @import("../../types.zig").ComplexF64;
const axis = @import("../../../fft/hartley_axis.zig");
const native = @import("../../../fft/native.zig");
const ql = @import("../../../lapack/core/symmetric_tridiagonal.zig");

pub fn lineComplex(comptime T: type, backward: bool, input: []const T, output: []T, roots: []const T) void {
    native.run(T, if (backward) .backward else .forward, input, output, roots);
}

pub fn solveBatchedQl(raw: *anyopaque) void {
    const packet: *ql.NativePacket = @ptrCast(@alignCast(raw));
    packet.result = ql.solveWithReplayExecutor(
        packet.matrix,
        packet.diagonal,
        packet.work,
        packet.vectors,
        packet.options,
        packet.replay,
        packet.executor,
    );
}

pub fn hartleyAxis(grid: []f64, lines: []ComplexF64, table: []const ComplexF64, stride: usize) void {
    axis.run(grid, lines, table, stride);
}

pub fn checkEigenColumn(raw: *anyopaque) void {
    const proof = @import("../../../lapack/core/eigen_proof.zig");
    const compensated = @import("../../../lapack/core/compensated_eigen_proof.zig");
    const packet: *proof.Column = @ptrCast(@alignCast(raw));
    // The baseline x86 owner uses four streams with two lanes each.
    // Pack those same streams into one ZMM or two YMM registers.
    const avx512 = comptime @import("std").Target.x86.featureSetHas(@import("builtin").target.cpu.features, .avx512f);
    if (packet.batch != null) return compensated.check(if (avx512) 16 else 8, packet);
    proof.check(2, 4, if (avx512) 4 else 2, packet);
}
