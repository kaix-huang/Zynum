// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const zynum = @import("zynum");

fn expectBitwise(comptime T: type, expected: []const T, actual: []const T) !void {
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(actual));
}

fn checkFiniteScans(comptime C: type) !void {
    const R = @FieldType(C, "re");
    const Tensor = zynum.fft.NativeTensorPlan(C);
    const shape = [_]usize{ 3, 5, 9 };
    const req = try Tensor.requirements(&shape);
    const guard: C = .{ .re = 567, .im = -789 };
    var roots: [15]C = @splat(guard);
    const plan = try Tensor.init(&shape, &roots);
    var work: [156]C = @splat(guard);
    var input: [137]C = @splat(.{ .re = 0.25, .im = -0.125 });
    var real: [137]R = @splat(0.25);
    var spectrum: [77]C = @splat(guard);
    var checked: [137]C = @splat(guard);
    var recovered: [137]R = @splat(321);

    // Slices start at a scalar-aligned offset and include unused tails.
    // NaN in a tail may not cause the operation to reject the input.
    input[req.points + 1].im = std.math.nan(R);
    real[req.points + 1] = std.math.nan(R);
    spectrum[req.spectrum_elements + 1].re = std.math.nan(R);
    try plan.execute(.forward, input[1..], checked[1..], work[1..]);
    try plan.forwardReal(real[1..], spectrum[1..], work[1..]);
    try plan.backwardReal(spectrum[1..], recovered[1..], work[1..]);
    try std.testing.expect(std.math.isNan(spectrum[req.spectrum_elements + 1].re));
    const saved_checked = checked;
    const saved_recovered = recovered;
    const saved_spectrum = spectrum;
    const saved_work = work;

    // Walk the lanes and each final partial group for both complex fields.
    for (1..req.points + 1) |i| {
        const previous = input[i];
        input[i].re = -std.math.inf(R);
        try std.testing.expectError(error.NonFiniteInput, plan.execute(.forward, input[1..], checked[1..], work[1..]));
        input[i] = previous;
        input[i].im = std.math.nan(R);
        try std.testing.expectError(error.NonFiniteInput, plan.execute(.backward, input[1..], checked[1..], work[1..]));
        input[i] = previous;
        real[i] = std.math.nan(R);
        try std.testing.expectError(error.NonFiniteInput, plan.forwardReal(real[1..], spectrum[1..], work[1..]));
        real[i] = 0.25;
    }
    for (1..req.spectrum_elements + 1) |i| {
        spectrum[i].im = -std.math.inf(R);
        try std.testing.expectError(error.NonFiniteInput, plan.backwardReal(spectrum[1..], recovered[1..], work[1..]));
        spectrum[i] = saved_spectrum[i];
    }
    try expectBitwise(C, &saved_checked, &checked);
    try expectBitwise(C, &saved_spectrum, &spectrum);
    try expectBitwise(R, &saved_recovered, &recovered);
    try expectBitwise(C, &saved_work, &work);
}

test "native tensor checked scans distinguish vector lanes from unused tails" {
    inline for (.{ zynum.ComplexF32, zynum.ComplexF64 }) |C| try checkFiniteScans(C);
}
