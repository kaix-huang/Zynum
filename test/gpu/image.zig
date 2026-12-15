// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Compare the emitted NVPTX entry declarations with the host launch ABI.
//! This test runs on the build host. It needs neither a driver nor a toolkit.
const std = @import("std");
const abi = @import("zynum-kernel-abi");
const ptx = @embedFile("zynum-gpu-ptx");
const Spec = struct { name: []const u8, params: []const []const u8 };

fn describe(comptime entry: abi.Entry) Spec {
    var params: [entry.parameters.len][]const u8 = undefined;
    for (entry.parameters, 0..) |T, i| params[i] = "." ++ @typeName(T);
    const names = params;
    return .{ .name = entry.name, .params = &names };
}

const image = blk: {
    @setEvalBranchQuota(30_000);
    var list: [abi.entries.len + 1]Spec = undefined;
    list[0] = .{ .name = abi.module_marker, .params = &.{} };
    for (abi.entries, 1..) |entry, i| list[i] = describe(entry);
    break :blk list;
};

fn verify(source: []const u8, comptime expected: []const Spec) !void {
    var seen: [expected.len]bool = @splat(false);
    var entries = std.mem.splitSequence(u8, source, ".entry ");
    var prefix = entries.next().?;
    while (entries.next()) |text| : (prefix = text) {
        if (!std.mem.endsWith(u8, prefix, ".visible ")) return error.HiddenEntry;
        const open = std.mem.indexOfScalar(u8, text, '(') orelse return error.BadEntry;
        const close = std.mem.indexOfScalarPos(u8, text, open + 1, ')') orelse return error.BadEntry;
        const name = std.mem.trim(u8, text[0..open], " \n\t\r");
        const index = for (expected, 0..) |spec, i| {
            if (std.mem.eql(u8, name, spec.name)) break i;
        } else return error.UnexpectedEntry;
        if (seen[index]) return error.DuplicateEntry;
        seen[index] = true;

        const declaration = std.mem.trim(u8, text[open + 1 .. close], " \n\t\r");
        const params = expected[index].params;
        if (declaration.len == 0 and params.len == 0) continue;
        var values = std.mem.splitScalar(u8, declaration, ',');
        for (params) |param| {
            const field = values.next() orelse return error.MissingParameter;
            var tokens = std.mem.tokenizeAny(u8, field, " \n\t\r");
            if (!std.mem.eql(u8, tokens.next() orelse return error.BadEntry, ".param")) return error.BadEntry;
            const kind = tokens.next() orelse return error.BadEntry;
            if (!std.mem.eql(u8, kind, param)) return error.WrongType;
            // A device address and a u64 scalar occupy the same kernel slot.
            // Pointer alignment annotations are supplied by the LLVM backend.
            if (tokens.next() == null or std.mem.indexOfScalar(u8, field, '[') != null) return error.BadEntry;
        }
        if (values.next() != null) return error.ExtraParameter;
    }
    for (seen) |found| if (!found) return error.MissingEntry;
}

test "the complete Zig image and the CUDA host catalog agree in both directions" {
    try verify(ptx, &image);
}

test "image verification rejects missing, duplicate, unknown and ABI-incompatible entries" {
    const expected = &[_]Spec{.{ .name = "x", .params = &.{ ".u64", ".f32" } }};
    const valid = ".visible .entry x(.param .u64 .ptr .align 8 ptr, .param .f32 scale) {}\n";
    const fail = std.testing.expectError;
    try verify(valid, expected);
    try fail(error.MissingEntry, verify("", expected));
    try fail(error.DuplicateEntry, verify(valid ++ valid, expected));
    try fail(error.UnexpectedEntry, verify(valid ++ ".visible .entry y() {}", expected));
    try fail(error.HiddenEntry, verify(".entry x(.param .u64 a, .param .f32 b)", expected));
    try fail(error.MissingParameter, verify(".visible .entry x(.param .u64 address)", expected));
    try fail(error.ExtraParameter, verify(".visible .entry x(.param .u64 a, .param .f32 b, .param .u32 c)", expected));
    try fail(error.WrongType, verify(".visible .entry x(.param .u64 a, .param .u32 b)", expected));
    try fail(error.WrongType, verify(".visible .entry x(.param .f32 b, .param .u64 a)", expected));
    try fail(error.BadEntry, verify(".visible .entry x(.param .u64 a[2], .param .f32 b)", expected));
}
