// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

pub fn build(b: *std.Build) void {
    const integer_bits = b.option(u8, "integer-bits", "Sparse integer interface: 32 (LP64) or 64 (ILP64)") orelse 32;
    switch (integer_bits) {
        32 => @import("zynum").standard_sdk.install(b, .sparse),
        64 => @import("zynum").standard_sdk.install(b, .sparse_ilp64),
        else => std.process.fatal("Sparse integer-bits must be 32 or 64", .{}),
    }
}
