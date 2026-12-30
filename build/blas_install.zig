// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

pub const headers = [_][]const u8{
    "include/zynum/blas/abi_manifest.json",
    "include/zynum/blas/blas.f90",
    "include/zynum/blas/blas.h",
    "include/zynum/blas/cblas.h",
};
pub const linux_pc = @embedFile("../pkgconfig/zynum_blas.pc") ++ "Libs.private: -lm -pthread\n";

/// Embed the producer's actual target in the relocatable installed config.
pub fn cmakeConfig(b: *std.Build, target: std.Build.ResolvedTarget) std.Build.LazyPath {
    const template = @embedFile("../bindings/blas/ZynumBLASConfig.cmake");
    const body = @import("standard_sdk.zig").portableConfig(b.allocator, target, template, "", &headers);
    return b.addWriteFiles().add("ZynumBLASConfig.cmake", body);
}

pub fn pkgConfig(b: *std.Build, target: std.Build.ResolvedTarget) std.Build.LazyPath {
    return switch (target.result.os.tag) {
        .linux => b.addWriteFiles().add("zynum_blas.pc", linux_pc),
        .macos => b.addWriteFiles().add("zynum_blas.pc", @import("standard_sdk.zig").macosPkgConfig(b.allocator, target, "zynum_blas.pc")),
        else => b.path("pkgconfig/zynum_blas.pc"),
    };
}
