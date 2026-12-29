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
    const id = b.fmt("{s}-{s}-{s}", .{ @tagName(target.result.cpu.arch), @tagName(target.result.os.tag), @tagName(target.result.abi) });
    const body = std.mem.replaceOwned(u8, b.allocator, template, "@ZYNUM_TARGET@", id) catch @panic("out of memory");
    return b.addWriteFiles().add("ZynumBLASConfig.cmake", body);
}
