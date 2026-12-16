// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

pub fn addFacade(b: *std.Build, core: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, name: []const u8, facade: []const u8) *std.Build.Module {
    return b.addModule(name, .{
        .root_source_file = b.path(b.fmt("src/facades/{s}.zig", .{facade})),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "zynum-core", .module = core }},
    });
}

/// All compatibility consumers receive the same module instances. Register
/// the public dependency names even when no tests or libraries are selected.
pub const Compatibility = struct {
    blas: *std.Build.Module,
    lapack: *std.Build.Module,
    sparse: *std.Build.Module,
    abi: *std.Build.Module,
};

pub fn addCompatibility(b: *std.Build, core: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) Compatibility {
    return .{
        .blas = addFacade(b, core, target, optimize, "zynum-blas", "blas"),
        .lapack = addFacade(b, core, target, optimize, "zynum-lapack", "lapack"),
        .sparse = addFacade(b, core, target, optimize, "zynum-sparse", "sparse"),
        .abi = b.createModule(.{
            .root_source_file = b.path("src/blas/abi/root.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "zynum-core", .module = core }},
        }),
    };
}
