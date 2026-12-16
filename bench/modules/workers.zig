// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

/// The workers use a caller-owned serial context with the same checked
/// operations as the compatibility facade.
pub fn add(b: *std.Build, core: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const loader = b.createModule(.{
        .root_source_file = b.path("bench/blas/dynamic_library.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const lapack = addWorker(b, core, loader, target, optimize, "lapack-sweep", "bench/modules/lapack_sweep.zig");
    const sparse = addWorker(b, core, loader, target, optimize, "sparse-sweep", "bench/modules/sparse_sweep.zig");
    const build_step = b.step("bench-module-workers", "Build and install the LAPACK and CSR comparison workers");
    for ([_]*std.Build.Step.Compile{ lapack, sparse }) |worker| {
        const install = b.addInstallArtifact(worker, .{ .dest_dir = .{ .override = .prefix } });
        build_step.dependOn(&install.step);
    }

    const smoke = b.step("test-bench-modules", "Run small checked LAPACK and CSR cases with the Zynum workers only");
    const runs = [_]struct { worker: *std.Build.Step.Compile, args: []const []const u8 }{
        .{ .worker = lapack, .args = &.{ "--kind", "spotrf", "--m", "16", "--n", "16", "--uplo", "U", "--pad", "3" } },
        .{ .worker = lapack, .args = &.{ "--kind", "dgetrf", "--m", "17", "--n", "9", "--pad", "3" } },
        .{ .worker = lapack, .args = &.{ "--kind", "dgetrs", "--m", "12", "--n", "12", "--nrhs", "2", "--pad", "3" } },
        .{ .worker = sparse, .args = &.{ "--scalar", "f32", "--rows", "32", "--columns", "24", "--pattern", "banded", "--transpose", "N", "--rhs", "1", "--index", "32" } },
        .{ .worker = sparse, .args = &.{ "--scalar", "f64", "--rows", "32", "--columns", "24", "--pattern", "irregular", "--transpose", "T", "--rhs", "8", "--index", "64", "--pad" } },
    };
    var previous: ?*std.Build.Step = null;
    for (runs) |run| {
        const check = b.addRunArtifact(run.worker);
        check.stdio = .inherit;
        check.addArgs(&.{ "--backend", "zynum" });
        check.addArgs(run.args);
        if (previous) |step| check.step.dependOn(step);
        previous = &check.step;
    }
    smoke.dependOn(previous.?);
}

fn addWorker(
    b: *std.Build,
    core: *std.Build.Module,
    loader: *std.Build.Module,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    name: []const u8,
    source: []const u8,
) *std.Build.Step.Compile {
    return b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(source),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "zynum-core", .module = core },
                .{ .name = "benchmark-dynamic-library", .module = loader },
            },
        }),
    });
}
