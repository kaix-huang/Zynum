// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

// Regeneration always runs on the build host. A cross-compiled library
// does not need an emulator or an instruction set supported by this host.
pub fn addGenerators(b: *std.Build) *std.Build.Step {
    const host = b.graph.host;
    const headers = b.addExecutable(.{
        .name = "generate_compat_headers",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/generate_compat_headers.zig"),
            .target = host,
            .optimize = .safe,
        }),
    });
    const write_headers = b.addRunArtifact(headers);
    write_headers.addDirectoryArg2(b.path("."), .{});
    b.step("generate-headers", "Regenerate CBLAS, Fortran and ABI declarations")
        .dependOn(&write_headers.step);

    const coverage = b.createModule(.{
        .root_source_file = b.path("src/blas/kernel_coverage_root.zig"),
        .target = host,
        .optimize = .debug,
    });
    coverage.addImport("zynum-numerics-resources", b.createModule(.{
        .root_source_file = b.path("src/numerics/resources.zig"),
        .target = host,
    }));
    const generator = b.addExecutable(.{
        .name = "generate_kernel_coverage",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/generate_kernel_coverage.zig"),
            .target = host,
            .optimize = .debug,
            .imports = &.{.{ .name = "kernel-coverage", .module = coverage }},
        }),
    });
    const write_coverage = b.addRunArtifact(generator);
    write_coverage.addDirectoryArg2(b.path("."), .{});
    write_coverage.addArg("64");
    b.step("generate-kernel-coverage", "Regenerate BLAS registry and kernel coverage")
        .dependOn(&write_coverage.step);
    const check = b.addSystemCommand(&.{ "python3", "-B", "tools/generate_multiversion.py", "--check" });
    b.step("check-multiversion", "Check the generated ISA dispatch protocol and adapters")
        .dependOn(&check.step);
    return &check.step;
}

pub fn addDispatchTests(b: *std.Build, core: *std.Build.Module, abi: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, dynamic: bool, check: *std.Build.Step) void {
    const step = b.step("test-dynamic-dispatch", "Test the native BLAS dispatcher with and without an ISA ceiling");
    step.dependOn(check);
    const host = b.graph.host.result;
    if (!dynamic or target.result.cpu.arch != host.cpu.arch or target.result.os.tag != host.os.tag or
        target.result.abi != host.abi or target.result.ofmt != host.ofmt)
    {
        step.dependOn(&b.addFail("test-dynamic-dispatch requires a native target and -Ddispatch=dynamic").step);
        return;
    }
    const tests = b.addTest(.{
        .name = "zynum-dynamic-dispatch-tests",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/blas/dynamic_dispatch_test.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "zynum-build-options", .module = core.import_table.get("zynum-build-options").? },
                .{ .name = "zynum-core", .module = core },
                .{ .name = "zynum-blas-abi", .module = abi },
            },
        }),
    });
    // Each process caches its own capabilities on the first call.
    const native = b.addRunArtifact(tests);
    native.removeEnvironmentVariable("ZYNUM_MAX_ISA");
    const baseline = b.addRunArtifact(tests);
    baseline.setEnvironmentVariable("ZYNUM_MAX_ISA", "baseline");
    step.dependOn(&native.step);
    step.dependOn(&baseline.step);
}
