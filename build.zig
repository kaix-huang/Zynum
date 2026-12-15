// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

const Profiles = @import("build/blas_profiles.zig").Profiles;
const dispatch = @import("build/dispatch.zig");
const tests = @import("build/tests.zig");
const modules = @import("build/modules.zig");
const DispatchMode = enum { auto, dynamic, specialized };

pub fn build(b: *std.Build) void {
    const optimize = b.option(std.lang.Optimize, "optimize", "Explicit optimization mode") orelse
        b.standardOptimizeOption(.{ .preferred_optimize_mode = .fast });
    const compatibility = b.option(bool, "compatibility", "Expose compatibility modules and BLAS installation") orelse true;
    const profiles = Profiles.read(b, compatibility);
    const cpu_abi = b.option(bool, "cpu-abi", "Expose the C ABI module to the CPU SDK build") orelse false;
    const requested_dispatch = b.option(DispatchMode, "dispatch", "CPU dispatch mode: auto, dynamic or specialized") orelse .auto;
    const dynamic = switch (requested_dispatch) {
        .auto => !b.user_input_options.contains("cpu"),
        .dynamic => true,
        .specialized => false,
    };
    var query = b.standardTargetOptionsQueryOnly(.{ .default_target = .{ .cpu_model = .baseline } });
    if (dynamic) {
        query.cpu_model = .baseline;
        query.cpu_features_add = .empty;
        query.cpu_features_sub = .empty;
    }
    const target = b.resolveTargetQuery(query);
    const check_dispatch = dispatch.addGenerators(b);
    @import("build/gpu.zig").add(b, target, optimize);
    const apple_amx = b.option(bool, "apple-amx", "Enable the experimental matrix extension on Apple arm64") orelse false;
    if (apple_amx and (target.result.cpu.arch != .aarch64 or target.result.os.tag != .macos)) {
        std.process.fatal("-Dapple-amx=true requires an aarch64-macos target", .{});
    }

    const options = b.addOptions();
    options.addOption(bool, "reference_compat", compatibility);
    options.addOption(bool, "poison_reference", !compatibility);
    options.addOption(bool, "native_identity_tests", false);
    options.addOption(bool, "apple_amx", apple_amx);
    options.addOption(bool, "dynamic_dispatch", dynamic);
    options.addOption(usize, "thread_limit", b.option(usize, "thread-limit", "Compile-time worker ceiling") orelse 0);
    const options_module = options.createModule();
    const resources = b.createModule(.{
        .root_source_file = b.path("src/numerics/resources.zig"),
        .target = target,
    });
    const execution = b.createModule(.{
        .root_source_file = b.path("src/numerics/execution/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "zynum-build-options", .module = options_module },
            .{ .name = "zynum-numerics-resources", .module = resources },
        },
    });
    const core = b.createModule(.{
        .root_source_file = b.path("src/zynum.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "zynum-build-options", .module = options_module },
            .{ .name = "zynum-execution", .module = execution },
            .{ .name = "zynum-numerics-resources", .module = resources },
        },
    });
    const module = modules.addFacade(b, core, target, optimize, "zynum", if (compatibility) "zynum" else "explicit");
    @import("bench/modules/workers.zig").add(b, core, target, optimize);
    if (cpu_abi) {
        _ = b.addModule("zynum-cpu-abi", .{
            .root_source_file = b.path("src/cpu.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "zynum-core", .module = core },
                .{ .name = "zynum-execution", .module = execution },
            },
        });
    }
    addExamples(b, module, target, optimize);
    @import("build/benchmarks.zig").addSequence(b, module, target, optimize);
    const test_step = tests.addContractSteps(b, module, options_module, execution, target, optimize);

    if (dynamic) {
        for (@import("build/tiers.zig").buildKernelTiers(b, target, optimize, apple_amx, profiles.level1_sve, profiles.level1_fixed, profiles.level2_fixed, profiles.level2_width)) |object| {
            core.addObject(object);
        }
    }
    if (target.result.cpu.arch == .x86_64) {
        profiles.addX86(b, core, target, optimize, compatibility);
    }
    const libraries = if (compatibility) blk: {
        const compat = modules.addCompatibility(b, core, target, optimize);
        tests.addCompatibilityTests(b, test_step, compat, module, target, optimize);
        tests.addPublicCompatibilityTests(b, test_step, compat, module, target, optimize);
        tests.addAdditionalPublicBlasTests(b, compat.abi, module, target, optimize);
        tests.addPublicKernelTests(b, core, target, optimize);
        tests.addPublicSurfaceTests(b, module, compat.blas, target, optimize);
        dispatch.addDispatchTests(b, core, compat.abi, target, optimize, dynamic, check_dispatch);
        break :blk @import("build/compatibility.zig").installBlas(b, compat.abi, target, optimize, profiles);
    } else null;
    // A plain `zig build` has always installed the compatibility SDK.
    if (libraries) |step| b.getInstallStep().dependOn(step);
    for ([_][]const u8{ "LICENSE", "COPYING", "src/numerics/execution/ZIG-MIT" }) |path| {
        const destination = b.fmt("share/licenses/zynum/{s}", .{std.fs.path.basename(path)});
        const install = b.addInstallFileWithDir(b.path(path), .prefix, destination);
        b.getInstallStep().dependOn(&install.step);
        if (libraries) |step| step.dependOn(&install.step);
    }
}

/// Reuse the ABI module's dependencies for the static and shared library roots.
pub fn cpuSdkImports(package: *std.Build.Dependency) [2]std.Build.Module.Import {
    const abi = package.module("zynum-cpu-abi");
    return .{
        .{ .name = "zynum-core", .module = abi.import_table.get("zynum-core").? },
        .{ .name = "zynum-execution", .module = abi.import_table.get("zynum-execution").? },
    };
}

/// Supply the Linux archive dependencies when the standalone CPU SDK installs metadata.
pub fn linuxCpuSdkPkgConfig(package: *std.Build.Dependency) std.Build.LazyPath {
    return package.builder.addWriteFiles().add("zynum_cpu.pc", @embedFile("pkgconfig/zynum_cpu.pc") ++ "Libs.private: -lm -ldl -pthread\n");
}

fn addExamples(b: *std.Build, module: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const examples = [_]struct { name: []const u8, path: []const u8, step: []const u8, description: []const u8 }{
        .{ .name = "zynum-zig-matrix-multiply", .path = "examples/zig/matrix_multiply.zig", .step = "example", .description = "Run the explicit Zig matrix multiplication example" },
        .{ .name = "zynum-operator-patterns", .path = "examples/operator_patterns.zig", .step = "example-patterns", .description = "Compose a Chebyshev expansion and an FFT action" },
    };
    for (examples) |example| {
        const exe = b.addExecutable(.{
            .name = example.name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(example.path),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "zynum", .module = module }},
            }),
        });
        b.step(example.step, example.description).dependOn(&b.addRunArtifact(exe).step);
    }
}
