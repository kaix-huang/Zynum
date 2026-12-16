// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

// Keep device compilation lazy. Importing the CPU module neither emits
// a kernel image nor opens a driver.
pub fn add(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const gpu = b.addModule("zynum-gpu", .{
        .root_source_file = b.path("src/gpu/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    const kernels = b.addObject(.{
        .name = "zynum-gpu-kernels",
        .use_llvm = true,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/gpu/image.zig"),
            .target = b.resolveTargetQuery(.{
                .cpu_arch = .nvptx64,
                .os_tag = .cuda,
                .cpu_model = .{ .explicit = &std.Target.nvptx.cpu.sm_80 },
            }),
            .optimize = .fast,
        }),
    });
    const ptx = kernels.getEmittedAsm();
    b.addNamedLazyPath("zynum-gpu-ptx", ptx);
    const abi_check = imageCheck(b, ptx);
    const fatbin = fatBinary(b, ptx, abi_check);
    const image = b.addInstallFile(ptx, "share/zynum/kernels.ptx");
    b.step("gpu-kernels", "Emit the Zig device kernels as PTX").dependOn(&image.step);
    const gpu_benchmark = b.addExecutable(.{
        .name = "zynum-gpu-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/gpu/main.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "zynum-gpu", .module = gpu }},
        }),
    });
    gpu_benchmark.root_module.addAnonymousImport("zynum-gpu-ptx", .{ .root_source_file = ptx });
    b.step("gpu-bench-check", "Compile and install the GPU benchmark without running it")
        .dependOn(&b.addInstallArtifact(gpu_benchmark, .{}).step);
    const bench_tests = b.addTest(.{ .name = "zynum-gpu-bench-tests", .root_module = gpu_benchmark.root_module });
    b.step("test-gpu-bench", "Check benchmark inputs and numerical oracles without a device")
        .dependOn(&b.addRunArtifact(bench_tests).step);
    const run_gpu_benchmark = b.addRunArtifact(gpu_benchmark);
    run_gpu_benchmark.addPassthruArgs();
    b.step("bench-gpu", "Benchmark verified operations on a real GPU").dependOn(&run_gpu_benchmark.step);

    const host_tests = b.addTest(.{ .name = "zynum-gpu-host", .root_module = gpu });
    const session_tests = b.addTest(.{
        .name = "zynum-gpu-session",
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/gpu/session.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{.{ .name = "zynum-gpu", .module = gpu }},
        }),
    });
    const host = b.step("test-gpu-host", "Check GPU contracts without a device");
    host.dependOn(&b.addRunArtifact(host_tests).step);
    host.dependOn(&b.addRunArtifact(session_tests).step);
    const check = b.step("gpu-check", "Build and install the device tests and GPU example without running them");
    check.dependOn(abi_check);
    const cases = [_]struct { name: []const u8, source: []const u8, step: []const u8, description: []const u8 }{
        .{ .name = "zynum-gpu-check", .source = "test/gpu/device.zig", .step = "test-gpu", .description = "Exercise the GPU API on a real device using the CUDA driver" },
        .{ .name = "zynum-gpu-example", .source = "examples/gpu_chebyshev.zig", .step = "example-gpu", .description = "Evaluate a matrix polynomial on a real GPU" },
    };
    for (cases) |case| {
        const app = b.addExecutable(.{
            .name = case.name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(case.source),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{.{ .name = "zynum-gpu", .module = gpu }},
            }),
        });
        app.root_module.addAnonymousImport("zynum-gpu-ptx", .{ .root_source_file = ptx });
        check.dependOn(&b.addInstallArtifact(app, .{}).step);
        const run = b.addRunArtifact(app);
        if (std.mem.eql(u8, case.step, "test-gpu")) {
            run.addPassthruArgs();
            const binary_run = b.addRunArtifact(app);
            binary_run.addFileArg(fatbin);
            b.step("test-gpu-fatbin", "Run device tests through a compiled CUDA module").dependOn(&binary_run.step);
        }
        b.step(case.step, case.description).dependOn(&run.step);
    }
}

fn imageCheck(b: *std.Build, ptx: std.Build.LazyPath) *std.Build.Step {
    const catalog = b.createModule(.{
        .root_source_file = b.path("src/gpu/signature.zig"),
        .target = b.graph.host,
    });
    const checks = b.addTest(.{
        .name = "zynum-gpu-image",
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/gpu/image.zig"),
            .target = b.graph.host,
            .optimize = .debug,
            .imports = &.{.{ .name = "zynum-kernel-abi", .module = catalog }},
        }),
    });
    checks.root_module.addAnonymousImport("zynum-gpu-ptx", .{ .root_source_file = ptx });
    const step = b.step("test-gpu-image", "Check the complete PTX launch ABI without CUDA");
    step.dependOn(&b.addRunArtifact(checks).step);
    return step;
}

// Explicit opt-in. Keep the portable SM 8.0 PTX alongside the selected cubin.
fn fatBinary(b: *std.Build, ptx: std.Build.LazyPath, checked: *std.Build.Step) std.Build.LazyPath {
    const sm = b.option(u16, "gpu-sm", "CUDA binary target, e.g. 80 or 90 (PTX minimum 80)") orelse 80;
    if (sm < 80) std.process.fatal("-Dgpu-sm requires SM 80 or newer", .{});
    const assemble = b.addSystemCommand(&.{ "ptxas", b.fmt("-arch=sm_{d}", .{sm}) });
    assemble.step.dependOn(checked);
    assemble.addFileArg(ptx);
    assemble.addArg("-o");
    const cubin = assemble.addOutputFileArg("kernels.cubin");
    const pack = b.addSystemCommand(&.{ "fatbinary", "--64", "--create" });
    const binary = pack.addOutputFileArg("kernels.fatbin");
    pack.addPrefixedFileArg(b.fmt("--image3=kind=elf,sm={d},file=", .{sm}), cubin);
    pack.addPrefixedFileArg("--image3=kind=ptx,sm=80,file=", ptx);
    b.addNamedLazyPath("zynum-gpu-fatbin", binary);
    const install = b.addInstallFile(binary, "share/zynum/kernels.fatbin");
    b.step("gpu-fatbin", "Assemble and package Zig kernels using ptxas and fatbinary").dependOn(&install.step);
    return binary;
}
