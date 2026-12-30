// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");
const zynum_build = @import("zynum");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{ .default_target = .{ .cpu_model = .baseline } });
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(bool, "strip", "Omit debug information from the CPU libraries");
    const dispatch = b.option([]const u8, "dispatch", "CPU dispatch mode: auto, dynamic or specialized") orelse "auto";
    const selected_dispatch = if (std.mem.eql(u8, dispatch, "auto"))
        (if (b.user_input_options.contains("cpu")) "specialized" else "dynamic")
    else
        dispatch;
    const explicit_core = b.option(bool, "explicit-core", "Select the explicit profile of the standalone source package") orelse false;
    const has_cpu_abi = @hasDecl(zynum_build, "cpuSdkImports");
    const core_package = b.dependency("zynum", .{
        .target = target,
        .optimize = optimize,
        .dispatch = selected_dispatch,
        .compatibility = @as(?bool, if (explicit_core) false else null),
        .@"cpu-abi" = @as(?bool, if (has_cpu_abi) true else null),
    });
    // The development tree also supplies Core modules to its integration builds.
    const imports: [2]std.Build.Module.Import = if (has_cpu_abi) zynum_build.cpuSdkImports(core_package) else .{
        .{ .name = "zynum-core", .module = core_package.module("zynum-core") },
        .{ .name = "zynum-execution", .module = core_package.module("zynum-execution") },
    };
    const root_config: std.Build.Module.CreateOptions = .{
        .root_source_file = core_package.path("src/cpu.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .strip = strip,
        .imports = &imports,
    };
    const windows = target.result.ofmt == .coff;
    const shared = b.addLibrary(.{
        .name = "zynum_cpu",
        .linkage = .dynamic,
        .version = .{ .major = 1, .minor = 0, .patch = 0 },
        .root_module = b.createModule(root_config),
        .use_llvm = if (target.result.ofmt == .elf) true else null,
        .use_lld = if (target.result.ofmt == .elf) true else null,
        .win32_module_definition = if (windows) core_package.path("src/cpu_exports.def") else null,
    });
    if (windows) shared.dll_export_fns = false;
    if (target.result.ofmt == .elf) shared.setVersionScript(b.path("exports.map"));
    b.installArtifact(shared);

    const archive_root = b.createModule(root_config);
    const linux_gnu_x86_64 = target.result.cpu.arch == .x86_64 and
        target.result.os.tag == .linux and target.result.abi == .gnu;
    if (linux_gnu_x86_64) {
        archive_root.addAssemblyFile(core_package.path("src/numerics/execution/linux_x86_64_gnu_stack_probe.S"));
    }
    const archive = b.addLibrary(.{
        .name = "zynum_cpu",
        .linkage = .static,
        .root_module = archive_root,
    });
    const install = b.getInstallStep();
    if (linux_gnu_x86_64) {
        // Resolve the SDK's wide arithmetic with the same compiler runtime as
        // the shared library. Bind hidden helpers locally before the archive
        // can enter the caller's link, including the caller's complex ABI.
        archive.bundle_compiler_rt = true;
        const merge = b.addSystemCommand(&.{ b.graph.zig_exe, "ld.lld", "-r", "--whole-archive" });
        merge.addFileArg(archive.getEmittedBin());
        merge.addArgs(&.{ "--no-whole-archive", "-o" });
        const merged_object = merge.addOutputFileArg("zynum_cpu_merged.o");

        const localize = b.addSystemCommand(&.{ "objcopy", "--localize-hidden" });
        localize.addFileArg(merged_object);
        const isolated_object = localize.addOutputFileArg("zynum_cpu.o");

        const assemble = b.addSystemCommand(&.{ b.graph.zig_exe, "ar", "rcsD" });
        const isolated_archive = assemble.addOutputFileArg("libzynum_cpu.a");
        assemble.addFileArg(isolated_object);
        install.dependOn(&b.addInstallFileWithDir(isolated_archive, .lib, "libzynum_cpu.a").step);
    } else {
        // Apple's system compiler runtime does not supply all the binary128
        // helpers used by the checked numerical paths. Keep a plain Clang
        // client self-contained when it links the installed Mach-O archive.
        if (target.result.os.tag == .macos) archive.bundle_compiler_rt = true;
        install.dependOn(&b.addInstallArtifact(archive, if (windows)
            .{ .dest_dir = .{ .override = .{ .custom = "lib/static" } } }
        else
            .{}).step);
    }

    const headers = [_][]const u8{ "status.h", "views.h", "cpu.h", "dense.h", "grid.h", "sparse.h", "spectral.h", "fourier.h" };
    for (headers) |header| {
        const path = b.fmt("zynum/{s}", .{header});
        install.dependOn(&b.addInstallFileWithDir(core_package.path(b.fmt("include/{s}", .{path})), .header, path).step);
    }
    const target_package_config = if (target.result.os.tag == .linux and @hasDecl(zynum_build, "linuxCpuSdkPkgConfig"))
        zynum_build.linuxCpuSdkPkgConfig(core_package)
    else if (target.result.os.tag == .macos)
        b.addWriteFiles().add("zynum_cpu.pc", zynum_build.standard_sdk.macosPkgConfig(b.allocator, target, "zynum_cpu.pc"))
    else
        core_package.path("pkgconfig/zynum_cpu.pc");
    install.dependOn(&b.addInstallFileWithDir(target_package_config, .lib, "pkgconfig/zynum_cpu.pc").step);
    if (target.result.os.tag == .linux or target.result.os.tag == .windows or target.result.os.tag == .macos) {
        const body = zynum_build.standard_sdk.portableConfig(b.allocator, target, @embedFile("ZynumCPUConfig.cmake"), "include/zynum/", &headers);
        const config = b.addWriteFiles().add("ZynumCPUConfig.cmake", body);
        install.dependOn(&b.addInstallFileWithDir(config, .lib, "cmake/ZynumCPU/ZynumCPUConfig.cmake").step);
        install.dependOn(&b.addInstallFileWithDir(core_package.path("build/sdk_version.cmake"), .lib, "cmake/ZynumCPU/ZynumCPUConfigVersion.cmake").step);
        install.dependOn(&b.addInstallFileWithDir(core_package.path("build/sdk_targets.cmake"), .lib, "cmake/ZynumCPU/ZynumSDKTargets.cmake").step);
    }
    install.dependOn(&b.addInstallFileWithDir(core_package.path("src/numerics/execution/ZIG-MIT"), .prefix, "share/licenses/zynum/ZIG-MIT").step);
    for ([_][]const u8{ "LICENSE", "COPYING" }) |notice| {
        install.dependOn(&b.addInstallFileWithDir(core_package.path(notice), .prefix, b.fmt("share/licenses/zynum/{s}", .{notice})).step);
    }
}
