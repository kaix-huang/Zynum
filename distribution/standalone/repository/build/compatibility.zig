// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

const Profiles = @import("blas_profiles.zig").Profiles;

pub fn installBlas(b: *std.Build, abi: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, profiles: Profiles) *std.Build.Step {
    const compat: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path(profiles.root()),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "zynum-blas-abi", .module = abi }},
    };
    const shared = b.addLibrary(.{ .name = "zynum_blas", .linkage = .dynamic, .root_module = b.createModule(compat) });
    const archive_root = b.createModule(compat);
    if (target.result.cpu.arch == .x86_64 and target.result.os.tag == .linux and target.result.abi == .gnu) {
        archive_root.addAssemblyFile(b.path("src/numerics/execution/linux_x86_64_gnu_stack_probe.S"));
    }
    const archive = b.addLibrary(.{ .name = "zynum_blas", .linkage = .static, .root_module = archive_root });
    const libraries = b.step("install-libraries", "Install the shared and static BLAS compatibility libraries");
    const install_shared = b.addInstallArtifact(shared, .{});
    libraries.dependOn(&install_shared.step);
    const bench_tools = @import("benchmarks.zig").add(b, target, optimize, shared, &install_shared.step);
    if (target.result.ofmt == .macho) {
        const repack = b.addSystemCommand(&.{ "python3", "tools/repack_darwin_archive.py", b.graph.zig_exe });
        repack.addFileArg(archive.getEmittedBin());
        libraries.dependOn(&b.addInstallFileWithDir(repack.addOutputFileArg("libzynum_blas.a"), .lib, "libzynum_blas.a").step);
    } else {
        const archive_options: std.Build.Step.InstallArtifact.Options = if (target.result.os.tag == .windows)
            .{ .dest_dir = .{ .override = .{ .custom = "lib/static" } } }
        else
            .{};
        libraries.dependOn(&b.addInstallArtifact(archive, archive_options).step);
    }
    const headers = b.option(bool, "compat-headers", "Install the CBLAS and Fortran declarations") orelse true;
    @import("host_checks.zig").add(b, target, libraries, headers, bench_tools);
    if (headers) {
        const sdk = @import("blas_install.zig");
        for (sdk.headers) |file| libraries.dependOn(&b.addInstallFileWithDir(b.path(file), .prefix, file).step);
        const pc = if (target.result.os.tag == .linux)
            b.addWriteFiles().add("zynum_blas.pc", sdk.linux_pc)
        else
            b.path("pkgconfig/zynum_blas.pc");
        libraries.dependOn(&b.addInstallFileWithDir(pc, .lib, "pkgconfig/zynum_blas.pc").step);
        const config = sdk.cmakeConfig(b, target);
        libraries.dependOn(&b.addInstallFileWithDir(config, .lib, "cmake/ZynumBLAS/ZynumBLASConfig.cmake").step);
        libraries.dependOn(&b.addInstallFileWithDir(b.path("build/sdk_version.cmake"), .lib, "cmake/ZynumBLAS/ZynumBLASConfigVersion.cmake").step);
        libraries.dependOn(&b.addInstallFileWithDir(b.path("build/sdk_targets.cmake"), .lib, "cmake/ZynumBLAS/ZynumSDKTargets.cmake").step);
    }
    return libraries;
}
