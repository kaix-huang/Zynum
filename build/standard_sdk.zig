// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Relocatable SDK metadata and installation of host-only compatibility
//! libraries. Only the compatibility installer constructs a Core module.
const std = @import("std");
const Build = std.Build;
const Path = Build.LazyPath;
const Family = enum { fftw, lapacke, sparse, sparse_ilp64, standard };
const sparse_base = "interface_subset/mkl2026.lp64/sparse-csr-csc-mv-mm-ordinary-lp64-v1";
const sparse_ilp64_base = "interface_subset/mkl2026.ilp64/sparse-csr-csc-mv-mm-ordinary-ilp64-v1";
const base = "interface_subset/mkl2026.lp64/potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-complex-gelsd-gesvd-ordinary-lp64-v1";
const evd = "interface_components/mkl2026.lp64/evd-v1";

/// Portable SDKs install checked-in declarations. Bind the target and
/// exact installed bytes in the build runner, including on cross builds.
pub fn portableConfig(
    allocator: std.mem.Allocator,
    target: Build.ResolvedTarget,
    comptime template: []const u8,
    comptime prefix: []const u8,
    comptime files: []const []const u8,
) []const u8 {
    const id = std.fmt.allocPrint(allocator, "{s}-{s}-{s}", .{
        @tagName(target.result.cpu.arch), @tagName(target.result.os.tag), @tagName(target.result.abi),
    }) catch @panic("out of memory");
    const target_body = std.mem.replaceOwned(u8, allocator, template, "@ZYNUM_TARGET@", id) catch @panic("out of memory");
    const deployment = if (target.result.os.tag == .macos)
        std.fmt.allocPrint(allocator, "MACOS_DEPLOYMENT_TARGET {f}", .{target.result.os.version_range.semver.min}) catch @panic("out of memory")
    else
        "";
    const body = std.mem.replaceOwned(u8, allocator, target_body, "@ZYNUM_MACOS_DEPLOYMENT_TARGET@", deployment) catch @panic("out of memory");
    const Hash = std.crypto.hash.sha2.Sha256;
    var entries: [files.len][]const u8 = undefined;
    inline for (files, 0..) |file, i| {
        const bytes = @embedFile("../" ++ prefix ++ file);
        var digest: [Hash.digest_length]u8 = undefined;
        Hash.hash(bytes, &digest, .{});
        entries[i] = std.fmt.allocPrint(allocator, "{s}={s}", .{
            std.fs.path.basename(file), std.fmt.bytesToHex(digest, .lower),
        }) catch @panic("out of memory");
    }
    const list = std.mem.join(allocator, "\n            ", &entries) catch @panic("out of memory");
    return std.mem.replaceOwned(u8, allocator, body, "@ZYNUM_HEADER_DIGESTS@", list) catch @panic("out of memory");
}

/// The portable SDK's metadata must agree with its resolved producer target.
pub fn macosPkgConfig(allocator: std.mem.Allocator, target: Build.ResolvedTarget, comptime file: []const u8) []const u8 {
    const contents = @embedFile("../pkgconfig/" ++ file);
    return std.fmt.allocPrint(allocator, "{s}macos_deployment_target={f}\n", .{
        contents, target.result.os.version_range.semver.min,
    }) catch @panic("out of memory");
}

const Setup = struct {
    b: *Build,
    package: *Build.Dependency,
    target: Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    python: []const u8,
    contract: []const u8,
    core: *Build.Module,

    fn module(self: Setup, source: Path) *Build.Module {
        return self.b.createModule(.{
            .root_source_file = source,
            .target = self.target,
            .optimize = self.optimize,
            .link_libc = true,
        });
    }

    fn binding(self: Setup, source: []const u8) *Build.Module {
        const owner = self.module(self.package.path(source));
        owner.addImport("zynum-core", self.core);
        return owner;
    }

    fn generate(self: Setup, source: []const u8) *Build.Step.Run {
        const run = self.b.addSystemCommand(&.{ self.python, "-B" });
        run.addFileArg(self.package.path(source));
        return run;
    }

    fn fftw(self: Setup) Path {
        const run = self.generate("bindings/fftw/generate.py");
        run.addFileArg(self.package.path("tools/fftw_profile.json"));
        run.addFileArg(self.package.path("tools/interface_templates/fftw_exports.zig.in"));
        run.addArg(self.contract);
        const out = run.addOutputDirectoryArg("fftw-sdk");
        const layout = self.b.createModule(.{ .target = self.target, .optimize = self.optimize, .link_libc = true });
        layout.addIncludePath(out);
        layout.addCSourceFile(.{ .file = self.package.path("bindings/fftw/layout.c"), .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Werror" } });
        const check = self.b.addObject(.{ .name = "fftw-layout-check", .root_module = layout });
        self.b.getInstallStep().dependOn(&check.step);
        return out;
    }

    fn lapacke(self: Setup) Path {
        const run = self.generate("bindings/lapacke/generate.py");
        run.addArgs(&.{ "--target", self.contract });
        for ([_][]const u8{ base ++ "/exports.zig", base ++ "/subset.h", evd ++ "/exports.zig", evd ++ "/lapacke_evd.h", "bindings/lapacke/lapacke.h.in" }) |input| {
            run.addFileArg(self.package.path(input));
        }
        return run.addOutputDirectoryArg("lapacke-sdk");
    }

    fn sparse(self: Setup, comptime wide: bool) Path {
        const run = self.generate("bindings/sparse/generate.py");
        const source = if (wide) sparse_ilp64_base else sparse_base;
        run.addArg(self.contract);
        if (wide) {
            run.addArg("--integer-bits=64");
        } else {
            // The LP64 provider also accepts explicitly suffixed 64-bit calls.
            run.addArg("--explicit64");
            run.addFileArg(self.package.path(sparse_ilp64_base ++ "/exports.zig"));
            run.addFileArg(self.package.path(sparse_ilp64_base ++ "/subset.h"));
        }
        run.addFileArg(self.package.path(source ++ "/exports.zig"));
        run.addFileArg(self.package.path(source ++ "/subset.h"));
        return run.addOutputDirectoryArg("sparse-sdk");
    }

    fn combined(self: Setup, lp: Path, fft: Path, sp: Path) Path {
        const run = self.generate("bindings/standard/manifest.py");
        run.addFileArg(self.package.path("include/zynum/blas/abi_manifest.json"));
        run.addFileArg(lp.path(self.b, "abi_manifest.json"));
        run.addFileArg(fft.path(self.b, "abi_manifest.json"));
        run.addFileArg(sp.path(self.b, "abi_manifest.json"));
        return run.addOutputDirectoryArg("standard-sdk");
    }
};

const Profile = struct {
    api: []const u8,
    library: []const u8,
    source: Path,
    imports: []const Build.Module.Import,
    exports: Path,

    fn root(self: Profile, setup: Setup) *Build.Module {
        const m = setup.module(self.source);
        for (self.imports) |item| m.addImport(item.name, item.module);
        return m;
    }
};

pub fn install(b: *Build, comptime family: Family) void {
    // Passing a resolved target to the Core dependency always supplies a
    // CPU. Resolve auto here, while the caller's original choice is visible.
    const mode = b.option(enum { auto, dynamic, specialized }, "dispatch", "CPU dispatch mode") orelse .auto;
    const dynamic = switch (mode) {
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
    // The host patch level can be newer than the installed Apple SDK.
    // Use Zig's macOS deployment range for a portable SDK unless the
    // producer requested an explicit target (including native).
    if (b.graph.host.result.os.tag == .macos and !b.user_input_options.contains("target"))
        query.os_tag = .macos;
    const target = b.resolveTargetQuery(query);
    const optimize = b.standardOptimizeOption(.{});
    const linux = target.result.cpu.arch == .x86_64 and target.result.os.tag == .linux and target.result.abi == .gnu;
    const apple = target.result.cpu.arch == .aarch64 and target.result.os.tag == .macos;
    if (!linux and !apple) std.process.fatal("This SDK requires Linux x86-64 GNU or macOS arm64", .{});
    // A caller may already own a parallel region. Bound the compatibility
    // provider even when a process-wide environment setting asks for more.
    const package = b.dependency("zynum", .{
        .target = target,
        .optimize = optimize,
        .@"thread-limit" = @as(usize, 1),
        .dispatch = if (dynamic) @as([]const u8, "dynamic") else "specialized",
    });
    const setup: Setup = .{
        .b = b,
        .package = package,
        .target = target,
        .optimize = optimize,
        .python = b.option([]const u8, "host-python", "Python 3 interpreter for declaration generation") orelse "python3",
        .contract = if (linux) "linux-x86_64-sysv-lp64-v1" else "apple-arm64-default-c-v1",
        .core = package.module("zynum").import_table.get("zynum-core").?,
    };
    const stem = @tagName(family);
    const api = switch (family) {
        .standard => "ZynumStandard",
        .fftw => "ZynumFFTW",
        .lapacke => "ZynumLAPACKE",
        .sparse => "ZynumSparse",
        .sparse_ilp64 => "ZynumSparseILP64",
    };
    const lib = "zynum_" ++ stem;
    const want_fft = family == .fftw or family == .standard;
    const want_lapacke = family == .lapacke or family == .standard;
    const wide_sparse = family == .sparse_ilp64;
    const want_sparse = family == .sparse or wide_sparse or family == .standard;
    const sp = if (want_sparse) setup.sparse(wide_sparse) else {};
    const fft = if (want_fft) setup.fftw() else {};
    const lp = if (want_lapacke) setup.lapacke() else {};
    const exports = switch (family) {
        .fftw => fft,
        .lapacke => lp,
        .sparse, .sparse_ilp64 => sp,
        .standard => setup.combined(lp, fft, sp),
    };
    const fft_import = if (want_fft) Build.Module.Import{
        .name = "fftw-interface-owner",
        .module = setup.binding("src/interop/fftw_binding.zig"),
    } else {};
    const lapack_import = if (want_lapacke) Build.Module.Import{
        .name = "lapacke-interface-owner",
        .module = setup.binding("src/interop/lapacke_binding.zig"),
    } else {};
    const sparse_import = if (want_sparse) Build.Module.Import{
        .name = "sparse-interface-owner",
        .module = setup.binding("src/interop/mkl_sparse_binding.zig"),
    } else {};
    const diagnostics = if (want_lapacke) Build.Module.Import{
        .name = "lapacke-diagnostics",
        .module = setup.module(package.path("bindings/lapacke/diagnostics.zig")),
    } else {};
    const profile: Profile = .{
        .api = api,
        .library = lib,
        .source = switch (family) {
            .fftw, .sparse, .sparse_ilp64 => exports.path(b, "exports.zig"),
            .lapacke => lp.path(b, "root.zig"),
            .standard => package.path("src/interop/standard_binding.zig"),
        },
        .imports = switch (family) {
            .fftw => &.{fft_import},
            .sparse, .sparse_ilp64 => &.{sparse_import},
            .lapacke => &.{ lapack_import, diagnostics },
            .standard => blk: {
                const fft_symbols = setup.module(fft.path(b, "exports.zig"));
                fft_symbols.addImport(fft_import.name, fft_import.module);
                const lapack_symbols = setup.module(lp.path(b, "root.zig"));
                lapack_symbols.addImport(lapack_import.name, lapack_import.module);
                lapack_symbols.addImport(diagnostics.name, diagnostics.module);
                const sparse_symbols = setup.module(sp.path(b, "exports.zig"));
                sparse_symbols.addImport(sparse_import.name, sparse_import.module);
                break :blk &.{
                    .{ .name = "zynum-core", .module = setup.core },
                    .{ .name = "zynum-blas-abi", .module = setup.binding("src/blas/abi/root.zig") },
                    fft_import,
                    lapack_import,
                    sparse_import,
                    .{ .name = "sparse-exports", .module = sparse_symbols },
                    .{ .name = "fftw-exports", .module = fft_symbols },
                    .{ .name = "lapacke-exports", .module = lapack_symbols },
                };
            },
        },
        .exports = exports,
    };
    const minimum = if (apple) b.fmt("{f}", .{target.result.os.version_range.semver.min}) else "";
    installLibraries(setup, profile, linux, family, minimum);

    const step = b.getInstallStep();
    const include_dir = if (wide_sparse) "zynum/sparse/ilp64" else "zynum/" ++ stem;
    const include = include_dir ++ "/";
    const config = setup.generate("bindings/sdk_config.py");
    if (apple) config.addArgs(&.{ "--macos-deployment-target", minimum });
    config.addFileArg(b.path(api ++ "Config.cmake"));
    if (want_sparse) installHeader(b, config, sp.path(b, "mkl_spblas.h"), include ++ "mkl_spblas.h");
    if (want_fft) {
        inline for (.{ "fftw3.h", "fftw3.f03" }) |file| {
            installHeader(b, config, fft.path(b, file), include ++ file);
        }
    }
    if (want_lapacke) installHeader(b, config, lp.path(b, "lapacke.h"), include ++ "lapacke.h");
    if (family == .standard) {
        installHeader(b, config, b.path("lapack.f90"), include ++ "lapack.f90");
        inline for (.{ "cblas.h", "blas.h", "blas.f90" }) |file| {
            installHeader(b, config, package.path("include/zynum/blas/" ++ file), include ++ file);
        }
    }
    installHeader(b, config, exports.path(b, "abi_manifest.json"), include ++ "abi_manifest.json");
    const dir = "cmake/" ++ api ++ "/";
    const configured = config.addOutputFileArg(api ++ "Config.cmake");
    step.dependOn(&b.addInstallFileWithDir(configured, .lib, dir ++ api ++ "Config.cmake").step);
    step.dependOn(&b.addInstallFileWithDir(package.path("build/sdk_version.cmake"), .lib, dir ++ api ++ "ConfigVersion.cmake").step);
    step.dependOn(&b.addInstallFileWithDir(package.path("build/sdk_targets.cmake"), .lib, dir ++ "ZynumSDKTargets.cmake").step);
    // pkgconf and classic pkg-config disagree on quotes in flag bodies.
    // Expand a separate quoted variable only in flags, preserving --variable.
    const pc = "prefix=${pcfiledir}/../..\nlibdir=${prefix}/lib\nincludedir=${prefix}/include/" ++ include_dir ++
        "\nlib_arg=\"${libdir}\"\ninclude_arg=\"${includedir}\"\nroot_include_arg=\"${prefix}/include\"" ++
        "\n\nName: " ++ lib ++ "\nDescription: " ++ api ++ " serial compatibility library\nVersion: 0.0.1-beta\nLibs: -L${lib_arg} -l" ++ lib ++ "\nCflags: -I${include_arg}" ++ (if (want_sparse) " -I${root_include_arg}" else "") ++
        (if (wide_sparse) " -DMKL_ILP64" else "") ++ "\n";
    const metadata = b.addWriteFiles().add(lib ++ ".pc", if (linux)
        pc ++ "Libs.private: -lm -pthread\n"
    else
        b.fmt("{s}macos_deployment_target={s}\n", .{ pc, minimum }));
    step.dependOn(&b.addInstallFileWithDir(metadata, .lib, "pkgconfig/" ++ lib ++ ".pc").step);
    for ([_][]const u8{ "LICENSE", "COPYING", "src/numerics/execution/ZIG-MIT" }) |file| {
        const name = b.fmt("share/licenses/zynum/{s}", .{std.fs.path.basename(file)});
        step.dependOn(&b.addInstallFileWithDir(package.path(file), .prefix, name).step);
    }
}

// Feed each installed declaration to the config generator from the same
// build edge, including generated headers and the target manifest.
fn installHeader(b: *Build, config: *Build.Step.Run, file: Path, destination: []const u8) void {
    config.addFileArg(file);
    b.getInstallStep().dependOn(&b.addInstallFileWithDir(file, .header, destination).step);
}

fn installLibraries(setup: Setup, profile: Profile, linux: bool, comptime family: Family, minimum: []const u8) void {
    const minor: usize = switch (family) {
        .standard => 3,
        .sparse, .lapacke => 1,
        else => 0,
    };
    const b = setup.b;
    const name = b.fmt("lib{s}.a", .{profile.library});
    const archive_root = profile.root(setup);
    if (linux) archive_root.addAssemblyFile(setup.package.path("src/numerics/execution/linux_x86_64_gnu_stack_probe.S"));
    const archive = b.addLibrary(.{ .name = profile.library, .linkage = .static, .root_module = archive_root });
    archive.bundle_compiler_rt = true;

    const step = b.getInstallStep();
    if (linux) {
        const shared = b.addLibrary(.{
            .name = profile.library,
            .linkage = .dynamic,
            .version = .{ .major = 1, .minor = minor, .patch = 0 },
            .root_module = profile.root(setup),
            .use_llvm = true,
            .use_lld = true,
        });
        shared.setVersionScript(profile.exports.path(b, "exports.map"));
        b.installArtifact(shared);
        const merge = b.addSystemCommand(&.{ b.graph.zig_exe, "ld.lld", "-r", "--whole-archive" });
        merge.addFileArg(archive.getEmittedBin());
        merge.addArgs(&.{ "--no-whole-archive", "-o" });
        const merged = merge.addOutputFileArg("merged.o");
        const objcopy = b.option([]const u8, "objcopy", "GNU objcopy or compatible LLVM objcopy") orelse "objcopy";
        const localize = b.addSystemCommand(&.{ objcopy, "--localize-hidden" });
        localize.addFileArg(merged);
        const isolated = localize.addOutputFileArg("local.o");
        const assemble = b.addSystemCommand(&.{ b.graph.zig_exe, "ar", "rcsD" });
        const library = assemble.addOutputFileArg(name);
        assemble.addFileArg(isolated);
        step.dependOn(&b.addInstallFileWithDir(library, .lib, name).step);
    } else {
        // Darwin's partial link and nmedit keep internal compiler-rt and
        // implementation symbols private in the static archive too.
        const repack = b.addSystemCommand(&.{setup.python});
        repack.addFileArg(setup.package.path("tools/repack_darwin_archive.py"));
        repack.addArg(b.graph.zig_exe);
        repack.addFileArg(archive.getEmittedBin());
        const rebuilt = repack.addOutputFileArg(name);
        const merge = b.addSystemCommand(&.{ "xcrun", "ld", "-r", "-arch", "arm64", "-platform_version", "macos", minimum, minimum, "-all_load" });
        merge.addFileArg(rebuilt);
        merge.addArg("-o");
        const merged = merge.addOutputFileArg("merged.o");
        const localize = b.addSystemCommand(&.{ "xcrun", "nmedit", "-s" });
        localize.addFileArg(profile.exports.path(b, "exports.macho"));
        localize.addFileArg(merged);
        localize.addArg("-o");
        const local = localize.addOutputFileArg("local.o");
        const assemble = b.addSystemCommand(&.{ "xcrun", "libtool", "-static", "-D", "-o" });
        const library = assemble.addOutputFileArg(name);
        assemble.addFileArg(local);
        step.dependOn(&b.addInstallFileWithDir(library, .lib, name).step);

        // Use the same object for both linkage choices.
        const dylib = b.fmt("lib{s}.dylib", .{profile.library});
        const link = b.addSystemCommand(&.{
            "xcrun",                                       "clang",                    "-target",                "arm64-apple-macos", "-dynamiclib",
            "-current_version",                            b.fmt("1.{d}.0", .{minor}), "-compatibility_version", "1.0.0",             b.fmt("-Wl,-install_name,@rpath/{s}", .{dylib}),
            b.fmt("-mmacosx-version-min={s}", .{minimum}), "-Xlinker",                 "-exported_symbols_list", "-Xlinker",
        });
        link.addFileArg(profile.exports.path(b, "exports.macho"));
        link.addFileArg(local);
        link.addArg("-o");
        const output = link.addOutputFileArg(dylib);
        step.dependOn(&b.addInstallFileWithDir(output, .lib, dylib).step);
    }
}
