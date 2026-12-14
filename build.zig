// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

const DispatchMode = enum { auto, dynamic, specialized };

pub fn build(b: *std.Build) void {
    const optimize = b.option(std.lang.Optimize, "optimize", "Explicit optimization mode") orelse
        b.standardOptimizeOption(.{ .preferred_optimize_mode = .fast });
    const compatibility = b.option(bool, "compatibility", "Expose compatibility modules and BLAS installation") orelse true;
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
    addGpu(b, target, optimize);
    const apple_amx = b.option(bool, "apple-amx", "Enable the experimental matrix extension on Apple arm64") orelse false;
    if (apple_amx and (target.result.cpu.arch != .aarch64 or target.result.os.tag != .macos)) {
        @panic("-Dapple-amx=true requires an aarch64-macos target");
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
    const module = addFacade(b, core, target, optimize, "zynum", if (compatibility) "zynum" else "explicit");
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
    const test_step = addContractSteps(b, module, options_module, target, optimize);
    if (compatibility) {
        addCompatibilityTests(b, test_step, core, module, target, optimize);
        addPublicCompatibilityTests(b, test_step, core, module, target, optimize);
        addAdditionalPublicBlasTests(b, core, module, target, optimize);
    }

    if (dynamic) {
        for (buildKernelTiers(b, target, optimize, apple_amx, false, false, false, false)) |object| {
            core.addObject(object);
        }
    }
    if (target.result.cpu.arch == .x86_64) {
        addIsolatedX86(b, core, target, optimize, options_module, compatibility);
    }
    if (compatibility) {
        addPublicKernelTests(b, core, target, optimize);
        addPublicSurfaceTests(b, module, target, optimize);
    }
    const libraries = if (compatibility) installBlas(b, core, target, optimize) else null;
    // A plain `zig build` has always installed the compatibility SDK.
    if (libraries) |step| b.getInstallStep().dependOn(step);
    for ([_][]const u8{ "LICENSE", "COPYING", "src/numerics/execution/ZIG-MIT" }) |path| {
        const destination = b.fmt("share/licenses/zynum/{s}", .{std.fs.path.basename(path)});
        const install = b.addInstallFileWithDir(b.path(path), .prefix, destination);
        b.getInstallStep().dependOn(&install.step);
        if (libraries) |step| step.dependOn(&install.step);
    }
}

// Keep device compilation lazy. Importing the CPU module neither emits
// a kernel image nor opens a driver.
fn addGpu(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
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
            .root_source_file = b.path("src/gpu/device/kernels.zig"),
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
    const image = b.addInstallFile(ptx, "share/zynum/kernels.ptx");
    b.step("gpu-kernels", "Emit the Zig device kernels as PTX").dependOn(&image.step);
    const gpu_benchmark = b.addExecutable(.{
        .name = "zynum-gpu-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/gpu.zig"),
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
    b.step("test-gpu-host", "Check GPU contracts without a device").dependOn(&b.addRunArtifact(host_tests).step);
    const check = b.step("gpu-check", "Build and install the device tests and GPU example without running them");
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
        b.step(case.step, case.description).dependOn(&b.addRunArtifact(app).step);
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

fn addFacade(b: *std.Build, core: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, name: []const u8, facade: []const u8) *std.Build.Module {
    return b.addModule(name, .{
        .root_source_file = b.path(b.fmt("src/facades/{s}.zig", .{facade})),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "zynum-core", .module = core }},
    });
}

fn addContractSteps(b: *std.Build, module: *std.Build.Module, options: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) *std.Build.Step {
    const tests = b.addTest(.{
        .name = "zynum-explicit-contract",
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/explicit_contract.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "zynum", .module = module },
                .{ .name = "zynum-build-options", .module = options },
            },
        }),
    });
    const test_step = b.step("test", "Run the standalone numerical API contract");
    test_step.dependOn(&b.addRunArtifact(tests).step);
    const product_tests = b.addTest(.{
        .name = "zynum-binary128-product",
        .use_llvm = true,
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/binary128_product.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{
                .name = "binary128",
                .module = b.createModule(.{
                    .root_source_file = b.path("src/numerics/binary128.zig"),
                    .target = target,
                    .optimize = optimize,
                }),
            }},
        }),
    });
    test_step.dependOn(&b.addRunArtifact(product_tests).step);
    const proof_tests = b.addTest(.{
        .name = "zynum-eigen-proof",
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/eigen_proof.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{
                .name = "eigen-proof",
                .module = b.createModule(.{
                    .root_source_file = b.path("src/lapack/core/eigen_proof.zig"),
                    .target = target,
                    .optimize = optimize,
                }),
            }},
        }),
    });
    test_step.dependOn(&b.addRunArtifact(proof_tests).step);

    const example = b.addExecutable(.{
        .name = "zynum-zig-matrix-multiply",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/zig/matrix_multiply.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "zynum", .module = module }},
        }),
    });
    b.step("example", "Run the explicit Zig matrix multiplication example").dependOn(&b.addRunArtifact(example).step);

    const patterns = b.addExecutable(.{
        .name = "zynum-operator-patterns",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/operator_patterns.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "zynum", .module = module }},
        }),
    });
    b.step("example-patterns", "Compose a Chebyshev expansion and an FFT action").dependOn(&b.addRunArtifact(patterns).step);

    const benchmark = b.addExecutable(.{
        .name = "zynum-numerical-sequence",
        .root_module = b.createModule(.{
            .root_source_file = b.path("examples/numerical_sequence.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "zynum", .module = module }},
        }),
    });
    const run_benchmark = b.addRunArtifact(benchmark);
    run_benchmark.addPassthruArgs();
    b.step("bench-sequence", "Run the public numerical-sequence benchmark").dependOn(&run_benchmark.step);
    return test_step;
}

fn addCompatibilityTests(b: *std.Build, test_step: *std.Build.Step, core: *std.Build.Module, module: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const test_module = b.createModule(.{
        .root_source_file = b.path("test/compatibility.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zynum", .module = module }},
    });
    for ([_][]const u8{ "blas", "lapack", "sparse" }) |facade| {
        const name = b.fmt("zynum-{s}", .{facade});
        test_module.addImport(name, addFacade(b, core, target, optimize, name, facade));
    }
    const tests = b.addTest(.{ .name = "zynum-compatibility", .root_module = test_module });
    test_step.dependOn(&b.addRunArtifact(tests).step);
}

fn addPublicCompatibilityTests(b: *std.Build, test_step: *std.Build.Step, core: *std.Build.Module, module: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const step = b.step("test-public-compat", "Run public Zig, CBLAS and Fortran compatibility regressions");
    test_step.dependOn(step);
    const blas = b.modules.get("zynum-blas").?;
    const abi = createBlasAbi(b, core, target, optimize);
    const translated_headers = b.addTranslateC(.{
        .root_source_file = b.path("test/headers/compat_headers.h"),
        .target = target,
        .optimize = optimize,
    });
    translated_headers.addIncludePath(b.path("include"));
    const tests = [_]struct {
        source_path: []const u8,
        import: std.Build.Module.Import,
    }{
        .{ .source_path = "test/api/zynum_test.zig", .import = .{ .name = "zynum", .module = module } },
        .{ .source_path = "test/api/zynum_blas_module_test.zig", .import = .{ .name = "zynum-blas", .module = blas } },
        .{ .source_path = "test/abi/cblas_compat_test.zig", .import = .{ .name = "zynum-blas-abi", .module = abi } },
        .{ .source_path = "test/abi/fortran_compat_test.zig", .import = .{ .name = "zynum-blas-abi", .module = abi } },
        .{ .source_path = "test/headers/compat_headers_smoke.zig", .import = .{ .name = "compat-headers", .module = translated_headers.createModule() } },
    };
    for (tests) |test_case| {
        const test_compile = b.addTest(.{
            .name = std.fs.path.stem(test_case.source_path),
            .root_module = b.createModule(.{
                .root_source_file = b.path(test_case.source_path),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{test_case.import},
            }),
        });
        step.dependOn(&b.addRunArtifact(test_compile).step);
    }
}

fn addPublicSurfaceTests(b: *std.Build, module: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const step = b.step("test-public-surface", "Run the exact public Zig compatibility surface regressions");
    for ([_]bool{ true, false }) |top| {
        const options = b.addOptions();
        options.addOption(bool, "is_top_level", top);
        const tests = b.addTest(.{
            .name = if (top) "zynum-surface" else "zynum-blas-surface",
            .root_module = b.createModule(.{
                .root_source_file = b.path("test/api/public_surface_contract_test.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "public-surface", .module = if (top) module else b.modules.get("zynum-blas").? },
                    .{ .name = "public-surface-contract-options", .module = options.createModule() },
                    .{ .name = "public-blas-module", .module = b.modules.get("zynum-blas").? },
                },
            }),
        });
        step.dependOn(&b.addRunArtifact(tests).step);
    }
}

fn addPublicKernelTests(b: *std.Build, core: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const root = b.createModule(.{
        .root_source_file = b.path("src/public_blas_tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        // Keep line traces in Debug. The large optimized test root incurs
        // substantial LLVM debug-variable history processing on Mach-O.
        .strip = if (optimize == .debug) null else true,
    });
    var imports = core.import_table.iterator();
    while (imports.next()) |entry| root.addImport(entry.key_ptr.*, entry.value_ptr.*);
    for (core.link_objects.items) |object| root.addObject(object.other_step);
    const tests = b.addTest(.{ .name = "zynum-public-kernel-tests", .root_module = root });
    const step = b.step("test-public-kernels", "Run standalone BLAS kernel correctness regressions");
    step.dependOn(&b.addRunArtifact(tests).step);
    const owner = b.createModule(.{
        .root_source_file = b.path("src/numerics/execution/owner.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "zynum-build-options", .module = core.import_table.get("zynum-build-options").? },
            .{ .name = "zynum-numerics-resources", .module = core.import_table.get("zynum-numerics-resources").? },
        },
    });
    const owner_tests = b.addTest(.{ .name = "zynum-public-executor-tests", .root_module = owner });
    step.dependOn(&b.addRunArtifact(owner_tests).step);
}

fn addAdditionalPublicBlasTests(b: *std.Build, core: *std.Build.Module, facade: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const step = b.step("test-public-blas-edge", "Run public strided vector and right triangular BLAS regressions");
    const abi = b.createModule(.{
        .root_source_file = b.path("src/blas/abi/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "zynum-core", .module = core }},
    });
    const tests = b.addTest(.{
        .name = "zynum-public-blas-edge",
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/blas_edge/root.zig"),
            .target = target,
            .optimize = optimize,
            .strip = if (optimize == .debug) null else true,
            .link_libc = true,
            .imports = &.{
                .{ .name = "zynum", .module = facade },
                .{ .name = "zynum-blas-abi", .module = abi },
            },
        }),
    });
    step.dependOn(&b.addRunArtifact(tests).step);
}

fn addIsolatedX86(b: *std.Build, core: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize, options: *std.Build.Module, compatibility: bool) void {
    const sources = [_]struct { name: []const u8, path: []const u8, needs_options: bool, compatibility_only: bool = false }{
        .{ .name = "zynum-level1-x86-stride2-isolated", .path = "src/blas/level1_stride2_object_root.zig", .needs_options = true, .compatibility_only = true },
        .{ .name = "zynum-level2-x86-compact-triangular-isolated", .path = "src/blas/level2_compact_triangular_object_root.zig", .needs_options = false },
        .{ .name = "zynum-level2-x86-width-isolated", .path = "src/blas/level2_width_stub_root.zig", .needs_options = false },
    };
    for (sources) |source| {
        if (source.compatibility_only and !compatibility) continue;
        const module = b.createModule(.{
            .root_source_file = b.path(source.path),
            .target = target,
            .optimize = optimize,
            .pic = true,
            .link_libc = true,
        });
        if (source.needs_options) module.addImport("zynum-build-options", options);
        core.addObject(b.addObject(.{ .name = source.name, .root_module = module }));
    }
}

fn createBlasAbi(b: *std.Build, core: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = b.path("src/blas/abi/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "zynum-core", .module = core }},
    });
}

fn installBlas(b: *std.Build, core: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) *std.Build.Step {
    const abi = createBlasAbi(b, core, target, optimize);
    const compat: std.Build.Module.CreateOptions = .{
        .root_source_file = b.path("src/blas/compat.zig"),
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
    libraries.dependOn(&b.addInstallArtifact(shared, .{}).step);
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
    if (headers) {
        for ([_][]const u8{ "cblas.h", "blas.h", "blas.f90", "abi_manifest.json" }) |file| {
            const path = b.fmt("include/zynum/blas/{s}", .{file});
            libraries.dependOn(&b.addInstallFileWithDir(b.path(path), .prefix, path).step);
        }
        const package_config = if (target.result.os.tag == .linux)
            b.addWriteFiles().add("zynum_blas.pc", @embedFile("pkgconfig/zynum_blas.pc") ++ "Libs.private: -lm -pthread\n")
        else
            b.path("pkgconfig/zynum_blas.pc");
        libraries.dependOn(&b.addInstallFileWithDir(package_config, .lib, "pkgconfig/zynum_blas.pc").step);
    }
    return libraries;
}

fn buildKernelTiers(
    b: *std.Build,
    baseline: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    apple_amx: bool,
    level1_sve: bool,
    level1_fixed: bool,
    level2_fixed: bool,
    level2_width: bool,
) []const *std.Build.Step.Compile {
    const names: []const []const u8 = switch (baseline.result.cpu.arch) {
        .aarch64 => &.{ "baseline", "aarch64_sve2", "aarch64_sme", "aarch64_sme2", "aarch64_sme2p1" },
        .x86_64 => &.{ "baseline", "x86_avx", "x86_avx2_fma", "x86_avx512" },
        else => &.{"baseline"},
    };
    const libraries = b.allocator.alloc(*std.Build.Step.Compile, names.len) catch @panic("out of memory");
    for (names, 0..) |name, index| {
        var query = baseline.query;
        if (index != 0) {
            query.cpu_model = .baseline;
            query.cpu_features_add = switch (baseline.result.cpu.arch) {
                .aarch64 => switch (index) {
                    1 => std.Target.aarch64.featureSet(&.{.sve2}),
                    2 => std.Target.aarch64.featureSet(&.{.sme}),
                    3 => std.Target.aarch64.featureSet(&.{ .sme2, .sme_f64f64 }),
                    4 => std.Target.aarch64.featureSet(&.{ .sme2p1, .sme_f64f64 }),
                    else => unreachable,
                },
                .x86_64 => switch (index) {
                    1 => std.Target.x86.featureSet(&.{.avx}),
                    2 => std.Target.x86.featureSet(&.{ .avx2, .fma }),
                    3 => std.Target.x86.featureSet(&.{ .avx512f, .avx512dq, .avx512bw, .avx512vl, .fma }),
                    else => unreachable,
                },
                else => unreachable,
            };
        }
        const options = b.addOptions();
        options.addOption(bool, "dynamic_dispatch", false);
        options.addOption(bool, "apple_amx", apple_amx);
        options.addOption(usize, "thread_limit", 0);
        options.addOption([]const u8, "kernel_entry", b.fmt("zynum_internal_kernel_{s}", .{name}));
        options.addOption(bool, "level1_sve_candidates", level1_sve);
        options.addOption(bool, "level1_fixed_candidates", level1_fixed);
        options.addOption(bool, "level2_fixed_candidates", level2_fixed);
        options.addOption(bool, "level2_width_candidates", level2_width);
        const module = b.createModule(.{
            .root_source_file = b.path("src/kernel_object_root.zig"),
            .target = b.resolveTargetQuery(query),
            .optimize = optimize,
            .link_libc = true,
            .pic = true,
        });
        module.addOptions("zynum-build-options", options);
        libraries[index] = b.addObject(.{
            .name = b.fmt("zynum-kernel-{s}-{s}", .{ name, @tagName(optimize) }),
            .root_module = module,
            // Zig 0.17's self-hosted debug backend cannot assemble vmovntdq.
            .use_llvm = if (baseline.result.cpu.arch == .x86_64 and index == 2 and optimize == .debug) true else null,
        });
        // ISA objects must remain separate code-generation units. Never LTO
        // target-specific instructions into the baseline resolver or scheduler.
        libraries[index].lto = .none;
    }
    return libraries;
}
