// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const std = @import("std");

const bench_options = @import("bench_options.zig");

pub fn add(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    shared: *std.Build.Step.Compile,
    install_shared: *std.Build.Step,
) *std.Build.Step {
    const python = b.option([]const u8, "bench-python", "Python 3.11 or newer for benchmark report tools") orelse "python3";
    const comparators = (bench_options.Libraries{
        .openblas = b.option([]const u8, "bench-openblas", "Path to an OpenBLAS shared library, or none"),
        .accelerate = b.option([]const u8, "bench-accelerate", "Path to Accelerate, or none"),
        .mkl = b.option([]const u8, "bench-mkl", "Path to an MKL shared library exporting Fortran BLAS symbols, or none"),
        .aocl_blis = b.option([]const u8, "bench-aocl-blis", "Path to an AOCL-BLIS shared library exporting Fortran BLAS symbols, or none"),
    }).withDefaults(b.graph, target);

    const check = b.step("bench-cpu-check", "Compile and install the CPU BLAS probes and shared library");
    check.dependOn(install_shared);
    const bench = addProbe(b, target, optimize, check, "bench-zynum-blas", "bench/blas/bench.zig");
    const gemm = addProbe(b, target, optimize, check, "gemm-sweep", "bench/blas/gemm_sweep.zig");
    const vector_matrix = addProbe(b, target, optimize, check, "vector-matrix-sweep", "bench/blas/vector_matrix_sweep.zig");
    const level1 = addProbe(b, target, optimize, check, "level1-probe", "bench/blas/level1_probe.zig");
    const dcopy = addProbe(b, target, optimize, check, "dcopy-probe", "bench/blas/dcopy_probe.zig");

    const run_bench = runProbe(b, bench, shared);
    comparators.addTo(run_bench, .probe);
    run_bench.addPassthruArgs();
    b.step("bench", "Benchmark Zynum BLAS and selected comparators").dependOn(&run_bench.step);

    const run_gemm = runProbe(b, gemm, shared);
    bench_options.addReportPath(b.graph, run_gemm, "gemm_sweep.csv");
    run_gemm.step.dependOn(install_shared);
    comparators.addTo(run_gemm, .probe);
    run_gemm.addPassthruArgs();
    b.step("bench-gemm-sweep", "Sweep GEMM shapes and write CSV results").dependOn(&run_gemm.step);

    const isolated_gemm = runPython(b, python, "bench/tools/run_gemm_sweep_isolated.py");
    isolated_gemm.addArg("--gemm-sweep");
    isolated_gemm.addFileArg(gemm.getEmittedBin());
    isolated_gemm.addArgs(&.{ "--process-repeats", "2", "--check" });
    finishReport(b, isolated_gemm, shared, "--zynum-blas", comparators, "gemm_sweep_isolated.csv");
    b.step("bench-gemm-sweep-isolated", "Run a fresh-process GEMM sweep with correctness checks")
        .dependOn(&isolated_gemm.step);

    const run_vector_matrix = runProbe(b, vector_matrix, shared);
    comparators.addTo(run_vector_matrix, .probe);
    run_vector_matrix.addPassthruArgs();
    b.step("bench-vector-matrix-sweep", "Sweep representative BLAS Level 1 and 2 kernels")
        .dependOn(&run_vector_matrix.step);

    const level1_report = runPython(b, python, "bench/tools/run_level1_report.py");
    level1_report.addArg("--level1-probe");
    level1_report.addFileArg(level1.getEmittedBin());
    level1_report.addArg("--copy-probe");
    level1_report.addFileArg(dcopy.getEmittedBin());
    finishReport(b, level1_report, shared, "--zynum", comparators, "perf-report/level1_report.csv");
    b.step("bench-level1-report", "Run the fresh-process BLAS Level 1 report").dependOn(&level1_report.step);

    const level2_report = runPython(b, python, "bench/tools/run_level2_report.py");
    finishReport(b, level2_report, shared, "--zynum", comparators, "perf-report/level2_report.csv");
    b.step("bench-level2-report", "Run the fresh-process BLAS Level 2 report").dependOn(&level2_report.step);

    const reports = [_]struct {
        probe: []const u8,
        source: []const u8,
        script: []const u8,
        csv: []const u8,
        step: []const u8,
        operation: []const u8,
    }{
        .{
            .probe = "rank-k-probe",
            .source = "bench/blas/rank_k_probe.zig",
            .script = "bench/tools/run_rank_k_report.py",
            .csv = "rank_k_report.csv",
            .step = "bench-rank-k-report",
            .operation = "SYRK/HERK",
        },
        .{
            .probe = "symm-probe",
            .source = "bench/blas/symm_probe.zig",
            .script = "bench/tools/run_symm_report.py",
            .csv = "symm_report.csv",
            .step = "bench-symm-report",
            .operation = "SYMM/HEMM",
        },
        .{
            .probe = "triangular-matrix-probe",
            .source = "bench/blas/triangular_matrix_probe.zig",
            .script = "bench/tools/run_triangular_matrix_report.py",
            .csv = "triangular_matrix_report.csv",
            .step = "bench-triangular-matrix-report",
            .operation = "TRMM/TRSM",
        },
        .{
            .probe = "rotg-latency-probe",
            .source = "bench/blas/rotg_latency_probe.zig",
            .script = "bench/tools/run_rotg_latency_report.py",
            .csv = "perf-report/rotg_latency_report.csv",
            .step = "bench-rotg-latency-report",
            .operation = "ROTG/ROTMG latency",
        },
    };
    for (reports) |report| {
        const install_probe = b.step(b.fmt("build-{s}", .{report.probe}), b.fmt("Build and install the {s} probe", .{report.operation}));
        const probe = addProbe(b, target, optimize, install_probe, report.probe, report.source);
        check.dependOn(install_probe);
        const run = runPython(b, python, report.script);
        run.addArg("--probe");
        run.addFileArg(probe.getEmittedBin());
        finishReport(b, run, shared, "--zynum", comparators, report.csv);
        b.step(report.step, b.fmt("Run the fresh-process {s} comparator report", .{report.operation})).dependOn(&run.step);
    }

    const smoke = runProbe(b, gemm, shared);
    smoke.stdio = .inherit;
    smoke.addArgs(&.{ "--check", "--reps", "2", "--shape", "smoke:9:7:5", "--trans", "NN", "--csv" });
    _ = smoke.addOutputFileArg("gemm-smoke.csv");
    b.step("test-bench-cpu", "Run small checked GEMM cases with the built Zynum BLAS library")
        .dependOn(&smoke.step);

    const tooling = b.addSystemCommand(&.{ python, "-B", "-m", "unittest", "discover", "-s" });
    tooling.setEnvironmentVariable("PYTHONDONTWRITEBYTECODE", "1");
    tooling.addDirectoryArg(b.path("test/bench"));
    tooling.addArgs(&.{ "-p", "test_*.py" });
    const tooling_step = b.step("test-bench-tools", "Run the CPU BLAS benchmark Python tooling tests");
    tooling_step.dependOn(&tooling.step);
    return tooling_step;
}

fn addProbe(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.lang.Optimize,
    install_step: *std.Build.Step,
    name: []const u8,
    source: []const u8,
) *std.Build.Step.Compile {
    const probe = b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(source),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    install_step.dependOn(&b.addInstallArtifact(probe, .{}).step);
    return probe;
}

fn runProbe(b: *std.Build, probe: *std.Build.Step.Compile, shared: *std.Build.Step.Compile) *std.Build.Step.Run {
    const run = b.addRunArtifact(probe);
    run.addArg("--zynum-blas");
    run.addFileArg(shared.getEmittedBin());
    return run;
}

fn runPython(b: *std.Build, python: []const u8, script: []const u8) *std.Build.Step.Run {
    const run = b.addSystemCommand(&.{ python, "-B" });
    run.setEnvironmentVariable("PYTHONDONTWRITEBYTECODE", "1");
    run.addFileArg(b.path(script));
    return run;
}

fn finishReport(
    b: *std.Build,
    run: *std.Build.Step.Run,
    shared: *std.Build.Step.Compile,
    library_flag: []const u8,
    comparators: bench_options.Libraries,
    csv: []const u8,
) void {
    run.addArg(library_flag);
    run.addFileArg(shared.getEmittedBin());
    comparators.addTo(run, .python);
    bench_options.addReportPath(b.graph, run, csv);
    run.addArg("--skip-missing");
    run.addPassthruArgs();
}

pub fn addPublic(b: *std.Build, module: *std.Build.Module, target: std.Build.ResolvedTarget, optimize: std.lang.Optimize) void {
    const probes = [_]struct { step: []const u8, name: []const u8, source: []const u8, description: []const u8 }{
        .{ .step = "bench-sequence", .name = "zynum-numerical-sequence", .source = "bench/sequence.zig", .description = "Run the public numerical-sequence benchmark" },
        .{ .step = "bench-real-panels", .name = "zynum-real-panels", .source = "bench/real_panels.zig", .description = "Run the checked public real-panel benchmark" },
    };
    for (probes) |probe| {
        const benchmark = b.addExecutable(.{
            .name = probe.name,
            .root_module = b.createModule(.{
                .root_source_file = b.path(probe.source),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "zynum", .module = module }},
            }),
        });
        const run_benchmark = b.addRunArtifact(benchmark);
        run_benchmark.addPassthruArgs();
        b.step(probe.step, probe.description).dependOn(&run_benchmark.step);
    }
}
