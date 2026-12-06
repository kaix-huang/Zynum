# Zynum Documentation

Zynum is a Zig numerical library. The standalone package provides typed dense,
grid and spectral operations, caller-owned execution resources, and a versioned
CPU C interface. The development checkout also contains the BLAS compatibility
interfaces and numerical kernel development tools.

## Audience Guides

| Audience | Entry point | Scope |
| --- | --- | --- |
| Standalone package users | [Standalone guide](standalone.md) | Source staging, Zig profiles, C and C++ installation, and release verification. |
| Users | [`users/README.md`](users/README.md) | Build, install, API usage, C/Fortran calls, runtime controls, and examples. |
| Contributors | [`contributors/README.md`](contributors/README.md) | Development checks, ABI maintenance, and benchmark evidence. |
| Architecture | [`internals/README.md`](internals/README.md) | Facades, core/ABI/kernel ownership, and threading policy. |
| Performance work | [`performance/README.md`](performance/README.md) | Benchmark methodology and kernel tuning notes. |

## Reference Map

| Goal | Read |
| --- | --- |
| Understand the project | [`../README.md`](../README.md) |
| Review scientific capabilities and ownership | [`scientific.md`](scientific.md) |
| Select generated LAPACKE, Sparse and FFTW interfaces | [`interop/README.md`](interop/README.md) |
| Build and use Zynum | [`development_and_usage.md`](development_and_usage.md) |
| Call BLAS from C, C++, or Fortran | [`fortran_compatibility.md`](fortran_compatibility.md) |
| Run examples | [`../examples/README.md`](../examples/README.md) |
| Understand architecture and ownership | [`architecture.md`](architecture.md) |
| Prepare a release | [`open_source_release_checklist.md`](open_source_release_checklist.md) |
| See planned modules | [`roadmap.md`](roadmap.md) |

## Performance Notes

| Area | Read |
| --- | --- |
| Optimization process | [`common/performance_optimization_process.md`](common/performance_optimization_process.md) |
| Benchmark methodology | [`common/benchmarking.md`](common/benchmarking.md) |
| CPU affinity and heterogeneous scheduling | [`common/cpu_affinity_and_heterogeneous_scheduling.md`](common/cpu_affinity_and_heterogeneous_scheduling.md) |
| BLAS Level 1 | [`common/level1_optimization_notes.md`](common/level1_optimization_notes.md) |
| BLAS Level 2 | [`common/level2_optimization_notes.md`](common/level2_optimization_notes.md) |
| GEMM | [`common/gemm_optimization_notes.md`](common/gemm_optimization_notes.md) |
| Zig `std.Io` threading | [`common/zig_std_io_threading.md`](common/zig_std_io_threading.md) |
| AArch64 GEMM | [`aarch64/gemm_aarch64_optimization_notes.md`](aarch64/gemm_aarch64_optimization_notes.md) |
| x86_64 GEMM | [`x86_64/gemm_x86_64_optimization_notes.md`](x86_64/gemm_x86_64_optimization_notes.md) |

## Common Checks

Repository validation rejects inherited environment variables whose names start
with `GIT_`. Use the single canonical sequence in the
[Contributor Guide](contributors/README.md#required-checks); it includes Python
tool compilation, inventory gates, all baseline correctness modes, both
generators and their drift check, formatting, and the default build.

Inventory-dependent tests require the exact `-Dcpu=baseline` query; ordinary
`zig build` uses the target's baseline CPU with runtime-selected kernels.
See the [Zig 0.17 migration notes](development_and_usage.md#zig-017-migration)
for current build options and the
[platform evidence table](development_and_usage.md#test-inventory) for pending
native observations. For target applicability, compile-only steps, and the
distinction between native evidence and cross-compilation, see
[Architecture: Validation Boundaries](architecture.md#validation-boundaries).
The inventory checker is authoritative for pending native rows.

Use the [release checklist](open_source_release_checklist.md) for the stricter
publication gates and required license/package contents. Use
[Architecture: Improvement Priorities](architecture.md#improvement-priorities)
for completed configuration hardening and explicitly pending internal work.

## Documentation Rules

- Write public documentation in English.
- Focus user docs on observable behavior and stable commands.
- Focus contributor docs on repeatable workflows and validation gates.
- Keep implementation notes tied to durable ownership boundaries.
- Tie performance claims to correctness, focused probes, representative full
  sweeps, target details, thread policy, and fresh-process comparator evidence.
- Keep host-local instructions, private runbooks, raw benchmark data, profiler
  captures, and uncurated sampling or disassembly notes out of the public tree.

## Public Artifact Boundary

Track source, tests, examples, generated compatibility files, benchmark tools,
and documentation. Publish the current benchmark figures, curated CSVs, metadata,
and source manifest under `docs/assets/benchmarks/current/`, following the
[benchmarking guide](common/benchmarking.md). Use stable names organized by
purpose; keep experiment identifiers and historical run directories local.
Do not track build outputs,
caches, private raw reports, profiler captures, temporary probe binaries, or
host-specific setup notes. Keep durable local records outside the repository.

Zynum `0.0.1-beta` is suitable for public evaluation and integration, but it is
not a stable 1.0 contract. Zig API names, module layout, dispatch thresholds,
runtime policy, and benchmark output formats may still change during beta.
