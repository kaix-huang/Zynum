# CPU benchmark methodology

Start with the [measuring guide](README.md) for build and workload commands.
A result applies to the exact source, binaries, target and recorded
measurement conditions.

## Verify what ran

- Run correctness checks for the measured artifact and floating-point mode.
  Inspect every timed row. An unchecked row, incorrect result or incomplete
  repeat set is diagnostic evidence.
- Match shapes, initialization, precision, allocation, warm-up and timing
  boundaries. State whether the measured interval includes copies, plan
  creation, packing, reference checks or synchronization.
- Check that the intended kernel and executable tier ran. Use selected-path
  diagnostics, disassembly, sampling or traces. Native performance requires
  hardware for the claimed tier. Cross-build and emulated results establish
  different types of coverage.
- Test boundaries and off-route controls. Include square and rectangular
  sizes, low and high contraction lengths, tile multiples and remainders,
  transpose and adjoint cases, and real and complex types where applicable.
- Treat state leakage, wrong instructions, bad restoration, missing output
  work or numerical errors as correctness failures. Rerun affected timings
  after the correction.

Check ordinary and forced paths before promoting a default route. Match the
test profile and installed ABI to the artifact under test.
[Contributor checks](../contributors/README.md#required-checks) · [Tuning process](tuning.md)

## Runtime and isolation

For default Zynum gates, leave `ZYNUM_MAXIMUM_THREADS` unset and record its
runtime value. Label explicit thread caps as such. Record `ZYNUM_MAX_ISA`,
including when it is unset. In comparisons fix comparator thread caps and
dynamic-thread policy. Record the cpuset and memory limit for a scheduler
allocation.

| Controls | Library |
| --- | --- |
| `OPENBLAS_NUM_THREADS`, `OPENBLAS_DYNAMIC=0` | OpenBLAS |
| `VECLIB_MAXIMUM_THREADS` | Accelerate |
| `MKL_NUM_THREADS`, `MKL_DYNAMIC=FALSE` | MKL |
| `OMP_NUM_THREADS` | OpenMP runtimes |
| `BLIS_NUM_THREADS` | BLIS-family libraries |

| Process isolation | Use |
| --- | --- |
| One process and one library set | Harness smoke checks |
| One process containing multiple libraries | Diagnostic comparisons |
| One fresh process per library | Reportable comparisons |
| One fresh process per library, operation and shape | Dispatch boundaries, outliers and stateful paths |

Use a balanced `--process-schedule interleaved` for comparisons when run
order can affect results. A mixed process can retain worker, cache and
dispatch state. Record warm-up and thread initialization. For WSL or
huge-page experiments, distinguish the allocation request from observed
page backing. Treat cache-resident bandwidth separately from DRAM
bandwidth.

## Benchmark identity

Declare payload target, CPU and optimization when calling a controller
directly. Use `--build-target`, `--build-cpu` and `--build-optimize`.
Record the dispatch ceiling and runtime policy separately. For an exported
source snapshot, pass one immutable `--source-identity` consistently.

The public metadata projection, through
[`benchmark_metadata.py`](../../bench/tools/benchmark_metadata.py),
retains benchmark identity schema 2 and projection schema 1. Record the
following fields.

- source identity and clean, dirty or unknown state
- compiler, target, requested CPU, optimization and capability tier
- logical names and hashes for probes, libraries and generated coverage
- runtime limits, available CPU capacity and selected or forced stable IDs
- allowlisted logical command parameters, process order and repeat counts

Keep private paths, host-local command lines, Git status filenames, scheduler
logs and raw process arguments outside public metadata. Immutable report
controllers freeze probe, script, library and control artifact bytes and run
private copies. A platform image is valid when the controller explicitly
declares it. Duplicate semantic library labels, incomplete build declarations
or an inconsistent artifact list invalidate the report. Hashes identify
bytes. Record separate evidence for build options, loaded dependencies,
routing, correctness and native timing.

## Statistics and outliers

Predeclare the primary statistic. Use the median across fresh processes for
default gates. Retain all raw samples, min, median, max, dispersion and
sample count. Require finite positive timing, rate and ratio values.
Repeated records for the same logical row invalidate an aggregate.

Investigate large shifts between neighboring shapes, bimodal runs, shifts
when library order or thread caps change, and disagreement between focused and
broad sweeps. Collect mechanism evidence with profiling, disassembly, counter
traces or per-stage task timing. A difference removed by balanced execution
order is a harness effect. Keep the original measurements and label reruns.

Level 1 setup and guard snapshots are outside the timed region. Short windows
may still include first-call initialization. Use longer windows for final
comparisons. Level 1/2 charts use median process rates. GEMM calibrates
power-of-two batches to at least 100 microseconds, divides each duration by
its call count and preserves fractional nanoseconds. GEMM charts use operation
count divided by the median of the process-median times. Retain
`median_ns_samples` and `batch_calls_samples` when checking dispersion.
Remeasure older results that clamped zero timer ticks for single calls.

## BLAS report tools

Follow the [measuring guide](README.md) to launch the active controllers.
For direct invocation and exact options, consult the tool's `--help`.
The probes live under `bench/blas` and their Python tests under `test/bench`.

| Family | Controller | Coverage and verification |
| --- | --- | --- |
| Level 1 | [`run_level1_report.py`](../../bench/tools/run_level1_report.py) | Use explicit element lengths and copy byte sizes. Include unit, non-unit and applicable negative strides. [Checker](../../bench/tools/check_level1_report.py) |
| Level 2 | [`run_level2_report.py`](../../bench/tools/run_level2_report.py) | Include square and rectangular GEMV/GER. Check triangular modes, diagonal and increments for the applicable families. [Checker](../../bench/tools/check_level2_report.py) |
| GEMM | [`run_gemm_sweep_isolated.py`](../../bench/tools/run_gemm_sweep_isolated.py) | Specify `--shape name:m:n:k` around boundaries. Use `--check` and isolation by kind and shape where needed. [Checker](../../bench/tools/check_gemm_sweep.py) |
| SYRK/HERK/SYR2K/HER2K | [`run_rank_k_report.py`](../../bench/tools/run_rank_k_report.py) | Vary rank and order independently. [Checker](../../bench/tools/check_rank_k_report.py) |
| SYMM/HEMM | [`run_symm_report.py`](../../bench/tools/run_symm_report.py) | Cover both sides and triangles. [Checker](../../bench/tools/check_symm_report.py) |
| TRMM/TRSM | [`run_triangular_matrix_report.py`](../../bench/tools/run_triangular_matrix_report.py) | Include side, triangle, transpose and diagonal modes. [Checker](../../bench/tools/check_triangular_matrix_report.py) |
| ROTG/ROTMG | [`run_rotg_latency_report.py`](../../bench/tools/run_rotg_latency_report.py) | Use distinct scalar rotation corpora. [Checker](../../bench/tools/check_rotg_latency_report.py) |

A gate's default ratio threshold of 1.0 compares against the fastest
eligible peer. State a different threshold if the gate allows tolerance.
Keep comparator absence and failed correctness explicit. After family gates
pass, combine compatible CSV and metadata files as a separate final check.

For the example below, run the selected BLAS reports into a fresh
`--prefix zig-out/perf-report/full` with MKL and OpenBLAS enabled and
four process repeats. The renderer reads the CSVs in that directory and
its subdirectories. The two-repeat smoke run has a different scope.

```sh
python3 bench/tools/render_full_benchmark_report.py \
  --input-dir zig-out/perf-report/full \
  --output-dir zig-out/perf-report/full-report \
  --comparator MKL --comparator OpenBLAS --expected-process-repeats 4
```

Use `--stat median` with the Level 1, Level 2 and GEMM plotters for public
charts. Identify the metric, case scope, direction of improvement and library
order. Publish the measurements and reproduction profile alongside the figure.
[Example archive layout](../assets/benchmarks/current/)

## Native Windows and WSL

For native Windows diagnostics, build probes and the shared BLAS library
under the same reported settings. Run the build, controller and plotter
from the standalone package root.

```powershell
zig build bench-cpu-check -Doptimize=ReleaseFast
python bench/tools/run_windows_benchmark.py --output zig-out/windows-local --build-command "zig build bench-cpu-check -Doptimize=ReleaseFast"
python bench/tools/plot_windows_benchmark.py zig-out/windows-local
```

Use a fresh output directory. The controller measures Zynum alone, with
three fresh processes per case and automatic runtime selection. It retains
raw rows, transcripts, artifact hashes and completeness failures. Choose
smaller smoke cases using `--quick` or select families with
`--families level1,gemm`. The plotter uses `matplotlib`. Zynum's shutdown
hook releases runtime resources where applicable. Leave the DLL mapped until
process exit so detached worker epilogues can finish.

For comparator diagnostics, supply the LP64 DLL paths explicitly.

```powershell
python bench/tools/run_windows_comparison.py --output zig-out/windows-comparison --process-repeats 4 --library Zynum=C:\path\zynum_blas.dll --library MKL=C:\path\mkl_rt.3.dll --library OpenBLAS=C:\path\libopenblas.dll --library BLIS=C:\path\libblis.4.dll
python bench/tools/plot_windows_comparison.py zig-out/windows-comparison
```

The default comparison profile uses the 46 Level 1, 60 Level 2 and 168
NN GEMM cases of the archive. Four repeats balance four libraries across
execution positions. The controller sets comparator caps to 24 and disables
dynamic adjustment where applicable. Actual worker counts require separate
instrumentation. Use `--dependency-dir NAME=PATH` to supply additional
runtime directories for a child process. `--profile full` retains the wider
native suite as raw data. The comparison plotter renders the default profile
and uses `resvg-py` for optional PNG output.

For Linux and WSL, the same comparison controller accepts ELF probes and
comparator libraries. Build on the Linux filesystem and supply Linux
library paths. The runner configures child search directories through
`LD_LIBRARY_PATH`. These local diagnostic controllers are distinct from
the immutable publication gate on POSIX. Native correctness and dispatch
checks remain separate.

## Publish reports safely

Keep raw runs outside source control, except for deliberately curated public
artifacts. Publish the source, measurement date, platform, compiler,
comparator versions, exact settings and case-level data together.
Record platform-specific coverage and identify unmeasured targets.

The [publication helper](../../bench/tools/report_publication.py) validates
complete generations in an isolated workspace. Avoid sharing its effective
filesystem credentials with an untrusted process. On failure, follow
structured recovery and candidate paths. Human-readable errors and directory
scans are insufficient evidence for deleting an uncertain path. Concurrent
readers can see a mixed generation during multi-file replacement. Crash and
power-loss atomicity are outside its portable guarantee.
