# Measuring Zynum

Choose a workload and check the numerical result before timing. Keep
precision, inputs, build settings, thread policy and data placement fixed
during comparisons. Retain raw samples with their metadata.
[Benchmark methodology](benchmarking.md) · [Kernel tuning process](tuning.md)

| Workload | Where to start |
| --- | --- |
| CPU BLAS and structured matrix kernels | [Checked report commands](#blas-reports) |
| CPU factorizations, solves and sparse products | [Worker harness](../../bench/modules/README.md) |
| Composed Zig operations | [Numerical sequence](#numerical-sequence) |
| Installed CPU SDK accuracy | [C reference workloads](#cpu-reference-workloads) |
| Installed CPU SDK performance | [CPU peer comparisons](#cpu-peer-comparisons) |
| GPU kernels and device-to-device execution | [GPU measurements](gpu.md) |
| Historical Level 1, Level 2 and GEMM | [Apple M5 archive](apple-m5.md) |

## BLAS reports

Use the default compatibility profile. Benchmark programs are outside the
ordinary library installation. Run checked smoke cases with Zig 0.17.1. Report
controllers use Python 3.11 or newer.

```sh
zig build bench-cpu-check test-bench-cpu --release=fast
zig build test-bench-modules -Dcompatibility=false --release=fast
zig build test-bench-tools -Dbench-python=python3
```

Start with a short fresh-process GEMM run without comparators.

```sh
zig build bench-gemm-sweep-isolated --release=fast \
  -Dbench-openblas=none -Dbench-accelerate=none -- \
  --shape smoke:9:7:5 --kind dgemm --trans NN --check --reps 2 \
  --process-repeats 2 --process-schedule interleaved
```

Supply an absolute shared-library path to enable a comparator.
`-Dbench-mkl` and `-Dbench-aocl-blis` select additional peers. Extend the
shape plan to cover adjacent boundaries and record which routes ran.
Use the corresponding report steps and [family checkers](benchmarking.md#blas-report-tools).

| Family | Build step |
| --- | --- |
| Vector and matrix-vector | `bench-level1-report`, `bench-level2-report` |
| Structured matrix products and solves | `bench-rank-k-report`, `bench-symm-report`, `bench-triangular-matrix-report` |
| Scalar rotations | `bench-rotg-latency-report` |

## Numerical sequence

Run from the standalone root. This example measures one shape and can also
check the sequence without timing.

```sh
zig build bench-sequence -Doptimize=ReleaseFast -- --edge 56 --samples 1
```

The default edges are 11 and 17. Select 11, 17, 32, 56 or 72 with `--edge`.
Use `--verify-only` instead of `--samples` for one accuracy run with zero
timing fields. The default uses one warm-up and three measurements per case.
Choose `-Dcpu=baseline -Ddispatch=specialized` to measure a fixed baseline.

The CSV covers the complete sequence and the individual stages. It follows
a periodic Poisson solve, stencil, block projections, real generalized
eigensolve, basis update and Chebyshev series. Independent checks cover all
three grid axes, both block projections, eigenpairs, orthogonality and spectral
output. Projection time includes copying and mirroring the small matrices.
Setup and reference evaluation are outside the intervals. The CSV also
records caller workspace, provider use and solver work.
[Sequence source](../../bench/sequence.zig)

## CPU reference workloads

The installed C11 suite checks independent GEMM, generalized eigensolve,
periodic stencil and Poisson, and Chebyshev results. It checks applicable
padding and read-only storage, including 96 F64 stencil cases across four
rounding modes. It records accuracy rather than elapsed time.
[Install the CPU SDK](../users/c-interfaces.md#cpu-sdk)

From the package root, use `prefix` for the relocated SDK and `build_root`
for an external executable directory. Preserve the floating-point flags for
the independent reference.

```sh
reference=bindings/cpu/reference
build_reference() {
  output=$1
  shift
  cc -std=c11 -O2 -fno-fast-math -ffp-contract=off -frounding-math -I"$prefix/include" \
    "$reference/main.c" "$reference/dense.c" "$reference/eigen.c" "$reference/grid_spectral.c" \
    "$prefix/lib/libzynum_cpu.a" "$@" -lm -ldl -pthread -o "$output"
}
build_reference "$build_root/cpu-reference"
"$build_root/cpu-reference"
```

For the GNU/Linux OpenBLAS preflight, use an LP64 build that supplies both
CBLAS and LAPACKE. Each implementation is scored against the same reference.
The eigensolver copies inputs for destructive LAPACKE calls and compares
clustered eigenspaces independently of individual vector phases.

```sh
build_reference "$build_root/cpu-reference-openblas" -DZYNUM_REFERENCE_OPENBLAS \
  -isystem "$OPENBLAS_PREFIX/include" "$OPENBLAS_PREFIX/lib/libopenblas.so" \
  "-Wl,-rpath,$OPENBLAS_PREFIX/lib"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$build_root/cpu-reference-openblas"
```

On native Windows GNU, use the same validation sources with the SDK's static
library. Point `$prefix` to the relocated SDK and `$work` to an external
directory.

```powershell
$reference = 'bindings/cpu/reference'
$inputs = @('main.c', 'dense.c', 'eigen.c', 'grid_spectral.c') | ForEach-Object {
    Join-Path $reference $_
}
$exe = Join-Path $work 'cpu-reference.exe'
zig cc -target x86_64-windows-gnu -std=c11 -O2 -fno-fast-math -ffp-contract=off -frounding-math `
  -I (Join-Path $prefix 'include') @inputs (Join-Path $prefix 'lib/static/zynum_cpu.lib') -o $exe
& $exe
```

## CPU peer comparisons

The optional peer harness uses the installed shared CPU SDK on GNU/Linux.
Dense groups need LP64 OpenBLAS with CBLAS and LAPACKE. Spectral groups use
its CBLAS functions. The Poisson groups need double-precision FFTW.
The ordinary SDK build has no comparator dependency.
[Peer harness](../../bindings/cpu/peer-consumer/CMakeLists.txt)

| Group | Comparison boundary |
| --- | --- |
| `gemm:12` | Unit alpha, zero beta and the same call counts |
| `eigen:12` | Preallocated LAPACKE workspace, with input copies and scoring outside timing |
| `poisson:7` | Iterative solve against the same discrete operator solved with FFTW, including the FFTW RHS copy |
| `fourier:6` | Reused Fourier plans and projected source. FFTW uses `FFTW_MEASURE`. Timings exclude planning and include Zynum's residual check. |
| `spectral:14`, `spectral-native:14` | Same panel, coefficients and operator with independently checked results. Timing includes callback and recurrence. Keep the two precisions separate. |

Set `OPENBLAS_PREFIX` and `FFTW_PREFIX` to the installations. Use
`OPENBLAS_LIBRARY` and `FFTW_LIBRARY` for the shared libraries selected by
CMake. Select only the groups needed for a focused comparison.

```sh
peer_source=bindings/cpu/peer-consumer
peer_build="$build_root/peer-consumer"
cc_path=$(command -v cc)
cmake -S "$peer_source" -B "$peer_build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$cc_path" -DCMAKE_PREFIX_PATH="$prefix" \
  '-DZYNUM_PEER_GROUPS=dense;poisson;fourier;spectral;spectral-native' \
  -DZYNUM_PEER_OPENBLAS_ROOT="$OPENBLAS_PREFIX" -DZYNUM_PEER_FFTW_ROOT="$FFTW_PREFIX"
cmake --build "$peer_build"

cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
compare() {
  worker=$1 backend=$2 library=$3
  shift 3
  python3 -B "$peer_source/compare.py" --verify-only --cpu "$cpu" \
    --worker "$peer_build/zynum-$worker-peer" --sdk-library "$prefix/lib/libzynum_cpu.so" \
    --peer-backend "$backend" --peer-library "$library" --compiler "$cc_path" \
    --source-manifest SOURCE-SHA256SUMS --build-input "$peer_build/CMakeCache.txt" \
    --output "$build_root/$worker-preflight" "$@"
}
compare dense openblas "$OPENBLAS_LIBRARY" --group gemm:12 --group eigen:12
compare poisson fftw "$FFTW_LIBRARY" --group poisson:7
compare fourier fftw "$FFTW_LIBRARY" --group fourier:6
compare spectral openblas "$OPENBLAS_LIBRARY" --group spectral:14
compare spectral-native openblas "$OPENBLAS_LIBRARY" --group spectral-native:14
```

Verification uses zero timing samples. For timings, replace `--verify-only`
with `--measure --quiet-check /path/to/quiet_check.py` and use a fresh output
directory. The checker exits successfully and emits `{"quiet":true}` only
when idle capacity is sufficient. It runs before and after each pair. The
runner pins fresh processes to the chosen CPU, caps OpenBLAS at one thread,
and alternates backend order. Retain per-pair gate records, elapsed time
and call counts, workspace, median, p95 and matched ratios.

For complete-scope per-case parity add `--require-parity` to the measurement
and omit `--case`. Both median and p95 must match or beat the selected peer
in every registered case. Failure keeps paired samples and
`aggregate/{parity.csv,receipt.json}`, reports `parity-failed` and exits 3.
Use an SDK archive with the corresponding source manifest to record
`sdk_source_binding=package-manifest`. An unpackaged installation retains
the SDK library hash with an unverified source binding. Each comparison
records the actual libraries resolved by the loader.
