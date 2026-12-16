# Benchmark the GPU API

Use Zig 0.17.1 and a supported Linux GPU setup. Start with a verification
run. Each case checks a deterministic result before recording timings and
checks the result again after timing.

```sh
zig build bench-gpu -Doptimize=ReleaseFast -- --profile smoke --verify-only
zig build bench-gpu -Doptimize=ReleaseFast -- --profile standard > gpu.csv
zig build bench-gpu -Doptimize=ReleaseFast -- \
  --profile large --operation gemm --precision f64 --fp64-mma > gemm-f64.csv
zig build bench-gpu -Doptimize=ReleaseFast -- \
  --profile smoke --operation cholesky --verify-only
zig build bench-gpu -Doptimize=ReleaseFast -- \
  --profile standard --operation eigen > eigen.csv
```

The benchmark uses the public `zynum-gpu` API and the matching
`zynum-gpu-ptx` image from the same build. It requires a real GPU to
verify or measure operations. To build the executable without opening a
driver or requiring a device, run:

```sh
zig build gpu-bench-check -Doptimize=ReleaseFast
zig build gpu-bench-check -Dtarget=x86_64-linux-gnu.2.28 -Doptimize=ReleaseFast
```

This step installs `bin/zynum-gpu-bench` under the configured prefix.
The CPU library and its default build can be used independently.

## Workloads

| Operation | Measured work | Verification |
|---|---|---|
| Ordered F32 and F64 GEMM | Two floating-point operations per multiply-accumulate, `2*m*n*k` per invocation | Every output against an analytic rank-two input product, including untouched leading-dimension padding |
| Opt-in F64 MMA GEMM | Same arithmetic work and shapes, in separate rows with its own accumulation mode | Same oracle as ordered GEMM |
| Explicit F64 `gemm-tn`, `gemm-nt` and `gemm-nt-split` | `2*m*n*k` for either reduction order | Same oracle for the stored operand layouts |
| Complex FFT | Batched unnormalized forward transforms | Every bin against the analytic spectrum of two dense tones and two impulses, including stride padding |
| CSR SpMV and SpMM | `2*nnz*rhs` floating-point operations per invocation | Direct binary64 CSR products with deterministic irregular rows and padded dense operands |
| Periodic Poisson | Grid points solved per invocation | Manufactured quarter-wave eigenmodes with anisotropic spacing and a constant right-hand-side component |
| Chebyshev | Vector elements evaluated per invocation | Degree-eight polynomial against the trigonometric definition of the Chebyshev basis |
| Batched lower Cholesky | Matrices factored per invocation | Positive factor diagonal, lower-triangle reconstruction, per-matrix status and untouched padding |
| Batched symmetric eigen | Eigensystems solved per invocation | Known sorted eigenvalues, full eigen residual and eigenvector orthogonality, per-matrix status and untouched padding |

The smoke profile uses small shapes for a first run. Standard uses a
512-square GEMM, a padded rectangular GEMM, batches of 129 and 1024 FFTs,
8192 CSR rows, a 32×32×16 Poisson grid and 65,536 polynomial elements.
Large includes 2048-square GEMM, 4096-transform batches, 65,536 sparse
rows, a 64³ Poisson grid and 1,048,576 polynomial elements.

Use `--operation cholesky` or `--operation eigen` for either
factorization on its own. Add `--factorizations` to the default
`--operation all` to include both. The original profiles and default
operations are unchanged. The factorization smoke profile checks
orders 1, 8, 17 and 32 with small, nonmultiple batches. Standard uses
orders 8, 16 and 32 with batches 257, 513 and 257. Large uses orders
8, 16 and 32 with batches of 4096. Both precisions are included unless
`--precision` selects one.

An untimed three-matrix diagnostic checks one success and two independent
failure statuses. It also checks rejection of unsupported order and
undersized status storage. Failed output must retain its canaries.
The factorization inputs are uploaded once. Neither operation mutates
its input, which the benchmark checks byte for byte after readback.
Cholesky reads only the lower triangle. The benchmark initializes the
ignored upper triangle to NaN and checks that the output upper triangle
stays unchanged. Input upload, status and output readback, diagnostics
and per-matrix numerical checks are outside the timing window.

Select transposed products by name. They run separately from `all` and
`gemm`. Use `--profile standard --operation gemm-nt` and change only
the operation to `gemm-nt-split` to compare a 16 × 16 × 32768 product.
The large profile uses 24 × 24 × 32768. The split timer includes both
kernels. See [matrix products](../users/gpu.md#matrix-products) for
storage and precision.

The default device memory cap is 256 MiB. Use `--memory-mib` to control
the byte limit of allocations made through the GPU API. CUDA context
resources and host verification buffers are separate from that cap.
A requested unsupported mode or an allocation error ends the run with
an error. Use `--help` for profile, operation, precision, repeat and
device options.

## Read the CSV

The header gives the fixed schema. Each `sample` row records the raw
wall-clock elapsed nanoseconds for one group of calls and nanoseconds
per call after dividing by `repeats`. Each `summary` reports the
nearest-rank p50 and p95 of those per-call measurements, with
`work_per_second` calculated from p50. `verified` rows have only the
workload and device fields populated.

The benchmark queues several calls in one stream and synchronizes once
per timing group. The clock includes host submission, GPU work and
synchronized completion. It excludes allocation, planning, input
upload, warmups, output readback and verification. Its values differ
from device-event timings and should be compared under the same
profile, precision, memory cap and repeat policy on the same device.
Check the process exit status before treating a CSV as a complete run.

`shape_0..2` are `m,n,k` for GEMM, length followed by zeros for FFT,
rows, columns and number of right-hand sides for CSR, axis lengths
for Poisson, element count followed by degree and zero for Chebyshev,
and order followed by zeros for Cholesky and eigen. `batch` is the
number of FFT transforms or matrices in an invocation and 1 for the
other operations. `nnz` is set for CSR cases.

GEMM records `lda,ldb,ldc` and the workspace length in f64 elements
(zero for a single launch). FFT records input stride, input distance,
output stride and output distance in complex elements. CSR uses `ldx,ldy,degree_parameter,0`.
Poisson and Chebyshev use zero for these parameters. Cholesky and eigen
use input leading dimension, output leading dimension, input matrix
distance and output matrix distance in elements. The eigenvalue distance
equals the order for packed cases and order plus three for padded cases.
`work_unit=flop` is algorithmic work rather than a hardware counter.
Use the `transform`, `point`, `element` and `matrix` units as named.
The factorization rows report matrices per second because eigensolver
work can vary with convergence.
