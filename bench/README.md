# Benchmarks

| Question | Workload | How to run it |
| --- | --- | --- |
| How fast is an individual BLAS operation? | [BLAS probes](blas) | [Sweeps and reports](../docs/performance/benchmarking.md) |
| What does a sequence of public Zig calls cost? | [Numerical sequence](sequence.zig) | [Sequence timing](../docs/performance/README.md#numerical-sequence) |
| What does an explicit real-panel call cost? | [Real panels](real_panels.zig) | [Panel timing](#real-panels) |
| How do LAPACK and sparse operations compare on the same inputs? | [Module workers](modules) | [Interleaved comparisons](modules/README.md) |
| What does a verified GPU operation cost? | [GPU worker](gpu/main.zig) | [Timing boundaries and CSV fields](../docs/performance/gpu.md) |

[Tools](tools) run probes, record the environment and render reports.
Their [tests](../test/bench) use fixtures. Keep raw measurement files
outside the checkout. Published results include their input set and scope.
See [measurement methods](../docs/performance/README.md).

## Real panels

Run from the standalone root with Zig 0.17.1.

```sh
zig build bench-real-panels -Doptimize=ReleaseFast -- --shape 32:32:32 --width 33 --samples 21
zig build bench-real-panels -Doptimize=ReleaseFast -- --edge 24 --action stencil --order 5 --threads 2 --verify-only
```

The default runs gather, accumulate and stencil on a 16³ grid at widths
24, 33 and 35. Select one operation with `--action`, one width with
`--width`, and either a cubic `--edge` or an explicit `--shape X:Y:Z`.
Indexed actions accept `--terms` (default 12) and `--locality nearby|scattered`.
Stencil accepts `--order` from 1 to 9 (default 5).
Use `--arithmetic separate|fused|fused_neighbors`. The default is fused
and fused-neighbors applies only to stencil. The serial resource owner is
the default. `--threads N` requests concurrent resources for N greater than 1.

Use `--shared-rows N` with `--action gather`, `--action accumulate` or
`--action prepared-accumulate` to reuse an index list across adjacent rows.
Choose N from 2 up to the grid size. Gather shares the list by address.
Both accumulate actions start with the same repeated indices in CSR order.
Each row has its own weights. A task boundary may split a group, and the
last group can be shorter. The CSV `locality` field records the group size,
for example `nearby-shared-6`.

```sh
zig build bench-real-panels -Doptimize=ReleaseFast -- --edge 32 --width 33 --action gather --shared-rows 6 --verify-only
zig build bench-real-panels -Doptimize=ReleaseFast -- --edge 32 --width 33 --action accumulate --shared-rows 8 --samples 21
```

The benchmark prints raw samples and median and nearest-rank P95 rows in CSV
on stdout. Each timed sample measures a complete checked public call including
provider admission. Fixture setup, output initialization and the bitwise
reference checks are outside timing. The first and final outputs are checked
against an ordered scalar reference. `--verify-only` runs the same correctness
guard with zero timing fields. Throughput counts indexed terms or stencil
neighbor updates per second across all RHS lanes. Stencil diagonal and
correction work remain in elapsed time. The callback count records the task
partition actually reported by the provider.

```sh
zig build bench-real-panels -Doptimize=ReleaseFast -- --edge 32 --width 33 --action prepared-accumulate --shared-rows 8 --samples 21
```

Select `--action prepared-accumulate` to prepare one CSR snapshot per width
and reuse its provider lease for the warmup and measured calls. The `prepare`
row measures validation, acquisition and packing in `prepareRows`. Sample
rows time `accumulatePrepared`. The lease is released outside timing.
`--verify-only` omits the `prepare` row and still reports lease size. The
additional `retained_bytes` column gives the snapshot lease size, including
its metadata and padding. The CSR fixture and transient task storage are
outside that count. The same fixture and scalar bitwise reference are used
for both accumulate actions.
