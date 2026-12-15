# Benchmarks

| Question | Workload | How to run it |
| --- | --- | --- |
| How fast is an individual BLAS operation? | [BLAS probes](blas) | [Sweeps and reports](../docs/performance/benchmarking.md) |
| What does a sequence of public Zig calls cost? | [Numerical sequence](sequence.zig) | [Sequence timing](../docs/performance/README.md#numerical-sequence) |
| How do LAPACK and sparse operations compare on the same inputs? | [Module workers](modules) | [Interleaved comparisons](modules/README.md) |
| What does a verified GPU operation cost? | [GPU worker](gpu/main.zig) | [Timing boundaries and CSV fields](../docs/performance/gpu.md) |

[Tools](tools) run probes, record the environment and render reports.
Their [tests](../test/bench) use fixtures. Keep raw measurement files
outside the checkout. Published results include their input set and scope.
See [measurement methods](../docs/performance/README.md).
