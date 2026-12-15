# CPU kernel tuning

Classify the operation, scalar type, layout, instruction capability and
resource regime before adding a dispatch rule. Use exact shape predicates
for a documented boundary such as tile alignment, an odd tail or a workspace
limit. Keep unsupported shapes in a tested fallback.

## Optimize the leaf first

1. Establish a correctness and performance baseline. Verify scalar no-ops,
   alpha/beta behavior, overlap, finite or IEEE semantics, and output padding.
2. Complete the kernel family. Include remainders, alignment, edge stores,
   portable fallback and preservation of architectural state.
3. Measure neighboring sizes to determine the feasible range. Track register
   pressure, cache residency, workspace and setup costs, including mode
   transitions for stateful instructions.
4. Select the single-thread route that fits each measured regime.
5. Tune concurrency after the leaf is stable. Account for worker launch,
   repeated packing, output merge, per-task resources and wait costs.
6. Validate across the affected family, with independently checked output,
   representative controls and matched fresh-process comparators when
   making a peer claim.

When fixing a lower-level bottleneck, rerun higher-level cases that reuse it.
A scheduling change can hide cost from a weak leaf by doing more packing or
using more workers. Keep the measured leaf and composition results together.
[Benchmark methodology](benchmarking.md)

## Find the limiting cost

Confirm the selected route before interpreting a timing difference. Use
disassembly, instruction latency, hardware counters, sampling or phase
timing to distinguish a computation limit from memory traffic, cache
conflicts or thread scheduling. Record which measured quantity supports the
explanation. Separate state setup and cleanup from the kernel body, especially
for SM/ZA, AMX and nonvolatile SIMD state. When a correctness fix changes the
measured path, repeat the affected performance comparison.

| Family | Inspect before changing dispatch |
| --- | --- |
| Level 1 | Compare contiguous copy and scalar shortcuts against generic strides. Test negative strides, complex interleaving, accumulator merge cost, vector tails, and thread handoff at large working sets. Reuse real vector kernels for complex data with real coefficients only where the arithmetic and storage permit it. |
| Level 2 | Compare GEMV leaf, column updates and transpose dots. For rank updates, choose tasks with clear write ownership. For symmetric and Hermitian operations, check triangle and diagonal semantics, prefix traffic, per-task deltas and merge cost. Avoid repeated column passes. |
| Level 3 | Separate vector edges and store-only paths. Classify low and high contraction lengths, narrow panels, rectangles and tile remainders. Measure packing reuse, cache blocking and the workspace budget before changing row/column/panel splits. |
| Complex GEMM | Compare compact complex kernels against real decomposition and vector edges. Count packing, plane spacing, conjugation, scalar scaling and repeated real planner calls. |

[Level 1](../internals/cpu/level1.md) · [Level 2](../internals/cpu/level2.md) · [GEMM](../internals/cpu/gemm.md) · [AArch64](../internals/cpu/aarch64.md) · [x86-64](../internals/cpu/x86_64.md) · [Scheduling](../internals/cpu/scheduling.md) · [Threading](../internals/cpu/threading.md)

## Qualify a default rule

Keep one record per changed rule. Include its stable kernel ID, lifecycle,
arithmetic and capability predicate, resource and task topology, tested
boundaries, artifact identity, selected-path and correctness checks, runtime
and comparator policy, samples and dispersion, mechanism and rollback
condition. Scope the predicate to a subset of the supported evidence. Host
names and private environment details belong in evidence outside the rule.

| Lifecycle | Required evidence |
| --- | --- |
| Experimental | Executable candidate and total fallback. Exact-tier build and forced-path correctness, followed by native focused probes. |
| Production | Same-source and same-ISA candidate/control data, immediate boundary controls, and a representative family sweep. Use isolated peer results for peer claims. Preserve state, correctness and off-route thresholds. |
| Rejected | Repeatable failure or slowdown, its mechanism, and the condition that warrants rechecking. Preserve the record. |

Keep cross-build, emulation and native evidence separate. Project-wide
performance conclusions require representative AArch64 and x86-64 hosts.
SVE/SME and AVX-512 claims require exact-tier native evidence and relevant
state tests. Report other tiers as unmeasured when only build coverage exists.

Narrow the rule or retain the experimental path when the effect disappears
in repeated runs, an untested regime shares its predicate, a baseline
regresses outside the gate, or the mechanism is uncertain. Remove a legacy
body or alias after callers, forced tests, documentation, benchmark tools
and generated coverage release it.
[Contributor checks and release instructions](../contributors/README.md)
