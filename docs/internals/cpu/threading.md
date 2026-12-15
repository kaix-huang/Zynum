# CPU threading and resource ownership

[CPU execution](../../../src/numerics/execution) owns admission, task submission,
scratch and worker lifetime. Arithmetic kernels receive planned work. The
[BLAS thread adapter](../../../src/blas/core/execution/thread_pool.zig) forwards
compatibility calls to the shared execution owner.

| Path | Ownership | Submission rule |
| --- | --- | --- |
| Compatibility BLAS | One default execution owner for Levels 1–3. Optional helpers use `std.Io.Threaded`. | The ordinary group path runs missing helper indices on the caller, then joins submitted helpers. The bounded low-latency path can reuse persistent helpers and fall back to group submission. |
| Explicit serial | Caller-held context, allocator and `SerialResources`. | One task runs directly within admitted bounds. |
| Explicit concurrent | Caller-held context, `ConcurrentResources` and supplied `std.Io`. | Admit the full helper group before starting writes. Partial admission wakes and joins admitted helpers without running the batch. |

The compatibility executor includes the caller in the concurrency limit. Its
[policy](../../../src/numerics/execution/policy.zig) applies usable CPU capacity and
the configured caps. `ZYNUM_MAXIMUM_THREADS` limits the compatibility default.
Report an uncapped default comparison separately from capped diagnostics. Worker
strategy is internal. The explicit provider's limit includes the caller, and contexts
borrowing that provider share its scratch budget and single live batch.

## Plan work before submitting it

- Keep operation resources, task storage and the provider alive until every task has
  finished. Bound scratch and stack use and reserve fallible storage before output writes.
- Assign disjoint outputs or private partials with an explicit merge. Dependency-ordered
  steps stay ordered even when independent work inside a step runs concurrently.
- Run sufficiently small work directly. For coarse work, measure task construction,
  submission, waiting and merge alongside the arithmetic. Shared claim queues are useful
  only when their measured load balance repays contention.
- Persistent paths need fixed, bounded work ownership, complete fallback on refusal and
  teardown that joins helpers. Include initialization, wake-up and cleanup in diagnostics.
- Preserve the operation's floating-point controls across helper reuse and restore each
  helper's environment after work when the numerical contract requires it.

Follow the [BLAS cleanup contract](../../users/fortran.md#shared-library-lifetime).
Use fresh processes to isolate timing from retained helpers and warm scratch.
Check default, one-thread and low-thread execution, and exercise partition
boundaries and refusal before changing a route.

See [scheduling](scheduling.md) for placement and per-task evidence,
[benchmarking](../../performance/benchmarking.md) for fresh-process comparisons and
the [ABI guide](../../users/fortran.md) for foreign callers.
