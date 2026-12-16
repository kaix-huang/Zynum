# Using Zynum from Zig

Build with Zig 0.17.1. The default profile supplies the domain APIs and the
typed BLAS, LAPACK and sparse facades. Use `-Dcompatibility=false` to expose only
the domain APIs, with the same caller-selected resources. The default profile
also offers `zynum-blas`, `zynum-lapack` and `zynum-sparse` as dependency modules.

## Add a dependency

Set the path from your application's `build.zig.zon` to the extracted package.
For a distributed archive, use its URL and the package hash returned by
`zig fetch`. Pin a reviewed revision.

```zig
.dependencies = .{
    .zynum = .{ .path = "../zynum" },
},
```

Import the module in your application's `build.zig`.

```zig
const dep = b.dependency("zynum", .{
    .target = target,
    .optimize = optimize,
    .dispatch = "dynamic",
    .compatibility = false,
});
exe.root_module.addImport("zynum", dep.module("zynum"));
```

The standalone application includes both dependency and build files.
[Standalone Zig application](../../examples/zig/README.md)

Run several numerical operations in one context.
[Operator example](../../examples/operator_patterns.zig)

```sh
zig build example-patterns -Dcompatibility=false --release=fast
```

## Supply execution resources

Initialize `zynum.execution.SerialResources.init(allocator, byte_budget)`
and call `initContext()` on the resource owner. A call borrows its operands,
workspace and report until return. Keep the report disjoint from the data
and scratch. Check each workspace query for its units and alignment.

To close, stop submissions and call `context.requestClose()`. Save any
diagnostics before `context.tryProgressClose(&report)` resets the report.
Retry after active calls or outstanding resources drain. Keep the context
and owner at stable addresses until the result is `.closed`.
[Serial example](../../examples/zig/matrix_multiply.zig)

`ConcurrentResources.init` also takes a caller-owned `std.Io` and a total task
limit from 1 through 64, including the calling thread. Keep the scheduler
alive until all borrowing contexts close. It must support concurrent groups,
futexes and cancellation protection. Calls wait for all submitted tasks.
`error.ProviderRejected` means the scheduler refused the batch before a task
ran. `error.ProviderBusy` indicates an overlapping submission to the same
resource owner. Each task uses its worker's floating-point controls and
leaves exception flags on that thread. Use consistent controls across workers
when the result depends on them. [Execution architecture](../architecture.md)

## Choose a CPU build

- Use `.dispatch = "dynamic"` with a resolved target to retain runtime ISA
  selection. Zig forwards the target CPU to dependencies, and automatic mode
  treats a supplied CPU as a request for specialization.
- Use `-Dcpu=native -Ddispatch=specialized` for an artifact restricted to the
  selected CPU features. A specialized build without a CPU uses the baseline.
- Dynamic builds use a baseline host plus selected ISA kernels. Dispatch
  coverage varies by operation. Native FFTs are compiled for the chosen target.
- Set `ZYNUM_MAX_ISA=baseline` before the first dynamic call to cap ISA selection.
  For shared BLAS compatibility workers, set `ZYNUM_MAXIMUM_THREADS` before the
  first call, or set a build ceiling with `-Dthread-limit=N`. Use one thread
  when an outer scheduler owns parallelism. In the default Zig profile,
  `zynum.blas.runtime.setMaxThreads(n)` overrides the environment limit within
  available capacity and `0` restores the default or environment. Environment
  settings are cached, so use a fresh process to change them in comparisons.

See the [compatibility linker guide](c-interfaces.md#cblas-and-fortran-blas) for
shared library teardown, and the [GPU guide](gpu.md) for device sessions.
