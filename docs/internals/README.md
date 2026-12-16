# Implementation guide

Use the [architecture map](../architecture.md) to choose the owner of a change.

| Change | Start here | Check |
| --- | --- | --- |
| Public Zig method | [Facades](../../src/facades) and [shared core](../../src/zynum.zig) | [Common domains](../../test/explicit.zig) in both profiles and [compatibility surface](../../test/api) with compatibility enabled |
| BLAS arithmetic or dispatch | [CPU kernel contracts](cpu/README.md) | [Kernel checks](../../build/tests.zig) and [dispatch checks](../../build/dispatch.zig) |
| Context lifetime or nested work | [Execution](cpu/threading.md) and [scheduling](cpu/scheduling.md) | [Worker controls](../../test/execution) |
| Operator composition | [Public callbacks and transactional output](../../src/patterns/root.zig) and [internal callbacks that allow partial writes](../../src/patterns/operator.zig) | [Composed operations](../../test/patterns) |
| Device algorithm | [GPU kernels](gpu-kernels.md) and [launch plans](../../src/gpu/plan) | [Image and device tests](../../test/gpu) |
| Installed interfaces | [BLAS ABI](../users/fortran.md) or [CPU SDK](../../bindings/cpu) | [ABI checks](../../test/abi) and [installed consumers](../../bindings/cpu/cmake-consumer) |

## Build ownership

[build.zig](../../build.zig) constructs the module graph and chooses the profile.
[Modules](../../build/modules.zig) bind common imports. [CPU tiers](../../build/tiers.zig)
compile separate ISA objects. [Compatibility](../../build/compatibility.zig)
installs the BLAS libraries and headers. [GPU steps](../../build/gpu.zig)
build the device image only when requested.

[Benchmark steps](../../build/benchmarks.zig) share [library selection and
report paths](../../build/bench_options.zig). The LAPACK and sparse
[worker definitions](../../bench/modules/workers.zig) travel with the
comparison suite so its build manifest covers the workers and their inputs.

Edit the declarations or generator inputs for derived files. The
[contributor guide](../contributors/README.md) lists the regeneration
commands. Preserve the numerical contract before [tuning](../performance/tuning.md).
