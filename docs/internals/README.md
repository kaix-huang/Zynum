# Implementation guide

[Architecture](../architecture.md) defines ownership. [Scientific coverage](../scientific.md)
lists the supported operations. Use the table to find the smallest relevant change.

| Task | Source owner | Further reading |
| --- | --- | --- |
| Expose a public Zig operation | [Facades](../../src/facades) and [Core](../../src/zynum.zig) | [Public API tests](../../test/api) |
| Change BLAS argument checks or storage | [Views](../../src/blas/api/views.zig), [overlap checks](../../src/blas/api/aliasing.zig) | [C and Fortran](../users/fortran.md) |
| Tune a CPU operation | [Kernels](../../src/blas/kernels) | [Kernel contracts and operation guides](cpu/README.md) |
| Work on an ISA implementation | [Architecture kernels](../../src/blas/kernels/arch) | [AArch64](cpu/aarch64.md), [x86-64](cpu/x86_64.md) |
| Change concurrency or scratch use | [Execution](../../src/numerics/execution) | [Thread lifecycle](cpu/threading.md), [placement](cpu/scheduling.md) |
| Change the versioned CPU C API | [CPU bindings](../../bindings/cpu) and [entry point](../../src/cpu.zig) | [CPU SDK](../standalone.md#cpu-c-interface) |
| Integrate host resources | [Heteris adapter](../../integrations/heteris) | [Provider contract](../native_runtime_provider.md) |
| Change an ABI profile | [Interop](../../src/interop) and [generation](../../tools/generate_interfaces.py) | [Contracts](../interop/contracts.md) |
| Change a GPU launch | [Shared plans](../../src/gpu/plan), [signatures](../../src/gpu/signature.zig), [kernels](../../src/gpu/kernels) | [Device consumer](../../test/gpu/device.zig) |

The production [symmetric](../../src/blas/core/matrix_matrix/symmetric.zig)
and [triangular](../../src/blas/core/matrix_matrix/triangular.zig) planners
select the active Level 3 routes. The dense symmetric and right-side
parallel candidates have separate white-box tests.

## Facade pattern

The explicit Zig surface defines the operation. The compatibility surface
forwards that declaration and can add historical aliases. Prefer an alias
when the contract is identical. Put translation at the interface boundary
when a caller requires a different layout, error convention or scalar width.

Use the existing named imports. The [production source facade](../../interfaces/production/public/zig/scientific_sources.zig)
exposes the required internal numerical operations to the configured adapter.
Do not create another core, context or executor simply to gain access to one
routine. Keep generated sources tied to the declarations that produce them.

## Execution ownership

Keep an admitted task alive for its whole synchronous call. If validation
or resource acquisition fails, release acquired leases and preserve the
specified output state. Use the operation's captured allocator for release.
A compatibility call may already have entered the executor. Use the admitted
variant for work nested inside it. A host tool or isolated kernel object
may require a separate build target and options, but never an implicit
resource owner.

The [development guide](../development_and_usage.md) covers native
enumeration and build profiles. The [performance guide](../performance/README.md)
separates measurement evidence from correctness checks.
