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

### Heteris resource port

The Core borrows a private Zig resource port with a stable owner,
callbacks and a task limit. The Heteris adapter owns the retained provider
and translates its C ABI into this port. Integrated Zig consumers initialize
`IntegratedContext.initInPlace` at its final address and pass `context.core()`
to the mathematical operation. The C entry points query the complete
envelope size and alignment. Keep each initialized context at its original
address through close.

A scratch lease retains the adapter's release obligation. Successful release
precedes dropping the context resource pin. Unprovable release or quiescence
remains fail-stop. Synchronous submission rejection guarantees no callback
access. Close prevents new admissions while admitted operations retain their
leases. [Adapter source](../../interfaces/production/adapters/resources/heteris/provider.zig)

The narrow resource-port test uses explicit Zig fixtures and requires Zig
with no Heteris SDK. Set the cache and install locations outside the source
tree. Run separately with `debug`, `safe` and `fast`.

```sh
OUT=/absolute/path/to/external-build
export ZIG_LOCAL_CACHE_DIR="$OUT/cache" ZIG_GLOBAL_CACHE_DIR="$OUT/global"
zig build test-resource-port-core -Dresource-port-core-only=true \
  -Doptimize=debug --prefix "$OUT/install"
python3 -B tools/check_resource_boundary.py --self-test
```

The Python self-test checks literal imports and module edges. The Zig test
executes the resulting Core graph. See the [native spectral contract](native-spectral.md)
for guard, workspace and callback rules.
