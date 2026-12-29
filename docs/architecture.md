# Zynum architecture

Zynum owns numerical algorithms, their checked entry points and the
representation needed to perform a calculation. An application owns the
model. In an integrated build Heteris owns shared data and execution
resources. A Zynum operation borrows those resources through the configured
boundary. An independent CPU consumer needs only Zig and the system ABI.

See the [capability map](scientific.md) for implemented coverage and the
[standalone guide](standalone.md) for the public source package.

## One implementation, two distributions

| Directory | Responsibility |
| --- | --- |
| [src](../src) | Numerical implementation, checked interfaces and private adapters |
| [bindings/cpu](../bindings/cpu) | Standalone CPU SDK, install rules, export checks and C/C++ consumers |
| [interfaces/production](../interfaces/production) | Product-facing contracts, selected profiles and adapters |
| [integrations/heteris](../integrations/heteris) | Data and resource ABI integration |
| [distribution/standalone](../distribution/standalone) | Public build inputs, isolated consumers and release allowlist |
| [test](../test), [examples](../examples) and [bench](../bench) | Verification, caller examples and controlled measurements |
| [tools](../tools) | Code generation, build and test inventories, ABI review and packaging |

[build.zig](../build.zig) configures the development graph. The
[standalone build](../distribution/standalone/build.zig.in) composes a
selected graph using the same numerical sources. The [stager](../tools/stage_standalone_source.py)
copies the reviewed shared files, overlays the public repository inputs and
emits a path and digest manifest. Compiled artifacts stay outside both trees.
Change owners at their source. Publish only the reviewed staged package.

## Development module boundary

Each compatible target and profile has one implementation module rooted at
[src/zynum.zig](../src/zynum.zig). Public Zig modules in [facades](../src/facades)
refer to it through the named `zynum-core` import. Within one linked artifact,
share the same Execution, Resources and build-options module objects.
Two creations from an identical source file still represent different Zig modules.

A foreign entry point translates its ABI into a checked operation. Internal
adapters use a deliberately limited set of Core declarations. They may
translate widths, layout, callback and output conventions. Core computation
remains independent of C wire formats. The [interface guide](interop/README.md)
describes registration, isolation and installation. A separately linked
artifact has a separate runtime identity. Keep its handles with their owner.

## Shared LAPACK and Sparse architecture

Arithmetic, result publication and external error reporting have different
owners. The boundary applies to both checked Zig and foreign entry points.

| Layer | Contract |
| --- | --- |
| Adapter | Validate scalar conventions, obtain operands in the required order and translate results or status |
| Checked operation | Validate extents, aliasing, finite-input policy and workspace, then admit the call |
| Numerical core | Use only the supplied operands, plans and scratch, preserving the selected arithmetic and failure policy |
| Execution resources | Own admission, lifetime pins, workspace leases and worker policy |

Dense and sparse kernels share [scalar arithmetic](../src/blas/scalar.zig).
The [CPU guide](internals/cpu/README.md) locates the scalar declarations,
BLAS modes and storage checks. Dense views record layout and span over
caller storage. Triangular mode,
pivot encoding and the distinction between a logical operand and a stored
triangle travel with the operation. Checked arithmetic can reject nonfinite
values. An IEEE route retains its specified traversal and partial result.
An adapter cannot replace one with the other because a factorization has
already started. See [LAPACK](lapack/README.md).

Sparse products share compressed traversal across vector and panel inputs.
Validate offsets, ordinals, bases, index widths and the selected structure
before entering the kernel. A borrowed pattern must outlive its readers.
Plans that retain a snapshot own that snapshot explicitly. Distinguish a
handle's lifetime from the memory it references, and retain allocator
identity across deinitialization. See [sparse operations](sparse/README.md)
and [foreign handle contracts](interop/contracts.md#shared-ownership-and-lifecycle-boundary).

## Operators, transforms and grids

[Patterns](../src/patterns) apply polynomial, rational and iterative methods
to actions. An action can wrap a matrix, a stencil or a user callback.
It receives operands and admits no second independent task owner.
[FFT](../src/fft) owns transform algorithms and layout-specific plans.
[Poisson](../src/poisson) combines periodic operators with iterative or
Fourier methods. [Eigensolvers](../src/eigensolver) assemble contour and
projected problems using the shared mathematical routines.

Shape, leading dimension and strides are operation arguments. Zynum
provides no independent cross-device vector or tensor storage model.

[Real panels](../src/numerics/real_panels.zig) batch independent right-hand
sides. The outer call validates borrowed spans and submits a single batch.
Each [task](../src/numerics/panel_task.zig) owns disjoint rows.
Repeated gathers and accumulations can use a [prepared panel](../src/numerics/prepared_panel.zig).
The context pins one provider lease for an immutable
[gather](../src/sparse/prepared_gather.zig) or
[CSR accumulation](../src/sparse/prepared_rows.zig) snapshot.
The gather layout shares identical index spans among adjacent groups of
four or eight output rows and stores their weights together per input index.
Independent rows use singleton groups. The scatter snapshot compresses
consecutive runs of eight source rows and reuses bit-identical weight
blocks. Adjacent outputs can share input loads without reordering either
sum. The sparse code owns these layouts. The panel adapter owns admission,
lifetime and bounds.
A scaled gather keeps each output row with its owner through the final
row multiplication. A combined stencil and prepared scatter keeps
each partition with the same worker through the optional Chebyshev state
update. The numerical adapter validates every borrowed region before
admission, and series accumulation retains separate product and sum
rounding independently of the stencil arithmetic mode. On AArch64 and
AVX-512, long spans advance the recurrence with the first one or two
series updates. Later pairs reuse the rounded state. All destinations
are disjoint, so each worker can finish its own rows in one submission.

A real state update can instead return one or three weighted lane products.
Each worker writes a private partial in the existing batch lease. The
caller merges these partials in task order after all claims complete.
The partition and floating-point controls are part of reproducibility.
A rejected submission must leave every claim untouched. A claim contradicting
a rejection is a provider contract failure. In this case the adapter stops
before releasing borrowed storage.

[Gather](../src/sparse/indexed_rows.zig) moves whole sums between tasks
only when this reduces the maximum term count. The
[stencil](../src/poisson/periodic_stencil.zig) traverses nearby y and z
lines within the worker's y range. For radius six, the AVX-512 path
also packs adjacent x positions when the panel has one, two or four
columns. It handles wraparound separately. Sparse sums and periodic
stencils share [row fragments](../src/numerics/row_block.zig)
that vectorize across columns and preserve term order. BLAS and panel calls
share [CPU admission](../src/blas/cpu/dispatch.zig). ISA objects contain
arithmetic only. The provider owns the worker budget and lifetime.

## Shared task runtime

[Execution](../src/numerics/execution) separates the public context from
the executor and resource port. Capture a service's allocator and lifetime
when it is acquired. Admit once at the outer boundary. Pass that admission
to nested computations and release each lease on every exit. Closing a
context and restarting an idle worker service have distinct contracts.

Standalone callers choose resources. The compatibility profile can supply
its reviewed reference owner. An integrated profile requires explicit
provider inputs and reports missing capabilities. The current native
resource ABI supports host work and scratch. See [provider boundaries](native_runtime_provider.md) and the [installed CMake package](cmake-package.md).

## GPU execution

The optional GPU module has separate [host](../src/gpu/root.zig) and
[device](../src/gpu/image.zig) roots. Both import [plan metadata](../src/gpu/plan).
The [CUDA binding](../src/gpu/cuda) launches typed argument tuples on a
caller-supplied context, stream and module. A standalone [device session](../src/gpu/standalone)
can instead own those objects and bounded device allocations. The caller
selects the device and keeps borrowed resources alive until completion.

The optional [C planners](../include/zynum_device.h) use the same Zig plans.
They emit manifests and invocations for a trusted matching kernel image.
Planning needs the Heteris kernel contract and runs without a GPU, driver
or host RuntimeProvider. Heteris owns device storage, ordering and completion.

For FP64 shared-index CSR gathers at widths 8 and 16, a dedicated
128-thread entry uses 32-term cooperative tiles when the eight-row groups
average at least 32 terms. The previous group-grid entries remain valid for
shorter supports and existing callers. Width 32 uses the same pair-cooperative launch with 32-term tiles and
retains its 16-term average-support admission threshold.
The dedicated entries preserve coefficient order, separate postscale
rounding, and natural eight-byte FP64 alignment.

| FP64 operation | Use | Caller provides |
| --- | --- | --- |
| GEMM | Dense products, including split NT | A scratch binding when the plan splits the reduction |
| Periodic stencil | Apply the local operator to a panel | Grid, coefficients and device views |
| [CSR](../include/zynum_device_csr.h) | Sparse panel product, row scaling, addition or a Chebyshev update | Validated, immutable index streams and optional extra operands |
| [Panel](../include/zynum_device_panel.h) | Scale, accumulate, exchange adjacent components, mix four or eight inputs into up to four outputs, or accumulate squared norms | Distinct packed panels, immutable coefficients, and explicit separate or fused term rounding for scale/AXPY and mixes |
| [Rademacher panel](../include/zynum_device_panel.h) | Deterministic FP64 signed magnitudes using SplitMix64 rounds | Caller-owned column prefixes, round constants and magnitude. Whole-output overwrite with exact sign bits |
| [Device vector](../include/zynum_device_vector.h) | Fused scaled subtraction or correctly rounded division | A packed FP64 vector and a device-resident scalar in distinct bindings |
| [Column products](../include/zynum_device_products.h) | Reduce a dot, paired cross products or three weighted products | Explicit partition count, storage and output. Contiguous policy for dot and triple products |

For many right-hand sides, store one row of 1 to 32 consecutive real
values per grid point. A CSR traversal can then reuse an index and weight
across columns. Grouped products store one index stream for eight rows
only when their ordered indices agree exactly. Addition and recurrence
can store one index per eight consecutive columns using
[1×8 block CSR](../integrations/heteris/README.md#choosing-a-sparse-panel-layout).
For 8, 16 or 32 columns, the radius-six stencil and ordered block
scatter can share a single Chebyshev update. The gather remains
independent, so callers can supply the projected amplitudes directly.
Tail panels use their actual width.

Compare widths with the same inputs, recurrence length, reduction
policy and resource budget. Include packing, staging and the last partial
panel when measuring end-to-end cost.

A caller which needs Rademacher probes can keep the panel on the device.
The planner takes an immutable `uint64_t` prefix for each column, a first
logical row index, four XOR round constants and an already normalized positive
FP64 magnitude. The kernel mixes each prefix XOR row index with SplitMix64,
then mixes the value XOR each supplied constant in order. The low bit selects
the sign of the magnitude. All arithmetic in the mixer wraps modulo 2^64.
Changing a batch width or logical row origin preserves the stream when the
caller supplies the corresponding prefixes and indices. The caller owns probe
normalization, stream selection and statistical validation.

See [device execution with Heteris](../integrations/heteris/README.md#device-execution)
for the sequence and numerical contracts.

## Changes and evidence

Use the [implementation guide](internals/README.md) to choose a source owner
and the [contributor checks](contributors/README.md) for verification.
Compatibility evidence belongs to an exact profile, platform and revision.
A declaration inventory, a generated interface, an installed consumer and
a performance measurement answer different questions.
