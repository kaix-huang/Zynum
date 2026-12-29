# Zynum CPU bridge

The bridge connects the original Zig Core to Heteris data views and explicit
execution resources. The caller supplies the provider, its budget and the
context. See the [native contract](../../docs/native_runtime_provider.md)
for admission, ordered Gram products, error states and close semantics.
[Source provenance](UPSTREAM.md) covers the imported interfaces.

## Build and test

Use **Zig 0.17.1** and the flat Heteris SDK headers. Static arm64 macOS targets
also need [Apple Command Line Tools](../../docs/native_runtime_provider.md)
on the build host. From this directory run

```sh
zig build -Doptimize=safe -Dheteris-include=/absolute/path/to/heteris/include
zig build -Dstandalone=true -Doptimize=safe -Dheteris-include=/absolute/path/to/heteris/include
zig build test -Dheteris-include=/absolute/path/to/heteris/include
zig build -Dshared=true -Doptimize=safe -Dheteris-include=/absolute/path/to/heteris/include
```

Default artifacts are `zig-out/lib/libzynum.a` and `zig-out/include/zynum.h`.
The shared option instead produces `libzynum.so` on Linux. The default
`-Dstandalone=false` excludes the provider. Explicit `-Dstandalone=true` adds
`libzynum-standalone.a` (or `.so` with `-Dshared=true`) and
`zynum_standalone.h`. Link both libraries for a standalone caller. For a source checkout,
pass the resource-contract directory to `-Dheteris-include` and the separate
Data headers to `-Dheteris-data-include`. The build translates the C headers
locally. Linking the native bridge to an existing provider needs no additional
thread pool, GPU SDK or vendor math library. Use a fresh install prefix when
changing profiles so that an old standalone archive cannot remain visible.

The public complex GEMM ABI retains its by-value two-double scalars. A thin C
wrapper forwards their components to Zig, avoiding the observed Zig 0.17 x86_64
SysV aggregate lowering issue after six integer-register arguments. Independently
compiled C callers verify both nonzero scalar components and error behavior;
the platform's `scripts/validate.py` also runs these consumers against debug and fast archives.

On x86-64 GNU/Linux, link the native static archives with the usual GCC or Clang
C/C++ driver and libm (`-lm`). The driver's compiler runtime supplies the scalar
builtins used by the archives. This also lets the driver's own C complex calls
reach the correct SysV helpers. Zig 0.17's bundled complex long-double helper
returns a two-field struct through memory, whereas C returns a complex long
double in x87 registers. The shared libraries retain Zig's hidden runtime inside
the ELF image, where it cannot resolve a caller's complex symbols.

The static archives preserve Zig stack probing with the x86-64
`zig_probe_stack` routine from Zig 0.17.0's `lib/compiler_rt/stack_probe.zig`
(SHA-256 `8d45e440647f649ef9f7afde40607ff0f57fb012a22e36ccf7381bf120e4345e`).
The assembly source retains the upstream MIT license and copyright notice.
Both build systems install the Zig 0.17.0 license as
`share/licenses/zynum/ZIG-MIT` (SHA-256
`5c537d6853e005298a285d508cff9ac7192cea23576c840d485b2b586a7ff177`).
The CMake tests exercise native archive linkage and C complex arithmetic at
float, double and long-double widths. A parent CMake build with C++ enabled
also runs the corresponding `std::complex` consumer.

CMake defaults to `ZYNUM_CPU=auto` and ReleaseSafe. See
[CPU selection](../../docs/cmake-package.md) for ISA limits, fixed CPU
targets and ReleaseFast comparisons.

A plain C consumer can be built and tested with

```sh
cmake -S . -B /tmp/zynum-build -DCMAKE_BUILD_TYPE=Debug -DZYNUM_BUILD_STANDALONE=ON -DHETERIS_ABI_INCLUDE_DIR=/absolute/path/to/heteris/include
cmake --build /tmp/zynum-build -j2
ctest --test-dir /tmp/zynum-build --output-on-failure
```

The parent platform can `add_subdirectory(libs/zynum)` and link target `zynum`.
Its Data interface dependency is `heteris_data`. `ZYNUM_BUILD_STANDALONE`
defaults to `OFF`; enable it to expose `zynum_standalone_provider`, which
transitively links `zynum`. The math target never links back to the provider.
The standalone header/library and plain C consumer are present only when enabled.
`zynum_zig_tests` remains registered with testing enabled in either mode;
`zynum_test_build` builds the selected CTest dependencies. CMake places Zig archives and
caches under its build directory, isolated per configuration, and installs the
archives, public headers, source provenance and license texts. The integrated
profile takes worker limits from the provider.

## Explicit execution resources

Include `zynum_standalone.h` and explicitly link `zynum-standalone` to access
the optional provider. Production `libzynum` has no naive implementation,
provider sequence state, or unresolved reference to it. Unit tests import the
provider through a test-only adapter, including when the production standalone
artifact is disabled.

`zynum_resources_create_naive` creates a small serial malloc/free provider.
Invoke its `allocate`, `map`, and `release` callbacks directly to manage storage;
destroy returns `HETERIS_BUSY` until every allocation is released. This mode
provides no pool, background thread, hidden budget, or implicit context.

`zynum_resources` aliases the authoritative `heteris_resources` provider table;
Heteris owns its field layout and callback declarations. Integrated mode supplies
the same callbacks using a real Heteris context. For
example, a C adapter can contain:

```c
static heteris_status map(void *u, heteris_storage s, void **p, uint64_t *n) {
    return heteris_storage_map(*(heteris_context *)u, s, p, n);
}
static heteris_status allocate(void *u, uint64_t n, uint64_t a, heteris_storage *s) {
    return heteris_storage_allocate(*(heteris_context *)u, n, a, s);
}
static heteris_status release(void *u, heteris_storage s) {
    return heteris_storage_release(*(heteris_context *)u, s);
}
/* ctx is a live explicit heteris_context; keep it alive for each call. */
zynum_resources r = { ZYNUM_ABI_VERSION, sizeof(zynum_resources),
    ZYNUM_MODE_INTEGRATED, 0, &ctx, allocate, release, map };
```

All three callbacks are required. Arithmetic kernels call `map` synchronously
and never allocate. Provider failures propagate unchanged; integrated mode never
falls back to the naive provider. Map/release synchronization and storage
lifetime are the caller's responsibility. Provider callbacks must return stable,
unique host ranges for live allocations. The naive provider is serial and not
safe for concurrent allocation/release. Its handles are process-local values.

## Arithmetic contract

`zynum_axpy_f64` computes `y = alpha*x + y`; `zynum_dot_f64` computes a scalar
inner product. Both accept rank-one F64 views with signed byte strides, including
read broadcasts. A contiguous 3D array can be given a separate flattened rank-one
descriptor for dot. Writable broadcasts and overlapping writable elements fail
Heteris validation. Axpy accepts exactly identical input/output layouts; other
intersecting storage intervals fail conservatively, including interleaved views.

`zynum_laplacian_periodic_3d_f64` applies the seven-point matrix-free finite
difference stencil to rank-three views. Each dimension wraps periodically. Supply
`inv_h2[d] = 1/(spacing[d]*spacing[d])`. Dimension lengths one and two work with
the same stencil, with repeated periodic neighbors. Input/output ranges must be
disjoint. Empty views access no bytes.

`zynum_gemm_f64` and `zynum_gemm_c128` implement rank-two
`C = alpha*op(A)*op(B) + beta*C` using an adapted upstream serial reference
loop. Operations support none, transpose, and conjugate transpose, with signed
strides, row/column-major storage, padding, and read broadcasts. Complex128
values use interleaved real/imaginary doubles. Scalars must be finite. C requires
WRITE, plus READ when beta is nonzero; beta zero never reads C. Zero alpha or
zero inner dimension skips A/B element reads and scales C. Every descriptor,
map and dimension is still checked in those branches and for empty output.
Conservative mapped C intervals must be disjoint from both inputs before any
write. This serial implementation supplies no optimized GEMM performance claim.

`zynum_spectral.h` exposes `zynum_chebyshev_series_f64` for
`sum_k c[k] T_k((H-center I)/half_width) X`, without endpoint halving. The caller
supplies the fixed synchronous block operator, finite enclosing interval, and
four packed workspace panels. No allocator or spectral-bound estimator is
implied. Output commits only after all callback and checked recurrence steps
succeed; workspace can change on failure. The header specifies disjointness,
finite-value requirements, and callback lifetime obligations.

Every kernel validates the resource table, Heteris descriptors, shape agreement,
permissions, mapped allocation lengths, and aliasing before any output write.
Non-finite alpha or nonpositive/non-finite `inv_h2` values fail without writes.
Array NaNs/Infs follow IEEE arithmetic. Dot uses serial, uncompensated scalar
summation. A successful call can therefore produce non-finite arithmetic results.

Tests cover signed and padded strides, scalar references, Fourier eigenvalues,
empty views, exact and partial aliases, malformed ranges, stale storage handles,
resource lifetime, explicit provider error propagation, invalid scalar parameters,
unchanged outputs on validation failures, and a descriptor stored inside output
memory (metadata is snapshotted before writes).

## Device execution

The host provider above serves CPU calls. For GPU work use the separate
[device target](../../docs/cmake-package.md) and an execution service such
as `heteris::cuda_execution`. Choose an explicit ordinal and a kernel image
built from the matching Zynum sources for that target. Verify the actual
device capabilities before submitting a program. Planning never selects
an allocator, a device or a fallback.

1. Validate the global CSR offsets and indices on the host. Keep the exact
   validated arrays in their corresponding read-only device views. Sparse
   values retain storage order, including any repeated indices.
2. Plan operations over numbered bindings. Map them to physical slots in
   each command. Upload constant inputs once and reuse the slots for panels
   of the same shape. Rotate the previous and current vectors by changing
   bindings between recurrence steps. Use a separate plan for a short tail.
3. For column reductions submit both stages in order. The temporary needs
   `parts * fields * width` doubles. Choose a fixed partition count when
   comparing repeated runs. The striped reduction has a defined order that
   can differ from a serial CPU dot product. Validate observables as well
   as individual kernel outputs.
4. Download the required results and check the final execution status
   before consuming them. A successful plan alone establishes neither
   device compatibility nor completion.

The [public headers](../../include/zynum_device.h) specify binding numbers,
aliasing, exact byte ranges, arithmetic and error handling for each family.

### Choosing a sparse panel layout

Use the original [CSR operations](../../include/zynum_device_csr.h) for
arbitrary ordered indices. Products and row scaling can share indices
across eight adjacent rows when their index streams match exactly.

For 32 right-hand sides, the CUDA planner selects one thread block per
eight-row group when the mean group length reaches 16 stored indices.
With 16-byte aligned input and output panels, each block shares a tile of
16 inputs and eight sets of weights. Each lane accumulates two columns
in the original order. Shorter groups on average use the compact grid.
Both schedules preserve empty groups, repeated indices and partial tiles.
Keep the returned grid with its invocation. The compact grid remains valid
for callers that submit kernels directly. A single group uses one block
in either case.

For addition or a Chebyshev update, use `ZYNUM_DEVICE_CSR_ADD_BLOCK8` or
`ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8` if every row consists entirely of
aligned runs of eight consecutive scalar columns. For example, runs
16–23, 0–7, 16–23 become indices `[2, 0, 2]`. Keep the 24 weights in
their original order. The offsets for that row and an empty row are
`[0, 3, 3]`. Set `entries=3` and `group_rows=1` and retain the original
scalar dimensions. The planner rejects an index whose final column
falls outside the input.

These operations require a width of 1, 2, 4, 8, 16 or 32 and 16-byte
aligned FP64 device views. Provide 4 bytes per block index and 64 bytes
per block of weights. Budget the selected layout before allocating.
If a row includes a partial run, keep scalar CSR for that matrix. Use
the matching device image whenever requesting a block operation.

For a radius-six stencil with 8, 16 or 32 columns, pass the same block snapshot to
[`zynum_device_stencil_block8_f64_v1`](../../include/zynum_device_stencil.h).
The ten bindings hold the input, output, diagonal, coefficients,
correction, offsets, indices, weights, amplitudes and previous wave in
that order. Prepare the amplitudes with a gather before each update.
Only the output is overwritten. Keep the previous wave separate until
the update finishes. The first application of the operator has no
previous wave and uses the separate stencil and addition plans.

Bind the symbol and launch geometry returned by the same plan. Each
thread visits an adjacent pair in each half of the row. The three new
symbols end in `_w8`, `_w16` or `_w32`. The original unsuffixed 32-column
symbol remains available for raw launches with two values per thread.
Both schedules preserve the per-column stencil and sparse accumulation
order. A stored grid for one schedule cannot be reused with the other.

### Mixing packed real panels

Use `zynum_device_mix_f64_v1` in
[the panel header](../../include/zynum_device_panel.h) when eight full
input panels contribute to one to four output panels. All panels have the
same row-major shape (positive row count, width 1 to 32). The planner
chooses a specialized kernel for the number of outputs and for assignment
or accumulation. A lane loads each input element once and updates every
output using its own coefficients.

Bind the eight inputs first, then a separate immutable coefficient buffer
containing `outputs * 8` doubles, and finally the distinct output panels.
The coefficient table is output-major and may start at an eight-byte-aligned
byte offset. The output is a whole-allocation overwrite for assignment
and read-write for accumulation. In either case, bind each panel to its
own full allocation at offset zero. The planner declares exact accessed
spans, and the caller must establish the matching allocation extents
before submitting them. Heteris checks binding lifetimes, permissions,
bounds and overwrite coverage.

Assignment begins each sum at positive zero, and accumulation begins at
the existing output. In both forms, the eight coefficient products are
added in input order with separately rounded FP64 operations, even for zero
coefficients. The immutable table is not inspected by the host planner.
Choose padding terms explicitly when fewer than eight inputs contribute;
a zero coefficient still reads its corresponding panel and propagates
IEEE non-finite values.

The same entry point plans a square (`Y = X * X`, bindings X then Y)
and a weighted norm-square update
(`Y = Y + weight * (X * X + Z * Z)`, bindings X, Z, Y).
The latter requires finite weight and initialized output. The operations
use whole overwrite and read-write grants respectively.

### Interleaved complex columns

For `X = [re, im, ...]` use `AXPY` with both weights equal to `a`,
then `SWAP_AXPY` with weights `(-b, b)` to accumulate `(a + ib) X`.
A purely imaginary coefficient only needs the second update. The swap
requires an even width. Both updates round each multiply and add separately.

For two groups of complex columns put the first group in the left half
of each row and the second in the right half. `PAIRED` uses two fields.
The first matches components across halves and the second exchanges
the real and imaginary components in the opposite half. If `j` is even,
combine `F0[j] + F0[j+1]` and `F1[j] - F1[j+1]` as the real and imaginary
parts of the inner product with the first operand conjugated. Read the
second half to obtain the reverse pairing. The width must be a multiple
of four. Keep the weight, partition count and input order fixed when
checking reproducibility.
