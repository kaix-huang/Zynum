# Zynum CPU bridge

The bridge connects the original Zig Core to Heteris data views and explicit
execution resources. The caller supplies the provider, its budget and the
context. See the [native contract](../../docs/native_runtime_provider.md)
for admission, ordered Gram products, error states and close semantics.
[Source provenance](UPSTREAM.md) covers the imported interfaces.

## Build and test

Use **Zig 0.17.1** and the flat Heteris SDK headers. From this directory run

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

For portable builds CMake uses `ZYNUM_CPU=baseline`. On a fixed compute host,
`-DZYNUM_CPU=native` selects that host's ISA. Distribute the result only to
compatible nodes. Release uses `ZYNUM_RELEASE_OPTIMIZE=safe` by default.
Select `-DZYNUM_RELEASE_OPTIMIZE=fast` to benchmark the same checked interfaces
with ReleaseFast. Debug remains a debug build.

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
profile compiles one CPU target and takes worker limits from the provider.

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

The GPU direction is capability-driven: Heteris owns device enumeration,
architecture metadata, precision support, memory budget and provider lifetime.
A future Zig backend must explicitly match those capabilities and the requested
memory space. This bridge implements CPU execution only; no GPU architecture or
model name is presumed and no GPU capability is advertised by Zynum.
