# Standalone release design

Zynum's standalone package supplies Zig and C numerical interfaces with
caller-owned resources. The source projection contains the numerical Core,
optional compatibility exports, the CPU SDK build, and consumer examples.

The [standalone public architecture](architecture.md#standalone-public-architecture)
defines the beta's domain namespaces, C names, status model, and resource
contracts. This document also records existing development and local review
interfaces so their build and verification results remain reproducible.

## Current baseline

The repository already has a shared numerical Core within a linked artifact,
typed Zig facades, BLAS compatibility exports, and an experimental checked C
ABI. Separately linked libraries can still have separate compatibility
defaults. The development build has a legacy reference profile and an
explicit integrated native profile. The latter uses the existing SDK and
provider contract. A dedicated bridge also exists in the development tree.

The standalone contract and release gates below are targets. The current
reference build, integrated tests, and historical BLAS measurements provide
baseline evidence for their own configurations.

The default and explicit-only Zig builds expose F64 and C128 matrix products
and generalized eigensolves in `zynum.dense`, the F64 periodic Laplacian and
Poisson solve in `zynum.grid`, and F64 series and moments in
`zynum.spectral.chebyshev`. Both use the execution types in `zynum.execution`.
The source package accepts `.compatibility = false` when adding the Zig
dependency and `-Dcompatibility=false` when building from the package root.
The default build also exposes compatibility facades and `install-libraries`.
Callers can create a synchronous CPU context
with `SerialResources.init(allocator, byte_limit)` and `initContext()`.
The resource owner runs each batch on the calling thread and rejects an
overlapping submission with `error.ProviderBusy`. The byte limit applies
across all contexts borrowing the owner. Scratch allocation and release
through one owner are serialized. Allocator callbacks must avoid reentering
that owner. Use an allocator safe for every other thread or owner that also
uses it.

`ConcurrentResources.init(io, allocator, byte_limit, parallel_limit)`
borrows a caller-owned `std.Io` scheduler for synchronous CPU batches.
The parallel limit counts the calling thread and ranges from 1 through 64.
Scratch and submission admission use the same bounded owner across all
borrowing contexts. If any worker cannot be admitted, every admitted worker
exits before the provider returns `error.ProviderRejected`, with zero tasks
invoked. Keep the scheduler alive until all its borrowing contexts close.
`std.Io.Threaded` supplies the required concurrent group, futex and
cancellation protection operations. Scheduler storage and worker stacks are
owned by the scheduler and lie outside the numerical scratch budget. Tasks
use their executing thread's floating-point controls and leave exception
flags on that thread.

Keep resources, allocator state, and contexts at stable addresses while in
use. Call `requestClose()` and drive `tryProgressClose()` to `.closed` for
each context before discarding the resources. Keep each context alive until
all threads that could still enter it have returned. The allocator and its
backing storage stay with the caller. See the [Zig example](../examples/zig/README.md)
for a fixed buffer and explicit close.

Size the caller workspace for a periodic solve with
`grid.periodicPoissonRequirementsF64` and check `stop_reason` after
`grid.periodicPoissonF64`. The logical solution is published after residual
verification. The generalized eigensolvers in `dense.generalizedEigen` lease
temporary storage from that same context and return a numerical status.
For real symmetric-definite problems, callers can opt into
`zynum.dense.generalizedEigen.symmetricF64Ql`. It uses binary64 Householder reduction
and normwise shifted QL iteration. The optional `max_iterations` caps the
shifted steps and `null` selects a default budget of 30 per row. The result
reports completed steps in `iterations`. The solver scales contiguous blocks
independently when every entry coupling them is exactly zero. If an active
block's stored input entries cannot be normalized exactly, the solver returns
`.nonfinite_arithmetic`. The solver uses the same caller-owned scratch lease
and checks the residual and metric orthogonality before publishing the
eigenvalues and eigenvectors together.

The explicit `dense.generalizedEigen.hermitianC128Ql` operation reduces the problem to a real
tridiagonal system and uses shifted QL at binary128 precision. Its optional
`max_iterations` controls the QL steps and the result reports the actual
count. It uses the same caller resources and verifies the residual and
metric orthogonality before publishing.
`spectral.chebyshev` sizes caller-owned workspace by problem geometry and
invokes a synchronous Zig operator over borrowed column-major blocks. Keep
the control and report storage disjoint from the data and work buffers.
The eigen and spectral routines share the explicit native-width
column-major descriptors and preserve output padding.

Dynamic x86-64 builds can use ordered hardware fused multiply-add for
explicit F64 NN, TN, and NT products in both the Zig and C interfaces. The dispatch
checks CPU and operating-system support, the task shape, and the
executing worker's floating-point controls. Nondefault worker controls
use the portable kernel. This dispatch keeps the worker's controls
intact. Hardware and software fused multiply-add can set different
floating-point exception status flags for the same result. Set
`ZYNUM_MAX_ISA=baseline` before the first dynamic call to cap ISA selection.

Explicit C128 transpose and adjoint products keep each output's increasing
contraction order and perform separate real and imaginary component operations.
The adjoint product reuses input columns in its long-contraction path with
bounded local accumulators. A zero output coefficient skips reading the
output buffer.

### CPU C interface

Run the CPU SDK build from the projected source root. The package guide in
that tree includes the platform-specific installation and consumer commands.

The versioned `zynum_cpu` library exposes F64 and C128 GEMM,
F64 periodic grid operations, F64 symmetric and C128 Hermitian generalized
definite eigensolves, and F64 Chebyshev series and raw moments. C and C++
consumers can include `<zynum/cpu.h>` or choose the dense, grid and
spectral headers individually. View descriptors give physical column-major
dimensions and element counts. The call borrows the caller-provided byte
workspace exclusively until return. The Zig and C interfaces share the
numerical kernels.
Use the periodic solve requirements query with the chosen grid and solver
options to reserve one byte buffer for the iterative vectors and serial
execution leases. The solve reports its termination reason and makes the solution
available after checking the residual against the original right-hand side.
The generalized eigen queries give the workspace size for the requested order.
The solve checks the full input matrices before running QL. It publishes
ascending real eigenvalues and B-orthonormal eigenvectors on convergence.
Numerical stops report the QL status and an applicable one-based failing
pivot through the eigensolver report.

The Chebyshev query sizes workspace from the operation kind, input panel
shape and order count. The synchronous C callback applies the unscaled
operator to borrowed compact panels. The result reports the processing
phase and any nonzero callback status. Only a completed operation publishes
the output panel.

Install the library, headers and pkg-config entry to an external prefix.
The example below builds a C11 consumer on Linux.

```sh
build_root=$(mktemp -d)
prefix="$build_root/install"
export ZIG_LOCAL_CACHE_DIR="$build_root/zig-local"
export ZIG_GLOBAL_CACHE_DIR="$build_root/zig-global"
zig build --build-file interfaces/production/public/cpu/build.zig \
  -Dexplicit-core=true -Doptimize=ReleaseFast --prefix "$prefix"

cc -std=c11 -fno-fast-math -ffp-contract=off -I"$prefix/include" \
  interfaces/production/public/cpu/consumer.c \
  -L"$prefix/lib" -lzynum_cpu -lm -pthread -o "$build_root/consumer"
LD_LIBRARY_PATH="$prefix/lib" "$build_root/consumer"
```

The prefix can be moved as a directory. Point consumer builds and the library
search path at its new location. Build systems using pkg-config can discover
`zynum_cpu` through the new prefix's `lib/pkgconfig` directory.

For an x86-64 GNU/Linux binary archive compatible with GNU libc 2.31, select
the target ABI explicitly and install in a separate prefix. The baseline CPU
target keeps the dynamic dispatch library usable on the supported x86-64 tier.
Verify the staged `SOURCE-SHA256SUMS` and pass the SHA-256 of that manifest
to the packager. Packaging uses Python 3 and GNU binutils.

```sh
prefix="$build_root/install-linux-gnu231"
zig build --build-file interfaces/production/public/cpu/build.zig \
  -Dtarget=x86_64-linux-gnu.2.31 -Dcpu=baseline -Ddispatch=dynamic \
  -Dexplicit-core=true -Doptimize=ReleaseFast --prefix "$prefix"

sha256sum --check SOURCE-SHA256SUMS
source_sha=$(sha256sum SOURCE-SHA256SUMS | cut -d ' ' -f 1)
python3 interfaces/production/public/cpu/package_linux.py \
  --prefix "$prefix" --source-sha256 "$source_sha" \
  --reject-literal "$build_root" --reject-literal "$PWD" \
  --output "$build_root/zynum-cpu-linux-x86_64-glibc231.tar.gz"
```

The packager takes the installed library, headers, pkg-config entry and
licenses. It strips development debug sections, rebuilds the static
archive with relative member names and fixed metadata, checks the public
exports and ELF dependencies, and records checksums with the supplied
source manifest identity. Use `--reject-literal` for additional local paths
or terms flagged in the release review.

Verify the shared library's required symbol versions with
`readelf --version-info`. Run the installed C and C++ consumers from a moved
prefix under the intended GNU libc version before reporting compatibility.

## API and ownership

- Keep one Core for scalar types, validation, and numerical kernels. Zig
  facades provide thin typed views of caller-owned memory. Document shape,
  stride, layout, alignment, mutability, and aliasing rules. Convert foreign
  descriptors at the C boundary. Both languages use the same validation
  rules and numerical kernels.
- Make the new API synchronous and require an explicit Context where
  execution resources are needed. The caller selects an allocator or
  workspace and an execution policy. The resource port supplies scratch and
  bounded execution. Each lease retains its origin and is returned there on
  completion or error. Calls finish all submitted work before returning.
  Document context lifetime, concurrent use, and error guarantees. An
  unsupported capability produces an explicit error. Precision, device,
  and provider remain as selected by the caller.
- Offer a Zynum-owned CPU resource implementation that applications select
  explicitly. Keep the standalone default build free of an external SDK,
  external runtime, MPI, and GPU tooling. Other adapters are optional.
  Preserve standard CBLAS and Fortran entry points under their documented
  compatibility behavior.
- Give the public C ABI Zynum-owned, versioned descriptors and status values.
  Specify widths, layout, complex representation, alignment, and lifetime.
  Check nulls, ranges, and size arithmetic before constructing typed views
  or writing output. Keep validation active in ReleaseFast.
- Apply this ownership rule at every dependency boundary. Each dependency
  exposes generic names and contracts. Each dependent library owns its
  application-specific names and conventions and implements its own
  external SDK, data, and provider adapters. Zynum owns the numerical
  operations, validated views, resource port, public Zig and C interfaces,
  and generic benchmark workloads. Name reusable profiles by precision,
  operation, API, or index width. Document and test semantic differences
  such as layout, conjugation, index base, and ownership before sharing a
  profile name.
- Keep the deployed integration ABI on an explicit development-only
  compatibility path during migration. Its current C data and provider
  contracts remain authoritative at that boundary. The dependent library's
  replacement adapter preserves caller ownership and reports missing or
  incompatible resources. Retire the compatibility path from Zynum after
  downstream acceptance verifies installed symbols, layouts, numerical
  behavior, and resource lifecycles. Exclude it from public candidates
  throughout the transition.

## Source and release closure

Stage the standalone source tree for local build and release review from the
development checkout. The tool writes a new directory under an existing
external parent and prints the source path. It copies the reviewed source
allowlist and adds the standalone build, numerical contract, and repository
documentation. `SOURCE-SHA256SUMS` records each staged file. The spectral
source retains its copyright and origin revisions with a portable description
of the earlier adapter.

```sh
build_root=$(mktemp -d)
source_tree=$(python3 tools/stage_standalone_source.py --output-dir "$build_root")
(cd "$source_tree" && sha256sum --check SOURCE-SHA256SUMS)
```

From the staged tree, use the following commands to exercise both public Zig
profiles and verify the sequence of numerical operations without timing.

```sh
(
  cd "$source_tree"
  export ZIG_LOCAL_CACHE_DIR="$build_root/zig-local"
  export ZIG_GLOBAL_CACHE_DIR="$build_root/zig-global"
  zig build test -Dcpu=baseline -Doptimize=ReleaseSafe
  zig build test -Dcompatibility=false -Dcpu=baseline -Doptimize=ReleaseSafe
  zig build example -Dcompatibility=false --release=fast
  zig build bench-sequence -Dcompatibility=false -Doptimize=ReleaseFast -- --verify-only
)
```

Use Debug and ReleaseFast to repeat the contract checks with those modes.

Create a source archive from a clean committed review checkout. Run the
archive checker from the development checkout and point it at the review
checkout and an external output path.

```sh
python3 -B tools/check_package_paths.py --root "$review_checkout" \
  --archive "$build_root/zynum-source-review.tar.gz"
```

Inspect the review Git bundle separately. Match its tracked files to the
source archive and audit its reachable refs before choosing a public release
history. Configure the repository's moderation and private vulnerability
reporting channels when preparing the public host.

For a Zig 0.17.1 source-package test, put `build.zig.zon` at the archive root
alongside the listed source paths. Use `zig fetch` to populate a fresh package
cache, then build a separate consumer pinned to the returned package hash.

Define a reviewed public source allowlist and trace its transitive build,
test, documentation, example, generator, and packaging inputs. Use generic,
synthetic fixtures. Inspect package contents and generated outputs for
private integrations, proprietary models and cases, private data, and
machine-specific paths. Scan installed headers, export symbols, library
dependencies and embedded metadata, including debug paths where present.
Keep the transitional compatibility path and its SDK inputs outside the public
closure.

Review public Git history separately. A clean current tree or source archive
only establishes what that tree or archive contains. Before publication,
audit reachable commits, trees, blobs, tags, and other refs that would be
published. Build the public source line from the reviewed closure on top of
acceptable public history. Keep development history and private source
mapping in the development repository. Bind the public revision, manifests,
checksums, and test results to the exact released sources. Preserve
copyrights, SPDX identifiers, upstream attribution and required source
provenance, and ship LICENSE and COPYING with source and binary releases.

## Stages and acceptance

| Stage | Evidence required |
| --- | --- |
| Freeze the baseline | Record source and compiler identity, profile, ABI artifacts, numerical checks, and equivalent performance baselines for both call paths. |
| Separate the build boundary | Build and test an isolated standalone graph, with no external SDK mounted or configured. Exercise the existing explicit integration graph and check that it rejects a missing SDK. Inspect imports, linkage, and exports for both graphs. |
| Qualify the public interfaces and downstream migration | Run source-package and installed consumers in clean directories. Exercise Zig and C numerical calls, invalid descriptors, resource failures, and lifetime behavior in Debug, ReleaseSafe, and ReleaseFast. Compare integrated headers, symbols, layouts, and installed-consumer behavior with the baseline through the replacement adapter before retiring the development compatibility path. |
| Prepare a public candidate | Rebuild from the audited public source alone with a clean cache and prefix. Run the advertised test and example matrix, check relocated installed consumers, and audit archive and history closure. Publish supported targets and modes only from matching evidence. |

Prioritize x86-64 Linux CPU. Record cross-build coverage, local execution,
and native target evidence separately. Apply the
[open source release checklist](open_source_release_checklist.md) to the
reviewed public candidate.

### Local beta milestone

The 2026-12-07 review used Zig 0.17.1 and the source manifest with SHA-256
`b98d302a1493a1269beb57e0df0febfe43c4c381c814f15dce48e8dd44f12317`.

| Interface | Local evidence |
| --- | --- |
| Zig domain contract | Default and explicit-only profiles in Debug, ReleaseSafe, and ReleaseFast on x86-64 WSL Linux and native Windows GNU |
| Zig examples | Matrix products in both profiles and a correctness-only sequence of Poisson solve, stencil, projection, eigensolve, update, and Chebyshev filter |
| Offline Zig consumer | Build and run from a relocated source package with dependency downloads disabled on x86-64 Linux |
| CPU C ABI | Exact 15 exported names and moved-prefix C11 and C++20 consumers on x86-64 Linux and Windows GNU |
| GNU/Linux SDK | Repacked static and shared consumer execution on GNU libc 2.31 |
| Development adapter | Missing-header rejection and a moved-prefix C11 consumer using the explicitly selected serial provider and source-pinned contract headers |

The following checks extend the local baseline with independent C11 references
against the same numerical implementation in the relocated ReleaseFast SDKs.

| Reference check | Local result |
| --- | --- |
| Installed CPU reference suite | 12 GEMM cases with two coefficient choices each, 12 generalized eigenproblems and four rejection cases, 11 stencils, 11 Poisson solves and one incompatible RHS, and 18 Chebyshev cases passed on x86-64 Linux and Windows GNU with static and shared libraries |
| GNU/Linux compatibility | The reference suite passed with the repacked SDK on GNU libc 2.31 |
| OpenBLAS preflight | Zynum and OpenBLAS 0.3.34 LP64 Haswell passed the same 12 GEMM and 12 eigenproblem cases in single-threaded Linux processes |
| Timing worker | All 24 fixtures passed in zero-sample mode for each Linux backend and for Zynum on Windows GNU |

These results cover local numerical correctness and installation. The timing
worker's zero-sample runs produce no performance measurements.

## Numerical and performance work

The [installed CPU reference suite](../distribution/standalone/README.md#cpu-reference-workloads)
exercises the same public ABI as the short installed consumer. It checks
padded real and complex products against exact dyadic arithmetic, dense
definite pencils against known eigenpairs and phase-invariant eigenspaces,
periodic stencils and Poisson solves against an independently wrapped
operator, and Chebyshev series and moments against direct cosine evaluation.
An explicit OpenBLAS build option checks the same dense fixtures for equal
numerical acceptance without timing.

The opt-in C worker selects one provider and a fixed case index per fresh
process. GEMM batches reuse the prepared panels at unit alpha and zero
beta. Generalized eigensolves measure the public Zynum call or the
corresponding LAPACKE work driver, with workspace queries, destructive
input copies and numerical scoring outside the clock. Use the same error
gates and report caller workspace separately from library-owned resources.

Start with the fixed three-dimensional periodic stencil. Hoist coordinate
division and remainder out of the inner loop by computing plane and row
offsets once and handling wraparound where it occurs. Keep the current
boundary convention, coefficient order, and input/output aliasing rules.
Compare with an independent straightforward periodic reference. Include
dimensions of one and two, widths below the stencil reach, rectangular
and odd shapes, and invalid or overflowing shapes. Small dimensions can
map distinct taps onto the same cell, so check those contributions
explicitly.

Next cover F64 and C128 matrix products and related layout and transpose
paths, generalized Ritz solves, and spectral recurrences. Use independent
matrix references and check complex conjugation conventions. Check Ritz
residuals and orthogonality in the problem metric, including clustered
eigenvalues. For recurrences, compare against direct reference evaluation
across degrees, interval endpoints, and small or degenerate cases.

For each optimization, measure three scopes independently. Time the
kernel with setup excluded, the checked operation with validation and
resource costs included, and a representative synthetic sequence through
the public entry point. Fix scalar and accumulator types, algorithmic work,
inputs, layout, numerical tolerances, compiler mode, dispatch settings, and
thread caps for each paired comparison. Verify outputs before timing and
record residuals alongside timing data. Use warmed repeats in interleaved
fresh processes, report median and spread, and retain commands, machine and
compiler identity, selected paths, and raw samples.

Track tiny and dispatch-boundary shapes alongside cache-resident and large
cases. Set a small-shape regression budget and the expected improvement
before measuring. Keep the previous path for any shape range that fails
the numerical or performance gate. Report throughput and call overhead
where they answer different questions.

### Initial workload matrix

Use deterministic synthetic inputs with the shapes and data movement of
repeated operator application, subspace projection, and spectral filtering.
Record these as separate benchmark groups so a faster isolated operation can
be checked against the sequence that uses it.

| Group | Initial cases | Measurements and checks |
| --- | --- | --- |
| Block matrix products | F64 `NN`, `TN`, and `NT`; C128 `TN` and `NC`; include square orders 16, 33, and 64 and tall-by-narrow contractions when expanding the benchmark matrix | Median and p95 call time, GFLOP/s, and scaled error against a direct reference. Record strides, packing and copy costs, and actual thread policy. |
| Generalized eigenproblems | F64 symmetric and C128 Hermitian; orders 16, 33, and 64; well-conditioned and clustered spectra | Solve time, scratch bytes, residual, and metric orthogonality. Record eigenspace error for repeated or clustered eigenvalues. |
| Periodic grid operators | Cubic edges 17, 32, 56, and 72; a rectangular grid and axes of length one or two | Time per grid point and points/s for the stencil; iterations and wall time at the same residual for the solve. Check charge neutrality, the constant mode, and periodic boundary values. |
| Spectral recurrence | Block widths 1, 8, and 32; degrees 31, 63, and 127; deterministic bounds and vectors | Time per recurrence step, scratch bytes, operator-call count, and error against direct evaluation. Measure operator application and recurrence overhead separately. |
| Operation sequence | Repeated grid application, block projections, a small generalized eigensolve, and vector update through the public API | End-to-end time, call counts, memory high-water mark, and validated output. Record resource admission, copying, and I/O if measured. |

Use x86-64 Linux CPU for the primary performance baseline. Measure Windows
Native separately if reporting Windows support, with its own CPU, compiler,
and runtime metadata. Retain raw samples and report the environment and
fixture identity for each row. Keep private captures outside the public
benchmark input set.
