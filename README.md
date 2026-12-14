# Zynum

Numerical computing in Zig. Use a dense or sparse matrix, an FFT, a
stencil or your own function as an operator. Build a polynomial filter
or a Krylov solve around it without forming an explicit matrix.

**[Get started](#quick-start) · [Choose a CPU API](#cpu-interfaces) · [Write an operator](#operator-patterns) · [Run on a GPU](docs/gpu.md) · [Measure performance](#performance) · [All guides](docs/README.md)**

The CPU library builds with Zig 0.17.1. It has no Rust, MPI, GPU toolkit
or external numerical library dependency. The optional GPU module uses
Zig kernels and an explicit driver session. Select your precision, device,
memory budget and workspace at the call site.

The numerical kernels are written in Zig. The GNU/Linux x86-64 static
archives include a stack probe from the Zig compiler runtime. C and
Fortran consumers, reference programs and comparison libraries run
separately from the numerical implementation.

## Quick start

From the package root, run the matrix product and then the
[operator example](examples/operator_patterns.zig). The second example
composes a Chebyshev series, compares it with Horner evaluation and
checks transforms and a periodic solve.

```sh
zig build example --release=fast
zig build example-patterns -Dcompatibility=false --release=fast
zig build test -Dcpu=baseline -Doptimize=ReleaseSafe
```

The [standalone Zig application](examples/zig/README.md) has a complete
dependency manifest. To use Zynum in your own build, point its
`zynum` dependency at the extracted package or pin a reviewed revision.
Import the module on your executable.

```zig
const dep = b.dependency("zynum", .{
    .target = target,
    .optimize = optimize,
    .dispatch = "dynamic",
    .compatibility = false,
});
exe.root_module.addImport("zynum", dep.module("zynum"));
```

Set dispatch explicitly when passing a resolved target to a dependency.
Zig forwards its CPU selection too, so automatic mode can specialize
the library for that CPU. Dynamic mode builds a baseline module and
selects supported BLAS kernels at runtime.

## GPU execution

On Linux with a compatible NVIDIA driver and an SM 80 or newer GPU, run
the [three-site chain](examples/gpu_chebyshev.zig) and the device tests.

```sh
zig build example-gpu -Doptimize=fast
zig build test-gpu -Doptimize=fast
```

The example evaluates `p(A) x` with a CSR plan and checks the result
`[4, 6, 4]`. The [GPU guide](docs/gpu.md) covers F32 and F64 GEMM,
sparse products, batched Cholesky and symmetric eigenproblems, complex
FFTs, periodic Poisson and composable actions. It lists size limits,
ordering guarantees, status handling and hardware-free checks. Device
work stays on the selected stream. No CPU fallback is performed.

## Performance

Start with the [sequence benchmark](#numerical-sequence-benchmark),
[CPU peer comparisons](#cpu-peer-comparisons) or [GPU benchmarks](docs/gpu-benchmark.md).
The CPU SDK and GPU API expose different contracts. Compare matching
precisions, solver policies, validation work and data placement. Test
both contiguous and padded layouts. No performance guarantee applies
across all devices and problem sizes.

Earlier [BLAS data](https://github.com/kaix-huang/Zynum/tree/68dedd42076024dfc46980519ec48763075be49c/bench)
and [reports](https://github.com/kaix-huang/Zynum/tree/68dedd42076024dfc46980519ec48763075be49c/docs)
describe the earlier public revision. See the [changelog](CHANGELOG.md)
for the scope of this beta.

## CPU interfaces

The default profile includes BLAS, LAPACK and sparse compatibility
modules. Both profiles provide the domain API. C11 and C++20 applications
can install the CPU SDK with versioned descriptors and caller-owned
workspace.

| Workload | Scalar types | Zig entry point | C interface |
| --- | --- | --- | --- |
| BLAS | Vary by routine | `zynum.blas` in the default profile | Separate CBLAS and Fortran BLAS interfaces |
| LAPACK and sparse operations | Vary by routine | `zynum.lapack` and `zynum.sparse` in the default profile | Zig only |
| Matrix products | F64, C128 | `zynum.dense` | `<zynum/dense.h>` |
| Generalized definite eigensolves | F64 symmetric, C128 Hermitian | `zynum.eigensolver` | `<zynum/dense.h>` |
| Real and complex FFTs | F32 and F64 components | [`zynum.fft`](#fourier-transforms) | [`<zynum/fourier.h>`](#reusable-c-transforms) for native plans of rank 1–3 |
| Periodic Laplacian and iterative Poisson | F64 | `zynum.grid`, `zynum.poisson` | `<zynum/grid.h>` |
| Direct periodic Poisson | F64 | [`zynum.poisson.FourierPlanF64`](#periodic-poisson) | `<zynum/fourier.h>` |
| Composable operators and polynomial expansions | F32, F64, C64, C128 | [`zynum.patterns.Operator`](#operator-patterns) | Zig only |
| Matrix-free Lanczos and BiCGStab | F32, F64, C64, C128 | [Krylov methods](#krylov-methods) on any compatible operator | Zig only |
| Interval Chebyshev series and raw moments | F64 | `zynum.patterns.chebyshev` | `<zynum/spectral.h>` |

| Caller | Build profile |
| --- | --- |
| Zig application using the domain API and typed BLAS, LAPACK or sparse facades | Default Zig profile |
| Zig application using the domain API with caller-selected resources | Explicit-only Zig profile with `.compatibility = false` |
| CBLAS or GNU Fortran BLAS caller | Default Zig profile with `zig build install-libraries` |
| C11 or C++20 caller using versioned descriptors | [CPU SDK](#cpu-c-interface) with `-Dexplicit-core=true` |

The typed Zig BLAS interface validates views and overlap before passing
structured operands to the numerical kernels. The CBLAS and Fortran BLAS
adapters pass pointers and strides to the same kernels using their published
calling conventions.

The default profile also exports the dependency modules `zynum-blas`,
`zynum-lapack`, and `zynum-sparse`. With `.compatibility = false`, use
`zynum` for the entire domain API, including execution resources. For C11
or C++20, follow the [CPU SDK installation](#cpu-c-interface), whose build
selects the ABI module.

With the default compatibility profile, both `zig build` and
`zig build install-libraries` install CBLAS and Fortran libraries,
headers, the Fortran module source and pkg-config metadata. On macOS
this step requires Python 3 on PATH to repack the static archive.

```sh
build_root=$(mktemp -d)
zig build install-libraries --release=fast --prefix "$build_root/install"
```

See the [standalone documentation](docs/README.md) for the package layout
and the [contributor guide](CONTRIBUTING.md) for the verification commands.

The default CPU dispatch selects an available kernel at runtime. Use
`-Dcpu=native -Ddispatch=specialized` to target the local CPU explicitly.
Dispatch coverage varies by operation. Native FFTs are compiled for
the selected target. BLAS uses runtime dispatch for selected kernels.

Use `zynum.execution` to provide a context and scratch budget. The
standalone example and contract also run with the explicit-only profile.

```sh
zig build test -Dcompatibility=false -Dcpu=baseline -Doptimize=ReleaseSafe
zig build example -Dcompatibility=false --release=fast
```

For release validation on x86-64 GNU/Linux or Windows GNU, exercise
both profiles in Debug, ReleaseSafe and ReleaseFast. Use
`-Dcpu=baseline -Ddispatch=dynamic` to match the dynamic-dispatch
matrix in the [standalone workflow](.github/workflows/ci.yml). The
Arm workflow exercises the default dispatch separately.

## Operator patterns

An `Operator(T)` maps one length-n vector to another. The callback can
apply a dense or sparse matrix, evaluate a stencil, run an FFT or call
your own code. It receives a typed state pointer, read-only input,
writable output and scratch. Write every output element before returning
success.

For a linear action with spectrum in [0, 4], map the spectrum to [-1, 1]
and apply the second Chebyshev polynomial.

```zig
const Op = zynum.patterns.Operator(f64);
const a = Op.fromCallback(Diagonal, &diagonal, 3, 0, Diagonal.multiply);
const scaled = Op.affine(&a, 0.5, -1);
const filter = Op.scaledChebyshev(&scaled, &.{ 0, 0, 1 });
const required = try filter.workspaceElements();
try filter.apply(&context, &input, &output, scratch[0..required]);
```

The [runnable example](examples/operator_patterns.zig) checks this result
against `Op.polynomial(&a, &.{ 1, -2, 0.5 })`, rotates a vector and uses
two FFTs to reverse a signal.

| Constructor | Action on x |
| --- | --- |
| `compose(n, actions)` | Apply each action in array order. An empty sequence returns x. |
| `power(&a, k)` | Apply a repeatedly. Zero applications return x. |
| `affine(&a, s, b)` | s a(x) + b x |
| `linearCombination(&a, s, &b, t)` | s a(x) + t b(x), evaluated left to right |
| `polynomial(&a, c)` | Evaluate ∑ cₖ Aᵏ x with Horner's method. |
| `scaledChebyshev(&a, c)` | Evaluate ∑ cₖ Tₖ(A) x. The caller supplies the scaled action. |

Both polynomial forms assume a fixed linear action. Coefficients start
with the full constant term. A zero branch weight skips the associated
action. For the interval-based F64 interface, `patterns.chebyshev` and
`spectral.chebyshev` refer to the same API.

The panel calls `series` and `moments` use widened arithmetic by default.
On x86-64 and AArch64, Zig callers can select `seriesNativeF64` and
`momentsNativeF64` with the same arguments, callback and workspace.
These use binary64 for interval parameters, recurrence and products.
Moment reductions use compensated sums. With cancellation or a narrow
interval the two modes can give materially different answers. Native
calls can also overflow on intermediate values. Use nearest rounding,
masked exceptions and gradual underflow and preserve these controls in
the callback. A numerical failure leaves the destination unchanged.
The C SDK offers the same explicit choice through
[`<zynum/spectral.h>`](#chebyshev-arithmetic-in-c).

Keep the descriptors, arrays, coefficients, state and underlying data
alive while the pattern is in use. Input, output, context and scratch
must be disjoint. Size scratch in elements of T. The outer call admits
one operation and only publishes a finite result after success. It can
modify used scratch and cannot undo callback side effects. The caller
is responsible for storage reached indirectly through callback state
and for separate context operations started by the callback. Sizing
rejects cycles and active graphs exceeding 64 levels or 65,536 visits.

Keep gradual underflow enabled and preserve the calling thread's
floating-point controls in callbacks. A flushed residual can appear to
be zero. The vector patterns and the direct Poisson solver reject
flush-to-zero or input flushing on x86-64 and AArch64 with
`error.UnsupportedFloatingPointMode`. They leave the controls unchanged.

### Krylov methods

The same operator can drive two iterative algorithms. Supply a fixed
linear action and disjoint scratch for the entire call. Both methods
run all nested actions in a single context operation.

* Use `a.lanczosWorkspace(max_order)` for the required number of vector
  elements and real scalars. Pass both buffers to `a.lanczos` with a
  nonzero starting vector and a Hermitian action. The returned minimum
  and maximum are Ritz estimates. The probe can miss eigenspaces. Inspect
  the status, order, changes and residual before using the estimates.
* Use `a.bicgstabWorkspace(right)` for the total number of vector elements.
  A fixed right preconditioner applies an approximate inverse. Pass
  `null` to omit it. BiCGStab checks the true residual before publishing
  an iterate. An iteration limit or breakdown can publish a partial
  solution. Errors leave the destination unchanged.

For a diagonal action with entries 1, 2 and 3, a linear polynomial can
approximate its inverse. The [example](examples/operator_patterns.zig)
checks the resulting solution and both Ritz estimates.

```zig
const right = Op.polynomial(&a, &.{ 4.0 / 3.0, -1.0 / 3.0 });
const count = try a.bicgstabWorkspace(&right);
const report = try a.bicgstab(&context, &.{ 1, 4, 9 }, &x, .{
    .max_iterations = 6,
    .relative_tolerance = 1e-12,
    .preconditioner = &right,
}, scratch[0..count]);
if (report.status != .converged) return error.IterativeSolveFailed;
```

## Fourier transforms

Forward transforms use the negative exponential. Both directions are
unnormalized. A round trip gives the input multiplied by the total
number of points. `ComplexF32` holds two f32 components and `ComplexF64`
holds two f64 components.

- Choose `fft.NativePlan(C)` for a reusable complex transform and
  `fft.NativeTensorPlan(C)` for multidimensional real or complex data.
  Each dimension must be positive with prime factors at most 13.
  Length one is valid. Unsupported factors give `error.UnsupportedFactor`.
- Choose `fft.ComplexPlan`, `fft.RealPlan`, `fft.TensorPlan` or
  `fft.VolumePlan` for widened arithmetic and arbitrary positive axis
  lengths. Query workspace in `fft.WorkspaceScalar(C)` elements.

For a native plan of length n, supply `tableLength(n)` complex elements
to `init` and `workspaceLength()` elements to `execute`. The table uses
n − 1 elements. The checked call uses n scratch elements and permits
an exact in-place transform. For a tensor, query `requirements(shape)`.
The last axis varies fastest. A real forward transform shortens that
dimension from n to floor(n/2) + 1. Supply a Hermitian half spectrum to
`backwardReal`. It treats the row DC and any Nyquist component as real
after transforming the outer dimensions.

Checked calls reject nonfinite inputs and results before publishing.
Keep full input, output and workspace slices disjoint, including unused
tails. For an in-place complex transform, pass the same full slice twice.
`executeIeee` writes a complex result directly to a disjoint destination
and allows IEEE infinities and NaNs. It still checks extents and
aliasing. It needs no scratch in 1D and `ieee_workspace_elements`
for a tensor. Keep borrowed shapes and tables immutable. Concurrent
executions need separate outputs and workspaces.

## Periodic Poisson

Both solvers discretize the negative periodic Laplacian on a rectangular
3D grid with the last axis varying fastest. Supply three inverse squared
grid spacings in axis order. Choose the treatment of the constant mode
that matches your equation.

- `poisson.periodicPoissonF64` and `poisson.periodicPoissonWithInitialF64`
  check the residual against the supplied right-hand side. The latter
  accepts a warm start. These calls are also available under `grid`.
- `poisson.FourierPlanF64` solves −Δu = f − mean(f) with zero mean
  to working precision. A constant source therefore gives zero.
  It supports the same dimensions as a native FFT. Reuse the plan
  for multiple sources on the same grid and spacings.

Use `requirements(shape)` to size the persistent complex table, real
multipliers and per-call real grid and complex lines. Keep all buffers,
the plan itself and the context disjoint. The direct solver recomputes
the residual with a real-space stencil. It publishes only if the L2 norm is at most the
larger of the absolute tolerance and the relative tolerance times the
projected source norm. Check `report.status` for `.converged` before
reading the solution. A `.residual_rejected` report preserves the
destination and includes both the measured and requested bounds.
For very small signals or close decisions the solver compares squared
norms in binary128. It preserves the small contributions of anisotropic
directions through cancellation. A positive magnitude too small for
binary64 is reported as the smallest positive subnormal. Rounded
residual and tolerance fields can tie even on rejection. Use the status
for the decision and run with gradual underflow enabled.
See [the periodic example](examples/operator_patterns.zig).

## CPU dispatch and arithmetic

For the BLAS compatibility library, set `ZYNUM_MAXIMUM_THREADS` to a
positive integer before the first call to limit parallelism. Set it
to `1` when outer parallelism owns the cores. Dynamic builds also
accept `ZYNUM_MAX_ISA` to cap instruction set selection. Both environment
settings are cached. A new process is the simplest way to compare limits.
Explicit execution contexts use the resources their callers provide.

Before unloading the BLAS shared library, stop new submissions and
wait for all calls to return. Use `zynum_blas_shutdown()` from
`<zynum/blas/blas.h>` to release the calling thread's caches and shut down
shared helpers. Arrange cleanup on each thread that retains caches
before unloading. The shutdown call cannot synchronize other callers.

Dynamic x86-64 builds can use ordered hardware fused multiply-add for
explicit F64 NN, TN, and NT products through both the Zig and C interfaces. The dispatch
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

The C128 QL solver uses round-to-nearest-even binary128
multiplication in Cholesky factorization, scaling before tridiagonal
reduction, phase expansion and reflector replay, and in the dense metric
transform and eigenvector recovery for A x = λ B x. This arithmetic is
used on x86-64 Linux and Windows GNU LLVM builds with default floating-point
controls.

On those builds, a default C128 QL call can return nonfinite_arithmetic
with zero QL iterations when the transformed spectrum exceeds the F64
range by a proven bound. Explicit iteration limits keep their precedence.

The F64 periodic solver skips arithmetic on projected entries when the
wide correction is guaranteed to round back to the original entry. This
path is available on x86-64 Linux and Windows GNU LLVM builds with default
floating-point controls.

On the same targets, F64 norms add nonnegative squares in input
order, rounding each addition once to binary128. Local F64 BiCGSTAB
can reuse a residual norm while that residual is unchanged. Supplying
a reduction or agreement callback preserves every callback phase.

Asymmetric F64 Chebyshev shifts can use bounded integer-significand
arithmetic on x86-64 Linux GNU LLVM builds. The product and subtraction
round separately to binary128 before conversion of the state to F64.

Chebyshev series initialization uses an exact widened product for normal
F64 operands. A signed-zero coefficient can leave a normal accumulator
unchanged after the callback and recurrence state have completed. Signed-zero
and subnormal states retain the original accumulation, and every declared
order retains its callback and failure checks.

## Linux CBLAS and Fortran examples

Run these commands from the unpacked source root after `install-libraries`.
They use a C11 compiler, GNU Fortran, the GNU linker and `pkg-config`.
Set `prefix` to the current install directory. The example executables
use an ELF runpath relative to their location, so the whole prefix can
move together.

```sh
prefix="$build_root/install"
module_dir=$(mktemp -d)
mkdir -p "$prefix/bin"

PKG_CONFIG_PATH="$prefix/lib/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" \
  pkg-config --modversion zynum_blas

cc -std=c11 -I"$prefix/include" examples/cblas/dgemm.c \
  -L"$prefix/lib" -lzynum_blas '-Wl,-rpath,$ORIGIN/../lib' \
  -o "$prefix/bin/cblas-dgemm"

gfortran -c "$prefix/include/zynum/blas/blas.f90" \
  -J"$module_dir" -o "$module_dir/blas.o"
gfortran -I"$module_dir" examples/fortran/dgemm.f90 "$module_dir/blas.o" \
  -L"$prefix/lib" -lzynum_blas '-Wl,-rpath,$ORIGIN/../lib' \
  -o "$prefix/bin/fortran-dgemm"

"$prefix/bin/cblas-dgemm"
"$prefix/bin/fortran-dgemm"
```

For static Zynum linkage on GNU/Linux x86-64, replace the shared-library
and runpath flags in both link commands with
`"$prefix/lib/libzynum_blas.a" -lm -pthread`.

## Windows CBLAS example

On Windows x86-64, use PowerShell from the extracted source directory to build the
compatibility libraries and compile the CBLAS example. The installed import
library is under `lib` and the DLL is under `bin`. Copy the DLL beside the
executable so the example can run from its own directory.

```powershell
$work = Join-Path $env:TEMP ("zynum-" + [Guid]::NewGuid().ToString("N"))
$prefix = Join-Path $work "install"
$env:ZIG_LOCAL_CACHE_DIR = Join-Path $work "zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = Join-Path $work "zig-global"
zig build install-libraries -Dtarget=x86_64-windows-gnu --release=fast --prefix $prefix
zig cc -target x86_64-windows-gnu -std=c11 -I "$prefix/include" `
  examples/cblas/dgemm.c "$prefix/lib/zynum_blas.lib" -o "$work/dgemm.exe"
Copy-Item -LiteralPath "$prefix/bin/zynum_blas.dll" -Destination $work
& "$work/dgemm.exe"
```

For static linkage, pass `$prefix/lib/static/zynum_blas.lib` to `zig cc` in
place of the import library.

## Zig domain operations

Create `zynum.execution.SerialResources` with your allocator and scratch
budget and borrow it through `initContext`. Keep the context and resource owner at stable
addresses until the context closes. Each call borrows its inputs, outputs,
workspace and report until return. Keep the report disjoint from the data and
workspace.

For optional CPU concurrency, pass your `std.Io`, allocator, byte budget,
and total task limit to `zynum.execution.ConcurrentResources.init`.
The limit includes the calling thread and accepts values from 1 through 64.
Keep the supplied scheduler alive until all borrowing contexts have closed.
Use `std.Io.Threaded` or a scheduler that supports concurrent groups, futexes,
and cancellation protection. The scheduler owns its workers and their
allocations. Each task uses its executing thread's floating-point controls,
and worker exception flags stay on their own threads. Use consistent controls
on participating threads when the numerical result depends on them.
Numerical batches return only after their tasks finish. When the scheduler
cannot admit the batch, the call returns `error.ProviderRejected` before
any task runs. An overlapping submission on the same owner returns
`error.ProviderBusy`.

- `grid.periodicLaplacianF64` applies the periodic stencil to a flat grid with
  `shape[2]` varying fastest. On targets with SIMD support, each task computes
  consecutive interior points in full vectors and handles periodic endpoints
  and partial vectors individually. Both paths use the same binary64 arithmetic
  and accumulate axes in order.
- `grid.periodicPoissonRequirementsF64` gives the workspace extent for
  `grid.periodicPoissonF64`. The solve uses the negative periodic Laplacian, imposes
  a zero-mean solution, and publishes the solution after verifying the
  residual against the supplied right-hand side. Check `report.stop_reason`
  for convergence. The flat grid varies `shape[2]` fastest, and `inv_h2`
  follows the order of `shape`.
- For repeated solves, pass the previous solution to
  `grid.periodicPoissonWithInitialF64` using the same workspace requirements.
  The solver projects the supplied initial grid to zero mean. Use the same
  full slice for the initial and solution arguments to update it in place
  after the residual check succeeds.
- `dense.generalizedEigen.symmetricF64` and `dense.generalizedEigen.hermitianC128` take a full symmetric or
  Hermitian matrix and a positive-definite metric. They obtain temporary
  storage from the selected resources and publish ascending eigenvalues and
  column-wise eigenvectors on convergence. Inspect the returned status.
- `dense.generalizedEigen.symmetricF64Ql` uses real Householder reduction and implicit
  shifted QL for the symmetric-definite problem. Set `max_iterations`
  to bound QL steps. The default budget is 30 times the order, and the
  result reports the iterations performed. The call publishes after
  checking the original problem's residual and metric orthogonality.
- `dense.generalizedEigen.hermitianC128Ql` solves the same Hermitian-definite problem with
  binary128 Householder reduction and shifted QL iteration. The argument
  `max_iterations` bounds QL steps and defaults to 30 times the order.
- Zig callers can opt in to `eigensolver.hermitianC128QlCertified`.
  It tries binary64 QL and checks normwise residuals, metric
  orthogonality, separation, order and signs. Read `path` to see
  `.certified_binary64` or `.binary128`. An inconclusive trial uses
  widened QL. The iteration count covers the returned solve only.
  For orders up to 128 with the default iteration budget, tiny
  off-diagonal components can be admitted with an absolute underflow
  allowance in the residual and orthogonality bounds. The checks use
  the original matrices. A repeated or unresolved eigenvalue still
  selects the widened solver.
  Small eigenvalues can have weaker relative accuracy, and individual
  eigenvectors are sensitive to spectral gaps. Prefer the widened
  default when relative accuracy of small eigenvalues matters.
- `dense.generalizedEigen.symmetricF64Workspace` and `dense.generalizedEigen.hermitianC128Workspace` return the
  byte count and alignment of the scratch lease required from the provider.
- `spectral.chebyshev.series` evaluates a Chebyshev series and `spectral.chebyshev.moments`
  computes unnormalized moments over a finite interval. Use
  `spectral.chebyshev.workspaceElements` to size caller-owned workspace. The supplied
  callback applies the original unscaled operator synchronously and fills
  every logical output element. Keep callback storage live, accept empty
  panel views, and follow the output view's leading dimension. A failing callback
  returns its error and preserves the logical output.

Eigen and spectral operations use `ConstColumnMajorMatrix(T)` and
`ColumnMajorMatrix(T)` with native-width dimensions and a leading dimension
measured in elements. Buffers may include padding between columns.

## Numerical sequence benchmark

Run the [numerical sequence](examples/numerical_sequence.zig) from the unpacked
source root with the external Zig caches configured above.

```sh
zig build bench-sequence -Doptimize=ReleaseFast
```

The program writes CSV to standard output. Each case uses a synthetic periodic
grid and follows the public Zig interfaces through a Poisson solve, a stencil
application, block projections, a real generalized eigensolve, a basis update
and a Chebyshev series. It warms each case once and records three samples by
default. The CSV includes whole-sequence and stage times, caller workspace,
provider use, solver work and numerical error. Independent references check
the outputs on each run. The Fourier inputs exercise all three grid axes. The
checks include both block projections, eigenvector orthogonality, and the
spectral output.
The projection interval includes copying and mirroring the small matrices.
Setup and reference evaluation are outside the recorded intervals.

The default run covers grid edges 11 and 17. Select a single grid with
`--edge 11`, `--edge 17`, `--edge 32`, `--edge 56`, or `--edge 72`.
The 17, 32, 56, and 72 cases all use eight columns and a degree-15 series.
Every edge uses the same residual, projection, eigenpair, orthogonality, and
spectral accuracy checks. Larger grids reserve more space for the caller's
work buffers and the explicit serial provider.

```sh
zig build bench-sequence -Doptimize=ReleaseFast -- --edge 56 --samples 1
zig build bench-sequence -Doptimize=ReleaseFast -- --edge 72 --verify-only
```

`--samples` sets the positive number of recorded samples per case after one
warm-up. Use `--verify-only` for one correctness run per case with zero timing
fields. Omit `--samples` when using `--verify-only`.

Compare runs with the same compiler, inputs, thread policy and CPU dispatch.
Add `-Dcpu=baseline -Ddispatch=specialized` to choose the fixed baseline.
Use fresh processes and retain the samples alongside the numerical columns.

## CPU C interface

```sh
build_root=$(mktemp -d)
prefix="$build_root/cpu"
zig build --build-file interfaces/production/public/cpu/build.zig \
  -Dexplicit-core=true -Doptimize=ReleaseFast --prefix "$prefix"
```

`-Dexplicit-core=true` selects the explicit-resource profile from this
source package. The CPU C library runs synchronously with caller-owned workspace.

Building the x86-64 GNU/Linux CPU SDK requires GNU `objcopy`. Static and
shared builds use the same Zig software implementation of binary128
arithmetic. The static library binds those helpers locally so C and C++
programs can use their own compiler runtime. The SDK leaves the calling
thread's floating-point controls in place. Software binary128 operations
follow the rounding rules of the bundled Zig runtime.

Include `<zynum/cpu.h>` for the full API or choose `<zynum/dense.h>`,
`<zynum/grid.h>`, `<zynum/fourier.h>` and `<zynum/spectral.h>`
individually. Link `zynum_cpu`.
Matrix and buffer views count elements. A `zynum_workspace_v1` counts bytes
and the running call borrows its storage exclusively. GEMM and the periodic
Laplacian return a status directly. Eigensolves, Poisson, and Chebyshev return
reports with operation-specific diagnostics. The
[installed-consumer fixture](interfaces/production/public/cpu/consumer.c)
exercises all 24 entry points and their rejection paths.

### Reusable C transforms

For a line, pass `{1, 1, n}`. For a matrix, pass `{1, m, n}`. Each
positive dimension can contain prime factors up to 13. The table,
complex scratch, real-transform scratch and IEEE scratch counts all
refer to **complex elements** of the selected precision. Check the
query status before allocating. An example forward transform of a
four-element impulse follows.

```c
#include <zynum/fourier.h>

int main(void) {
    const zynum_fourier_shape_v1 shape = {1, 1, 4};
    zynum_fft_size_v1 size = zynum_fft_requirements_v1(shape, ZYNUM_FFT_C128);
    if (size.status != ZYNUM_STATUS_OK) return 1;

    zynum_complex_f64_v1 table[4], scratch[8], spectrum[4];
    const zynum_complex_f64_v1 samples[4] = {{1.0, 0.0}};
    if (size.table_elements > 4 || size.complex_workspace_elements > 8) return 2;
    zynum_fft_plan_v1 plan = zynum_fft_init_v1(
        shape, ZYNUM_FFT_C128, (zynum_buffer_view_v1){table, 4});
    if (plan.status != ZYNUM_STATUS_OK) return 3;

    zynum_status_v1 status = zynum_fft_execute_v1(
        plan, ZYNUM_FFT_FORWARD, (zynum_const_buffer_view_v1){samples, 4},
        (zynum_buffer_view_v1){spectrum, 4}, (zynum_buffer_view_v1){scratch, 8});
    if (status != ZYNUM_STATUS_OK) return 4;
    for (int i = 0; i < 4; ++i)
        if (spectrum[i].re != 1.0 || spectrum[i].im != 0.0) return 5;
    return 0;
}
```

Keep the plan and its tables alive and immutable. A plan can serve
concurrent calls with separate workspaces and destinations. No destroy
call is needed. Checked complex calls accept identical input and output
ranges. The two IEEE operations require distinct ranges and write
directly to the destination. See [Fourier transforms](#fourier-transforms)
for normalization and the real half-spectrum layout.

For a direct Poisson solve, query
`zynum_grid_fourier_requirements_f64_v1`, allocate its complex table and
`points` real multipliers, then call `zynum_grid_fourier_init_f64_v1`.
Pass separate RHS, solution and scratch grids of `points` doubles and
`line_elements` complex doubles to `zynum_grid_fourier_poisson_f64_v1`.
The RHS mean is projected out. Enable gradual underflow and check
`status` before reading the solution. A rejected residual sets
`has_residual` and preserves the destination.

### Iterative C Poisson solve

Call `zynum_grid_periodic_poisson_requirements_f64_v1` with the solve
options. On success, `points` is the required length of each grid in
`double` elements and `workspace_bytes` is sufficient at any byte alignment.
Use the same options with `zynum_grid_periodic_poisson_f64_v1`.
Set positive dimensions and finite positive inverse squared spacings, finite
nonnegative tolerances. A zero iteration cap is valid.
The two grids use contiguous storage with `nz` as the fastest axis. Keep the
full RHS, solution, and workspace ranges disjoint, including padding.

The solve uses the negative periodic Laplacian and publishes a zero-mean
solution only after convergence and verification against the original RHS.
A numerical stop leaves the solution unchanged and returns
`ZYNUM_STATUS_NUMERICAL_FAILURE` (12) with a
`ZYNUM_GRID_PERIODIC_POISSON_*` value in `termination_reason`. Read `residual_l2` and
`solution_mean` when `has_final == 1`. The iteration and operator-action
counts cover the iterative solver. The final verification is separate.

`zynum_grid_periodic_poisson_with_initial_f64_v1` uses the same requirements
query, options and report. Supply one finite initial value per grid point.
A guess that already meets the tolerance can converge with a zero iteration
cap. The initial buffer may share the RHS's read-only storage or exactly
match the declared solution range. Keep the initial range disjoint from the
workspace and preserve any output padding by declaring its full extent.

For `A x = λ B x`, use `zynum_dense_generalized_eigen_requirements_f64_v1`
or `zynum_dense_generalized_eigen_requirements_c128_v1` to obtain the
workspace size for a positive order representable in `int32_t`. The query
allows any byte alignment. Use the matching
`zynum_dense_generalized_eigen_f64_v1` or
`zynum_dense_generalized_eigen_c128_v1` with both triangles of each
finite, square column-major matrix. F64 mirrors must be bitwise equal and
C128 mirrors must be exact conjugates with real diagonals. B must be positive
definite. On success the solve writes ascending real eigenvalues and
B-orthonormal eigenvectors as columns. The read-only A and B buffers may
overlap. Keep both full output ranges and the full workspace range disjoint
from each other and both inputs, including padding.

Use `max_iterations = -1` for the default QL limit or `0` to allow no shifted
iterations. Values below `-1` return `ZYNUM_STATUS_INVALID_LENGTH`. A failed
solve preserves the outputs. Inspect `termination_reason` on
`ZYNUM_STATUS_NUMERICAL_FAILURE`. A positive `failing_pivot` is one-based.

### Chebyshev arithmetic in C

For a Chebyshev series or raw moments, use
`zynum_spectral_chebyshev_requirements_f64_v1` with the operation kind,
input panel dimensions and number of orders, including order zero. Then
call `zynum_spectral_chebyshev_series_f64_v1` or
`zynum_spectral_chebyshev_moments_f64_v1` with the queried workspace and
a finite increasing interval. The series takes one coefficient per order
and returns an output panel of the input shape. The moments output has one
row per order and one column per input column. Its entries are the raw
inner products of each input column with its corresponding Chebyshev term.

Both functions use widened intermediate arithmetic. On x86-64 and
AArch64, `zynum_spectral_chebyshev_series_native_f64_v1` and
`zynum_spectral_chebyshev_moments_native_f64_v1` use binary64 and
the same workspace query. Use round-to-nearest, masked exceptions and
gradual underflow. A narrow interval can overflow the reciprocal
half-width in binary64 even when the scaled operator has a finite
result. On numerical failure, the output stays unchanged. The caller
can explicitly retry with the widened variant if the operator is safe
to invoke again.

The callback applies the original unscaled operator synchronously to
borrowed compact panels. Return zero after writing every logical cell.
An empty callback view has a null data pointer. A completed series invokes
the callback once per order above zero, including with an empty panel.
Moments skip callbacks when there are zero columns. With zero rows and
positive columns, moments still run the callbacks and publish zero moments.
Only a completed call publishes output. On callback failure, the result
carries the callback's nonzero status and progress.

### Binary archives

For an x86-64 Linux SDK targeting GNU libc 2.31, select the baseline CPU
and dynamic dispatch. Use Zig 0.17.1, Python 3 and GNU binutils. Start in
the extracted standalone source root.

```sh
build_root=$(mktemp -d)
prefix="$build_root/install"
export ZIG_LOCAL_CACHE_DIR="$build_root/zig-local"
export ZIG_GLOBAL_CACHE_DIR="$build_root/zig-global"
sha256sum --strict --check SOURCE-SHA256SUMS
manifest_sha256=$(sha256sum SOURCE-SHA256SUMS | cut -d ' ' -f 1)
zig build --build-file interfaces/production/public/cpu/build.zig \
  -Dtarget=x86_64-linux-gnu.2.31 -Dcpu=baseline -Ddispatch=dynamic \
  -Dexplicit-core=true -Doptimize=ReleaseFast --prefix "$prefix"
python3 interfaces/production/public/cpu/package_linux.py \
  --prefix "$prefix" --source-sha256 "$manifest_sha256" \
  --output "$build_root/zynum-cpu-linux-x86_64.tar.gz"
```

On Windows x86-64, build a fresh CPU C library installation with
`-Dstrip=true`.

```powershell
$work = Join-Path $env:TEMP ("zynum-cpu-" + [Guid]::NewGuid().ToString("N"))
$prefix = Join-Path $work "install"
$env:ZIG_LOCAL_CACHE_DIR = Join-Path $work "zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = Join-Path $work "zig-global"
zig build --build-file interfaces/production/public/cpu/build.zig `
  -Dtarget=x86_64-windows-gnu -Dcpu=baseline -Ddispatch=dynamic `
  -Dexplicit-core=true -Doptimize=ReleaseFast -Dstrip=true --prefix $prefix
```

Use [`package_windows.py`](interfaces/production/public/cpu/package_windows.py)
with Python 3, Zig and GNU binutils with AMD64 COFF support. WSL GNU binutils
can package the Windows installation from the mounted standalone source
root. Set `install` to the mounted install path.

```sh
sha256sum --strict --check SOURCE-SHA256SUMS
manifest_sha256=$(sha256sum SOURCE-SHA256SUMS | cut -d ' ' -f 1)
python3 interfaces/production/public/cpu/package_windows.py \
  --prefix "$install" --source-sha256 "$manifest_sha256" \
  --output zynum-cpu-windows-x86_64.zip
```

The ZIP contains the shared library, its import library, the normalized static
library, headers, CMake configuration, license notices and checksums. The
tool rebuilds the static archive with relative member names, removes remaining
debug sections and scans the payload for local paths.

To verify reproducibility, extract the same source archive under two
different absolute paths. Run the target's build and package commands
with separate empty Zig caches and distinct install prefixes. Record the
compiler and packaging tool versions and use the same build options for
both runs. Compare the complete SDK archive hashes. If they differ,
inspect the member hashes in each archive's `SHA256SUMS` and the archive
metadata. `SOURCE.json` records the hash of `SOURCE-SHA256SUMS` for the
source used to build the SDK.

### CMake consumers

The Linux, macOS and Windows CPU SDKs install the `ZynumCPU` CMake package.
Set `CMAKE_PREFIX_PATH` to the directory containing the SDK's `include`
and `lib` directories, including after moving or extracting the SDK.
In your application's CMake project, request the component you need.

```cmake
find_package(ZynumCPU CONFIG REQUIRED COMPONENTS shared)
add_executable(example example.c)
target_compile_features(example PRIVATE c_std_11)
target_link_libraries(example PRIVATE ZynumCPU::shared)
```

Request `static` and link `ZynumCPU::static` to use the archive. Both
targets provide the installed header search path. The Linux static target
also supplies the system thread, math and loader dependencies. For a
Windows shared consumer, add the SDK's `bin` directory to the process's
DLL search path or deploy `zynum_cpu.dll` beside the executable.

The [installed-consumer project](interfaces/production/public/cpu/cmake-consumer/CMakeLists.txt)
uses CMake 3.22 or newer and checks static and shared linkage in both C11
and C++20. Run it from the extracted source root with `prefix` pointing
to the SDK and `build_root` to an external build directory.

```sh
interface=interfaces/production/public/cpu
cmake -S "$interface/cmake-consumer" -B "$build_root/consumer-build" \
  "-DCMAKE_PREFIX_PATH=$prefix"
cmake --build "$build_root/consumer-build"
ctest --test-dir "$build_root/consumer-build" --output-on-failure
```

On Windows, use a GNU-target compiler toolchain for the installed-consumer
project. The [Windows workflow](.github/workflows/ci.yml) shows how to
configure Ninja and Zig `cc` and `c++` for that target.

## CPU reference workloads

The C11 reference suite runs the installed CPU ABI against independent
numerical checks. It covers blocked real and complex products, full
symmetric and Hermitian generalized eigenproblems, periodic grid operators
and Poisson solves, and Chebyshev series and raw moments. Each fixture
uses caller-owned buffers, checks its numerical results, and validates
applicable padding and read-only storage. The suite records numerical
errors and performs no timing.

| Fixture | Reference checks |
| --- | --- |
| 12 GEMM cases, two coefficient choices per case | Direct dyadic products, including cancellation and transpose or adjoint cases |
| 12 generalized eigensolves and four rejection cases | Known eigenvalues, residuals, metric orthogonality and clustered eigenspaces |
| 11 periodic stencils and 11 Poisson solves, plus one incompatible right-hand side | Independent periodic indexing, residual and solution mean |
| 96 binary64 stencil cases across four rounding modes | Independent ordered arithmetic with bitwise comparison for values other than NaNs, periodic endpoints, partial vectors, and buffer guards |
| Related Poisson right-hand sides | Independent stencil residual against the same tolerance for cold start and reuse of the previous solution |
| 18 Chebyshev series and moment cases | Direct cosine evaluation and callback effects |

From the extracted source root, point `prefix` to the relocated CPU SDK
and use an external directory for the executable. Compile the reference with
`-frounding-math` so its arithmetic follows the active rounding mode.

```sh
reference=interfaces/production/public/cpu/reference
cc -std=c11 -O2 -fno-fast-math -ffp-contract=off -frounding-math -I"$prefix/include" \
  "$reference/main.c" "$reference/dense.c" "$reference/eigen.c" "$reference/grid_spectral.c" \
  "$prefix/lib/libzynum_cpu.a" -lm -ldl -pthread -o "$build_root/cpu-reference"
"$build_root/cpu-reference"
```

On native Windows GNU, point `$prefix` to the relocated SDK and `$work` to
an external directory.

```powershell
$reference = 'interfaces/production/public/cpu/reference'
$inputs = @('main.c', 'dense.c', 'eigen.c', 'grid_spectral.c') | ForEach-Object {
    Join-Path $reference $_
}
$exe = Join-Path $work 'cpu-reference.exe'
zig cc -target x86_64-windows-gnu -std=c11 -O2 -fno-fast-math -ffp-contract=off -frounding-math `
  -I (Join-Path $prefix 'include') @inputs (Join-Path $prefix 'lib/static/zynum_cpu.lib') -o $exe
& $exe
```

### OpenBLAS numerical preflight

On GNU/Linux, set `OPENBLAS_PREFIX` to an installed LP64 build that supplies
`cblas.h`, `lapacke.h` and `libopenblas.so`. Define
`ZYNUM_REFERENCE_OPENBLAS` to run the same matrix-product and eigensolver
fixtures through OpenBLAS. Each implementation is scored against the same
reference. The eigensolver copies its inputs for the destructive LAPACKE
calls and compares clustered eigenspaces independently of individual
vector phases.

```sh
cc -std=c11 -O2 -fno-fast-math -ffp-contract=off -frounding-math -DZYNUM_REFERENCE_OPENBLAS \
  -I"$prefix/include" -isystem "$OPENBLAS_PREFIX/include" \
  "$reference/main.c" "$reference/dense.c" "$reference/eigen.c" "$reference/grid_spectral.c" \
  "$prefix/lib/libzynum_cpu.a" "$OPENBLAS_PREFIX/lib/libopenblas.so" \
  "-Wl,-rpath,$OPENBLAS_PREFIX/lib" -lm -ldl -pthread -o "$build_root/cpu-reference-openblas"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$build_root/cpu-reference-openblas"
```

### CPU peer comparisons

The optional [peer consumer project](interfaces/production/public/cpu/peer-consumer/CMakeLists.txt)
builds against the installed shared CPU SDK on GNU/Linux. Select `dense`,
`poisson`, `fourier`, `spectral`, `spectral-native`, or a semicolon-separated set in
`ZYNUM_PEER_GROUPS`. Dense requires an LP64 OpenBLAS shared library with
CBLAS and LAPACKE entry points, spectral uses its CBLAS entry points, and
both Poisson groups use double-precision FFTW. The ordinary Zig and CPU SDK build
commands require neither peer.

| Workload | Case count | Peer and comparison |
| --- | --- | --- |
| GEMM | 12 | OpenBLAS CBLAS. Fixed batches use unit alpha, zero beta, and equal call counts. |
| Generalized eigensolves | 12 | OpenBLAS LAPACKE work drivers. One solve uses preallocated workspace. Input copies and numerical scoring occur outside the timed call. |
| Periodic Poisson | 7 | FFTW solves the same discrete operator. The independent checks cover residual, solution error and zero mean. Plans and workspace are reused, and the FFTW timed call includes the RHS copy. Two cases compare zero start and prior-solution reuse against the same direct FFTW solve for a related RHS. |
| Direct Fourier Poisson | 6 | Both solvers reuse plans and project the source mean. The FFTW plan uses `FFTW_MEASURE`. Timings exclude planning and include Zynum's built-in residual check. Independent checks cover both solutions and a second source on the same grid. |
| Chebyshev series and moments | 14 | An independent recurrence uses OpenBLAS vector operations. Both calls use the same input panel, coefficients and operator. The cases include a symmetric interval with a non-dyadic reciprocal half-width. Timing includes the callback and recurrence. |

Set `OPENBLAS_PREFIX` and `FFTW_PREFIX` to the peer installations. Set
`OPENBLAS_LIBRARY` and `FFTW_LIBRARY` to the shared library files chosen
by CMake. From the extracted source root, configure the optional project
with the moved SDK prefix.

```sh
peer_source=interfaces/production/public/cpu/peer-consumer
peer_build="$build_root/peer-consumer"
cc_path=$(command -v cc)
cmake -S "$peer_source" -B "$peer_build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$cc_path" -DCMAKE_PREFIX_PATH="$prefix" \
  '-DZYNUM_PEER_GROUPS=dense;poisson;fourier;spectral;spectral-native' \
  -DZYNUM_PEER_OPENBLAS_ROOT="$OPENBLAS_PREFIX" -DZYNUM_PEER_FFTW_ROOT="$FFTW_PREFIX"
cmake --build "$peer_build"
```

Choose a logical CPU in the current Linux affinity mask. With Python 3.11
or newer, run the four preflights below. The reports retain every worker
result and record the shared libraries resolved by the loader. For a
packaged SDK, the runner checks the library and source receipt checksums
and matches the source receipt to the supplied manifest. An unpackaged
installation's report records the library hash with unverified source binding.

```sh
cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
compare() {
  worker=$1
  backend=$2
  library=$3
  shift 3
  python3 -B "$peer_source/compare.py" --verify-only --cpu "$cpu" \
    --worker "$peer_build/zynum-$worker-peer" --sdk-library "$prefix/lib/libzynum_cpu.so" \
    --peer-backend "$backend" --peer-library "$library" --compiler "$cc_path" \
    --source-manifest SOURCE-SHA256SUMS --build-input "$peer_build/CMakeCache.txt" \
    --output "$build_root/$worker-preflight" "$@"
}
compare dense openblas "$OPENBLAS_LIBRARY" --group gemm:12 --group eigen:12
compare poisson fftw "$FFTW_LIBRARY" --group poisson:7
compare fourier fftw "$FFTW_LIBRARY" --group fourier:6
compare spectral openblas "$OPENBLAS_LIBRARY" --group spectral:14
compare spectral-native openblas "$OPENBLAS_LIBRARY" --group spectral-native:14
```

The default runner and `--verify-only` pass a zero sample count to each
worker. To collect timings, select `--measure` and provide
`--quiet-check /path/to/quiet_check.py`. The checker must exit successfully
and emit `{"quiet":true}` only when the machine has sufficient idle capacity.
The runner invokes it before and after each pair. It pins fresh processes
to the selected CPU, limits OpenBLAS to one thread, and alternates backend
order. Keep the machine quiet throughout the measurement and retain the
per-pair gate records. The output includes elapsed nanoseconds and calls
per sample, caller workspace, medians, p95 and matched process-pair ratios.

For a per-case performance gate add `--require-parity` to `--measure`.
Run the complete registered worker scope and omit `--case`. Each case
must match or beat the selected peer on **both** median and p95 time.
The runner keeps the paired samples, `aggregate/parity.csv` and
`aggregate/receipt.json` on a miss, records `parity-failed` and exits 3.
Only a timing run with every case passing this gate establishes parity
for that peer, input set and machine. The seven Poisson cases time the
iterative solver. The separate `fourier:6` group times the reusable
Fourier plan. The two spectral groups use the same 14 inputs and
independent accuracy checks. Compare their timings separately as they
use different intermediate precision.
Use a packaged SDK and its matching source manifest to record
`sdk_source_binding` as `package-manifest`.
