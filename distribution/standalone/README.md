# Zynum

Zynum is a Zig numerical library for CPU workloads. The Zig package
provides typed BLAS, LAPACK and sparse operations. C and Fortran consumers
can link the BLAS compatibility library. The CPU C library exposes
matrix multiplication, periodic grid operations, generalized definite
eigensolves, and F64 Chebyshev series and raw moments through a versioned C
interface with caller-owned workspace.

## Quick start

Use Zig 0.17.1 from the extracted source root. The following commands use
external build caches and run a contract check and a small matrix product.

```sh
build_root=$(mktemp -d)
export ZIG_LOCAL_CACHE_DIR="$build_root/zig-local"
export ZIG_GLOBAL_CACHE_DIR="$build_root/zig-global"
zig build test -Dcpu=baseline -Doptimize=ReleaseSafe
zig build example --release=fast
```

The [Zig example](examples/zig/README.md) can also be built as a separate
consumer. For C11 or C++20, follow the [CPU SDK installation](#cpu-c-interface)
to install the headers and library.

To install the optional CBLAS and Fortran compatibility libraries and
headers, run the following command. On macOS, this step requires Python 3
on PATH to repack the static archive.

```sh
zig build install-libraries --release=fast --prefix "$build_root/install"
```

See the [standalone documentation](docs/README.md) for the package layout
and the [contributor guide](CONTRIBUTING.md) for the verification commands.

The default CPU dispatch selects an available kernel at runtime. Use
`-Dcpu=native -Ddispatch=specialized` to target the local CPU explicitly.

Both Zig profiles expose `zynum.dense` for matrix products and generalized
eigensolves, `zynum.grid` for the periodic Laplacian and Poisson solve,
`zynum.spectral.chebyshev` for series and moments, and `zynum.execution`
for contexts and resources. Applications supply their execution context and
scratch budget. Pass `.compatibility = false` when selecting the Zig dependency
to build the domain API on its own. The default profile also supplies the BLAS,
LAPACK and sparse facades and the `install-libraries` step.

```sh
zig build test -Dcompatibility=false -Dcpu=baseline -Doptimize=ReleaseSafe
zig build example -Dcompatibility=false --release=fast
```

## CPU dispatch and arithmetic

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

Asymmetric F64 Chebyshev shifts can use bounded integer-significand
arithmetic on x86-64 Linux GNU LLVM builds. The product and subtraction
round separately to binary128 before conversion of the state to F64.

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

- `grid.periodicPoissonRequirementsF64` gives the workspace extent for
  `grid.periodicPoissonF64`. The solve uses the negative periodic Laplacian, imposes
  a zero-mean solution, and publishes the solution after verifying the
  residual against the supplied right-hand side. Check `report.stop_reason`
  for convergence. The flat grid varies `shape[2]` fastest, and `inv_h2`
  follows the order of `shape`.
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
zig build --build-file interfaces/production/public/cpu/build.zig \
  -Dexplicit-core=true -Doptimize=ReleaseFast --prefix "$build_root/cpu"
```

`-Dexplicit-core=true` selects the explicit-resource profile from this
source package. The CPU C library runs synchronously with caller-owned workspace.

Include `<zynum/cpu.h>` for the full API or choose `<zynum/dense.h>`,
`<zynum/grid.h>`, and `<zynum/spectral.h>` individually. Link `zynum_cpu`.
Matrix and buffer views count elements. A `zynum_workspace_v1` counts bytes
and the running call borrows its storage exclusively. GEMM and the periodic
Laplacian return a status directly. Eigensolves, Poisson, and Chebyshev return
reports with operation-specific diagnostics. The
[installed-consumer fixture](interfaces/production/public/cpu/consumer.c)
exercises all 15 operations and their rejection paths.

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

For a Chebyshev series or raw moments, use
`zynum_spectral_chebyshev_requirements_f64_v1` with the operation kind,
input panel dimensions and number of orders, including order zero. Then
call `zynum_spectral_chebyshev_series_f64_v1` or
`zynum_spectral_chebyshev_moments_f64_v1` with the queried workspace and
a finite increasing interval. The series takes one coefficient per order
and returns an output panel of the input shape. The moments output has one
row per order and one column per input column. Its entries are the raw
inner products of each input column with its corresponding Chebyshev term.

The callback applies the original unscaled operator synchronously to
borrowed compact panels. Return zero after writing every logical cell.
An empty callback view has a null data pointer. A completed series invokes
the callback once per order above zero, including with an empty panel.
Moments skip callbacks when there are zero columns. With zero rows and
positive columns, moments still run the callbacks and publish zero moments.
Only a completed call publishes output. On callback failure, the result
carries the callback's nonzero status and progress.

Use
[`package_linux.py`](interfaces/production/public/cpu/package_linux.py)
to create a reproducible archive from an x86-64 GNU/Linux ELF CPU C library
installation. The tool uses Python 3 and GNU binutils and accepts the
SHA-256 of the build input manifest.

On Windows x86-64, build a fresh CPU C library installation with
`-Dstrip=true`.

```powershell
$work = Join-Path $env:TEMP ("zynum-cpu-" + [Guid]::NewGuid().ToString("N"))
$prefix = Join-Path $work "install"
$env:ZIG_LOCAL_CACHE_DIR = Join-Path $work "zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = Join-Path $work "zig-global"
zig build --build-file interfaces/production/public/cpu/build.zig `
  -Dtarget=x86_64-windows-gnu -Dexplicit-core=true -Doptimize=ReleaseFast -Dstrip=true --prefix $prefix
```

Use [`package_windows.py`](interfaces/production/public/cpu/package_windows.py)
with Python 3, Zig and GNU binutils with AMD64 COFF support. WSL GNU binutils
can package the Windows installation. Set `install` to the mounted install
path and `manifest_sha256` to the SHA-256 of its source manifest.

```sh
python3 interfaces/production/public/cpu/package_windows.py \
  --prefix "$install" --source-sha256 "$manifest_sha256" \
  --output zynum-cpu-windows-x86_64.zip
```

The ZIP contains the shared library, its import library, the normalized static
library, headers, license notices and checksums. The tool rebuilds the static
archive with relative member names, removes remaining debug sections and
scans the payload for local paths.
