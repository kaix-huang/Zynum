# GPU execution

Zynum targets 64-bit Linux with libc, an NVIDIA driver providing
`libcuda.so.1` and compute capability 8.0 or newer. The tested device is an
A800 on x86-64 Linux. The kernels are written in Zig and compiled by LLVM.
Device errors are returned to the caller. There is no CPU fallback.

| Starting point | Interface |
| --- | --- |
| Existing CUDA context, stream and allocations | [Pass device addresses to a borrowed launch](#launch-on-an-existing-stream) |
| A standalone Zig program | [Open a device and use checked operations](#open-a-standalone-session) |
| A new numerical operation | [Kernel design and testing](../internals/gpu-kernels.md) |

## Choose a check

| Command | What it checks | Needs |
| --- | --- | --- |
| `zig build test-gpu-host test-gpu-bench` | Host contracts and benchmark oracles | Zig |
| `zig build test-gpu-image` | Every emitted PTX entry and its argument types | Zig |
| `zig build gpu-check gpu-bench-check -Dtarget=x86_64-linux-gnu.2.28 -Doptimize=ReleaseFast` | Linux test, example and benchmark binaries | Zig |
| `zig build test-gpu example-gpu -Doptimize=ReleaseFast` | PTX execution and a [three-site chain](../../examples/gpu_chebyshev.zig) | GPU |
| `zig build test-gpu-fatbin -Dgpu-sm=80 -Doptimize=ReleaseFast` | Compiled image and borrowed launches | GPU and CUDA toolkit |

See [GPU measurements](../performance/gpu.md) for workloads and timing boundaries.

## Choose an image

`zig build gpu-kernels` emits `zig-out/share/zynum/kernels.ptx` using Zig
alone. A compatible driver compiles this PTX on load.

`zig build gpu-fatbin -Dgpu-sm=80` packages a native cubin and SM 8.0 PTX as
`zig-out/share/zynum/kernels.fatbin`. This optional step runs `ptxas` and
`fatbinary` from the CUDA toolkit on the build host. Set `gpu-sm` to a target
supported by that toolkit. The dependency exports `zynum-gpu-ptx` and
`zynum-gpu-fatbin` as lazy paths. Use a trusted image from the matching
revision. The family marker alone cannot authenticate the code.

A session checks the image when it opens. Optional NN specializations can
use a compatible entry with the same precision and reduction order. TN, NT
and split NT need their own entries. A borrowed launch requires the exact
symbol. A failed launch is never retried.

To test an existing file, run `zig build test-gpu -- /absolute/path/kernels.fatbin`.
The same command accepts a `.cubin` file.

## Launch on an existing stream

Import `zynum-gpu`. Open `gpu.cuda.Driver` once and keep it alive. Make the
caller's CUDA context current on the calling thread. Bind a concrete stream
from that context and a module loaded into it. The following function queues
`y = 2x − y` for two disjoint contiguous arrays with at least `n` FP64 elements.

```zig
const std = @import("std");
const gpu = @import("zynum-gpu");
const cuda = gpu.cuda;

fn enqueueAxpby(binding: *cuda.Borrowed, x: cuda.Address, y: cuda.Address, n: u64) !void {
    if (n == 0) return;
    const name = "zynum_gpu_axpby_f64";
    const spec = comptime cuda.signature(name).?;
    const block_count = (n - 1) / spec.threads + 1;
    const blocks = std.math.cast(u32, block_count) orelse return error.InvalidLaunch;
    try binding.launch(name, .{ .grid = .{ blocks, 1, 1 }, .threads = spec.threads }, .{
        x, y, n, @as(f64, 2), @as(f64, -1),
    });
}
```

If you already own `module`, reuse it. Otherwise call
`cuda.loadModule(&driver.api, context, .{ .file = path })` with a
NUL-terminated path. Create the binding with
`var binding = try cuda.Borrowed.bind(&driver.api, context, stream, module);`
and reuse it for subsequent submissions. See the
[working consumer](../../test/gpu/device.zig) and the CUDA
[module](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html)
and [launch](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html)
contracts.

The [signature catalog](../../src/gpu/signature.zig) fixes the argument order,
widths and block size. The caller verifies addresses, lengths, strides,
non-overlap and grid coverage. A successful launch confirms submission.
For GEMM the binding checks the active strides and address ranges.
Aligned and single-warp entries require exactly one block per output tile.
Use the [GEMM plan](../../src/gpu/plan/gemm.zig) for tile sizes, alignment
and complete-panel requirements.

For the register GEMV entries, the binding also rejects a depth above 16
for `n_row` or 32 for `n_pair` and `n_quad`, an incompatible grid or an
unrepresentable offset. The [launch plan](../../src/gpu/plan/gemv.zig)
defines these specializations.
Keep the API, context, stream, module and allocations live until completion.
The binding never frees or synchronizes them. Only the module owner calls
`cuda.unloadModule` after retiring all uses.

## Ordered FP64 panel accumulation

A single launch combines two or three ordered AXPY updates of the same
packed output panel. Each input panel has the same positive row count
and width from 1 to 32. The
coefficients alternate by column, with parity restarting at each row.
The output starts with its existing value, then adds each term with
separately rounded FP64 multiplication and addition. Zero coefficients
still participate.

Use `zynum_panel_f64_ordered_axpy2` or `zynum_panel_f64_ordered_axpy3`
with a matching device image. Pass the two or three input addresses,
the output address, the row count and width, then one pair of finite
coefficients per input in even, odd order. All panels must be disjoint.
The [launch checks](../../src/gpu/plan/panel.zig) validate the grid,
coefficients and address ranges. With an older image, submit one
`zynum_panel_f64_axpy` operation per input in the same order.

## Open a standalone session

After [adding Zynum](README.md#add-a-dependency), use the
GPU module and matching device image from the same dependency. In your
`build.zig`, with a libc-linked executable `exe` and the dependency
`dep`, add both imports.

```zig
exe.root_module.addImport("zynum-gpu", dep.module("zynum-gpu"));
exe.root_module.addAnonymousImport("zynum-gpu-ptx", .{
    .root_source_file = dep.namedLazyPath("zynum-gpu-ptx"),
});
```

To use a precompiled image instead, omit the anonymous PTX import and set
`.image = .{ .file = path }` in place of `.ptx`. Supply exactly one image.

```zig
const gpu = @import("zynum-gpu");

var device: gpu.Device = .{};
var slots: [16]gpu.Slot = undefined;
try device.open(.{
    .ordinal = 0,
    .slots = &slots,
    .byte_limit = 16 * 1024 * 1024,
    .ptx = @embedFile("zynum-gpu-ptx"),
});
errdefer device.close() catch {};
const x = try device.alloc(f64, 3);
const y = try device.alloc(f64, 3);
try device.write(x, &.{ 1, 2, 3 });
try device.write(y, &.{ 4, 5, 6 });
try gpu.blas.axpby(f64, &device, 2, x, 1, y);
var result: [3]f64 = undefined;
try device.read(y, &result); // [6, 9, 12]
try device.close();
```

The ordinal indexes visible devices. Opening a session makes its context
current on the calling thread. Keep the device and slot table at stable
addresses on that thread. Close nested sessions in reverse order. If
another library changes the current context, restore it before using
or closing the session.

The byte limit covers buffers and plan data. Allow extra space for the
driver context, loaded code and JIT resources. Inspect usage with
`device.info()`. To launch on this session's stream, borrow its CUDA
objects with `device.borrowCuda()` and obtain addresses from
`device.region(T, buffer, count)`. [Working example](../../test/gpu/device.zig)

Operations enqueue on one ordered stream. A successful enqueue confirms
submission. Use `device.synchronize()` to wait and check completion.
Transfers, explicit frees and close also wait. Recycle slots with
`device.free(buffer)` or `plan.deinit(&device)` when reusing a session.
Closing the device releases outstanding allocations and invalidates all
handles from that session. Check asynchronous errors before using data.

## Choose the operation

Both real precisions, `f32` and `f64`, are available. Dimensions, strides
and batch distances count elements. Matrices are column-major. Use
separate buffers for inputs, outputs and workspace unless a routine
explicitly permits overlap.

| Operation | Entry point | Data and numerical contract |
| --- | --- | --- |
| Vector and matrix operations | [`gpu.blas`](../../src/gpu/ops/blas.zig) | AXPBY, diagonal products, [GEMV](#matrix-vector-products) and [GEMM](#matrix-products) |
| Cholesky | [`gpu.lapack.potrf` and `potrs`](#batched-cholesky-solves) | Batches of order 1–32, with 1–8 right-hand sides per system. Only the lower triangle is used. A failing pivot is one-based. |
| Symmetric eigenproblem | [`gpu.eigensolver.syev`](../../src/gpu/ops/lapack.zig) | Batches of order 1–32. Supply a finite, bitwise symmetric matrix. Eigenvalues are ascending and eigenvectors are columns. Each successful result passes residual and orthogonality checks. |
| Complex FFT | [`gpu.fft.Plan(T)`](../../src/gpu/ops/fft.zig) | Out-of-place batches of power-of-two lengths from 1 to 1024. Strides count complex elements. Both directions are unnormalized. Scale by `1/n` after a round trip. |
| SpMV and SpMM | [`gpu.sparse.Plan(T)`](../../src/gpu/ops/sparse.zig) | The plan snapshots a validated zero-based CSR matrix, including values. Use `apply` for a vector or `multiply` for multiple columns. |
| Real periodic stencil | [`gpu.poisson.applyStencil`](#real-periodic-stencil) | Ordered FP64 application on a three-dimensional grid with one or more values per point. |
| Periodic Poisson | [`gpu.poisson.Plan(T)`](../../src/gpu/ops/poisson.zig) | `solveIeee` solves the finite-difference equation −Δₕu = f − mean(f) with the zero mode removed. Each axis is a power of two from 1 to 1024. Supply two complex grids. This path allows nonfinite input and does not certify a real-space residual. |
| Operator patterns | [`gpu.patterns`](../../src/gpu/ops/patterns.zig) | Chebyshev series, Horner evaluation and powers of user-provided actions. Scratch stays on device. |

For factorizations, triangular solves and eigensolves, read the `u32` status array after
submission. Each matrix has its own status. A nonzero entry leaves that
matrix's output unpublished, while other entries can succeed. Check
individual statuses before consuming a batch.

## Matrix products

`gpu.blas.gemm` computes `C = alpha op(A) op(B) + beta C`. Choose the
layout of the stored matrices. Leading dimensions count elements.

| `layout` | A | B | Precision | Use |
|---|---|---|---|---|
| `.nn` | m × k | k × n | f32 or f64 | AB |
| `.tn` | k × m | k × n | f64 | AᵀB, including block rotations |
| `.nt` | m × k | n × k | f64 | ABᵀ, including Gram matrices |

Default `.ordered_fma` traverses K in order. NN also accepts `.fp64_mma`
for f64. The matrix instructions use binary64 and can round differently.

For a long reduction over an NT product, choose `.fp64_split` explicitly
and call `gpu.blas.gemmSplit` with nonzero alpha, 1–64 rows and columns
and `k >= 8`. Allocate `try gpu.blas.gemmSplitWorkspaceLen(g)` **f64
elements** distinct from A, B and C. The first kernel writes partial
products. The second merges them in a tree and applies alpha and beta
once. The tree is fixed for a given plan. Shapes and library versions can
change the partition count, workspace size and rounding. Query the length
for each plan. Use the default ordered FMA path for a fixed left-to-right sum.
Keep all four buffers live until the stream completes, even
if the second launch fails. [Compare both orders](../performance/gpu.md).

## Batched Cholesky solves

Use [`gpu.lapack.potrf`](../../src/gpu/ops/lapack.zig) to factor a real
positive-definite matrix as `A = L Lᵀ`. Then call `potrs` to solve
`A X = B`. Pass the factor status directly to the second call to keep both
operations on the same stream. This two-column example uses an open
`device` and returns the solutions `[1, 1]` and `[2, -1]`.

```zig
const a = try device.alloc(f64, 4);
const l = try device.alloc(f64, 4);
const b = try device.alloc(f64, 4);
const x = try device.alloc(f64, 4);
const factor_info = try device.alloc(u32, 1);
const solve_info = try device.alloc(u32, 1);
try device.write(a, &.{ 4, 2, 2, 5 });
try device.write(b, &.{ 6, 7, 6, -1 });
try gpu.lapack.potrf(f64, &device, .{ .n = 2 }, a, l, factor_info);
try gpu.lapack.potrs(f64, &device, .{
    .n = 2, .nrhs = 2, .factor_info = factor_info,
}, l, b, x, solve_info);
var info: [1]u32 = undefined;
try device.read(solve_info, &info);
if (info[0] != gpu.lapack.status.success) return error.SolveFailed;
var solution: [4]f64 = undefined;
try device.read(x, &solution);
```

For a batch, set `count` on both calls and allocate one status per
matrix in each status buffer. Layouts default to packed columns. Match
`factor_ld` and `factor_distance` to the output layout of `potrf` when
using padded factors. The right-hand sides and solutions can each have
their own leading dimension and matrix distance. All buffers are disjoint.

Reuse `l` and `factor_info` for new right-hand sides. A nonzero factor
status skips that system without reading its factor or right-hand sides.
A bad diagonal, nonfinite input or arithmetic failure leaves **all**
solution columns for the affected system unchanged. Other systems can
still succeed. Read the status of each one before using its solution.

## Matrix-vector products

Use `gpu.blas.gemv` for `y = α op(A) x + β y`. The matrix descriptor
always describes the stored columns, including when `op(A)` is a
transpose. For example, with the open device from the setup above,
multiply a padded 2 × 3 matrix by `[1, 2, 3]`.

```zig
const a = try device.alloc(f64, 8);
const input = try device.alloc(f64, 3);
const output = try device.alloc(f64, 2);
try device.write(a, &.{ 1, 4, 0, 2, 5, 0, 3, 6 });
try device.write(input, &.{ 1, 2, 3 });
const shape = gpu.blas.Gemv{ .m = 2, .n = 3, .lda = 3 };
try gpu.blas.gemv(f64, &device, shape, 1, a, input, 0, output);
var product: [2]f64 = undefined;
try device.read(output, &product); // [14, 32]
```

Set `.transpose = .transpose` for three outputs and two inputs in this
example. The increments `incx` and `incy` default to one and are positive
for active vectors. The used output span, including skipped elements,
must be disjoint from the input spans. Gaps and padding retain their
values. A zero `β` avoids reading the previous output. With zero `α` or
an empty reduction, the inputs can be valid empty device views.

| Reduction | Orientation | Order of operations |
| --- | --- | --- |
| `.ordered_fma` (default) | Either | Visit the inner dimension in increasing order. |
| `.tile_tree` | Normal | Combine parallel partial sums across a tile of output rows. |
| `.warp_tree` | Transpose | Reduce a column in one warp. |
| `.block_tree` | Transpose | Combine four warp results in a fixed order. |

For long rows use `gemvSplit` with `.tile_tree` to distribute the inner
dimension over four, eight or sixteen groups. Query workspace in elements
with `try gpu.blas.gemvSplitWorkspaceLen(shape.m, .eight)` and allocate
the buffer once. Keep the used prefix separate from all three operands.
Two launches on the selected stream compute and combine the partials.

```zig
var tiled = shape;
tiled.reduction = .tile_tree;
const count = try gpu.blas.gemvSplitWorkspaceLen(tiled.m, .eight);
const partials = try device.alloc(f64, count);
try gpu.blas.gemvSplit(f64, &device, tiled, .eight, 1, a, input, 0, output, partials);
```

All paths use the requested precision. Parallel reductions can round
differently from ordered FMA. A reduction incompatible with the chosen
orientation returns `error.UnsupportedMode`. Measure representative
shapes with the accuracy and memory limits of the calling application.

## Real periodic stencil

Use `gpu.poisson.applyStencil` for one application on the current stream.
For `shape = .{ nx, ny, nz }`, store points in x-fastest order with
`width` contiguous values per point. Input and output each hold
`nx * ny * nz * width` doubles. Keep the writable output disjoint from
the inputs. Diagonal and correction each hold one double per point.

Choose a radius `order` from 1 to 9 and a positive finite `divisor`.
Coefficients have three blocks of length `order + 1` in x, y, z order.
Slot zero of each block is unused. For each lane, start with
`diagonal * input`, add the positive then negative neighbor at each
distance in axis order, then add `(correction / divisor) * input`.
Repeated periodic images each contribute, even on singleton axes.

Choose `.separate` for individually rounded products, `.fused_neighbors`
to fuse the neighbor terms, or `.fused` to also fuse the correction.
No scratch allocation or host synchronization is required.

## Supply your own action

For a square matrix, a `gpu.patterns.Dense(T)` uses the same GEMV
policies with unit vector strides. For example, `weights` can hold a
three-site Dirichlet Laplacian with diagonal 2 and off-diagonal −1.
The map below sends it to `I − A/2` and applies `T₂`. For input
`[1, 2, 3]` the result is `[1, 0, −1]`.

```zig
const chain = gpu.patterns.Dense(f64){ .matrix = weights, .order = 3, .lda = 3 };
try gpu.patterns.chebyshev(f64, &device, chain, &.{ 0, 0, 1 },
    .{ .scale = -0.5, .shift = 1 }, x, y, scratch);
```

Supply three separate length-three buffers in `scratch`. Before the first
launch, nested patterns validate all active built-in actions. This includes
polynomial coefficients and affine maps, the dense reduction mode, and the
shape and lifetime of a prepared CSR plan. The dense matrix, split workspace
and scratch must be disjoint from every live outer buffer. An inactive
child, such as the action inside a constant polynomial, is never inspected.

An action provides `apply(device, x, y) !void`. Read `x`, write all of
`y` and use the same session and stream. Keep private storage disjoint
from enclosing vectors and scratch. An action may be a CSR plan, a
diagonal operator, a custom sequence of operations or another polynomial.

For `chebyshev`, coefficients run from degree zero upwards and the
constant term is used in full. The recurrence applies
`scale * A + shift * I`. Map the spectral interval to [−1, 1] when
necessary. Supply three scratch vectors of the input length. Horner
evaluation and integer powers use two. The [complete example](../../examples/gpu_chebyshev.zig)
shows how to initialize, evaluate, synchronize through readback and close.

Use `Chebyshev`, `Horner` or `Power` as the action for another pattern.
This evaluates `(2A² − I)² x` for the square operator `chain` defined above.
Each pair contains two distinct device vectors. All four must be disjoint
from `x`, `y` and the matrix storage of `chain`.

```zig
const p = gpu.patterns;
const polynomial = p.Horner(f64, @TypeOf(chain)){
    .action = chain,
    .coefficients = &.{ -1, 0, 2 },
    .scratch = inner_pair,
};
const squared = p.Power(f64, @TypeOf(polynomial)){
    .action = polynomial,
    .exponent = 2,
    .scratch = outer_pair,
};
try squared.apply(&device, x, y);
```

The typed actions reuse the same kernels as the direct calls. They add
no allocation or host synchronization. Before the first launch, each
active level checks its device buffers against those of every enclosing
level. A custom action remains responsible for its own private storage.
