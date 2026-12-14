# Computing on a GPU

Start with the [three-site chain](../examples/gpu_chebyshev.zig). The
example uploads a sparse operator once and evaluates a Chebyshev series
against it. It checks that the resulting vector is `[4, 6, 4]`.

The optional Zig module targets 64-bit Linux with libc, an NVIDIA driver
that provides `libcuda.so.1` and supports the generated PTX, and compute
capability 8.0 or newer. Linux x86-64 with an NVIDIA A800 is the tested
configuration. Other device generations need their own validation.
Zig compiles the kernels using its LLVM NVPTX backend. The driver loads the
image and schedules work. Zynum implements the numerical operations in
Zig, including the reductions, transforms, factorizations and solvers.
There is no CUDA toolkit or vendor math library build dependency.

## Choose a check

| Command | What it checks | Hardware |
| --- | --- | --- |
| `zig build test-gpu-host test-gpu-bench` | Contracts, host models and benchmark oracles | CPU |
| `zig build gpu-kernels` | Generates `zig-out/share/zynum/kernels.ptx` | CPU |
| `zig build gpu-check gpu-bench-check -Dtarget=x86_64-linux-gnu.2.28 -Doptimize=fast` | Builds the Linux tests, example and benchmark | CPU |
| `zig build test-gpu example-gpu -Doptimize=fast` | Runs the device suite and the chain example | GPU |
| `zig build bench-gpu -Doptimize=fast -- --profile smoke --verify-only` | Checks each benchmark operation on device | GPU |

A missing driver, invalid device index or unsupported capability returns
an error. A GPU request never selects a CPU implementation. See the
[benchmark guide](gpu-benchmark.md) for sampling, units and timing scope.

## Connect an application

After [adding Zynum as a dependency](../README.md#quick-start), use the
GPU module and matching device image from the same dependency. In your
`build.zig`, with a libc-linked executable `exe` and the dependency
`dep`, add both imports.

```zig
exe.root_module.addImport("zynum-gpu", dep.module("zynum-gpu"));
exe.root_module.addAnonymousImport("zynum-gpu-ptx", .{
    .root_source_file = dep.namedLazyPath("zynum-gpu-ptx"),
});
```

A CPU-only consumer can omit both imports. The device image is built
lazily. Only load trusted PTX produced for the matching host API.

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

Keep the open device and its slot table at stable addresses on the
owning host thread. The ordinal indexes visible devices. The byte limit
covers explicit buffers and plan data. The driver also needs space for
its context, loaded code and JIT resources. Use `device.info()` to
inspect the live allocation count and byte total.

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
| Vector updates and products | [`gpu.blas`](../src/gpu/blas.zig) | AXPBY, diagonal products and non-transposed GEMM. Default GEMM uses increasing K and FMA in the requested precision. Explicit `.fp64_mma` uses binary64 matrix operations with a different summation order. Neither option enables TF32. |
| Cholesky | [`gpu.lapack.potrf`](../src/gpu/lapack.zig) | Batches of order 1–32. Only the lower input triangle is read and the lower output triangle is written. A failing pivot is one-based. |
| Symmetric eigenproblem | [`gpu.eigensolver.syev`](../src/gpu/lapack.zig) | Batches of order 1–32. Supply a finite, bitwise symmetric matrix. Eigenvalues are ascending and eigenvectors are columns. Each successful result passes residual and orthogonality checks. |
| Complex FFT | [`gpu.fft.Plan(T)`](../src/gpu/fft.zig) | Out-of-place batches of power-of-two lengths from 1 to 1024. Strides count complex elements. Both directions are unnormalized. Scale by `1/n` after a round trip. |
| SpMV and SpMM | [`gpu.sparse.Plan(T)`](../src/gpu/sparse.zig) | The plan snapshots a validated zero-based CSR matrix, including values. Use `apply` for a vector or `multiply` for multiple columns. |
| Periodic Poisson | [`gpu.poisson.Plan(T)`](../src/gpu/poisson.zig) | `solveIeee` solves the finite-difference equation −Δₕu = f − mean(f) with the zero mode removed. Each axis is a power of two from 1 to 1024. Supply two complex grids. This path allows nonfinite input and does not certify a real-space residual. |
| Operator patterns | [`gpu.patterns`](../src/gpu/patterns.zig) | Chebyshev series, Horner evaluation and powers of user-provided actions. Scratch stays on device. |

For both factorizations and eigensolves, read the `u32` status array after
submission. Each matrix has its own status. A nonzero entry leaves that
matrix's output unpublished, while other entries can succeed. Check
individual statuses before consuming a batch.

## Supply your own action

An action provides `apply(device, x, y) !void`. Read `x`, write all of
`y` and use the same session and stream. Keep private storage disjoint
from enclosing vectors and scratch. An action may be a CSR plan, a
diagonal operator, a custom sequence of operations or another polynomial.

For `chebyshev`, coefficients run from degree zero upwards and the
constant term is used in full. The recurrence applies
`scale * A + shift * I`. Map the spectral interval to [−1, 1] when
necessary. Supply three scratch vectors of the input length. Horner
evaluation and integer powers use two. The [complete example](../examples/gpu_chebyshev.zig)
shows how to initialize, evaluate, synchronize through readback and close.
