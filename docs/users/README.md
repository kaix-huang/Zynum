# User guide

## Start here

Use the staged standalone package for a Zig, C or C++ application. It is
independent of the external scientific SDK. From a full development checkout,
follow the [staging guide](../standalone.md) and read the staged `docs/README.md`.
The [public guide source](../../distribution/standalone/repository/docs/README.md)
contains the same reader paths.

| Need | Reference |
| --- | --- |
| Add Zynum to a Zig project or select resources | [Public Zig guide source](../../distribution/standalone/repository/docs/users/README.md) |
| Call dense, grid, Fourier or spectral operations through C | [CPU SDK](../standalone.md#cpu-c-interface) |
| Link a conventional BLAS application | [Fortran and CBLAS ABI](fortran.md) |
| Use an experimental checked or finite generated interface | [Interop in the development checkout](../interop/README.md) |
| Use the external resource provider | [Heteris SDK integration](../native_runtime_provider.md) |
| Start a native GPU session | [GPU guide source](../../distribution/standalone/repository/docs/users/gpu.md) |

## Run the first numerical calculation

From the full checkout use Zig 0.17.1 and Python 3.11 or later. The
following commands stage an independent source package outside the checkout
and build two examples. Use the actual Python 3.11+ executable on your
system, such as `python3.14` if the system `python3` is older.

```sh
work=$(mktemp -d)
source_tree=$(python3 -B tools/stage_standalone_source.py --output-dir "$work")
cd "$source_tree"
export ZIG_LOCAL_CACHE_DIR="$work/cache"
export ZIG_GLOBAL_CACHE_DIR="$work/global"
zig build example example-patterns -Dcompatibility=false --release=safe \
  --prefix "$work/install"
```

The matrix example multiplies a 2 × 3 matrix by a 3 × 2 matrix. It reports
the result with rows [58, 64] and [139, 154]. The operator example checks
dense and sparse matrix products, polynomial filtering, iterative solves,
FFT and the periodic Poisson equation using synthetic inputs with known
solutions. Expect Ritz estimates of 1 and 3, a linear solution close to
[1, 2, 3], a sparse chain filter [1, 0, −1] and a periodic
Poisson solve that removes the RHS mean of 17. Both examples use explicit
execution contexts. Their sources are also
available from the [example index](../../examples/README.md).

The stage includes the public user guides. In your own application, follow
the dependency setup in the [staged Zig guide source](../../distribution/standalone/repository/docs/users/README.md#add-a-dependency).
Start with a correctly sized serial resource owner, then choose concurrency
and precision appropriate to your error tolerance and the surrounding
application.

## Choose numerical operations

| Application task | Entry point and guide |
| --- | --- |
| Multiply dense matrices or apply repeated factorizations | [Dense matrix views and LU/Cholesky](../../distribution/standalone/repository/docs/users/linear-algebra.md) |
| Reuse a sparse matrix or stencil with multiple vectors | [Prepared sparse products and real panels](../../distribution/standalone/repository/docs/users/linear-algebra.md#prepared-sparse-products) |
| Transform a periodic field | [FFT](../../distribution/standalone/repository/docs/users/transforms.md#fourier-transforms) |
| Solve a periodic Poisson equation | [Periodic Poisson](../../distribution/standalone/repository/docs/users/transforms.md#periodic-poisson) |
| Compute eigenvalues and optionally eigenvectors | [Eigensolvers](../../distribution/standalone/repository/docs/users/linear-algebra.md#eigensolvers) |
| Apply a polynomial, Chebyshev filtering, Lanczos or BiCGStab to an operator | [Operator patterns](../../distribution/standalone/repository/docs/users/patterns.md) |
| Execute through the independent CPU C SDK | [Installed C interfaces](../../distribution/standalone/repository/docs/users/c-interfaces.md#cpu-sdk) |
| Integrate with a resource owner shared by other scientific libraries | [Native RuntimeProvider](../native_runtime_provider.md) |
| Execute a supported operation on a CUDA GPU | [GPU execution](../../distribution/standalone/repository/docs/users/gpu.md) |

For each operation inspect the shape, layout, scalar type and workspace
requirements before calling it. For example, the typed dense matrices
are column-major, whereas a contiguous 3D Poisson grid varies fastest
along its last axis. The real-panel periodic stencil varies fastest
along axis 0. Convert layouts explicitly when exchanging these buffers.

Select numerical precision deliberately. Native F64 spectral and FFT paths
use binary64, while the widened alternatives provide different arithmetic
and potentially different performance. Check both numerical tolerance and
resource budget. For generalized Hermitian eigenproblems, provide a
positive-definite metric and inspect the residual and metric orthogonality.
The certified QL variant can use widened arithmetic when its explicit
certificate is inconclusive. See the operation-specific guides for these
selection rules.

Use the Fourier plan when solving the negative periodic Laplacian of a
repeated grid with projected constant mode. Inspect the reported removed
mean before interpreting the result. For an iterative solve, inspect the
residual and convergence status. FFT forward and backward transforms
are both unnormalized, so divide by the point count after a round trip.

Chebyshev coefficients and spectrum bounds belong to the application.
The series produces a filtered vector and the moments return raw inner
products. Apply physical and statistical normalization in the model.
See the [native spectral contract](../internals/native-spectral.md) for
the integrated C call and output dimensions.

## Recover from errors and stop execution

The explicit CPU context has synchronous admission and completion.
Allocate output and scratch separately using the operation's reported
element count or byte count and alignment. Use distinct resources for
concurrent callers where required by their contract.

- Check an operation's error and numerical stop status before consuming
  results. A converged result may have additional residual or orthogonality
  criteria. For a call using `CallReport`, distinguish unchanged,
  complete and partial-or-invalid output.
- `ProviderRejected` means the batch did not start.
  `ResourceBudgetExceeded` means the resource request exceeded the budget.
  Release unneeded resources or choose a suitably larger budget, then retry
  explicitly. Keep provider or callback errors visible to the caller.
- `requestClose()` stops new submissions. Progress close with
  `tryProgressClose(&report)` until all calls and resources have retired
  and the context reports `.closed`. Active synchronous calls are allowed
  to return. Application-level cancellation may occur between completed
  operations. Retain buffers and resources through that return.
- On an existing GPU stream, maintain the context, module, device memory
  and stream until the caller observes completion. The borrowed launch
  interface only queues work and does not synchronize for you.

The [resource lifecycle](../native_runtime_provider.md#context-and-calls)
describes the corresponding C context statuses. For a CPU or GPU route,
check the [capability map](../scientific.md) and the matching device support
before selecting the backend. Validate with the same workload and numeric
tolerance when comparing execution routes.

## User-facing contract

Use the published Zig module names and installed C headers. Explicit CPU
operations borrow caller-selected execution resources. The default Zig
profile additionally exposes the historical BLAS, LAPACK and sparse
facades. The BLAS compatibility library keeps conventional CBLAS and
Fortran symbols with the published calling conventions. Layout, stride,
aliasing and workspace rules belong to each interface. Internal modules
and dispatch thresholds can change during beta.
