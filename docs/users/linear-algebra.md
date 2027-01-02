# Linear algebra in Zig

Use `zynum.dense`, `zynum.eigensolver` and `zynum.explicit.PreparedCsrVector`
in either Zig profile. The default profile additionally offers typed
BLAS, LAPACK and sparse facades. [Zig profiles and execution resources](README.md)

## Matrix and vector views

Views borrow storage. Matrices are column-major. The leading dimension is
the distance in elements between column starts. A nonempty padded matrix
needs at least `(columns - 1) * leading_dimension + rows` elements.
A transposed or adjoint read-only view preserves the physical layout.
A nonempty vector of length `n` and nonzero stride `s` needs
`1 + (n - 1) * abs(s)` elements. For a negative stride, pass the slice
starting at the low address. Traversal starts at the high offset for the
operation's effective length.

### Products

The explicit F64 GEMM routes support NN, TN and NT. The C128 routes support
TN and NC. Use the matching logical transforms on the views. For example,
`matrixMultiplyF64TN` takes the transposed view of A. The compatibility
profile provides general typed BLAS products. A coefficient of zero on the
existing result skips reading it in the explicit GEMM routes.
[Runnable F64 GEMM](../../examples/zig/matrix_multiply.zig)

For a long reduction with few output columns, `dense.matrixMultiplyF64NTOrdered`
reads A and B in place. Pass the same views as `matrixMultiplyF64NT`, with
the right matrix transposed. Each dot product starts at +0 and uses fused
multiply-add in ascending K order. The ordered call needs one provider lease
for task metadata and no packed matrix. Empty output needs no submission.
A rejected batch leaves C unchanged. Check the output state after a worker error.

If a temporary matrix is idle during the call, pass its storage to
`dense.matrixMultiplyF64NTOrderedWithWork(context, args, work, report)`.
The writable `[]f64` must be disjoint from both inputs, the output, the
context, the report and the provider lease. Its contents may change.
An empty or short slice is valid. The implementation chooses a direct
or packed tile before arithmetic and keeps the same increasing-K FMA
order. Both use one synchronous submission for nonempty output.

On AArch64 the regular FP64 path can also read long NT panels directly.
Long TN overlaps with 16 to 64 rows and columns, K at least 4096, alpha
one and beta zero use bounded K slabs with the LLVM ASIMD backend. The
scratch requirement depends on the worker count and output shape, and
stops growing with the reduction length.

### Typed BLAS overlap

Typed BLAS validates extents and operation-specific aliasing before writing,
including in ReleaseFast. Enclosing byte ranges include gaps between strided
elements. An exact vector match has the same start, length and stride. Read-only
operands may share storage where the operation permits it.

| Operation | Rule |
| --- | --- |
| `scaleVector` | In place |
| `swapVectors`, `copyVector`, `addScaledVector`, `combineVectors` | Use the shorter length. Exact overlap is allowed. |
| `scaleVectorInto` | Lengths must match. The result may exactly match the input. |
| `addScaledVectorInto`, `combineVectorsInto` | Lengths must match. A result identical to the input may be disjoint from or identical to the source. A separate result must be disjoint from both. |
| `matrixMultiply`, `matrixVectorMultiply` | Result is disjoint from inputs. |
| `matrixMultiplyWithWorkspace`, `matrixVectorMultiplyWithWorkspace` | Result may overlap inputs. Used workspace must be disjoint from all operands. |

Use `matrixMultiplyWorkspaceLength` or `matrixVectorMultiplyWorkspaceLength`
to size the workspace in elements. A matrix-vector product uses the effective
column and row counts, so its vectors must cover those extents.

## LU and Cholesky

`zynum.dense.factorization` supports F32, F64 and the two complex pair types.
Factorization overwrites the coefficient matrix. Solves overwrite the right-hand
sides. Each RHS column is one system. Reuse a successful factor for any number
of solves.

This example uses an open `context` and a `zynum.execution.CallReport` named
`report`. The matrix requires a row swap.

```zig
const fa = zynum.dense.factorization;
var values = [_]f64{ 1, 3, 1, 2 };
var b = [_]f64{ 1, 4 };
const a = try zynum.dense.matrix(f64, &values, .{ .row_count = 2, .column_count = 2 });
const rhs = try zynum.dense.matrix(f64, &b, .{ .row_count = 2, .column_count = 1 });
var pivots: [2]fa.Pivot = undefined;
if (try fa.luFactorize(&context, f64, a, &pivots, &report) != 0)
    return error.FactorizationFailed;
if (try fa.luSolve(&context, f64, a.asConst(), &pivots, rhs, &report) != 0)
    return error.SolveFailed;
// b contains [2, -1].
```

LU stores zero-based pivot rows. For symmetric or Hermitian positive-definite
systems, pass the same selected triangle to `choleskyFactorize` and
`choleskySolve`. The other triangle and column padding stay intact.
A nonzero return identifies the first failing step using one-based numbering.
Do not use an incomplete factor or solve result. An arithmetic failure in a
solve can leave the failing column partial. Earlier columns are complete
and later columns retain their original values.

`CholeskyInverse(f64)` and its F32 form borrow a successful real factor to
apply the inverse through two triangular solves. Keep the factor and inverse
descriptor live and immutable. Its `asOperator()` result can serve as a
[BiCGStab right preconditioner](patterns.md#krylov-methods).

## Prepared sparse products

For a C or C++ application with existing CSR storage, see
[checked SpMV and SpMM](c-interfaces.md#sparse-products). The prepared Zig
path below is useful when a context can reuse an operator across calls.

`zynum.explicit.PreparedCsrVector(T, I)` snapshots a real F32 or F64 CSR matrix
with a caller-supplied allocator. Reuse `plan.execute` for rectangular or square
products. A square plan can also return an operator through `plan.asOperator()`.
Finish all actions and compositions borrowing the plan before calling
`plan.destroy()`. [Sparse operator example](../../examples/operator_patterns.zig)

## Real panels

Use `zynum.explicit.real_panels` for many f64 right-hand sides stored
as contiguous rows. Pass an explicit context, a panel with a positive
row width, one action and a call report to `apply`.

| Action | Result per row |
| --- | --- |
| `.gather` | Start from positive zero. Read input rows in each `IndexedRow` list and add the weighted contributions. |
| `.accumulate` | Start from existing output. Compressed row offsets select a slice of `Entry` records. |
| `.stencil` | Multiply by the diagonal, sum periodic neighbors and add the scaled local correction. Axis 0 varies fastest. |

Indices start at zero. Repeated indices count each time. Choose `.separate`
for two roundings or `.fused` for one. Only stencils accept `.fused_neighbors`,
which rounds the final correction separately. SIMD lanes cover independent
columns. Keep output disjoint from inputs and descriptors through return.
Use default floating-point controls on each worker. An incompatible x86-64
or AArch64 worker returns `error.Unsupported`. Discard output after a failed
submission, even if other rows completed.

For several weighted sums over the same inputs, place the rows together.
Pass the same index slice and a separate weight slice to each `IndexedRow.init`.
The scheduler balances whole rows by term count and keeps runs together
when they fit. Within a task, equal index spans can share input loads
without changing the order of each sum.

If the row structure and weights stay fixed over multiple passes, prepare a
snapshot once and reuse it for each panel.

| Work | Prepare | Apply |
| --- | --- | --- |
| Weighted sums from positive zero | `prepareGather(context, input_rows, rows, report)` | `gatherPrepared(context, panel, handle, report)` |
| CSR accumulation into existing output | `prepareRows(context, input_rows, csr, report)` | `accumulatePrepared(context, panel, handle, report)` |

Both constructors validate and copy the sparse data into a provider lease.
For gathers, adjacent groups of four or eight rows can share their index
storage when they borrow the exact same index span. Each term retains its FP64
weight. CSR accumulation can share storage for identical index sequences.
You can discard the original source arrays after preparation.

Supply a new width, input and output on each application and retain both row
counts. Each separate or fused sum preserves the original term order.
The gather initializes every output row, including empty ones.
`gatherScaledPrepared(context, panel, handle, scale, report)` then
multiplies each lane by its row's factor using `(+0 + sum) * factor`.
Supply one factor per output row. The factor array may change on each call.

For a complete periodic action, `stencilAccumulatePrepared(context, panel,
stencil, handle, coefficients, step, report)` overwrites the grid output
with the stencil and accumulates the prepared CSR rows from the borrowed
coefficient panel. Use a scatter handle. Both panels have the same width.
Pass `null` as the step for just the action, or a `Step` containing the
previous state to compute `2*action - previous` in every lane. A nonempty
`series` receives a copy of the state when `weight` is null, or receives
a separately rounded weighted addition when the weight is supplied.
The previous state and any present series match the full output length.
All output regions are disjoint from readers and from each other.
The combined action and optional recurrence share one synchronous batch.

Use `stencilAccumulateSeriesPrepared(context, panel, stencil, handle,
coefficients, previous, terms, report)` to add the same recurrence state to
1–16 series in one batch. The width must be even. Consecutive lanes store
the real and imaginary parts of a complex number. Each `SeriesTerm` supplies
a distinct full-length `output`, a finite `weight` and an `imaginary` flag.
For a state `(a, b)` the contribution is `weight * (a, b)` when false or
`weight * (-b, a)` when true. Products and sums round separately. A failed
submission can invalidate all destinations. Check the report for quiescence
before resetting the state and each series.

Use `stencilAccumulateProductsPrepared(context, panel, stencil, handle,
coefficients, previous, seed, weight, result, report)` to advance one
state-only recurrence and reduce one or three real lane products in the
same synchronous submission. Supply width `W` of 4, 8, 16 or 32 and
exactly the full panel length for both `previous` and `seed`. The finite
scalar `weight` scales each contribution. With `current = panel.input`
and the recurrent state `next = panel.output`, the result layout is

| Result length | Lane sums over physical rows |
| --- | --- |
| `W` | `sum((weight * seed) * next)` |
| `3*W` | the first `W` sums, then `sum((weight * next) * current)`, then `sum((weight * next) * next)` |

Each multiplication and addition rounds separately. Partial sums follow
the physical rows of each task and merge in task order. Different task
partitions can change the low bits of the reductions. The caller and
workers must use default floating-point controls. The result and the new
state must be mutually disjoint and separate from all readers and
descriptors. The result is overwritten only after successful synchronous
completion. On execution failure the new state may be partial or invalid.

For a reduction independent of the worker count, use
`stencilAccumulateLineProductsPrepared` with the same arguments. It uses
one W- or 3W-wide partial per physical x-line and accepts 1 to 65,536
lines. It sums in increasing x order before the fixed contiguous
column-product merge. Include this scratch in the provider budget.

Use each handle only with its original operation and context. Keep the context
alive and at the same address. After all uses, call
`releaseRows(context, handle, report)` exactly once. This drops the pin even
during close. For a single pass, `apply` with the corresponding action
avoids the copy.

Run the [real panel benchmark](../../bench/real_panels.zig) to compare layouts.
The standalone source package also includes executable examples in
`test/numerics/real_panels.zig`.

## Eigensolvers

`zynum.eigensolver` accepts column-major views with native-width dimensions.
Query the matching `*Workspace` function for the provider scratch lease's byte
count and alignment. Read the result status before using any eigenvalues or
eigenvectors.

- For a standard C128 Hermitian problem, `hermitianC128Native` explicitly
  selects binary64 arithmetic. Supply one triangle. It reads only real
  diagonal components. Omit the eigenvector view for values only and query
  `hermitianC128NativeWorkspace(order, false)` accordingly. Use
  round-to-nearest with gradual underflow. Accuracy is normwise, so tiny
  eigenvalues can have large relative errors.
- For a generalized symmetric F64 or Hermitian C128 problem, supply both
  triangles of the input and a positive-definite metric. On convergence,
  `symmetricF64` or `hermitianC128` publishes ascending eigenvalues and
  metric-orthonormal eigenvectors as columns.
- The `symmetricF64Ql` and `hermitianC128Ql` variants use Householder
  reduction and shifted QL. The C128 variant uses binary128. The QL limit
  defaults to 30 times the order. Convergence is checked against the original
  problem.
- `hermitianC128QlCertified` is an opt-in generalized solve. It tries binary64
  and checks the residual, metric orthogonality, separation, order and signs
  against the original inputs. An inconclusive trial uses binary128. The
  result reports the returned path and its iteration count. Use the widened
  variant when relative accuracy near zero matters. Compare eigenspaces
  instead of individual vectors when eigenvalues are closely clustered.

See [C eigensolvers](c-interfaces.md#cpu-sdk) for the generalized SDK calls.
