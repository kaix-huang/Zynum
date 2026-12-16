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

For repeated accumulation with fixed row counts, use
`prepareRows(context, input_rows, csr, report)` once. It validates and
copies the offsets and terms into one provider lease. Adjacent output rows
with identical index sequences share the index storage. You can discard
the original arrays after preparation.

Call `accumulatePrepared(context, panel, handle, report)` with a new width,
input and output on each pass. The output starts from its existing values.
Both arithmetic modes preserve the original term order. Keep the context
alive and at the same address. After all uses, call
`releaseRows(context, handle, report)` exactly once. This drops the pin
even during close. For a single pass, `.accumulate` avoids the copy.

See the [executable examples](../../test/numerics/real_panels.zig) and
[benchmark](../../bench/README.md#real-panels).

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
