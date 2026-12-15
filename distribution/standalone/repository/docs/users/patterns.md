# Operator patterns

`zynum.patterns.Operator(T)` maps one length-n vector to another. An operator
can borrow a dense or sparse matrix, apply a stencil, wrap a transform or
call your own function. The callback receives typed state, read-only input,
output and scratch. Fill every output element before reporting success.
Use `fromCallbackWithStorage` when state points into a separate borrowed
allocation whose range must also be checked against output, workspace and
the execution context.

## Compose actions

The example maps a fixed linear operator's spectrum from [0, 4] to [−1, 1]
and applies the second Chebyshev polynomial.

```zig
const Op = zynum.patterns.Operator(f64);
const a = Op.fromCallback(Diagonal, &diagonal, 3, 0, Diagonal.multiply);
const scaled = Op.affine(&a, 0.5, -1);
const filter = Op.scaledChebyshev(&scaled, &.{ 0, 0, 1 });
const count = try filter.workspaceElements();
try filter.apply(&context, &input, &output, scratch[0..count]);
```

| Constructor | Action |
| --- | --- |
| `compose(n, actions)` | Apply the actions in array order. The empty sequence is the identity. |
| `power(&a, k)` | Apply the action k times. Zero is the identity. |
| `affine(&a, s, b)` | Compute s a(x) + b x. |
| `linearCombination(&a, s, &b, t)` | Compute s a(x) + t b(x), left to right. A zero coefficient skips that branch. |
| `polynomial(&a, c)` | Apply a polynomial by Horner's method. |
| `scaledChebyshev(&a, c)` | Apply a Chebyshev series with the scaled action supplied by the caller. |

Both polynomial forms assume a fixed linear action. The coefficient array
starts with the full constant term. Keep descriptors, coefficients, state,
arrays and borrowed storage alive for every call. Input, output, context
and workspace must be disjoint. Workspace sizing counts T elements and rejects
cycles and active graphs above 64 levels or 65,536 visits. The outer call
admits one operation and only publishes a finite result after success. Scratch
can be modified and callback side effects remain the caller's responsibility.
The caller is responsible for indirect storage and additional operations
started by callbacks. Use gradual underflow and preserve floating-point controls
in callbacks. On x86-64 and AArch64, the vector patterns reject flush-to-zero or
input flushing.

## Interval Chebyshev series and moments

`patterns.chebyshev` and `spectral.chebyshev` expose the same F64 panel API.
Use `workspaceElements` and a finite, increasing interval. The callback applies
the original unscaled operator, respects panel leading dimensions and accepts
empty views. A series combines terms with one weight per order starting at
zero. Raw moments return an unnormalized inner product for each order and panel
column. A callback error leaves the logical output unchanged.

`series` and `moments` use widened intermediates. On x86-64 and AArch64,
`seriesNativeF64` and `momentsNativeF64` opt in to binary64 with the same
callback and workspace. Moment reductions use compensated sums. Native results
can differ under cancellation, and narrow intervals can cause intermediate
overflow. Use round-to-nearest, masked exceptions and gradual underflow.
Numerical failure preserves the output. [C functions](c-interfaces.md#spectral-panels)

## Krylov methods

Both methods borrow one context operation. Supply a fixed linear operator
and disjoint workspace.

- Query `a.lanczosWorkspace(max_order)` for the vector elements and real
  scalars, then pass both buffers and a nonzero start vector to a Hermitian
  action in `a.lanczos`. The returned extrema are Ritz estimates. The
  start vector can miss eigenspaces. Inspect the status, order and residual
  before using the estimates.
- Query `a.bicgstabWorkspace(right)` for the vector elements. The optional
  fixed right preconditioner applies an approximate inverse, such as
  a polynomial or [real Cholesky inverse](linear-algebra.md#lu-and-cholesky).
  BiCGStab checks the true residual before publishing an iterate. An
  iteration limit or breakdown can publish a partial result. Errors leave
  the destination unchanged.

The runnable example checks Horner against Chebyshev, applies a prepared CSR
matrix, reuses LU and Cholesky factors, estimates extremal eigenvalues and
checks a preconditioned solve. [Operator example](../../examples/operator_patterns.zig)
