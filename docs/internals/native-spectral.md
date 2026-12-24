# Native Chebyshev series and raw moments

Use the [spectral C ABI](../../include/zynum_native_spectral.h) to apply a
polynomial or measure moments without materializing a matrix. The application
supplies a synchronous operator, bounds that enclose its spectrum, the initial
vectors, workspace and a guard. See the [provider guide](../native_runtime_provider.md)
for context setup. Install both native headers together. Either include order
exposes the same v1 declarations.

## Choose the result

Let `N` be the row count, `W` the number of vectors and `Q ≥ 1` the number
of coefficients or orders. All panels store FP64 columns at unit row stride.
Leading dimensions and capacities count elements.

| Operation | Logical output | Required workspace in doubles |
| --- | --- | --- |
| `zynum_native_chebyshev_series_f64_v1` | `N × W` weighted sum, one result per vector | `4*N*W` |
| `zynum_native_chebyshev_moments_f64_v1` | `Q × W` raw moments, one column per vector | `3*N*W + Q*W` |

Ask `zynum_native_spectral_workspace_elements_v1` for the checked count.
It validates the output pointer, kind, order count and size arithmetic before
writing anything. The caller provides three recurrence panels and space for
the staged result. A nonempty view needs `ld ≥ rows` and capacity of at least
`(columns-1)*ld + rows`. Empty views need no elements. A single column uses
no inter-column offset.

## Apply the operator

The callback computes **the original H applied to the supplied panel**.
Zynum forms `c = (lower + upper)/2` and `r = (upper - lower)/2` in FP128.
With `D = (H - cI)/r` it evaluates

```text
V[0] = X
V[1] = D V[0]                       for Q ≥ 2
V[q] = 2 D V[q-1] - V[q-2]          for 2 ≤ q < Q
series = sum(coeff[q] V[q])         for 0 ≤ q < Q
moments[q,j] = dot(X[:,j], V[q][:,j])
```

The shifted recurrence narrows once after the affine operation. Raw dots
accumulate products in row order at FP128 precision and narrow once. Equivalent
fast paths preserve this arithmetic. Supply final coefficient weights, including
any desired damping or endpoint factors. The caller establishes the operator's
Hermiticity and spectral bounds and applies any physical normalization.

The outer call admits one context operation. Validation, recurrence, wide
reductions and publication run on the caller. The callback receives disjoint
compact input and output panels with `ld=N` and capacity `N*W`. An empty panel
has a null pointer and zero capacity, retaining `N`, `W` and `ld=N`. Finish all
accesses before returning. Never retain panel pointers or unwind across C.

| Case | Callback and output behavior |
| --- | --- |
| `Q=1` | Complete order zero without calling the operator. |
| Series with `W=0` or `N=0` | Check all coefficients, admit the call and run `Q-1` empty callbacks. No output is written. |
| Moments with `W=0` | Validate the schedule and complete with `order_valid=0`, no callback and no workspace write. |
| Moments with `N=0` and `W>0` | Run `Q-1` empty callbacks and publish `Q*W` zeros after success. |

## Own the guard and buffers

Query `zynum_native_spectral_guard_query_v1` for size and alignment. Obtain
stable, aligned raw host storage and call `zynum_native_spectral_guard_init_v1`
once with exclusive access before sharing it. The supported Linux x86-64
C11 and C++20 integration uses provider-backed untyped or byte storage. Zig
alone constructs and accesses the private atomic prefix. Do not substitute a
foreign atomic, inspect that prefix, copy, move or reinitialize the guard.
The guard owns no resources and has no destructor. Keep the complete storage
until every call has returned. Other storage conventions need independent
lifetime and alignment validation.

A guard admits one caller at a time. Successful acquisition uses acquire
ordering and every recoverable return releases it once. Reentry with a fresh
report returns `BUSY` without changing the active caller's guard. Distinct
guards can share a context with disjoint scratch and proper output exclusion.
Keep the provider, code, model, userdata, operator bounds and all declared
storage and access rights live through final publication. The caller must
exclude aliases reachable through userdata beyond the declared object.

## Validation and failure order

1. Validate context, report, complete guard and userdata ranges for alignment,
   extent and mutual exclusion. Userdata is null with zero bytes or nonnull
   with positive size. Check declared input, output, series coefficients and
   workspace ranges, in that order, including control overlap. Null pointers
   require zero capacity. `INVALID_CONTROL` leaves report and guard untouched.
2. Initialize the validation report and acquire the guard. `BUSY` precedes
   argument checks. Require a callback, positive `Q`, finite lower and upper
   bounds and `lower < upper`, in order. Otherwise return `INVALID_ARGUMENT`.
3. Check host and unsigned 64-bit dimensions, panel products, prefix offsets,
   result and workspace byte counts. This includes `4*W` or `3*W` even for
   zero rows, and `8*N ≤ INT64_MAX` even for zero columns. Check `8*Q` in
   both modes and its signed 64-bit range for moments. Return `OVERFLOW` on
   failure. Child operators may impose tighter limits.
4. Compute input and output extents before checking capacities, then alignments
   in input, output, coefficients and workspace order. Nonnull pointers require
   double alignment even at zero capacity. Short dimensions, capacity or
   alignment return `VIEW_INVALID`. Extent arithmetic can return `OVERFLOW`.
5. Check declared ranges including tails for `ALIASING`. Workspace is exclusive.
   Series coefficients must stay separate from output. Input may overlap output
   or share storage with read-only coefficients.
6. Check finite coefficients before logical input, column by column. Ignore
   unused padding and tails. `NONFINITE_INPUT` precedes context admission.
7. Admit the operation, compute all orders, then copy logical results. Every
   recoverable failure preserves public output. The required workspace prefix
   may change. Unused workspace, guard bytes and output padding stay intact.

## Read the terminal report

Read the report after return. A validation failure leaves zero placeholders
and unchanged output. `CONTEXT_FAILURE` records attempted admission and its
native status. Check `order_valid` and `callback_returned` before using the
current order or last returned callback fields. The count measures completed
operator calls. A nonzero callback result yields `CALLBACK_FAILURE` in `APPLY`,
preserving the exact signed 32-bit value. Nonfinite arithmetic yields
`NUMERICAL_FAILURE` with the current phase and the last callback information.
Success reports `COMPLETE` and publishes only nonempty output.

Each provider call inside the callback needs independent admission. Requesting
close rejects later child admissions while the admitted outer operation can
finish its local work. A child rejection, including a worker's
`WOULD_DEADLOCK`, reaches the outer call through the callback's raw return code.

## Explicit Zig self-adjoint moments

`zynum.explicit.spectral.momentsSelfAdjointNativeF64` accepts the same
`Moments`, `Report`, and workspace as `momentsNativeF64`. Select it only when
the supplied real linear operator is fixed, self-adjoint in the Euclidean
inner product, and the supplied interval encloses its spectrum. The caller
establishes these preconditions.

For each input column, let `v[j] = T[j](D) x`. After the ordinary interval-scaled
recurrence computes `v[j]`, the new path obtains

- `mu[2j-1] = 2 dot(v[j-1], v[j]) - mu[1]` for j ≥ 2, using the
  original dot for `mu[1]`.
- `mu[2j] = 2 dot(v[j], v[j]) - mu[0]`, when this order is requested.

It uses the existing compensated binary64 dot reduction and a fused
multiply-add for the final difference. Raw probe norms are preserved.
For positive Q it calls the operator floor(Q/2) times, except that empty
column panels still complete without callbacks. For zero rows and nonempty
columns it follows the reduced schedule with empty panels and publishes
zero moments. The final unused even order is skipped. The callback report
counts recurrence-state degrees, while the moment and completed report
indicate the requested moment degree. All results are staged until success.
Cancellation and recurrence error can differ from the direct native
binary64 moments, so accuracy should be checked for the intended operator,
interval and order range.
