# FFT and periodic Poisson

## Fourier transforms

Forward transforms use the negative exponential. Both directions are
unnormalized. Divide by the number of points after a round trip to recover
the original scale. `ComplexF32` and `ComplexF64` contain two components
of the corresponding real type.

- Use `fft.NativePlan(C)` for a reusable native complex line or
  `fft.NativeTensorPlan(C)` for multidimensional real or complex data.
  Each dimension must be positive with prime factors at most 13. Length
  one is valid. Unsupported factors return `error.UnsupportedFactor`.
- Use `fft.ComplexPlan`, `fft.RealPlan`, `fft.TensorPlan` or
  `fft.VolumePlan` for widened arithmetic and arbitrary positive lengths.
  Query workspace in `fft.WorkspaceScalar(C)` elements.

For a native line of length n, provide `tableLength(n)` complex storage
elements at initialization and `workspaceLength()` per checked execution.
The table needs n − 1 elements and the call needs n scratch elements.

For native tensors call `fft.NativeTensorPlan(C).requirements(shape)`.
For widened transforms use `fft.TensorPlan.init(shape)` and query
`plan.workspaceLength(C)`. Both plans borrow `shape`. Keep the slice
alive and unchanged until the last use of every plan copy.

The last axis varies fastest.
A real forward transform shortens that axis to floor(n/2) + 1. Supply the
Hermitian half spectrum to the backward transform. After transforming outer
dimensions it treats each row's DC and Nyquist component, if present, as real.

Checked calls validate finite input and publish only a finite result. Keep
full input, output and scratch slices disjoint, including unused tails.
For exact in-place complex execution, pass the same full input and output
slice. `executeIeee` requires distinct slices and writes directly to the
destination, allowing IEEE infinities and NaNs. Its scratch size is zero
for a native line and `ieee_workspace_elements` for a native tensor.
Keep plan and table storage immutable. Concurrent executions need separate
workspaces and destinations. [Reusable FFT in C](c-interfaces.md#reusable-c-transforms)

## Periodic Poisson

The F64 solvers use the negative periodic Laplacian on a rectangular 3D grid.
Supply three inverse squared spacings in axis order. The last axis varies
fastest. Apply the same stencil without solving through
`grid.periodicLaplacianF64`.

| Entry point | Constant mode and reuse |
| --- | --- |
| `poisson.periodicPoissonF64` | Check the residual against the supplied RHS. Publish a zero-mean result only on convergence. |
| `poisson.periodicPoissonWithInitialF64` | Use the same workspace requirements and residual rule. Project the initial grid to zero mean. The initial slice may exactly match the full output slice. |
| `poisson.FourierPlanF64` | Solve −Δu = f − mean(f) with zero mean to working precision. A constant RHS gives zero. Reuse the plan when the shape and spacings stay fixed. |

Use `periodicPoissonRequirementsF64` for the iterative workspace and inspect
the stop reason. An initial guess that already meets tolerance can converge
with a zero iteration budget.

The direct plan supports the same dimensions as a native FFT. Its
`requirements(shape)` describes the persistent complex table and real
multipliers, and the per-call real grid and complex lines. Keep the plan,
context and buffers disjoint. The plan verifies the residual with a real-space
stencil, comparing its norm with the larger of the absolute tolerance and the
relative tolerance times the projected RHS norm. Use `report.status` to
decide whether the destination was published. On `.residual_rejected`, the
destination is unchanged and the report contains the measured and requested
bounds. Those values can round to the same number on a close decision.
The solver uses binary128 comparisons where small magnitudes or close bounds
require them. Use gradual underflow. [Runnable periodic example](../../examples/operator_patterns.zig)
