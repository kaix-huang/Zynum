# Testing Zynum

Start with `zig build test`. The [build definitions](../build/tests.zig) attach
small, independent roots to this step. [Explicit operations](explicit.zig)
exercise the same caller-owned execution model in both profiles. The default
profile also runs the compatibility suites.

| Change | Where to add coverage |
| --- | --- |
| Public names, identity and ownership | [API contracts](api) and [execution](execution) |
| Numerical operations and failure behavior | [BLAS](blas), [LAPACK](lapack), [sparse](sparse), [FFT](fft), [Poisson](poisson), [patterns](patterns) |
| ABI, packaging or dispatch | [ABI fixtures](abi), [installed headers](headers), [build profiles](build) |
| GPU launch or device code | [Session compatibility](gpu/session.zig), [image ABI](gpu/image.zig) and [device consumer](gpu/device.zig) |
| Measurements and reporting | [Benchmark fixtures](bench) |

Keep tests of private declarations with the implementation when they need
the same Zig module root. Keep external tests on the public imports. An
example should explain a calculation. A benchmark should validate its inputs
and result independently before reporting a time.

See [contributor checks](../docs/contributors/README.md) for profiles and
[GPU checks](../docs/users/gpu.md#choose-a-check) for device requirements.
