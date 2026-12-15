# Integration source record

This integration derives its scalar arithmetic and portable GEMM reference from
<https://github.com/kaix-huang/Zynum>, remote branch `scientific`, commit
`c5cb123e55eaae683de09b0c8030837f5600f140`.

The platform now uses this complete repository as a submodule, based on
`scientific` commit `a68d742f9e442fd401e3d13b565beae2884a775f`. That base differs
from the reference revision above only in documentation. Development continues
on `scientific-platform`. The superproject pins commits.
The adapter imports the shared implementation through
[scientific_platform_sources.zig](../../src/scientific_platform_sources.zig).

| Used module | Current path from the Zynum root |
| --- | --- |
| scalar types | `src/blas/types.zig` |
| scalar arithmetic | `src/blas/scalar.zig` |
| recurrence arithmetic | `src/numerics/recurrence_arithmetic.zig` |
| `LICENSE` | `LICENSE` (GNU LGPL v3) |
| `COPYING` | `COPYING` (GNU GPL v3) |

The original arithmetic lived in `src/blas/core/shared/scalar.zig`. That
module retains BLAS-specific modes. The shared file owns the arithmetic.
The integration handles C ABI, provider and view admission.
The byte-stride adapters, Heteris integration, periodic stencil, and build/test
scaffolding are new bridge implementation under LGPL-3.0-or-later.

All subsequent `src/` adapter paths are relative to `integrations/heteris/`.
`src/adapted/gemm.zig` is an explicitly adapted extraction of the scalar serial
loops in upstream `src/blas/core/matrix_matrix/gemm.zig`, functions
`gemmWithResources` and `gemmComplexPortable`, at the same revision. The exact
upstream Git blob is `198b22be0eb636361a7369c458a52275f9ee7923`. Copyright and
LGPL notices are retained. The extraction retains the zero-alpha/zero-k scaling
branch, ordered dot products, and beta-zero no-read branch. It replaces BLAS
column-major pointers/leading dimensions with a compile-time matrix accessor
that implements Heteris signed byte strides and transpose/conjugation. Its only
arithmetic dependency is the scalar module above, which imports `types.zig`.
Provider and descriptor admission reside in
`src/dense.zig`, and shared validation/mapping in `src/views.zig` delegates to
the authoritative Heteris C validator. No upstream executor, pool, TLS scratch,
packing, architecture-specific kernels, or optimized BLAS dispatch was imported.

The original `recurrence_arithmetic.zig` had SHA256
`16624a3b7fe2487ea48db2de2b809c42fa34aa0ef95a0c02d7360746e81cacdc`.
The current helper shares scalar, floating-point and binary128 code with
the rest of Zynum. `src/spectral.zig` adapts the `panelAdmitted` and
`seriesArithmetic` algorithm from upstream `src/numerics/chebyshev.zig` at the
same revision. Explicit Heteris views, resource callbacks, operator callbacks and
caller workspace replace the upstream execution admission and operator graph.
Four recurrence panels, polynomial order, no endpoint halving, checked widened
arithmetic, and final output commit are preserved. This is a generic polynomial
application, without an implicit spectral interval estimator or DOS model.

`zynum_chebyshev_moments_f64` in `src/spectral.zig` is new bridge code: it
composes the same checked affine block recurrence with widened per-column dot
products and a caller-owned staged commit. The pinned upstream Chebyshev file
was inspected from its Git object; that revision has no Chebyshev moments API
to import. The new API returns raw `X_j^T T_k(A) X_j` values with no sampling,
spin, DOS reconstruction, normalization or spectral interval estimation policy.
It preserves the upstream notices and imports the shared arithmetic helper.

The [integration build](CMakeLists.txt) selects Zig 0.17.1. Historical
results apply to the recorded source and toolchain. See the
[provider contract](../../docs/native_runtime_provider.md) for current scope.
