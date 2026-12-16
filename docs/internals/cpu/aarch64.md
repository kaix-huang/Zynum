# AArch64 CPU kernels

## Capability and state

ASIMD, non-streaming SVE, streaming SME and Apple AMX have separate capability
contracts. The [AArch64 wrappers](../../../src/blas/kernels/arch/aarch64) own target
features and instruction bodies. The [CPU kernel contract](README.md#kernel-contracts)
sets feasibility, selection and fallback rules.

- **ASIMD** is the fixed-width architecture tier. Prefer shared packed-panel
  traversal and tail bodies where the instruction requirements agree. An ASIMD-only
  build checks this tier independently of matrix and streaming features.
- **SVE and SVE2** are non-streaming capabilities. Keep code vector-length agnostic
  unless its descriptor states and checks an exact length. Predicated tails still
  need the same output epilogue. SME feature bits do not authorize non-streaming SVE.
- **SME and SME2** require explicit state and vector-length checks. Descriptors
  state whether the route uses SM only or SM plus ZA, any optional arithmetic
  features, and who owns save and restore. Exit every normal, tail and failure path
  with the required caller-visible state. Timed complete calls include stream entry
  and exit, ZA setup and reduction, and any spills.
- **Apple AMX** is an experimental macOS AArch64 opt-in through
  `-Dapple-amx=true`. macOS exposes no public runtime capability signal for this
  private ISA. Validate the exact deployment before enabling it. Keep the opcode
  boundary private and preserve its register, stack, alignment and clobber contract.

In dynamic builds, `ZYNUM_MAX_ISA` accepts `baseline`, `aarch64_sve2`, `aarch64_sme`,
`aarch64_sme2` and `aarch64_sme2p1`. A ceiling only removes eligibility. SME2 and
SME2.1 objects require F64F64. Native macOS and Linux capability checks remain
independent of the compiled target's feature flags.

## Matrix-product specializations

The [GEMM planner contract](gemm.md) covers workspace, packing and fallback.
AArch64-specific operand layouts still need initialized panel padding and complete
tails. Small regular F32 SME plans can use a four-row transpose B packer. Fixed-width
F32 streaming row tails group independent output columns, while the F64 SME
remainder has two-lane accumulators for fixed eight- and sixteen-column panels.
Both preserve ascending-K FMA per output in their supported regimes.

The low-K F64 ASIMD remainder can load adjacent packed B coefficients together
and use lane FMLA without a memory barrier. Keep the main and remainder load
contracts separate. Verify nonzero starting columns and all remainder widths.

On qualifying macOS AArch64 small-K C128 3M shapes, the low-latency executor can
run the three independent real products concurrently. The extra gate accounts
for padded work and avoids nested parallel real GEMM. Packing, reduction inside
each product and final recombination stay in their original order. If admission
fails, use the original serial sequence. Structured Level 3 has separate packed
rank-update and triangular-multiply/solve preferences, with gates in the planner
and tuning files.

## Assembly ABI

The [eight-column complex F64 transpose GEMV body](../../../src/blas/kernels/arch/aarch64/asm/builders.zig)
borrows v8–v11. Its naked entry saves and restores their ABI-preserved low halves
d8–d11 in a 32-byte stack frame. Both transpose and conjugate-transpose
instantiations need independent stack and register-preservation checks when the
body changes.

Use [scheduling](scheduling.md) for macOS placement evidence and
[tuning](../../performance/tuning.md) for native capability and transition-cost
acceptance. A cross-build or emulation run cannot establish native throughput.
