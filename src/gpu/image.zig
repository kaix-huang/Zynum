// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Compile for nvptx64-cuda with the Zig LLVM backend. No runtime or
//! vendor math library is linked into this module.

export fn zynum_gpu_module_v1() callconv(.nvptx_kernel) void {}
comptime {
    _ = @import("kernels/blas/gemm.zig");
    _ = @import("kernels/blas/gemm_tn.zig");
    _ = @import("kernels/blas/gemm_nt.zig");
    _ = @import("kernels/blas/gemm_nt_split.zig");
    _ = @import("kernels/blas/gemv.zig");
    _ = @import("kernels/blas/mma.zig");
    _ = @import("kernels/blas/mma_warp.zig");
    _ = @import("kernels/blas/column_products.zig");
    _ = @import("kernels/blas/panel.zig");
    _ = @import("kernels/sparse/csr.zig");
    _ = @import("kernels/fft/common.zig");
    _ = @import("kernels/fft/fft.zig");
    _ = @import("kernels/fft/radix4_common.zig");
    _ = @import("kernels/fft/radix4.zig");
    _ = @import("kernels/fft/fft_register.zig");
    _ = @import("kernels/fft/fft_block.zig");
    _ = @import("kernels/periodic_stencil.zig");
    _ = @import("kernels/elementwise.zig");
    _ = @import("kernels/device_vector.zig");
    _ = @import("kernels/arithmetic.zig");
    _ = @import("kernels/lapack/eigen.zig");
    _ = @import("kernels/lapack/cholesky.zig");
    _ = @import("kernels/lapack/cholesky_solve.zig");
    _ = @import("kernels/blas/mma_aligned.zig");
    _ = @import("kernels/blas/gemm_aligned.zig");
}
