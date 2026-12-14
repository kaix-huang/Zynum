// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Compile for nvptx64-cuda with the Zig LLVM backend. No runtime or
//! vendor math library is linked into this module.

export fn zynum_gpu_module_v1() callconv(.nvptx_kernel) void {}
comptime {
    _ = @import("gemm.zig");
    _ = @import("tensor.zig");
    _ = @import("csr.zig");
    _ = @import("common.zig");
    _ = @import("fft.zig");
    _ = @import("radix4_common.zig");
    _ = @import("radix4.zig");
    _ = @import("fft_register.zig");
    _ = @import("fft_block.zig");
    _ = @import("vector.zig");
    _ = @import("arithmetic.zig");
    _ = @import("eigen.zig");
    _ = @import("cholesky.zig");
    _ = @import("tensor_aligned.zig");
    _ = @import("gemm_aligned.zig");
}
