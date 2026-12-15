// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

test {
    _ = @import("blas/explicit_c128_test.zig");
    _ = @import("blas/gemm_registry_test.zig");
    _ = @import("blas/level1_registry_test.zig");
    _ = @import("blas/level2_compact_registry_test.zig");
    _ = @import("blas/level2_fused_registry_test.zig");
    _ = @import("blas/packed_parallel_test.zig");
    _ = @import("blas/structured_blocked_test.zig");
    _ = @import("blas/symm_dense_gemm_test.zig");
    _ = @import("blas/triangular_band_solve_test.zig");
    _ = @import("blas/triangular_band_window_test.zig");
    _ = @import("blas/triangular_dense_unit_test.zig");
    _ = @import("blas/triangular_packed_unit_test.zig");
    _ = @import("blas/triangular_parallel_test.zig");
}
