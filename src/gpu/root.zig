// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Optional standalone GPU module. Load a trusted matching image with an
//! explicit device ordinal, slot table and byte limit. Calls use the owning
//! host thread and one ordered non-blocking stream. Operations enqueue
//! asynchronously. read, write, free and synchronize wait for completion.
//! No call selects a CPU path or invokes a vendor mathematics library.
const mem = @import("standalone/device.zig");
const fourier = @import("ops/fft.zig");
/// CUDA driver binding for explicit module, stream and argument submission.
pub const cuda = @import("cuda/root.zig");

/// Optional standalone owner for a private context, stream and allocations.
pub const standalone = struct {
    pub const Device = mem.Device;
    pub const Options = mem.Options;
    pub const Info = mem.Info;
    pub const Slot = mem.Slot;
    pub const Buffer = mem.Buffer;
};

pub const Device = standalone.Device;
pub const Options = standalone.Options;
pub const Info = standalone.Info;
pub const Slot = standalone.Slot;
pub const Buffer = standalone.Buffer;
pub const Complex = mem.Complex;
pub const Error = mem.Error;

pub const blas = @import("ops/blas.zig");
pub const lapack = @import("ops/lapack.zig");
pub const eigensolver = struct {
    pub const syev = lapack.syev;
    pub const SymmetricEigen = lapack.SymmetricEigen;
    pub const status = lapack.status;
};
pub const fft = struct {
    pub const Plan = fourier.Plan;
    pub const Direction = fourier.Direction;
    pub const Layout = fourier.Layout;
    pub const Transform = fourier.Transform;
    pub const lengths = fourier.lengths;
};
pub const sparse = @import("ops/sparse.zig");
pub const poisson = @import("ops/poisson.zig");
pub const patterns = @import("ops/patterns.zig");

test {
    // Verify the lane groups and bank mapping without a GPU.
    _ = @import("kernels/warp.zig");
    _ = @import("kernels/lapack/cholesky.zig");
    _ = @import("plan/solve.zig");
    _ = @import("kernels/fft/fft_block.zig");
    _ = blas;
    _ = lapack;
    _ = fourier;
    _ = sparse;
    _ = poisson;
    _ = patterns;
}
