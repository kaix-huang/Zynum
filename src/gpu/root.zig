// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! Optional standalone GPU module. Load a trusted matching image with an
//! explicit device ordinal, slot table and byte limit. Calls use the owning
//! host thread and one ordered non-blocking stream. Operations enqueue
//! asynchronously. read, write, free and synchronize wait for completion.
//! No call selects a CPU path or invokes a vendor mathematics library.
const mem = @import("memory.zig");
const fourier = @import("fft.zig");
pub const Device = mem.Device;
pub const Options = mem.Options;
pub const Info = mem.Info;
pub const Slot = mem.Slot;
pub const Buffer = mem.Buffer;
pub const Complex = mem.Complex;
pub const Error = mem.Error;

pub const blas = @import("blas.zig");
pub const lapack = @import("lapack.zig");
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
pub const sparse = @import("sparse.zig");
pub const poisson = @import("poisson.zig");
pub const patterns = @import("patterns.zig");

test {
    // Exercise host models of the large batched kernels and bank mapping.
    _ = @import("device/fft_block.zig");
    _ = blas;
    _ = lapack;
    _ = fourier;
    _ = sparse;
    _ = poisson;
    _ = patterns;
}
