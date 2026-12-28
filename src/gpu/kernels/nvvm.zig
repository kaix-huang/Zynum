// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

// One ABI declaration per intrinsic keeps the LLVM module type-consistent.
pub const Pair = extern struct { x: f64, y: f64 };
pub extern fn @"llvm.nvvm.bar.warp.sync"(mask: u32) void;
pub extern fn @"llvm.nvvm.barrier0"() void;
pub extern fn @"llvm.nvvm.cp.async.ca.shared.global.8.s"(*addrspace(.shared) anyopaque, *addrspace(.global) const anyopaque, u32) void;
pub extern fn @"llvm.nvvm.cp.async.cg.shared.global.16"(*addrspace(.shared) anyopaque, *addrspace(.global) const anyopaque) void;
pub extern fn @"llvm.nvvm.cp.async.cg.shared.global.16.s"(*addrspace(.shared) anyopaque, *addrspace(.global) const anyopaque, u32) void;
pub extern fn @"llvm.nvvm.cp.async.commit.group"() void;
pub extern fn @"llvm.nvvm.cp.async.wait.group"(u32) void;
pub extern fn @"llvm.nvvm.mma.m8n8k4.row.col.f64"(f64, f64, f64, f64) Pair;
pub extern fn @"llvm.nvvm.read.ptx.sreg.ctaid.x"() u32;
pub extern fn @"llvm.nvvm.read.ptx.sreg.ctaid.y"() u32;
pub extern fn @"llvm.nvvm.read.ptx.sreg.ctaid.z"() u32;
pub extern fn @"llvm.nvvm.read.ptx.sreg.nctaid.x"() u32;
pub extern fn @"llvm.nvvm.read.ptx.sreg.ntid.x"() u32;
pub extern fn @"llvm.nvvm.read.ptx.sreg.ntid.y"() u32;
pub extern fn @"llvm.nvvm.read.ptx.sreg.ntid.z"() u32;
pub extern fn @"llvm.nvvm.read.ptx.sreg.tid.x"() u32;
pub extern fn @"llvm.nvvm.read.ptx.sreg.tid.y"() u32;
pub extern fn @"llvm.nvvm.read.ptx.sreg.tid.z"() u32;
pub extern fn @"llvm.nvvm.shfl.sync.bfly.i32"(mask: u32, value: u32, distance: u32, limit: u32) u32;
pub extern fn @"llvm.nvvm.shfl.sync.idx.i32"(mask: u32, value: u32, source: u32, clamp: u32) u32;
pub extern fn @"llvm.nvvm.vote.ballot.sync"(mask: u32, predicate: bool) u32;
