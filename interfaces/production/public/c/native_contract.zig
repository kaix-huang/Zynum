// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//! Shared address checks, context access and provider report translation.
const std = @import("std");
const execution = @import("zynum-execution");
const c = @import("heteris-provider-c");
const Context = @import("zynum-resource-heteris").IntegratedContext;
const Report = c.zynum_native_report_v1;

pub fn validAddress(address: usize, bytes: usize, alignment: usize) bool {
    if (address == 0 or address % alignment != 0) return false;
    _ = std.math.add(usize, address, bytes) catch return false;
    return true;
}
pub fn overlaps(a: usize, a_bytes: usize, b: usize, b_bytes: usize) bool {
    if (a_bytes == 0 or b_bytes == 0) return false;
    const a_end = std.math.add(usize, a, a_bytes) catch return true;
    const b_end = std.math.add(usize, b, b_bytes) catch return true;
    return a < b_end and b < a_end;
}
pub fn reportPointer(raw: ?*align(1) Report, storage: ?*anyopaque, storage_bytes: usize) ?*Report {
    const pointer = raw orelse return null;
    const address = @intFromPtr(pointer);
    if (!validAddress(address, @sizeOf(Report), @alignOf(Report))) return null;
    if (storage) |memory| if (overlaps(address, @sizeOf(Report), @intFromPtr(memory), storage_bytes)) return null;
    const report: *Report = @ptrCast(@alignCast(pointer));
    report.* = std.mem.zeroes(Report);
    report.abi_version = 1;
    report.struct_size = @sizeOf(Report);
    return report;
}
pub fn reportResult(report: *Report, result: execution.CallReport) void {
    report.resource_stage = @backingInt(result.provider.stage);
    report.submission_state = @backingInt(result.provider.state);
    report.output_state = @backingInt(result.output);
    report.provider_status = result.provider.returned_status;
    report.execution_status = result.provider.execution_status;
    report.callback_status = result.provider.callback_status;
    report.cleanup_status = result.provider.cleanup_status;
    report.callbacks_started = result.provider.callbacks_started;
    report.callbacks_completed = result.provider.callbacks_completed;
}
pub fn errorStatus(err: execution.ExecutionError) i32 {
    return switch (err) {
        error.InvalidProvider => c.ZYNUM_NATIVE_PROVIDER_CONTRACT_FAILURE,
        error.Unsupported => c.ZYNUM_NATIVE_UNSUPPORTED,
        error.ContextClosing => c.ZYNUM_NATIVE_CONTEXT_CLOSING,
        error.CounterOverflow => c.ZYNUM_NATIVE_COUNTER_OVERFLOW,
        error.ResourceBudgetExceeded => c.ZYNUM_NATIVE_BUDGET_EXCEEDED,
        error.OutOfMemory => c.ZYNUM_NATIVE_OUT_OF_MEMORY,
        error.ProviderBusy => c.ZYNUM_NATIVE_BUSY,
        error.ProviderClosed => c.ZYNUM_NATIVE_CLOSED,
        error.WouldDeadlock => c.ZYNUM_NATIVE_WOULD_DEADLOCK,
        error.ProviderRejected => c.ZYNUM_NATIVE_PROVIDER_REJECTED,
        error.ProviderExecutionFailed => c.ZYNUM_NATIVE_EXECUTION_FAILURE,
        error.ProviderCallbackFailed => c.ZYNUM_NATIVE_CALLBACK_FAILURE,
        error.ExtentOverflow => c.ZYNUM_NATIVE_OVERFLOW,
    };
}
pub fn contextPointer(raw: ?*anyopaque) ?*Context {
    const memory = raw orelse return null;
    if (!validAddress(@intFromPtr(memory), @sizeOf(Context), @alignOf(Context))) return null;
    return @ptrCast(@alignCast(memory));
}
