// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

//! One immutable task format for baseline and ISA-specific kernels in the
//! same build. All SIMD values stay local to the kernel. A task owns no
//! provider state and may write only its half-open range of output rows.
const rows = @import("../sparse/indexed_rows.zig");
const stencil = @import("../poisson/periodic_stencil.zig");

pub const IndexedRow = rows.Row;
pub const Entry = rows.Entry;
pub const Compressed = rows.Compressed;
pub const Stencil = stencil.Spec;
pub const Arithmetic = stencil.Arithmetic;

pub const Action = union(enum) {
    /// Overwrite output rows, accumulating contributions from positive zero.
    gather: []const IndexedRow,
    /// Continue from existing output in the stored order of each row.
    accumulate: Compressed,
    /// Neighbor order is x, y, z and then increasing distance, positive first.
    stencil: Stencil,
};

// Only the admission layer can resolve a plan to a trusted snapshot.
// Neither task path carries a context or a provider lease.
pub const Work = union(enum) {
    borrowed: *const Action,
    prepared: *const @import("../sparse/prepared_rows.zig").Snapshot,
};

pub const Panel = struct {
    width: usize,
    input: []const f64,
    output: []f64,
    arithmetic: Arithmetic,
};

// A lease gives each partition its own initially unclaimed byte. A
// nonconforming provider cannot run an accumulating partition twice.
pub const Claim = enum(u8) { pending, claimed, unsupported, duplicate };

fn admissible() bool {
    return switch (@import("builtin").target.cpu.arch) {
        .x86_64, .aarch64, .aarch64_be => @import("floating_point.zig").defaultControls(),
        else => true, // Other providers must supply the default environment.
    };
}

pub const Task = extern struct {
    claim: *Claim,
    panel: *const Panel,
    work: *const Work,
    begin: usize,
    end: usize,

    pub fn execute(raw: *const anyopaque, index: usize) void {
        const tasks: [*]const Task = @ptrCast(@alignCast(raw));
        const t = tasks[index];
        const state: Claim = if (admissible()) .claimed else .unsupported;
        if (@cmpxchgStrong(Claim, t.claim, .pending, state, .monotonic, .monotonic) != null) {
            @atomicStore(Claim, t.claim, .duplicate, .monotonic);
            return;
        }
        if (state != .claimed) return;
        const p = t.panel.*;
        switch (t.work.*) {
            .borrowed => |action| switch (action.*) {
                .stencil => |spec| stencil.applyValidated(spec, p.width, p.input, p.output, p.arithmetic, t.begin, t.end),
                .gather => |list| t.runRows(.{ .gather = list }),
                .accumulate => |csr| t.runRows(.{ .accumulate = csr }),
            },
            .prepared => |snapshot| {
                if (p.arithmetic == .fused) {
                    snapshot.applyValidated(true, p.width, p.input, p.output, t.begin, t.end);
                } else {
                    snapshot.applyValidated(false, p.width, p.input, p.output, t.begin, t.end);
                }
            },
        }
    }

    fn runRows(self: Task, source: rows.Rows) void {
        const p = self.panel.*;
        if (p.arithmetic == .fused) {
            rows.applyValidated(true, source, p.width, p.input, p.output, self.begin, self.end);
        } else {
            rows.applyValidated(false, source, p.width, p.input, p.output, self.begin, self.end);
        }
    }
};
