// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

const execution = @import("zynum-execution");
const options = @import("zynum-build-options");

/// Routes legacy BLAS work through the reference profile's single owner.
pub fn referenceResources() execution.reference.ReferenceCallResources {
    if (comptime !options.reference_compat) @compileError("legacy scheduling requires reference_compat");
    return .legacy_default;
}
