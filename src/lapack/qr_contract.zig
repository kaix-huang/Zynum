// Copyright (C) 2026 Zynum contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

pub const QOperation = enum { normal, transposed, conjugate_transposed };
pub const QSide = enum { left, right };

/// Closed numerical policy, independent of external signature or resource ownership.
/// IEEE projection may store infinities/NaNs and returns zero on arithmetic range
/// events. It does not promise vendor payload, rounding or exception trajectories.
pub const Contract = enum { checked, lapack_ieee_v1 };
