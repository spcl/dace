# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Message-only views of the production vectorization invariant violations used by tests."""

import dace
from dace.transformation.passes.vectorization.utils.pass_invariants import (
    lane_varying_interstate_guard,
    map_body_wcr_violations,
    nested_sdfg_wcr_violations,
)


def no_wcr_in_map_body(scope: dace.SDFG | dace.SDFGState) -> str | None:
    return next((message for message, _ in map_body_wcr_violations(scope)), None)


def no_wcr_inside_nested_sdfgs(
    scope: dace.SDFG | dace.SDFGState, allow_boundary_duplicates: bool = False
) -> str | None:
    return next((message for message, _ in nested_sdfg_wcr_violations(scope, allow_boundary_duplicates)), None)


def no_conditional_interstate_assign_on_widened_data(sdfg: dace.SDFG, widths: tuple[int, ...]) -> str | None:
    found = lane_varying_interstate_guard(sdfg, widths, {})
    return None if found is None else found[1]
