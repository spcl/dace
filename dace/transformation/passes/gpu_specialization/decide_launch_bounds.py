# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Let a kernel that reduces data-dependent rows use the registers of a whole processor.

``__launch_bounds__`` tells the compiler the threads of a block and, second, how many blocks a processor must hold at
least. Without the second number, the compiler saves registers to fit more blocks. A thread that reduces a row whose
length is read from memory (``for k in range(ptr[i], ptr[i + 1])``, a map over ``k``) spends its time waiting for
loads. Its iterations are independent, so with enough registers the loads of several go out together. Such a kernel
gets a minimum of one block. A row that is a sequential loop gains nothing: each iteration waits for the one before.
Neither does a kernel whose inner maps all have a fixed length.

For HIP the second number is the least warps per execution unit, whose default is one: nothing changes.
"""

from typing import Any

from dace import SDFG, dtypes
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis.uneven_loops import data_bound_names, reads_data


def reduces_data_dependent_rows(state: SDFGState, kernel: nodes.MapEntry, data_bound: set[str]) -> bool:
    """Whether ``kernel`` holds, at any depth, a map whose bounds are read from data, directly or through a symbol of
    ``data_bound`` (:func:`data_bound_names` of its SDFG)."""
    scope = state.scope_subgraph(kernel, include_entry=False, include_exit=False)
    return any(
        any(not connector.startswith("IN_") for connector in node.in_connectors)
        or any(reads_data(bound, data_bound) for dimension in node.map.range.ranges for bound in dimension[:2])
        for node, parent in scope.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry)
    )


class DecideLaunchBounds(ppl.Pass):
    """Ask for a minimum of one block per processor for the kernels that reduce data-dependent rows (module docstring)."""

    CATEGORY: str = "Device Specialization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """:returns: The number of kernels given the minimum, or ``None`` if none was. One whose launch bounds or
        registers are set keeps them."""
        decided = 0
        names: dict[int, set[str]] = {}  # per SDFG: the names cost a walk over all of its edges
        for node, state in sdfg.all_nodes_recursive():
            if not isinstance(node, nodes.MapEntry) or node.map.schedule != dtypes.ScheduleType.GPU_Device:
                continue
            unset = node.map.gpu_launch_bounds == "0" and not node.map.gpu_min_warps_per_eu and not node.map.gpu_maxnreg
            if not unset:
                continue
            owner = state.sdfg
            if id(owner) not in names:
                names[id(owner)] = data_bound_names(owner)
            if reduces_data_dependent_rows(state, node, names[id(owner)]):
                node.map.gpu_min_warps_per_eu = 1
                decided += 1
        return decided or None
