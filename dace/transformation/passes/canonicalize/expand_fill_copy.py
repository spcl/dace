# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fill and copy library nodes as the maps they stand for, so fusion joins them with their producers and consumers."""

from typing import Any

from dace import SDFG, dtypes
from dace.libraries.standard.helper import collapse_to_elements
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.cpu_specialization.hoist_parallel_region import expand_in_place

#: The map expansion of each node.
MAP_EXPANSION = {FillLibraryNode: "pure", CopyLibraryNode: "MappedTasklet"}


def expands_to_map(node: Any, state: SDFGState) -> bool:
    """Whether ``node`` is a fill, or a copy within one storage and of one rank."""
    if type(node) not in MAP_EXPANSION:
        return False
    if isinstance(node, FillLibraryNode):
        return True
    if node.src_storage(state) != node.dst_storage(state):
        return False
    _, inp, in_subset, _, out, out_subset = node.validate(state.sdfg, state)
    return len(collapse_to_elements(in_subset, inp.strides)[0]) == len(collapse_to_elements(out_subset, out.strides)[0])


@transformation.explicit_cf_compatible
class ExpandFillCopy(ppl.Pass):
    """Expand every fill and copy library node :func:`expands_to_map` admits to its map and inline it."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Nodes

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: How many nodes were expanded, or ``None`` if none was."""
        found = [(n, s) for n, s in sdfg.all_nodes_recursive() if expands_to_map(n, s)]
        for node, state in found:
            for entry in expand_in_place(node, state, MAP_EXPANSION[type(node)]):
                # The expansion picks a schedule for where the node sits (one core inside a parallel map); the
                # canonical form leaves every host map's schedule to specialization, so fusion sees equal schedules
                if entry.map.schedule == dtypes.ScheduleType.Sequential and not is_devicelevel_gpu(
                    state.sdfg, state, entry
                ):
                    entry.map.schedule = dtypes.ScheduleType.Default
        return len(found) or None
