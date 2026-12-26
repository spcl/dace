# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Expand fill/copy library nodes and multi-element copies to maps for fusion."""

from collections.abc import Callable
from typing import Any

from dace import SDFG, data, dtypes, symbolic
from dace.libraries.standard.helper import collapse_to_elements
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.cpu_specialization.hoist_parallel_region import expand_in_place
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from dace.transformation.passes.remove_views import RemoveViews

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


def only_read_by(sdfg: SDFG, edge: MultiConnectorEdge) -> bool:
    """Whether ``edge`` is the one read of its source's data in ``sdfg`` (the interstate edges read none)."""
    name = edge.src.data
    if any(name in e.data.free_symbols for e in sdfg.all_interstate_edges()):
        return False
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data == name and any(e is not edge and not e.data.is_empty() for e in state.out_edges(node)):
                return False
    return True


def copy_edge_to_lift(state: SDFGState, edge: MultiConnectorEdge) -> bool:
    """Whether the access-node copy ``edge`` becomes a copy library node that :func:`expands_to_map`: more than one element, between two arrays (no view) of one storage and of one rank once collapsed, out of data more than this copy reads."""
    if not isinstance(edge.src, nodes.AccessNode) or not isinstance(edge.dst, nodes.AccessNode):
        return False
    memlet = edge.data
    if memlet.is_empty() or memlet.wcr is not None or memlet.dynamic:
        return False
    src, dst = state.sdfg.arrays[edge.src.data], state.sdfg.arrays[edge.dst.data]
    if type(src) is not data.Array or type(dst) is not data.Array or src.storage != dst.storage:
        return False
    # A transient only this copy reads is removed instead: its producer writes the destination (redundant array)
    if src.transient and only_read_by(state.sdfg, edge):
        return False
    src_subset, dst_subset = memlet.get_src_subset(edge, state), memlet.get_dst_subset(edge, state)
    if src_subset is None or dst_subset is None or symbolic.equal(src_subset.num_elements(), 1) is True:
        return False
    return len(collapse_to_elements(src_subset, src.strides)[0]) == len(
        collapse_to_elements(dst_subset, dst.strides)[0]
    )


def expand_transfer_nodes(sdfg: SDFG, admits: Callable[[Any, SDFGState], bool] = expands_to_map) -> int:
    """Expand every fill and copy library node ``admits`` takes to its map and inline it.

    :param admits: :func:`expands_to_map`, or a narrowing of it.
    :returns: how many nodes were expanded.
    """
    found = [(n, s) for n, s in sdfg.all_nodes_recursive() if admits(n, s)]
    for node, state in found:
        for entry in expand_in_place(node, state, MAP_EXPANSION[type(node)]):
            # The expansion picks a schedule for where the node sits (one core inside a parallel map); the
            # canonical form leaves every host map's schedule to specialization, so fusion sees equal schedules
            if entry.map.schedule == dtypes.ScheduleType.Sequential and not is_devicelevel_gpu(
                state.sdfg, state, entry
            ):
                entry.map.schedule = dtypes.ScheduleType.Default
    if found:
        # Inlining an expansion leaves a view of each operand between the map and the array
        RemoveViews().apply_pass(sdfg, {})
    return len(found)


@transformation.explicit_cf_compatible
class ExpandFillCopy(ppl.Pass):
    """Make every multi-element copy edge a copy node, then :func:`expand_transfer_nodes`."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return modified & ppl.Modifies.Nodes

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """:returns: How many nodes were expanded, or ``None`` if none was."""
        InsertExplicitCopies(only=copy_edge_to_lift).apply_pass(sdfg, {})
        return expand_transfer_nodes(sdfg) or None
