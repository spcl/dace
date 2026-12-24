# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stores of undefined contents: ``np.empty`` in a loop body gives the array anew in every iteration.

The Python frontend writes such an array whole with a tasklet that has no code. To every pass that is a store like the
fill of ``np.zeros``: it hides what an earlier iteration left, so the array is private to the iteration. Once the loops
are lifted nothing needs it, and :class:`DropUndefinedStores` takes it out: canonicalize and auto_optimize ahead of
fusion, else the offloading or the code generator."""

from typing import Any

from dace import SDFG, Memlet
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.sdfg.utils import data_out_edges
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.analysis.analysis import stores_undefined
from dace.transformation.passes.canonicalize.dead_stores import drop_writer


def remove_if_only_ordering(state: SDFGState, node: nodes.Node) -> None:
    """Remove ``node`` if no data passes through it any more, and every tasklet behind it that only orders others. The
    nodes around them take the order over."""
    if any(not edge.data.is_empty() for edge in state.all_edges(node)):
        return
    before, behind = list(state.predecessors(node)), list(state.successors(node))
    state.remove_node(node)
    for later in behind:
        for earlier in before:
            # A scope entry runs ahead of all of its scope
            implied = isinstance(earlier, nodes.EntryNode) and state.in_degree(later) > 0
            if not implied and not state.edges_between(earlier, later):
                state.add_nedge(earlier, later, Memlet())
        if isinstance(later, nodes.Tasklet) and not later.in_connectors and not later.out_connectors:
            if not later.code.as_string.strip() and not later.has_side_effects(state.sdfg):
                remove_if_only_ordering(state, later)


def drop_undefined_store(state: SDFGState, tasklet: nodes.Tasklet) -> None:
    """Remove the ``tasklet`` that stores undefined contents. What ran ahead of it still runs ahead of what uses the
    array."""
    written = [edge.dst for edge in data_out_edges(state, tasklet)]
    for edge in state.in_edges(tasklet):
        for node in written:
            state.add_nedge(edge.src, node, Memlet())
    drop_writer(state, tasklet)
    for node in written:
        if node in state.nodes():
            remove_if_only_ordering(state, node)


@transformation.explicit_cf_compatible
class DropUndefinedStores(ppl.Pass):
    """Remove the tasklets that store undefined contents, keeping the order they gave."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Drop every store of undefined contents in ``sdfg`` and its nested SDFGs; returns how many went."""
        dropped = 0
        for sd in sdfg.all_sdfgs_recursive():
            for state in sd.states():
                for tasklet in [node for node in state.nodes() if stores_undefined(state, node)]:
                    drop_undefined_store(state, tasklet)
                    dropped += 1
        return dropped or None
