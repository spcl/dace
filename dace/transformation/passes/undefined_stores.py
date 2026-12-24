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
from dace.sdfg.utils import data_in_edges, data_out_edges
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.canonicalize.dead_stores import drop_writer


def stores_undefined(state: SDFGState, node: nodes.Node) -> bool:
    """Whether ``node`` is a tasklet that stores without computing or reading anything."""
    return (
        isinstance(node, nodes.Tasklet)
        and not node.code.as_string.strip()
        and not data_in_edges(state, node)
        and bool(data_out_edges(state, node))
        and not node.has_side_effects(state.sdfg)
    )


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
                    written = [edge.dst for edge in data_out_edges(state, tasklet)]
                    # What ran ahead of the store still runs ahead of what uses the array
                    for edge in state.in_edges(tasklet):
                        for node in written:
                            state.add_nedge(edge.src, node, Memlet())
                    drop_writer(state, tasklet)
                    state.remove_nodes_from(
                        [node for node in written if node in state.nodes() and state.degree(node) == 0]
                    )
                    dropped += 1
        return dropped or None
