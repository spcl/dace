# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A copy of one element inside a map is a tasklet in the canonical form: ``__out = __in``.

:class:`~dace.transformation.passes.canonicalize.eliminate_trivial_tasklets.EliminateTrivialTasklets` turns copy
tasklets into access-node copies so the scalar folds can remove the copied scalar. A copy no fold removed (a scalar
with several readers, such as a guard's ``y_index = y[i]``) goes back to a tasklet here: an access-node copy hides
the element from passes that move dataflow between scopes (MapFission widens the scalar but not a copy's other
subset)."""

import copy
from typing import Any

from dace import SDFG, Memlet, data, symbolic
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import SDFGState
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation


def one_element_copy(sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether ``edge`` copies one element from an access node or a map entry into an access node, between two
    containers that are not views."""
    memlet = edge.data
    if not isinstance(edge.dst, nodes.AccessNode) or not isinstance(edge.src, (nodes.AccessNode, nodes.MapEntry)):
        return False
    if memlet.is_empty() or memlet.dynamic or memlet.wcr is not None or memlet.subset is None:
        return False
    source = state.memlet_path(edge)[0].src
    if not isinstance(source, nodes.AccessNode) or source.data == edge.dst.data:
        return False
    if any(isinstance(sdfg.arrays[name], data.View) for name in (source.data, edge.dst.data)):
        return False
    return symbolic.equal(memlet.subset.num_elements(), 1) is True


def to_tasklet(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> None:
    """Replace the copy ``edge`` by a ``__out = __in`` tasklet."""
    source = state.memlet_path(edge)[0].src.data
    src_subset = copy.deepcopy(edge.data.get_src_subset(edge, state))
    dst_subset = copy.deepcopy(edge.data.get_dst_subset(edge, state))
    load = state.add_tasklet(f"copy_{source}", {"__in"}, {"__out"}, "__out = __in")
    state.add_edge(edge.src, edge.src_conn, load, "__in", Memlet(data=source, subset=src_subset))
    state.add_edge(load, "__out", edge.dst, edge.dst_conn, Memlet(data=edge.dst.data, subset=dst_subset))
    state.remove_edge(edge)


@transformation.explicit_cf_compatible
class OneElementCopiesToTasklets(ppl.Pass):
    """Turn every one-element access-node copy inside a map into a copy tasklet; see the module docstring. A copy
    outside every map moves no dataflow between scopes and stays a copy (on the GPU a device copy, not a one-thread
    kernel)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        converted = 0
        for nested in sdfg.all_sdfgs_recursive():
            for state in nested.states():
                scope = state.scope_dict()
                inside = [e for e in state.edges() if scope[e.dst] is not None]
                for edge in [e for e in inside if one_element_copy(nested, state, e)]:
                    to_tasklet(state, edge)
                    converted += 1
        return converted or None
