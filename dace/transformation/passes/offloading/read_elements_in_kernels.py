# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A kernel reads a single element itself."""

from copy import deepcopy
from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, data, properties
from dace.sdfg import SDFG, SDFGState, nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.transformation import explicit_cf_compatible


@properties.make_properties
@explicit_cf_compatible
class ReadElementsInKernels(ppl.Pass):
    """Moves a single-element copy into the map that alone reads it: ``A -> s -> Map`` becomes ``A -> Map -> s``."""

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        :return: how many copies moved, or None if none did.
        """
        moved = 0
        for level in helpers.host_levels(sdfg):
            for state in level.states():
                for map_entry in [node for node in state.nodes() if isinstance(node, nodes.MapEntry)]:
                    for access in OrderedSet(state.predecessors(map_entry)):
                        if is_movable_copy(level, state, access):
                            rewire_access_into_map(state, access, map_entry)
                            moved += 1
        return moved or None


def is_movable_copy(sdfg: SDFG, state: SDFGState, access: nodes.Node) -> bool:
    """A single-element container copied from another container and read only through a pass-through connector of
    one map (another reader would be left inside the map's scope; a dynamic input is not passed-on data; an empty
    memlet only orders, it copies nothing). If the state writes the other container again, the kernel would read the new
    value."""
    return (
        isinstance(access, nodes.AccessNode)
        and state.in_degree(access) == 1
        and state.out_degree(access) == 1
        and isinstance(state.in_edges(access)[0].src, nodes.AccessNode)
        and not state.in_edges(access)[0].data.is_empty()
        and isinstance(state.out_edges(access)[0].dst, nodes.MapEntry)
        and (state.out_edges(access)[0].dst_conn or "").startswith("IN_")
        and (isinstance(sdfg.arrays[access.data], data.Scalar) or helpers.is_length1_array(access.data, sdfg))
        and not any(
            node.data == state.in_edges(access)[0].src.data and state.in_degree(node) > 0
            for node in state.data_nodes()
            if node is not state.in_edges(access)[0].src
        )
    )


def rewire_access_into_map(state: SDFGState, access: nodes.AccessNode, map_entry: nodes.MapEntry) -> None:
    """Rewire ``B -> access -> map -> C`` into ``B -> map -> access -> C``."""
    source_edge = state.in_edges(access)[0]
    access_to_map = state.out_edges(access)[0]
    old_in = access_to_map.dst_conn
    old_out = "OUT_" + old_in[len("IN_") :]

    connector = map_entry.next_connector(access.data)
    in_conn, out_conn = f"IN_{connector}", f"OUT_{connector}"
    map_entry.add_in_connector(in_conn)
    map_entry.add_out_connector(out_conn)
    state.remove_edge(source_edge)
    outer, inner = deepcopy(source_edge.data), deepcopy(source_edge.data)
    clear_other_subset(outer, source_edge.src, map_entry)
    clear_other_subset(inner, map_entry, access)
    state.add_edge(source_edge.src, source_edge.src_conn, map_entry, in_conn, outer)
    state.add_edge(map_entry, out_conn, access, None, inner)

    # The access now feeds the map's readers directly.
    readers = [edge for edge in state.out_edges(map_entry) if edge.src_conn == old_out]
    map_entry.remove_in_connector(old_in)
    map_entry.remove_out_connector(old_out)
    state.remove_edge(access_to_map)
    for edge in readers:
        memlet = deepcopy(edge.data)
        clear_other_subset(memlet, access, edge.dst)
        state.add_edge(access, None, edge.dst, edge.dst_conn, memlet)
        state.remove_edge(edge)


def clear_other_subset(memlet: Memlet, src: nodes.Node, dst: nodes.Node) -> None:
    """Drop ``other_subset`` once the edge no longer runs between two containers."""
    if not isinstance(src, nodes.AccessNode) or not isinstance(dst, nodes.AccessNode):
        memlet.other_subset = None
