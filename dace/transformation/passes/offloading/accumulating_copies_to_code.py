# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A copy that accumulates is computation."""

from typing import Any

from ordered_set import OrderedSet

import dace.transformation.passes.offloading.offloading_helpers as helpers
from dace import Memlet, properties, subsets
from dace.sdfg import SDFG, nodes
from dace.sdfg.memlet_utils import memlet_to_map
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading.launching_maps_to_loops import LaunchingMapsToLoops
from dace.transformation.transformation import explicit_cf_compatible


@properties.make_properties
@explicit_cf_compatible
class AccumulatingCopiesToCode(ppl.Pass):
    """Turns each copy with a WCR outside every map into a map, or a tasklet for one element: no transfer adds."""

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> OrderedSet[type[ppl.Pass]]:
        return OrderedSet([LaunchingMapsToLoops])

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """
        :return: how many copies became code, or None if none did.
        """
        copies = 0
        for level in helpers.host_levels(sdfg):
            for state in level.states():
                top_level = state.scope_children()[None]
                for edge in state.edges():
                    if edge.data.wcr is None or not all(
                        isinstance(node, nodes.AccessNode) and node in top_level for node in (edge.src, edge.dst)
                    ):
                        continue
                    if edge.data.num_elements() != 1:
                        memlet_to_map(edge, state, level)
                        continue
                    # A side without a subset starts at its first element.
                    source, target = (
                        subset or subsets.Range([(0, 0, 1)] * len(node.desc(level).shape))
                        for node, subset in (
                            (edge.src, edge.data.get_src_subset(edge, state)),
                            (edge.dst, edge.data.get_dst_subset(edge, state)),
                        )
                    )
                    add = state.add_tasklet(f"accumulate_{edge.dst.data}", ["__in"], ["__out"], "__out = __in")
                    state.remove_edge(edge)
                    state.add_edge(edge.src, edge.src_conn, add, "__in", Memlet(data=edge.src.data, subset=source))
                    state.add_edge(
                        add,
                        "__out",
                        edge.dst,
                        edge.dst_conn,
                        Memlet(data=edge.dst.data, subset=target, wcr=edge.data.wcr),
                    )
        return copies or None
