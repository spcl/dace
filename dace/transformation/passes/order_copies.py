# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pass that turns the order of copies into ordering edges."""

from typing import Any

from ordered_set import OrderedSet

from dace import SDFG, SDFGState, data, properties, subsets
from dace.sdfg import nodes
from dace.sdfg import utils as sdutils
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.passes.insert_explicit_copies import (
    competing_accesses,
    container_behind,
    nodes_by_container,
)


def order_copies(state: SDFGState) -> int:
    """Orders every copy edge of ``state`` before the accesses that must see it done.

    A copy edge is a copy made when its source is visited. An access behind the source that writes what the copy reads,
    or touches what it writes, comes after the copy, but the graph shows only that it comes after the source. The added
    edge leaves the target of the copy.

    :param state: The state to add ordering edges to.
    :returns: The number of edges added.
    """
    copies = [
        edge
        for edge in state.edges()
        if isinstance(edge.src, nodes.AccessNode)
        and isinstance(edge.dst, nodes.AccessNode)
        and not edge.data.is_empty()
        and edge.dst_conn != "set"
        and not any(
            isinstance(end.desc(state.sdfg), data.View) and sdutils.get_view_edge(state, end) is edge
            for end in (edge.src, edge.dst)
        )
    ]
    if not copies:
        return 0
    added = 0
    by_container = nodes_by_container(state)
    for edge in copies:
        source, target = edge.src, edge.dst
        later: list[nodes.Node] = []
        for end, subset, reads in (
            (source, edge.data.get_src_subset(edge, state), False),
            (target, edge.data.get_dst_subset(edge, state), True),
        ):
            others = [n for n in by_container[container_behind(state, end)] if n is not source and n is not target]
            if others:
                subset = subset or subsets.Range.from_array(end.desc(state.sdfg))
                later += competing_accesses(state, end, others, subset, reads=reads)
        if not later:
            continue
        after_source = sdutils.find_downstream_nodes(source, state)
        for other in OrderedSet(later):
            if other is source or other is target or other not in after_source:
                continue
            if target in sdutils.find_downstream_nodes(other, state):
                continue
            if other not in sdutils.find_downstream_nodes(target, state):
                state.add_order(target, other)
                added += 1
    return added


@properties.make_properties
@transformation.explicit_cf_compatible
class OrderCopies(ppl.Pass):
    """Turns the order of copies into ordering edges (see :func:`order_copies`), before a pass splits or reorders
    states."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.States | ppl.Modifies.AccessNodes))

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        """Orders the copies of ``sdfg`` and its nested SDFGs.

        :param sdfg: The SDFG to add ordering edges to.
        :returns: The number of edges added, or None if none.
        """
        return sum(order_copies(state) for sd in sdfg.all_sdfgs_recursive() for state in sd.states()) or None
