# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains classes that implement the trivial-map-elimination transformation."""

import dace
from dace.properties import make_properties
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.transformation import safe, transformation
from dace.transformation.refusal import Refusal
from dace.transformation.safe import maps as safe_maps


@make_properties
class TrivialMapElimination(transformation.SingleStateTransformation):
    """Implements the Trivial-Map Elimination pattern.

    Trivial-Map Elimination removes all dimensions containing only one
    element from a map. If this applies to all ranges the map is removed.
    Example: Map[i=0:I,j=7] -> Map[i=0:I]
    Example: Map[i=0  ,j=7] -> nothing

    There are some special cases:
    - GPU maps are ignored as they are syntactically needed.
    - If all map ranges are trivial and the map has dynamic map ranges,
        the map is not removed, and one map parameter is retained.

    The change itself is :func:`~dace.transformation.safe.maps.remove_all_singleton_map_dimensions`.
    """

    map_entry = transformation.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        map_entry = self.map_entry

        if map_entry.map.schedule in dace.dtypes.GPU_SCHEDULES:
            return Refusal("The map has a GPU schedule", map_entry, map_entry.map.schedule)
        if not any(r[0] == r[1] for r in map_entry.map.range):
            return Refusal("No dimension of the map has the same start and end", map_entry.map.range)
        if (map_entry.map.get_param_num()) == 1 and (
            any(not e.dst_conn.startswith("IN_") for e in graph.in_edges(map_entry) if not e.data.is_empty())
        ):
            # There is only one map parameter and there are dynamic map ranges, this can not be resolved.
            return Refusal(
                "The only dimension of the map cannot be removed because its range depends on dynamic inputs", map_entry
            )
        return safe.can_be_applied(safe_maps.remove_all_singleton_map_dimensions, graph, map_entry)

    def apply(self, graph, sdfg):
        safe.apply_or_raise(safe_maps.remove_all_singleton_map_dimensions, graph, self.map_entry)
