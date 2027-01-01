# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains classes that implement the map-collapse transformation."""

from dace.properties import make_properties
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import SDFGState
from dace.transformation import transformation
from dace.transformation.refusal import Refusal
from dace.transformation.safe import maps as safe_maps


@make_properties
class MapCollapse(transformation.TransactionalSingleStateTransformation):
    """Implements the Map Collapse pattern.

    Map-collapse takes two nested maps with M and N dimensions respectively,
    and collapses them to a single M+N dimensional map.

    The change itself is :func:`~dace.transformation.safe.maps.merge_nested_maps`. This class adds that the two maps
    must have the same schedule, unless the transformation is permissive: a choice, not a condition of the change.
    """

    certified = True

    outer_map_entry = transformation.PatternNode(nodes.MapEntry)
    inner_map_entry = transformation.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.outer_map_entry, cls.inner_map_entry)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        outer_map_entry: nodes.MapEntry = self.outer_map_entry
        inner_map_entry: nodes.MapEntry = self.inner_map_entry
        if not permissive:
            if inner_map_entry.map.schedule.name != outer_map_entry.map.schedule.name:
                return Refusal(
                    "The inner and the outer map have different schedules",
                    inner_map_entry.map.schedule,
                    outer_map_entry.map.schedule,
                )

        return super().can_be_applied(graph, expr_index, sdfg, permissive)

    def match_to_str(self, graph):
        outer_map_entry = self.outer_map_entry
        inner_map_entry = self.inner_map_entry

        return " -> ".join(
            entry.map.label + ": " + str(entry.map.params) for entry in [outer_map_entry, inner_map_entry]
        )

    def apply(self, graph: SDFGState, sdfg: SDFG) -> tuple[nodes.MapEntry, nodes.MapExit]:
        """
        Collapses two maps into one.

        :param sdfg: The SDFG to apply the transformation to.
        :return: A 2-tuple of the new map entry and exit nodes.
        """
        merged_entry = safe_maps.merge_nested_maps(graph, self.outer_map_entry, self.inner_map_entry)
        if isinstance(merged_entry, Refusal):
            return merged_entry
        return merged_entry, graph.exit_node(merged_entry)
