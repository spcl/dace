# Copyright 2019-2023 ETH Zurich and the DaCe authors. All rights reserved.
"""Implements the map interchange transformation."""

from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.transformation import safe, transformation
from dace.transformation.safe import maps as safe_maps


class MapInterchange(transformation.SingleStateTransformation):
    """Implements the map-interchange transformation.

    Map-interchange takes two nested maps and interchanges their position.

    The change itself is :func:`~dace.transformation.safe.maps.interchange_maps`.
    """

    outer_map_entry = transformation.PatternNode(nodes.MapEntry)
    inner_map_entry = transformation.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.outer_map_entry, cls.inner_map_entry)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        return safe.can_be_applied(safe_maps.interchange_maps, graph, self.outer_map_entry, self.inner_map_entry)

    def apply(self, graph: SDFGState, sdfg: SDFG):
        outer_map = self.outer_map_entry.map
        inner_map = self.inner_map_entry.map
        outer_properties = (outer_map.label, outer_map.schedule)
        inner_properties = (inner_map.label, inner_map.schedule)
        new_outer_entry, new_inner_entry = safe.apply_or_raise(
            safe_maps.interchange_maps, graph, self.outer_map_entry, self.inner_map_entry
        )
        # Each map keeps its name and its schedule in its new place
        new_outer_entry.map.label, new_outer_entry.map.schedule = inner_properties
        new_inner_entry.map.label, new_inner_entry.map.schedule = outer_properties

    @staticmethod
    def annotates_memlets():
        return True
