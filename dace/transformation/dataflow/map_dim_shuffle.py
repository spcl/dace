# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Implements the map-dim shuffle transformation."""

from dace.properties import ListProperty, make_properties
from dace.sdfg import SDFG, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import SDFGState
from dace.transformation import safe, transformation
from dace.transformation.refusal import Refusal
from dace.transformation.safe import maps as safe_maps


@make_properties
class MapDimShuffle(transformation.SingleStateTransformation):
    """Implements the map-dim shuffle transformation.

    MapDimShuffle takes a map and a list of params.
    It reorders the dimensions in the map such that it matches the list.

    The change itself is :func:`~dace.transformation.safe.maps.permute_map_dimensions`.
    """

    map_entry = transformation.PatternNode(nodes.MapEntry)

    # Properties
    parameters = ListProperty(
        element_type=str, default=None, category="Parameters", desc="Desired order of map parameters"
    )

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        map_entry: nodes.MapEntry = self.map_entry
        if self.parameters is None:
            return Refusal("No new order of the map parameters was given", map_entry)
        return safe.can_be_applied(safe_maps.permute_map_dimensions, graph, map_entry, list(self.parameters))

    def apply(self, graph: SDFGState, sdfg: SDFG):
        safe.apply_or_raise(safe_maps.permute_map_dimensions, graph, self.map_entry, list(self.parameters))
