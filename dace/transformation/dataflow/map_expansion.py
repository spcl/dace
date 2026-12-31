# Copyright 2019-2023 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains classes that implement the map-expansion transformation."""

import dace
from dace import dtypes
from dace.properties import EnumProperty, Property, make_properties
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.transformation import transformation as pm
from dace.transformation.refusal import Refusal
from dace.transformation.safe import maps as safe_maps


@make_properties
class MapExpansion(pm.SingleStateTransformation):
    """Implements the map-expansion pattern.

    Map-expansion takes an N-dimensional map and expands it.
    It will generate the k nested unidimensional map and a (N-k)-dimensional inner most map.
    If k is not specified all maps are expanded.

    New edges abide by the following rules:
      1. If there are no edges coming from the outside, use empty memlets
      2. Edges with IN_* connectors replicate along the maps
      3. Edges for dynamic map ranges replicate until reaching range(s)
    """

    map_entry = pm.PatternNode(nodes.MapEntry)

    inner_schedule = EnumProperty(
        category="Scheduling",
        desc="Schedule for inner maps",
        dtype=dtypes.ScheduleType,
        default=dtypes.ScheduleType.Sequential,
        allow_none=True,
    )
    expansion_limit = Property(
        category="Parameters",
        desc="How many unidimensional maps will be created, known as k. If None, the default no limit is in place.",
        dtype=int,
        allow_none=True,
        default=None,
    )

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    @staticmethod
    def annotates_memlets():
        # ``apply`` propagates the expanded scope itself; the union an outer memlet holds is unchanged
        return True

    def can_be_applied(self, graph: dace.SDFGState, expr_index: int, sdfg: dace.SDFG, permissive: bool = False):
        # A candidate subgraph matches the map-expansion pattern when it
        # includes an N-dimensional map, with N greater than one.
        if not self.map_entry.map.get_param_num() > 1:
            return Refusal("The map does not have more than one dimension", self.map_entry)
        return True

    def dimensions_per_map(self, current_map: nodes.Map) -> list[int]:
        """
        Returns the number of dimensions of each of the nested maps that the expansion makes of a map, from the
        outermost inwards: one dimension per map, or, with an expansion limit of ``k``, ``k`` maps with one dimension
        and an innermost map with the rest.

        :param current_map: The map to expand.
        :return: The number of dimensions of each map.
        """
        dimensions = current_map.get_param_num()
        limit = self.expansion_limit
        if limit is not None and not isinstance(limit, int):
            raise TypeError(f"Does not know how to handle type {type(limit).__name__}")
        # A limit that is not positive is invalid, and one that leaves a single dimension changes nothing
        if limit is None or limit <= 0 or dimensions - limit <= 1:
            return [1] * dimensions
        return [1] * limit + [dimensions - limit]

    def apply(self, graph: dace.SDFGState, sdfg: dace.SDFG):
        map_entry = self.map_entry
        dimensions_per_map = self.dimensions_per_map(map_entry.map)
        if len(dimensions_per_map) < 2:
            return None
        # The inner maps take the kind of schedule only: the attributes configure the original (outermost) map
        inner_schedule = self.inner_schedule or dtypes.ScheduleType[map_entry.map.schedule.name]
        entries = safe_maps.expand_map_dimensions(graph, map_entry, dimensions_per_map)
        if not entries:
            raise ValueError(f"The map cannot be expanded: {entries}")
        for entry in entries[1:]:
            entry.map.schedule = inner_schedule
        return entries
