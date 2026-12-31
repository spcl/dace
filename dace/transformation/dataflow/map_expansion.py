# Copyright 2019-2023 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains classes that implement the map-expansion transformation."""

import copy

import dace
from dace import dtypes, subsets, symbolic
from dace.properties import EnumProperty, Property, make_properties
from dace.sdfg import nodes, propagation
from dace.sdfg import utils as sdutil
from dace.sdfg.propagation import propagate_memlets_scope
from dace.sdfg.state import SymbolResolver
from dace.sdfg.utils import consolidate_edges_scope
from dace.transformation import transformation as pm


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
    split_at = Property(
        category="Parameters",
        desc="If set, split into exactly two maps instead: the first ``split_at`` dimensions outside (keeping the "
        "schedule), the rest inside (``inner_schedule``).",
        dtype=int,
        allow_none=True,
        default=None,
    )

    #: A resolver shared by the caller's expansions, so the SDFG's facts are derived once for all of them; not a
    #: property, as it is never serialized. Valid while the caller changes nothing but the maps it expands.
    symbols: SymbolResolver | None = None

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    @staticmethod
    def annotates_memlets():
        # ``apply`` propagates the expanded scope itself; the union an outer memlet holds is unchanged
        return True

    def can_be_applied(self, graph: dace.SDFGState, expr_index: int, sdfg: dace.SDFG, permissive: bool = False):
        # A candidate subgraph matches the map-expansion pattern when it
        # includes an N-dimensional map, with N greater than one, and ``split_at`` leaves dimensions on both sides.
        params = self.map_entry.map.get_param_num()
        return params > 1 and (self.split_at is None or 0 < self.split_at < params)

    def generate_new_maps(self, current_map: nodes.Map):
        if self.split_at is not None:
            k, ranges, tiles = self.split_at, current_map.range.ranges, current_map.range.tile_sizes
            outer = nodes.Map(current_map.label, current_map.params[:k], subsets.Range(ranges[:k]))
            inner = nodes.Map(
                current_map.label + "_inner",
                current_map.params[k:],
                subsets.Range(ranges[k:]),
                schedule=self.inner_schedule or current_map.schedule,
            )
            outer.range.tile_sizes, inner.range.tile_sizes = tiles[:k], tiles[k:]
            return [outer, inner]
        if self.expansion_limit is None:
            full_expand = True
        elif isinstance(self.expansion_limit, int):
            full_expand = False
            if self.expansion_limit <= 0:  # These are invalid, so we make a full expansion
                full_expand = True
            elif (self.map_entry.map.get_param_num() - self.expansion_limit) <= 1:
                full_expand = True
        else:
            raise TypeError(f"Does not know how to handle type {type(self.expansion_limit).__name__}")

        # The inner maps take the kind of schedule only: the attributes configure the original (outermost) map
        inner_schedule = self.inner_schedule or dtypes.ScheduleType[current_map.schedule.name]
        if full_expand:
            new_maps = [
                nodes.Map(
                    current_map.label + "_" + str(param),
                    [param],
                    subsets.Range([param_range]),
                    schedule=inner_schedule if dim != 0 else current_map.schedule,
                )
                for dim, param, param_range in zip(
                    range(len(current_map.params)), current_map.params, current_map.range
                )
            ]
            for i, new_map in enumerate(new_maps):
                new_map.range.tile_sizes[0] = current_map.range.tile_sizes[i]

        else:
            k = self.expansion_limit
            new_maps: list[nodes.Map] = []

            # Unidimensional maps
            for dim in range(0, k):
                dim_param = current_map.params[dim]
                dim_range = current_map.range.ranges[dim]
                dim_tile = current_map.range.tile_sizes[dim]
                new_maps.append(
                    nodes.Map(
                        current_map.label + "_" + str(dim_param),
                        [dim_param],
                        subsets.Range([dim_range]),
                        schedule=inner_schedule if dim != 0 else current_map.schedule,
                    )
                )
                new_maps[-1].range.tile_sizes[0] = dim_tile

            # Multidimensional maps
            mdim_params = current_map.params[k:]
            mdim_ranges = current_map.range.ranges[k:]
            mdim_tiles = current_map.range.tile_sizes[k:]
            new_maps.append(
                nodes.Map(
                    current_map.label,  # The original name
                    mdim_params,
                    mdim_ranges,
                    schedule=inner_schedule,
                )
            )
            new_maps[-1].range.tile_sizes = mdim_tiles
        return new_maps

    def apply(self, graph: dace.SDFGState, sdfg: dace.SDFG):
        # Extract the map and its entry and exit nodes.
        map_entry = self.map_entry
        map_exit = graph.exit_node(map_entry)
        current_map = map_entry.map

        # Generate the new maps that we should use.
        new_maps = self.generate_new_maps(current_map)

        if not new_maps:  # No changes should be made -> noops
            return

        # Reuse the map that is already existing for the first one.
        current_map.params = new_maps[0].params
        current_map.range = new_maps[0].range
        # ``collapse`` counts the loops the schedule fuses, and the reused map has fewer of them
        # now; leaving it stale emits ``collapse(2)`` on a one-dimensional loop.
        schedule = current_map.schedule
        if schedule == dtypes.ScheduleType.CPU_Multicore and schedule.collapse > len(current_map.params):
            current_map.schedule = schedule.replace(collapse=len(current_map.params))
        new_maps.pop(0)

        # Create new map entries and exits
        entries = [nodes.MapEntry(new_map) for new_map in new_maps]
        exits = [nodes.MapExit(new_map) for new_map in new_maps]

        # Create edges, abiding by the following rules:
        # 1. If there are no edges coming from the outside, use empty memlets
        # 2. Edges with IN_* connectors replicate along the maps
        # 3. Edges for dynamic map ranges replicate until reaching range(s)
        for edge in list(graph.out_edges(map_entry)):
            if edge.src_conn is not None and edge.src_conn not in entries[-1].out_connectors:
                entries[-1].add_out_connector(edge.src_conn)

            graph.add_edge(entries[-1], edge.src_conn, edge.dst, edge.dst_conn, memlet=copy.deepcopy(edge.data))
            graph.remove_edge(edge)

        if graph.in_degree(map_entry) == 0 or all(
            e.dst_conn is None or not e.dst_conn.startswith("IN_") for e in graph.in_edges(map_entry)
        ):
            graph.add_memlet_path(map_entry, *entries, memlet=dace.Memlet(), propagate=False)
        else:
            for edge in graph.in_edges(map_entry):
                if edge.dst_conn is None:
                    continue
                if not edge.dst_conn.startswith("IN_"):
                    continue

                in_conn = edge.dst_conn
                out_conn = "OUT_" + in_conn[3:]
                if in_conn not in entries[-1].in_connectors:
                    graph.add_memlet_path(
                        map_entry,
                        *entries,
                        memlet=copy.deepcopy(edge.data),
                        src_conn=out_conn,
                        dst_conn=in_conn,
                        propagate=False,
                    )

        # Modify dynamic map ranges
        dynamic_edges = dace.sdfg.dynamic_map_inputs(graph, map_entry)
        for edge in dynamic_edges:
            # Remove old edge and connector
            graph.remove_edge(edge)
            edge.dst.remove_in_connector(edge.dst_conn)

            # Propagate to each range it belongs to
            path = []
            for mapnode in [map_entry] + entries:
                path.append(mapnode)
                if any(edge.dst_conn in map(str, symbolic.symlist(r)) for r in mapnode.map.range):
                    graph.add_memlet_path(
                        edge.src, *path, memlet=edge.data, src_conn=edge.src_conn, dst_conn=edge.dst_conn
                    )

        # Create new map exits
        for edge in graph.in_edges(map_exit):
            graph.remove_edge(edge)
            graph.add_memlet_path(
                edge.src,
                *exits[::-1],
                map_exit,
                memlet=edge.data,
                src_conn=edge.src_conn,
                dst_conn=edge.dst_conn,
                propagate=False,
            )

        # Only the new scopes need memlets: the expanded map covers the same iterations, so what crosses its own
        # entry and exit (and every scope around it) is unchanged. Innermost first, each scope from the one inside it,
        # propagated before it is consolidated: a union taken first replaces each lane's memlet, and a reduction into
        # one column of an array becomes a plain store to the whole row (fuse_elementwise_into_gemv).
        symbols = self.symbols if self.symbols is not None else SymbolResolver()
        # The expanded map kept its entry node with fewer parameters: what was resolved for its scope is stale
        symbols.forget_scope(graph, map_entry)
        # New scopes innermost first, so each outer scope sees its inner memlets propagated
        for entry, exit_ in zip(reversed(entries), reversed(exits)):
            propagation._propagate_node(graph, entry, symbols)
            propagation._propagate_node(graph, exit_, symbols)
            consolidate_edges_scope(graph, entry, symbols)
            consolidate_edges_scope(graph, exit_, symbols)
        # Two connectors of one container the inner scopes merged change what crosses the map: propagate outwards.
        if consolidate_edges_scope(graph, map_entry, symbols) + consolidate_edges_scope(graph, map_exit, symbols):
            propagate_memlets_scope(sdfg, graph, graph.scope_tree()[map_entry], symbols=symbols)

        return [map_entry] + entries
