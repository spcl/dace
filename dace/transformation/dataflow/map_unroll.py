# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy
import itertools

from dace import SDFG, dtypes, symbolic
from dace import data as dt
from dace.sdfg import InterstateEdge, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.replace import replace_properties_dict
from dace.sdfg.state import SDFGState, StateSubgraphView
from dace.transformation import transformation
from dace.transformation.dataflow.trivial_map_elimination import inline_freed_nested_sdfgs


class MapUnroll(transformation.SingleStateTransformation):
    """Unrolls a constant-range top-level map by replicating its subgraph once per iteration,
    including any local-only data containers and nested SDFGs."""

    map_entry = transformation.PatternNode(nodes.MapEntry)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.map_entry)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        map_entry = self.map_entry
        # Must be top-level map
        if graph.scope_dict()[map_entry] is not None:
            return False
        # A thread team, whatever it iterates: each thread runs its body once
        if map_entry.map.schedule == dtypes.ScheduleType.CPU_Persistent:
            return False
        # Flattening a device map strands its body on the host, still touching GPU_Global memory.
        # Only permissive callers (that delete the writes afterwards) may do it.
        if not permissive and map_entry.map.schedule in dtypes.GPU_SCHEDULES:
            return False
        # All map ranges must be constant
        try:
            for begin, end, step in map_entry.map.range:
                symbolic.evaluate(begin, sdfg.constants)
                symbolic.evaluate(end, sdfg.constants)
                symbolic.evaluate(step, sdfg.constants)
        except TypeError:
            return False
        return True

    def apply(self, state: SDFGState, sdfg: SDFG):
        from dace.transformation.dataflow import TrivialMapElimination

        map_entry = self.map_entry

        # Each copy repeats the map, what it feeds, and the inputs of those. A computation that only shares an input
        # with the map is not part of it: repeated, it would run once per copy.
        downstream = sdutil.find_downstream_nodes(map_entry, state)
        downstream.add(map_entry)
        repeated = set(downstream)
        for node in downstream:
            repeated |= sdutil.find_upstream_nodes(node, state)
        subgraph = StateSubgraphView(state, [n for n in state.nodes() if n in repeated])

        # Local memories to replicate. Views included: one binding is emitted per allocation
        # scope, so copies sharing a descriptor all read the same row.
        local_memories = [
            name
            for name in sdutil.local_transients(sdfg, subgraph, entry_node=map_entry, include_nested=True)
            if not isinstance(sdfg.arrays[name], dt.Stream)
        ]

        ranges = map_entry.map.range.ranges
        constant_ranges = []
        for r in ranges:
            begin = symbolic.evaluate(r[0], sdfg.constants)
            end = symbolic.evaluate(r[1], sdfg.constants)
            step = symbolic.evaluate(r[2], sdfg.constants)
            end += step  # Make non-inclusive
            constant_ranges.append(range(begin, end, step))
        index_tuples = itertools.product(*constant_ranges)
        # The nested SDFGs right under the map: each copy ends outside every scope
        bodies = [n for n in state.scope_children()[map_entry] if isinstance(n, nodes.NestedSDFG)]
        freed = []
        for t in index_tuples:
            suffix = "_" + "_".join(map(str, t))
            node_to_unrolled = {}
            # A name of its own: ``x`` of iteration 0 is not the ``x_0`` another container may have already
            unrolled_names = {}
            # One memo per unrolled iteration: the map's entry and exit share a single Map object, so
            # a per-node deepcopy would split that identity. Fresh for each `t` -- reusing it across
            # iterations would alias every copy onto the first one's nodes.
            memo = {}
            for node in subgraph:
                if isinstance(node, nodes.NestedSDFG):
                    # Copy node without its nested SDFG, then deepcopy the SDFG separately -- ~2x
                    # faster than a JSON round-trip, even amortized over every copy.
                    nsdfg = node.sdfg
                    node.sdfg = None
                    unrolled_node = copy.deepcopy(node, memo)
                    node.sdfg = nsdfg
                    unrolled_nsdfg = copy.deepcopy(nsdfg)
                    unrolled_nsdfg.name = nsdfg.name + suffix
                    unrolled_nsdfg.parent = state
                    unrolled_nsdfg.parent_sdfg = sdfg
                    unrolled_nsdfg.update_cfg_list([])
                    unrolled_node.sdfg = unrolled_nsdfg
                    unrolled_nsdfg.parent_nsdfg_node = unrolled_node
                else:
                    unrolled_node = copy.deepcopy(node, memo)
                    if node == map_entry:
                        # Fix the map bounds to only this iteration
                        unrolled_node.map.range = [(i, i, 1) for i in t]
                    if isinstance(node, nodes.AccessNode) and node.data in local_memories:
                        if node.data not in unrolled_names:
                            unrolled_desc = copy.deepcopy(sdfg.arrays[node.data])
                            # A container of the scope may be sized by the parameters, which the copy has none of
                            sizes = {p: str(i) for p, i in zip(map_entry.map.params, t)}
                            replace_properties_dict(unrolled_desc, sizes, sdfg=sdfg)
                            unrolled_names[node.data] = sdfg.add_datadesc(
                                node.data + suffix, unrolled_desc, find_new_name=True
                            )
                        unrolled_node.data = unrolled_names[node.data]
                state.add_node(unrolled_node)
                node_to_unrolled[node] = unrolled_node
            for src, src_conn, dst, dst_conn, memlet in subgraph.edges():
                src = node_to_unrolled[src]
                dst = node_to_unrolled[dst]
                memlet = copy.deepcopy(memlet)
                if memlet.data in unrolled_names:
                    memlet.data = unrolled_names[memlet.data]
                state.add_edge(src, src_conn, dst, dst_conn, memlet)

            for edge in subgraph.all_edges_recursive():
                if isinstance(edge, InterstateEdge):
                    for k, v in edge.data.assignments.items():
                        pass

            # Eliminate the now trivial map; its bodies are inlined once the original subgraph is gone
            TrivialMapElimination.apply_to(
                sdfg,
                options={"inline_freed": False},
                verify=False,
                annotate=False,
                save=False,
                map_entry=node_to_unrolled[map_entry],
            )
            freed += [node_to_unrolled[n] for n in bodies]

        # Removing these nodes implicitly also removes their memlets. An access node the map shares with a computation
        # beside it (the subgraph holds only the map's ancestors and descendants) stays and keeps feeding that one.
        copied = set(subgraph.nodes())
        state.remove_nodes_from(
            [n for n in copied if all(nbr in copied for nbr in (*state.predecessors(n), *state.successors(n)))]
        )

        # Reset the cfg list if new nested SDFGs were added.
        if any(isinstance(node, nodes.NestedSDFG) for node in subgraph):
            sdfg.reset_cfg_list()

        for mem in local_memories:
            sdfg.remove_data(mem)
        inline_freed_nested_sdfgs(sdfg, freed)
