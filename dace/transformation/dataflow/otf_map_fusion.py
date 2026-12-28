# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
This module contains classes that implement the OTF map fusion transformation.
"""

import copy
import itertools

import sympy

from dace import data as dt
from dace import dtypes, nodes, subsets, symbolic
from dace.memlet import Memlet
from dace.properties import Property, SymbolicProperty, make_properties
from dace.sdfg import dealias
from dace.sdfg import nodes as nds
from dace.sdfg import utils as sdutil
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import SDFGState, StateSubgraphView, SymbolResolver
from dace.transformation import transformation
from dace.transformation.dataflow.local_storage import InLocalStorage, OutLocalStorage
from dace.transformation.dataflow.stream_transient import AccumulateTransient


def invariant_axes(consumer: nodes.Map, read: subsets.Subset) -> list[str]:
    """The parameters of ``consumer`` over more than one iteration that ``read`` does not name: along each, every
    iteration reads the same elements, which a fused producer would compute again."""
    named = {str(symbol) for symbol in read.free_symbols}
    return [
        param
        for param, extent in zip(consumer.params, consumer.range.size())
        if param not in named and symbolic.simplify(extent) != 1
    ]


def read_elsewhere(sdfg: SDFG, access_node: nodes.AccessNode) -> bool:
    """Whether the data ``access_node`` holds is read other than through ``access_node``.

    The fusion recomputes the producer only for the consumer in its own state. Another state that
    reads the array still needs the producer's write: npbench vexx_k's scatter key and scatter
    states read ``ikb`` after its producer was fused into an einsum operand and deleted, so the GPU
    canonicalize column scattered through uninitialized device memory.
    """
    name = access_node.data
    for state in sdfg.states():
        for node in state.data_nodes():
            if node is not access_node and node.data == name and state.out_degree(node) > 0:
                return True
    # In the function: the passes package imports this module
    from dace.transformation.passes.analysis import loop_analysis

    return name in loop_analysis.control_reads(sdfg)


@make_properties
class OTFMapFusion(transformation.SingleStateTransformation):
    """
    Performs fusion of two maps by replicating the contents of the first into the second map
    until all the input dependencies (memlets) of the second one are met.
    """

    first_map_exit = transformation.PatternNode(nds.MapExit)
    array = transformation.PatternNode(nds.AccessNode)
    second_map_entry = transformation.PatternNode(nds.MapEntry)

    identity = SymbolicProperty(category="Parameters", desc="Identity value to set", default=None, allow_none=True)
    recompute_windows = Property(
        dtype=bool,
        default=False,
        category="Parameters",
        desc="Recompute each element of a window the second map reads (a stencil read through a nested SDFG), one "
        "copy of the first map's content per element.",
    )
    recompute_invariants = Property(
        dtype=bool,
        default=True,
        category="Parameters",
        desc="Fuse a producer whose element the second map reads at every iteration of one of its axes (the read "
        "names no parameter of that axis), recomputing that element along the axis. Off, an element computed once "
        "per such axis (what loop-invariant code motion hoisted) stays computed once.",
    )

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.first_map_exit, cls.array, cls.second_map_entry)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        # General conditions
        if not sdfg.arrays[self.array.data].transient:
            return False
        # Stream elements are pushed and popped in order, not indexed, so they cannot be recomputed on the fly
        if isinstance(sdfg.arrays[self.array.data], dt.Stream):
            return False
        if graph.out_degree(self.first_map_exit) > 1:
            return False
        if graph.in_degree(self.array) > 1:
            return False

        # No non-transients in scope of first map
        first_map_entry = graph.entry_node(self.first_map_exit)
        subgraph = graph.scope_subgraph(first_map_entry, include_entry=True, include_exit=True)
        for dnode in subgraph.data_nodes():
            if not sdfg.arrays[dnode.data].transient:
                return False

        # Condition: the two maps share no data hazard other than the intermediate itself.
        # NOT covered by the scope walk above -- what a map reads through its ENTRY has its access
        # node OUTSIDE the scope subgraph, so the walk never sees it. Fusion moves the first map's
        # computation inside the second and deletes the intermediate that ordered them, so any
        # hazard the intermediate used to separate becomes an intra-map, cross-LANE one:
        #   * WAR -- first reads what second writes. polybench seidel_2d is exactly this: the
        #     producer reads ``A[i, j+2]``, the consumer writes ``A[i, j+1]``, and the fused map
        #     races above two threads while each map on its own is correct.
        #   * RAW -- first writes what second reads: a consumer lane can reach the value before
        #     the replicated producer that makes it.
        #   * WAW -- both write the same element from different lanes.
        # The intermediate is excluded on the write side only: producing it is the flow dependence
        # this transformation exists to consume. RAW and WAW are unreachable while the single
        # ``out_degree(first_map_exit) > 1`` condition above holds -- the first map then writes
        # nothing but the intermediate -- and are kept so the hazard test stays complete if that
        # condition is ever relaxed.
        def touched(edges) -> dict[str, None]:
            return dict.fromkeys(e.data.data for e in edges if e.data is not None and e.data.data is not None)

        first_reads = touched(graph.in_edges(first_map_entry))
        first_writes = touched(graph.out_edges(self.first_map_exit))
        first_writes.pop(self.array.data, None)
        second_reads = touched(graph.in_edges(self.second_map_entry))
        second_writes = touched(graph.out_edges(graph.exit_node(self.second_map_entry)))
        # Condition: the producer is the intermediate's ONLY writer in the state. Fusion deletes that
        # producer once the consumer stops reading it, which is sound only if the write it removes was
        # the array's whole definition. polybench correlation is the counterexample: ``stddev =
        # sqrt(...)`` followed by ``stddev[stddev <= eps] = replacement``, whose masked write reaches
        # some elements and leaves the rest holding what the producer wrote. Deleting the producer
        # leaves those elements uninitialized -- wrong numbers, and a graph that still validates.
        written = 0
        for dnode in graph.data_nodes():
            if dnode.data == self.array.data and graph.in_degree(dnode) > 0:
                written += 1
                if written > 1:
                    return False
        # A producer that also READS the intermediate updates it in place: its copy would write the
        # per-iteration buffer while still reading the array, which no single buffer can stand for.
        if (
            self.array.data in first_reads
            or not first_reads.keys().isdisjoint(second_writes)
            or not first_writes.keys().isdisjoint(second_reads)
            or not first_writes.keys().isdisjoint(second_writes)
        ):
            return False

        # Condition: nothing overwrites what the producer reads before the consumer runs. Fusion moves the producer's
        # reads to the consumer's iterations, so a third node writing one of those containers anywhere but before the
        # producer would now be read through. Compared on the viewed container: cloudsc's producer read the row view
        # ``zqsmix_6`` of ``zqsmix``, which a later copy in the same state rewrote.
        def viewed(node: nds.AccessNode) -> str:
            if isinstance(sdfg.arrays[node.data], dt.View):
                last = sdutil.get_last_view_node(graph, node)
                return node.data if last is None else last.data
            return node.data

        read_roots = {
            viewed(source)
            for edge in graph.in_edges(first_map_entry)
            if isinstance(source := graph.memlet_path(edge)[0].src, nds.AccessNode)
        }
        writers = [
            n
            for n in graph.data_nodes()
            if graph.in_degree(n) > 0 and not isinstance(sdfg.arrays[n.data], dt.View) and n.data in read_roots
        ]
        if writers:
            before = set(sdutil.dfs_conditional(graph, sources=[first_map_entry], reverse=True))
            if any(w not in before for w in writers):
                return False

        # Condition: Consumed is covered by produced data
        produce_edge = next(graph.edges_between(self.first_map_exit, self.array).__iter__())
        consume_edges = graph.edges_between(self.array, self.second_map_entry)
        # An empty memlet only orders the consumer after the producer; it reads nothing the consumer could recompute
        if produce_edge.data.is_empty() or any(edge.data.is_empty() for edge in consume_edges):
            return False
        # A dynamic write (a map ranging over a value it reads, ``0:Min(n, ngw[0])``) may leave part of its subset alone
        if produce_edge.data.dynamic:
            return False
        facts = SymbolResolver().facts_at(graph, self.array)
        for edge in consume_edges:
            read_memlet = edge.data
            write_memlet = produce_edge.data
            if not write_memlet.subset.covers_precise(read_memlet.subset, facts):
                return False

        # First memlets
        first_map_dims = set(self.first_map_exit.map.params)
        produce_memlets = {}
        for edge in graph.in_edges(self.first_map_exit):
            memlet = edge.data
            # An empty memlet orders a body node before the scope's end and produces nothing
            if memlet.is_empty():
                continue
            # Unique
            if memlet.data in produce_memlets:
                return False

            # Condition: Consecutive produce
            for access in memlet.subset:
                _, _, step = access
                # If we skip, we get undefined points in array
                if step != 1:
                    return False

            # Condition: Constant num_elements
            for dim_num_elements in memlet.subset.size_exact():
                syms = set(map(str, dim_num_elements.free_symbols))
                if len(syms.intersection(first_map_dims)) > 0:
                    return False

            # WCR
            if memlet.wcr is not None:
                # Condition: Real dimensions only
                real_dimensions = set()
                for access in memlet.subset:
                    start, _, _ = access
                    real_dimensions.update(str(sym) for sym in start.free_symbols)

                # Map defines more dimensions than WCR memlet has
                if len(real_dimensions) == 0 or len(first_map_dims.difference(real_dimensions)) > 0:
                    return False

            produce_memlets[memlet.data] = memlet

        second_map_dims = set(self.second_map_entry.map.params)
        for edge in graph.out_edges(self.second_map_entry):
            memlet = edge.data
            if memlet.data not in produce_memlets:
                continue

            # Condition: Constant num_elements
            for dim_num_elements in memlet.subset.size_exact():
                if len(set(map(str, dim_num_elements.free_symbols)).intersection(second_map_dims)) > 0:
                    # Num elements in dimension depends on map
                    return False

            consume_subset = tuple(memlet.subset.ranges)
            if not self.recompute_invariants and invariant_axes(self.second_map_entry.map, memlet.subset):
                return False

            produce_memlet = produce_memlets[memlet.data]
            produce_subset = tuple(produce_memlet.subset.ranges)
            window = OTFMapFusion.window_reads(produce_subset, consume_subset) if self.recompute_windows else None
            for read in [consume_subset] if window is None else [read for _, read in window]:
                param_mapping = OTFMapFusion.solve(
                    first_map_entry.map.params, produce_subset, self.second_map_entry.map.params, read
                )
                if param_mapping is None:
                    return False
                # Condition: every producer parameter is SOLVED from the consumer's read -- by a consumer parameter
                # or a constant, so a producer may have more parameters than the consumer (``T[i, 4]`` of a
                # ``T[i, k]`` producer pins ``k = 4``). Fusion re-executes the producer body once per consumer
                # iteration, so a parameter the read cannot pin down is one the copied body still names with
                # nothing left to bind it -- the fused graph then reads a free symbol (or, worse, the same name a
                # surviving sibling map defines, which validates and computes the wrong element). A producer whose
                # body is a nested SDFG is exactly this case: it writes its whole output range ``t[0:N]`` from
                # every iteration, which ``solve`` answers with a constant-interval entry that binds no parameter.
                solved = {str(param) for param in param_mapping if not isinstance(param, tuple)}
                if not solved.issuperset(first_map_entry.map.params):
                    return False

        return True

    def apply(self, graph: SDFGState, sdfg: SDFG):
        intermediate_access_node = self.array
        first_map_exit = self.first_map_exit
        first_map_entry = graph.entry_node(first_map_exit)
        second_map_entry = self.second_map_entry

        # Prepare: Make first and second map parameters disjoint
        # This avoids mutual matching: i -> j, j -> i
        subgraph = graph.scope_subgraph(first_map_entry, include_entry=True, include_exit=True)
        for param in first_map_entry.map.params:
            i = 0
            new_param = f"_i{i}"
            while new_param in second_map_entry.map.params or new_param in first_map_entry.map.params:
                i = i + 1
                new_param = f"_i{i}"

            advanced_replace(subgraph, param, new_param)

        # Prepare: Preemptively rename params defined by second map in scope of first
        # This avoids that local variables (e.g., in nested SDFG) have collisions with new map scope
        for param in second_map_entry.map.params:
            new_param = param + "_local"
            advanced_replace(subgraph, param, new_param)

        # Add local buffers for array-like OTFs
        for edge in graph.out_edges(second_map_entry):
            if edge.data is None or edge.data.data != intermediate_access_node.data:
                continue

            xform = InLocalStorage()
            xform._sdfg = sdfg
            xform.state_id = graph.parent_graph.node_id(graph)
            xform.node_a = edge.src
            xform.node_b = edge.dst
            xform.array = intermediate_access_node.data
            if xform.can_be_applied(graph, expr_index=0, sdfg=sdfg):
                InLocalStorage.apply_to(
                    sdfg=sdfg,
                    node_a=edge.src,
                    node_b=edge.dst,
                    options={"array": intermediate_access_node.data},
                    save=False,
                )

        for edge in graph.in_edges(first_map_exit):
            if edge.data is None or edge.data.data != intermediate_access_node.data:
                continue

            if edge.data.wcr is None:
                xform = OutLocalStorage()
                xform._sdfg = sdfg
                xform.state_id = graph.parent_graph.node_id(graph)
                xform.node_a = edge.src
                xform.node_b = edge.dst
                xform.array = intermediate_access_node.data
                if xform.can_be_applied(graph, expr_index=0, sdfg=sdfg):
                    OutLocalStorage.apply_to(
                        sdfg=sdfg,
                        node_a=edge.src,
                        node_b=edge.dst,
                        options={
                            "array": intermediate_access_node.data,
                        },
                        save=False,
                    )
            else:
                xform = AccumulateTransient()
                xform._sdfg = sdfg
                xform.state_id = graph.parent_graph.node_id(graph)
                xform.map_exit = edge.src
                xform.outer_map_exit = edge.dst
                xform.array = intermediate_access_node.data
                xform.identity = self.identity
                if xform.can_be_applied(graph, expr_index=0, sdfg=sdfg):
                    AccumulateTransient.apply_to(
                        sdfg=sdfg,
                        map_exit=edge.src,
                        outer_map_exit=edge.dst,
                        array=intermediate_access_node.data,
                        options={"array": intermediate_access_node.data, "identity": self.identity},
                        save=False,
                        annotate=False,
                    )

        # Phase 1: Add new access nodes to second map
        for edge in graph.edges_between(intermediate_access_node, second_map_entry):
            graph.remove_edge_and_connectors(edge)

        connector_mapping = {}
        for edge in graph.in_edges(first_map_entry):
            if edge.data.is_empty():
                # What ran before the producer runs before its copies, which the consumer's scope holds
                graph.add_nedge(edge.src, second_map_entry, Memlet())
                continue
            new_in_connector = second_map_entry.next_connector(edge.dst_conn[3:])
            new_in_connector = "IN_" + new_in_connector
            if not second_map_entry.add_in_connector(new_in_connector):
                raise ValueError("Failed to add new in connector")

            memlet = copy.deepcopy(edge.data)
            graph.add_edge(edge.src, edge.src_conn, second_map_entry, new_in_connector, memlet)

            connector_mapping[edge.dst_conn] = new_in_connector

        # Phase 2: Match relevant memlets
        produce_memlets = {}
        for edge in graph.in_edges(first_map_exit):
            memlet = edge.data
            if not memlet.is_empty():
                produce_memlets[memlet.data] = memlet

        # Group by same access scheme
        consume_memlets = {}
        for edge in graph.out_edges(second_map_entry):
            memlet = edge.data
            if memlet.data not in produce_memlets:
                continue

            if memlet.data not in consume_memlets:
                consume_memlets[memlet.data] = {}

            accesses = tuple(memlet.subset.ranges)
            if accesses not in consume_memlets[memlet.data]:
                consume_memlets[memlet.data][accesses] = []

            consume_memlets[memlet.data][accesses].append(edge)

            # And remove from second map
            second_map_entry.remove_out_connector(edge.src_conn)
            graph.remove_edge(edge)

        # Phase 3: OTF - copy content of first map for each memlet of second according to matches
        reduced_connectors = []
        for array in consume_memlets:
            first_memlet = produce_memlets[array]
            first_accesses = tuple(first_memlet.subset.ranges)
            for second_accesses in consume_memlets[array]:
                # A window read is made element by element, each by its own copy of the first map's content
                window = OTFMapFusion.window_reads(first_accesses, second_accesses) if self.recompute_windows else None

                # Step 1: Add Temporary buffer
                tmp_name = sdfg.temp_data_name()
                if window is None:
                    shape = first_memlet.subset.size_exact()
                else:
                    shape = [symbolic.pystr_to_symbolic(e - b + 1) for b, e, _ in second_accesses]
                tmp_name, tmp_desc = sdfg.add_array(
                    tmp_name,
                    shape=shape,
                    dtype=sdfg.arrays[array].dtype,
                    transient=True,
                    find_new_name=True,
                    lifetime=dtypes.AllocationLifetime.Automatic,
                )
                tmp_access = graph.add_access(tmp_name)

                # Add edges from temporary buffer to second map's content
                for edge in consume_memlets[array][second_accesses]:
                    otf_memlet = Memlet.from_array(dataname=tmp_name, datadesc=tmp_desc, wcr=None)
                    # A nested SDFG connector follows the read into the per-iteration buffer once the state is whole
                    if isinstance(edge.dst, nds.NestedSDFG) and edge.dst_conn in edge.dst.sdfg.arrays:
                        if not edge.dst.sdfg.arrays[edge.dst_conn].is_equivalent(tmp_desc):
                            reduced_connectors.append((edge.dst.sdfg, edge.dst_conn, tmp_desc, edge.data.subset))
                    graph.add_edge(tmp_access, None, edge.dst, edge.dst_conn, otf_memlet)

                for position, read in [(None, second_accesses)] if window is None else window:
                    # Step 2: Infer index access of second map to new inputs with respect to original first map
                    mapping = OTFMapFusion.solve(
                        first_map_entry.map.params, first_accesses, second_map_entry.map.params, read
                    )
                    # Step 3: Copy content of first map into second map
                    otf_nodes = self._copy_first_map_contents(sdfg, graph, first_map_entry, first_map_exit)
                    if position is None:
                        written = Memlet.from_array(dataname=tmp_name, datadesc=tmp_desc, wcr=first_memlet.wcr)
                        origin = copy.deepcopy(first_memlet.subset)
                        origin.replace(
                            {
                                symbolic.pystr_to_symbolic(str(param)): symbolic.pystr_to_symbolic(str(value))
                                for param, value in mapping.items()
                                if not isinstance(param, tuple)
                            }
                        )
                    else:
                        written = Memlet(
                            data=tmp_name, subset=subsets.Range.from_indices(list(position)), wcr=first_memlet.wcr
                        )
                        origin = subsets.Range.from_indices([b for b, _, _ in second_accesses])

                    # Connect the nodes to the otf_scalar and second map entry
                    for node in otf_nodes:
                        # Connect new OTF nodes to tmp_access for write
                        for edge in graph.edges_between(node, first_map_exit):
                            # An ordering edge keeps the node before the buffer, the end of what the copy computes
                            if edge.data.is_empty():
                                graph.add_edge(edge.src, None, tmp_access, None, Memlet())
                                graph.remove_edge(edge)
                                continue
                            # A nested SDFG connector follows the write into the per-iteration buffer
                            if isinstance(edge.src, nds.NestedSDFG) and edge.src_conn in edge.src.sdfg.arrays:
                                if not edge.src.sdfg.arrays[edge.src_conn].is_equivalent(tmp_desc):
                                    reduced_connectors.append((edge.src.sdfg, edge.src_conn, tmp_desc, origin))
                            graph.add_edge(edge.src, edge.src_conn, tmp_access, None, copy.deepcopy(written))
                            graph.remove_edge(edge)

                        # Connect new OTF nodes to second map entry for read
                        for edge in graph.edges_between(first_map_entry, node):
                            memlet = copy.deepcopy(edge.data)

                            if edge.src_conn is not None:
                                in_connector = "IN_" + edge.src_conn.removeprefix("OUT_")
                                if in_connector in connector_mapping:
                                    out_connector = "OUT_" + connector_mapping[in_connector].removeprefix("IN_")
                                else:
                                    out_connector = edge.src_conn

                                if out_connector not in second_map_entry.out_connectors:
                                    second_map_entry.add_out_connector(out_connector)
                            else:
                                out_connector = None

                            graph.add_edge(second_map_entry, out_connector, node, edge.dst_conn, memlet)
                            graph.remove_edge(edge)

                    # Step 4: Rename all symbols of first map in copied content my matched symbol of second map
                    otf_nodes.append(second_map_entry)
                    otf_subgraph = StateSubgraphView(graph, otf_nodes)
                    for param in mapping:
                        if isinstance(param, tuple):
                            # Constant intervals
                            continue

                        advanced_replace(otf_subgraph, str(param), str(mapping[param]))

        # Check if first_map is still consumed by some node
        if graph.out_degree(intermediate_access_node) == 0 and not read_elsewhere(sdfg, intermediate_access_node):
            graph.remove_node(intermediate_access_node)

            obsolete_nodes = graph.all_nodes_between(first_map_entry, first_map_exit) | {
                first_map_entry,
                first_map_exit,
            }
            graph.remove_nodes_from(obsolete_nodes)

        for nsdfg, connector, desc, offset in reduced_connectors:
            dealias.reduce_connector(nsdfg, connector, desc, offset=offset)

    def _copy_first_map_contents(
        self, sdfg: SDFG, graph: SDFGState, first_map_entry: nodes.MapEntry, first_map_exit: nodes.MapExit
    ):
        # In graph order, not set order: the copies and their ``__tmp`` names must not depend on object addresses
        between = graph.all_nodes_between(first_map_entry, first_map_exit)
        inter_nodes = [node for node in graph.nodes() if node in between and node is not first_map_entry]

        # One memo for the scope: its entry and exit share the same Map object.
        memo = {}
        new_inter_nodes = [copy.deepcopy(node, memo) for node in inter_nodes]
        for node in new_inter_nodes:
            graph.add_node(node)

        id_map = {graph.node_id(old): graph.node_id(new) for old, new in zip(inter_nodes, new_inter_nodes)}

        # Rename the transients the body writes: they are per-copy state. What the body only reads (behind an
        # empty ordering memlet from the entry) is defined outside it and keeps its name, as does every global.
        written = {
            node.data: None
            for node in inter_nodes
            if isinstance(node, nodes.AccessNode)
            and sdfg.arrays[node.data].transient
            and any(not edge.data.is_empty() for edge in graph.in_edges(node))
        }
        tmp_map = {}
        for node in new_inter_nodes:
            if not isinstance(node, nodes.AccessNode) or node.data in tmp_map or node.data not in written:
                continue

            new_name = sdfg.temp_data_name()
            desc = sdfg.arrays[node.data]
            sdfg.arrays[new_name] = copy.deepcopy(desc)
            tmp_map[node.data] = new_name

        for node in new_inter_nodes:
            if not isinstance(node, nodes.AccessNode) or node.data not in tmp_map:
                continue
            node.data = tmp_map[node.data]

        def map_node(node):
            return graph.node(id_map[graph.node_id(node)])

        def map_memlet(memlet):
            memlet = copy.deepcopy(memlet)
            memlet.data = tmp_map.get(memlet.data, memlet.data)
            return memlet

        inside = set(inter_nodes)
        for edge in graph.edges():
            if edge.src in inside or edge.dst in inside:
                src = map_node(edge.src) if edge.src in inside else edge.src
                dst = map_node(edge.dst) if edge.dst in inside else edge.dst
                edge_data = map_memlet(edge.data)
                graph.add_edge(src, edge.src_conn, dst, edge.dst_conn, edge_data)

        return new_inter_nodes

    @staticmethod
    def window_reads(produce_subset: tuple, consume_subset: tuple) -> list[tuple[tuple[int, ...], tuple]] | None:
        """The single-element reads a consumer's read of a window stands for, each with its position in the window.

        A consumer whose body is a nested SDFG reads a stencil ``t[i - 1], t[i + 1]`` as one window
        ``t[i - 1:i + 2]``; a producer writing one element per iteration makes each element of the window once.
        ``None`` when the read is no window of constant extent over a producer writing single elements, and for a
        read of a single element, which needs no window.
        """
        if any(b != e for b, e, _ in produce_subset):
            return None
        extents = []
        for b, e, s in consume_subset:
            extent = symbolic.pystr_to_symbolic(e - b + 1)
            if s != 1 or not extent.is_Integer:
                return None
            extents.append(int(extent))
        if all(extent == 1 for extent in extents):
            return None
        return [
            (offset, tuple((b + o, b + o, 1) for (b, _, _), o in zip(consume_subset, offset)))
            for offset in itertools.product(*(range(extent) for extent in extents))
        ]

    @staticmethod
    def solve(first_params: list[str], write_accesses: tuple, second_params: list[str], read_accesses: tuple):
        """
        Infers the memory access for the write memlet given the
        location/parameters of the read access.

        Example:
        - Write memlet: ``A[i + 1, j]``
        - Read memlet: ``A[k, l]``
        - Infer: ``k -> i - 1, l - > j``

        :param first_params: parameters of the first_map_entry.
        :param write_accesses: subset ranges of the write memlet.
        :param second_params: parameters of the second map_entry.
        :param read_accesses: subset ranges of the read memlet.
        :return: mapping of parameters.
        """

        # Make sure that parameters of first_map_entry are different symbols than parameters of second_map_entry.
        first_params_subs = {}
        first_params_subs_ = {}
        for i, param in enumerate(first_params):
            s = symbolic.symbol(f"f_{i}")
            first_params_subs[param] = s
            first_params_subs_[s] = param

        second_params_subs = {}
        second_params_subs_ = {}
        for i, param in enumerate(second_params):
            s = symbolic.symbol(f"s_{i}")
            second_params_subs[param] = s
            second_params_subs_[s] = param

        mapping = {}
        for write_access, read_access in zip(write_accesses, read_accesses):
            b0, e0, s0 = write_access
            if isinstance(e0, symbolic.SymExpr):
                return None

            b0 = symbolic.pystr_to_symbolic(b0)
            e0 = symbolic.pystr_to_symbolic(e0)
            s0 = symbolic.pystr_to_symbolic(s0)
            for param in first_params_subs:
                b0 = b0.subs(param, first_params_subs[param])
                e0 = e0.subs(param, first_params_subs[param])
                s0 = s0.subs(param, first_params_subs[param])

            b1, e1, s1 = read_access
            if isinstance(e1, symbolic.SymExpr):
                return None

            b1 = symbolic.pystr_to_symbolic(b1)
            e1 = symbolic.pystr_to_symbolic(e1)
            s1 = symbolic.pystr_to_symbolic(s1)
            for param in second_params_subs:
                b1 = b1.subs(param, second_params_subs[param])
                e1 = e1.subs(param, second_params_subs[param])
                s1 = s1.subs(param, second_params_subs[param])

            # Condition: num elements must match
            # Note: we already assumed that num elements is constant
            if (b0 - e0) != (b1 - e1):
                return None

            params_0 = b0.free_symbols.intersection(first_params_subs.values())
            params_1 = b1.free_symbols.intersection(second_params_subs.values())
            if len(params_0) == 0 and len(params_1) == 0:
                # Constants
                mapping[(b0, e0)] = (b1, e1)
            elif len(params_0) == 1 and len(params_1) <= 1:
                b_eq = sympy.Eq(b0, b1)
                e_eq = sympy.Eq(e0, e1)
                params = b0.free_symbols.union(e0.free_symbols)
                params = params.intersection(first_params_subs_.keys())
                sol = sympy.solve((b_eq, e_eq), params)
                if not sol:
                    return None

                for param, sub in sol.items():
                    if param in mapping:
                        return None

                    mapping[param] = sub
            else:
                return None

        # Translate back to original symbols
        solution = {}
        for param, sub in mapping.items():
            if isinstance(param, tuple):
                solution[param] = sub
            else:
                for param_, sub_ in second_params_subs.items():
                    sub = sub.subs(sub_, param_)

                solution[symbolic.pystr_to_symbolic(first_params_subs_[param])] = sub
        return solution


def advanced_replace(subgraph: StateSubgraphView, s: str, s_: str) -> None:
    subgraph.replace(s, s_)

    # .replace does not change map param definitions and nested SDFGs
    for node in subgraph.nodes():
        if isinstance(node, nodes.MapEntry):
            params = [s_ if p == s else p for p in node.map.params]
            node.map.params = params
        elif isinstance(node, nodes.NestedSDFG):
            # A nested SDFG is its own symbol namespace, joined to this one only by ``symbol_mapping``
            # (callee name -> caller expression). ``subgraph.replace`` already rewrote the values, which
            # is the whole of an outer rename; descending renames the CALLEE's symbol instead, so the key
            # binding it has to move with it -- and substituting an EXPRESSION (a solved index such as
            # ``_i0 -> j - 1``) has no callee name to rename, so it must not descend at all.
            if not dtypes.validate_name(s_):
                continue
            for nsdfg in node.sdfg.all_sdfgs_recursive():
                nsdfg.replace(s, s_)
                nested_node = nsdfg.parent_nsdfg_node
                if nested_node is not None and s in nested_node.symbol_mapping:
                    # Rebuilt, not popped: mapping order is the order codegen defines the symbols in.
                    nested_node.symbol_mapping = {
                        (s_ if k == s else k): v for k, v in nested_node.symbol_mapping.items()
                    }
                for cfg in nsdfg.all_control_flow_regions():
                    cfg.replace(s, s_)
                    for nblock in cfg.nodes():
                        if isinstance(nblock, SDFGState):
                            for nnode in nblock.nodes():
                                if isinstance(nnode, nodes.MapEntry):
                                    params = [s_ if p == s else p for p in nnode.map.params]
                                    nnode.map.params = params
