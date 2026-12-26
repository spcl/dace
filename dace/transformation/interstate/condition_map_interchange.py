# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Interchange conditional blocks with nested map regions."""

import copy
import itertools

from ordered_set import OrderedSet

from dace import dtypes
from dace import sdfg as sd
from dace import subsets as sbs
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg import dealias
from dace.sdfg import utils as sdutil
from dace.sdfg.nodes import MapEntry, MapExit, NestedSDFG
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SymbolResolver
from dace.sdfg.utils import set_nested_sdfg_parent_references
from dace.transformation import transformation


@transformation.explicit_cf_compatible
class ConditionMapInterchange(transformation.MultiStateTransformation):
    """
    If one or multiple maps are surrounded by a conditional block, moves the conditional block into the nested SDFG of maps.
    """

    cond_block = transformation.PatternNode(ConditionalBlock)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.cond_block)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        # The conditional block should only contain one condition
        # Empty else branches can be preprocessed away
        if len(self.cond_block.branches) != 1:
            return False
        branch: ControlFlowRegion = self.cond_block.branches[0][1]

        # Each state in the branch is either empty or only contains maps
        for state in branch.states():
            for node in state.nodes():
                if (
                    not isinstance(node, (MapEntry, MapExit))
                    and state.entry_node(node) is None
                    and any(
                        not isinstance(n, (MapEntry, MapExit))
                        for n in set(state.successors(node)) | set(state.predecessors(node))
                    )
                ):
                    return False

        return True

    def apply(self, graph: ControlFlowRegion, sdfg: sd.SDFG):
        branch: ControlFlowRegion = self.cond_block.branches[0][1]
        branch_cond = self.cond_block.branches[0][0]
        cond_syms = set(branch_cond.get_free_symbols())
        all_states = list(branch.states())

        # Prepend the condition computation
        cond_sym = graph.sdfg.add_symbol(f"{self.cond_block.label}_cond", dtypes.bool, find_new_name=True)
        graph.sdfg.add_state_before(self.cond_block, assignments={cond_sym: branch_cond.as_string})
        cond_syms = [cond_sym]
        branch_cond = CodeBlock(cond_sym)

        # Wrap any map where the body does not contain a single nested SDFG
        for state in all_states:
            for node in state.nodes():
                if not isinstance(node, MapEntry):
                    continue

                body = list(state.all_nodes_between(node, state.exit_node(node)))
                if len(body) == 1 and isinstance(body[0], NestedSDFG):
                    continue

                # Get inputs and outputs of the nested SDFG
                map_exit = state.exit_node(node)
                inputs = OrderedSet(edge.data.data for edge in state.out_edges(node) if edge.data.data is not None)
                outputs = OrderedSet(edge.data.data for edge in state.in_edges(map_exit) if edge.data.data is not None)

                # The windows are united inside the map, which runs if they are accessed
                facts = SymbolResolver().facts_in_scope(state, node)

                # Facts inside the map
                facts = SymbolResolver().facts_in_scope(state, node)

                # Create the nested SDFG and add all symbols
                sym_mapping = {s: s for s in list(state.sdfg.symbols.keys()) + node.map.params}
                nsdfg = state.add_nested_sdfg(
                    sd.SDFG("map_body", parent=state),
                    inputs=inputs,
                    outputs=outputs,
                    symbol_mapping=sym_mapping,
                )
                for sym, dt in state.sdfg.symbols.items():
                    if sym not in nsdfg.sdfg.symbols:
                        nsdfg.sdfg.add_symbol(sym, dt)
                for a, desc in state.sdfg.arrays.items():
                    if desc.transient:
                        nsdfg.sdfg.add_datadesc(a, desc)

                start_state = nsdfg.sdfg.add_state(is_start_block=True)
                copy_mapping = {}
                # One memo for the whole clone: a scope's entry and exit share a single Map/Consume object,
                # and a per-node deepcopy hands them one copy each -- an identity split that validate_state
                # now rejects and that CPU codegen would otherwise turn into an unbalanced map brace.
                memo = {}
                for n in body:
                    new_n = copy.deepcopy(n, memo)
                    start_state.add_node(new_n)
                    copy_mapping[n] = new_n

                # A connector covers the union of the windows of its container that cross the boundary
                windows = {}
                for boundary_edge in itertools.chain(state.out_edges(node), state.in_edges(map_exit)):
                    name = boundary_edge.data.data
                    if name is None or boundary_edge.data.subset is None:
                        continue
                    if name in windows:
                        windows[name] = sbs.union(windows[name], boundary_edge.data.subset, facts)
                    else:
                        windows[name] = copy.deepcopy(boundary_edge.data.subset)

                # Rebase crossing memlets by the connector window's origin
                for n in body + [map_exit]:
                    for edge in state.in_edges(n):
                        src = None
                        src_conn = edge.src_conn
                        dst = None
                        dst_conn = edge.dst_conn
                        memlet = copy.deepcopy(edge.data)

                        if edge.src in copy_mapping:
                            src = copy_mapping[edge.src]
                        elif edge.src is node:
                            if edge.data.data is None:
                                continue
                            src = start_state.add_access(edge.data.data)
                            src_conn = None
                            if memlet.subset is not None and windows.get(edge.data.data) is not None:
                                memlet.subset.offset(windows[edge.data.data], True)
                        if edge.dst in copy_mapping:
                            dst = copy_mapping[edge.dst]
                        elif edge.dst is map_exit:
                            if edge.data.data is None:
                                continue
                            dst = start_state.add_access(edge.data.data)
                            dst_conn = None
                            if memlet.subset is not None and windows.get(edge.data.data) is not None:
                                memlet.subset.offset(windows[edge.data.data], True)
                        start_state.add_edge(src, src_conn, dst, dst_conn, memlet)

                def _connector_memlet(memlet):
                    # An other subset of a different rank no longer refers to this edge's other end
                    result = copy.deepcopy(memlet)
                    desc = state.sdfg.arrays.get(result.data, None)
                    if (
                        result.other_subset is not None
                        and desc is not None
                        and result.other_subset.dims() != len(desc.shape)
                    ):
                        result.other_subset = None
                    return result

                def _add_connector(edges, to_nested):
                    seen = set()
                    for edge in edges:
                        name = edge.data.data
                        if name in seen:
                            continue
                        if name is not None:
                            seen.add(name)
                            if name not in nsdfg.sdfg.arrays:
                                desc = copy.deepcopy(state.sdfg.arrays[name])
                                desc.shape = windows[name].size()
                                nsdfg.sdfg.add_datadesc(name, desc)
                        memlet = _connector_memlet(edge.data)
                        if name is not None:
                            memlet.subset = copy.deepcopy(windows[name])
                        if to_nested:
                            state.add_edge(edge.src, edge.src_conn, nsdfg, name, memlet)
                        else:
                            state.add_edge(nsdfg, name, edge.dst, edge.dst_conn, memlet)

                _add_connector(state.out_edges(node), True)
                _add_connector(state.in_edges(state.exit_node(node)), False)

                state.remove_nodes_from(body)
                dealias.integrate_nested_sdfg(nsdfg.sdfg)

        # Wrap all states in the nested SDFGs with the conditional block
        for state in all_states:
            for node in state.nodes():
                if not isinstance(node, MapEntry):
                    continue
                nsdfg: NestedSDFG = list(state.all_nodes_between(node, state.exit_node(node)))[0]
                assert isinstance(nsdfg, NestedSDFG)
                new_cond_branch = ControlFlowRegion()
                body = list(nsdfg.sdfg.nodes())

                copy_mapping = {}
                for b in body:
                    new_b = copy.deepcopy(b)
                    new_cond_branch.add_node(new_b)
                    copy_mapping[b] = new_b
                for edge in nsdfg.sdfg.edges():
                    new_cond_branch.add_edge(
                        copy_mapping[edge.src],
                        copy_mapping[edge.dst],
                        copy.deepcopy(edge.data),
                    )

                new_cond_block = ConditionalBlock()
                new_cond_block.add_branch(branch_cond, new_cond_branch)

                nsdfg.sdfg.remove_nodes_from(body)
                nsdfg.sdfg.add_node(new_cond_block, ensure_unique_name=True)

                # Pass the symbols used in the condition
                for sym in cond_syms:
                    if sym in state.sdfg.arrays:
                        if sym in nsdfg.sdfg.arrays:  # Already added
                            continue
                        nsdfg.sdfg.add_datadesc(sym, state.sdfg.arrays[sym])
                        nsdfg.add_in_connector(sym)
                        sym_access = state.add_access(sym)
                        conn_name = node.next_connector(sym)
                        node.add_in_connector(f"IN_{conn_name}")
                        node.add_out_connector(f"OUT_{conn_name}")
                        state.add_edge(
                            sym_access,
                            None,
                            node,
                            f"IN_{conn_name}",
                            Memlet.from_array(sym, state.sdfg.arrays[sym]),
                        )
                        state.add_edge(
                            node,
                            f"OUT_{conn_name}",
                            nsdfg,
                            sym,
                            Memlet.from_array(sym, state.sdfg.arrays[sym]),
                        )

                    else:
                        nsdfg.symbol_mapping[sym] = sym
                        if sym not in nsdfg.sdfg.symbols:
                            nsdfg.sdfg.add_symbol(sym, state.sdfg.symbols[sym])

        # Move all states in the branch before the conditional block
        src_state = graph.add_state_before(self.cond_block)
        dst_state = graph.add_state_after(self.cond_block)
        copy_mapping = {}
        for state in all_states:
            new_state = copy.deepcopy(state)
            graph.add_node(new_state, ensure_unique_name=True)
            copy_mapping[state] = new_state

        for edge in branch.edges():
            graph.add_edge(
                copy_mapping[edge.src],
                copy_mapping[edge.dst],
                copy.deepcopy(edge.data),
            )

        graph.add_edge(src_state, copy_mapping[branch.start_block], InterstateEdge())
        for sink in branch.sink_nodes():
            graph.add_edge(copy_mapping[sink], dst_state, InterstateEdge())

        # Remove the conditional block
        graph.remove_node(self.cond_block)

        # Set the parent references of nested SDFGs
        set_nested_sdfg_parent_references(graph)
