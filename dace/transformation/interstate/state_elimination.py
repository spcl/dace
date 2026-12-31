# Copyright 2019-2024 ETH Zurich and the DaCe authors. All rights reserved.
"""State elimination transformations"""

import networkx as nx

from dace import data as dt
from dace import sdfg, symbolic
from dace.properties import CodeBlock
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ControlFlowRegion
from dace.transformation import transformation
from dace.transformation.refusal import Refusal


class EndStateElimination(transformation.MultiStateTransformation):
    """
    End-state elimination removes a redundant state that has one incoming edge
    and no contents.
    """

    end_state = transformation.PatternNode(SDFGState)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.end_state)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        state = self.end_state

        out_edges = graph.out_edges(state)
        in_edges = graph.in_edges(state)

        # If this is an end state, there are no outgoing edges
        if len(out_edges) != 0:
            return Refusal("The state is not an end state, as it has outgoing edges", state)

        # We only match end states with one source and no conditions
        if len(in_edges) != 1:
            return Refusal("The state does not have exactly one incoming edge", state)
        edge = in_edges[0]
        if not edge.data.is_unconditional():
            return Refusal("The edge into the state has a condition", edge)

        # Only empty states can be eliminated
        if state.number_of_nodes() > 0:
            return Refusal("The state is not empty", state)

        return True

    def apply(self, graph, sdfg):
        state = self.end_state
        # Handle orphan symbols (due to the deletion the incoming edge)
        edge = graph.in_edges(state)[0]
        sym_assign = edge.data.assignments.keys()
        graph.remove_node(state)
        # Remove orphan symbols
        for sym in sym_assign:
            if sym in sdfg.free_symbols:
                sdfg.remove_symbol(sym)


class StartStateElimination(transformation.MultiStateTransformation):
    """
    Start-state elimination removes a redundant state that has one outgoing edge
    and no contents. This transformation applies only to nested SDFGs.
    """

    start_state = transformation.PatternNode(SDFGState)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.start_state)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        state = self.start_state

        # The transformation applies only to nested SDFGs
        if not isinstance(graph, SDFG) or not graph.parent:
            return Refusal("The state is not at the top level of a nested SDFG", state)

        # Only empty states can be eliminated
        if state.number_of_nodes() > 0:
            return Refusal("The state is not empty", state)

        out_edges = graph.out_edges(state)
        in_edges = graph.in_edges(state)

        # If this is a start state, there are no incoming edges
        if len(in_edges) != 0:
            return Refusal("The state is not a start state, as it has incoming edges", state)

        # We only match start states with one sink and no conditions
        if len(out_edges) != 1:
            return Refusal("The state does not have exactly one outgoing edge", state)
        edge = out_edges[0]
        if not edge.data.is_unconditional():
            return Refusal("The edge out of the state has a condition", edge)
        # Assignments that make descriptors into symbols cannot be eliminated
        for assign in edge.data.assignments.values():
            if graph.arrays.keys() & (symbolic.free_symbols_and_functions(assign) | symbolic.arrays(assign)):
                return Refusal("An assignment on the edge out of the state reads a data container", assign)

        return True

    def apply(self, graph, sdfg):
        state = self.start_state
        # Move assignments to the nested SDFG node's symbol mappings
        node = sdfg.parent_nsdfg_node
        edge = graph.out_edges(state)[0]
        for k, v in edge.data.assignments.items():
            node.symbol_mapping[k] = v
        graph.remove_node(state)


def _assignments_to_consider(sdfg, edge, is_constant=False):
    assignments_to_consider = {}
    for var, assign in edge.data.assignments.items():
        as_symbolic = symbolic.pystr_to_symbolic(assign)
        if isinstance(as_symbolic, bool):
            as_symbolic = symbolic.pystr_to_symbolic(as_symbolic)
        if is_constant and as_symbolic.free_symbols:
            continue
        # Assignments cannot access a data container
        if not symbolic.contains_sympy_functions(as_symbolic):  # via subscript
            # Assignments cannot use scalar values
            for sym in as_symbolic.free_symbols:
                if str(sym) in sdfg.arrays:
                    break
            else:
                assignments_to_consider[var] = assign
    return assignments_to_consider


class StateAssignElimination(transformation.MultiStateTransformation):
    """
    State assign elimination removes all assignments into the final state
    and subsumes the assigned value into its contents.
    """

    end_state = transformation.PatternNode(SDFGState)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.end_state)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        state = self.end_state

        out_edges = graph.out_edges(state)
        in_edges = graph.in_edges(state)

        # We only match end states with one source and at least one assignment
        if len(in_edges) != 1:
            return Refusal("The state does not have exactly one incoming edge", state)
        edge = in_edges[0]

        assignments_to_consider = _assignments_to_consider(sdfg, edge)

        # No assignments to eliminate
        if len(assignments_to_consider) == 0:
            return Refusal("The edge into the state has no assignments that are independent of data containers", edge)

        # If this is an end state, there are no other edges to consider
        if len(out_edges) == 0:
            return True

        # Otherwise, ensure the symbols are never set/used again in edges
        akeys = set(assignments_to_consider.keys())
        for e in sdfg.all_interstate_edges():
            if e is edge:
                continue
            if e.data.free_symbols & akeys:
                return Refusal("A symbol assigned on the edge into the state is used on another edge", edge, e)

        # If used in any state that is not the current one, fail
        for s in sdfg.states():
            if s is state:
                continue
            if s.free_symbols & akeys:
                return Refusal("A symbol assigned on the edge into the state is used in another state", edge, s)

        return True

    def apply(self, graph, sdfg):
        state = self.end_state
        edge = graph.in_edges(state)[0]
        # Since inter-state assignments that use an assigned value leads to
        # undefined behavior (e.g., {m: n, n: m}), we can replace each
        # assignment separately.
        keys_to_remove = set()
        assignments_to_consider = _assignments_to_consider(sdfg, edge)
        for varname, assignment in assignments_to_consider.items():
            state.replace(varname, assignment)
            keys_to_remove.add(varname)

        repl_dict = {}

        for varname in keys_to_remove:
            # Remove assignments from edge
            del edge.data.assignments[varname]

            for e in sdfg.all_interstate_edges():
                if varname in e.data.free_symbols:
                    break
            else:
                # If removed assignment does not appear in any other edge,
                # replace and remove symbol
                if varname in sdfg.symbols:
                    sdfg.remove_symbol(varname)
                # if assignments_to_consider[varname] in sdfg.symbols:
                if varname in sdfg.free_symbols:
                    repl_dict[varname] = assignments_to_consider[varname]

        def _str_repl(s, d):
            for k, v in d.items():
                s.replace(str(k), str(v))

        if repl_dict:
            symbolic.safe_replace(repl_dict, lambda m: _str_repl(sdfg, m))


def _alias_assignments(sdfg: SDFG, edge: InterstateEdge):
    return {
        var: assign
        for var, assign in edge.assignments.items()
        if assign in sdfg.symbols or (assign in sdfg.arrays and isinstance(sdfg.arrays[assign], dt.Scalar))
    }


class SymbolAliasPromotion(transformation.MultiStateTransformation):
    """
    SymbolAliasPromotion moves inter-state assignments that create symbolic
    aliases to the previous inter-state edge according to the topological order.
    The purpose of this transformation is to iteratively move symbolic aliases
    together, so that true duplicates can be easily removed.
    """

    first_state = transformation.PatternNode(SDFGState)
    second_state = transformation.PatternNode(SDFGState)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.first_state, cls.second_state)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        fstate = self.first_state
        sstate = self.second_state

        # For the topological order to be unambiguous:
        # 1. First state must have unique input edge.
        in_fedges = graph.in_edges(fstate)
        if len(in_fedges) != 1:
            return Refusal("The first state does not have exactly one incoming edge", fstate)
        in_edge = in_fedges[0].data
        # 2. There must be a unique edge from the first state to the second
        # one and no edge from the second state to the first one.
        edges = graph.edges_between(fstate, sstate)
        if len(edges) != 1:
            return Refusal("The two states are not connected by exactly one edge", fstate, sstate)
        if len(graph.edges_between(sstate, fstate)) > 1:
            return Refusal("More than one edge leads from the second state back to the first state", sstate, fstate)

        edge = edges[0].data
        in_edge = in_fedges[0].data

        to_consider = _alias_assignments(sdfg, edge)

        to_not_consider = set()
        for k, v in to_consider.items():
            # Remove symbols that are taking part in the edge's condition
            condsyms = [str(s) for s in edge.condition_sympy().free_symbols]
            if k in condsyms:
                to_not_consider.add(k)
            # Remove symbols that are set in the in_edge
            # with a different assignment
            if k in in_edge.assignments and in_edge.assignments[k] != v:
                to_not_consider.add(k)
            # Remove symbols whose assignment (RHS) is a symbol
            # and is set in the in_edge.
            if v in sdfg.symbols and v in in_edge.assignments:
                to_not_consider.add(k)
            # Remove symbols whose assignment (RHS) is a scalar
            # and is set in the first state.
            if v in sdfg.arrays and isinstance(sdfg.arrays[v], dt.Scalar):
                if any(isinstance(n, nodes.AccessNode) and n.data == v for n in fstate.nodes()):
                    to_not_consider.add(k)

        for k in to_not_consider:
            del to_consider[k]

        # No assignments to promote
        if len(to_consider) == 0:
            return Refusal(
                "The edge between the two states has no assignment of a symbol or scalar that can be propagated",
                edges[0],
            )

        return True

    def apply(self, graph: ControlFlowRegion, sdfg: SDFG):
        fstate = self.first_state
        sstate = self.second_state

        edge = graph.edges_between(fstate, sstate)[0].data
        in_edge = graph.in_edges(fstate)[0].data

        to_consider = _alias_assignments(sdfg, edge)

        to_not_consider = set()
        for k, v in to_consider.items():
            # Remove symbols that are taking part in the edge's condition
            condsyms = [str(s) for s in edge.condition_sympy().free_symbols]
            if k in condsyms:
                to_not_consider.add(k)
            # Remove symbols that are set in the in_edge
            # with a different assignment
            if k in in_edge.assignments and in_edge.assignments[k] != v:
                to_not_consider.add(k)
            # Remove symbols whose assignment (RHS) is a symbol
            # and is set in the in_edge.
            if v in sdfg.symbols and v in in_edge.assignments:
                to_not_consider.add(k)
            # Remove symbols whose assignment (RHS) is a scalar
            # and is set in the first state.
            if v in sdfg.arrays and isinstance(sdfg.arrays[v], dt.Scalar):
                if any(isinstance(n, nodes.AccessNode) and n.data == v for n in fstate.nodes()):
                    to_not_consider.add(k)

        for k in to_not_consider:
            del to_consider[k]

        for k, v in to_consider.items():
            del edge.assignments[k]
            in_edge.assignments[k] = v


class HoistState(transformation.SingleStateTransformation):
    """Move a state out of a nested SDFG"""

    nsdfg = transformation.PatternNode(nodes.NestedSDFG)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.nsdfg)]

    def can_be_applied(self, graph: SDFGState, expr_index, sdfg, permissive=False):
        nsdfg = self.nsdfg

        # Must be a free nested SDFG
        if graph.entry_node(nsdfg) is not None:
            return Refusal("The nested SDFG is inside a scope", nsdfg)

        # Must have two states with an empty source state.
        # Otherwise structured control flow (loop init states, for example)
        # may be broken.
        if not permissive:
            if nsdfg.sdfg.number_of_nodes() != 2:
                return Refusal("The nested SDFG does not consist of exactly two states", nsdfg)
            if nsdfg.sdfg.start_state.number_of_nodes() != 0:
                return Refusal("The start state of the nested SDFG is not empty", nsdfg)
            if any(not isinstance(x, SDFGState) for x in nsdfg.sdfg.nodes()):
                return Refusal("The nested SDFG contains control flow blocks other than states", nsdfg)

        # Must have at least two states with a hoistable source state
        if nsdfg.sdfg.number_of_nodes() < 2:
            return Refusal("The nested SDFG has fewer than two states", nsdfg)
        # Source state must not lead to more than one state or be conditional
        source_state = nsdfg.sdfg.start_state
        if nsdfg.sdfg.out_degree(source_state) != 1:
            return Refusal("The start state of the nested SDFG does not have exactly one outgoing edge", source_state)
        nisedge = nsdfg.sdfg.out_edges(source_state)[0]
        if not nisedge.data.is_unconditional():
            return Refusal("The edge out of the start state of the nested SDFG has a condition", nisedge)

        # Keep all data descriptors to check for potential issues
        data_to_check: set[str] = set()

        # Add data descriptors from interstate edge
        syms = nisedge.data.free_symbols
        for sym in syms:
            sym = str(sym)
            if sym in nsdfg.sdfg.arrays:
                if nsdfg.sdfg.arrays[sym].transient:  # Cannot keep transient
                    return Refusal("The edge out of the start state of the nested SDFG reads a transient", nisedge, sym)
                data_to_check.add(sym)

        # Add data descriptors from access nodes
        for dnode in source_state.data_nodes():
            data_to_check.add(dnode.data)
            desc = nsdfg.sdfg.arrays[dnode.data]
            # Cannot hoist state with transient
            if not isinstance(desc, dt.View) and desc.transient:
                return Refusal("The start state of the nested SDFG uses a transient", source_state, dnode.data)

        # Nested SDFG surrounding edges must contain all of the array
        # TODO(later): Allow this case (with offsetting)
        outer_data_to_check: set[str] = set()
        for e in graph.in_edges(nsdfg):
            if e.dst_conn in data_to_check:
                outer_data_to_check.add(e.data.data)
                if any(me != 0 for me in e.data.subset.min_element()):
                    return Refusal(
                        "An input that the start state uses does not begin at the start of its container",
                        e.data,
                    )
        for e in graph.out_edges(nsdfg):
            if e.src_conn in data_to_check:
                outer_data_to_check.add(e.data.data)
                if any(me != 0 for me in e.data.subset.min_element()):
                    return Refusal(
                        "An output that the start state uses does not begin at the start of its container",
                        e.data,
                    )

        # Data validity checks for descriptors in data_to_check:
        # 1. Path to nested SDFG must not go through descriptors,
        # 2. No other connected components can use descriptors.
        for dnode in graph.data_nodes():
            if dnode.data in outer_data_to_check:
                if nx.has_path(graph._nx, nsdfg, dnode):
                    # OK, has path from nsdfg to access node
                    continue
                if dnode in graph.predecessors(nsdfg):
                    # OK, a direct edge to nsdfg
                    continue
                if nx.has_path(graph._nx, dnode, nsdfg):
                    # NOT OK, some path goes through access node to SDFG,
                    # so state cannot safely be hoisted
                    return Refusal(
                        "A container that the start state uses is accessed on a path to the nested SDFG",
                        dnode,
                        nsdfg,
                    )
                # NOT OK, access node used independently from nsdfg
                return Refusal(
                    "A container that the start state uses is also accessed independently of the nested SDFG",
                    dnode,
                )

        return True

    def apply(self, state: SDFGState, sdfg: SDFG):
        nsdfg: nodes.NestedSDFG = self.nsdfg

        new_state = state.parent_graph.add_state_before(state)
        isedge = state.parent_graph.edges_between(new_state, state)[0]

        # Find relevant symbol and data descriptor mapping
        mapping: dict[str, str] = {}
        mapping.update({k: str(v) for k, v in nsdfg.symbol_mapping.items()})
        mapping.update({k: next(iter(state.in_edges_by_connector(nsdfg, k))).data.data for k in nsdfg.in_connectors})
        mapping.update({k: next(iter(state.out_edges_by_connector(nsdfg, k))).data.data for k in nsdfg.out_connectors})

        # Get internal state and interstate edge
        source_state: SDFGState = nsdfg.sdfg.start_state
        nisedge = nsdfg.sdfg.out_edges(source_state)[0]

        # Add state contents (nodes)
        new_state.add_nodes_from(source_state.nodes())

        # Replace data descriptors and symbols on state graph
        for node in source_state.nodes():
            if isinstance(node, nodes.AccessNode) and node.data in mapping:
                node.data = mapping[node.data]
        for edge in source_state.edges():
            edge.data.replace(mapping)
            if edge.data.data in mapping:
                edge.data.data = mapping[edge.data.data]

        # Add state contents (edges)
        for edge in source_state.edges():
            new_state.add_edge(edge.src, edge.src_conn, edge.dst, edge.dst_conn, edge.data)

        # Safe replacement of edge contents
        def replfunc(m):
            for k, v in mapping.items():
                nisedge.data.replace(k, v, replace_keys=False)

        symbolic.safe_replace(mapping, replfunc)

        # Add interstate edge
        for akey, aval in nisedge.data.assignments.items():
            # Map assignment to outer edge
            if akey not in sdfg.symbols and akey not in sdfg.arrays:
                newname = akey
            else:
                newname = nsdfg.label + "_" + akey

            isedge.data.assignments[newname] = aval

            # Add symbol to outer SDFG
            sdfg.add_symbol(newname, nsdfg.sdfg.symbols[akey])

            # Add symbol mapping to nested SDFG
            nsdfg.symbol_mapping[akey] = newname

        isedge.data.condition = nisedge.data.condition

        # Clean nested SDFG
        nsdfg.sdfg.remove_node(source_state)

        # Set new starting state
        nsdfg.sdfg.start_state = nsdfg.sdfg.node_id(nisedge.dst)


class TrueConditionElimination(transformation.MultiStateTransformation):
    """
    If a state transition condition is always true, removes condition from edge.
    """

    state_a = transformation.PatternNode(sdfg.SDFGState)
    state_b = transformation.PatternNode(sdfg.SDFGState)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.state_a, cls.state_b)]

    def can_be_applied(self, graph: SDFG, expr_index, sdfg: SDFG, permissive=False):
        a: SDFGState = self.state_a
        b: SDFGState = self.state_b
        # Directed graph has only one edge between two nodes
        edge = graph.edges_between(a, b)[0]

        if edge.data.is_unconditional():
            return Refusal("The edge between the two states has no condition", edge)

        # Evaluate condition
        scond = edge.data.condition_sympy()
        if scond == True:
            return True

        return Refusal("The condition of the edge between the two states is not always true", edge)

    def apply(self, graph: ControlFlowRegion, sdfg: SDFG):
        a: SDFGState = self.state_a
        b: SDFGState = self.state_b
        edge = graph.edges_between(a, b)[0]
        edge.data.condition = CodeBlock("1")


class FalseConditionElimination(transformation.MultiStateTransformation):
    """
    If a state transition condition is always false, removes edge.
    """

    state_a = transformation.PatternNode(sdfg.SDFGState)
    state_b = transformation.PatternNode(sdfg.SDFGState)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.state_a, cls.state_b)]

    def can_be_applied(self, graph: SDFG, expr_index, sdfg: SDFG, permissive=False):
        a: SDFGState = self.state_a
        b: SDFGState = self.state_b

        in_edges = graph.in_edges(b)

        # Only apply in cases where DeadStateElimination wouldn't
        if len(in_edges) <= 1:
            return Refusal(
                "The second state has no other incoming edge, so removing the edge would make it unreachable", b
            )

        # Directed graph has only one edge between two nodes
        edge = graph.edges_between(a, b)[0]

        if edge.data.assignments:
            return Refusal("The edge between the two states has assignments", edge)
        if edge.data.is_unconditional():
            return Refusal("The edge between the two states has no condition", edge)

        # Evaluate condition
        scond = edge.data.condition_sympy()
        if scond == False:
            return True

        return Refusal("The condition of the edge between the two states is not always false", edge)

    def apply(self, graph: ControlFlowRegion, sdfg: SDFG):
        a: SDFGState = self.state_a
        b: SDFGState = self.state_b
        edge = graph.edges_between(a, b)[0]
        sdfg.remove_edge(edge)
