# Copyright 2019-2024 ETH Zurich and the DaCe authors. All rights reserved.
"""State elimination transformations"""

import networkx as nx

from dace import data as dt
from dace import sdfg, symbolic
from dace.properties import CodeBlock
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import graph as gr
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ControlFlowRegion
from dace.transformation import transformation
from dace.transformation.refusal import Refusal
from dace.transformation.safe import names as safe_names
from dace.transformation.safe import occurrences
from dace.transformation.safe.transaction import Transaction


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


def unused_symbol_name(sdfg: SDFG, name: str) -> str:
    """
    Finds a name for a new symbol that nothing in an SDFG uses.

    :param sdfg: The SDFG.
    :param name: The name to derive the new one from.
    :return: The new name.
    """
    taken = {occurrence.name for occurrence in occurrences.occurrences(sdfg)}
    index = 0
    while f"{name}_{index}" in taken:
        index += 1
    return f"{name}_{index}"


class StateAssignElimination(transformation.TransactionalMultiStateTransformation):
    """
    State assign elimination removes the assignments on the only edge into a state and subsumes the assigned values
    into the contents of the state, for the symbols that nothing else reads.

    The changes themselves are :func:`~dace.transformation.safe.names.substitute_definition` and
    :func:`~dace.transformation.safe.names.remove_assignment`. An assignment that reads the symbol it assigns
    (``k = k + 1``) first gets a symbol of its own (:func:`~dace.transformation.safe.names.assign_to_new_symbol`).
    """

    certified = True

    end_state = transformation.PatternNode(SDFGState)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.end_state)]

    def apply(self, graph: ControlFlowRegion, sdfg: SDFG) -> list[str] | Refusal:
        """
        Eliminates the assignments on the edge into the state that can be eliminated.

        :param graph: The control flow region that contains the state.
        :param sdfg: The SDFG that contains the region.
        :return: The symbols whose assignments were eliminated, or the reason for which none was.
        """
        state = self.end_state
        in_edges = graph.in_edges(state)
        if len(in_edges) != 1:
            return Refusal("The state does not have exactly one incoming edge", state)
        edge = in_edges[0]
        eliminated: list[str] = []
        refusal: Refusal | None = None
        for name in list(edge.data.assignments):
            with Transaction() as transaction:
                result = self.eliminate(sdfg, edge, name)
                if isinstance(result, Refusal):
                    refusal = refusal or result.described()
                    transaction.rollback()
                else:
                    eliminated.append(name)
        if not eliminated:
            if refusal is None:
                return Refusal("The edge into the state has no assignments", edge)
            return Refusal("No assignment on the edge into the state can be eliminated", edge, cause=refusal)
        return eliminated

    @staticmethod
    def eliminate(sdfg: SDFG, edge: gr.Edge, name: str) -> bool | Refusal:
        """
        Puts the value of one assignment into the state that the edge leads to, and removes the assignment.

        :param sdfg: The SDFG.
        :param edge: The only edge into the state.
        :param name: The symbol that the edge assigns.
        :return: True or the reason for which the assignment stays. The program may be changed in both cases.
        """
        if name in occurrences.names_in_code(CodeBlock(edge.data.assignments[name])):
            new_name = unused_symbol_name(sdfg, name)
            renamed = safe_names.assign_to_new_symbol(edge, name, new_name)
            if isinstance(renamed, Refusal):
                return renamed
            name = new_name
        substituted = safe_names.substitute_definition(edge, name)
        if isinstance(substituted, Refusal):
            return substituted
        return safe_names.remove_assignment(edge, name)


class SymbolAliasPromotion(transformation.TransactionalMultiStateTransformation):
    """
    SymbolAliasPromotion moves inter-state assignments that create symbolic
    aliases to the previous inter-state edge according to the topological order.
    The purpose of this transformation is to iteratively move symbolic aliases
    together, so that true duplicates can be easily removed.

    The change itself is :func:`~dace.transformation.safe.names.move_assignment_before_state`.
    """

    certified = True

    first_state = transformation.PatternNode(SDFGState)
    second_state = transformation.PatternNode(SDFGState)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.first_state, cls.second_state)]

    def apply(self, graph: ControlFlowRegion, sdfg: SDFG) -> list[str] | Refusal:
        """
        Moves the aliases that the edge between the two states assigns to the edge before the first state.

        :param graph: The control flow region that contains the states.
        :param sdfg: The SDFG that contains the region.
        :return: The symbols whose assignments were moved, or the reason for which none was.
        """
        edges = graph.edges_between(self.first_state, self.second_state)
        if len(edges) != 1:
            return Refusal("The two states are not connected by exactly one edge", self.first_state, self.second_state)
        edge = edges[0]
        moved: list[str] = []
        refusal: Refusal | None = None
        for name, value in list(edge.data.assignments.items()):
            if value not in sdfg.symbols and not isinstance(sdfg.arrays.get(value), dt.Scalar):
                continue
            result = safe_names.move_assignment_before_state(edge, name)
            if isinstance(result, Refusal):
                refusal = refusal or result
            else:
                moved.append(name)
        if not moved:
            return Refusal(
                "The edge between the two states has no assignment of a symbol or scalar that can be moved",
                edge,
                cause=refusal,
            )
        return moved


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
