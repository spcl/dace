# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""SDFG nesting transformation."""

import copy
import itertools
import operator
import warnings
from collections.abc import Iterable
from copy import deepcopy as dc
from functools import reduce

from ordered_set import OrderedSet

from dace import Memlet, data, dtypes, memlet, subsets, symbolic
from dace import graphlib as nx
from dace.properties import Property, make_properties
from dace.sdfg import SDFG, SDFGState, dealias, nodes, propagation, utils
from dace.sdfg import utils as sdutil
from dace.sdfg.facts_analysis import SymbolResolver
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView
from dace.sdfg.replace import replace_in_codeblock
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import LoopRegion, is_read, is_written
from dace.sdfg.symbol_repo import move_scopes
from dace.transformation import helpers, transformation
from dace.transformation.interstate.multistate_inline import (
    disambiguate_code_connectors,
    holds_constant,
    rename_shadowing_scopes,
)
from dace.utils import find_new_name


def remove_emptied_map_scopes(state: SDFGState, entry: nodes.Node | None, exit_node: nodes.Node | None) -> None:
    """Remove ``entry``'s map, then each enclosing map, while nothing lies between its entry and its exit.

    Inlining a node-less nested SDFG out of nested maps leaves such a scope. With no path from the entry to the
    exit every later scope walk fails, so the scope dict cannot be used here: the exit is matched by its map and
    the enclosing entry is read off the incoming edges. Edge-path cleanup may already have dropped the entry or the
    exit of an emptied scope; the other one then has to go too. When the entry still has content but the nested node was the
    sole feeder of its exit, an empty entry-to-exit edge restores the path instead of dropping the scope.
    """
    while isinstance(entry, nodes.MapEntry) and entry in state.nodes() and state.out_degree(entry) == 0:
        exit_node = exit_node if exit_node is not None and exit_node in state.nodes() else None
        if exit_node is None:
            exit_node = next(
                (node for node in state.nodes() if isinstance(node, nodes.MapExit) and node.map is entry.map), None
            )
        if exit_node is not None and state.in_degree(exit_node) != 0:
            return
        parent = next((edge.src for edge in state.in_edges(entry) if isinstance(edge.src, nodes.MapEntry)), None)
        state.remove_node(entry)
        if exit_node is not None:
            state.remove_node(exit_node)
        entry = parent
        exit_node = None
    if exit_node is not None and exit_node in state.nodes():
        if entry not in state.nodes() and state.in_degree(exit_node) == 0:
            state.remove_node(exit_node)
        elif state.in_degree(exit_node) == 0 and not state.edges_between(entry, exit_node):
            state.add_nedge(entry, exit_node, Memlet())


def _is_view_of(state: SDFGState, node: nodes.Node, viewed: nodes.AccessNode) -> bool:
    """
    Returns whether the given node is an access node of a view of the container ``viewed`` accesses.

    :param state: The state containing both nodes.
    :param node: The candidate view access node.
    :param viewed: The access node of the viewed container.
    :return: True if ``node`` views the container of ``viewed``.
    """
    if not isinstance(node, nodes.AccessNode) or not isinstance(state.sdfg.arrays[node.data], data.View):
        return False
    view_edge = sdutil.get_view_edge(state, node)
    return view_edge is not None and viewed in (view_edge.src, view_edge.dst)


def keep_nest_order(
    state: SDFGState,
    inlined: dict[nodes.Node, nodes.Node],
    successors: OrderedSet[nodes.Node],
    predecessors: OrderedSet[nodes.Node],
) -> None:
    """
    Order every inlined node between the predecessors and the successors of the nested node it replaced, where the two
    conflict on a container and no path does yet.

    The nested node ran as a unit: whatever followed it waited for all of its body. Spliced in, only data dependences
    remain, so a later write to a container the body read (an anti-dependence) could be sorted before that read and
    the read would see the new value. An empty memlet from each such body node restores the order; a body node that
    shares no written container with what follows stays free, so later fusions see only the dependences that exist.

    :param state: The state the nested SDFG was inlined into.
    :param inlined: The top-level nodes of the inlined body, each with the node that orders it: its scope's exit.
    :param successors: The nodes the nested SDFG node's out-edges led to, recorded before inlining, in edge order: the
                       edges added here follow it.
    :param predecessors: The nodes its in-edges came from, likewise; each must stay ahead of a body node it conflicts with.
    """
    body = [(last, *accessed(state, n)) for n, last in inlined.items() if n in state._nodes]
    for pred in predecessors:
        if pred not in state._nodes:
            continue
        reached = descendants(state, pred)
        before = [pred, *ancestors(state, pred)]
        for node, last in inlined.items():
            if node not in state._nodes or node is pred or node in reached or isinstance(node, nodes.ExitNode):
                continue
            # A node already behind one of them (the scope entry feeding both) is ordered after it by that path
            ordered = ancestors(state, node)
            before_reads: set[str] = set()
            before_writes: set[str] = set()
            for earlier in before:
                if earlier not in ordered:
                    reads, writes = accessed(state, earlier)
                    before_reads, before_writes = before_reads | reads, before_writes | writes
            reads, writes = accessed(state, node)
            reads, writes = reads | accessed(state, last)[0], writes | accessed(state, last)[1]
            if reads & before_writes or writes & (before_reads | before_writes):
                state.add_nedge(pred, node, Memlet())
    for succ in successors:
        if succ not in state._nodes:
            continue  # moved to another state by a fission: the state boundary orders it
        reaches = ancestors(state, succ)
        after_reads: set[str] = set()
        after_writes: set[str] = set()
        for node in descendants(state, succ) | {succ}:
            reads, writes = accessed(state, node)
            after_reads |= reads
            after_writes |= writes
        for node, reads, writes in body:
            if node is succ or node in reaches:
                continue
            opaque = not reads and not writes and not isinstance(node, nodes.AccessNode)
            if opaque or reads & after_writes or writes & (after_reads | after_writes):
                state.add_nedge(node, succ, Memlet())


def accessed(state: SDFGState, node: nodes.Node) -> tuple[set[str], set[str]]:
    """The containers ``node`` reads and writes through its edges."""
    if isinstance(node, nodes.AccessNode):
        return ({node.data} if is_read(state, node) else set()), ({node.data} if is_written(state, node) else set())
    reads = {e.data.data for e in state.in_edges(node) if e.data.data is not None}
    writes = {e.data.data for e in state.out_edges(node) if e.data.data is not None}
    return reads, writes


def descendants(state: SDFGState, node: nodes.Node) -> set[nodes.Node]:
    """Every node of ``state`` that ``node`` has a path to."""
    seen: set[nodes.Node] = set()
    stack = [node]
    while stack:
        for edge in state.out_edges(stack.pop()):
            if edge.dst not in seen:
                seen.add(edge.dst)
                stack.append(edge.dst)
    return seen


def data_edges(state: SDFGState, node: nodes.Node, incoming: bool) -> list[MultiConnectorEdge]:
    """The in- (or out-) edges of ``node`` that carry data, not order."""
    return [e for e in (state.in_edges(node) if incoming else state.out_edges(node)) if not e.data.is_empty()]


def ordering_edges(state: SDFGState, node: nodes.NestedSDFG) -> list[MultiConnectorEdge]:
    """The empty memlets ordering ``node`` against a node of its own scope (not its scope's entry or exit): a
    happens-before constraint, which binds no connector."""
    ins = [e for e in state.in_edges(node) if not e.dst_conn and not isinstance(e.src, nodes.EntryNode)]
    outs = [e for e in state.out_edges(node) if not e.src_conn and not isinstance(e.dst, nodes.ExitNode)]
    return [e for e in ins + outs if e.data.is_empty()]


def order_inlined_body(
    state: SDFGState,
    nsdfg_node: nodes.NestedSDFG,
    body: list[nodes.Node],
    boundary: set[nodes.Node],
    ordering: list[MultiConnectorEdge],
) -> None:
    """Move the ``ordering`` edges of the nested node onto its inlined ``body``: what ran before the node precedes
    every top-level body node only connectors feed, what ran after it follows every one that feeds only connectors."""
    nstate = nsdfg_node.sdfg.nodes()[0]
    scope = nstate.scope_dict()
    tops = [n for n in body if scope[n] is None]
    for edge in ordering:
        state.remove_edge(edge)
        if edge.dst is nsdfg_node:
            for n in tops:
                if not isinstance(n, nodes.ExitNode) and all(e.src in boundary for e in nstate.in_edges(n)):
                    state.add_nedge(edge.src, n, Memlet())
        else:
            for n in tops:
                if not isinstance(n, nodes.EntryNode) and all(e.dst in boundary for e in nstate.out_edges(n)):
                    state.add_nedge(n, edge.dst, Memlet())


def code_connector_names(states: Iterable[SDFGState]) -> set[str]:
    """The connector names of the code nodes of ``states``, library nodes and nested SDFGs apart."""
    names: set[str] = set()
    for state in states:
        for node in state.nodes():
            if isinstance(node, nodes.CodeNode) and not isinstance(node, (nodes.NestedSDFG, nodes.LibraryNode)):
                names.update(node.in_connectors, node.out_connectors)
    return names


def ancestors(state: SDFGState, node: nodes.Node) -> set[nodes.Node]:
    """
    Every node of ``state`` with a path to ``node``.

    :param state: The state to search.
    :param node: The node whose ancestors are collected.
    :return: The ancestors of ``node``, excluding ``node`` itself unless it lies on a cycle.
    """
    seen: set[nodes.Node] = set()
    stack = [node]
    while stack:
        for edge in state.in_edges(stack.pop()):
            if edge.src not in seen:
                seen.add(edge.src)
                stack.append(edge.src)
    return seen


@make_properties
@transformation.explicit_cf_compatible
class InlineSDFG(transformation.SingleStateTransformation):
    """
    Inlines a single-state nested SDFG into a top-level SDFG.

    In particular, the steps taken are:

        1. All transient arrays become transients of the parent
        2. If a source/sink node is one of the inputs/outputs:

            a. Remove it
            b. Reconnect through external edges (map/accessnode)
            c. Replace and reoffset memlets with external data descriptor

        3. If other nodes carry the names of inputs/outputs:

            a. Replace data with external data descriptor
            b. Replace and reoffset memlets with external data descriptor

        4. If source/sink node is not connected to a source/destination, and
           the nested SDFG is in a scope, connect to scope with empty memlets
        5. Remove all unused external inputs/output memlet paths
        6. Remove isolated nodes resulting from previous step
    """

    nested_sdfg = transformation.PatternNode(nodes.NestedSDFG)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._connector_names: dict[SDFG, set[str]] | None = None

    @property
    def connector_names(self) -> dict[SDFG, set[str]] | None:
        """Per SDFG, the connector names of its tasklets; ``None`` = walked per apply. A driver that applies this
        transformation alone sets a dict: the walk then runs once per SDFG and inlining only adds to the names."""
        return self._connector_names

    @connector_names.setter
    def connector_names(self, names: dict[SDFG, set[str]] | None) -> None:
        self._connector_names = names

    @staticmethod
    def annotates_memlets():
        return True

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.nested_sdfg)]

    @staticmethod
    def _check_strides(
        inner_strides: list[symbolic.SymbolicType],
        outer_strides: list[symbolic.SymbolicType],
        memlet: Memlet,
        nested_sdfg: nodes.NestedSDFG,
    ) -> bool:
        """
        Returns True if the strides of the inner array can be matched
        to the strides of the outer array upon inlining. Takes into
        consideration memlet (un)squeeze and nested SDFG symbol mapping.

        :param inner_strides: The strides of the array inside the nested SDFG.
        :param outer_strides: The strides of the array in the external SDFG.
        :param nested_sdfg: Nested SDFG node with symbol mapping.
        :return: True if all strides match, False otherwise.
        """
        # Replace all inner symbols based on symbol mapping
        istrides = list(inner_strides)

        def replfunc(mapping):
            for i, s in enumerate(istrides):
                if symbolic.issymbolic(s):
                    istrides[i] = s.subs(mapping)

        symbolic.safe_replace(nested_sdfg.symbol_mapping, replfunc)

        if istrides == list(outer_strides):
            return True

        # Take unsqueezing into account
        dims_to_ignore = [i for i, s in enumerate(memlet.subset.size()) if s == 1]
        ostrides = [os for i, os in enumerate(outer_strides) if i not in dims_to_ignore]

        if len(ostrides) == 0:
            ostrides = [1]

        if len(ostrides) != len(istrides):
            return False

        return all(istr == ostr for istr, ostr in zip(istrides, ostrides))

    @staticmethod
    def _shared_connectors(
        state: SDFGState, sdfg: SDFG, nested_sdfg: nodes.NestedSDFG, candidates: set[str]
    ) -> set[str]:
        """
        Returns the connectors that are both inputs and outputs of the nested SDFG, are bound to the same outer
        container with the same offsets, and whose inner access nodes can be kept as they are upon inlining. Such
        access nodes may be read and written in any order, since reads and writes of the connector resolve to the
        same outer memory after inlining.

        :param state: The state containing the nested SDFG node.
        :param sdfg: The SDFG containing ``state``.
        :param nested_sdfg: The nested SDFG node.
        :param candidates: Names of connectors that are both input and output connectors.
        :return: The subset of ``candidates`` that fulfill the above conditions.
        """
        nstate: SDFGState = nested_sdfg.sdfg.nodes()[0]
        result = set()
        for conn in candidates:
            desc = nested_sdfg.sdfg.arrays[conn]
            in_edge = next(state.in_edges_by_connector(nested_sdfg, conn))
            out_edge = next(state.out_edges_by_connector(nested_sdfg, conn))
            imem, omem = in_edge.data, out_edge.data
            if imem.is_empty() or omem.is_empty() or imem.data != omem.data:
                continue
            if isinstance(sdfg.arrays[imem.data], data.View) or isinstance(desc, (data.View, data.Structure)):
                continue
            if imem.other_subset is not None or omem.other_subset is not None:
                continue
            # Inner indices address the outer container itself, whichever part of it each edge covers
            if not desc.is_equivalent(sdfg.arrays[imem.data]):
                continue
            # One inner access node must be outside every scope, where the outer paths reattach; none may copy from/to
            # data other than views of the connector
            accesses = [n for n in nstate.data_nodes() if n.data == conn]
            if all(nstate.entry_node(n) is not None for n in accesses):
                continue
            if any(
                not _is_view_of(nstate, neighbor, n)
                for n in accesses
                for neighbor in [e.src for e in data_edges(nstate, n, True)]
                + [e.dst for e in data_edges(nstate, n, False)]
                if isinstance(neighbor, (nodes.AccessNode, nodes.LibraryNode))
            ):
                continue
            result.add(conn)
        return result

    @staticmethod
    def _can_drop_shared_paths(
        state: SDFGState, nested_sdfg: nodes.NestedSDFG, conn: str, no_source: bool, no_sink: bool
    ) -> bool:
        """
        Checks whether a shared input/output connector (see ``_shared_connectors``) without a source (or sink) access
        node in the nested SDFG can be inlined. In that case, the outer input (or output) memlet path of the connector
        is removed upon inlining and the inner access nodes become access nodes of the outer container. This is only
        safe if no outer dataflow has to be ordered before (or after) the inlined nodes through that path.

        :param state: The state containing the nested SDFG node.
        :param nested_sdfg: The nested SDFG node.
        :param conn: The shared connector name.
        :param no_source: True if the connector has no valid source access node in the nested SDFG.
        :param no_sink: True if the connector has no valid sink access node in the nested SDFG.
        :return: True if the outer paths can be removed, False otherwise.
        """
        # Outer producers of the input would otherwise be reconnected into the inlined nodes (or lose their
        # ordering with them), and outer consumers of the output likewise
        if no_source:
            root = state.memlet_path(next(state.in_edges_by_connector(nested_sdfg, conn)))[0].src
            if not isinstance(root, nodes.AccessNode) or state.in_degree(root) > 0:
                return False
        if no_sink:
            terminal = state.memlet_path(next(state.out_edges_by_connector(nested_sdfg, conn)))[-1].dst
            if not isinstance(terminal, nodes.AccessNode) or state.out_degree(terminal) > 0:
                return False
        return True

    def can_be_applied(self, graph: SDFGState, expr_index, sdfg, permissive=False):
        nested_sdfg = self.nested_sdfg
        if nested_sdfg.no_inline:
            return False
        if len(nested_sdfg.sdfg.nodes()) != 1 or not isinstance(nested_sdfg.sdfg.nodes()[0], SDFGState):
            return False

        nested_state = nested_sdfg.sdfg.nodes()[0]

        # Ensure every connector has one incoming/outgoing edge and that it
        # is not empty
        in_connectors = set()
        out_connectors = set()
        for edge in graph.in_edges(nested_sdfg):
            if edge.dst_conn in in_connectors:
                return False
            if edge.data.is_empty() and not isinstance(edge.src, nodes.EntryNode):
                if edge.dst_conn:
                    return False
                continue  # An ordering edge, which ``order_inlined_body`` moves onto the body
            # NOTE: Empty memlets do not attach to connectors
            if edge.dst_conn or not edge.data.is_empty():
                in_connectors.add(edge.dst_conn)
        for edge in graph.out_edges(nested_sdfg):
            if edge.src_conn in out_connectors:
                return False
            if edge.data.is_empty() and not isinstance(edge.dst, nodes.ExitNode):
                if edge.src_conn:
                    return False
                continue
            # NOTE: Empty memlets do not attach to connectors
            if edge.src_conn or not edge.data.is_empty():
                out_connectors.add(edge.src_conn)

        # A copy from a source straight into a sink becomes an edge between two outer nodes, which no body node orders
        if ordering_edges(graph, nested_sdfg) and any(
            nested_state.in_degree(e.src) == 0 and nested_state.out_degree(e.dst) == 0
            for e in nested_state.edges()
            if isinstance(e.src, nodes.AccessNode) and isinstance(e.dst, nodes.AccessNode)
        ):
            return False

        shared_connectors = self._shared_connectors(graph, sdfg, nested_sdfg, in_connectors & out_connectors)

        # Ensure an in/out connector bound to two windows is not read back after its write (if in a scope), and ensure
        # no two connectors are directly connected to each other. An output-only connector read back keeps its path
        # through the scope exit from its last write (see ``scope_outputs`` in ``apply``).
        if graph.entry_node(nested_sdfg) is not None:
            all_connectors = in_connectors | out_connectors
            nstate = nested_sdfg.sdfg.node(0)
            for node in nstate.nodes():
                if isinstance(node, nodes.AccessNode):
                    if (
                        node.data in out_connectors
                        and node.data in in_connectors
                        and node.data not in shared_connectors
                        and data_edges(nstate, node, False)
                        and data_edges(nstate, node, True)
                    ):
                        return False
                    # An element input copied straight into an element output is staged in the scope
                    # (``_stage_connector_copies``); a wider one would need the inner memlet in outer coordinates, and
                    # one copied into another input has no such place.
                    if node.data in in_connectors and any(
                        e.dst.data in in_connectors
                        or (
                            e.dst.data in out_connectors
                            and self._staged_copy_form(graph, nested_sdfg, node.data, e.dst.data) is None
                        )
                        for e in data_edges(nstate, node, False)
                        if isinstance(e.dst, nodes.AccessNode)
                    ):
                        return False

        # Ensure that every connector has at least one corresponding access
        # node in the (nested) SDFG. Otherwise, inlining is not possible.
        inp_data = {conn: set() for conn in in_connectors}
        for e in graph.in_edges(nested_sdfg):
            src = graph.memlet_path(e)[0].src
            if isinstance(src, nodes.AccessNode) and e.dst_conn in inp_data:
                inp_data[e.dst_conn].add(src.data)
        out_data = dict()
        for e in graph.out_edges(nested_sdfg):
            dst = graph.memlet_path(e)[-1].dst
            if isinstance(dst, nodes.AccessNode) and not e.data.is_empty():
                out_data[dst.data] = e.src_conn
        rem_inpconns = dc(in_connectors)
        rem_outconns = dc(out_connectors)
        nstate: SDFGState = nested_sdfg.sdfg.nodes()[0]
        if not self.ordered_copies_fit_tasklets(graph, nested_sdfg):
            return False
        # A carrier's library neighbor is ordered through the outer access node on its connector
        # (``_order_library_neighbors``); one that also reaches the body through another connector (or is reached from
        # it, for an output) would close a cycle. One read from a scope entry would need a fresh access node there,
        # whose in-edge writes the container
        for node in self._order_carriers(nstate, in_connectors | out_connectors):
            for reads, edges in ((True, data_edges(nstate, node, False)), (False, data_edges(nstate, node, True))):
                if node.data not in (in_connectors if reads else out_connectors) or not any(
                    isinstance(e.dst if reads else e.src, nodes.LibraryNode) for e in edges
                ):
                    continue
                if reads:
                    outer = next(graph.in_edges_by_connector(nested_sdfg, node.data)).src
                    others = [e.src for e in graph.in_edges(nested_sdfg) if e.dst_conn != node.data]
                    if isinstance(outer, nodes.EntryNode):
                        return False
                else:
                    outer = next(graph.out_edges_by_connector(nested_sdfg, node.data)).dst
                    others = [e.dst for e in graph.out_edges(nested_sdfg) if e.src_conn != node.data]
                if isinstance(outer, nodes.AccessNode):
                    linked = descendants(graph, outer) if reads else ancestors(graph, outer)
                    if any(other is outer or other in linked for other in others):
                        return False
        # Verify that all connectors have a corresponding access node that is valid
        valid_inpconns = set()
        valid_outconns = set()
        for node in nstate.nodes():
            if isinstance(node, nodes.AccessNode):
                if node.data not in valid_inpconns and node.data in in_connectors:
                    if nstate.entry_node(node) is not None:
                        pass  # Invalid matching node, in scope
                    elif data_edges(nstate, node, True):
                        pass  # Invalid matching node, has incoming data (``_order_by_tasklet`` takes its ordering edges)
                    else:
                        valid_inpconns.add(node.data)
                if node.data not in valid_outconns and node.data in out_connectors:
                    if nstate.entry_node(node) is not None:
                        pass  # Invalid matching node, in scope
                    elif data_edges(nstate, node, False):
                        pass  # Invalid matching node, has outgoing data
                    else:
                        valid_outconns.add(node.data)
                if node.data in rem_inpconns:
                    rem_inpconns.remove(node.data)
                if node.data in rem_outconns:
                    rem_outconns.remove(node.data)
        # A shared connector may lack a source or sink access node, if its outer path can be dropped safely
        for conn in shared_connectors & ((in_connectors - valid_inpconns) | (out_connectors - valid_outconns)):
            no_source, no_sink = conn not in valid_inpconns, conn not in valid_outconns
            if not self._can_drop_shared_paths(graph, nested_sdfg, conn, no_source, no_sink):
                return False
            valid_inpconns.add(conn)
            valid_outconns.add(conn)
        if len(valid_inpconns) != len(in_connectors) or len(valid_outconns) != len(out_connectors):
            return False
        if len(rem_outconns) > 0:
            # Check if remaining outputs would disconnect anything or can be pruned
            for conn in rem_outconns:
                for e in graph.out_edges_by_connector(nested_sdfg, conn):
                    if graph.out_degree(e.dst) > 0:
                        return False

        if len(rem_inpconns) > 0:
            for inpconn in list(rem_inpconns):
                for access in inp_data[inpconn]:
                    if access in out_data.keys():
                        rem_inpconns.remove(inpconn)
                        break
        if len(rem_inpconns) > 0:
            # Check if remaining inputs would disconnect anything or can be pruned
            for conn in rem_inpconns:
                for e in graph.in_edges_by_connector(nested_sdfg, conn):
                    if graph.in_degree(e.src) > 0:
                        return False

        # Do not inline if an inner/outer connector pair disagrees on vector-ness.
        # The current memlet reoffset does not scale scalar indices for vector elements,
        # so inlining would access the wrong memory locations.
        nsdfg = nested_sdfg.sdfg
        for edge in graph.in_edges(nested_sdfg):
            if edge.data.is_empty():
                continue
            src = graph.memlet_path(edge)[0].src
            if not isinstance(src, nodes.AccessNode):
                continue
            inner_dtype = nsdfg.arrays[edge.dst_conn].dtype
            outer_dtype = sdfg.arrays[src.data].dtype
            if isinstance(inner_dtype, dtypes.vector) != isinstance(outer_dtype, dtypes.vector):
                return False
        for edge in graph.out_edges(nested_sdfg):
            if edge.data.is_empty():
                continue
            dst = graph.memlet_path(edge)[-1].dst
            if not isinstance(dst, nodes.AccessNode):
                continue
            inner_dtype = nsdfg.arrays[edge.src_conn].dtype
            outer_dtype = sdfg.arrays[dst.data].dtype
            if isinstance(inner_dtype, dtypes.vector) != isinstance(outer_dtype, dtypes.vector):
                return False
        # Legacy nested SDFGs must first be converted with ``dealias.convert_legacy_nested_sdfgs``
        windowed = dealias.windowed_connectors(nested_sdfg.sdfg)
        if windowed:
            warnings.warn(
                f'Nested SDFG "{nested_sdfg.label}" was not inlined because its connectors '
                f"{sorted(windowed)} describe a window of the outer container rather than the container "
                "itself, as nested SDFGs built under the earlier semantics do. Convert them first with "
                "`dace.sdfg.dealias.convert_legacy_nested_sdfgs(sdfg)`."
            )
            return False

        return True

    @staticmethod
    def _same_container(src: nodes.Node, dst: nodes.Node, memlet: Memlet) -> bool:
        """Whether reconnecting ``src -> dst`` with ``memlet`` would copy a container onto itself.

        A connector names the whole outer container (windowed connectors are refused above), so an outer access node
        and an inlined one of the same container are that container twice: a data edge between them would be an
        identity copy, which moves nothing and which every later pass would have to recognize. A WCR memlet is not
        an identity -- it accumulates -- and keeps its edge.
        """
        return (
            isinstance(src, nodes.AccessNode)
            and isinstance(dst, nodes.AccessNode)
            and src.data == dst.data
            and memlet.wcr is None
        )

    def _remove_edge_path(
        self, state: SDFGState, edge_map: dict[str, MultiConnectorEdge], unused: set[str], reverse: bool = False
    ) -> list[MultiConnectorEdge]:
        """Remove all edges along a path, until memlet tree contains siblings
        that should not be removed. Removes resulting isolated nodes as
        well. Operates in place.

        :param state: The state in which to remove edges.
        :param edge_map: Mapping from identifier to edge, used as a
                         predicate for removal.
        :param unused: Set of edge identifiers to remove.
        :param reverse: If False, removes forward in path, otherwise
                        backward.
        :return: List of edges from removed nodes at the path's end.
        """

        if reverse:
            edge_func = lambda e: state.out_edges(e.src)
            edge_pred = lambda pedge, e: e.src_conn == pedge.src_conn
        else:
            edge_func = lambda e: state.in_edges(e.dst)
            edge_pred = lambda pedge, e: e.dst_conn == pedge.dst_conn

        result = []

        for identifier, edge in edge_map.items():
            if identifier in unused:
                path = state.memlet_path(edge)
                pedge = None
                for i, pedge in enumerate(reversed(path) if reverse else path):
                    # If there are no other edges, it is safe to remove
                    if len([e for e in edge_func(pedge) if edge_pred(pedge, e)]) == 1:
                        # Remove connectors as well
                        state.remove_edge_and_connectors(pedge)
                        # If both are scope nodes and no more edges connect them, add empty memlet
                        if isinstance(pedge.src, (nodes.EntryNode, nodes.ExitNode)) and isinstance(
                            pedge.dst, (nodes.EntryNode, nodes.ExitNode)
                        ):
                            state.add_nedge(pedge.src, pedge.dst, Memlet())
                    else:
                        if i > 0:
                            # The scope connector on the near side of this edge lost its counterpart in the
                            # previous step, so the edge must go even though the far side is still in use
                            state.remove_edge(pedge)
                            if reverse:
                                pedge.dst.remove_in_connector(pedge.dst_conn)
                            else:
                                pedge.src.remove_out_connector(pedge.src_conn)
                            if (
                                isinstance(pedge.src, (nodes.EntryNode, nodes.ExitNode))
                                and isinstance(pedge.dst, (nodes.EntryNode, nodes.ExitNode))
                                and not state.edges_between(pedge.src, pedge.dst)
                            ):
                                state.add_nedge(pedge.src, pedge.dst, Memlet())
                        break
                else:  # Reached terminus without breaking, remove external node
                    if pedge is not None:
                        node = pedge.src if reverse else pedge.dst

                        # A scope node that other edges still use is part of the surrounding
                        # graph: return the connecting edge so the caller can reattach it to
                        # the inlined subgraph. One left with no edges at all has to go --
                        # the caller reconnects nothing when the data has no access node
                        # inside the subgraph, and an isolated node fails validation.
                        if isinstance(node, (nodes.EntryNode, nodes.ExitNode)) and state.degree(node) > 0:
                            result.append(pedge)
                            continue

                        # Keep track of edges on the other end of these nodes,
                        # they will be used to reconnect to first/last
                        # occurrence of access nodes in the inlined subgraph.
                        if reverse:
                            result.extend(state.in_edges(node))
                        else:
                            result.extend(state.out_edges(node))

                        state.remove_node(node)

        return result

    def apply(self, state: SDFGState, sdfg: SDFG):
        nsdfg_node = self.nested_sdfg
        nsdfg: SDFG = nsdfg_node.sdfg

        nstate: SDFGState = nsdfg.nodes()[0]

        nsdfg_scope_entry = state.entry_node(nsdfg_node)
        nsdfg_scope_exit = state.exit_node(nsdfg_scope_entry) if nsdfg_scope_entry is not None else None

        #######################################################
        # Collect and update top-level SDFG metadata

        # Global/init/exit code
        for loc, code in nsdfg.global_code.items():
            sdfg.append_global_code(code.code, loc)
        for loc, code in nsdfg.init_code.items():
            sdfg.append_init_code(code.code, loc)
        for loc, code in nsdfg.exit_code.items():
            sdfg.append_exit_code(code.code, loc)

        # Callbacks and other types
        sdfg._callback_mapping.update(nsdfg.callback_mapping)

        # Environments
        for node in nstate.nodes():
            if isinstance(node, nodes.CodeNode):
                node.environments |= nsdfg_node.environments

        # Collect isolated nodes before inlining
        isolated_nodes = {n for n in state.data_nodes() if state.degree(n) == 0}
        # What ran after the nested node as a whole; its body must still precede them once spliced in
        successors = OrderedSet(e.dst for e in state.out_edges(nsdfg_node))
        predecessors = OrderedSet(e.src for e in state.in_edges(nsdfg_node))

        # Find original source/destination edges (there is only one edge per
        # connector, according to match)
        inputs: dict[str, MultiConnectorEdge] = {}
        outputs: dict[str, MultiConnectorEdge] = {}
        views: dict[str, tuple[str, Memlet]] = {}
        input_set: dict[str, str] = {}
        output_set: dict[str, str] = {}
        ordering = ordering_edges(state, nsdfg_node)
        for e in state.in_edges(nsdfg_node):
            if e in ordering:
                continue
            inputs[e.dst_conn] = e
            input_set[e.data.data] = e.dst_conn
            if isinstance(e.src, nodes.AccessNode):
                d = e.src.data
                if d in sdfg.arrays and isinstance(sdfg.arrays[d], data.View):
                    ve = sdutil.get_view_edge(state, e.src)
                    arr = state.memlet_tree(ve).root().edge.src.data
                    srcset = ve.data.src_subset
                    dstset = ve.data.dst_subset
                    mem = dc(ve.data)
                    mem.data = arr
                    mem.subset = srcset
                    mem.other_subset = dstset
                    views[d] = (arr, mem)
        for e in state.out_edges(nsdfg_node):
            if e in ordering:
                continue
            outputs[e.src_conn] = e
            output_set[e.data.data] = e.src_conn
            if isinstance(e.dst, nodes.AccessNode):
                d = e.dst.data
                if d in sdfg.arrays and isinstance(sdfg.arrays[d], data.View):
                    ve = sdutil.get_view_edge(state, e.dst)
                    arr = state.memlet_tree(ve).root().edge.dst.data
                    srcset = ve.data.src_subset
                    dstset = ve.data.dst_subset
                    mem = dc(ve.data)
                    mem.data = arr
                    mem.subset = dstset
                    mem.other_subset = srcset
                    views[d] = (arr, mem)

        rename_shadowing_scopes(state, nsdfg_node)
        # Replace symbols using invocation symbol mapping
        # Two-step replacement (N -> __dacesym_N --> map[N]) to avoid clashes
        symbolic.safe_replace(nsdfg_node.symbol_mapping, nsdfg.replace_dict)
        sdfg.symbol_repo.runtime_premises.update(nsdfg.symbol_repo.runtime_premises)

        # The replacement restates the descriptors of this SDFG and the symbol mappings of the nested SDFGs within,
        # but not the connector descriptors inside those. Symbol mapping entries that are not plain symbols (e.g.,
        # ``{'M': 20}``) are kept on the node rather than folded, so an inner nested SDFG connected to ``X[M, K]`` still
        # reads ``[M, K]`` while ``X`` became ``X[20, K]``. Integrating the nested SDFGs restates those connectors.
        dealias.integrate_nested_sdfgs_within(nsdfg)

        # Access nodes that need to be reshaped
        reshapes: set[str] = set()
        for aname, array in nsdfg.arrays.items():
            if array.transient:
                continue
            edge = None
            if aname in inputs:
                edge = inputs[aname]
                if len(array.shape) > len(edge.data.subset):
                    reshapes.add(aname)
                    continue
            if aname in outputs:
                edge = outputs[aname]
                if len(array.shape) > len(edge.data.subset):
                    reshapes.add(aname)
                    continue
            if edge is not None and not InlineSDFG._check_strides(
                array.strides, sdfg.arrays[edge.data.data].strides, edge.data, nsdfg_node
            ):
                reshapes.add(aname)
                continue
            # A connector may keep an ``offset`` of its own -- the origin of the index space the memlets inside are
            # written in, e.g., to keep one-based indices -- which only a view of the container carries over
            if (
                edge is not None
                and isinstance(array, data.Array)
                and isinstance(sdfg.arrays[edge.data.data], data.Array)
                and list(array.offset) != list(sdfg.arrays[edge.data.data].offset)
            ):
                reshapes.add(aname)
                # A connector that is the whole container is no window of the edge's subset: its indices count
                # from the container's first element, whatever the edge names, and so must the view's
                container = sdfg.arrays[edge.data.data]
                if array.is_equivalent(container):
                    for bound_edge in (inputs.get(aname), outputs.get(aname)):
                        if bound_edge is not None:
                            bound_edge.data.subset = subsets.Range.from_array(container)
        # Among the nodes needing reshapes are any input/output nodes directly being used by library nodes. The shape
        # influences the behavior of the access nodes and thus the reshapes through views are necessary.
        for node in nstate.nodes():
            if isinstance(node, nodes.LibraryNode):
                for ie in nstate.in_edges(node):
                    root = nstate.memlet_tree(ie).root().edge
                    if isinstance(root.src, nodes.AccessNode) and root.src.data in inputs:
                        ndesc = nsdfg.arrays[root.src.data]
                        outer_desc = sdfg.arrays[inputs[root.src.data].data.data]
                        if not symbolic.same_value(ndesc.shape, outer_desc.shape) or not symbolic.same_value(
                            ndesc.strides, outer_desc.strides
                        ):
                            reshapes.add(root.src.data)
                for oe in nstate.out_edges(node):
                    root = nstate.memlet_tree(oe).root().edge
                    if isinstance(root.dst, nodes.AccessNode) and root.dst.data in outputs:
                        ndesc = nsdfg.arrays[root.dst.data]
                        outer_desc = sdfg.arrays[outputs[root.dst.data].data.data]
                        if not symbolic.same_value(ndesc.shape, outer_desc.shape) or not symbolic.same_value(
                            ndesc.strides, outer_desc.strides
                        ):
                            reshapes.add(root.dst.data)

        # A tasklet connector may not share its name with a container, symbol or constant (see validation): one of
        # the nested state's that names a parent one is renamed, as InlineMultistateSDFG does

        disambiguate_code_connectors(
            nsdfg, set(sdfg.arrays) | set(nsdfg.arrays) | set(sdfg.symbols) | set(sdfg.constants)
        )
        # All transients become transients of the parent (if data already
        # exists, find new name)
        # A connector of a code node may not share a name with data either (see validation), and the code nodes of
        # the nested state join the parent too.
        inlined_connectors = code_connector_names([nstate])
        if self.connector_names is None:
            parent_connectors = code_connector_names(sdfg.states())
        else:
            parent_connectors = self.connector_names.get(sdfg)
            if parent_connectors is None:
                parent_connectors = self.connector_names[sdfg] = code_connector_names(sdfg.states())
        taken = set(sdfg.arrays) | set(sdfg.symbols) | set(sdfg.constants) | parent_connectors | inlined_connectors
        parent_connectors |= inlined_connectors
        # Mapping from nested transient name to top-level name
        transients: dict[str, str] = {}
        # Each run of a nested SDFG inside a scope has its own state- and SDFG-lifetime transients. In the parent those
        # lifetimes lie outside the scope, where all its iterations share one buffer.
        in_scope = state.entry_node(nsdfg_node) is not None
        # One connector walk for every name minted below: until the nested nodes move out, this adds
        # descriptors and constants only, which the view reads live.
        used_names = sdutil.UsedNamesAndConnectors(sdfg)
        for node in nstate.nodes():
            if isinstance(node, nodes.AccessNode):
                datadesc = nsdfg.arrays[node.data]
                if node.data not in transients and datadesc.transient:
                    new_name = node.data
                    if new_name in taken:
                        new_name = f"{nsdfg.label}_{node.data}"

                    # Connector-aware: a nested name like a copy expansion's `_cpy_in` lifted into a
                    # graph that still holds unexpanded library nodes must dodge their connectors.
                    new_name = find_new_name(new_name.replace(".", "_"), used_names)
                    if in_scope and (
                        datadesc.lifetime.is_region or datadesc.lifetime == dtypes.AllocationLifetime.State
                    ):
                        datadesc.lifetime = dtypes.AllocationLifetime.Automatic
                    name = sdfg.add_datadesc(new_name, datadesc)
                    transients[node.data] = name

        self.assign_ordered_copies(state, nsdfg_node)
        deferred_orders = self._order_by_tasklet(nstate, inputs.keys() | outputs.keys())

        # Collect nodes to add to top-level graph
        new_incoming_edges: dict[nodes.Node, MultiConnectorEdge] = {}
        new_outgoing_edges: dict[nodes.Node, MultiConnectorEdge] = {}

        source_accesses = OrderedSet()
        sink_accesses = OrderedSet()
        for node in nstate.source_nodes():
            if isinstance(node, nodes.AccessNode) and node.data not in transients and node.data not in reshapes:
                try:
                    new_incoming_edges[node] = inputs[node.data]
                    source_accesses.add(node)
                except KeyError:
                    pass
        # An output also written at a node that is read again is no sink in a scope: the exit's memlet must declare
        # every write, and one read from the last write alone would hide the others
        rewritten = {
            node.data
            for node in nstate.data_nodes()
            if in_scope and data_edges(nstate, node, True) and data_edges(nstate, node, False)
        }
        for node in nstate.sink_nodes():
            if isinstance(node, nodes.AccessNode) and node.data not in {*transients, *reshapes, *rewritten}:
                try:
                    new_outgoing_edges[node] = outputs[node.data]
                    sink_accesses.add(node)
                except KeyError:
                    pass

        # All constants (and associated transients) become constants of the parent
        renamed_constants: dict[str, str] = {}
        for cstname, (csttype, cstval) in nsdfg.constants_prop.items():
            # The parent's own constant of the same name, type and value is this one: nesting copied it down
            if cstname not in transients and holds_constant(sdfg, cstname, csttype, cstval):
                continue
            if not sdfg.is_name_free(cstname):
                if cstname in transients:
                    newname = transients[cstname]
                else:
                    newname = sdfg.find_new_constant(cstname)
                    transients[cstname] = newname
                    renamed_constants[cstname] = newname
                sdfg.constants_prop[newname] = (csttype, cstval)
            else:
                sdfg.constants_prop[cstname] = (csttype, cstval)
        # Code and memlets read a constant by name, too
        if renamed_constants:
            nsdfg.replace_dict(renamed_constants)

        #######################################################
        # Replace data on inlined SDFG nodes/edges

        # Replace data names with their top-level counterparts
        repldict = {}
        repldict.update(transients)
        repldict.update({k: v.data.data for k, v in itertools.chain(inputs.items(), outputs.items())})

        # Add views whenever reshapes are necessary
        for dname in reshapes:
            desc = nsdfg.arrays[dname]
            # To avoid potential confusion, rename protected __return keyword
            if dname.startswith("__return"):
                newname = f"{nsdfg.name}_ret{dname[8:]}"
            else:
                newname = dname
            # Connector-aware: a copy expansion's wrapper arrays are named after its connectors
            # (`_cpy_in`), and a view lifted under that name collides with any still-unexpanded
            # library node's connector at validation.
            newname = find_new_name(newname.replace(".", "_"), used_names)
            newname, _ = sdfg.add_view(
                newname,
                desc.shape,
                desc.dtype,
                storage=desc.storage,
                strides=desc.strides,
                offset=desc.offset,
                debuginfo=desc.debuginfo,
                allow_conflicts=desc.allow_conflicts,
                total_size=desc.total_size,
                alignment=desc.alignment,
                may_alias=desc.may_alias,
            )
            repldict[dname] = newname

        orig_data: dict[nodes.AccessNode | MultiConnectorEdge, str] = {}
        for node in nstate.nodes():
            if isinstance(node, nodes.AccessNode):
                if "." in node.data:
                    parts = node.data.split(".")
                    root_container = parts[0]
                    if root_container in repldict:
                        orig_data[node] = node.data
                        full_data = [repldict[root_container]] + parts[1:]
                        node.data = ".".join(full_data)
                elif node.data in repldict:
                    orig_data[node] = node.data
                    node.data = repldict[node.data]
        for edge in nstate.edges():
            if edge.data.data is not None and "." in edge.data.data:
                parts = edge.data.data.split(".")
                root_container = parts[0]
                if root_container in repldict:
                    orig_data[edge] = edge.data.data
                    full_data = [repldict[root_container]] + parts[1:]
                    edge.data.data = ".".join(full_data)
            elif edge.data.data in repldict:
                orig_data[edge] = edge.data.data
                edge.data.data = repldict[edge.data.data]
        # A Python tasklet may name a container in its code rather than through a connector (the readable generator's
        # ``InlineTaskletConnectors``); it reads the container under its new name too. C++ code names its own locals,
        # which a container's name may match.
        renamed = {old: new for old, new in repldict.items() if old != new}
        for node in nstate.nodes():
            if isinstance(node, nodes.Tasklet) and node.language == dtypes.Language.Python and renamed:
                names = renamed.keys() - node.in_connectors.keys() - node.out_connectors.keys()
                code_repl = {name: renamed[name] for name in names if name in node.code.as_string}
                if code_repl:
                    replace_in_codeblock(node.code, code_repl, node, nsdfg)

        # Add extra access nodes for out/in view nodes
        inv_reshapes = {repldict[r]: r for r in reshapes}
        for node in nstate.nodes():
            if isinstance(node, nodes.AccessNode) and node.data in inv_reshapes:
                if nstate.in_degree(node) > 0 and nstate.out_degree(node) > 0:
                    # Such a node has to be in the output set
                    edge = outputs[inv_reshapes[node.data]]

                    # Redirect outgoing edges through access node
                    out_edges = list(nstate.out_edges(node))
                    anode = nstate.add_access(edge.data.data)
                    vnode = nstate.add_access(node.data)
                    nstate.add_nedge(node, anode, edge.data)
                    nstate.add_nedge(anode, vnode, edge.data)
                    for e in out_edges:
                        nstate.remove_edge(e)
                        nstate.add_edge(vnode, e.src_conn, e.dst, e.dst_conn, e.data)

        #######################################################
        # Add nested SDFG into top-level SDFG

        # Add nested nodes into original state
        boundary_accesses = source_accesses | sink_accesses
        subgraph = SubgraphView(nstate, [n for n in nstate.nodes() if n not in boundary_accesses])
        state.add_nodes_from(subgraph.nodes())
        for edge in subgraph.edges():
            state.add_edge(edge.src, edge.src_conn, edge.dst, edge.dst_conn, Memlet.from_memlet(edge.data))
        order_inlined_body(state, nsdfg_node, subgraph.nodes(), boundary_accesses, ordering)
        move_scopes(nsdfg, sdfg)

        #######################################################
        # Reconnect inlined SDFG

        if nsdfg_scope_entry is not None:
            self._stage_connector_copies(new_incoming_edges, new_outgoing_edges, nstate, state)

        # If both source and sink nodes are inputs/outputs, reconnect once
        edges_to_ignore = self._modify_access_to_access(new_incoming_edges, nsdfg, nstate, state, orig_data)
        edges_to_ignore |= self._modify_access_to_access(
            new_outgoing_edges, nsdfg, nstate, state, orig_data, False, edges_to_ignore
        )

        source_to_outer = {n: e.src for n, e in new_incoming_edges.items()}
        sink_to_outer = {n: e.dst for n, e in new_outgoing_edges.items()}
        # If a source/sink node is one of the inputs/outputs, reconnect it,
        # replacing memlets in outgoing/incoming paths
        modified_edges = set()
        modified_edges |= self._modify_memlet_path(
            new_incoming_edges, nstate, state, sink_to_outer, True, edges_to_ignore
        )
        modified_edges |= self._modify_memlet_path(
            new_outgoing_edges, nstate, state, source_to_outer, False, edges_to_ignore
        )

        # Reshape: add connections to viewed data
        self._modify_reshape_data(reshapes, repldict, inputs, nstate, state, True)
        self._modify_reshape_data(reshapes, repldict, outputs, nstate, state, False)

        # Modify all other internal edges pertaining to input/output nodes
        for node in subgraph.nodes():
            if isinstance(node, nodes.AccessNode):
                if node.data in input_set or node.data in output_set:
                    if node.data in input_set:
                        outer_edge = inputs[input_set[node.data]]
                    else:
                        outer_edge = outputs[output_set[node.data]]

                    # In case of Views, add connections
                    # to the corresponding Arrays
                    if node.data in views:
                        nview = state.add_access(node.data)
                        for e in state.out_edges(node):
                            helpers.redirect_edge(state, e, nview)
                        arr, mem = views[node.data]
                        narr = state.add_access(arr)
                        # `views` connectors, not plain copies: a View descriptor yields one pointer per
                        # state, so an unbound duplicate access node silently rebinds the whole container.
                        state.add_edge(node, "views", narr, None, dc(mem))
                        state.add_edge(narr, None, nview, "views", dc(mem))

        # If source/sink node is not connected to a source/destination access
        # node, and the nested SDFG is in a scope, connect to scope with empty
        # memlets.
        if nsdfg_scope_entry is not None:
            for node in subgraph.nodes():
                if state.in_degree(node) == 0:
                    state.add_edge(nsdfg_scope_entry, None, node, None, Memlet())
                if state.out_degree(node) == 0:
                    state.add_edge(node, None, nsdfg_scope_exit, None, Memlet())

        # Replace nested SDFG parents with new SDFG
        for node in nstate.nodes():
            if isinstance(node, nodes.NestedSDFG):
                node.sdfg.parent = state
                node.sdfg.parent_sdfg = sdfg
                node.sdfg.parent_nsdfg_node = node

        # Remove all unused external inputs/output memlet paths, as well as
        # resulting isolated nodes
        inverse_repldict = {v: k for k, v in repldict.items()}
        removed_in_edges = self._remove_edge_path(
            state, inputs, set(inputs.keys()) - {inverse_repldict[n.data] for n in source_accesses}, reverse=True
        )
        unsunk_outputs = set(outputs.keys()) - {inverse_repldict[n.data] for n in sink_accesses}
        # An output without a sink access node (a shared connector whose node is written, then read) keeps its path
        # through the enclosing scope's exit: without it the write happens inside the scope with no memlet out of it,
        # and nothing orders the rest of the state after it (a device copy-back would run before the kernel).
        scope_outputs = {
            conn: outputs[conn]
            for conn in unsunk_outputs
            if nsdfg_scope_exit is not None and outputs[conn].dst is nsdfg_scope_exit
        }
        removed_out_edges = self._remove_edge_path(state, outputs, unsunk_outputs - set(scope_outputs), reverse=False)

        # Re-add in/out edges to first/last nodes in subgraph, outside every scope of it
        top = nstate.scope_dict()
        order = [x for x in nx.topological_sort(nstate._nx) if isinstance(x, nodes.AccessNode) and top[x] is None]
        for edge in removed_in_edges:
            # Find first access node that refers to this edge
            try:
                node = next(
                    n
                    for n in order
                    if n.data == edge.data.data or ("." in n.data and n.data.split(".")[0] == edge.data.data)
                )
            except StopIteration:
                continue
                # raise NameError(f'Access node with data "{edge.data.data}" not found in'
                #                 f' nested SDFG "{nsdfg.name}" while inlining '
                #                 '(reconnecting inputs)')
            if node.data != edge.data.data:
                anode = state.add_access(edge.data.data)
                state.add_edge(edge.src, edge.src_conn, anode, edge.dst_conn, edge.data)
                state.add_edge(anode, None, node, None, Memlet())
            elif self._same_container(edge.src, node, edge.data):
                # The outer node IS the container the inlined node reads: only the order remains.
                state.add_nedge(edge.src, node, Memlet())
            else:
                state.add_edge(edge.src, edge.src_conn, node, edge.dst_conn, edge.data)
            # Fission state if necessary
            cc = utils.weakly_connected_component(state, node)
            if not any(n in cc for n in subgraph.nodes()):
                helpers.state_fission(cc)
        for edge in removed_out_edges:
            # Find last access node that refers to this edge
            try:
                node = next(
                    n
                    for n in reversed(order)
                    if n.data == edge.data.data or ("." in n.data and n.data.split(".")[0] == edge.data.data)
                )
            except StopIteration:
                continue
                # raise NameError(f'Access node with data "{edge.data.data}" not found in'
                #                 f' nested SDFG "{nsdfg.name}" while inlining '
                #                 '(reconnecting outputs)')
            if node.data != edge.data.data:
                anode = state.add_access(edge.data.data)
                state.add_edge(node, None, anode, None, Memlet())
                state.add_edge(anode, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
            elif self._same_container(node, edge.dst, edge.data):
                # The inlined node already wrote the container the outer node holds: only the order remains.
                state.add_nedge(node, edge.dst, Memlet())
            else:
                state.add_edge(node, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
            # Fission state if necessary
            cc = utils.weakly_connected_component(state, node)
            if not any(n in cc for n in subgraph.nodes()):
                cc2 = SubgraphView(state, [n for n in state.nodes() if n not in cc])
                state = helpers.state_fission(cc2)
        # The last inlined access node of each such output now feeds the scope exit in the nested SDFG's place. A
        # written one: an unwritten read of the same data can sort after the write and would not order it.
        for conn, edge in scope_outputs.items():
            candidates = [n for n in reversed(order) if n.data == edge.data.data and n in state._nodes]
            last = next((n for n in candidates if state.in_degree(n) > 0), next(iter(candidates), None))
            if last is None:
                self._remove_edge_path(state, {conn: edge}, {conn}, reverse=False)
                continue
            state.remove_edge(edge)
            # This edge stands for what one run of the body writes. The connector's memlet is the window the body
            # indexes into, which a later pass would take for an access of the node.
            outgoing = dc(edge.data)
            written = [
                e.data.get_dst_subset(e, state) for n in candidates for e in state.in_edges(n) if not e.data.is_empty()
            ]
            if written and all(subset is not None for subset in written):
                facts = sdfg.facts() if len(written) > 1 else symbolic.Facts.none()
                outgoing.subset = dc(reduce(lambda one, other: subsets.union(one, other, facts), written))
                outgoing.volume = outgoing.subset.num_elements()
            state.add_edge(last, None, edge.dst, edge.dst_conn, outgoing)

        inlined = {}
        for node, parent in nstate.scope_dict().items():
            if parent is None and node in subgraph.nodes():
                inlined[node] = nstate.exit_node(node) if isinstance(node, nodes.EntryNode) else node
                inlined[inlined[node]] = inlined[node]
        keep_nest_order(state, inlined, successors, predecessors)
        # After the nest order: an ordering edge into an outer access node would make keep_nest_order see it written
        self._order_library_neighbors(state, deferred_orders)

        #######################################################
        # Remove nested SDFG node
        state.remove_node(nsdfg_node)
        # A node-less body leaves its enclosing maps with nothing between entry and exit
        remove_emptied_map_scopes(state, nsdfg_scope_entry, nsdfg_scope_exit)

        # Remove newly-generated isolated nodes if exist
        for dnode in state.data_nodes():
            if state.degree(dnode) == 0 and dnode not in isolated_nodes:
                state.remove_node(dnode)

    @staticmethod
    def _order_carriers(nstate: SDFGState, connectors: set[str]) -> list[nodes.AccessNode]:
        """The connector access nodes that may become boundary nodes -- read but not written, or written but not
        read, inside -- and carry ordering edges. One inside a map is never on the boundary: its ordering edge from the
        map entry holds it in the scope."""
        scope = nstate.scope_dict()
        return [
            node
            for node in nstate.data_nodes()
            if node.data in connectors
            and scope[node] is None
            and any(e.data.is_empty() for e in nstate.all_edges(node))
            and not (data_edges(nstate, node, True) and data_edges(nstate, node, False))
        ]

    @staticmethod
    def ordered_copies(state: SDFGState, node: nodes.NestedSDFG) -> list[MultiConnectorEdge]:
        """The copies between access nodes in the state within ``node`` that lose an order they need when inlined.

        A copy runs with its source. One that ordering edges place after something loses that place with the source, a
        boundary node; one from connector to connector becomes an edge between two outer nodes, side by side with every
        other such copy. The order is needed where another access touches an element the copy writes, or writes one it
        reads. A reader of the copy's own target follows it by data."""
        nstate = node.sdfg.node(0)
        outer = {e.dst_conn: e.data.data for e in state.in_edges(node) if e.dst_conn}
        outer.update({e.src_conn: e.data.data for e in state.out_edges(node) if e.src_conn})
        carriers = set(InlineSDFG._order_carriers(nstate, set(outer)))
        copies = [
            edge
            for edge in nstate.edges()
            if isinstance(edge.src, nodes.AccessNode)
            and isinstance(edge.dst, nodes.AccessNode)
            and not edge.data.is_empty()
            and not any(isinstance(node.sdfg.arrays[end.data], data.View) for end in (edge.src, edge.dst))
            and (
                (edge.src in carriers and any(e.data.is_empty() for e in nstate.in_edges(edge.src)))
                or (
                    edge.src.data in outer and edge.dst.data in outer and (edge.src in carriers or edge.dst in carriers)
                )
            )
        ]
        if not copies:
            return []
        accesses = [
            (outer.get(n.data, n.data), written, n, e)
            for n in nstate.data_nodes()
            for written in (True, False)
            for e in data_edges(nstate, n, written)
        ]

        facts = SymbolResolver().facts_at(nstate)

        def needs_order(copied: MultiConnectorEdge) -> bool:
            read, target = outer.get(copied.src.data, copied.src.data), outer.get(copied.dst.data, copied.dst.data)
            source, sink = copied.data.get_src_subset(copied, nstate), copied.data.get_dst_subset(copied, nstate)
            for name, written, n, e in accesses:
                if e is copied or (n is copied.dst and not written):
                    continue
                subset = e.data.get_dst_subset(e, nstate) if written else e.data.get_src_subset(e, nstate)
                touched = [sink] * (name == target) + [source] * (name == read and written)
                for own in touched:
                    if own is None or subset is None:
                        return True
                    if subsets.intersects(own, subset, facts) is not symbolic.Truth.FALSE:
                        return True
            return False

        return [edge for edge in copies if needs_order(edge)]

    @staticmethod
    def ordered_copies_fit_tasklets(state: SDFGState, node: nodes.NestedSDFG) -> bool:
        """Whether an assignment tasklet can make each of the :meth:`ordered_copies`: one element, within reach."""
        nstate = node.sdfg.node(0)
        for edge in InlineSDFG.ordered_copies(state, node):
            for subset in (edge.data.get_src_subset(edge, nstate), edge.data.get_dst_subset(edge, nstate)):
                if subset is None or subset.num_elements() != 1:
                    return False
            on_gpu = any(node.sdfg.arrays[end.data].storage in dtypes.GPU_STORAGES for end in (edge.src, edge.dst))
            if on_gpu and not is_devicelevel_gpu(state.sdfg, state, node):
                return False
        return True

    @staticmethod
    def assign_ordered_copies(state: SDFGState, node: nodes.NestedSDFG) -> None:
        """Makes each of the :meth:`ordered_copies` by an assignment tasklet, which ``_order_by_tasklet`` can order."""
        nstate = node.sdfg.node(0)
        for edge in InlineSDFG.ordered_copies(state, node):
            read = Memlet(
                data=edge.src.data, subset=dc(edge.data.get_src_subset(edge, nstate)), dynamic=edge.data.dynamic
            )
            written = Memlet(
                data=edge.dst.data,
                subset=dc(edge.data.get_dst_subset(edge, nstate)),
                wcr=edge.data.wcr,
                wcr_nonatomic=edge.data.wcr_nonatomic,
                dynamic=edge.data.dynamic,
            )
            assign = nstate.add_tasklet("copy", {"__inp"}, {"__out"}, "__out = __inp")
            nstate.add_edge(edge.src, edge.src_conn, assign, "__inp", read)
            nstate.add_edge(assign, "__out", edge.dst, edge.dst_conn, written)
            nstate.remove_edge(edge)

    @staticmethod
    def _order_by_tasklet(
        nstate: SDFGState, connectors: set[str]
    ) -> list[tuple[nodes.Tasklet, nodes.LibraryNode, str, bool]]:
        """Hand the ordering edges of each connector access node that may become a boundary node -- read but not
        written, or written but not read, inside -- to an empty tasklet standing in its place: reconnecting the
        boundary node to the outer path drops it, so the order it carried rests on a node that stays. The tasklet
        takes every edge of the node, data edges as empty ones, so it orders exactly what the node ordered.

        A library node validates its edges (a Reduce has one input) and takes no ordering edge for a data edge: each
        such pair is returned as ``(tasklet, library node, connector, whether the library node reads the carrier)`` for
        ``_order_library_neighbors``."""
        deferred = []
        for node in InlineSDFG._order_carriers(nstate, connectors):
            order = nstate.add_tasklet(f"{node.data}_order", {}, {}, "")
            for edge in list(nstate.in_edges(node)):
                if isinstance(edge.src, nodes.LibraryNode) and not edge.data.is_empty():
                    deferred.append((order, edge.src, edge.src_conn, False))
                else:
                    nstate.add_nedge(edge.src, order, Memlet())
                if edge.data.is_empty():
                    nstate.remove_edge(edge)
            for edge in list(nstate.out_edges(node)):
                if isinstance(edge.dst, nodes.LibraryNode) and not edge.data.is_empty():
                    deferred.append((order, edge.dst, edge.dst_conn, True))
                else:
                    nstate.add_nedge(order, edge.dst, Memlet())
                if edge.data.is_empty():
                    nstate.remove_edge(edge)
            if nstate.degree(node) == 0:
                nstate.remove_node(node)
        return deferred

    @staticmethod
    def _order_library_neighbors(
        state: SDFGState, deferred: list[tuple[nodes.Tasklet, nodes.LibraryNode, str, bool]]
    ) -> None:
        """Order each tasklet ``_order_by_tasklet`` deferred against its library node through the node on that
        connector's data edge, now in ``state``: an access node (the outer one the carrier was reconnected to, or the
        carrier itself) takes the ordering edge; any other node, a scope exit, gets a fresh access node of the edge's
        data between it and the library node (``can_be_applied`` refuses a read from a scope entry), and so does an
        access node already ordered before the tasklet. The library node keeps one edge per connector."""
        for order, lib, conn, reads in deferred:
            if lib not in state._nodes:
                continue  # a fission moved it to another state, whose boundary orders it
            edge = next(state.in_edges_by_connector(lib, conn) if reads else state.out_edges_by_connector(lib, conn))
            end = edge.src if reads else edge.dst
            if not isinstance(end, nodes.AccessNode):
                end = state.add_access(edge.data.data)
                state.remove_edge(edge)
                if reads:
                    state.add_edge(edge.src, edge.src_conn, end, None, dc(edge.data))
                    state.add_edge(end, None, lib, conn, dc(edge.data))
                else:
                    state.add_edge(lib, conn, end, None, dc(edge.data))
                    state.add_edge(end, None, edge.dst, edge.dst_conn, dc(edge.data))
            if reads and nx.has_path(state.nx, end, order):
                # ``end`` already runs before the order (another read of it does): ordering it after the order would
                # close a cycle, so the library node reads a fresh access node of the data after both
                fresh, into = state.add_access(end.data), next(state.in_edges_by_connector(lib, conn))
                state.remove_edge(into)
                state.add_edge(fresh, into.src_conn, lib, conn, dc(into.data))
                state.add_nedge(end, fresh, Memlet())
                state.add_nedge(order, fresh, Memlet())
            elif reads:
                state.add_nedge(order, end, Memlet())
            else:
                state.add_nedge(end, order, Memlet())

    @staticmethod
    def _stage_connector_copies(
        incoming: dict[nodes.Node, MultiConnectorEdge],
        outgoing: dict[nodes.Node, MultiConnectorEdge],
        nstate: SDFGState,
        state: SDFGState,
    ) -> None:
        """In a scope, stage each copy from an input connector straight into an output one between the scope's entry
        and exit, where dissolving both ends would leave it, in the form ``_staged_copy_form`` admitted: an element
        copy as an assignment tasklet between the outer memlets, an identity view through an access node of the
        input's outer container. The copy leaves ``nstate``, so the reconnection below does not see it."""
        for source, top_in in incoming.items():
            for inner in list(nstate.out_edges(source)):
                top_out = outgoing.get(inner.dst)
                if top_out is None:
                    continue
                if all(e.data.subset.num_elements() == 1 for e in (top_in, top_out)):
                    staged = state.add_tasklet("copy", {"__inp"}, {"__out"}, "__out = __inp")
                    state.add_edge(top_in.src, top_in.src_conn, staged, "__inp", dc(top_in.data))
                    state.add_edge(staged, "__out", top_out.dst, top_out.dst_conn, dc(top_out.data))
                else:
                    # The inner memlet is in outer coordinates (``_staged_copy_form``); it names the outer destination.
                    _rename_copy_memlet(inner, nstate, top_out.data.data, data_is_src=False)
                    staged = state.add_access(top_in.data.data)
                    state.add_edge(top_in.src, top_in.src_conn, staged, None, dc(top_in.data))
                    state.add_edge(staged, None, top_out.dst, top_out.dst_conn, dc(inner.data))
                nstate.remove_edge(inner)

    @staticmethod
    def _staged_copy_form(state: SDFGState, nsdfg_node: nodes.NestedSDFG, inp: str, out: str) -> str | None:
        """How a copy from input connector ``inp`` into output connector ``out`` is staged in the scope: ``"element"``
        when both outer memlets are one element (an assignment tasklet between them), ``"identity"`` when the inner
        memlet is in outer coordinates -- both outer memlets start at zero with the rank of the nested container, or
        both connectors are their whole outer containers (No-View) -- else ``None``."""
        ins = [e for e in state.in_edges(nsdfg_node) if e.dst_conn == inp]
        outs = [e for e in state.out_edges(nsdfg_node) if e.src_conn == out]
        if len(ins) != 1 or len(outs) != 1 or ins[0].data.subset is None or outs[0].data.subset is None:
            return None
        outer = (ins[0].data.subset, outs[0].data.subset)
        if all(subset.num_elements() == 1 for subset in outer):
            return "element"
        # The identity form stages the copy through an access node of the input's container with an incoming edge, a
        # write: not where the enclosing nest takes that container as an input connector only.
        parent = state.sdfg.parent_nsdfg_node
        source = ins[0].data.data
        if parent is not None and source in parent.in_connectors and source not in parent.out_connectors:
            return None
        nested = (nsdfg_node.sdfg.arrays[inp], nsdfg_node.sdfg.arrays[out])
        if all(
            isinstance(subset, subsets.Range) and len(subset) == len(desc.shape) and all(b == 0 for b, _, _ in subset)
            for subset, desc in zip(outer, nested)
        ):
            return "identity"
        if all(
            desc.is_equivalent(state.sdfg.arrays[edge.data.data], symbol_mapping=nsdfg_node.symbol_mapping)
            for desc, edge in zip(nested, (ins[0], outs[0]))
        ):
            return "identity"
        return None

    def _modify_access_to_access(
        self,
        input_edges: dict[nodes.Node, MultiConnectorEdge],
        nsdfg: SDFG,
        nstate: SDFGState,
        state: SDFGState,
        orig_data: dict[nodes.AccessNode | MultiConnectorEdge, str],
        inputs: bool = True,
        edges_to_ignore: set[MultiConnectorEdge] = None,
    ) -> set[MultiConnectorEdge]:
        """
        Deals with access->access edges where both sides are non-transient.
        """
        nsdfg_node = nstate.parent.parent_nsdfg_node
        edges_to_ignore = edges_to_ignore or set()
        result = set()
        edges = input_edges
        while edges:
            new_edges = {}
            for node, top_edge in edges.items():
                if inputs:
                    for inner_edge in nstate.out_edges(node):
                        if inner_edge in edges_to_ignore:
                            continue
                        if inner_edge.dst not in orig_data:
                            continue
                        inner_data = orig_data[inner_edge.dst]
                        if isinstance(inner_edge.dst, nodes.AccessNode) and not nsdfg.arrays[inner_data].transient:
                            matching_edge: MultiConnectorEdge = next(
                                state.out_edges_by_connector(nsdfg_node, inner_data)
                            )
                            # Create memlet by renaming the data container
                            _rename_copy_memlet(inner_edge, nstate, top_edge.data.data, data_is_src=True)
                            if len(nstate.out_edges(inner_edge.dst)) > 0:
                                if node.data == inner_edge.dst.data:
                                    new_edges[inner_edge.dst] = top_edge
                                else:
                                    new_edges[inner_edge.dst] = matching_edge
                            result.add(inner_edge)
                else:
                    for inner_edge in nstate.in_edges(node):
                        if inner_edge in edges_to_ignore:
                            continue
                        if inner_edge.src not in orig_data:
                            continue
                        inner_data = orig_data[inner_edge.src]
                        if isinstance(inner_edge.src, nodes.AccessNode) and not nsdfg.arrays[inner_data].transient:
                            matching_edge: MultiConnectorEdge = next(
                                state.out_edges_by_connector(nsdfg_node, inner_data)
                            )
                            # Create memlet by renaming the data container
                            _rename_copy_memlet(inner_edge, nstate, top_edge.data.data, data_is_src=False)
                            if len(nstate.out_edges(inner_edge.src)) > 0:
                                if node.data == inner_edge.src.data:
                                    new_edges[inner_edge.src] = top_edge
                                else:
                                    new_edges[inner_edge.src] = matching_edge
                            result.add(inner_edge)

            edges = new_edges

        return result

    def _modify_memlet_path(
        self,
        new_edges: dict[nodes.Node, MultiConnectorEdge],
        nstate: SDFGState,
        state: SDFGState,
        inner_to_outer: dict[nodes.Node, MultiConnectorEdge],
        inputs: bool,
        edges_to_ignore: set[MultiConnectorEdge],
    ) -> set[MultiConnectorEdge]:
        """Modifies memlet paths in an inlined SDFG. Returns set of modified
        edges.
        """
        result = set()
        for node, top_edge in new_edges.items():
            inner_edges = nstate.out_edges(node) if inputs else nstate.in_edges(node)
            for inner_edge in inner_edges:
                new_memlet = inner_edge.data
                # Only rename the connector's own container
                if inner_edge not in edges_to_ignore and new_memlet.data == node.data:
                    new_memlet.data = top_edge.data.data
                if inputs:
                    if inner_edge.dst in inner_to_outer:
                        dst = inner_to_outer[inner_edge.dst]
                    else:
                        dst = inner_edge.dst

                    new_edge = state.add_edge(top_edge.src, top_edge.src_conn, dst, inner_edge.dst_conn, new_memlet)
                    mtree = state.memlet_tree(new_edge)
                else:
                    if inner_edge.src in inner_to_outer:
                        # don't add edges twice
                        continue

                    new_edge = state.add_edge(
                        inner_edge.src, inner_edge.src_conn, top_edge.dst, top_edge.dst_conn, new_memlet
                    )
                    mtree = state.memlet_tree(new_edge)

                # Modify all memlets going forward/backward
                def traverse(mtree_node, inner_name=node.data, outer_name=top_edge.data.data):
                    result.add(mtree_node.edge)
                    if mtree_node.edge.data.data == inner_name:
                        mtree_node.edge.data.data = outer_name
                    for child in mtree_node.children:
                        traverse(child)

                result.add(new_edge)
                for child in mtree.children:
                    traverse(child)

        return result

    def _modify_reshape_data(
        self,
        reshapes: set[str],
        repldict: dict[str, str],
        new_edges: dict[str, MultiConnectorEdge],
        nstate: SDFGState,
        state: SDFGState,
        inputs: bool,
    ):
        anodes = nstate.source_nodes() if inputs else nstate.sink_nodes()
        reshp = {repldict[r]: r for r in reshapes}
        for node in anodes:
            if not isinstance(node, nodes.AccessNode):
                continue
            if node.data not in reshp:
                continue
            edge = new_edges[reshp[node.data]]
            if inputs:
                state.add_edge(edge.src, edge.src_conn, node, "views", edge.data)
            else:
                state.add_edge(node, "views", edge.dst, edge.dst_conn, edge.data)


def _rename_copy_memlet(edge: MultiConnectorEdge, state: SDFGState, new_data: str, data_is_src: bool) -> None:
    """
    Renames the container an access-to-access memlet addresses, keeping both ends of the copy.

    The memlet may name either end. Rewriting only the name would leave whichever subset happens to
    be ``subset`` attached to the other end's descriptor, so the two sides are read off the edge
    first and put back on the side they belong to.

    :param edge: The edge whose memlet should be renamed.
    :param state: The state the edge lives in.
    :param new_data: The name the memlet should address.
    :param data_is_src: True if ``new_data`` names the source of the copy, False for the destination.
    :note: This function operates in-place on the edge's memlet.
    """
    memlet = edge.data
    src_subset = memlet.get_src_subset(edge, state)
    dst_subset = memlet.get_dst_subset(edge, state)
    memlet.data = new_data
    if src_subset is None or dst_subset is None:
        return
    memlet._is_data_src = data_is_src
    if data_is_src:
        memlet.subset, memlet.other_subset = src_subset, dst_subset
    else:
        memlet.subset, memlet.other_subset = dst_subset, src_subset


@make_properties
@transformation.explicit_cf_compatible
class InlineTransients(transformation.SingleStateTransformation):
    """
    Inlines all transient arrays that are not used anywhere else into a nested SDFG.
    """

    nsdfg = transformation.PatternNode(nodes.NestedSDFG)

    @staticmethod
    def annotates_memlets():
        return True

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.nsdfg)]

    @staticmethod
    def _candidates(sdfg: SDFG, graph: SDFGState, nsdfg: nodes.NestedSDFG) -> dict[str, str]:
        candidates = {}
        for e in graph.all_edges(nsdfg):
            if e.data.is_empty():
                continue
            conn = e.src_conn if e.src is nsdfg else e.dst_conn
            desc = sdfg.arrays[e.data.data]
            # Needs to be transient
            if not desc.transient:
                continue
            # Needs to be allocated in "Automatic" or "Persistent" lifetime
            if not (desc.lifetime.is_automatic or desc.lifetime.outlives_call):
                continue
            # If same transient is connected with multiple connectors, bail
            # for now
            if e.data.data in candidates and candidates[e.data.data] != conn:
                del candidates[e.data.data]
                continue
            # (for now) needs to use entire data descriptor (skipped due to
            # above check for multiple connectors)
            # if desc.shape != e.data.subset.size():
            #     continue
            candidates[e.data.data] = conn

        if not candidates:
            return candidates

        # Check for uses in other states
        for state in sdfg.states():
            if state is graph:
                continue
            for node in state.data_nodes():
                if node.data in candidates:
                    del candidates[node.data]

        if not candidates:
            return candidates

        # Check for uses in state
        access_nodes = set()
        for e in graph.in_edges(nsdfg):
            src = graph.memlet_path(e)[0].src
            if isinstance(src, nodes.AccessNode) and graph.in_degree(src) == 0:
                access_nodes.add(src)
        for e in graph.out_edges(nsdfg):
            dst = graph.memlet_path(e)[-1].dst
            if isinstance(dst, nodes.AccessNode) and graph.out_degree(dst) == 0:
                access_nodes.add(dst)
        for node in graph.data_nodes():
            if node.data in candidates and node not in access_nodes:
                del candidates[node.data]

        return candidates

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False):
        nsdfg = self.nsdfg

        candidates = InlineTransients._candidates(sdfg, graph, nsdfg)
        return len(candidates) > 0

    def apply(self, state: SDFGState, sdfg: SDFG):
        nsdfg_node: nodes.NestedSDFG = self.nsdfg
        nsdfg: SDFG = nsdfg_node.sdfg
        toremove = InlineTransients._candidates(sdfg, state, nsdfg_node)

        for dname, cname in toremove.items():
            # Make nested SDFG data descriptors transient
            nsdfg.arrays[cname].transient = True

            # Remove connectors from node
            nsdfg_node.remove_in_connector(cname)
            nsdfg_node.remove_out_connector(cname)

            # Remove data descriptor from outer SDFG
            sdfg.remove_data(dname, validate=False)

        # Remove edges from outer SDFG
        for e in state.in_edges(nsdfg_node):
            if e.data.data not in toremove:
                continue
            tree = state.memlet_tree(e)
            for te in tree:
                state.remove_edge_and_connectors(te)
            # Remove newly isolated node
            state.remove_node(tree.root().edge.src)

        for e in state.out_edges(nsdfg_node):
            if e.data.data not in toremove:
                continue
            tree = state.memlet_tree(e)
            for te in tree:
                state.remove_edge_and_connectors(te)
            # Remove newly isolated node
            state.remove_node(tree.root().edge.dst)


@make_properties
@transformation.explicit_cf_compatible
class RefineNestedAccess(transformation.SingleStateTransformation):
    """
    THIS TRANSFORMATION IS DEPRECATED AND WILL BE REMOVED IN A FUTURE VERSION.

    Reduces memlet shape when a memlet is connected to a nested SDFG, but not
    using all of the contents. Makes the outer memlet smaller in shape and
    ensures that the offsets in the nested SDFG start with zero.
    This helps with subsequent transformations on the outer SDFGs.

    For example, in the following program::

        @dace.program
        def func_a(y):
            return y[1:5] + 1

        @dace.program
        def main(x: dace.float32[N]):
            return func_a(x)

    The memlet pointing to ``func_a`` will contain all of ``x`` (``x[0:N]``),
    and it is offset to ``y[1:5]`` in the function, with ``y``'s size being
    ``N``. After the transformation, the memlet connected to the nested SDFG of
    ``func_a`` would contain ``x[1:5]`` directly and the internal ``y`` array
    would have a size of 4, accessed as ``y[0:4]``.
    """

    nsdfg = transformation.PatternNode(nodes.NestedSDFG)

    @staticmethod
    def annotates_memlets():
        return True

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.nsdfg)]

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False):
        return False

    def apply(self, state: SDFGState, sdfg: SDFG):
        raise NotImplementedError(
            "The RefineNestedAccess transformation is no longer valid for Nested SDFG representations from DaCe 2.0 "
            "onwards and will be removed in a future version."
        )


@make_properties
@transformation.explicit_cf_compatible
class NestSDFG(transformation.MultiStateTransformation):
    """Implements SDFG Nesting, taking an SDFG as an input and creating a
    nested SDFG node from it."""

    promote_global_trans = Property(
        dtype=bool, default=False, category="Memory", desc="Promotes transients to be allocated once"
    )

    @staticmethod
    def annotates_memlets():
        return True

    @classmethod
    def expressions(cls):
        # Matches anything
        return [nx.DiGraph()]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        return True

    def apply(self, _, sdfg: SDFG) -> nodes.NestedSDFG:
        outer_sdfg = sdfg
        nested_sdfg = dc(sdfg)

        outer_sdfg.arrays.clear()
        outer_sdfg.remove_nodes_from(outer_sdfg.nodes())

        inputs = {}
        outputs = {}
        transients = {}

        for state in nested_sdfg.states():
            #  Input and output nodes are added as input and output nodes of the nested SDFG
            for node in state.nodes():
                if isinstance(node, nodes.AccessNode) and not node.desc(nested_sdfg).transient:
                    if state.out_degree(node) > 0:  # input node
                        arrname = node.data
                        arrname_nested = f"__{arrname}_in"
                        if arrname not in inputs:
                            arrobj = nested_sdfg.arrays[arrname]
                            outer_sdfg.arrays[arrname] = dc(arrobj)
                            nested_sdfg.arrays[arrname_nested] = dc(arrobj)
                            inputs[arrname] = arrname_nested
                        node_data_name = arrname_nested
                    if state.in_degree(node) > 0:  # output node
                        arrname = node.data
                        arrname_nested = f"__{arrname}_out"
                        if arrname not in outputs:
                            arrobj = nested_sdfg.arrays[arrname]
                            if arrname not in inputs:
                                outer_sdfg.arrays[arrname] = dc(arrobj)
                            nested_sdfg.arrays[arrname_nested] = dc(arrobj)
                            outputs[arrname] = arrname_nested
                        node_data_name = arrname_nested
                    node.data = node_data_name

            if self.promote_global_trans:
                scope_dict = state.scope_dict()
                facts = nested_sdfg.facts()

                def nonpositive(size, facts=facts) -> bool:
                    relation = symbolic.predicate_relation(symbolic.Predicate.NONPOSITIVE, size)
                    return symbolic.ask(relation, facts) is symbolic.Truth.TRUE

                for node in state.nodes():
                    if (
                        isinstance(node, nodes.AccessNode)
                        and node.desc(nested_sdfg).transient
                        and not isinstance(node.desc(nested_sdfg), data.View)
                    ):
                        nodedesc = node.desc(nested_sdfg)

                        # If this transient has a symbolic shape, and if any symbol is in in the "ranges"
                        # of the state then substitute it with its max value (if it can be inferred).
                        # This is useful for the cases where the transient comes from a slice operation
                        # (e.g. array[:i] or array[i:]), and we are on devices that do not
                        # support dynamic memory allocation.

                        propagation.propagate_states(nested_sdfg)
                        overapprox_shape = []
                        if not isinstance(nodedesc, data.Scalar) and state.ranges:
                            for sz in nodedesc.shape:
                                newsz = sz

                                if symbolic.issymbolic(sz):
                                    for s in newsz.free_symbols:
                                        replacement_limit_value = None
                                        to_solve_limit_value = copy.deepcopy(s)
                                        replacement_initial_value = None

                                        to_solve_initial_value = copy.deepcopy(s)

                                        # We should detect the maximal size, therefore we consider the
                                        # state ranges, by looking both at the initial and the final value

                                        # Range Limit value
                                        while str(to_solve_limit_value) in state.ranges.keys():
                                            replacement_limit_value = state.ranges[str(to_solve_limit_value)][0][1] + 1

                                            to_solve_limit_value = replacement_limit_value

                                        # Range Initial value
                                        while str(to_solve_initial_value) in state.ranges.keys():
                                            replacement_initial_value = state.ranges[str(to_solve_initial_value)][0][0]
                                            to_solve_initial_value = replacement_initial_value

                                        if (
                                            replacement_initial_value is not None
                                            and replacement_limit_value is not None
                                        ):
                                            # We compute the shape by considering both the range initial and limit value

                                            # Note: here we are lenient. We can't evaluate the maximum of the two,
                                            # since we don't know the value of symbols, therefore we only take the one
                                            # that is positive

                                            newsz_limit = newsz.subs({s: replacement_limit_value})
                                            newsz_initial = newsz.subs({s: replacement_initial_value})

                                            if nonpositive(newsz_limit):
                                                if nonpositive(newsz_initial):
                                                    raise ValueError(
                                                        f"Can not over-approximate shape for transient{node.data}"
                                                    )
                                                newsz = newsz_initial
                                            else:
                                                newsz = newsz_limit
                                overapprox_shape.append(newsz)
                            nodedesc.shape = overapprox_shape
                            nodedesc.total_size = reduce(operator.mul, nodedesc.shape, 1)

                        arrname = node.data
                        if not scope_dict[node]:
                            arrname_nested = f"__{arrname}_out"
                            node.data = arrname_nested
                            if arrname not in transients:
                                arrobj = nested_sdfg.arrays[arrname]
                                outer_sdfg.arrays[arrname] = dc(arrobj)
                                nested_sdfg.arrays[arrname_nested] = arrobj
                                transients[arrname] = arrname_nested
                            if state.out_degree(node) > 0:
                                inputs[arrname] = arrname_nested
                            if state.in_degree(node) > 0:
                                outputs[arrname] = arrname_nested

        # Catch data containers that we didn't find on any access nodes, and add
        # them as inputs. This can happen when a scalar input is used on an
        # interstate edge, and thus doesn't appear in the dataflow.
        nested_data = set(itertools.chain(inputs.values(), outputs.values(), transients.values()))
        for arrname, desc in list(nested_sdfg.arrays.items()):
            if not desc.transient and arrname not in nested_data:
                arrname_nested = f"__{arrname}_in"
                outer_sdfg.arrays[arrname] = dc(desc)
                nested_sdfg.arrays[arrname_nested] = desc
                inputs[arrname] = arrname_nested

        # Purge the old descriptors
        for name in set(itertools.chain(inputs, outputs, transients)):
            nested_sdfg.remove_data(name, validate=False)

        for newarrname in transients.values():
            nested_sdfg.arrays[newarrname].transient = False

        # Update memlets
        for state in nested_sdfg.states():
            for _, edge in enumerate(state.edges()):
                _, _, _, _, mem = edge
                src = state.memlet_path(edge)[0].src
                dst = state.memlet_path(edge)[-1].dst
                if isinstance(src, nodes.AccessNode):
                    if mem.data in inputs.keys() and src.data == inputs[mem.data]:
                        mem.data = inputs[mem.data]
                    elif mem.data in outputs.keys() and (
                        src.data == outputs[mem.data]
                        or (isinstance(dst, nodes.AccessNode) and dst.data == outputs[mem.data])
                    ):
                        mem.data = outputs[mem.data]
                elif isinstance(dst, nodes.AccessNode) and mem.data in outputs.keys() and dst.data == outputs[mem.data]:
                    mem.data = outputs[mem.data]
        outer_state = outer_sdfg.add_state(outer_sdfg.label)

        # Clean up any remaining mentions of input/output nodes in the nested SDFG
        for before, after in inputs.items():
            nested_sdfg.replace(before, after)

        for before, after in outputs.items():
            nested_sdfg.replace(before, after)

        # Remove from the parent SDFG the symbols that are defined in the nested one
        defined_syms = set()

        defined_syms.update(nested_sdfg.arrays.keys())

        for e in nested_sdfg.edges():
            defined_syms |= set(e.data.new_symbols(sdfg, {}).keys())
        for blk in nested_sdfg.all_control_flow_blocks():
            if isinstance(blk, LoopRegion):
                defined_syms |= set(blk.new_symbols({}).keys())

        defined_syms |= set(nested_sdfg.constants.keys())

        for s in defined_syms:
            type = outer_sdfg.symbols.get(s)
            if type is not None:
                outer_sdfg.remove_symbol(s)
                # update or add the symbol in the nested sdfg
                if s in nested_sdfg.symbols:
                    nested_sdfg.set_symbol_type(s, type)
                else:
                    nested_sdfg.add_symbol(s, type)

        # Add the nested SDFG to the parent state and connect it
        nested_node = outer_state.add_nested_sdfg(
            nested_sdfg, OrderedSet(inputs.values()), OrderedSet(outputs.values())
        )

        for key, val in inputs.items():
            arrnode = outer_state.add_read(key)
            outer_state.add_edge(
                arrnode, None, nested_node, val, memlet.Memlet.from_array(key, arrnode.desc(outer_sdfg))
            )
        for key, val in outputs.items():
            arrnode = outer_state.add_write(key)
            outer_state.add_edge(
                nested_node, val, arrnode, None, memlet.Memlet.from_array(key, arrnode.desc(outer_sdfg))
            )

        dealias.integrate_nested_sdfg(nested_sdfg)
        return nested_node
