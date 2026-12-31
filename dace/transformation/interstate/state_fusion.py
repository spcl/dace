# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""State fusion transformation"""

import itertools
import warnings
from collections.abc import Collection

from dace import data as dt
from dace import dtypes, sdfg, subsets, symbolic
from dace import graphlib as nx
from dace.config import Config
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import Edge
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, SDFGState, SymbolResolver, is_written
from dace.symbolic import Truth
from dace.transformation import transformation


# Helper class for finding connected component correspondences
class CCDesc:
    def __init__(
        self,
        first_input_nodes: Collection[nodes.AccessNode],
        first_output_nodes: Collection[nodes.AccessNode],
        second_input_nodes: Collection[nodes.AccessNode],
        second_output_nodes: Collection[nodes.AccessNode],
    ) -> None:
        self.first_inputs = {n.data for n in first_input_nodes}
        self.first_input_nodes = first_input_nodes
        self.first_outputs = {n.data for n in first_output_nodes}
        self.first_output_nodes = first_output_nodes
        self.second_inputs = {n.data for n in second_input_nodes}
        self.second_input_nodes = second_input_nodes
        self.second_outputs = {n.data for n in second_output_nodes}
        self.second_output_nodes = second_output_nodes


def top_level_nodes(state: SDFGState):
    return state.scope_children()[None]


def read_only_data_nodes(state: SDFGState) -> set[nodes.AccessNode]:
    """Top-level access nodes nothing writes; an empty in-edge only orders, it carries no write."""
    return {
        node
        for node in state.scope_children()[None]
        if isinstance(node, nodes.AccessNode) and all(e.data.is_empty() for e in state.in_edges(node))
    }


# Exceptions pattern matching can legitimately hit on a subgraph an earlier transformation left in
# an unexpected shape. Everything reproducible is refused structurally by ``is_fusible_state_shape``;
# this tuple is the net for what is not, and it deliberately excludes ``BaseException``.
MATCH_ERRORS = (
    nx.NetworkXUnfeasible,
    nx.NodeNotFound,
    StopIteration,
    KeyError,
    ValueError,
    RuntimeError,
    AttributeError,
    AssertionError,
)


def is_start_block(graph, block) -> bool:
    """``graph.start_block is block``, without the getter's raise on an ambiguous region.

    ``_start_block`` holds a node ID here, not the block itself, so it is resolved through
    ``node()`` -- comparing the raw attribute would be ``False`` for every block and the start
    block would silently never be re-pinned. The bounds check covers a stale ID left behind by a
    removal, which shifts every later node's ID.
    """
    sources = graph.source_nodes()
    if len(sources) == 1:
        return sources[0] is block
    if graph._start_block is None or not 0 <= graph._start_block < graph.number_of_nodes():
        return False
    return graph.node(graph._start_block) is block


def keep_start_block(graph, block) -> None:
    """Make ``block`` the region entry after a fusion removed the previous one. Skip pinning
    if ``block`` is already the sole (implicit) source -- an explicit pin there is a no-op
    that later trips up index-set splitting, so clear the stale pin instead.
    """
    sources = graph.source_nodes()
    if len(sources) == 1 and sources[0] is block:
        graph._start_block = None
        graph._cached_start_block = None
        return
    graph.start_block = graph.node_id(block)


def endpoint_subset(edge, state: SDFGState, source: bool) -> subsets.Subset | None:
    """The subset ``edge`` accesses at its source (or destination) node. A copy whose memlet names only the other
    container leaves this side's ``other_subset`` unset, which means the same shape based at index zero; that is
    the subset returned, never the other container's. ``None`` when the edge carries no subset at all.
    """
    subset = edge.data.get_src_subset(edge, state) if source else edge.data.get_dst_subset(edge, state)
    if subset is None and edge.data.subset is not None and edge.data.data is not None:
        subset = subsets.Range([(0, size - 1, 1) for size in edge.data.subset.size()])
    return subset


def scope_edge_is_walkable(state: SDFGState, sdfg, e) -> bool:
    """Whether ``memlet_path`` can trace ``e``'s scope chain instead of raising.

    ``memlet_path`` follows ``OUT_x``/``IN_x`` connector pairs and raises ``ValueError`` /
    ``AssertionError`` / ``StopIteration`` on every other shape. Holding the rule edge-locally on
    every edge of a state makes every memlet path in that state walkable.
    """
    src_is_scope = isinstance(e.src, (nodes.EntryNode, nodes.ExitNode))
    dst_is_scope = isinstance(e.dst, (nodes.EntryNode, nodes.ExitNode))
    if not src_is_scope and not dst_is_scope:
        return True
    # Ordering (empty) edge: ``memlet_path`` hands it back untouched.
    if e.src_conn is None and e.dst_conn is None and (e.data is None or e.data.is_empty()):
        return True
    # Explicit GPU stream out-connector: also handed back untouched. The descriptor lookup is
    # behind the MapExit test, which refuses almost every edge without touching ``sdfg.arrays``.
    if isinstance(e.src, nodes.MapExit) and e.src.map.schedule == dtypes.ScheduleType.GPU_Device:
        dst_desc = sdfg.arrays.get(e.dst.data) if isinstance(e.dst, nodes.AccessNode) else None
        if dst_desc is not None and dst_desc.dtype == dtypes.gpuStream_t:
            return True
    if src_is_scope:
        if e.src_conn is None or not e.src_conn.startswith("OUT_"):
            return False
        inconn = "IN_" + e.src_conn[4:]
        if not any(ie.dst_conn == inconn for ie in state.in_edges(e.src)):
            return False
    if dst_is_scope:
        if e.dst_conn is None:
            return False
        # A connector that is not ``IN_*`` is a map parameter; the walk stops there.
        if e.dst_conn.startswith("IN_"):
            outconn = "OUT_" + e.dst_conn[3:]
            if not any(oe.src_conn == outconn for oe in state.out_edges(e.dst)):
                return False
    return True


def is_fusible_state_shape(state: SDFGState, sdfg) -> bool:
    """Structural preconditions that both the matcher and ``apply`` rely on.

    Refuses the shapes fusion cannot reason about instead of raising out of them: a cyclic state
    (``topological_sort`` / ``scope_dict`` raise on it), a dangling or unreachable scope
    (``scope_children`` raises), a memlet naming a descriptor that no longer exists
    (``Memlet.try_initialize`` raises ``KeyError``), and a scope edge ``memlet_path`` cannot walk.
    ``apply`` rebuilds every one of those, so this must run on the permissive path as well --
    permissive relaxes the race checks, not whether the graph is a graph.
    """
    if not nx.is_directed_acyclic_graph(state._nx):
        return False
    try:
        state.scope_children()
    except (ValueError, RuntimeError):
        return False  # ``scope_children`` is itself the scope validator (cycles, dangling scopes).
    arrays = sdfg.arrays  # Hoisted: property lookup, was re-read per edge.
    scope_types = (nodes.EntryNode, nodes.ExitNode)
    for e in state.edges():
        if e.data is not None and e.data.data is not None and e.data.data not in arrays:
            return False
        # ``scope_edge_is_walkable`` waves through any edge with no scope endpoint; asking here
        # keeps the call off the (large) majority of edges. Same verdict, one test instead of a call.
        if isinstance(e.src, scope_types) or isinstance(e.dst, scope_types):
            if not scope_edge_is_walkable(state, sdfg, e):
                return False
    return True


def order_through_a_reference(first_state: SDFGState, second_state: SDFGState, sdfg) -> bool:
    """Whether only the order of the states orders a write of a data container and an access of it through a reference:
    the two have different names, so fusion would leave them unordered."""

    def used(state: SDFGState, node: nodes.AccessNode) -> bool:
        return any(e.dst_conn != "set" and not e.data.is_empty() for e in state.all_edges(node))

    def references(state: SDFGState) -> list[nodes.AccessNode]:
        return [n for n in state.data_nodes() if isinstance(n.desc(sdfg), dt.Reference) and used(state, n)]

    for state, other in ((first_state, second_state), (second_state, first_state)):
        found = references(state)
        if not found:
            continue
        aliased = sdutil.referenced_containers(sdfg)
        names = {n.data for n in found}
        touched = [n for n in other.data_nodes() if n.data in aliased and used(other, n)]
        touched += [n for n in references(other) if n.data not in names]
        if touched and (any(is_written(state, n) for n in found) or any(is_written(other, n) for n in touched)):
            return True
    return False


def assignments_move_before(block: ControlFlowBlock, edge: Edge, in_edges: list[Edge]) -> bool:
    """Whether the assignments of ``edge``, out of ``block``, mean the same on the edges into ``block``."""
    # Reading free symbols parses the assignment RHS and the states' code. An edge (or a
    # state) that does not parse must never be absorbed into a predecessor edge.
    try:
        # Fail if symbol is set before the state to fuse
        new_assignments = set(edge.data.assignments.keys())
        if any((new_assignments & set(e.data.assignments.keys())) for e in in_edges):
            return False
        # Fail if symbols assigned on the first edge are free symbols on the
        # second edge
        freesyms = edge.data.free_symbols
        symbols_used = set(freesyms)
        for e in in_edges:
            if e.data.assignments.keys() & symbols_used:
                return False
            # Also fail in the inverse; symbols assigned on the second edge are free symbols on the first edge
            if new_assignments & set(e.data.free_symbols):
                return False
        # Fail if assignments have free symbols that are updated in the
        # first state
        if freesyms and any(
            n.data in freesyms for n in block.nodes() if isinstance(n, nodes.AccessNode) and is_written(block, n)
        ):
            return False
        # Fail if symbol is used in the dataflow of that state. Last of the four: the
        # other three are independent ANDed refusals and far cheaper, and
        # ``SDFGState.free_symbols`` re-parses every tasklet's code (measured the most
        # expensive single call in this block).
        return not new_assignments & block.free_symbols
    except (SyntaxError, ValueError, TypeError):
        return False


class StateFusion(transformation.MultiStateTransformation):
    """Implements the state-fusion transformation.

    State-fusion takes two states that are connected through a single edge,
    and fuses them into one state. If permissive, also applies if potential memory
    access hazards are created.
    """

    first_state = transformation.PatternNode(sdfg.SDFGState)
    second_state = transformation.PatternNode(sdfg.SDFGState)

    #: The collection a connected component's nodes are kept in.
    node_collection: type = set

    @staticmethod
    def annotates_memlets():
        return False

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.first_state, cls.second_state)]

    @classmethod
    def find_fused_components(cls, first_cc_input, first_cc_output, second_cc_input, second_cc_output) -> list[CCDesc]:
        # Make a bipartite graph out of the first and second components
        g = nx.DiGraph()
        g.add_nodes_from((0, i) for i in range(len(first_cc_output)))
        g.add_nodes_from((1, i) for i in range(len(second_cc_output)))
        # Find matching nodes in second state
        for i, cc1 in enumerate(first_cc_output):
            outnames1 = {n.data for n in cc1}
            for j, cc2 in enumerate(second_cc_input):
                inpnames2 = {n.data for n in cc2}
                if len(outnames1 & inpnames2) > 0:
                    g.add_edge((0, i), (1, j))

        # Construct result out of connected components of the bipartite graph. Both the
        #  components and their contents are sorted: they are `set`s of `(graph, index)`
        #  tuples, so their natural iteration order is not reproducible, and it decides the
        #  order in which the happens-before edges of ``StateFusionExtended`` are recorded.
        result = []
        for cc in sorted(sorted(cc) for cc in nx.weakly_connected_components(g)):
            first = [cind for gind, cind in cc if gind == 0]
            second = [cind for gind, cind in cc if gind == 1]
            groups = (
                (first_cc_input[cind] for cind in first),
                (first_cc_output[cind] for cind in first),
                (second_cc_input[cind] for cind in second),
                (second_cc_output[cind] for cind in second),
            )
            result.append(CCDesc(*(cls.node_collection(itertools.chain.from_iterable(g)) for g in groups)))

        return result

    @staticmethod
    def memlets_intersect(
        graph_a: SDFGState,
        group_a: list[nodes.AccessNode],
        inputs_a: bool,
        graph_b: SDFGState,
        group_b: list[nodes.AccessNode],
        inputs_b: bool,
        facts: symbolic.Facts | None = None,
    ) -> bool:
        """
        Performs an all-pairs check for subset intersection on two
        groups of nodes. If group intersects or result is indeterminate,
        returns True as a precaution.

        :param graph_a: The graph in which the first set of nodes reside.
        :param group_a: The first set of nodes to check.
        :param inputs_a: If True, checks inputs of the first group.
        :param graph_b: The graph in which the second set of nodes reside.
        :param group_b: The second set of nodes to check.
        :param inputs_b: If True, checks inputs of the second group.
        :param facts: The facts in ``graph_a``; ``None`` derives them.
        :return: True if subsets intersect or result is indeterminate.
        """
        # Set traversal functions: the subset an edge accesses on the side of the group's node, never the other
        #  container's (see ``endpoint_subset``).
        src_subset = lambda e, graph: endpoint_subset(e, graph, source=True)
        dst_subset = lambda e, graph: endpoint_subset(e, graph, source=False)
        if inputs_a:
            edges_a = [e for n in group_a for e in graph_a.out_edges(n)]
            subset_a = src_subset
        else:
            edges_a = [e for n in group_a for e in graph_a.in_edges(n)]
            subset_a = dst_subset
        if inputs_b:
            edges_b = [e for n in group_b for e in graph_b.out_edges(n)]
            subset_b = src_subset
        else:
            edges_b = [e for n in group_b for e in graph_b.in_edges(n)]
            subset_b = dst_subset

        # Simple all-pairs check. The states are consecutive, so what holds in the first holds in the second.
        facts = SymbolResolver().facts_at(graph_a) if facts is None else facts
        # An empty Memlet only orders, it accesses no data
        edges_a = [e for e in edges_a if not e.data.is_empty()]
        edges_b = [e for e in edges_b if not e.data.is_empty()]
        for ea in edges_a:
            for eb in edges_b:
                sa, sb = subset_a(ea, graph_a), subset_b(eb, graph_b)
                if sa is None or sb is None:
                    return True
                # A SubsetUnion is a legal ``Memlet.subset`` (properties.py) whose overlap with a Range is not
                # decided here; indeterminate is the conservative answer, and this function returns True on it.
                if isinstance(sa, subsets.SubsetUnion) or isinstance(sb, subsets.SubsetUnion):
                    return True
                if subsets.intersects(sa, sb, facts) is not Truth.FALSE:
                    return True
        return False

    @classmethod
    def merge_instance(
        cls,
        instances: list[nodes.AccessNode],
        first_state: SDFGState,
        second_state: SDFGState,
        read: nodes.AccessNode,
        facts: symbolic.Facts | None = None,
    ) -> nodes.AccessNode:
        """The node of ``instances`` (topologically last first) a second-state ``read`` merges with: the first that
        intersects it, else the last. Fusion proves its order through this node, so the check and ``apply`` share it."""
        if len(instances) > 1:
            for cand in instances:
                if cls.memlets_intersect(first_state, [cand], False, second_state, [read], True, facts):
                    return cand
        return instances[0]

    def has_path(
        self,
        first_state: SDFGState,
        second_state: SDFGState,
        match_nodes: dict[nodes.AccessNode, nodes.AccessNode],
        node_a: nodes.Node,
        node_b: nodes.Node,
    ) -> bool:
        """Check for paths between the two states if they are fused."""
        for match_a, match_b in match_nodes.items():
            if nx.has_path(first_state._nx, node_a, match_a) and nx.has_path(second_state._nx, match_b, node_b):
                return True
        return False

    def _check_all_paths(
        self,
        first_state: SDFGState,
        second_state: SDFGState,
        match_nodes: dict[nodes.AccessNode, nodes.AccessNode],
        nodes_first: list[nodes.AccessNode],
        nodes_second: list[nodes.AccessNode],
        first_read: bool,
        second_read: bool,
    ) -> bool:
        # Every first-state node must be ordered before EVERY second-state node. Declaring the
        # whole check safe as soon as ONE (node_a, node_b) pair is ordered exempts the pairs
        # that are not -- the same any/all confusion as in ``_check_paths`` below, and here the
        # exemption skips the subset check entirely. Collect the nodes whose ordering is not
        # established and hand only those to the subset check, so a node that really is ordered
        # still keeps its fusion.
        #
        # Cost: the ``all`` short-circuits on the first unreachable pair, so an unordered node
        # is as cheap as before; only a genuinely ordered node pays for the full sweep. The
        # lists here are the AccessNodes of ONE array in ONE state, so they are small -- unlike
        # ``_check_paths``, where ``StateFusionExtended`` measured a per-triple sweep at 14.8s
        # against 0.1ms and deliberately kept the weaker predicate.
        def ordered(node_a: nodes.AccessNode) -> bool:
            succ_a = first_state.successors(node_a)
            return all(
                all(self.has_path(first_state, second_state, match_nodes, sa, node_b) for sa in succ_a)
                for node_b in nodes_second
            )

        unordered = [node_a for node_a in nodes_first if not ordered(node_a)]
        # Path not found, check memlets
        if unordered and StateFusion.memlets_intersect(
            first_state, unordered, first_read, second_state, nodes_second, second_read
        ):
            return False
        return True

    def _check_paths(
        self,
        first_state: SDFGState,
        second_state: SDFGState,
        match_nodes: dict[nodes.AccessNode, nodes.AccessNode],
        nodes_first: list[nodes.AccessNode],
        nodes_second: list[nodes.AccessNode],
        second_input: set[nodes.AccessNode],
        first_read: bool,
        second_read: bool,
    ) -> bool:
        # A node of ``nodes_first`` is ordered before the second state when it reaches a match
        # node -- the merge point fusion creates -- whose second-state counterpart reaches all
        # of ``nodes_second``. Ordering has to hold for EVERY node of ``nodes_first``: each one
        # is a separate access to the candidate array, and each needs its own path.
        #
        # The suppression used to be a single ANY flag (``path_found``) shared by the whole
        # list, so one ordered node silently exempted its unordered siblings from the subset
        # check below. That is the "empty (happens-before) memlet read as dataflow" hazard:
        # ``nx.has_path`` walks the raw state graph, so an ordering edge left behind by an
        # earlier ``StateFusionExtended`` fusion was enough to declare one write ordered and
        # thereby wave through a second, completely unordered write to the same element --
        # a silent miscompile on a graph that still validates. Track which nodes are ordered
        # instead, and hand only the rest to the subset check so precision is kept where the
        # ordering genuinely holds. ``StateFusionExtended._check_paths`` already carries the
        # equivalent rule ("using ``any`` on the first side is unsound for >= 2 writers"); this
        # is the same rule, missing here.
        fail = False
        ordered_nodes: set[nodes.AccessNode] = set()
        for match in match_nodes:
            for node in nodes_first:
                path_to = nx.has_path(first_state._nx, node, match)
                if not path_to:
                    continue
                node2 = next(n for n in second_input if n.data == match.data)
                if not all(nx.has_path(second_state._nx, node2, n) for n in nodes_second):
                    fail = True
                    break
                ordered_nodes.add(node)
            # We keep looking for a potential match with a path that fail to find
            # a path to the second state to make sure we test memlet_intersections
            # independent of the order of the access nodes in the lists
            if fail:
                break

        # A reached merge point that does not lead to the second-state nodes taints the whole
        # list (an ordering that looked established is not), so fall back to checking all of
        # ``nodes_first`` as before. Otherwise only the nodes without a path need checking.
        unordered = list(nodes_first) if fail else [node for node in nodes_first if node not in ordered_nodes]

        # Check for intersection (if None, fusion is ok)
        if unordered:
            if StateFusion.memlets_intersect(
                first_state, unordered, first_read, second_state, nodes_second, second_read
            ):
                return False
        return True

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        try:
            return self.check_fusible(graph, sdfg, permissive)
        except MATCH_ERRORS as e:
            # Every reproducible shape is refused structurally in ``check_fusible``; a match that
            # still trips a library invariant is an upstream defect. Refuse it, but say so, so a
            # swallowed defect stays visible instead of silently disabling fusion.
            warnings.warn(f"{type(self).__name__}: refusing match, unexpected subgraph: {e!r}")
            return False

    def assignments_need_no_predecessor(self, graph, first_state: SDFGState) -> bool:
        """Whether ``fuse_edge`` can place the assignments of a ``first_state`` without incoming edges."""
        return False

    def control_flow_allows_fusion(self, graph, first_state: SDFGState, second_state: SDFGState) -> bool:
        """The refusals that read the interstate edges only: the fused pair and its assignments stay well-defined."""
        out_edges = graph.out_edges(first_state)
        in_edges = graph.in_edges(first_state)

        # First state must have only one output edge (with dst the second
        # state).
        if len(out_edges) != 1:
            return False
        # If both states have more than one incoming edge, some control flow
        # may become ambiguous
        if len(in_edges) > 1 and graph.in_degree(second_state) > 1:
            return False
        # The interstate edge must not have a condition.
        if not out_edges[0].data.is_unconditional():
            return False
        # The interstate edge may have assignments, as long as there are input
        # edges to the first state that can absorb them, or ``fuse_edge`` places them on a new predecessor.
        if out_edges[0].data.assignments:
            if not in_edges and not self.assignments_need_no_predecessor(graph, first_state):
                return False
            if not assignments_move_before(first_state, out_edges[0], in_edges):
                return False

        # There can be no state that have output edges pointing to both the
        # first and the second state. Such a case will produce a multi-graph.
        for src, _, _ in in_edges:
            for _, dst, _ in graph.out_edges(src):
                if dst == second_state:
                    return False

        # If second state has other input edges, there might be issues
        # Exceptions are when none of the states contain dataflow, unless
        # the first state is an initial state (in which case the new initial
        # state would be ambiguous). Control flow, so permissive mode keeps this too: fusing would drop those
        # edges or send them through the first state.
        if (not second_state.is_empty() or not first_state.is_empty() or len(in_edges) == 0) and graph.in_degree(
            second_state
        ) != 1:
            return False
        return True

    def check_fusible(self, graph, sdfg, permissive: bool) -> bool:
        first_state: SDFGState = self.first_state
        second_state: SDFGState = self.second_state

        if not self.control_flow_allows_fusion(graph, first_state, second_state):
            return False

        # Structural well-formedness of BOTH states, above the permissive branch on purpose:
        # permissive relaxes the race checks, not whether the states are shapes ``apply`` can
        # rebuild (it re-runs scope_dict / topological_sort / memlet_path on them).
        if not is_fusible_state_shape(first_state, sdfg) or not is_fusible_state_shape(second_state, sdfg):
            return False

        if not permissive:
            # Strict mode that inhibits state fusion if Python callbacks are involved
            if Config.get_bool("frontend", "dont_fuse_callbacks"):
                for node in first_state.data_nodes() + second_state.data_nodes():
                    if node.data == "__pystate":
                        return False

            # Library nodes and nested SDFGs carry dependencies fusion cannot see.
            # Tasklet callbacks are governed by dont_fuse_callbacks above.
            for state in (first_state, second_state):
                for node in state.nodes():
                    if isinstance(node, (nodes.LibraryNode, nodes.NestedSDFG)) and node.has_side_effects(sdfg):
                        return False
            if order_through_a_reference(first_state, second_state, sdfg):
                return False

            # Get connected components.
            first_cc = list(nx.weakly_connected_components(first_state._nx))
            second_cc = list(nx.weakly_connected_components(second_state._nx))

            # Find source/sink (data) nodes
            first_input = read_only_data_nodes(first_state)
            first_output = {
                node
                for node in first_state.scope_children()[None]
                if isinstance(node, nodes.AccessNode) and node not in first_input
            }
            second_input = read_only_data_nodes(second_state)
            second_output = {
                node
                for node in second_state.scope_children()[None]
                if isinstance(node, nodes.AccessNode) and node not in second_input
            }

            # Find source/sink (data) nodes by connected component
            first_cc_input = [cc.intersection(first_input) for cc in first_cc]
            first_cc_output = [cc.intersection(first_output) for cc in first_cc]
            second_cc_input = [cc.intersection(second_input) for cc in second_cc]
            second_cc_output = [cc.intersection(second_output) for cc in second_cc]

            # Apply transformation in case all paths to the second state's
            # nodes go through the same access node, which implies sequential
            # behavior in SDFG semantics.
            first_output_names = {node.data for node in first_output}
            second_input_names = {node.data for node in second_input}

            # If any second input appears more than once, fail
            if len(second_input) > len(second_input_names):
                return False

            # If any first output that is an input to the second state
            # appears in more than one CC, fail
            matches = first_output_names & second_input_names
            for match in matches:
                cc_appearances = 0
                for cc in first_cc_output:
                    if len([n for n in cc if n.data == match]) > 0:
                        cc_appearances += 1
                if cc_appearances > 1:
                    return False

            # Recreate fused connected component correspondences, and then
            # check for hazards
            resulting_ccs: list[CCDesc] = StateFusion.find_fused_components(
                first_cc_input, first_cc_output, second_cc_input, second_cc_output
            )

            if len(resulting_ccs) > 1:
                # Declared side effects would race across parallel components.
                for state in (first_state, second_state):
                    for node in state.nodes():
                        if isinstance(node, nodes.Tasklet) and node.has_side_effects(sdfg):
                            return False

            # Check for data races
            for fused_cc in resulting_ccs:
                # Write-Write hazard - data is output of both first and second
                # states, without a read in between
                write_write_candidates = (fused_cc.first_outputs & fused_cc.second_outputs) - fused_cc.second_inputs

                # Find the leaf (topological) instances of the matches
                order = [
                    x
                    for x in reversed(list(nx.topological_sort(first_state._nx)))
                    if isinstance(x, nodes.AccessNode) and x.data in fused_cc.first_outputs
                ]
                # Those nodes will be the connection points upon fusion
                match_nodes: dict[nodes.AccessNode, nodes.AccessNode] = {}
                for match in fused_cc.first_outputs & fused_cc.second_inputs:
                    read = next(n for n in fused_cc.second_input_nodes if n.data == match)
                    instances = [n for n in order if n.data == match]
                    match_nodes[StateFusion.merge_instance(instances, first_state, second_state, read)] = read

                # If we have potential candidates, check if there is a
                # path from the first write to the second write (in that
                # case, there is no hazard):
                for cand in write_write_candidates:
                    nodes_first = [n for n in first_output if n.data == cand]
                    nodes_second = [n for n in second_output if n.data == cand]

                    # If there is a path for the candidate that goes through
                    # the match nodes in both states, there is no conflict
                    if not self._check_paths(
                        first_state, second_state, match_nodes, nodes_first, nodes_second, second_input, False, False
                    ):
                        return False
                # End of write-write hazard check

                first_inout = fused_cc.first_inputs | fused_cc.first_outputs
                for other_cc in resulting_ccs:
                    # NOTE: Special handling for `other_cc is fused_cc`
                    if other_cc is fused_cc:
                        # Checking for potential Read-Write data races
                        for d in first_inout:
                            if d in other_cc.second_outputs:
                                nodes_second = [n for n in second_output if n.data == d]
                                # Read-Write race: an output node passes data on as well
                                nodes_first = [n for n in first_input if n.data == d]
                                nodes_first += [
                                    n for n in first_output if n.data == d and first_state.out_degree(n) > 0
                                ]
                                for n2 in nodes_second:
                                    for e in second_state.in_edges(n2):
                                        path = second_state.memlet_path(e)
                                        src = path[0].src
                                        if src in second_input and src.data in fused_cc.first_outputs:
                                            for n1 in fused_cc.first_output_nodes:
                                                if n1.data == src.data:
                                                    for n0 in nodes_first:
                                                        if not nx.has_path(first_state._nx, n0, n1):
                                                            return False
                                # Read-write hazard where an access node is connected
                                # to more than one output at once: (a) -> (b)  |  (d) -> [code] -> (d)
                                #                                     \-> (c)  |
                                # in the first state, and the same memory is inout in the second state
                                # All paths need to lead to `src`
                                if not self._check_all_paths(
                                    first_state, second_state, match_nodes, nodes_first, nodes_second, True, False
                                ):
                                    return False

                        continue
                    # If an input/output of a connected component in the first
                    # state is an output of another connected component in the
                    # second state, we have a potential data race (Read-Write
                    # or Write-Write)
                    for d in first_inout:
                        if d in other_cc.second_outputs:
                            # Check for intersection (if None, fusion is ok)
                            nodes_second = [n for n in second_output if n.data == d]
                            # Read-Write race: an output node passes data on as well
                            nodes_first = [n for n in first_input if n.data == d]
                            nodes_first += [n for n in first_output if n.data == d and first_state.out_degree(n) > 0]
                            if nodes_first and StateFusion.memlets_intersect(
                                first_state, nodes_first, True, second_state, nodes_second, False
                            ):
                                return False
                            # Write-Write race
                            if d in fused_cc.first_outputs:
                                nodes_first = [n for n in first_output if n.data == d]
                                if StateFusion.memlets_intersect(
                                    first_state, nodes_first, False, second_state, nodes_second, False
                                ):
                                    return False
                    # End of data race check

                # Read-after-write dependencies: if there is an output of the
                # second state that is an input of the first, ensure all paths
                # from the input of the first state lead to the output.
                # Otherwise, there may be a RAW due to topological sort or
                # concurrency.
                second_inout = (fused_cc.first_inputs | fused_cc.first_outputs) & fused_cc.second_outputs
                for inout in second_inout:
                    nodes_first = [n for n in match_nodes if n.data == inout]
                    if any(first_state.out_degree(n) > 0 for n in nodes_first):
                        return False

                    # If we have potential candidates, check if there is a
                    # path from the first read to the second write (in that
                    # case, there is no hazard):
                    nodes_first = {
                        n for n in fused_cc.first_input_nodes | fused_cc.first_output_nodes if n.data == inout
                    }
                    nodes_second = {n for n in fused_cc.second_output_nodes if n.data == inout}

                    # If there is a path for the candidate that goes through
                    # the match nodes in both states, there is no conflict
                    if not self._check_paths(
                        first_state, second_state, match_nodes, nodes_first, nodes_second, second_input, True, False
                    ):
                        return False

                # End of read-write hazard check

                # Read-after-write dependencies: if there is more than one first
                # output with the same data, make sure it can be unambiguously
                # connected to the second state
                if len(fused_cc.first_output_nodes) > len(fused_cc.first_outputs):
                    for inpnode in fused_cc.second_input_nodes:
                        found = None
                        for outnode in fused_cc.first_output_nodes:
                            if outnode.data != inpnode.data:
                                continue
                            if StateFusion.memlets_intersect(
                                first_state, [outnode], False, second_state, [inpnode], True
                            ):
                                # If found more than once, either there is a
                                # path from one to another or it is ambiguous
                                if found is not None:
                                    if nx.has_path(first_state.nx, outnode, found):
                                        # Found is a descendant, continue
                                        continue
                                    elif nx.has_path(first_state.nx, found, outnode):
                                        # New node is a descendant, set as found
                                        found = outnode
                                    else:
                                        # No path: ambiguous match
                                        return False
                                found = outnode

        return True

    @staticmethod
    def fuse_edge(graph: ControlFlowRegion, first_state: SDFGState, second_state: SDFGState) -> None:
        """Remove the interstate edge between the states; its assignments move onto the edges into ``first_state``, or
        onto a new empty predecessor if it has none."""
        for edge in graph.edges_between(first_state, second_state):
            if edge.data.assignments:
                if graph.in_degree(first_state) == 0:
                    graph.add_state_before(
                        first_state,
                        label=f"{first_state.label}_assign",
                        is_start_block=is_start_block(graph, first_state),
                        assignments=dict(edge.data.assignments),
                    )
                else:
                    for src, dst, other_data in graph.in_edges(first_state):
                        other_data.assignments.update(edge.data.assignments)
            graph.remove_edge(edge)

    @staticmethod
    def fuse_empty_state(graph: ControlFlowRegion, first_state: SDFGState, second_state: SDFGState) -> bool:
        """Remove whichever of the states holds nothing; ``False`` if both hold nodes."""
        # Special case 1: first state is empty
        if first_state.is_empty():
            # Ask BEFORE the removal: ``remove_node`` clears the region's start-block pin, and the
            # getter then raises on a region left without exactly one source block.
            was_start = is_start_block(graph, first_state)
            sdutil.change_edge_dest(graph, first_state, second_state)
            graph.remove_node(first_state)
            if was_start:
                keep_start_block(graph, second_state)
            return True

        # Special case 2: second state is empty
        if second_state.is_empty():
            was_start = is_start_block(graph, second_state)
            sdutil.change_edge_src(graph, second_state, first_state)
            sdutil.change_edge_dest(graph, second_state, first_state)
            graph.remove_node(second_state)
            if was_start:
                keep_start_block(graph, first_state)
            return True
        return False

    @staticmethod
    def drop_second_state(graph: ControlFlowRegion, first_state: SDFGState, second_state: SDFGState) -> None:
        """Redirect the edges out of the merged ``second_state`` and remove it."""
        was_start = is_start_block(graph, second_state)
        sdutil.change_edge_src(graph, second_state, first_state)
        graph.remove_node(second_state)
        if was_start:
            keep_start_block(graph, first_state)

    def apply(self, _, sdfg):
        first_state: SDFGState = self.first_state
        second_state: SDFGState = self.second_state

        graph = first_state.parent_graph

        self.fuse_edge(graph, first_state, second_state)
        if self.fuse_empty_state(graph, first_state, second_state):
            return

        # Normal case: both states are not empty

        top2 = top_level_nodes(second_state)

        # NOTE: We exclude Views from the process of merging common data nodes because it may lead to double edges.
        # The lookup only asks "is this a View", and a descriptor that is gone is not one.
        second_mid = [
            x
            for x in list(nx.topological_sort(second_state._nx))
            if isinstance(x, nodes.AccessNode)
            and second_state.out_degree(x) > 0
            and not isinstance(sdfg.arrays.get(x.data), dt.View)
        ]

        # Merge second state to first state
        # First keep a backup of the topological sorted order of the nodes
        sdict = first_state.scope_dict()
        order = [
            x
            for x in reversed(list(nx.topological_sort(first_state._nx)))
            if isinstance(x, nodes.AccessNode) and sdict[x] is None
        ]
        for node in second_state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                # update parent information
                node.sdfg.parent = first_state
            # The same node OBJECT can already be a member of the first state.
            if node not in first_state._nodes:
                first_state.add_node(node)
        for src, src_conn, dst, dst_conn, data in second_state.edges():
            first_state.add_edge(src, src_conn, dst, dst_conn, data)

        top = top_level_nodes(first_state)

        # Merge common (data) nodes
        merged_nodes = set()
        for node in second_mid:
            # merge only top level nodes, skip everything else
            if node not in top2:
                continue

            # ``order`` / ``top`` are snapshots taken before the merges below, so a candidate they
            # still list may already have been removed. Ask the graph (O(1) dict lookup) instead of
            # keeping a removal ledger in step: querying a removed node raises KeyError.
            candidates = [
                x
                for x in order
                if x.data == node.data and x in top and x not in merged_nodes and x in first_state._nodes
            ]
            source_node = first_state.in_degree(node) == 0

            # If not source node, try to connect every memlet-intersecting candidate
            if not source_node:
                for cand in candidates:
                    if StateFusion.memlets_intersect(first_state, [cand], False, second_state, [node], True):
                        if nx.has_path(first_state._nx, cand, node):  # Do not create cycles
                            continue
                        sdutil.change_edge_src(first_state, cand, node)
                        sdutil.change_edge_dest(first_state, cand, node)
                        first_state.remove_node(cand)
                continue

            if len(candidates) == 0:
                continue
            n = StateFusion.merge_instance(candidates, first_state, second_state, node)

            sdutil.change_edge_src(first_state, node, n)
            sdutil.change_edge_dest(first_state, node, n)
            first_state.remove_node(node)
            merged_nodes.add(n)

        self.drop_second_state(graph, first_state, second_state)
