# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Contains classes of a single SDFG state and dataflow subgraphs."""

import abc
import ast
import collections
import collections.abc
import copy
import dataclasses
import functools
import itertools
import re
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import (
    TYPE_CHECKING,
    Any,
    AnyStr,
    Literal,
    NamedTuple,
    Optional,
    Union,
    overload,
)

import sympy

import dace
import dace.serialize
from dace import data as dt
from dace import dtypes, serialize, symbolic, utils
from dace import memlet as mm
from dace import subsets as sbs
from dace.frontend.python import astutils
from dace.ordered import OrderedSet
from dace.properties import (
    CodeBlock,
    CodeProperty,
    DebugInfoProperty,
    DictProperty,
    EnumProperty,
    ListProperty,
    Property,
    SubsetProperty,
    SymbolicProperty,
    make_properties,
)
from dace.sdfg import nodes as nd
from dace.sdfg import propagation as sdprop
from dace.sdfg.graph import (
    Edge,
    MultiConnectorEdge,
    NodeNotFoundError,
    OrderedDiGraph,
    OrderedMultiDiConnectorGraph,
    SubgraphView,
    copy_graph_field,
    generate_element_id,
)
from dace.sdfg.replace import replace_in_codeblock
from dace.sdfg.type_inference import infer_expr_type
from dace.sdfg.validation import validate_state
from dace.subsets import Range, Subset

if TYPE_CHECKING:
    import dace.sdfg.scope
    from dace.sdfg import SDFG

NodeT = Union[nd.Node, "ControlFlowBlock"]
EdgeT = MultiConnectorEdge[mm.Memlet] | Edge["dace.sdfg.InterstateEdge"]
GraphT = Union["ControlFlowRegion", "SDFGState"]


def _get_debug_info(explicit_lineinfo: dtypes.DebugInfo | None) -> dtypes.DebugInfo | None:
    """Returns a DebugInfo from the stack, if configured.

    If lineinfo is configured in the config, this function inspects the python
    stacktrace and returns a DebugInfo object for the position that called this
    function. `explicit_lineinfo` has precedence, if given.
    """
    if dace.Config.get("compiler", "lineinfo") == "none":
        return None

    if explicit_lineinfo is not None:
        return explicit_lineinfo

    if dace.Config.get("compiler", "lineinfo") == "inspect":
        caller = sys._getframe(2)
        return dtypes.DebugInfo(caller.f_lineno, 0, caller.f_lineno, 0, caller.f_code.co_filename)

    return None


#: One map dimension: a range string, a subset, or a ``(begin, end, step)`` triple of symbolic bounds.
MapBound = sympy.Basic | symbolic.SymExpr | int
MapDimension = str | sbs.Subset | tuple[MapBound, MapBound, MapBound]
#: The dimensions of a map by parameter name, as a mapping or as a list of pairs.
MapRanges = Mapping[str, MapDimension] | Sequence[tuple[str, MapDimension]]


@functools.lru_cache(maxsize=None, typed=True)
def last_condition_negates_the_others(conditions: tuple[str, ...]) -> bool:
    """Whether the last of ``conditions`` is the negation of all earlier ones, the test ControlFlowRaising uses to emit
    an else arm; a condition SymPy cannot parse makes the answer False."""
    if len(conditions) < 2:
        return False
    try:
        parsed = [symbolic.pystr_to_symbolic(condition) for condition in conditions]
        return parsed[-1] == sympy.Not(sympy.Or(*parsed[:-1]))
    except (TypeError, ValueError, SyntaxError):
        return False


def _make_iterators(ndrange: MapRanges):
    # Input can either be a dictionary or a list of pairs
    dimensions: Mapping[str, MapDimension]
    if isinstance(ndrange, collections.abc.Sequence):
        params = [k for k, _ in ndrange]
        dimensions = dict(ndrange)
    else:
        params = list(ndrange.keys())
        dimensions = ndrange

    # Parse each dimension separately
    ranges = []
    for p in params:
        prange: MapDimension = dimensions[p]
        if isinstance(prange, sbs.Subset):
            rng = prange.ndrange()[0]
        elif isinstance(prange, tuple):
            rng = prange
        else:
            rng = SubsetProperty.from_string(prange)[0]
        ranges.append(rng)
    map_range = sbs.Range(ranges)

    return params, map_range


class BlockGraphView:
    """
    Read-only view interface of an SDFG control flow block, containing methods for memlet tracking, traversal, subgraph
    creation, queries, and replacements. ``ControlFlowBlock`` and ``StateSubgraphView`` inherit from this class to share
    methods.
    """

    ###################################################################
    # Typing overrides

    @overload
    def nodes(self) -> list[NodeT]: ...

    @overload
    def edges(self) -> list[EdgeT]: ...

    @overload
    def in_degree(self, node: NodeT) -> int: ...

    @overload
    def out_degree(self, node: NodeT) -> int: ...

    @property
    def sdfg(self) -> "SDFG": ...

    ###################################################################
    # Traversal methods

    @abc.abstractmethod
    def all_nodes_recursive(
        self, predicate: Callable[[NodeT, GraphT], bool] | None = None
    ) -> Iterator[tuple[NodeT, GraphT]]:
        """
        Iterate over all nodes in this graph or subgraph.
        This includes control flow blocks, nodes in those blocks, and recursive control flow blocks and nodes within
        nested SDFGs. It returns tuples of the form (node, parent), where the node is either a dataflow node, in which
        case the parent is an SDFG state, or a control flow block, in which case the parent is a control flow graph
        (i.e., an SDFG or a scope block).

        :param predicate: An optional predicate function that decides on whether the traversal should recurse or not.
                          If the predicate returns False, traversal is not recursed any further into the graph found
                          under NodeT for a given [NodeT, GraphT] pair.
        """
        return []

    @abc.abstractmethod
    def all_edges_recursive(self) -> Iterator[tuple[EdgeT, GraphT]]:
        """
        Iterate over all edges in this graph or subgraph.
        This includes dataflow edges, inter-state edges, and recursive edges within nested SDFGs. It returns tuples of
        the form (edge, parent), where the edge is either a dataflow edge, in which case the parent is an SDFG state, or
        an inter-state edge, in which case the parent is a control flow graph (i.e., an SDFG or a scope block).
        """
        return []

    @abc.abstractmethod
    def data_nodes(self) -> list[nd.AccessNode]:
        """
        Returns all data nodes (i.e., AccessNodes, arrays) present in this graph or subgraph.
        Note: This does not recurse into nested SDFGs.
        """
        return []

    @abc.abstractmethod
    def entry_node(self, node: nd.Node) -> nd.EntryNode | None:
        """Returns the entry node that wraps the current node, or None if it is top-level in a state."""
        return None

    @abc.abstractmethod
    def exit_node(self, entry_node: nd.EntryNode) -> nd.ExitNode | None:
        """Returns the exit node leaving the context opened by the given entry node."""
        return None

    ###################################################################
    # Memlet-tracking methods

    @abc.abstractmethod
    def memlet_path(self, edge: MultiConnectorEdge[mm.Memlet]) -> list[MultiConnectorEdge[mm.Memlet]]:
        """
        Given one edge, returns a list of edges representing a path between its source and sink nodes.
        Used for memlet tracking.

        :note: Behavior is undefined when there is more than one path involving this edge.
        :param edge: An edge within a state (memlet).
        :return: A list of edges from a source node to a destination node.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def memlet_tree(self, edge: MultiConnectorEdge) -> mm.MemletTree:
        """
        Given one edge, returns a tree of edges between its node source(s) and sink(s).
        Used for memlet tracking.

        :param edge: An edge within a state (memlet).
        :return: A tree of edges whose root is the source/sink node (depending on direction) and associated children
                 edges.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def in_edges_by_connector(self, node: nd.Node, connector: AnyStr) -> Iterable[MultiConnectorEdge[mm.Memlet]]:
        """
        Returns a generator over edges entering the given connector of the given node.

        :param node: Destination node of edges.
        :param connector: Destination connector of edges.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def out_edges_by_connector(self, node: nd.Node, connector: AnyStr) -> Iterable[MultiConnectorEdge[mm.Memlet]]:
        """
        Returns a generator over edges exiting the given connector of the given node.

        :param node: Source node of edges.
        :param connector: Source connector of edges.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def edges_by_connector(self, node: nd.Node, connector: AnyStr) -> Iterable[MultiConnectorEdge[mm.Memlet]]:
        """
        Returns a generator over edges entering or exiting the given connector of the given node.

        :param node: Source/destination node of edges.
        :param connector: Source/destination connector of edges.
        """
        raise NotImplementedError

    ###################################################################
    # Query, subgraph, and replacement methods

    @abc.abstractmethod
    def used_symbols(
        self, all_symbols: bool, keep_defined_in_mapping: bool = False, with_contents: bool = True
    ) -> set[str]:
        """
        Returns a set of symbol names that are used in the graph.

        :param all_symbols: If False, only returns symbols that are needed as arguments (only used in generated code).
        :param keep_defined_in_mapping: If True, symbols defined in inter-state edges that are in the symbol mapping
                                        will be removed from the set of defined symbols.
        :param with_contents: Compute the symbols used including the ones used by the contents of the graph. If set to
                              False, only symbols used on the BlockGraphView itself are returned. The latter may
                              include symbols used in the conditions of conditional blocks, loops, etc. Defaults to
                              True.
        """
        return set()

    @property
    def free_symbols(self) -> set[str]:
        """
        Returns a set of symbol names that are used, but not defined, in this graph view.
        In the case of an SDFG, this property is used to determine the symbolic parameters of the SDFG and
        verify that ``SDFG.symbols`` is complete.

        :note: Assumes that the graph is valid (i.e., without undefined or overlapping symbols).
        """
        return self.used_symbols(all_symbols=True)

    @abc.abstractmethod
    def read_and_write_sets(self) -> tuple[set[AnyStr], set[AnyStr]]:
        """
        Determines what data is read and written in this graph.
        Does not include reads to subsets of containers that have previously been written within the same state.

        :return: A two-tuple of sets of things denoting ({data read}, {data written}).
        """
        return set(), set()

    @abc.abstractmethod
    def unordered_arglist(
        self, defined_syms=None, shared_transients=None
    ) -> tuple[dict[str, dt.Data], dict[str, dt.Data]]:
        return {}, {}

    def arglist(self, defined_syms=None, shared_transients=None) -> dict[str, dt.Data]:
        """
        Returns an ordered dictionary of arguments (names and types) required to invoke this subgraph.

        The arguments differ from SDFG.arglist, but follow the same order,
        namely: <sorted data arguments>, <sorted scalar arguments>.

        Data arguments contain:
            * All used non-transient data containers in the subgraph
            * All used transient data containers that were allocated outside.
              This includes data from memlets, transients shared across multiple states, and transients that could not
              be allocated within the subgraph (due to their ``AllocationLifetime`` or according to the
              ``dtypes.can_allocate`` function).

        Scalar arguments contain:
            * Free symbols in this state/subgraph.
            * All transient and non-transient scalar data containers used in this subgraph.

        This structure will create a sorted list of pointers followed by a sorted list of PoDs and structs.

        :return: An ordered dictionary of (name, data descriptor type) of all the arguments, sorted as defined here.
        """
        data_args, scalar_args = self.unordered_arglist(defined_syms, shared_transients)

        # Fill up ordered dictionary
        result = collections.OrderedDict()
        for k, v in itertools.chain(sorted(data_args.items()), sorted(scalar_args.items())):
            result[k] = v

        return result

    def signature_arglist(self, with_types=True, for_call=False):
        """Returns a list of arguments necessary to call this state or subgraph, formatted as a list of C definitions.

        :param with_types: If True, includes argument types in the result.
        :param for_call: If True, returns arguments that can be used when calling the SDFG.
        :return: A list of strings. For example: `['float *A', 'int b']`.
        """
        return [v.as_arg(name=k, with_types=with_types, for_call=for_call) for k, v in self.arglist().items()]

    @abc.abstractmethod
    def top_level_transients(self) -> set[str]:
        """Iterate over top-level transients of this graph."""
        return set()

    @abc.abstractmethod
    def all_transients(self) -> list[str]:
        """Iterate over all transients in this graph."""
        return []

    @abc.abstractmethod
    def replace(self, name: str, new_name: str):
        """
        Finds and replaces all occurrences of a symbol or array in this graph.

        :param name: Name to find.
        :param new_name: Name to replace.
        """
        pass

    @abc.abstractmethod
    def replace_dict(
        self, repl: dict[str, str], symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType] | None = None
    ):
        """
        Finds and replaces all occurrences of a set of symbols or arrays in this graph.

        :param repl: Mapping from names to replacements.
        :param symrepl: Optional symbolic version of ``repl``.
        """
        pass


def memlet_path_is_the_edge(edge: MultiConnectorEdge[mm.Memlet], state: "SDFGState") -> bool:
    """Whether ``edge`` alone is its memlet path: an empty memlet, or a ``GPU_Device`` map exit handing the
    kernel's stream to a ``gpuStream_t`` access node (explicit stream handling), which moves no data."""
    if edge.src_conn is None and edge.dst_conn is None and edge.data.is_empty():
        return True
    return (
        isinstance(edge.src, nd.MapExit)
        and edge.src.map.schedule == dtypes.ScheduleType.GPU_Device
        and isinstance(edge.dst, nd.AccessNode)
        and edge.dst.desc(state).dtype == dtypes.gpuStream_t
    )


@make_properties
class DataflowGraphView(BlockGraphView, abc.ABC):
    def __init__(self, *args, **kwargs):
        # Ensure that the cache for the scope related function exists.
        self._clear_scopedict_cache()

    ###################################################################
    # Typing overrides

    @overload
    def nodes(self) -> list[nd.Node]: ...

    @overload
    def edges(self) -> list[MultiConnectorEdge[mm.Memlet]]: ...

    ###################################################################
    # Traversal methods

    def all_nodes_recursive(self, predicate=None) -> Iterator[tuple[NodeT, GraphT]]:
        for node in self.nodes():
            yield node, self
            if isinstance(node, nd.NestedSDFG) and node.sdfg:
                if predicate is None or predicate(node, self):
                    yield from node.sdfg.all_nodes_recursive(predicate)

    def all_edges_recursive(self) -> Iterator[tuple[EdgeT, GraphT]]:
        for e in self.edges():
            yield e, self
        for node in self.nodes():
            if isinstance(node, nd.NestedSDFG):
                yield from node.sdfg.all_edges_recursive()

    def data_nodes(self) -> list[nd.AccessNode]:
        """Returns all data_nodes (arrays) present in this state."""
        return [n for n in self.nodes() if isinstance(n, nd.AccessNode)]

    def entry_node(self, node: nd.Node) -> nd.EntryNode | None:
        """Returns the entry node that wraps the current node, or None if
        it is top-level in a state."""
        # Read the cache directly: ``scope_dict()`` shallow-copies the whole map on every call
        # (0.50us at 10 nodes, 83.2us at 4000), and a single lookup does not need a copy.
        if self._scope_dict_toparent_cached is None:
            self.scope_dict()
        return self._scope_dict_toparent_cached[node]

    def exit_node(self, entry_node: nd.EntryNode) -> nd.ExitNode | None:
        """Returns the exit node leaving the context opened by
        the given entry node."""
        if self._scope_dict_tochildren_cached is None:
            self.scope_children()
        return next(v for v in self._scope_dict_tochildren_cached[entry_node] if isinstance(v, nd.ExitNode))

    ###################################################################
    # Memlet-tracking methods

    def memlet_path(self, edge: MultiConnectorEdge[mm.Memlet]) -> list[MultiConnectorEdge[mm.Memlet]]:
        """Given one edge, returns a list of edges representing a path
        between its source and sink nodes. Used for memlet tracking.

        :note: Behavior is undefined when there is more than one path
               involving this edge.
        :param edge: An edge within this state.
        :return: A list of edges from a source node to a destination node.
        """
        result = [edge]

        # Obtain the full state (to work with paths that trace beyond a scope)
        state = self._graph

        # An empty memlet, or a kernel handing its stream on, is a path of its own
        if memlet_path_is_the_edge(edge, state):
            return result

        # Prepend incoming edges until reaching the source node
        curedge = edge
        visited = set()
        while not isinstance(curedge.src, (nd.CodeNode, nd.AccessNode)):
            visited.add(curedge)
            # Trace through scopes using OUT_# -> IN_#
            if isinstance(curedge.src, (nd.EntryNode, nd.ExitNode)):
                if curedge.src_conn is None:
                    raise ValueError(f"Source connector cannot be None for {curedge.src}")
                assert curedge.src_conn.startswith("OUT_")
                next_edge = next(e for e in state.in_edges(curedge.src) if e.dst_conn == "IN_" + curedge.src_conn[4:])
                result.insert(0, next_edge)
                curedge = next_edge
                if curedge in visited:
                    raise ValueError("Cycle encountered while reading memlet path")

        # Append outgoing edges until reaching the sink node
        curedge = edge
        visited.clear()
        while not isinstance(curedge.dst, (nd.CodeNode, nd.AccessNode)):
            visited.add(curedge)
            # Trace through scope entry using IN_# -> OUT_#
            if isinstance(curedge.dst, (nd.EntryNode, nd.ExitNode)):
                if curedge.dst_conn is None:
                    raise ValueError(f"Destination connector cannot be None for {curedge.dst}")
                if not curedge.dst_conn.startswith("IN_"):  # Map variable
                    break
                next_edge = next(e for e in state.out_edges(curedge.dst) if e.src_conn == "OUT_" + curedge.dst_conn[3:])
                result.append(next_edge)
                curedge = next_edge
                if curedge in visited:
                    raise ValueError("Cycle encountered while reading memlet path")

        return result

    def memlet_tree(self, edge: MultiConnectorEdge) -> mm.MemletTree:
        propagate_forward = False
        propagate_backward = False
        if (isinstance(edge.src, nd.EntryNode) and edge.src_conn is not None) or (
            isinstance(edge.dst, nd.EntryNode) and edge.dst_conn is not None and edge.dst_conn.startswith("IN_")
        ):
            propagate_forward = True
        if (isinstance(edge.src, nd.ExitNode) and edge.src_conn is not None) or (
            isinstance(edge.dst, nd.ExitNode) and edge.dst_conn is not None
        ):
            propagate_backward = True

        # If either both are False (no scopes involved) or both are True
        # (invalid SDFG), we return only the current edge as a degenerate tree
        if propagate_forward == propagate_backward:
            return mm.MemletTree(edge)

        # Obtain the full state (to work with paths that trace beyond a scope)
        state = self._graph

        # Find tree root
        curedge = edge
        visited = set()
        if propagate_forward:
            while isinstance(curedge.src, nd.EntryNode) and curedge.src_conn is not None:
                visited.add(curedge)
                assert curedge.src_conn.startswith("OUT_")
                cname = curedge.src_conn[4:]
                curedge = next(e for e in state.in_edges(curedge.src) if e.dst_conn == f"IN_{cname}")
                if curedge in visited:
                    raise ValueError("Cycle encountered while reading memlet path")
        elif propagate_backward:
            while isinstance(curedge.dst, nd.ExitNode) and curedge.dst_conn is not None:
                visited.add(curedge)
                assert curedge.dst_conn.startswith("IN_")
                cname = curedge.dst_conn[3:]
                curedge = next(e for e in state.out_edges(curedge.dst) if e.src_conn == f"OUT_{cname}")
                if curedge in visited:
                    raise ValueError("Cycle encountered while reading memlet path")
        tree_root = mm.MemletTree(curedge, downwards=propagate_forward)

        # Collect children (recursively)
        def add_children(treenode):
            if propagate_forward:
                if not (
                    isinstance(treenode.edge.dst, nd.EntryNode)
                    and treenode.edge.dst_conn
                    and treenode.edge.dst_conn.startswith("IN_")
                ):
                    return
                conn = treenode.edge.dst_conn[3:]
                treenode.children = [
                    mm.MemletTree(e, downwards=True, parent=treenode)
                    for e in state.out_edges(treenode.edge.dst)
                    if e.src_conn == f"OUT_{conn}"
                ]
            elif propagate_backward:
                if not isinstance(treenode.edge.src, nd.ExitNode) or treenode.edge.src_conn is None:
                    return
                conn = treenode.edge.src_conn[4:]
                treenode.children = [
                    mm.MemletTree(e, downwards=False, parent=treenode)
                    for e in state.in_edges(treenode.edge.src)
                    if e.dst_conn == f"IN_{conn}"
                ]

            for child in treenode.children:
                add_children(child)

        # Start from root node (obtained from above parent traversal)
        add_children(tree_root)

        # Find edge in tree
        def traverse(node):
            if node.edge == edge:
                return node
            for child in node.children:
                res = traverse(child)
                if res is not None:
                    return res
            return None

        # Return node that corresponds to current edge
        return traverse(tree_root)

    def in_edges_by_connector(self, node: nd.Node, connector: AnyStr) -> Iterable[MultiConnectorEdge[mm.Memlet]]:
        return (e for e in self.in_edges(node) if e.dst_conn == connector)

    def out_edges_by_connector(self, node: nd.Node, connector: AnyStr) -> Iterable[MultiConnectorEdge[mm.Memlet]]:
        return (e for e in self.out_edges(node) if e.src_conn == connector)

    def edges_by_connector(self, node: nd.Node, connector: AnyStr) -> Iterable[MultiConnectorEdge[mm.Memlet]]:
        return itertools.chain(
            self.in_edges_by_connector(node, connector), self.out_edges_by_connector(node, connector)
        )

    ###################################################################
    # Scope-related methods

    def _clear_scopedict_cache(self):
        """
        Clears the cached results for the scope_dict function.
        For use when the graph mutates (e.g., new edges/nodes, deletions).
        """
        self._scope_dict_toparent_cached = None
        self._scope_dict_tochildren_cached = None
        self._scope_tree_cached = None
        self._scope_leaves_cached = None
        self._entry_nodes_cached = None

    def entry_nodes(self) -> list[nd.EntryNode]:
        """The scope entries of this state, in node order. Cached with the scope dict: do not modify the result."""
        if self._entry_nodes_cached is None:
            self._entry_nodes_cached = [node for node in self.nodes() if isinstance(node, nd.EntryNode)]
        return self._entry_nodes_cached

    def scope_tree(self) -> dict[None | nd.Node, "dace.sdfg.scope.ScopeTree"]:
        """Get the scope trees.

        :note: That the result is cached inside the state, thus it is not allowed to modify the returned value.
            However, the `ScopeTree` can be safely shallow copied.
        """
        from dace.sdfg.scope import ScopeTree

        if self._scope_tree_cached is not None:
            return copy.copy(self._scope_tree_cached)

        sdp = self.scope_dict()
        sdc = self.scope_children()

        result = {}

        # Get scopes
        for node, scopenodes in sdc.items():
            if node is None:
                exit_node = None
            else:
                exit_node = next(v for v in scopenodes if isinstance(v, nd.ExitNode))
            scope = ScopeTree(node, exit_node)
            result[node] = scope

        # Scope parents and children
        for node, scope in result.items():
            if node is not None:
                scope.parent = result[sdp[node]]
            scope.children = [result[n] for n in sdc[node] if isinstance(n, nd.EntryNode)]

        self._scope_tree_cached = result

        return copy.copy(self._scope_tree_cached)

    def scope_leaves(self) -> list["dace.sdfg.scope.ScopeTree"]:
        """Return the list of scope leaves.

        :note: That the result is cached inside the state, thus it is not allowed to modify the returned value.
            However, the `ScopeTree` can be safely shallow copied.
        """
        if self._scope_leaves_cached is not None:
            return copy.copy(self._scope_leaves_cached)

        st = self.scope_tree()
        self._scope_leaves_cached = [scope for scope in st.values() if len(scope.children) == 0]
        return copy.copy(self._scope_leaves_cached)

    @overload
    def scope_dict(
        self, return_ids: Literal[False] = False, validate: bool = True
    ) -> dict[nd.Node, nd.EntryNode | None]: ...

    @overload
    def scope_dict(self, return_ids: Literal[True], validate: bool = True) -> dict[int, int | None]: ...

    def scope_dict(self, return_ids: bool = False, validate: bool = True):
        """
        Return the scope dict, i.e. map every node inside the state to its enclosing scope or `None` if at global scope.

        :note: The result is cached inside the state, but the returned `dict` is only shallow copied.
        """
        from dace.sdfg.scope import _scope_dict_inner, _scope_dict_to_ids

        result = copy.copy(self._scope_dict_toparent_cached)

        if result is None:
            result = {}
            node_queue = collections.deque(self.source_nodes())
            eq = _scope_dict_inner(self, node_queue, None, False, result)

            # Sanity checks
            if validate and len(eq) != 0:
                cycles = list(self.find_cycles())
                if cycles:
                    raise ValueError(f"Found cycles in state {self.label}: {cycles}")
                raise RuntimeError(f"Leftover nodes in queue: {eq}")

            if validate and len(result) != self.number_of_nodes():
                cycles = list(self.find_cycles())
                if cycles:
                    raise ValueError(f"Found cycles in state {self.label}: {cycles}")
                leftover_nodes = set(self.nodes()) - result.keys()
                raise RuntimeError(f"Some nodes were not processed: {leftover_nodes}")

            # Cache result
            self._scope_dict_toparent_cached = result
            result = copy.copy(result)

        if return_ids:
            return _scope_dict_to_ids(self, result)
        return result

    @overload
    def scope_children(
        self, return_ids: Literal[False] = False, validate: bool = True
    ) -> dict[nd.EntryNode | None, list[nd.Node]]: ...

    @overload
    def scope_children(self, return_ids: Literal[True], validate: bool = True) -> dict[int | None, list[int]]: ...

    def scope_children(self, return_ids: bool = False, validate: bool = True):
        """For every scope node returns the list of nodes that are inside that scope.

        The global scope is denoted by `None`. It is essentially the inversion of `scope_dict`.

        :note: The result is cached inside the state thus it is not allowed to modify the returned values.
        """
        from dace.sdfg.scope import _scope_dict_inner, _scope_dict_to_ids

        result = None
        if self._scope_dict_tochildren_cached is not None:
            # NOTE: Why do we shallow copy the `dict` but not the lists?
            result = copy.copy(self._scope_dict_tochildren_cached)

        if result is None:
            result = {}
            node_queue = collections.deque(self.source_nodes())
            eq = _scope_dict_inner(self, node_queue, None, True, result)

            # Sanity checks
            if validate and len(eq) != 0:
                cycles = list(self.find_cycles())
                if cycles:
                    raise ValueError(f"Found cycles in state {self.label}: {cycles}")
                raise RuntimeError(f"Leftover nodes in queue: {eq}")

            entry_nodes = {n for n in self.nodes() if isinstance(n, nd.EntryNode)} | {None}
            if validate and len(result) != len(entry_nodes):
                cycles = list(self.find_cycles())
                if cycles:
                    raise ValueError(f"Found cycles in state {self.label}: {cycles}")
                raise RuntimeError(f"Some nodes were not processed: {entry_nodes - result.keys()}")

            # Cache result
            self._scope_dict_tochildren_cached = result
            result = copy.copy(result)

        if return_ids:
            return _scope_dict_to_ids(self, result)
        return result

    ###################################################################
    # Query, subgraph, and replacement methods

    def is_leaf_memlet(self, e):
        if isinstance(e.src, nd.ExitNode) and e.src_conn and e.src_conn.startswith("OUT_"):
            return False
        if isinstance(e.dst, nd.EntryNode) and e.dst_conn and e.dst_conn.startswith("IN_"):
            return False
        return True

    def used_symbols(
        self, all_symbols: bool, keep_defined_in_mapping: bool = False, with_contents: bool = True
    ) -> set[str]:
        if not with_contents:
            return set()

        state = self.graph if isinstance(self, SubgraphView) else self
        sdfg = state.sdfg
        new_symbols = set()
        freesyms = set()
        # Containers whose descriptor symbols were added: access nodes of one container share its descriptor
        described = set()

        # Free symbols from nodes
        for n in self.nodes():
            if isinstance(n, nd.EntryNode):
                new_symbols |= n.new_symbol_names(sdfg, self)
            elif isinstance(n, nd.AccessNode):
                # Add data descriptor symbols
                if n.data not in described:
                    described.add(n.data)
                    freesyms |= set(map(str, n.desc(sdfg).used_symbols(all_symbols)))
            elif isinstance(n, nd.Tasklet):
                if n.language == dtypes.Language.Python:
                    # Consider callbacks defined as symbols as free
                    for stmt in n.code.code:
                        for astnode in ast.walk(stmt):
                            if (
                                isinstance(astnode, ast.Call)
                                and isinstance(astnode.func, ast.Name)
                                and astnode.func.id in sdfg.symbols
                            ):
                                freesyms.add(astnode.func.id)
                else:
                    # Find all string tokens and filter them to sdfg.symbols, while ignoring connectors
                    codesyms = symbolic.symbols_in_code(
                        n.code.as_string,
                        potential_symbols=sdfg.symbols.keys(),
                        symbols_to_ignore=(n.in_connectors.keys() | n.out_connectors.keys() | n.ignored_symbols),
                    )
                    freesyms |= codesyms
                    continue

            if isinstance(n, nd.NestedSDFG):
                freesyms |= n.used_symbols(all_symbols)
            else:
                freesyms |= n.free_symbols

        # Free symbols from memlets
        for e in self.edges():
            # If used for code generation, only consider memlet tree leaves
            if not all_symbols and not self.is_leaf_memlet(e):
                continue

            freesyms |= e.data.used_symbols(all_symbols, e)

        # Do not consider SDFG constants as symbols
        new_symbols.update(set(sdfg.constants.keys()))
        return freesyms - new_symbols

    def defined_symbols(self) -> dict[str, dt.Data]:
        """
        Returns a dictionary that maps currently-defined symbols in this SDFG
        state or subgraph to their types.
        """
        state = self.graph if isinstance(self, SubgraphView) else self
        sdfg = state.sdfg

        # Start with SDFG global symbols
        defined_syms = dict(sdfg.symbols.items())

        def update_if_not_none(dic, update):
            update = {k: v for k, v in update.items() if v is not None}
            dic.update(update)

        # Add inter-state symbols
        try:
            start_block = sdfg.start_block
        except ValueError:
            # The start block is ambiguous while the SDFG is still being built
            start_block = None
        if isinstance(start_block, AbstractControlFlowRegion):
            update_if_not_none(defined_syms, start_block.new_symbols(defined_syms))
        # ``new_symbols(sdfg, ...)`` rebuilds this type environment per edge; keep it alongside ``defined_syms``
        array_types = {k: v.dtype for k, v in sdfg.arrays.items()}
        environment = {**defined_syms, **array_types}
        for edge in sdfg.all_interstate_edges():
            if edge.data.assignments:
                defined = {k: v for k, v in edge.data.new_symbols(None, environment).items() if v is not None}
                defined_syms.update(defined)
                environment.update((k, array_types.get(k, v)) for k, v in defined.items())
            if isinstance(edge.dst, AbstractControlFlowRegion):
                defined = {k: v for k, v in edge.dst.new_symbols(defined_syms).items() if v is not None}
                defined_syms.update(defined)
                environment.update((k, array_types.get(k, v)) for k, v in defined.items())
        regions = []
        region = state.parent_graph
        while region is not None and region is not sdfg:
            regions.append(region)
            region = region.parent_graph
        for region in reversed(regions):
            update_if_not_none(defined_syms, region.new_symbols(defined_syms))

        # Add scope symbols all the way to the subgraph
        sdict = state.scope_dict()
        scope_nodes = []
        for source_node in self.source_nodes():
            curnode = source_node
            while sdict[curnode] is not None:
                curnode = sdict[curnode]
                scope_nodes.append(curnode)

        for snode in dtypes.deduplicate(list(reversed(scope_nodes))):
            update_if_not_none(defined_syms, snode.new_symbols(sdfg, state, defined_syms))

        return defined_syms

    def _read_and_write_sets(self) -> tuple[dict[AnyStr, list[Subset]], dict[AnyStr, list[Subset]]]:
        """
        Determines what data is read and written in this subgraph, returning
        dictionaries from data containers to all subsets that are read/written.
        """
        return copy.deepcopy(self._read_and_write_subsets())

    def _read_and_write_subsets(self) -> tuple[dict[AnyStr, list[Subset]], dict[AnyStr, list[Subset]]]:
        """
        Determines what data is read and written in this subgraph, returning dictionaries from data containers to all
        subsets that are read/written. Unlike ``_read_and_write_sets``, the subsets are not copied and may be those of
        the memlets, so the result must not be modified.
        """
        from dace.sdfg import utils  # Avoid cyclic import

        # Ensures that the `{src,dst}_subset` are properly set.
        #  TODO: find where the problems are
        for edge in self.edges():
            edge.data.try_initialize(self.sdfg, self, edge)

        read_set = collections.defaultdict(list)
        write_set = collections.defaultdict(list)

        # NOTE: In a previous version a _single_ read (i.e. leaving Memlet) that was
        #   fully covered by a single write (i.e. an incoming Memlet) was removed from
        #   the read set and only the write survived. However, this was never fully
        #   implemented nor correctly implemented and caused problems.
        #   So this filtering was removed.

        for subgraph in utils.concurrent_subgraphs(self):
            subgraph_read_set = collections.defaultdict(list)  # read and write set of this subgraph.
            subgraph_write_set = collections.defaultdict(list)
            for n in utils.dfs_topological_sort(subgraph, sources=subgraph.source_nodes()):
                if not isinstance(n, nd.AccessNode) or isinstance(n.desc(self.sdfg), dt.NonMaterial):
                    # Read and writes can only be done through access nodes, so ignore every other node. A
                    #  non-materialized access node (a token) only orders code nodes and carries no data.
                    continue

                # Get a list of all incoming (writes) and outgoing (reads) edges of the
                #  access node, ignore all empty memlets as they do not carry any data.
                in_edges = [in_edge for in_edge in subgraph.in_edges(n) if not in_edge.data.is_empty()]
                out_edges = [out_edge for out_edge in subgraph.out_edges(n) if not out_edge.data.is_empty()]

                # Extract the subsets that describes where we read and write the data
                #  and store them for the later filtering.
                # NOTE: In certain cases the corresponding subset might be None, in this case
                #   we assume that the whole array is written, which is the default behaviour.
                ac_desc = n.desc(self.sdfg)
                in_subsets = {
                    in_edge: (
                        sbs.Range.from_array(ac_desc) if in_edge.data.dst_subset is None else in_edge.data.dst_subset
                    )
                    for in_edge in in_edges
                }
                out_subsets = {
                    out_edge: (
                        sbs.Range.from_array(ac_desc) if out_edge.data.src_subset is None else out_edge.data.src_subset
                    )
                    for out_edge in out_edges
                }

                # Update the read and write sets of the subgraph.
                if in_edges:
                    subgraph_write_set[n.data].extend(in_subsets.values())
                if out_edges:
                    subgraph_read_set[n.data].extend(out_subsets[out_edge] for out_edge in out_edges)

            # Add the subgraph's read and write set to the final ones.
            for data, accesses in subgraph_read_set.items():
                read_set[data] += accesses
            for data, accesses in subgraph_write_set.items():
                write_set[data] += accesses

        return read_set, write_set

    def read_and_write_sets(self) -> tuple[set[AnyStr], set[AnyStr]]:
        """
        Determines what data is read and written in this subgraph.

        :return: A two-tuple of sets of things denoting
                 ({data read}, {data written}).
        """
        # Names directly, rather than the keys of :meth:`_read_and_write_sets`. That builds a
        # ``List[Subset]`` per container over a concurrent-subgraph split and a topological sort,
        # deepcopies the whole structure, and every bit of it is discarded by the ``.keys()`` this
        # used to take. Which containers are read and written does not depend on any of it: an
        # access node is written when it has a non-empty in-edge and read when it has a non-empty
        # out-edge, and each access node belongs to exactly one concurrent subgraph either way.
        # The ``try_initialize`` sweep is kept -- callers rely on it having set src/dst subsets.
        for edge in self.edges():
            edge.data.try_initialize(self.sdfg, self, edge)

        read_set: set[AnyStr] = set()
        write_set: set[AnyStr] = set()
        for n in self.nodes():
            if not isinstance(n, nd.AccessNode):
                continue  # reads and writes only happen through access nodes
            if any(not e.data.is_empty() for e in self.in_edges(n)):
                write_set.add(n.data)
            if any(not e.data.is_empty() for e in self.out_edges(n)):
                read_set.add(n.data)
        return read_set, write_set

    def unordered_arglist(
        self, defined_syms=None, shared_transients=None
    ) -> tuple[dict[str, dt.Data], dict[str, dt.Data]]:
        sdfg: SDFG = self.sdfg
        shared_transients = shared_transients or sdfg.shared_transients()
        sdict = self.scope_dict()

        data_args = {}
        scalar_args = {}

        # Gather data descriptors from nodes
        descs = {}
        descs_with_nodes = {}
        scalars_with_nodes = set()
        for node in self.nodes():
            if isinstance(node, nd.AccessNode):
                descs[node.data] = node.desc(sdfg)
                # NOTE: In case of multiple nodes of the same data this will
                #   override previously found nodes.
                descs_with_nodes[node.data] = node
                if isinstance(node.desc(sdfg), dt.Scalar):
                    scalars_with_nodes.add(node.data)

        # If a subgraph, and a node appears outside the subgraph as well,
        # it is externally allocated
        if isinstance(self, SubgraphView):
            outer_nodes = set(self.graph.nodes()) - set(self.nodes())
            for node in outer_nodes:
                if isinstance(node, nd.AccessNode) and node.data in descs:
                    desc = descs[node.data]
                    if isinstance(desc, dt.Scalar):
                        scalar_args[node.data] = desc
                    else:
                        data_args[node.data] = desc

        # Add data arguments from memlets, if do not appear in any of the nodes (i.e., originate externally)
        #  TODO: Investigate is scanning the adjacent edges of the input and output connectors is better.
        graph = self.graph if isinstance(self, SubgraphView) else self
        for edge in self.edges():
            if edge.data.is_empty():
                continue

            elif edge.data.data not in descs:
                # The edge reads data from the outside, and the Memlet is directly indicating what is read.
                additional_descs = {edge.data.data: sdfg.arrays[edge.data.data]}

            elif isinstance(edge.dst, (nd.AccessNode, nd.CodeNode)) and isinstance(edge.src, nd.EntryNode):
                # Special case from the above; An AccessNode reads data from the Outside, but
                #  the Memlet references the data on the inside. Thus we have to follow the data
                #  to where it originates from.
                # NOTE: We have to use a memlet path, because we have to go "against the flow"
                #   Furthermore, in a valid SDFG the data will only come from one source anyway.
                top_source_edge = graph.memlet_path(edge)[0]
                if not isinstance(top_source_edge.src, nd.AccessNode):
                    continue
                additional_descs = (
                    {top_source_edge.src.data: top_source_edge.src.desc(sdfg)}
                    if top_source_edge.src.data not in descs
                    else {}
                )

            elif isinstance(edge.dst, nd.ExitNode) and isinstance(edge.src, (nd.AccessNode, nd.CodeNode)):
                # Outgoing counterpart of the above. A source-relative Memlet's .data names the
                # inner transient, not the written array, so resolve the real destination via the
                # memlet-tree root -- else its shape/stride symbols drop from the kernel signature.
                additional_descs = {}
                connector_to_look = "OUT_" + edge.dst_conn[3:]
                for oedge in self.graph.out_edges_by_connector(edge.dst, connector_to_look):
                    if oedge.data.is_empty():
                        continue
                    root_dst = self.graph.memlet_tree(oedge).root().edge.dst
                    dst_name = root_dst.data if isinstance(root_dst, nd.AccessNode) else oedge.data.data
                    if dst_name not in descs and dst_name not in additional_descs:
                        additional_descs[dst_name] = sdfg.arrays[dst_name]

            else:
                # Case is ignored.
                continue

            # Now processing the list of newly found data.
            for aname, additional_desc in additional_descs.items():
                if isinstance(additional_desc, dt.Scalar):
                    scalar_args[aname] = additional_desc
                else:
                    data_args[aname] = additional_desc

        # Loop over locally-used data descriptors
        for name, desc in descs.items():
            if name in data_args or name in scalar_args:
                continue
            # If scalar, always add if there are no scalar nodes
            if isinstance(desc, dt.Scalar) and name not in scalars_with_nodes:
                scalar_args[name] = desc
            # If array/stream is not transient, then it is external
            elif not desc.transient:
                data_args[name] = desc
            # Check for shared transients
            elif name in shared_transients:
                data_args[name] = desc
            # Check allocation lifetime for external transients:
            #   1. If a full state, Global, SDFG, and Persistent
            elif not isinstance(self, SubgraphView) and desc.lifetime not in (
                dtypes.AllocationLifetime.Scope,
                dtypes.AllocationLifetime.State,
            ):
                data_args[name] = desc
            #   2. If a subgraph, State also applies
            elif isinstance(self, SubgraphView):
                if desc.lifetime != dtypes.AllocationLifetime.Scope:
                    data_args[name] = desc
                # Views allocate no memory, so their storage does not move them outside the subgraph
                elif isinstance(desc, dt.View):
                    continue
                # Check for allocation constraints that would
                # enforce array to be allocated outside subgraph
                elif desc.lifetime == dtypes.AllocationLifetime.Scope:
                    curnode = sdict[descs_with_nodes[name]]
                    while curnode is not None:
                        if dtypes.can_allocate(desc.storage, curnode.schedule):
                            break
                        curnode = sdict[curnode]
                    else:
                        # If no internal scope can allocate node,
                        # mark as external
                        data_args[name] = desc
        # End of data descriptor loop

        # Add scalar arguments from free symbols
        defined_syms = defined_syms or self.defined_symbols()
        # A container a tasklet names in its code is a used symbol too; one with an access node here was decided above
        scalar_args.update(
            {
                k: dt.Scalar(defined_syms[k]) if k in defined_syms else sdfg.arrays[k]
                for k in self.used_symbols(all_symbols=False)
                if not k.startswith("__dace")
                and k not in sdfg.constants
                and (k in defined_syms or (k in sdfg.arrays and k not in descs_with_nodes))
            }
        )

        # Add scalar arguments from free symbols of data descriptors
        for arg in data_args.values():
            scalar_args.update(
                {
                    str(k): dt.Scalar(defined_syms[str(k)]) if str(k) in defined_syms else sdfg.arrays[str(k)]
                    for k in arg.used_symbols(all_symbols=False)
                    if not str(k).startswith("__dace") and str(k) not in sdfg.constants
                }
            )

        return data_args, scalar_args

    def signature_arglist(self, with_types=True, for_call=False):
        """Returns a list of arguments necessary to call this state or
        subgraph, formatted as a list of C definitions.

        :param with_types: If True, includes argument types in the result.
        :param for_call: If True, returns arguments that can be used when
                         calling the SDFG.
        :return: A list of strings. For example: `['float *A', 'int b']`.
        """
        return [v.as_arg(name=k, with_types=with_types, for_call=for_call) for k, v in self.arglist().items()]

    def scope_subgraph(self, entry_node, include_entry=True, include_exit=True):
        from dace.sdfg.scope import _scope_subgraph

        return _scope_subgraph(self, entry_node, include_entry, include_exit)

    def top_level_transients(self):
        """Iterate over top-level transients of this state."""
        schildren = self.scope_children()
        sdfg = self.sdfg
        result = set()
        for node in schildren[None]:
            if isinstance(node, nd.AccessNode) and node.desc(sdfg).transient:
                result.add(node.data)
        return result

    def all_transients(self) -> list[str]:
        """Iterate over all transients in this state."""
        return dtypes.deduplicate(
            [n.data for n in self.nodes() if isinstance(n, nd.AccessNode) and n.desc(self.sdfg).transient]
        )

    def replace(self, name: str, new_name: str):
        """Finds and replaces all occurrences of a symbol or array in this
        state.

        :param name: Name to find.
        :param new_name: Name to replace.
        """
        from dace.sdfg.replace import replace

        replace(self, name, new_name)

    def replace_dict(
        self, repl: dict[str, str], symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType] | None = None
    ):
        from dace.sdfg.replace import replace_dict

        replace_dict(self, repl, symrepl)


@make_properties
class ControlGraphView(BlockGraphView, abc.ABC):
    ###################################################################
    # Typing overrides

    @overload
    def nodes(self) -> list["ControlFlowBlock"]: ...

    @overload
    def edges(self) -> list[Edge["dace.sdfg.InterstateEdge"]]: ...

    @overload
    def in_edges(self, node: "ControlFlowBlock") -> list[Edge["dace.sdfg.InterstateEdge"]]: ...

    @overload
    def out_edges(self, node: "ControlFlowBlock") -> list[Edge["dace.sdfg.InterstateEdge"]]: ...

    @overload
    def all_edges(self, node: "ControlFlowBlock") -> list[Edge["dace.sdfg.InterstateEdge"]]: ...

    ###################################################################
    # Traversal methods

    def all_nodes_recursive(self, predicate=None) -> Iterator[tuple[NodeT, GraphT]]:
        for node in self.nodes():
            yield node, self
            if predicate is None or predicate(node, self):
                yield from node.all_nodes_recursive(predicate)

    def all_edges_recursive(self) -> Iterator[tuple[EdgeT, GraphT]]:
        for e in self.edges():
            yield e, self
        for node in self.nodes():
            yield from node.all_edges_recursive()

    def data_nodes(self) -> list[nd.AccessNode]:
        data_nodes = []
        for node in self.nodes():
            data_nodes.extend(node.data_nodes())
        return data_nodes

    def entry_node(self, node: nd.Node) -> nd.EntryNode | None:
        for block in self.nodes():
            if node in block.nodes():
                return block.entry_node(node)
        return None

    def exit_node(self, entry_node: nd.EntryNode) -> nd.ExitNode | None:
        for block in self.nodes():
            if entry_node in block.nodes():
                return block.exit_node(entry_node)
        return None

    ###################################################################
    # Memlet-tracking methods

    def memlet_path(self, edge: MultiConnectorEdge[mm.Memlet]) -> list[MultiConnectorEdge[mm.Memlet]]:
        for block in self.nodes():
            if edge in block.edges():
                return block.memlet_path(edge)
        return []

    def memlet_tree(self, edge: MultiConnectorEdge) -> mm.MemletTree:
        for block in self.nodes():
            if edge in block.edges():
                return block.memlet_tree(edge)
        return mm.MemletTree(edge)

    def in_edges_by_connector(self, node: nd.Node, connector: AnyStr) -> Iterable[MultiConnectorEdge[mm.Memlet]]:
        for block in self.nodes():
            if node in block.nodes():
                return block.in_edges_by_connector(node, connector)
        return []

    def out_edges_by_connector(self, node: nd.Node, connector: AnyStr) -> Iterable[MultiConnectorEdge[mm.Memlet]]:
        for block in self.nodes():
            if node in block.nodes():
                return block.out_edges_by_connector(node, connector)
        return []

    def edges_by_connector(self, node: nd.Node, connector: AnyStr) -> Iterable[MultiConnectorEdge[mm.Memlet]]:
        for block in self.nodes():
            if node in block.nodes():
                return block.edges_by_connector(node, connector)

    ###################################################################
    # Query, subgraph, and replacement methods

    @abc.abstractmethod
    def _used_symbols_internal(
        self,
        all_symbols: bool,
        defined_syms: set | None = None,
        free_syms: set | None = None,
        used_before_assignment: set | None = None,
        keep_defined_in_mapping: bool = False,
        with_contents: bool = True,
        partially_defined: set | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        raise NotImplementedError

    def used_symbols(
        self, all_symbols: bool, keep_defined_in_mapping: bool = False, with_contents: bool = True
    ) -> set[str]:
        return self._used_symbols_internal(
            all_symbols, keep_defined_in_mapping=keep_defined_in_mapping, with_contents=with_contents
        )[0]

    def read_and_write_sets(self) -> tuple[set[AnyStr], set[AnyStr]]:
        read_set = set()
        write_set = set()
        for block in self.nodes():
            for edge in self.in_edges(block):
                read_set |= edge.data.free_symbols & self.sdfg.arrays.keys()
            rs, ws = block.read_and_write_sets()
            read_set.update(rs)
            write_set.update(ws)
        return read_set, write_set

    def unordered_arglist(
        self, defined_syms=None, shared_transients=None
    ) -> tuple[dict[str, dt.Data], dict[str, dt.Data]]:
        data_args = {}
        scalar_args = {}
        for block in self.nodes():
            n_data_args, n_scalar_args = block.unordered_arglist(defined_syms, shared_transients)
            data_args.update(n_data_args)
            scalar_args.update(n_scalar_args)
        return data_args, scalar_args

    def top_level_transients(self) -> set[str]:
        res = set()
        for block in self.nodes():
            res.update(block.top_level_transients())
        return res

    def all_transients(self) -> list[str]:
        res = []
        for block in self.nodes():
            res.extend(block.all_transients())
        return dtypes.deduplicate(res)

    def replace(self, name: str, new_name: str):
        # Route through ``replace_dict`` rather than hand-walking ``nodes()`` / ``edges()``. A control-flow
        # region holds symbol references that are NOT reachable from either: a ``ConditionalBlock``'s branch
        # CONDITIONS live in ``_branches``, and a nested ``LoopRegion``'s init / condition / update live in
        # its own properties. Both classes override ``replace_dict`` to reach them; neither overrides
        # ``replace``, so the hand-walk silently left those references naming the old symbol.
        #
        # ``replace_keys=True`` keeps this method a true RENAME, matching ``SDFG.replace`` and
        # ``InterstateEdge.replace``, which both default to it: an interstate-edge assignment ``name = ...``
        # must become ``new_name = ...``, or the edge would keep defining a symbol nobody reads any more.
        # The hand-walk did this too (it called ``InterstateEdge.replace``, whose default is True), so this
        # preserves the behaviour callers already depend on.
        #
        # A caller substituting a VALUE rather than renaming a symbol must NOT come through here -- pinning
        # an iterator to ``N - 1`` would rewrite an assignment's key to ``N - 1``. Such callers use
        # ``replace_dict(..., symrepl=..., replace_keys=False)`` directly; see ``TrivialLoopElimination``
        # and ``LoopOverwriteElimination``.
        self.replace_dict({name: new_name}, replace_keys=True)

    def replace_dict(
        self,
        repl: dict[str, str],
        symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType] | None = None,
        replace_in_graph: bool = True,
        replace_keys: bool = False,
    ):
        if symrepl is None:
            symrepl = {
                symbolic.symbol(k): symbolic.pystr_to_symbolic(v) if isinstance(k, str) else v for k, v in repl.items()
            }

        if replace_in_graph:
            # Replace in inter-state edges
            for edge in self.edges():
                edge.data.replace_dict(repl, replace_keys=replace_keys)

            # Replace in states
            for block in self.nodes():
                # A nested region owns interstate edges of its own, so ``replace_keys`` must reach it:
                # dropping it renames an assignment's uses but not its target, splitting one symbol in two.
                if isinstance(block, AbstractControlFlowRegion):
                    block.replace_dict(repl, symrepl, replace_in_graph, replace_keys)
                else:
                    block.replace_dict(repl, symrepl)


@make_properties
class ControlFlowBlock(BlockGraphView, abc.ABC):
    guid = Property(dtype=str, allow_none=False, category="(Debug)")

    is_collapsed = Property(dtype=bool, category="General", desc="Show this block as collapsed", default=False)

    specialization_hint = Property(
        dtype=str,
        default=None,
        allow_none=True,
        category="Analysis",
        desc="A note about how this block got its shape: a device "
        "specialization a canonicalizing pass considered and did not take, or "
        "the kind of loop this is -- parallel, sequential with a proven carried "
        "dependence, or neither proven (AnnotateLoopKinds). Same contract as the "
        "node-level property of the same name: the standalone (CPF) rendering "
        "emits it as a comment, every other code path ignores it, and nothing "
        "anywhere dispatches on it.",
    )

    pre_conditions = DictProperty(
        key_type=str, value_type=list, category="Analysis", desc="Pre-conditions for this block"
    )
    post_conditions = DictProperty(
        key_type=str, value_type=list, category="Analysis", desc="Post-conditions for this block"
    )
    invariant_conditions = DictProperty(
        key_type=str, value_type=list, category="Analysis", desc="Invariant conditions for this block"
    )
    ranges = DictProperty(
        key_type=str,
        value_type=Range,
        default={},
        category="Analysis",
        desc="Variable ranges across this block, typically within loops",
    )

    executions = SymbolicProperty(
        default=0, category="Analysis", desc="The number of times this block gets executed (0 stands for unbounded)"
    )
    dynamic_executions = Property(
        dtype=bool, default=True, category="Analysis", desc="The number of executions of this block is dynamic"
    )

    _label: str

    _default_lineinfo: dace.dtypes.DebugInfo | None = None
    _sdfg: Optional["SDFG"] = None
    _parent_graph: Optional["ControlFlowRegion"] = None

    def __init__(self, label: str = "", sdfg: Optional["SDFG"] = None, parent: Optional["ControlFlowRegion"] = None):
        super().__init__()
        self._label = label
        self._default_lineinfo = None
        self._sdfg = sdfg
        self._parent_graph = parent
        self.is_collapsed = False
        self.pre_conditions = {}
        self.post_conditions = {}
        self.invariant_conditions = {}

        self.guid = generate_element_id(self)

    def nodes(self):
        return []

    def edges(self):
        return []

    def sub_regions(self) -> list["AbstractControlFlowRegion"]:
        return []

    def get_meta_codeblocks(self) -> list[CodeBlock]:
        """
        Get a list of codeblocks used by the block.
        This may include things such as loop control statements or conditions for branching etc.
        """
        return []

    def get_meta_read_memlets(self) -> list[mm.Memlet]:
        """
        Get read memlets used by the block itself, such as in condition checks for conditional blocks, or
        in loop conditions for loops etc.
        """
        return []

    def replace_meta_accesses(self, replacements: dict[str, str]) -> None:
        """
        Replace accesses to specific data containers in reads or writes performed by the block itself in
        meta accesses, such as in condition checks for conditional blocks or in loop conditions for loops, etc.

        :param replacements: A dictionary mapping the current data container names to the names of data containers with
                             which accesses to them should be replaced.
        """
        pass

    def set_default_lineinfo(self, lineinfo: dace.dtypes.DebugInfo | None) -> None:
        """
        Sets the default source line information to be lineinfo, or None to
        revert to default mode.
        """
        self._default_lineinfo = lineinfo

    def view(self):
        from dace.sdfg.analysis.cutout import SDFGCutout

        cutout = SDFGCutout.multistate_cutout(self, make_side_effects_global=False, override_start_block=self)
        cutout.view()

    def to_json(self, parent=None):
        tmp = {
            "type": self.__class__.__name__,
            "collapsed": self.is_collapsed,
            "label": self._label,
            "id": parent.node_id(self) if parent is not None else None,
            "attributes": serialize.all_properties_to_json(self),
        }
        return tmp

    @classmethod
    def from_json(cls, json_obj, context=None):
        context = context or {"sdfg": None, "parent_graph": None}
        _type = json_obj["type"]
        if _type != cls.__name__:
            raise TypeError("Class type mismatch")

        ret = cls(label=json_obj["label"], sdfg=context["sdfg"])

        dace.serialize.set_properties_from_json(ret, json_obj, context=context)

        return ret

    def __str__(self):
        return self._label

    def __repr__(self) -> str:
        return f"ControlFlowBlock ({self.label})"

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        for k, v in self.__dict__.items():
            # Skip derivative attributes and GUID
            if k in ("_parent_graph", "_sdfg", "_cfg_list", "guid"):
                continue
            setattr(result, k, copy_graph_field(self, k, v, memo))

        result._parent_graph = memo.get(id(self._parent_graph))
        result._sdfg = memo.get(id(self._sdfg))

        return result

    @property
    def label(self) -> str:
        return self._label

    @label.setter
    def label(self, label: str):
        self._label = label
        # A rename in place is the one way, besides ``add_node``, that a name becomes live in the
        # parent region, so it is recorded there too (see ``_ensure_unique_block_name``).
        if self._parent_graph is not None:
            self._parent_graph._labels.add(label)

    @property
    def name(self) -> str:
        return self._label

    @property
    def sdfg(self) -> "SDFG":
        return self._sdfg

    @sdfg.setter
    def sdfg(self, sdfg: "SDFG"):
        self._sdfg = sdfg

    def forget_bound_names(self) -> None:
        """Drops the names the SDFG's scopes and interstate edges bind (``SDFG.bound_names``) after this graph changed."""
        sdfg = self if isinstance(self, dace.SDFG) else self.sdfg
        if sdfg is not None:
            sdfg._bound_names = None

    def extend_bound_names(self, scoped: Iterable[str] = (), assigned: Iterable[str] = ()) -> None:
        """Adds names an addition to this graph binds to a cached ``SDFG.bound_names``: an addition only extends them,
        so the cache stays exact without walking the SDFG again."""
        sdfg = self if isinstance(self, dace.SDFG) else self.sdfg
        if sdfg is not None and sdfg._bound_names is not None:
            cached_scoped, cached_assigned = sdfg._bound_names
            sdfg._bound_names = (cached_scoped.union(scoped), cached_assigned.union(assigned))

    @property
    def parent_graph(self) -> "ControlFlowRegion":
        return self._parent_graph

    @parent_graph.setter
    def parent_graph(self, parent: Optional["ControlFlowRegion"]):
        self._parent_graph = parent

    @property
    def block_id(self) -> int:
        return self.parent_graph.node_id(self)


def sdfg_scope_symbols(sdfg) -> dict[str, dtypes.typeclass]:
    """Symbols visible at ``sdfg`` scope: its own symbols, array extents, and interstate edges."""
    symbols = collections.OrderedDict(sdfg.symbols)
    # A declared symbol keeps its declared type over the dtype a data descriptor's instance carries.
    # ``s.name``, not ``str(s)``: printing a symbol runs sympy's printer for a string it holds.
    for desc in sdfg.arrays.values():
        for s in desc.free_symbols:
            symbols.setdefault(s.name, s.dtype)
    try:
        for e in sdfg.predecessor_state_transitions(sdfg.start_state):
            symbols.update(e.data.new_symbols(sdfg, symbols))
    except ValueError:  # starting state ambiguous (some interstate edges may not exist yet)
        for e in sdfg.edges():
            symbols.update(e.data.new_symbols(sdfg, symbols))
    return symbols


def enclosing_region_symbols(state, base: dict[str, dtypes.typeclass]) -> dict[str, dtypes.typeclass]:
    """``base`` plus what the control-flow regions enclosing ``state`` bind, outermost first (a
    LoopRegion binds its iterator; ``new_symbols`` returns {} otherwise). Without it a node in a loop
    body does not see the loop variable and memlet propagation widens a jk-indexed access to the whole array."""
    symbols = collections.OrderedDict(base)
    enclosing_regions = []
    cfg = state.parent_graph
    while cfg is not None:
        enclosing_regions.append(cfg)
        cfg = cfg.parent_graph
    for region in reversed(enclosing_regions):
        symbols.update(region.new_symbols(symbols))
    return symbols


def validate_node_splicing(state: "SDFGState", node: nd.Node) -> None:
    """Checks that a node can be bypassed without reconstructing material dataflow.

    :param state: Dataflow state containing the node.
    :param node: Candidate node to bypass.
    :raises NodeNotFoundError: If the node is not in ``state``.
    :raises ValueError: If the node is a scope entry/exit or has a self-loop.
    :raises NotImplementedError: If an incident memlet carries material data.
    """
    if node not in state.nodes():
        raise NodeNotFoundError(node)

    incident_edges = list(state.in_edges(node)) + list(state.out_edges(node))
    if isinstance(node, (nd.EntryNode, nd.ExitNode)):
        raise ValueError(f"Cannot splice scope entry/exit node '{node}'")
    if any(edge.src is node and edge.dst is node for edge in incident_edges):
        raise ValueError(f"Cannot splice node '{node}' with a self-loop")

    for edge in incident_edges:
        memlet = edge.data
        if memlet is not None and not memlet.is_empty():
            descriptor = state.sdfg.arrays.get(memlet.data)
            if not isinstance(descriptor, dt.NonMaterial):
                raise NotImplementedError(f"Cannot splice node '{node}' with real-data or unsupported memlets")


@make_properties
class SDFGState(OrderedMultiDiConnectorGraph[nd.Node, mm.Memlet], ControlFlowBlock, DataflowGraphView):
    """An acyclic dataflow multigraph in an SDFG, corresponding to a
    single state in the SDFG state machine."""

    nosync = Property(
        dtype=bool, default=False, category="Scheduling", desc="Do not synchronize at the end of the state"
    )

    instrument = EnumProperty(
        dtype=dtypes.InstrumentationType,
        category="Instrumentation",
        desc="Measure execution statistics with given method",
        default=dtypes.InstrumentationType.No_Instrumentation,
    )

    symbol_instrument = EnumProperty(
        dtype=dtypes.DataInstrumentationType,
        category="Instrumentation",
        desc="Instrument symbol values when this state is executed",
        default=dtypes.DataInstrumentationType.No_Instrumentation,
    )
    symbol_instrument_condition = CodeProperty(
        category="Instrumentation",
        desc="Condition under which to trigger the symbol instrumentation",
        default=CodeBlock("1", language=dtypes.Language.CPP),
    )

    location = DictProperty(
        key_type=str,
        value_type=sympy.Basic,
        category="Scheduling",
        desc="Full storage location identifier (e.g., rank, GPU ID)",
    )

    def __repr__(self) -> str:
        return f"SDFGState ({self.label})"

    def __init__(self, label=None, sdfg=None, debuginfo=None, location=None):
        """Constructs an SDFG state.

        :param label: Name for the state (optional).
        :param sdfg: A reference to the parent SDFG.
        :param debuginfo: Source code locator for debugging.
        """
        OrderedMultiDiConnectorGraph.__init__(self)
        ControlFlowBlock.__init__(self, label, sdfg)
        super().__init__()
        self._label = label
        self._graph = self  # Allowing MemletTrackingView mixin to work
        self._clear_scopedict_cache()
        self._debuginfo = debuginfo
        self.nosync = False
        self.location = location if location is not None else {}
        self._default_lineinfo = None

    @property
    def parent(self):
        """Returns the parent SDFG of this state."""
        return self.sdfg

    @parent.setter
    def parent(self, value):
        self.sdfg = value

    def is_empty(self):
        return self.number_of_nodes() == 0

    def validate(self) -> None:
        validate_state(self)

    def nodes(self) -> list[nd.Node]:  # Added for type hints
        return super().nodes()

    def all_edges_and_connectors(self, *nodes):
        """
        Returns an iterable to incoming and outgoing Edge objects, along
        with their connector types.
        """
        for node in nodes:
            for e in self.in_edges(node):
                yield e, (node.in_connectors[e.dst_conn] if e.dst_conn else None)
            for e in self.out_edges(node):
                yield e, (node.out_connectors[e.src_conn] if e.src_conn else None)

    def add_node(self, node):
        if not isinstance(node, nd.Node):
            raise TypeError("Expected Node, got " + type(node).__name__ + " (" + str(node) + ")")
        # Correct nested SDFG's parent attributes
        nested = node.sdfg if isinstance(node, nd.NestedSDFG) else None
        if nested is not None:
            nested.parent = self
            nested.parent_sdfg = self.sdfg
            nested.parent_nsdfg_node = node
        if self.sdfg is not None:
            if isinstance(node, nd.MapEntry):
                self.sdfg.release_scope_bound_symbols(node.map.params)
            elif isinstance(node, nd.ConsumeEntry):
                self.sdfg.release_scope_bound_symbols([node.consume.pe_index])
        self._clear_scopedict_cache()
        if isinstance(node, nd.EntryNode):
            self.extend_bound_names(scoped=entry_bound_names(node))
        result = super().add_node(node)
        if nested is not None:
            register_regions(self, node, subtree_regions(node))
        return result

    def remove_node(self, node):
        """Remove ``node`` and its edges, keeping the order it carried between live nodes (:meth:`keep_order_through`)."""
        if node in self._nodes and self.in_degree(node) and self.out_degree(node):
            self.keep_order_through([node, *self.adjacent_tokens(node)])
        self.detach_node(node)

    def remove_nodes_from(self, node_list):
        removed = [node for node in node_list if node in self._nodes]
        self.keep_order_through(list(dict.fromkeys(t for n in removed for t in (n, *self.adjacent_tokens(n)))))
        for node in removed:
            self.detach_node(node)

    def adjacent_tokens(self, node: nd.Node) -> list[nd.AccessNode]:
        """Returns the token access nodes ``node`` writes or reads. Empty for a non-code node."""
        # A detached state (a deepcopy) has no descriptors to tell a token by
        if not isinstance(node, nd.CodeNode) or self.sdfg is None:
            return []
        neighbors = [e.dst for e in self.out_edges(node)] + [e.src for e in self.in_edges(node)]
        return list(
            dict.fromkeys(
                n
                for n in neighbors
                if isinstance(n, nd.AccessNode) and isinstance(self.sdfg.arrays.get(n.data), dt.NonMaterial)
            )
        )

    def tokenize_code_orders(self) -> None:
        """Replaces each empty edge between two code nodes of one scope with a token pair, the form such an order
        takes; loading an SDFG does the same, so a state left with the edge would not save back to the same file. An
        edge stays empty where its node, inside a scope, would keep no edge but tokens."""
        scope = self.scope_dict()
        orders = [
            edge
            for edge in self.edges()
            if edge.data.is_empty()
            and isinstance(edge.src, nd.CodeNode)
            and isinstance(edge.dst, nd.CodeNode)
            and edge.src is not edge.dst
            and scope[edge.src] == scope[edge.dst]
        ]
        candidates = set(orders)

        def anchored(node: nd.Node) -> bool:
            # Validation needs a node inside a scope to keep one edge that is not a token's
            tokens = self.adjacent_tokens(node)
            return scope[node] is None or any(
                e not in candidates and e.src not in tokens and e.dst not in tokens for e in self.all_edges(node)
            )

        for edge in orders:
            if anchored(edge.src) and anchored(edge.dst):
                self.add_dependency(edge.src, edge.dst)
                self.remove_edge(edge)

    def add_order(self, src: nd.Node, dst: nd.Node) -> None:
        """Orders ``src`` before ``dst``: a token pair between two code nodes of one scope, an empty edge otherwise."""
        if isinstance(src, nd.CodeNode) and isinstance(dst, nd.CodeNode):
            scope = self.scope_dict()
            if scope[src] == scope[dst]:
                self.add_dependency(src, dst)
                return
        self.add_nedge(src, dst, mm.Memlet())

    def ordering_neighbors(self, node: nd.Node) -> tuple[list[nd.Node], list[nd.Node]]:
        """The nodes ordered before and after ``node`` by ordering edges alone: empty memlets, and tokens, resolved to
        the code node on the token's other side. A node that replaces ``node`` takes this order over through
        :meth:`carry_order`."""
        before: dict[nd.Node, None] = {}
        after: dict[nd.Node, None] = {}
        tokens = self.adjacent_tokens(node)
        for edge in self.in_edges(node):
            if edge.src in tokens:
                before.update((e.src, None) for e in self.in_edges(edge.src))
            elif edge.data.is_empty():
                before[edge.src] = None
        for edge in self.out_edges(node):
            if edge.dst in tokens:
                after.update((e.dst, None) for e in self.out_edges(edge.dst))
            elif edge.data.is_empty():
                after[edge.dst] = None
        return list(before), list(after)

    def carry_order(
        self,
        before: Sequence[nd.Node],
        after: Sequence[nd.Node],
        firsts: Sequence[nd.Node],
        lasts: Sequence[nd.Node],
    ) -> None:
        """Orders every node of ``before`` ahead of each of ``firsts`` and each of ``lasts`` ahead of every node of
        ``after`` (:meth:`add_order`), where no edge joins the pair yet: what a removed node's
        :meth:`ordering_neighbors` ordered, its replacements keep."""
        for src, dst in [*((b, f) for b in before for f in firsts), *((l, a) for l in lasts for a in after)]:
            if src in self._nodes and dst in self._nodes and src is not dst and not self.edges_between(src, dst):
                self.add_order(src, dst)

    def release_order(
        self, node: nd.Node
    ) -> tuple[list[tuple[nd.Node, nd.Node, mm.Memlet]], list[nd.Node], list[nd.Node]]:
        """Takes ``node`` out (:meth:`release_node`) and returns the order it carried, for :meth:`restore_order`: its
        ordering edges (empty memlets and token edges; the tokens stay in the state) and its
        :meth:`ordering_neighbors`."""
        before, after = self.ordering_neighbors(node)
        tokens = self.adjacent_tokens(node)
        edges = [
            (e.src, e.dst, e.data)
            for e in self.all_edges(node)
            if e.data.is_empty() or e.src in tokens or e.dst in tokens
        ]
        self.release_node(node)
        return edges, before, after

    def restore_order(
        self,
        node: nd.Node,
        order: tuple[list[tuple[nd.Node, nd.Node, mm.Memlet]], list[nd.Node], list[nd.Node]],
        firsts: Sequence[nd.Node],
        lasts: Sequence[nd.Node],
    ) -> None:
        """Gives the order :meth:`release_order` took from ``node`` to its replacements: its ordering edges, tokens
        included, move to ``firsts[0]`` and ``lasts[0]``, and the other replacements are ordered against the same
        neighbors (:meth:`carry_order`)."""
        edges, before, after = order
        for src, dst, memlet in edges:
            src, dst = (src, firsts[0]) if dst is node else (lasts[0], dst)
            # An empty edge the replacement already took with its data edges stays single
            if not (memlet.is_empty() and self.edges_between(src, dst)):
                self.add_edge(src, None, dst, None, memlet)
        self.carry_order(before, after, firsts[1:], lasts[1:])

    def keep_order_through(self, removed: Sequence[nd.Node]) -> None:
        """Before ``removed`` leave the state: order each live node before the live nodes it reached only through
        them, by empty edges (one predecessor or successor) or through one empty ``order_hub`` tasklet. Skips
        predecessors that are access nodes nothing live writes, successors that are access nodes nothing live reads, pairs
        another path already orders, and pairs that would cross a scope boundary.
        """
        gone = set(removed)
        reached: dict[nd.Node, OrderedSet] = {}
        for dead in removed:
            for edge in self.in_edges(dead):
                src = edge.src
                if src in gone or src in reached or self.unordered_access(src, gone, incoming=True):
                    continue
                found, seen = OrderedSet(), set()
                stack = [(e.dst, 0) for e in self.out_edges(src) if e.dst in gone]
                while stack:
                    node, level = stack.pop()
                    if (node, level) in seen:
                        continue
                    seen.add((node, level))
                    level += isinstance(node, nd.EntryNode) - isinstance(node, nd.ExitNode)
                    for e in self.out_edges(node):
                        if e.dst in gone:
                            stack.append((e.dst, level))
                        elif level == 0 and e.dst is not src and not self.unordered_access(e.dst, gone, incoming=False):
                            found.add(e.dst)
                found = self.not_reached_without(src, found, gone)
                if found:
                    reached[src] = found
        groups: dict[tuple, list[nd.Node]] = {}
        for src, found in reached.items():
            groups.setdefault(tuple(found), []).append(src)
        for found, sources in groups.items():
            if len(sources) == 1 or len(found) == 1:
                for src in sources:
                    for dst in found:
                        self.add_nedge(src, dst, mm.Memlet())
                continue
            hub = self.add_tasklet("order_hub", {}, {}, "")
            for src in sources:
                self.add_nedge(src, hub, mm.Memlet())
            for dst in found:
                self.add_nedge(hub, dst, mm.Memlet())

    def unordered_access(self, node: nd.Node, gone: set, incoming: bool) -> bool:
        """Whether ``node`` is an access node that, once ``gone`` leaves, nothing writes (``incoming``) or reads."""
        if not isinstance(node, nd.AccessNode):
            return False
        edges = self.in_edges(node) if incoming else self.out_edges(node)
        return all((e.src if incoming else e.dst) in gone for e in edges)

    def not_reached_without(self, src: nd.Node, targets: OrderedSet, gone: set) -> OrderedSet:
        """The ``targets`` no path from ``src`` that avoids the ``gone`` nodes reaches."""
        left = OrderedSet(targets)
        seen = {src}
        stack = [src]
        while stack and left:
            for edge in self.out_edges(stack.pop()):
                dst = edge.dst
                if dst in gone or dst in seen:
                    continue
                seen.add(dst)
                left.discard(dst)
                stack.append(dst)
        return left

    def detach_node(self, node):
        """Removes ``node``, its edges and its adjacent tokens, without keeping the order it carried (see
        :meth:`remove_node`). Removes the descriptor of a removed token with its last access: copies of a state (loop
        fission, unrolling) share token names."""
        if node not in self._nodes:
            return
        for token in self.adjacent_tokens(node):
            self.detach_node(token)
        self.release_node(node)
        if (
            self.sdfg is not None
            and isinstance(node, nd.AccessNode)
            and isinstance(self.sdfg.arrays.get(node.data), dt.NonMaterial)
        ):
            name = node.data
            if not any(
                isinstance(n, nd.AccessNode) and n.data == name for st in self.sdfg.states() for n in st.nodes()
            ):
                self.sdfg.remove_data(name, validate=False)

    def release_node(self, node: nd.Node) -> None:
        """Takes ``node`` and its edges out of the graph and the region tree, and nothing else: its descriptor stays."""
        self._clear_scopedict_cache()
        self.forget_bound_names()
        # A node already added to another state (and so re-parented) moved: nothing leaves the tree.
        owned = isinstance(node, nd.NestedSDFG) and node.sdfg is not None and node.sdfg.parent is self
        released = subtree_regions(node) if owned else []
        super().remove_node(node)
        unregister_regions(self, node, released)

    def move_contents_to(self, target: "SDFGState") -> None:
        """Moves every node and edge of this state into ``target`` of the same SDFG. A move removes nothing: tokens
        keep their descriptors, and no ordering is added (as :meth:`remove_node` adds for a removed node)."""
        edges = [(e.src, e.src_conn, e.dst, e.dst_conn, e.data) for e in self.edges()]
        moved = list(self.nodes())
        for node in moved:
            self.release_node(node)
        for node in moved:
            target.add_node(node)
        for edge in edges:
            target.add_edge(*edge)

    def splice_node(self, node: nd.Node) -> None:
        """Bypasses a node with only structural memlets or non-material token reads/writes.

        Semantic code-to-code ordering is recreated as token pairs; scope ordering remains structural.

        :param node: Node to bypass and remove.
        :raises NodeNotFoundError: If the node is not in the state.
        :raises ValueError: If the node has a self-loop or is a scope entry/exit node.
        :raises NotImplementedError: If incident edges carry material data or cannot form local token pairs.
        """
        validate_node_splicing(self, node)
        in_edges = list(self.in_edges(node))
        out_edges = list(self.out_edges(node))

        def is_token(candidate: nd.Node) -> bool:
            return isinstance(candidate, nd.AccessNode) and isinstance(
                self.sdfg.arrays.get(candidate.data), dt.NonMaterial
            )

        token_nodes = {node: None} if is_token(node) else {}
        if isinstance(node, nd.CodeNode):
            for edge in in_edges + out_edges:
                other = edge.src if edge.dst is node else edge.dst
                if is_token(other):
                    token_nodes[other] = None
        for token in token_nodes:
            if len(self.in_edges(token)) != 1 or len(self.out_edges(token)) != 1:
                raise NotImplementedError(f"Cannot splice malformed token '{token}'")

        def source(incoming):
            if incoming.src not in token_nodes:
                return incoming.src, incoming.src_conn
            return self.in_edges(incoming.src)[0].src, None

        def target(outgoing):
            if outgoing.dst not in token_nodes:
                return outgoing.dst, outgoing.dst_conn
            return self.out_edges(outgoing.dst)[0].dst, None

        def path_exists(src: nd.Node, dst: nd.Node) -> bool:
            if src is dst:
                return True
            visited = {}
            stack = [src]
            while stack:
                current = stack.pop()
                if current is node or current in visited:
                    continue
                if current is dst:
                    return True
                visited[current] = None
                stack.extend(edge.dst for edge in self.out_edges(current))
            return False

        unique_candidates = {}
        for incoming in in_edges:
            for outgoing in out_edges:
                src, src_conn = source(incoming)
                dst, dst_conn = target(outgoing)
                unique_candidates[src, src_conn, dst, dst_conn] = None
        candidates = [
            (src, src_conn, dst, dst_conn)
            for src, src_conn, dst, dst_conn in unique_candidates
            if not path_exists(src, dst)
        ]

        scope_caches = (
            self._scope_dict_toparent_cached,
            self._scope_dict_tochildren_cached,
            self._scope_tree_cached,
            self._scope_leaves_cached,
        )
        added_tokens = []
        original_edge_ids = dict.fromkeys(id(edge) for edge in self.edges())
        scope = self.scope_dict()
        try:
            for src, src_conn, dst, dst_conn in candidates:
                if isinstance(src, nd.CodeNode) and isinstance(dst, nd.CodeNode) and scope[src] == scope[dst]:
                    added_tokens.append(self.add_dependency(src, dst))
                else:
                    self.add_edge(src, src_conn, dst, dst_conn, mm.Memlet())
        except Exception:
            for token in reversed(added_tokens):
                self.detach_node(token)
            for edge in reversed(self.edges()):
                if id(edge) not in original_edge_ids and edge.dst not in added_tokens:
                    self.remove_edge(edge)
            (
                self._scope_dict_toparent_cached,
                self._scope_dict_tochildren_cached,
                self._scope_tree_cached,
                self._scope_leaves_cached,
            ) = scope_caches
            raise

        for token in token_nodes:
            if token is not node:
                self.detach_node(token)
        self.detach_node(node)

    def add_edge(self, u, u_connector, v, v_connector, memlet):
        if not isinstance(u, nd.Node):
            raise TypeError(f"Source node is not of type nd.Node (type: {str(type(u))})")
        if u_connector is not None and not isinstance(u_connector, str):
            raise TypeError(f"Source connector is not string (type: {str(type(u_connector))})")
        if not isinstance(v, nd.Node):
            raise TypeError("Destination node is not of type nd.Node (type: " + f"{str(type(v))})")
        if v_connector is not None and not isinstance(v_connector, str):
            raise TypeError(f"Destination connector is not string (type: {str(type(v_connector))})")
        if not isinstance(memlet, mm.Memlet):
            raise TypeError(f"Memlet is not of type Memlet (type: {str(type(memlet))})")

        # A library node with one fixed data connector per side (``Reduce``'s ``_in``/``_out``) is wired unnamed
        # where it declares none (main); bind such a data edge to that connector. An ordering token stays unnamed.
        is_token = self.sdfg is not None and isinstance(self.sdfg.arrays.get(memlet.data), dt.NonMaterial)
        if u_connector is None and not memlet.is_empty() and not is_token:
            u_connector = self.sole_fixed_connector(u, outgoing=True)
        if v_connector is None and not memlet.is_empty() and not is_token:
            v_connector = self.sole_fixed_connector(v, outgoing=False)
        if u_connector and isinstance(u, nd.AccessNode) and u_connector not in u.out_connectors:
            u.add_out_connector(u_connector, force=True)
        if v_connector and isinstance(v, nd.AccessNode) and v_connector not in v.in_connectors:
            v.add_in_connector(v_connector, force=True)

        self._clear_scopedict_cache()
        # A dynamic connector of a scope entry binds a name once connected
        if isinstance(v, nd.EntryNode):
            self.extend_bound_names(scoped=entry_bound_names(v))
        result = super().add_edge(u, u_connector, v, v_connector, memlet)
        memlet.try_initialize(self.sdfg, self, result)
        return result

    def sole_fixed_connector(self, node: nd.Node, outgoing: bool) -> str | None:
        """The one fixed data connector of a library node on one side, if it declares exactly that and it is unused."""
        name = getattr(node, "OUTPUT_CONNECTOR_NAME" if outgoing else "INPUT_CONNECTOR_NAME", None)
        connectors = node.out_connectors if outgoing else node.in_connectors
        if not isinstance(node, nd.LibraryNode) or name is None or list(connectors) != [name]:
            return None
        if node in self.nodes():
            used = [e.src_conn for e in self.out_edges(node)] if outgoing else [e.dst_conn for e in self.in_edges(node)]
            if name in used:
                return None
        return name

    def remove_edge(self, edge):
        self._clear_scopedict_cache()
        self.forget_bound_names()
        super().remove_edge(edge)

    def remove_edge_and_connectors(self, edge):
        self._clear_scopedict_cache()
        self.forget_bound_names()
        super().remove_edge(edge)
        if edge.src_conn in edge.src.out_connectors:
            edge.src.remove_out_connector(edge.src_conn)
        if edge.dst_conn in edge.dst.in_connectors:
            edge.dst.remove_in_connector(edge.dst_conn)

    def to_json(self, parent=None):
        # Create scope dictionary with a failsafe
        try:
            scope_dict = {k: sorted(v) for k, v in sorted(self.scope_children(return_ids=True).items())}
        except (RuntimeError, ValueError):
            scope_dict = {}

        # Try to initialize edges before serialization
        for edge in self.edges():
            edge.data.try_initialize(self.sdfg, self, edge)

        ret = {
            "type": type(self).__name__,
            "label": self.name,
            "id": parent.node_id(self) if parent is not None else None,
            "collapsed": self.is_collapsed,
            "scope_dict": scope_dict,
            "nodes": [n.to_json(self) for n in self.nodes()],
            "edges": [
                e.to_json(self) for e in sorted(self.edges(), key=lambda e: (e.src_conn or "", e.dst_conn or ""))
            ],
            "attributes": serialize.all_properties_to_json(self),
        }

        return ret

    @classmethod
    def from_json(cls, json_obj, context=None, pre_ret=None):
        """Loads the node properties, label and type into a dict.

        :param json_obj: The object containing information about this node.
                         NOTE: This may not be a string!
        :return: An SDFGState instance constructed from the passed data
        """
        context = context or {"sdfg": None}
        _type = json_obj["type"]
        if _type != cls.__name__:
            raise Exception("Class type mismatch")

        attrs = json_obj["attributes"]
        nodes = json_obj["nodes"]
        edges = json_obj["edges"]

        ret = (
            pre_ret if pre_ret is not None else SDFGState(label=json_obj["label"], sdfg=context["sdfg"], debuginfo=None)
        )

        rec_ci = {
            "sdfg": context["sdfg"],
            "sdfg_state": ret,
            "callback": context.get("callback"),
            "version": context.get("version"),
        }
        serialize.set_properties_from_json(ret, json_obj, rec_ci)

        for n in nodes:
            nret = serialize.from_json(n, context=rec_ci)
            ret.add_node(nret)

        # Connect using the edges
        for e in edges:
            eret = serialize.from_json(e, context=rec_ci)

            ret.add_edge(eret.src, eret.src_conn, eret.dst, eret.dst_conn, eret.data)

        # Fix potentially broken scopes
        for n in nodes:
            if isinstance(n, nd.MapExit):
                n.map = ret.entry_node(n).map
            elif isinstance(n, nd.ConsumeExit):
                n.consume = ret.entry_node(n).consume

        # Reinitialize memlets
        for edge in ret.edges():
            edge.data.try_initialize(context["sdfg"], ret, edge)

        return ret

    def _repr_html_(self):
        """HTML representation of a state, used mainly for Jupyter
        notebooks."""
        # Create dummy SDFG with this state as the only one
        from dace.sdfg import SDFG

        arrays = {n.data for n in self.data_nodes()}
        sdfg = SDFG(self.label)
        sdfg._arrays = dace.sdfg.NestedDict({k: self.sdfg.arrays[k] for k in arrays})
        sdfg.add_node(self)

        return sdfg._repr_html_()

    def __deepcopy__(self, memo):
        result: SDFGState = ControlFlowBlock.__deepcopy__(self, memo)

        for node in result.nodes():
            if isinstance(node, nd.NestedSDFG):
                try:
                    node.sdfg.parent = result
                except AttributeError:
                    # NOTE: There are cases where a NestedSDFG does not have `sdfg` attribute.
                    # TODO: Investigate why this happens.
                    pass
        return result

    def sdfg_symbols(self) -> dict[str, dtypes.typeclass]:
        """
        Returns the symbols of the SDFG this state belongs to: its own symbols, the free symbols
        of its data descriptors and the interstate assignments (:func:`sdfg_scope_symbols`). The
        same for every state of that SDFG, and the expensive part of
        ``symbols_defined_at_state()``, which is why it can be resolved separately.

        :return: A dictionary mapping symbol names to their types.
        """
        return sdfg_scope_symbols(self.sdfg)

    def _apply_edges_leading_to(
        self, graph: "ControlFlowRegion", block: "ControlFlowBlock", symbols: dict[str, dtypes.typeclass]
    ) -> list[dict[str, dtypes.typeclass]]:
        """Adds to ``symbols`` what the inter-state edges leading to ``block`` define, walking them all.

        :return: The updates, in the order they were applied.
        """
        sdfg = self.sdfg
        updates: list[dict[str, dtypes.typeclass]] = []
        try:
            graph.start_block
            edges = graph.edge_bfs(block, reverse=True)
        except ValueError:
            # Cannot determine starting block (possibly some inter-state edges do not yet exist)
            edges = graph.edges()
        edges = list(edges)
        for e in edges:
            update = e.data.new_symbols(sdfg, symbols)
            symbols.update(update)
            updates.append(update)
        # The walk runs from the block backwards, so an assignment that reads a symbol an earlier edge
        # defines (``cjind = start`` after ``start = A[i]``) was inferred before that symbol had a type.
        # Infer the ones left untyped again, in program order, now that every edge has been seen.
        if any(v is None for update in updates for v in update.values()):
            for e in reversed(edges):
                retyped = {
                    k: v
                    for k, v in e.data.new_symbols(sdfg, symbols).items()
                    if v is not None and symbols.get(k) is None
                }
                symbols.update(retyped)
                updates.append(retyped)
        return updates

    def _apply_shared_walk(
        self,
        graph: "ControlFlowRegion",
        block: "ControlFlowBlock",
        symbols: dict[str, dtypes.typeclass],
        region_updates: dict,
    ) -> None:
        """Adds to ``symbols`` what the inter-state edges leading to ``block`` define, sharing the walk with the blocks
        before it: a block behind one edge extends what its predecessor resolved, so a region of ``B`` blocks visited in
        order costs ``B`` edges, not ``B ** 2``. As in the full walk, the assignment farthest from ``block`` wins.

        :param region_updates: See :meth:`symbols_defined_at_state`. A predecessor with one successor hands its entry
                               over, which keeps one table per region instead of one per block.
        """
        if isinstance(graph, ConditionalBlock):  # Its branches are alternatives, with no edges between them
            return
        chain, known, seen = [], block, {block}
        while (graph, known) not in region_updates:
            edges = graph.in_edges(known)
            if len(edges) != 1 or edges[0].src in seen:
                break
            chain.append(edges[0])
            known = edges[0].src
            seen.add(known)
        if (graph, known) in region_updates:
            resolved = {k: v for update in region_updates[(graph, known)] for k, v in update.items()}
            if graph.out_degree(known) == 1 and known is not block:
                del region_updates[(graph, known)]
        elif graph.in_degree(known) == 0:
            resolved = {}
        else:
            resolved = {}
            for update in self._apply_edges_leading_to(graph, known, symbols):
                resolved.update(update)
        symbols.update(resolved)
        for edge in reversed(chain):
            for name, dtype in edge.data.new_symbols(self.sdfg, symbols).items():
                if resolved.get(name) is None:
                    resolved[name] = symbols[name] = dtype
        region_updates[(graph, block)] = [resolved]

    def symbols_defined_at_state(
        self,
        *,
        sdfg_symbols: dict[str, dtypes.typeclass] | None = None,
        region_updates: dict[tuple["ControlFlowBlock", Optional["ControlFlowBlock"]], list[dict[str, dtypes.typeclass]]]
        | None = None,
    ) -> dict[str, dtypes.typeclass]:
        """
        Returns the symbols available to every node of this state, i.e. the part of
        ``symbols_defined_at()`` that does not depend on the node: the symbols of the SDFG, the
        ones defined on the inter-state edges and the ones the enclosing control flow regions
        define.

        :param sdfg_symbols: The result of ``sdfg_symbols()``, for callers that resolve several
                             states of one SDFG; it is computed here if not given. Never mutated.
        :param region_updates: An optional cache, shared by callers that resolve several states of one SDFG, of the
                               symbol updates that each enclosing control flow region defines (keyed by the region
                               and None) and of those of the inter-state edges leading to each enclosing block (keyed
                               by its region and the block). They only depend on the blocks around them, so they are
                               computed once and replayed for the other states.
        :return: A dictionary mapping symbol names to their types.
        """
        from dace.sdfg.sdfg import SDFG

        sdfg: SDFG = self.sdfg

        symbols = collections.OrderedDict(self.sdfg_symbols() if sdfg_symbols is None else sdfg_symbols)

        # The blocks from this state up to the SDFG, each one nested in the next
        path = [self]
        while path[-1] is not sdfg and path[-1].parent_graph is not None:
            path.append(path[-1].parent_graph)

        # From the outermost region inward, add the symbols each control flow region defines and the ones of the
        # inter-state edges along the paths to the block of the path it contains
        for graph, block in reversed(list(zip(path[1:], path[:-1]))):
            # The symbols the region defines only depend on the regions around it
            if graph is not sdfg:
                cached = region_updates.get((graph, None)) if region_updates is not None else None
                if cached is None:
                    cached = {k: v for k, v in graph.new_symbols(symbols).items() if v is not None}
                    if region_updates is not None:
                        region_updates[(graph, None)] = [cached]
                    symbols.update(cached)
                else:
                    # Replaying the same updates in the same order yields the same symbols (and order)
                    for update in cached:
                        symbols.update(update)

            # The symbols of the inter-state edges leading to the block only depend on the block
            if region_updates is None:
                self._apply_edges_leading_to(graph, block, symbols)
            else:
                self._apply_shared_walk(graph, block, symbols, region_updates)

        return symbols

    def symbols_defined_at(
        self,
        node: nd.Node,
        scope_symbols: dict[str, dtypes.typeclass] | None = None,
        *,
        state_symbols: dict[str, dtypes.typeclass] | None = None,
    ) -> dict[str, dtypes.typeclass]:
        """
        Returns all symbols available to a given node.
        The symbols a node can access are a combination of the global SDFG
        symbols, symbols defined in inter-state paths to its state,
        and symbols defined in scope entries in the path to this node.

        :param node: The given node.
        :param scope_symbols: ``sdfg_symbols()`` when the caller already holds it for a pass that does
                              not change symbols, descriptors or interstate edges. Never mutated.
        :param state_symbols: The result of ``symbols_defined_at_state()`` of this state, for
                              callers that resolve many nodes while the SDFG does not change; it is
                              computed here if not given.
        :return: A dictionary mapping symbol names to their types.
        """
        from dace.sdfg.sdfg import SDFG

        if node is None:
            return collections.OrderedDict()

        sdfg: SDFG = self.sdfg

        if state_symbols is None:
            state_symbols = self.symbols_defined_at_state(sdfg_symbols=scope_symbols)
        symbols = collections.OrderedDict(state_symbols)

        # Find scopes this node is situated in. The cached scope dict is read in place: ``scope_dict()`` copies it
        sdict = self._scope_dict_toparent_cached
        if sdict is None:
            sdict = self.scope_dict()
        scope_list = []
        seen = {id(node)}
        curnode = node
        while sdict[curnode] is not None:
            curnode = sdict[curnode]
            # A scope chain is a path to the top of the state, so revisiting a node means the
            # scope structure is cyclic -- a malformed graph some transformation produced. Without
            # this the walk appends forever: the SDFG stops changing while memory grows without
            # bound, which reads as a hang rather than as the invalid graph it is.
            if id(curnode) in seen:
                raise ValueError(
                    f'Cyclic scope structure in state "{self.label}": node {curnode} is its own '
                    f"ancestor on the scope path from {node}. The state is malformed."
                )
            seen.add(id(curnode))
            scope_list.append(curnode)

        # Add the scope symbols top-down
        for scope_node in reversed(scope_list):
            symbols.update(scope_node.new_symbols(sdfg, self, symbols))

        return symbols

    # Dynamic SDFG creation API
    ##############################
    def add_read(self, array_or_stream_name: str, debuginfo: dtypes.DebugInfo | None = None) -> nd.AccessNode:
        """
        Adds an access node to this SDFG state (alias of ``add_access``).

        :param array_or_stream_name: The name of the array/stream.
        :param debuginfo: Source line information for this access node.
        :return: An array access node.
        :see: add_access
        """
        return self.add_access(array_or_stream_name, debuginfo=debuginfo)

    def add_write(self, array_or_stream_name: str, debuginfo: dtypes.DebugInfo | None = None) -> nd.AccessNode:
        """
        Adds an access node to this SDFG state (alias of ``add_access``).

        :param array_or_stream_name: The name of the array/stream.
        :param debuginfo: Source line information for this access node.
        :return: An array access node.
        :see: add_access
        """
        return self.add_access(array_or_stream_name, debuginfo=debuginfo)

    def add_access(self, array_or_stream_name: str, debuginfo: dtypes.DebugInfo | None = None) -> nd.AccessNode:
        """Adds an access node to this SDFG state.

        :param array_or_stream_name: The name of the array/stream.
        :param debuginfo: Source line information for this access node.
        :return: An array access node.
        """
        debuginfo = _get_debug_info(debuginfo or self._default_lineinfo)
        node = nd.AccessNode(array_or_stream_name, debuginfo=debuginfo)
        self.add_node(node)
        return node

    def add_dependency(self, src: nd.CodeNode, dst: nd.CodeNode) -> nd.AccessNode:
        """Orders two code nodes through a fresh non-material token pair.

        The token has one incoming write from ``src`` and one outgoing read by ``dst``. Both endpoints must belong to
        this state and the same dataflow scope.

        :param src: Code node that must execute first.
        :param dst: Code node that must execute second.
        :return: The fresh access node for the ordering token.
        :raises ValueError: If the endpoints belong to different dataflow scopes.
        """
        scope = self.scope_dict()
        if scope[src] != scope[dst]:
            raise ValueError("Dependency tokens cannot cross scope boundaries")

        index = 0
        while not self.sdfg.is_name_free(token_name := f"__dep_{index}"):
            index += 1
        token = None
        try:
            self.sdfg.add_datadesc(token_name, dt.Token())
            token = self.add_access(token_name)
            self.add_edge(src, None, token, None, mm.Memlet(data=token_name, subset=sbs.Range([(0, 0, 1)]), volume=1))
            self.add_edge(token, None, dst, None, mm.Memlet(data=token_name, subset=sbs.Range([(0, 0, 1)]), volume=1))
        except Exception:
            if token is not None:
                self.detach_node(token)
            self.sdfg.remove_data(token_name, validate=False)
            raise
        return token

    def add_tasklet(
        self,
        name: str,
        inputs: AbstractSet[str] | Mapping[str, dtypes.typeclass | None],
        outputs: AbstractSet[str] | Mapping[str, dtypes.typeclass | None],
        code: str,
        language: dtypes.Language = dtypes.Language.Python,
        state_fields: list[str] | None = None,
        code_global: str = "",
        code_init: str = "",
        code_exit: str = "",
        location: dict = None,
        side_effects: bool | None = None,
        debuginfo: dtypes.DebugInfo | None = None,
    ):
        """Adds a tasklet to the SDFG state."""
        debuginfo = _get_debug_info(debuginfo or self._default_lineinfo)

        # Make dictionary of autodetect connector types from set, sorted: set order follows PYTHONHASHSEED
        if isinstance(inputs, (set, frozenset)):
            inputs = sorted(inputs)
        if isinstance(outputs, (set, frozenset)):
            outputs = sorted(outputs)
        if isinstance(inputs, (list, collections.abc.KeysView, collections.abc.Set)):
            inputs = dict.fromkeys(inputs)
        if isinstance(outputs, (list, collections.abc.KeysView, collections.abc.Set)):
            outputs = dict.fromkeys(outputs)

        tasklet = nd.Tasklet(
            name,
            inputs,
            outputs,
            code,
            language,
            state_fields=state_fields,
            code_global=code_global,
            code_init=code_init,
            code_exit=code_exit,
            location=location,
            side_effects=side_effects,
            debuginfo=debuginfo,
        )
        self.add_node(tasklet)
        return tasklet

    def add_nested_sdfg(
        self,
        sdfg: Optional["SDFG"],
        inputs: set[str] | dict[str, dtypes.typeclass],
        outputs: set[str] | dict[str, dtypes.typeclass],
        symbol_mapping: dict[str, Any] = None,
        name=None,
        location: dict[str, symbolic.SymbolicType] | None = None,
        debuginfo: dtypes.DebugInfo | None = None,
        external_path: str | None = None,
        bound_inside: AbstractSet[str] = frozenset(),
        defined_symbols: dict[str, dt.Data] | None = None,
    ):
        """
        Adds a nested SDFG to the SDFG state.

        :param sdfg: The SDFG to nest. Can be None if ``external_path`` is provided.
        :param inputs: Input connectors of the nested SDFG. Can be a set of connector names
                       (types will be auto-detected) or a dict mapping connector names to data types.
        :param outputs: Output connectors of the nested SDFG. Can be a set of connector names
                        (types will be auto-detected) or a dict mapping connector names to data types.
        :param symbol_mapping: A dictionary mapping nested SDFG symbol names to expressions in the
                               parent SDFG's scope. It is stored on the node as given, and free symbols
                               of the nested SDFG without an entry are mapped to themselves. Entries that
                               map a symbol to a parent symbol are folded into the nested SDFG when it is
                               integrated (see ``dace.sdfg.dealias.fold_symbol_mapping``).
        :param name: Name of the nested SDFG node. If None, uses the nested SDFG's label.
        :param location: Execution location descriptor for the nested SDFG.
        :param debuginfo: Debug information for the nested SDFG node.
        :param external_path: Path to an external SDFG file. Used when ``sdfg`` parameter is None.
        :param bound_inside: Free symbols of the nested SDFG that the caller binds inside it next (e.g., by moving
                             a loop in); they are neither mapped nor declared.
        :param defined_symbols: The result of ``self.defined_symbols()``, for callers that add
                                many nested SDFGs to one state while the SDFG does not change;
                                it is computed here if not given.
        :return: The created NestedSDFG node.
        :raises ValueError: If neither sdfg nor external_path is provided.
        :note: Once the node's edges are connected, call ``NestedSDFG.integrate_into_parent()`` on the returned
               node. Integration makes the connectors' descriptors those of the parent's containers, as a valid
               SDFG requires (see ``dace.sdfg.dealias.integrate_nested_sdfg``).
        """
        if name is None:
            name = sdfg.label
        debuginfo = _get_debug_info(debuginfo or self._default_lineinfo)

        if sdfg is None and external_path is None:
            raise ValueError("Neither an SDFG nor an external SDFG path has been provided")

        if sdfg is not None:
            sdfg.parent = self
            sdfg.parent_sdfg = self.sdfg

        # Make dictionary of autodetect connector types from set, sorted: set order follows PYTHONHASHSEED
        if isinstance(inputs, (set, frozenset)):
            inputs = sorted(inputs)
        if isinstance(outputs, (set, frozenset)):
            outputs = sorted(outputs)
        if isinstance(inputs, (list, collections.abc.KeysView, collections.abc.Set)):
            inputs = dict.fromkeys(inputs)
        if isinstance(outputs, (list, collections.abc.KeysView, collections.abc.Set)):
            outputs = dict.fromkeys(outputs)

        s = nd.NestedSDFG(
            name,
            sdfg,
            inputs,
            outputs,
            symbol_mapping=symbol_mapping,
            location=location,
            debuginfo=debuginfo,
            path=external_path,
        )
        self.add_node(s)

        if sdfg is not None:
            sdfg.parent_nsdfg_node = s

            # Free symbols without an entry are the parent's symbols of the same name; NoneSymbol is an
            # optional-array marker, not a runtime symbol.
            symbol_mapping = dict(symbol_mapping or {})
            for fs in sdfg.free_symbols - bound_inside - {"NoneSymbol"}:
                symbol_mapping.setdefault(fs, fs)
            # A declared symbol a constant pins (``specialize``) is not free, but still the parent's symbol
            for cst in sdfg.symbols.keys() & sdfg.constants_prop.keys():
                symbol_mapping.setdefault(cst, cst)
            s.symbol_mapping = symbol_mapping

            # Add new global symbols to nested SDFG
            undeclared = [(sym, symval) for sym, symval in s.symbol_mapping.items() if sym not in sdfg.symbols]
            if undeclared:
                if defined_symbols is None:
                    wanted = {
                        str(free)
                        for sym, value in undeclared
                        for free in symbolic.pystr_to_symbolic(value).free_symbols
                    }
                    defined_symbols = self._enclosing_iterator_symbols(wanted)
                if defined_symbols is None:
                    defined_symbols = self._defined_symbols_for_nesting()
                for sym, symval in undeclared:
                    sdfg.add_symbol(sym, infer_expr_type(symval, defined_symbols) or symbolic.DEFAULT_SYMBOL_TYPE)

        return s

    def _enclosing_iterator_symbols(self, names: set[str]) -> dict[str, dt.Data] | None:
        """:meth:`defined_symbols` when ``names`` are all iterators of the loops around this state whose headers read
        declared symbols and outer iterators only, else ``None``. It answers those from the loops alone, where the
        full walk visits every region of the SDFG (a loop-body nesting asks for nothing else).
        """
        # Avoid cyclic import
        from dace.transformation.passes.analysis import loop_analysis

        sdfg = self.sdfg
        chain: list[LoopRegion] = []
        region = self.parent_graph
        while region is not None and region is not sdfg:
            if isinstance(region, LoopRegion):
                chain.append(region)
            region = region.parent_graph
        if not names <= {loop.loop_variable for loop in chain}:
            return None
        defined = dict(sdfg.symbols)
        for loop in reversed(chain):
            if not loop_analysis.loop_header_names(loop) <= defined.keys() | sdfg.arrays.keys():
                return None
            defined.update((k, v) for k, v in loop.new_symbols(defined).items() if v is not None)
        return defined

    def _defined_symbols_for_nesting(self) -> dict[str, dt.Data]:
        """:meth:`defined_symbols` of this state, memoized for the library expansions of one
        :meth:`~dace.sdfg.SDFG.expand_library_nodes` sweep.

        The walk covers the whole parent SDFG, and an expansion only adds nodes inside a state, so every expansion in
        the state would otherwise repeat it. A symbol an expansion declares in the parent SDFG asks again.
        """
        if self.sdfg is None:
            return {}
        memo = self.sdfg._expansion_symbols
        if memo is None:
            return self.defined_symbols()
        cached = memo.get(self)
        if cached is None or cached[0] != len(self.sdfg.symbols):
            cached = memo[self] = (len(self.sdfg.symbols), self.defined_symbols())
        return cached[1]

    def add_map(
        self,
        name,
        ndrange: MapRanges,
        schedule=dtypes.ScheduleType.Default,
        unroll=False,
        debuginfo: dtypes.DebugInfo | None = None,
    ) -> tuple[nd.MapEntry, nd.MapExit]:
        """Adds a map entry and map exit.

        :param name:      Map label
        :param ndrange:   Mapping between range variable names and their
                          subsets (parsed from strings)
        :param schedule:  Map schedule type
        :param unroll:    True if should unroll the map in code generation

        :return: (map_entry, map_exit) node 2-tuple
        """
        debuginfo = _get_debug_info(debuginfo or self._default_lineinfo)
        map = nd.Map(name, *_make_iterators(ndrange), schedule=schedule, unroll=unroll, debuginfo=debuginfo)
        map_entry = nd.MapEntry(map)
        map_exit = nd.MapExit(map)
        self.add_nodes_from([map_entry, map_exit])
        return map_entry, map_exit

    def add_consume(
        self,
        name,
        elements: tuple[str, str],
        condition: str = None,
        schedule=dtypes.ScheduleType.Default,
        chunksize=1,
        debuginfo: dtypes.DebugInfo | None = None,
        language=dtypes.Language.Python,
    ) -> tuple[nd.ConsumeEntry, nd.ConsumeExit]:
        """Adds consume entry and consume exit nodes.

        :param name:      Label
        :param elements:  A 2-tuple signifying the processing element
                          index and number of total processing elements
        :param condition: Quiescence condition to finish consuming, or
                          None (by default) to consume until the stream
                          is empty for the first time. If false, will
                          consume forever.
        :param schedule:  Consume schedule type.
        :param chunksize: Maximal number of elements to consume at a time.
        :param debuginfo: Source code line information for debugging.
        :param language:  Code language for ``condition``.

        :return: (consume_entry, consume_exit) node 2-tuple
        """
        if len(elements) != 2:
            raise TypeError("Elements must be a 2-tuple of (PE_index, num_PEs)")
        pe_tuple = (elements[0], SymbolicProperty.from_string(elements[1]))

        debuginfo = _get_debug_info(debuginfo or self._default_lineinfo)
        if condition is not None:
            condition = CodeBlock(condition, language)
        consume = nd.Consume(name, pe_tuple, condition, schedule, chunksize, debuginfo=debuginfo)
        entry = nd.ConsumeEntry(consume)
        exit = nd.ConsumeExit(consume)

        self.add_nodes_from([entry, exit])
        return entry, exit

    def add_mapped_tasklet(
        self,
        name: str,
        map_ranges: MapRanges,
        inputs: dict[str, mm.Memlet],
        code: str,
        outputs: dict[str, mm.Memlet],
        schedule=dtypes.ScheduleType.Default,
        unroll_map=False,
        location=None,
        language=dtypes.Language.Python,
        debuginfo: dtypes.DebugInfo | None = None,
        external_edges=False,
        input_nodes: dict[str, nd.AccessNode] | list[nd.AccessNode] | set[nd.AccessNode] | None = None,
        output_nodes: dict[str, nd.AccessNode] | list[nd.AccessNode] | set[nd.AccessNode] | None = None,
        propagate=True,
    ) -> tuple[nd.Tasklet, nd.MapEntry, nd.MapExit]:
        """Convenience function that adds a map entry, tasklet, map exit,
        and the respective edges to external arrays.

        :param name:       Tasklet (and wrapping map) name
        :param map_ranges: Mapping between variable names and their
                           subsets
        :param inputs:     Mapping between input local variable names and
                           their memlets
        :param code:       Code (written in `language`)
        :param outputs:    Mapping between output local variable names and
                           their memlets
        :param schedule:   Map schedule
        :param unroll_map: True if map should be unrolled in code
                           generation
        :param location:   Execution location indicator.
        :param language:   Programming language in which the code is
                           written
        :param debuginfo:  Source line information
        :param external_edges: Create external access nodes and connect
                               them with memlets automatically
        :param input_nodes: Mapping between data names and corresponding
                            input nodes to link to, if external_edges is
                            True.
        :param output_nodes: Mapping between data names and corresponding
                             output nodes to link to, if external_edges is
                             True.
        :param propagate: If True, computes outer memlets via propagation.
                          False will run faster but the SDFG may not be
                          semantically correct.
        :return: tuple of (tasklet, map_entry, map_exit)
        """
        map_name = name + "_map"
        debuginfo = _get_debug_info(debuginfo or self._default_lineinfo)

        # Create appropriate dictionaries from inputs
        tinputs = {k: None for k, v in inputs.items()}
        toutputs = {k: None for k, v in outputs.items()}

        if isinstance(input_nodes, (list, collections.abc.Set)):
            input_nodes = {input_node.data: input_node for input_node in input_nodes}
        if isinstance(output_nodes, (list, collections.abc.Set)):
            output_nodes = {output_node.data: output_node for output_node in output_nodes}

        tasklet = nd.Tasklet(
            name,
            tinputs,
            toutputs,
            code,
            language=language,
            location=location,
            debuginfo=debuginfo,
        )
        map = nd.Map(map_name, *_make_iterators(map_ranges), schedule=schedule, unroll=unroll_map, debuginfo=debuginfo)
        map_entry = nd.MapEntry(map)
        map_exit = nd.MapExit(map)
        self.add_nodes_from([map_entry, tasklet, map_exit])

        # Create access nodes
        inpdict = {}
        outdict = {}
        if external_edges:
            input_nodes = input_nodes or {}
            output_nodes = output_nodes or {}
            input_data = dtypes.deduplicate([memlet.data for memlet in inputs.values()])
            output_data = dtypes.deduplicate([memlet.data for memlet in outputs.values()])
            for inp in sorted(input_data):
                if inp in input_nodes:
                    inpdict[inp] = input_nodes[inp]
                else:
                    inpdict[inp] = self.add_read(inp)
            for out in sorted(output_data):
                if out in output_nodes:
                    outdict[out] = output_nodes[out]
                else:
                    outdict[out] = self.add_write(out)

        edges: list[Edge[dace.Memlet]] = []

        # Connect inputs from map to tasklet
        tomemlet = {}
        for name, memlet in sorted(inputs.items()):
            # Set memlet local name
            memlet.name = name
            # Add internal memlet edge
            edges.append(self.add_edge(map_entry, None, tasklet, name, memlet))
            tomemlet[memlet.data] = memlet

        # If there are no inputs, add empty memlet
        if len(inputs) == 0:
            self.add_edge(map_entry, None, tasklet, None, mm.Memlet())

        # Every edge below propagates through this one scope: resolve its symbols once
        symbols = SymbolResolver()

        if external_edges:
            for inp, inpnode in sorted(inpdict.items()):
                # Add external edge
                if propagate:
                    outer_memlet = sdprop.propagate_memlet(self, tomemlet[inp], map_entry, True, symbols=symbols)
                else:
                    outer_memlet = tomemlet[inp]
                edges.append(self.add_edge(inpnode, None, map_entry, "IN_" + inp, outer_memlet))

                # Add connectors to internal edges
                for e in self.out_edges(map_entry):
                    if e.data.data == inp:
                        e._src_conn = "OUT_" + inp

                # Add connectors to map entry
                map_entry.add_in_connector("IN_" + inp)
                map_entry.add_out_connector("OUT_" + inp)

        # Connect outputs from tasklet to map
        tomemlet = {}
        for name, memlet in sorted(outputs.items()):
            # Set memlet local name
            memlet.name = name
            # Add internal memlet edge
            edges.append(self.add_edge(tasklet, name, map_exit, None, memlet))
            tomemlet[memlet.data] = memlet

        # If there are no outputs, add empty memlet
        if len(outputs) == 0:
            self.add_edge(tasklet, None, map_exit, None, mm.Memlet())

        if external_edges:
            for out, outnode in sorted(outdict.items()):
                # Add external edge
                if propagate:
                    outer_memlet = sdprop.propagate_memlet(self, tomemlet[out], map_exit, True, symbols=symbols)
                else:
                    outer_memlet = tomemlet[out]
                edges.append(self.add_edge(map_exit, "OUT_" + out, outnode, None, outer_memlet))

                # Add connectors to internal edges
                for e in self.in_edges(map_exit):
                    if e.data.data == out:
                        e._dst_conn = "IN_" + out

                # Add connectors to map entry
                map_exit.add_in_connector("IN_" + out)
                map_exit.add_out_connector("OUT_" + out)

        # Try to initialize memlets
        for edge in edges:
            edge.data.try_initialize(self.sdfg, self, edge)

        return tasklet, map_entry, map_exit

    def add_reduce(
        self,
        wcr,
        axes,
        identity=None,
        schedule=dtypes.ScheduleType.Default,
        debuginfo: dtypes.DebugInfo | None = None,
    ) -> "dace.libraries.standard.Reduce":
        """Adds a reduction node.

        :param wcr: A lambda function representing the reduction operation
        :param axes: A tuple of axes to reduce the input memlet from, or
                     None for all axes
        :param identity: If not None, initializes output memlet values
                             with this value
        :param schedule: Reduction schedule type

        :return: A Reduce node
        """
        import dace.libraries.standard as stdlib  # Avoid import loop

        debuginfo = _get_debug_info(debuginfo or self._default_lineinfo)
        result = stdlib.Reduce("Reduce", wcr, axes, identity, schedule=schedule, debuginfo=debuginfo)
        self.add_node(result)
        return result

    def add_edge_pair(
        self,
        scope_node,
        internal_node,
        external_node,
        internal_memlet,
        external_memlet=None,
        scope_connector=None,
        internal_connector=None,
        external_connector=None,
        symbols: Optional["SymbolResolver"] = None,
    ):
        """Adds two edges around a scope node (e.g., map entry, consume
        exit).

        The internal memlet (connecting to the internal node) has to be
        specified. If external_memlet (i.e., connecting to the node out
        of the scope) is not specified, it is propagated automatically
        using internal_memlet and the scope.

        :param scope_node: A scope node (for example, map exit) to add
                           edges around.
        :param internal_node: The node within the scope to connect to. If
                              `scope_node` is an entry node, this means
                              the node connected to the outgoing edge,
                              else incoming.
        :param external_node: The node out of the scope to connect to.
        :param internal_memlet: The memlet on the edge to/from
                                internal_node.
        :param external_memlet: The memlet on the edge to/from
                                external_node (optional, will propagate
                                internal_memlet if not specified).
        :param scope_connector: A scope connector name (or a unique
                                number if not specified).
        :param internal_connector: The connector on internal_node to
                                   connect to.
        :param external_connector: The connector on external_node to
                                   connect to.
        :param symbols: The ``SymbolResolver`` to propagate with, for a caller adding many edge pairs
                        while the SDFG's symbols, descriptors and control flow stay unchanged.
        :return: A 2-tuple representing the (internal, external) edges.
        """
        if not isinstance(scope_node, (nd.EntryNode, nd.ExitNode)):
            raise ValueError("scope_node is not a scope entry/exit")

        # Autodetermine scope connector ID
        if scope_connector is None:
            # Pick out numbered connectors that do not lead into the scope range
            conn_id = 1
            for conn in scope_node.in_connectors.keys() | scope_node.out_connectors.keys():
                if conn.startswith("IN_") or conn.startswith("OUT_"):
                    conn_name = conn[conn.find("_") + 1 :]
                    try:
                        cid = int(conn_name)
                        if cid >= conn_id:
                            conn_id = cid + 1
                    except (TypeError, ValueError):
                        pass
            scope_connector = str(conn_id)

        # Add connectors
        scope_node.add_in_connector("IN_" + scope_connector)
        scope_node.add_out_connector("OUT_" + scope_connector)
        ##########################

        # Add internal edge
        if isinstance(scope_node, nd.EntryNode):
            iedge = self.add_edge(
                scope_node,
                "OUT_" + scope_connector,
                internal_node,
                internal_connector,
                internal_memlet,
            )
        else:
            iedge = self.add_edge(
                internal_node,
                internal_connector,
                scope_node,
                "IN_" + scope_connector,
                internal_memlet,
            )

        # Add external edge
        if external_memlet is None:
            # If undefined, propagate
            external_memlet = sdprop.propagate_memlet(self, internal_memlet, scope_node, True, symbols=symbols)

        if isinstance(scope_node, nd.EntryNode):
            eedge = self.add_edge(
                external_node,
                external_connector,
                scope_node,
                "IN_" + scope_connector,
                external_memlet,
            )
        else:
            eedge = self.add_edge(
                scope_node,
                "OUT_" + scope_connector,
                external_node,
                external_connector,
                external_memlet,
            )

        # Try to initialize memlets
        iedge.data.try_initialize(self.sdfg, self, iedge)
        eedge.data.try_initialize(self.sdfg, self, eedge)

        return (iedge, eedge)

    def add_memlet_path(self, *path_nodes, memlet=None, src_conn=None, dst_conn=None, propagate=True):
        """
        Adds a path of memlet edges between the given nodes, propagating
        from the given innermost memlet.

        :param path_nodes: Nodes participating in the path (in the given order).
        :param memlet: (mandatory) The memlet at the innermost scope
                       (e.g., the incoming memlet to a tasklet (last
                       node), or an outgoing memlet from an array
                       (first node), followed by scope exits).
        :param src_conn: Connector at the beginning of the path.
        :param dst_conn: Connector at the end of the path.
        """
        if memlet is None:
            raise TypeError("Innermost memlet cannot be None")
        if len(path_nodes) < 2:
            raise ValueError("Memlet path must consist of at least 2 nodes")

        src_node = path_nodes[0]
        dst_node = path_nodes[-1]
        if isinstance(memlet, mm.Memlet) and not memlet.is_empty():
            src_conn = src_conn if src_conn is not None else self.sole_fixed_connector(src_node, outgoing=True)
            dst_conn = dst_conn if dst_conn is not None else self.sole_fixed_connector(dst_node, outgoing=False)

        # Add edges first so that scopes can be understood
        edges = [
            self.add_edge(path_nodes[i], None, path_nodes[i + 1], None, mm.Memlet()) for i in range(len(path_nodes) - 1)
        ]

        if not isinstance(memlet, mm.Memlet):
            raise TypeError(f"Expected Memlet, got: {type(memlet).__name__}")

        if any(isinstance(n, nd.EntryNode) for n in path_nodes):
            propagate_forward = False
        else:  # dst node's scope is higher than src node, propagate out
            propagate_forward = True

        # Innermost edge memlet
        cur_memlet = memlet

        cur_memlet._is_data_src = isinstance(src_node, nd.AccessNode) and src_node.data == cur_memlet.data

        # Verify that connectors exist
        if (
            not memlet.is_empty()
            and isinstance(edges[0].src, nd.CodeNode)
            and not isinstance(edges[0].src, nd.LibraryNode)
            and (src_conn is None or src_conn not in edges[0].src.out_connectors)
        ):
            raise ValueError(f"Output connector {src_conn} does not exist in {edges[0].src.label}")
        if (
            not memlet.is_empty()
            and isinstance(edges[-1].dst, nd.CodeNode)
            and not isinstance(edges[-1].dst, nd.LibraryNode)
            and (dst_conn is None or dst_conn not in edges[-1].dst.in_connectors)
        ):
            raise ValueError(f"Input connector {dst_conn} does not exist in {edges[-1].dst.label}")

        path = edges if propagate_forward else reversed(edges)
        last_conn = None
        # Adding the path leaves the facts unchanged, so one resolver propagates through every scope
        symbols = SymbolResolver()
        # Propagate and add edges
        for i, edge in enumerate(path):
            # Figure out source and destination connectors
            if propagate_forward:
                next_conn = edge.dst.next_connector(memlet.data)
                sconn = src_conn if i == 0 else "OUT_" + last_conn
                dconn = dst_conn if i == len(edges) - 1 else "IN_" + next_conn
            else:
                next_conn = edge.src.next_connector(memlet.data)
                sconn = src_conn if i == len(edges) - 1 else "OUT_" + next_conn
                dconn = dst_conn if i == 0 else "IN_" + last_conn

            last_conn = next_conn

            if cur_memlet.is_empty():
                if propagate_forward:
                    sconn = src_conn if i == 0 else None
                    dconn = dst_conn if i == len(edges) - 1 else None
                else:
                    sconn = src_conn if i == len(edges) - 1 else None
                    dconn = dst_conn if i == 0 else None

            # Modify edge to match memlet path
            edge._src_conn = sconn
            edge._dst_conn = dconn
            edge._data = cur_memlet

            # Add connectors to edges
            if propagate_forward:
                if dconn is not None:
                    edge.dst.add_in_connector(dconn)
                if sconn is not None:
                    edge.src.add_out_connector(sconn)
            else:
                if dconn is not None:
                    edge.dst.add_in_connector(dconn)
                if sconn is not None:
                    edge.src.add_out_connector(sconn)

            # Propagate current memlet to produce the next one
            if i < len(edges) - 1:
                snode = edge.dst if propagate_forward else edge.src
                if not cur_memlet.is_empty():
                    if propagate:
                        cur_memlet = sdprop.propagate_memlet(self, cur_memlet, snode, True, symbols=symbols)
        # Try to initialize memlets
        for edge in edges:
            edge.data.try_initialize(self.sdfg, self, edge)

    def remove_memlet_path(self, edge: MultiConnectorEdge, remove_orphans: bool = True) -> None:
        """Removes all memlets and associated connectors along a path formed
        by a given edge. Undefined behavior if the path is ambiguous.
        Orphaned entry and exit nodes will be connected with empty edges to
        maintain connectivity of the graph.

        :param edge: An edge that is part of the path that should be
                     removed, which will be passed to `memlet_path` to
                     determine the edges to be removed.
        :param remove_orphans: Remove orphaned data nodes from the graph if
                               they become orphans from removing this memlet
                               path.
        """

        path = self.memlet_path(edge)

        is_read = isinstance(path[0].src, nd.AccessNode)
        if is_read:
            # Traverse from connector to access node, so we can check if it's
            # safe to delete edges going out of a scope
            path = reversed(path)

        for edge in path:
            self.remove_edge(edge)

            # Check if there are any other edges exiting the source node that
            # use the same connector
            for e in self.out_edges(edge.src):
                if e.src_conn is not None and e.src_conn == edge.src_conn:
                    other_outgoing = True
                    break
            else:
                other_outgoing = False
                if edge.src_conn is not None:
                    edge.src.remove_out_connector(edge.src_conn)

            # Check if there are any other edges entering the destination node
            # that use the same connector
            for e in self.in_edges(edge.dst):
                if e.dst_conn is not None and e.dst_conn == edge.dst_conn:
                    other_incoming = True
                    break
            else:
                other_incoming = False
                if edge.dst_conn is not None:
                    edge.dst.remove_in_connector(edge.dst_conn)

            if isinstance(edge.src, nd.EntryNode):
                # If removing this edge orphans the entry node, replace the
                # edge with an empty edge
                # NOTE: The entry node is an orphan iff it has no other outgoing edges.
                if self.out_degree(edge.src) == 0:
                    self.add_nedge(edge.src, edge.dst, mm.Memlet())
                if other_outgoing:
                    # If other inner memlets use the outer memlet, we have to
                    # stop the deletion here
                    break

            if isinstance(edge.dst, nd.ExitNode):
                # If removing this edge orphans the exit node, replace the
                # edge with an empty edge
                # NOTE: The exit node is an orphan iff it has no other incoming edges.
                if self.in_degree(edge.dst) == 0:
                    self.add_nedge(edge.src, edge.dst, mm.Memlet())
                if other_incoming:
                    # If other inner memlets use the outer memlet, we have to
                    # stop the deletion here
                    break

            # Prune access nodes
            if remove_orphans:
                if isinstance(edge.src, nd.AccessNode) and self.degree(edge.src) == 0:
                    self.remove_node(edge.src)
                if isinstance(edge.dst, nd.AccessNode) and self.degree(edge.dst) == 0:
                    self.remove_node(edge.dst)

    # DEPRECATED FUNCTIONS
    ######################################
    def add_array(
        self,
        name,
        shape,
        dtype,
        storage=dtypes.StorageType.Default,
        transient=False,
        strides=None,
        offset=None,
        lifetime=dtypes.AllocationLifetime.Scope,
        debuginfo=None,
        total_size=None,
        find_new_name=False,
        alignment=0,
    ):
        """:note: This function is deprecated."""
        warnings.warn(
            'The "SDFGState.add_array" API is deprecated, please use "SDFG.add_array" and "SDFGState.add_access"',
            DeprecationWarning,
        )
        # Workaround to allow this legacy API
        if name in self.sdfg._arrays:
            del self.sdfg._arrays[name]
        self.sdfg.add_array(
            name,
            shape,
            dtype,
            storage=storage,
            transient=transient,
            strides=strides,
            offset=offset,
            lifetime=lifetime,
            debuginfo=debuginfo,
            find_new_name=find_new_name,
            total_size=total_size,
            alignment=alignment,
        )
        return self.add_access(name, debuginfo)

    def add_stream(
        self,
        name,
        dtype,
        buffer_size=1,
        shape=(1,),
        storage=dtypes.StorageType.Default,
        transient=False,
        offset=None,
        lifetime=dtypes.AllocationLifetime.Scope,
        debuginfo=None,
    ):
        """:note: This function is deprecated."""
        warnings.warn(
            'The "SDFGState.add_stream" API is deprecated, please use "SDFG.add_stream" and "SDFGState.add_access"',
            DeprecationWarning,
        )
        # Workaround to allow this legacy API
        if name in self.sdfg._arrays:
            del self.sdfg._arrays[name]
        self.sdfg.add_stream(
            name,
            dtype,
            buffer_size,
            shape,
            storage,
            transient,
            offset,
            lifetime,
            debuginfo,
        )
        return self.add_access(name, debuginfo)

    def add_scalar(
        self,
        name,
        dtype,
        storage=dtypes.StorageType.Default,
        transient=False,
        lifetime=dtypes.AllocationLifetime.Scope,
        debuginfo=None,
    ):
        """:note: This function is deprecated."""
        warnings.warn(
            'The "SDFGState.add_scalar" API is deprecated, please use "SDFG.add_scalar" and "SDFGState.add_access"',
            DeprecationWarning,
        )
        # Workaround to allow this legacy API
        if name in self.sdfg._arrays:
            del self.sdfg._arrays[name]
        self.sdfg.add_scalar(name, dtype, storage, transient, lifetime, debuginfo)
        return self.add_access(name, debuginfo)

    def add_transient(
        self,
        name,
        shape,
        dtype,
        storage=dtypes.StorageType.Default,
        strides=None,
        offset=None,
        lifetime=dtypes.AllocationLifetime.Scope,
        debuginfo=None,
        total_size=None,
        alignment=0,
    ):
        """:note: This function is deprecated."""
        return self.add_array(
            name,
            shape,
            dtype,
            storage=storage,
            transient=True,
            strides=strides,
            offset=offset,
            lifetime=lifetime,
            debuginfo=debuginfo,
            total_size=total_size,
            alignment=alignment,
        )

    def fill_scope_connectors(self):
        """Creates new "IN_%d" and "OUT_%d" connectors on each scope entry
        and exit, depending on array names."""
        for nid, node in enumerate(self.nodes()):
            ####################################################
            # Add connectors to scope entries
            if isinstance(node, nd.EntryNode):
                # Find current number of input connectors
                num_inputs = len(
                    [e for e in self.in_edges(node) if e.dst_conn is not None and e.dst_conn.startswith("IN_")]
                )

                conn_to_data = {}

                # Append input connectors and get mapping of connectors to data
                for edge in self.in_edges(node):
                    if edge.data.data in conn_to_data:
                        raise NotImplementedError(
                            f"Cannot fill scope connectors in SDFGState {self.label} because EntryNode {node.label} "
                            f"has multiple input edges from data {edge.data.data}."
                        )
                    # We're only interested in edges without connectors
                    if edge.dst_conn is not None or edge.data.data is None:
                        continue
                    edge._dst_conn = "IN_" + str(num_inputs + 1)
                    node.add_in_connector(edge.dst_conn)
                    conn_to_data[edge.data.data] = num_inputs + 1

                    num_inputs += 1

                # Set the corresponding output connectors
                for edge in self.out_edges(node):
                    if edge.src_conn is not None:
                        continue
                    if edge.data.data is None:
                        continue
                    edge._src_conn = "OUT_" + str(conn_to_data[edge.data.data])
                    node.add_out_connector(edge.src_conn)
            ####################################################
            # Same treatment for scope exits
            if isinstance(node, nd.ExitNode):
                # Find current number of output connectors
                num_outputs = len(
                    [e for e in self.out_edges(node) if e.src_conn is not None and e.src_conn.startswith("OUT_")]
                )

                conn_to_data = {}

                # Append output connectors and get mapping of connectors to data
                for edge in self.out_edges(node):
                    if edge.src_conn is not None and edge.src_conn.startswith("OUT_"):
                        conn_to_data[edge.data.data] = edge.src_conn[4:]

                    # We're only interested in edges without connectors
                    if edge.src_conn is not None or edge.data.data is None:
                        continue
                    edge._src_conn = "OUT_" + str(num_outputs + 1)
                    node.add_out_connector(edge.src_conn)
                    conn_to_data[edge.data.data] = num_outputs + 1

                    num_outputs += 1

                # Set the corresponding input connectors
                for edge in self.in_edges(node):
                    if edge.dst_conn is not None:
                        continue
                    if edge.data.data is None:
                        continue
                    edge._dst_conn = "IN_" + str(conn_to_data[edge.data.data])
                    node.add_in_connector(edge.dst_conn)

    def expand_library_node(self, node: nd.LibraryNode, implementation: str, **expansion_kwargs) -> str:
        """
        Expand a library node with a specific implementation.

        This is a convenience method that provides a clean interface for expanding
        library nodes from the state level. It automatically handles validation
        and calls the library node's expand method.

        :param node: The library node to expand
        :param implementation: The implementation to use for expansion
        :param expansion_kwargs: Additional keyword arguments for expansion
        :return: The name of the expanded implementation

        Example:
            result = state.expand_library_node(gemm_node, 'MKL')
        """
        # Check that the node is actually in this state
        if node not in self.nodes():
            raise ValueError(f"Node {node} is not in this state")

        # Check that implementation exists ('ai' is reserved, and resolved by expand itself)
        if implementation not in node.available_implementations():
            raise KeyError(
                f"Unknown implementation for node {type(node).__name__}: {implementation}. "
                f"Available implementations: {', '.join(sorted(node.available_implementations()))}"
            )

        # Use the new expand interface
        return node.expand(self, implementation, **expansion_kwargs)


class AssignmentFact(NamedTuple):
    """A relation an interstate edge or a branch condition establishes, the names and containers it reads, and its
    integer names."""

    relation: symbolic.Relation
    reads: frozenset[str]
    integers: frozenset[str]


def numeric_expression(value: Any) -> sympy.Expr | None:
    """``value`` as a number-valued expression facts can relate, or None (a comparison, a ternary, a library call)."""
    try:
        # A sympy value keeps its symbols: parsing its text again would mint symbols the outer facts do not name
        expression = value if isinstance(value, sympy.Basic) else symbolic.pystr_to_symbolic(str(value))
    except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
        return None
    # A sympy Symbol is also a Boolean, so test for the boolean forms, not for Boolean. DaCe's ``OR``, ``AND``, ``Is``
    # and ``IsNot`` are functions, so Expr: a solve that substitutes into one meets sympy's ``True``
    boolean = (
        sympy.core.relational.Relational,
        sympy.logic.boolalg.BooleanFunction,
        sympy.logic.boolalg.BooleanAtom,
        symbolic.OR,
        symbolic.AND,
        symbolic.Is,
        symbolic.IsNot,
    )
    if not isinstance(expression, sympy.Expr) or isinstance(expression, boolean):
        return None
    return expression


class SymbolResolver:
    """Resolves the symbols visible at a node, reusing the part that only depends on the state.

    ``SDFGState.symbols_defined_at_state()`` is the same answer for every node of one state, and
    callers such as memlet propagation ask for many nodes of the same state. Pass one resolver to
    the entry points that belong together; each of them makes its own if it is not given one.

    The reuse is per state on purpose: what a state sees depends on the control flow regions
    around it and on the inter-state edges that lead to it. Its expensive part, the walk over the
    data descriptors, is genuinely per SDFG and is reused as such. Only the state and the scope
    asked about last are kept, one per SDFG: callers resolve the nodes of one state and one scope
    together, and a copy of every symbol for every state of a large SDFG costs gigabytes. A resolver
    is only valid while the symbols, data descriptors, control flow regions, inter-state edges and
    scopes stay unchanged.
    """

    def __init__(self, sdfg: Optional["SDFG"] = None, sdfg_symbols: dict[str, dtypes.typeclass] | None = None) -> None:
        """``sdfg_symbols``: ``sdfg_symbols()`` of ``sdfg``, when the caller already holds it."""
        self._per_sdfg: dict[SDFG, dict[str, dtypes.typeclass]] = {}
        #: Per SDFG, the state resolved last and the symbols every node of it sees.
        self._per_state: dict[SDFG, tuple[SDFGState, dict[str, dtypes.typeclass]]] = {}
        if sdfg is not None and sdfg_symbols is not None:
            self._per_sdfg[sdfg] = sdfg_symbols
        self._region_updates: dict[
            tuple[ControlFlowBlock, ControlFlowBlock | None], list[dict[str, dtypes.typeclass]]
        ] = {}
        self._facts: dict[tuple[ControlFlowBlock, nd.EntryNode | None], symbolic.Facts] = {}
        #: Facts by what they state, so scopes that state the same (a map and the nest its expansion leaves) share one
        #: solve
        self._interned: dict[tuple, symbolic.Facts] = {}
        #: Per loop, what ``derive_facts`` reads of it: the loop, the names it binds and its range, if that holds.
        self._loop_scopes: dict[LoopRegion, tuple[Any, dict[str, Any], list[tuple[str, Any, Any, Any]]]] = {}
        self._data_facts: dict[tuple[ControlFlowBlock, str], tuple[symbolic.Premise, ...]] = {}
        #: Per SDFG, the scope resolved last and the symbols every node directly inside it sees.
        self._per_scope: dict[SDFG, tuple[SDFGState, nd.EntryNode, dict[str, dtypes.typeclass]]] = {}
        self._sdfg_facts: dict[
            SDFG, tuple[symbolic.Facts, tuple[list[symbolic.Relation], set[str], set[str], frozenset[str]]]
        ] = {}
        #: Per block, the relations interstate assignments establish on entry to it (``assignment_facts``).
        self._assignment_facts: dict[ControlFlowBlock, tuple[AssignmentFact, ...]] = {}
        #: Per block, the names it assigns and the containers it writes (``changes``).
        self._changes: dict[ControlFlowBlock, frozenset[str]] = {}
        #: Per block, the containers a state in it writes (``written_in``).
        self._written: dict[ControlFlowBlock, frozenset[str]] = {}

    def defined_at(self, state: "SDFGState", node: nd.Node) -> dict[str, dtypes.typeclass]:
        last = self._per_state.get(state.sdfg)
        if last is not None and last[0] is state:
            state_symbols = last[1]
        else:
            sdfg_symbols = self._per_sdfg.get(state.sdfg)
            if sdfg_symbols is None:
                sdfg_symbols = self._per_sdfg[state.sdfg] = state.sdfg_symbols()
            state_symbols = state.symbols_defined_at_state(
                sdfg_symbols=sdfg_symbols, region_updates=self._region_updates
            )
            self._per_state[state.sdfg] = (state, state_symbols)
        # What a node sees depends only on its innermost scope. The cached scope dict is read in place:
        # ``scope_dict()`` copies it per call.
        sdict = state._scope_dict_toparent_cached
        scope = (state.scope_dict() if sdict is None else sdict).get(node)
        if scope is None:
            return state.symbols_defined_at(node, state_symbols=state_symbols)
        last = self._per_scope.get(state.sdfg)
        if last is None or last[0] is not state or last[1] is not scope:
            last = self._per_scope[state.sdfg] = (
                state,
                scope,
                state.symbols_defined_at(node, state_symbols=state_symbols),
            )
        return collections.OrderedDict(last[2])

    def forget_scope(self, state: "SDFGState", entry: nd.EntryNode) -> None:
        """Drops what was resolved for the scope ``entry`` opens, after its parameters or ranges changed in place (a map
        expanded into a nest keeps its entry node). Everything outside the scope stays valid."""
        self._facts.pop((state, entry), None)
        last = self._per_scope.get(state.sdfg)
        if last is not None and last[1] is entry:
            del self._per_scope[state.sdfg]

    def sdfg_small(self, sdfg: "SDFG") -> frozenset[str]:
        """A superset of the ``small`` of every ``facts_at`` inside ``sdfg``: its own ``SMALL`` names and each name its
        nested SDFG node maps to an expression over the enclosing SDFG's ones, without deriving any facts (a library
        expansion asks with a fresh resolver, and the outer facts cost a walk of every enclosing scope)."""
        names = set(sdfg.symbol_repo.small)
        node = sdfg.parent_nsdfg_node
        if node is not None and sdfg.parent_sdfg is not None:
            outer = self.sdfg_small(sdfg.parent_sdfg)
            # A parameter the parent binds only from its own small symbols is small here too
            for name, value in node.symbol_mapping.items():
                free = {str(x) for x in symbolic.pystr_to_symbolic(value).free_symbols}
                if free and free <= outer:
                    names.add(name)
        return frozenset(names)

    def facts_at(self, block: "ControlFlowBlock", node: nd.Node | None = None) -> symbolic.Facts:
        """The facts that hold inside ``block`` (inside the body, for a loop), or at ``node`` of the state ``block``: the
        SDFG's own facts, the ranges of the enclosing loops and maps whose step has a known sign, and the facts of an
        enclosing SDFG, translated through the nested SDFG node's symbol mapping."""
        return self.facts_in_scope(block, block.entry_node(node) if node is not None else None)

    def facts_in_scope(self, block: "ControlFlowBlock", entry: nd.EntryNode | None) -> symbolic.Facts:
        """The facts that hold inside the scope ``entry`` opens in the state ``block``, or inside ``block`` when it is
        None; see ``facts_at``."""
        key = (block, entry)
        if key not in self._facts:
            facts = self.derive_facts(block, entry)
            content = (
                facts.relations,
                facts.integers,
                facts.small,
                facts.parameters,
                tuple(facts.assumed or ()),
                facts.fallback,
            )
            self._facts[key] = self._interned.setdefault(content, facts)
        return self._facts[key]

    def derive_facts(self, block: "ControlFlowBlock", entry: nd.EntryNode | None) -> symbolic.Facts:
        # Avoid cyclic imports
        from dace.sdfg.symbol_repo import scope_facts
        from dace.transformation.passes.analysis import loop_analysis

        sdfg = block.sdfg
        # What holds in every block of the SDFG is derived once
        if sdfg not in self._sdfg_facts:
            self._sdfg_facts[sdfg] = (sdfg.facts(), self.outer_facts(sdfg))
        own, (outer_relations, outer_integers, outer_small, unreadable) = self._sdfg_facts[sdfg]
        relations = [*outer_relations, *own.relations]
        integers = outer_integers | own.integers
        small = outer_small | own.small
        parameters = own.parameters - unreadable
        scopes: list[tuple[Any, dict[str, dtypes.typeclass], list[tuple[str, Any, Any, Any]]]] = []
        from dace.sdfg.sdfg import interstate_bound_names  # Avoid import loop

        region = block
        # A loop's condition holds where its body starts, and below it while each block is its graph's start block and
        # nothing on that chain reassigns a name the condition reads
        held: dict[LoopRegion, list[symbolic.Relation]] = {}
        chain: list[ControlFlowBlock] | None = []
        while region is not None and region is not sdfg:
            if chain and isinstance(region, LoopRegion) and not region.inverted:
                assigned = set().union(*(interstate_bound_names(b) for b in chain if isinstance(b, ControlFlowRegion)))
                held[region] = [
                    relation
                    for relation in self.loop_condition_relations(region)
                    if not symbolic.relation_names(relation) & (assigned | sdfg.arrays.keys())
                ]
                if held[region] and not region.loop_variable:
                    scopes.append((region, {}, []))
            if chain is not None:
                # A branch runs from its condition, a start block that nothing enters again from its graph's start
                parent = region.parent_graph
                entered = isinstance(parent, ConditionalBlock) or (
                    parent is not None and parent.in_degree(region) == 0 and parent.source_nodes() == [region]
                )
                chain = [*chain, region] if entered else None
            if isinstance(region, LoopRegion) and region.loop_variable:
                if region not in self._loop_scopes:
                    bounds = (
                        loop_analysis.get_init_assignment(region),
                        loop_analysis.get_loop_end(region),
                        loop_analysis.get_loop_stride(region),
                    )
                    if None not in bounds and not loop_analysis.range_holds(
                        region, bounds, sdfg, self.step_facts(region, bounds[2], relations, integers)
                    ):
                        bounds = (None, None, None)
                    self._loop_scopes[region] = (
                        region,
                        # Without an init the iterator is still rebound here, so outer facts on it end
                        region.new_symbols(sdfg.symbols) or {region.loop_variable: None},
                        # The body of an inverted loop runs once before its condition is checked
                        [(region.loop_variable, *bounds)] if None not in bounds and not region.inverted else [],
                    )
                scopes.append(self._loop_scopes[region])
            region = region.parent_graph
        scopes.reverse()
        maps = []
        while entry is not None:
            maps.append(entry)
            entry = block.scope_dict()[entry]
        for map_entry in reversed(maps):
            bound = map_entry.new_symbols(sdfg, block, self.defined_at(block, map_entry))
            # A bound with an approximation holds as its exact expression
            ranges = [
                (param, *(b.expr if isinstance(b, symbolic.SymExpr) else b for b in rng[:3]))
                for param, rng in zip(map_entry.map.params, map_entry.map.range.ranges)
            ]
            scopes.append((map_entry, bound, ranges if isinstance(map_entry, nd.MapEntry) else []))
        contingent: list[symbolic.Relation] = []
        for owner, bound, ranges in scopes:
            # A scope rebinds its names: what held for an outer symbol of the same name no longer does
            relations = [relation for relation in relations if not symbolic.relation_names(relation) & bound.keys()]
            small -= bound.keys()
            parameters -= bound.keys()
            integers = (integers - bound.keys()) | {
                name for name, stype in bound.items() if stype in dtypes.INTEGER_TYPES
            }
            relations += held.get(owner, [])
            for name, low, high, step in ranges:
                sign = sympy.sympify(step)
                if sign.free_symbols:
                    # A symbolic step's sign is a fact about its symbols, which hold outside this scope
                    outside = symbolic.Facts(relations, frozenset(integers))
                    positive, negative = (
                        symbolic.ask(symbolic.predicate_relation(predicate, sign), outside) is symbolic.Truth.TRUE
                        for predicate in (symbolic.Predicate.POSITIVE, symbolic.Predicate.NEGATIVE)
                    )
                else:
                    positive, negative = sign.is_positive, sign.is_negative
                low, high = (low, high) if positive else (high, low) if negative else (None, None)
                # The body of a provably empty range never runs, so its bounds, which contradict, are not facts
                if low is not None and not (sympy.sympify(high) - sympy.sympify(low)).is_negative:
                    bounds = [
                        symbolic.Relation(symbolic.RelationKind.LE, sympy.sympify(low), symbolic.symbol(name)),
                        symbolic.Relation(symbolic.RelationKind.LE, symbolic.symbol(name), sympy.sympify(high)),
                    ]
                    relations += bounds
                    contingent += bounds
            # What the scope declares for its names
            if owner in sdfg.symbol_repo.scopes:
                declared = scope_facts(sdfg.symbol_repo.scopes[owner])
                relations.extend(declared.relations)
                integers |= declared.integers
        # What the interstate assignments before ``block`` established, unless ``block`` or a map around the node
        # changes what it reads
        assigned = self.assignment_facts(block)
        rebound = (
            self.changes(block).union(*(bound.keys() for owner, bound, _ in scopes if isinstance(owner, nd.Node)))
            if assigned
            else frozenset()
        )
        for fact in assigned:
            if not fact.reads & rebound:
                relations.append(fact.relation)
                integers |= fact.integers
                contingent.append(fact.relation)
        # Solved by the first proof that needs them: most scopes are never asked. A range the facts prove empty has a
        # body that never runs, as has a branch whose condition they contradict, so it is sound to know less there:
        # without its bounds and the assignments and conditions before it.
        return symbolic.Facts(
            tuple(relations),
            frozenset(integers),
            frozenset(small),
            frozenset(parameters),
            own.assumed,
            check=False,
            fallback=tuple(relation for relation in relations if relation not in contingent),
        )

    def changes(self, block: "ControlFlowBlock") -> frozenset[str]:
        """The names ``block`` assigns (on its interstate edges and loop headers) and the containers it writes."""
        found = self._changes.get(block)
        if found is None:
            from dace.sdfg.sdfg import interstate_bound_names  # Avoid import loop

            regional = isinstance(block, AbstractControlFlowRegion)
            states = list(block.states()) if regional else [block] if isinstance(block, SDFGState) else []
            found = frozenset(dn.data for st in states for dn in st.data_nodes() if is_written(st, dn))
            if regional:
                found |= interstate_bound_names(block)
            self._changes[block] = found
        return found

    def assignment_facts(self, block: "ControlFlowBlock") -> tuple["AssignmentFact", ...]:
        """The relations the interstate assignments that run before ``block`` on every path to it establish on entry to
        it: ``name == value`` for each ``name = value``, what the edge declares of the names it binds, and inside a
        branch what its condition establishes (``guard_facts``), while nothing since changes a name or container they
        read. A merge, or the entry of the SDFG, knows none."""
        if isinstance(block, dace.SDFG):
            return ()
        path: list[tuple[ControlFlowBlock, ControlFlowBlock | None, dace.sdfg.InterstateEdge | None]] = []
        current: ControlFlowBlock | None = block
        seen: set[ControlFlowBlock] = set()
        # A cycle of single-entry blocks (unstructured control flow) has no first assignment to start from
        while current is not None and current not in self._assignment_facts:
            if current in seen:
                current = None
                break
            seen.add(current)
            region = current.parent_graph
            previous: ControlFlowBlock | None = None
            edge = None
            if isinstance(region, ConditionalBlock):
                # A branch runs right after its conditional block, whose conditions assign nothing
                previous = region
            elif region is not None and not isinstance(current, dace.SDFG):
                edges = region.in_edges(current)
                # A start block with an incoming edge is also entered without it, where its region starts
                if len(edges) == 1 and not self.starts(region, current):
                    previous, edge = edges[0].src, edges[0].data
                elif not edges and region.source_nodes() == [current] and not isinstance(region, dace.SDFG):
                    # A body starts where its loop does, any other region's start block where the region does
                    previous = region
            path.append((current, previous, edge))
            current = previous
        found = self._assignment_facts.get(current, ()) if current is not None else ()
        for target, previous, edge in reversed(path):
            # Past ``previous`` itself, and into a loop's body, which every iteration but the first enters after the
            # body's own assignments and stores
            if found and (edge is not None or isinstance(previous, LoopRegion)):
                changed = self.changes(previous)
                found = tuple(fact for fact in found if not fact.reads & changed)
            if edge is not None:
                found = self.edge_facts(target.sdfg, edge, found)
            elif isinstance(previous, ConditionalBlock):
                found = found + self.guard_facts(previous, target)
            self._assignment_facts[target] = found
        return found

    @staticmethod
    def guard_facts(conditional: "ConditionalBlock", branch: "ControlFlowRegion") -> tuple["AssignmentFact", ...]:
        """The relations that hold where ``branch`` of ``conditional`` starts: the order comparisons its condition
        conjoins and, for each earlier branch, those its negation conjoins when the condition reads only names whose
        type resolves to an integer (``integer_name``; a NaN fails a comparison and its negation alike)."""
        found: list[AssignmentFact] = []
        for condition, region in conditional.branches:
            if condition is None:
                break
            try:
                expr = symbolic.pystr_to_symbolic(condition.as_string)
            except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
                expr = None
            if isinstance(expr, sympy.Basic):
                names = frozenset(symbolic.free_symbols_and_functions(expr))
                reads = names | symbolic.arrays(expr)
                negated = region is not branch
                # A function's value, as a name of unknown type, may be a NaN
                integral = not negated or (
                    names <= {str(s) for s in expr.free_symbols}
                    and all(SymbolResolver.integer_name(conditional, name) for name in reads)
                )
                if integral:
                    found += [AssignmentFact(r, reads, frozenset()) for r in SymbolResolver.conjoined(expr, negated)]
            if region is branch:
                break
        return tuple(found)

    @staticmethod
    def integer_name(block: "ControlFlowBlock", name: str) -> bool:
        """Whether ``name`` is a container or symbol visible at ``block`` whose type resolves to an integer: declared on
        the SDFG, of the container, of an enclosing loop's iterator, or inferred on every interstate edge assigning
        it. A name whose type does not resolve is not an integer."""
        sdfg = block.sdfg
        if name in sdfg.arrays:
            return sdfg.arrays[name].dtype in dtypes.INTEGER_TYPES
        if name in sdfg.symbols:
            return sdfg.symbols[name] in dtypes.INTEGER_TYPES
        region = block.parent_graph
        while region is not None and not isinstance(region, dace.SDFG):
            if isinstance(region, LoopRegion) and region.loop_variable == name:
                return region.new_symbols(sdfg.symbols).get(name) in dtypes.INTEGER_TYPES
            region = region.parent_graph
        types = [
            edge.data.new_symbols(sdfg, sdfg.symbols).get(name)
            for edge in sdfg.all_interstate_edges()
            if name in edge.data.assignments
        ]
        return bool(types) and all(dtype in dtypes.INTEGER_TYPES for dtype in types)

    @staticmethod
    def conjoined(condition: Any, negated: bool) -> list[symbolic.Relation]:
        """The order comparisons ``condition``, or its negation, conjoins: through ``and``, ``not``, and the ``or`` a
        negation turns into an ``and``."""
        if isinstance(condition, sympy.Not):
            return SymbolResolver.conjoined(condition.args[0], not negated)
        if isinstance(condition, (symbolic.OR, sympy.Or) if negated else (symbolic.AND, sympy.And)):
            return [r for arg in condition.args for r in SymbolResolver.conjoined(arg, negated)]
        if not isinstance(condition, sympy.core.relational.Relational):
            return []
        relation = symbolic.comparison_relation(condition.negated if negated else condition)
        return [] if relation is None else [relation]

    @staticmethod
    def starts(region: "ControlFlowRegion", block: "ControlFlowBlock") -> bool:
        """Whether ``block`` is where ``region`` starts, or ``region``'s start is ambiguous."""
        try:
            return region.start_block is block
        except ValueError:
            return True

    @staticmethod
    def edge_facts(
        sdfg: "SDFG", edge: "dace.sdfg.InterstateEdge", before: tuple["AssignmentFact", ...]
    ) -> tuple["AssignmentFact", ...]:
        """``before`` past ``edge``: without what reads a name it assigns, with what its assignments establish."""
        from dace.sdfg.symbol_repo import scope_facts  # Avoid cyclic imports

        assigned = edge.assignments.keys()
        found = [fact for fact in before if not fact.reads & assigned]
        declared = sdfg.symbol_repo.scopes.get(edge)
        types = declared.types if declared is not None else {}
        for name, text in edge.assignments.items():
            value = numeric_expression(text)
            if value is None:
                continue
            # The value reads the names before the edge assigns them
            reads = frozenset(symbolic.free_symbols_and_functions(value)) | symbolic.arrays(value)
            if reads & assigned:
                continue
            dtype = types.get(name) or sdfg.symbols.get(name)
            integer = frozenset({name}) if dtype in dtypes.INTEGER_TYPES else frozenset()
            relation = symbolic.Relation(symbolic.RelationKind.EQ, symbolic.symbol(name), value)
            found.append(AssignmentFact(relation, reads | {name}, integer))
        # What the edge's scope declares of the names it binds
        if declared is not None:
            own = scope_facts(declared)
            found += [AssignmentFact(r, symbolic.relation_names(r), own.integers) for r in own.relations]
        return tuple(found)

    @staticmethod
    def step_facts(
        loop: "LoopRegion", step: Any, relations: list[symbolic.Relation], integers: set[str]
    ) -> symbolic.Facts | None:
        """The SDFG's facts, which decide the direction of ``loop``'s symbolic ``step``, unless an enclosing loop
        rebinds a name the step reads; None for a numeric step."""
        if sympy.sympify(step).is_number:
            return None
        rebound = set()
        region = loop.parent_graph
        while isinstance(region, ControlFlowRegion) and not isinstance(region, dace.SDFG):
            if isinstance(region, LoopRegion) and region.loop_variable:
                rebound.add(region.loop_variable)
            region = region.parent_graph
        if rebound.intersection(symbolic.free_symbol_names([step])):
            return None
        return symbolic.Facts(relations, frozenset(integers), check=False)

    @staticmethod
    def loop_condition_relations(loop: "LoopRegion") -> list[symbolic.Relation]:
        """The order comparisons ``loop``'s condition conjoins, each a relation that holds where its body starts."""
        try:
            condition = symbolic.pystr_to_symbolic(loop.loop_condition.as_string)
        except (TypeError, ValueError, SyntaxError, sympy.SympifyError):
            return []
        conjuncts = condition.args if isinstance(condition, sympy.And) else (condition,)
        return [relation for relation in map(symbolic.comparison_relation, conjuncts) if relation is not None]

    def outer_facts(self, sdfg: "SDFG") -> tuple[list[symbolic.Relation], set[str], set[str], frozenset[str]]:
        """The facts at the node nesting ``sdfg``, over renamed outer symbols, with each mapped symbol equal to its
        renamed expression; and the mapped symbols that are ``SMALL`` there, and those a check at program entry cannot
        read (their values come from more than the outer parameters)."""
        nsdfg = sdfg.parent_nsdfg_node
        # A detached copy (no parent state) has no outer facts, as an unnested SDFG
        if nsdfg is None or sdfg.parent is None:
            return [], set(), set(), frozenset()
        outer = self.facts_at(sdfg.parent, nsdfg)
        from dace.sdfg.sdfg import interstate_bound_names  # Avoid import loop

        # A symbol ``sdfg`` assigns equals its mapped value on entry only
        assigned = interstate_bound_names(sdfg)
        # A mapping to a comparison or a ternary (``c = N < 5``, ``c = a ? b : d``) is no number to relate
        mapped = {
            name: expression
            for name, value in nsdfg.symbol_mapping.items()
            if name not in assigned and (expression := numeric_expression(value)) is not None
        }
        # A comparison is no number to relate, and an undefined value (``?``) equals nothing, not even another one
        mapped = {
            name: value
            for name, value in mapped.items()
            if isinstance(value, sympy.Expr) and not value.atoms(symbolic.UndefinedSymbol)
        }
        small = {name for name, value in mapped.items() if symbolic.is_small(value, outer)}
        unreadable = frozenset(
            name for name, value in mapped.items() if not {str(f) for f in value.free_symbols} <= outer.parameters
        )
        known = outer.known()
        names = {name for relation in known for name in symbolic.relation_names(relation)}
        names |= {str(free) for value in mapped.values() for free in value.free_symbols}
        # ':' cannot appear in a DaCe name, so a renamed outer symbol never meets an inner one
        renamed = {name: sympy.Symbol(f"outer:{name}") for name in names}
        relations = [relation.replaced(renamed) for relation in known]
        relations += [
            symbolic.Relation(symbolic.RelationKind.EQ, symbolic.symbol(name), symbolic.replace_symbols(value, renamed))
            for name, value in mapped.items()
        ]
        return relations, {f"outer:{name}" for name in outer.integers}, small, unreadable

    def data_facts_at(self, block: "ControlFlowBlock", name: str) -> tuple[symbolic.Premise, ...]:
        """The facts assumed of container ``name`` on entry to ``block``: those declared on entry to its SDFG, while
        no block that runs before ``block`` writes ``name`` (an ``INFERRED`` sign premise holds at every point, so it
        survives the write), the ``CHECKED`` premises the enclosing region scopes record (a run-time test established
        them for one arm only, so they hold inside that arm even where entry facts do not), and, for a connector a
        nested SDFG reads from a caller's container, that container's facts at the nesting state, in the nested
        SDFG's names (a per-entry premise through any read, any other premise only through a whole one)."""
        key = (block, name)
        found = self._data_facts.get(key)
        if found is None:
            found = self._data_facts[key] = self.derive_data_facts(block, name)
        return found

    def scoped_data_facts(self, block: "ControlFlowBlock", name: str) -> list[symbolic.Premise]:
        """The data premises the region scopes enclosing ``block`` record (``CHECKED`` claims a run-time test
        established for one arm only), innermost first."""
        sdfg = block.sdfg
        repo = sdfg.symbol_repo
        if not repo.scopes:
            return []
        found: list[symbolic.Premise] = []
        current: ControlFlowBlock | None = block
        while current is not None:
            if isinstance(current, ControlFlowRegion):
                scope = repo.scopes.get(current)
                if scope is not None:
                    for fact in scope.data.get(name, ()):
                        if fact not in found:
                            found.append(fact)
            parent = current.parent_graph
            if parent is None or parent is sdfg:
                break
            current = parent
        return found

    @staticmethod
    def keep_stronger(found: list[symbolic.Premise], fact: symbolic.Premise) -> None:
        """Adds ``fact`` to ``found``, keeping the stronger source when the same claim is already there (DECLARED over
        INFERRED over CHECKED, by ``PremiseSource`` order)."""
        for index, known in enumerate(found):
            if known == fact:
                if fact.source.value < known.source.value:
                    found[index] = fact
                return
        found.append(fact)

    def derive_data_facts(self, block: "ControlFlowBlock", name: str) -> tuple[symbolic.Premise, ...]:
        """:meth:`data_facts_at`, uncached. A premise the program itself establishes (``INFERRED``) holds at every
        point its proof covers, so a write does not kill it; a declared one holds on entry only. A per-entry premise
        (a sign or bound) translates through any nested SDFG read of its container; any other premise only through a
        whole one."""
        from dace.transformation.passes.analysis.infer_premises import ELEMENTWISE_KINDS, SIGN_KINDS

        sdfg = block.sdfg
        inferred = tuple(
            fact
            for fact in sdfg.data_assumptions(name)
            if fact.source is symbolic.PremiseSource.INFERRED and fact.kind in SIGN_KINDS
        )
        if not self.reaches_entry_unwritten(block, name):
            found = list(inferred)
        else:
            found = list(sdfg.data_assumptions(name))
        for fact in self.scoped_data_facts(block, name):
            self.keep_stronger(found, fact)
        node, state = sdfg.parent_nsdfg_node, sdfg.parent
        if node is None or not isinstance(state, SDFGState):
            return tuple(found)
        outer = whole_binding(state, node, name)
        elementwise = False
        if outer is None:
            outer = partial_binding(state, node, name)
            if outer is None:
                return tuple(found)
            elementwise = True
        # A declared premise holds the entry value: another write in the same state may already have replaced it. A
        # premise the program itself establishes holds for every store, so it translates regardless.
        written = elementwise and any(
            dn.data == outer and any(e.src is not node for e in state.in_edges(dn)) for dn in state.data_nodes()
        )
        inverse = {}
        for inner, value in node.symbol_mapping.items():
            expr = numeric_expression(value)
            if expr is not None and expr.is_Symbol:
                inverse[str(expr)] = symbolic.symbol(inner)
        for fact in self.data_facts_at(state, outer):
            # Partner containers are named in the caller's SDFG; the HERMITIAN premise is read there only
            if not fact.names() <= inverse.keys() or fact.partners is not None:
                continue
            if elementwise:
                if fact.kind not in ELEMENTWISE_KINDS or fact.segments is not None:
                    continue
                if written and fact.source is not symbolic.PremiseSource.INFERRED:
                    continue
            segments = None
            if fact.segments is not None:
                segments = next(
                    (
                        e.dst_conn
                        for e in state.in_edges(node)
                        if e.dst_conn and whole_binding(state, node, e.dst_conn) == fact.segments
                    ),
                    None,
                )
                if segments is None:
                    continue
            translated = dataclasses.replace(fact.replaced(inverse), segments=segments)
            self.keep_stronger(found, translated)
        return tuple(found)

    def written_in(self, block: ControlFlowBlock) -> frozenset[str]:
        found = self._written.get(block)
        if found is None:
            found = self._written[block] = written_containers(block)
        return found

    def reaches_entry_unwritten(self, block: ControlFlowBlock, name: str) -> bool:
        """Whether every path from the SDFG's entry to ``block`` runs the same blocks, none of which writes ``name``:
        the walk back from ``block`` reaches the entry through single predecessors, out of branches and plain regions,
        and never through the body of a loop. A container no block of the SDFG writes is unwritten on every path."""
        if name not in self.written_in(block.sdfg):
            return True
        current = block
        while True:
            region = current.parent_graph
            preds = region.predecessors(current)
            if len(preds) > 1:
                return False
            if preds:
                current = preds[0]
                if name in self.written_in(current):
                    return False
                continue
            if region is block.sdfg:
                return True
            if isinstance(region, LoopRegion):
                return False
            owner = region.parent_graph
            current = owner if isinstance(owner, ConditionalBlock) else region

    def forget(self, sdfg: "SDFG") -> None:
        """Drops what was resolved for the states of an SDFG, after its symbols or data descriptors changed.

        :param sdfg: The SDFG that changed. The SDFGs nested in it are resolved separately and kept.
        """
        # Nested SDFGs derive their facts from the enclosing ones, so none of them is kept
        self._facts.clear()
        self._data_facts.clear()
        self._sdfg_facts.clear()
        self._written.clear()
        self._loop_scopes.clear()
        if self._per_sdfg.pop(sdfg, None) is None:
            return
        self._per_state.pop(sdfg, None)
        self._per_scope.pop(sdfg, None)

    def forget_within(self, sdfg: "SDFG") -> None:
        """Drops what was resolved inside ``sdfg`` and every SDFG nested in it, after a change to ``sdfg``'s graph.
        What an enclosing or unrelated SDFG resolved reads neither, and is kept."""
        if sdfg.parent_sdfg is None:
            # Every SDFG is within the root: drop all, without walking the tree
            for table in (self._facts, self._data_facts, self._region_updates, self._per_sdfg, self._per_state):
                table.clear()
            self._loop_scopes.clear()
            self._per_scope.clear()
            self._written.clear()
            return
        # Up the nesting chain of each resolved SDFG, not down the whole tree below ``sdfg``
        inside: dict[SDFG, bool] = {}

        def within(owner: "SDFG") -> bool:
            if owner not in inside:
                cursor = owner
                while cursor is not None and cursor is not sdfg:
                    cursor = cursor.parent_sdfg
                inside[owner] = cursor is sdfg
            return inside[owner]

        self._facts = {key: facts for key, facts in self._facts.items() if not within(key[0].sdfg)}
        self._data_facts = {key: facts for key, facts in self._data_facts.items() if not within(key[0].sdfg)}
        self._loop_scopes = {key: scope for key, scope in self._loop_scopes.items() if not within(key.sdfg)}
        self._written = {key: names for key, names in self._written.items() if not within(key.sdfg)}
        self._region_updates = {
            key: updates for key, updates in self._region_updates.items() if not within(key[0].sdfg)
        }
        for table in (self._per_sdfg, self._per_state, self._per_scope):
            for nested in [owner for owner in table if within(owner)]:
                del table[nested]


def entry_bound_names(entry: nd.EntryNode) -> set[str]:
    """The names a scope entry binds (``symbol_repo.bound_names``)."""
    from dace.sdfg.symbol_repo import bound_names  # symbol_repo imports this module

    return bound_names(entry)


def binds_names(block: ControlFlowBlock) -> bool:
    """Whether adding ``block`` can add to ``SDFG.bound_names``: a state only through a scope entry it holds."""
    if isinstance(block, SDFGState):
        return any(isinstance(node, nd.EntryNode) for node in block.nodes())
    return True


def is_written(state: SDFGState, node: nd.Node) -> bool:
    """Whether a value-carrying edge enters ``node``: an empty memlet only orders, it writes nothing."""
    return any(not e.data.is_empty() for e in state.in_edges(node))


def is_read(state: SDFGState, node: nd.Node) -> bool:
    """Whether a value-carrying edge leaves ``node``: an empty memlet only orders, it reads nothing."""
    return any(not e.data.is_empty() for e in state.out_edges(node))


def written_containers(block: ControlFlowBlock) -> frozenset[str]:
    """The containers a state in ``block`` writes."""
    states = (
        [block]
        if isinstance(block, SDFGState)
        else [b for b in block.all_control_flow_blocks() if isinstance(b, SDFGState)]
    )
    return frozenset(dn.data for st in states for dn in st.data_nodes() if is_written(st, dn))


def block_writes(block: ControlFlowBlock, name: str) -> bool:
    """Whether a state in ``block`` writes container ``name``."""
    return name in written_containers(block)


def whole_binding(state: SDFGState, node: nd.NestedSDFG, conn: str) -> str | None:
    """The caller's container ``node`` reads whole through ``conn``, when nothing else in ``state`` writes it."""
    edges = [e for e in state.in_edges(node) if e.dst_conn == conn]
    if len(edges) != 1 or edges[0].data.data is None:
        return None
    outer = edges[0].data.data
    desc = state.sdfg.arrays.get(outer)
    if desc is None or edges[0].data.subset != Range.from_array(desc):
        return None
    if any(dn.data == outer and any(e.src is not node for e in state.in_edges(dn)) for dn in state.data_nodes()):
        return None
    return outer


def partial_binding(state: SDFGState, node: nd.NestedSDFG, conn: str) -> str | None:
    """The caller's container ``node`` reads through ``conn`` (not necessarily whole). Only per-entry premises
    translate through it (:meth:`SymbolResolver.derive_data_facts`), which decide there whether a same-state write
    allows it."""
    edges = [e for e in state.in_edges(node) if e.dst_conn == conn]
    if len(edges) != 1 or edges[0].data.data is None:
        return None
    outer = edges[0].data.data
    if outer not in state.sdfg.arrays:
        return None
    return outer


@make_properties
class ContinueBlock(ControlFlowBlock):
    """Special control flow block to represent a continue inside of loops."""

    def __repr__(self):
        return f"ContinueBlock ({self.label})"

    def to_json(self, parent=None):
        tmp = super().to_json(parent)
        tmp["nodes"] = []
        tmp["edges"] = []
        return tmp


@make_properties
class BreakBlock(ControlFlowBlock):
    """Special control flow block to represent a continue inside of loops or switch / select blocks."""

    def __repr__(self):
        return f"BreakBlock ({self.label})"

    def to_json(self, parent=None):
        tmp = super().to_json(parent)
        tmp["nodes"] = []
        tmp["edges"] = []
        return tmp


@make_properties
class ReturnBlock(ControlFlowBlock):
    """Special control flow block to represent an early return out of the SDFG or a nested procedure / SDFG."""

    def __repr__(self):
        return f"ReturnBlock ({self.label})"

    def to_json(self, parent=None):
        tmp = super().to_json(parent)
        tmp["nodes"] = []
        tmp["edges"] = []
        return tmp


class StateSubgraphView(SubgraphView[nd.Node, mm.Memlet], DataflowGraphView):
    """A read-only subgraph view of an SDFG state."""

    def __init__(self, graph, subgraph_nodes):
        super().__init__(graph, subgraph_nodes)

    @property
    def sdfg(self) -> "SDFG":
        state: SDFGState = self.graph
        return state.sdfg


def rehome_claimed_block(block: ControlFlowBlock, sdfg: Optional["SDFG"]) -> None:
    """Point ``block``, everything below it and the nested SDFGs they hold at ``sdfg``.

    A nested SDFG keeps three back-references to where it sits -- ``parent`` (the state),
    ``parent_sdfg`` (the SDFG that state belongs to) and ``parent_nsdfg_node`` (the wrapping node).
    ``SDFGState.add_node`` maintains all three when it accepts a nested-SDFG node; an operation that
    accepts a whole BLOCK has to maintain them for the nested SDFGs inside it, or the block arrives
    claimed while its contents still name wherever they came from.

    Two ordinary constructions leave them unset, and neither is exotic: assembling a region while it
    is still detached (its ``sdfg`` is ``None``, so every nested SDFG added to one of its states
    records ``None``), and ``copy.deepcopy`` of a region that IS owned -- ``SDFG.__deepcopy__``
    resolves the parent through the memo, the owner is not in it because only the region was copied,
    and the self-repair branch does not fire because the original was never detached. Loop fission,
    loop specialization, guarded-loop partitioning and the segment-chain clones in parallelization
    prep all do the second. Both end at "Parent SDFG not properly set for nested SDFG node".

    Stops at nested-SDFG boundaries, and that is the right place to stop: a nested SDFG one level
    deeper was copied together with the state that owns it, so its references are already consistent
    and point inside that SDFG, which is where they belong.
    """
    blocks = [block]
    if isinstance(block, AbstractControlFlowRegion):
        # Reaches a ``ConditionalBlock``'s branches too: they are what its ``nodes()`` returns.
        blocks.extend(block.all_control_flow_blocks())
    for claimed in blocks:
        claimed.sdfg = sdfg
        if not isinstance(claimed, SDFGState):
            continue
        for node in claimed.nodes():
            if isinstance(node, nd.NestedSDFG) and node.sdfg is not None:
                node.sdfg.parent = claimed
                node.sdfg.parent_sdfg = sdfg
                node.sdfg.parent_nsdfg_node = node


def owned_children(owner: Union["AbstractControlFlowRegion", "SDFGState"]) -> list[ControlFlowBlock | nd.Node]:
    """The children the pre-order walk descends into below ``owner`` -- blocks of a region, nested-SDFG nodes
    of a state -- that ``owner`` still owns. A child moved elsewhere before ``owner`` let go of it (inlining
    adds the callee's blocks to the caller before dropping the callee) already hangs under its new owner."""
    if isinstance(owner, SDFGState):
        return [
            node
            for node in owner.nodes()
            if isinstance(node, nd.NestedSDFG) and node.sdfg is not None and node.sdfg.parent is owner
        ]
    return [child for child in owner.nodes() if child.parent_graph is owner]


def subtree_regions(unit: ControlFlowBlock | nd.Node) -> list["AbstractControlFlowRegion"]:
    """The regions below ``unit`` (a block or a nested-SDFG node) in pre-order, through owned children only."""
    result: list[AbstractControlFlowRegion] = []
    stack = [unit]
    while stack:
        current = stack.pop()
        if isinstance(current, nd.NestedSDFG):
            stack.append(current.sdfg)
            continue
        if isinstance(current, AbstractControlFlowRegion):
            result.append(current)
        if isinstance(current, (AbstractControlFlowRegion, SDFGState)):
            stack.extend(reversed(owned_children(current)))
    return result


def contributed_regions(block: ControlFlowBlock) -> list["AbstractControlFlowRegion"]:
    """The regions the pre-order walk reaches through ``block``: its own subtree if it is a region, the
    subtrees of the nested SDFGs it holds if it is a state."""
    return subtree_regions(block)


def last_region(unit: ControlFlowBlock | nd.Node) -> Optional["AbstractControlFlowRegion"]:
    """The last region the pre-order walk reaches through ``unit`` (a block or a nested-SDFG node), if any."""
    if isinstance(unit, nd.NestedSDFG):
        return last_region(unit.sdfg) if unit.sdfg else None
    if isinstance(unit, (AbstractControlFlowRegion, SDFGState)):
        for child in reversed(owned_children(unit)):
            found = last_region(child)
            if found is not None:
                return found
        return unit if isinstance(unit, AbstractControlFlowRegion) else None
    return None


def cfg_tree_list(region: "AbstractControlFlowRegion") -> list["AbstractControlFlowRegion"] | None:
    """The CFG list of the tree ``region`` belongs to: its root's, found the way ``reset_cfg_list`` climbs.

    A tree whose root never held a list of its own -- a deep copy, which carries none, or a nested copy,
    which carries an empty one -- gets its first one built here, and then ``None`` is returned: that list
    already holds every region of the tree, so there is nothing left to splice.
    """
    while True:
        if isinstance(region, dace.SDFG) and region.parent_sdfg is not None:
            region = region.parent_sdfg
        elif region._parent_graph is not None:
            region = region._parent_graph
        else:
            break
    cfg_list = region.__dict__.get("_cfg_list")
    if cfg_list and cfg_list[0] is region:
        return cfg_list
    cfg_list = list(region.all_control_flow_regions(recursive=True))
    for listed in cfg_list:
        listed._cfg_list = cfg_list
    return None


def owning_region(owner: Union["AbstractControlFlowRegion", "SDFGState"]) -> Optional["AbstractControlFlowRegion"]:
    """``owner`` if it is a region, else the region holding the state (``None`` for a detached state)."""
    return owner if isinstance(owner, AbstractControlFlowRegion) else owner.parent_graph


def preceding_region(
    owner: Union["AbstractControlFlowRegion", "SDFGState"], unit: ControlFlowBlock | nd.Node
) -> "AbstractControlFlowRegion":
    """The region the pre-order walk reaches right before the regions of ``unit``, a child of ``owner``."""
    siblings = owned_children(owner)
    position = next(i for i in range(len(siblings) - 1, -1, -1) if siblings[i] is unit)
    for sibling in reversed(siblings[:position]):
        found = last_region(sibling)
        if found is not None:
            return found
    if isinstance(owner, AbstractControlFlowRegion):
        return owner
    return preceding_region(owner.parent_graph, owner)


def register_regions(
    owner: Union["AbstractControlFlowRegion", "SDFGState"],
    unit: ControlFlowBlock | nd.Node,
    regions: list["AbstractControlFlowRegion"],
) -> None:
    """Splice ``regions``, just claimed through ``unit`` under ``owner``, into the tree's CFG list in place.

    ``cfg_id`` is a position in the list, so the regions go where a fresh ``reset_cfg_list`` would put them:
    right after the region the pre-order walk reaches before ``unit``.
    """
    region = owning_region(owner)
    if not regions or region is None:
        return
    cfg_list = cfg_tree_list(region)
    if cfg_list is None:
        return
    previous = preceding_region(owner, unit)
    # A block moved without leaving where it was first (inlining adds the callee's blocks to the caller
    # before dropping the callee; a lift adds a loop's blocks to its new body) is still listed there, in
    # this tree or another one: take it out there.
    previous_list = regions[0].__dict__.get("_cfg_list")
    if previous_list is not None:
        drop_listed(previous_list, regions)
    try:
        position = cfg_list.index(previous) + 1
    except ValueError:
        # The tree was already out of order before this call; only a full walk can place the regions.
        region.reset_cfg_list()
        return
    cfg_list[position:position] = regions
    for claimed in regions:
        claimed._cfg_list = cfg_list


def drop_listed(cfg_list: list["AbstractControlFlowRegion"], regions: list["AbstractControlFlowRegion"]) -> None:
    """Delete ``regions`` from ``cfg_list`` where they are listed, as one slice when they are contiguous."""
    try:
        start = cfg_list.index(regions[0])
    except ValueError:
        return  # a subtree is listed as a whole or not at all: its root is not, so neither is the rest
    if all(start + i < len(cfg_list) and cfg_list[start + i] is r for i, r in enumerate(regions)):
        del cfg_list[start : start + len(regions)]
        return
    for dropped in regions:
        for i, entry in enumerate(cfg_list):
            if entry is dropped:
                del cfg_list[i]
                break


def hangs_under(region: "AbstractControlFlowRegion", unit: ControlFlowBlock | nd.Node) -> bool:
    """Whether ``region`` still hangs below ``unit`` (a block, or a nested-SDFG node) in its tree."""
    current = region
    while current is not None:
        if current is unit or (isinstance(unit, nd.NestedSDFG) and current is unit.sdfg):
            return True
        if isinstance(current, dace.SDFG):
            if current.parent is unit:
                return True
            current = None if current.parent is None else current.parent.parent_graph
        else:
            current = current.parent_graph
    return False


def unregister_regions(
    owner: Union["AbstractControlFlowRegion", "SDFGState"],
    unit: ControlFlowBlock | nd.Node,
    regions: list["AbstractControlFlowRegion"],
) -> None:
    """Drop ``regions``, just released with ``unit`` from ``owner``'s tree, from its CFG list in place.

    A region that already moved elsewhere in the tree before ``unit`` left (an inlined callee's blocks) is
    kept. Released regions keep pointing at the list, as after a fresh ``reset_cfg_list``, which never
    reaches them.
    """
    region = owning_region(owner)
    if not regions or region is None:
        return
    cfg_list = cfg_tree_list(region)
    if cfg_list is None:
        return
    released = [r for r in regions if hangs_under(r, unit)]
    if released:
        drop_listed(cfg_list, released)


@make_properties
class AbstractControlFlowRegion(
    OrderedDiGraph[ControlFlowBlock, "dace.sdfg.InterstateEdge"], ControlGraphView, ControlFlowBlock, abc.ABC
):
    """
    Abstract superclass to represent all kinds of control flow regions in an SDFG.

    This is consequently one of the three main classes of control flow graph nodes, which include ``ControlFlowBlock`` s,
    ``SDFGState`` s, and nested ``AbstractControlFlowRegion`` s. An ``AbstractControlFlowRegion`` can further be either a
    region that directly contains a control flow graph (``ControlFlowRegion`` s and subclasses thereof), or something
    that acts like and has the same utilities as a control flow region, including the same API, but is itself not
    directly a single graph. An example of this is the ``ConditionalBlock``, which acts as a single control flow region
    to the outside, but contains multiple actual graphs (one per branch). As such, there are very few but important
    differences between the subclasses of ``AbstractControlFlowRegion`` s, such as how traversals are performed, how many
    start blocks there are, etc.
    """

    def __init__(
        self, label: str = "", sdfg: Optional["SDFG"] = None, parent: Optional["AbstractControlFlowRegion"] = None
    ):
        OrderedDiGraph.__init__(self)
        ControlGraphView.__init__(self)
        ControlFlowBlock.__init__(self, label, sdfg, parent)

        self._labels: set[str] = set()
        # Held as the block itself, not its position: removing a node shifts every position after it,
        # which would silently re-point the start block at a different block.
        self._start_block: int | None = None
        self._cached_start_block: ControlFlowBlock | None = None
        self._cfg_list: list[ControlFlowRegion] = [self]
        # Position of this CFG in ``_cfg_list`` when last computed (see ``cfg_id``)
        self._cfg_id_cache: int | None = None

    def get_meta_codeblocks(self) -> list[CodeBlock]:
        """
        Get a list of codeblocks used by the control flow region.
        This may include things such as loop control statements or conditions for branching etc.
        """
        return []

    def get_meta_read_memlets(self) -> list[mm.Memlet]:
        """
        Get read memlets used by the control flow region itself, such as in condition checks for conditional blocks, or
        in loop conditions for loops etc.
        """
        return []

    def replace_meta_accesses(self, replacements: dict[str, str]) -> None:
        """
        Replace accesses to specific data containers in reads or writes performed by the control flow region itself in
        meta accesses, such as in condition checks for conditional blocks or in loop conditions for loops, etc.

        :param replacements: A dictionary mapping the current data container names to the names of data containers with
                             which accesses to them should be replaced.
        """
        pass

    def propagate_memlets(
        self, border_memlets: dict[str, dict[str, mm.Memlet | None]], symbols: "SymbolResolver"
    ) -> None:
        """
        Propagate child-block memlets to this region boundary.

        The default implementation treats the region conservatively as
        straight-line control flow: it collects memlets from child states and
        nested regions, then merges them as if every collected contribution may
        reach the region boundary.

        :param border_memlets: A mapping from connector direction and name to
                               the accumulated border memlet. The mapping is
                               updated in-place.
        :param symbols: The ``SymbolResolver`` of the ongoing propagation.
        :note: ``border_memlets`` mapping is updated in-place.
        """
        from dace.sdfg import propagation as sdprop

        candidates = sdprop._make_border_memlets(border_memlets, as_lists=True)
        sdprop._collect_region_meta_read_candidates(self, candidates)

        for block in self.nodes():
            if isinstance(block, SDFGState):
                sdprop._collect_state_border_memlet_candidates(block, candidates)
            elif isinstance(block, AbstractControlFlowRegion):
                nested_memlets = sdprop._make_border_memlets(border_memlets)
                block.propagate_memlets(nested_memlets, symbols)
                sdprop._append_border_memlet_candidates(candidates, nested_memlets)

        # A loop's range holds for the candidates in its body, not for the border memlets around it
        inside = symbols.facts_at(self)
        facts = symbols.facts_at(self.parent_graph) if isinstance(self, LoopRegion) else inside
        for direction in border_memlets:
            for connector in border_memlets[direction]:
                propagated = sdprop._propagate_border_memlet_candidates(
                    candidates, self.sdfg.arrays, direction, connector, inside
                )
                if propagated is None:
                    continue

                array_name = propagated.data if propagated.data is not None else connector
                border_memlets[direction][connector] = sdprop._merge_border_memlet(
                    border_memlets[direction][connector], propagated, self.sdfg.arrays[array_name], facts
                )

    @property
    def root_sdfg(self) -> "SDFG":
        from dace.sdfg.sdfg import SDFG  # Avoid import loop

        if not isinstance(self.cfg_list[0], SDFG):
            raise RuntimeError("Root CFG is not of type SDFG")
        return self.cfg_list[0]

    def reset_cfg_list(self) -> list["AbstractControlFlowRegion"]:
        """
        Reset the CFG list when changes have been made to the SDFG's CFG tree.
        This collects all control flow graphs recursively and propagates the collection to all CFGs as the new CFG list.

        :return: The newly updated CFG list.
        """
        if isinstance(self, dace.SDFG) and self.parent_sdfg is not None:
            return self.parent_sdfg.reset_cfg_list()
        elif self._parent_graph is not None:
            return self._parent_graph.reset_cfg_list()
        else:
            # Propagate new CFG list to all children
            all_cfgs = list(self.all_control_flow_regions(recursive=True))
            seen = set()
            for i, g in enumerate(all_cfgs):
                g._cfg_list = all_cfgs
                # Also record the position of each CFG (its ``cfg_id``, i.e., its first occurrence in the list)
                if id(g) not in seen:
                    seen.add(id(g))
                    g._cfg_id_cache = i
        return self._cfg_list

    def update_cfg_list(self, cfg_list):
        """
        Given a collection of CFGs, add them all to the current SDFG's CFG list.
        Any CFGs already in the list are skipped, and the newly updated list is propagated across all CFGs in the CFG
        tree.

        :param cfg_list: The collection of CFGs to add to the CFG list.
        """
        # TODO: Refactor
        sub_cfg_list = self._cfg_list
        # Below the root every level hands its parent the whole shared list: an identity set keeps that linear.
        if cfg_list is not sub_cfg_list:
            present = {id(g) for g in sub_cfg_list}
            for g in cfg_list:
                if id(g) not in present:
                    present.add(id(g))
                    sub_cfg_list.append(g)
        ptarget = None
        if isinstance(self, dace.SDFG) and self.parent_sdfg is not None:
            ptarget = self.parent_sdfg
        elif self._parent_graph is not None:
            ptarget = self._parent_graph
        if ptarget is not None:
            ptarget.update_cfg_list(sub_cfg_list)
            self._cfg_list = ptarget.cfg_list
            for g in sub_cfg_list:
                g._cfg_list = self._cfg_list
        else:
            self._cfg_list = sub_cfg_list

    def state(self, state_id: int) -> SDFGState:
        node = self.node(state_id)
        if not isinstance(node, SDFGState):
            raise TypeError(f"The node with id {state_id} is not an SDFGState")
        return node

    def inline(self, lower_returns: bool = False) -> tuple[bool, Any]:
        """
        Inlines the control flow region into its parent control flow region (if it exists).

        :param lower_returns: Whether or not to remove explicit return blocks when inlining where possible. Defaults to
                              False.
        :return: True if the inlining succeeded, false otherwise.
        """
        parent = self.parent_graph
        if parent:
            # Add all region states and make sure to keep track of all the ones that need to be connected in the end.
            to_connect: OrderedSet[ControlFlowBlock] = OrderedSet()
            ends_context: set[ControlFlowBlock] = set()
            block_to_state_map: dict[ControlFlowBlock, SDFGState] = dict()
            for node in self.nodes():
                node.label = self.label + "_" + node.label
                if isinstance(node, ReturnBlock) and lower_returns and isinstance(parent, dace.SDFG):
                    # If a return block is being inlined into an SDFG, convert it into a regular state. Otherwise it
                    # remains as-is.
                    newnode = parent.add_state(node.label)
                    block_to_state_map[node] = newnode
                    if self.out_degree(node) == 0:
                        to_connect.add(newnode)
                        ends_context.add(newnode)
                else:
                    parent.add_node(node, ensure_unique_name=True)
                    if self.out_degree(node) == 0:
                        to_connect.add(node)
                        if isinstance(node, (BreakBlock, ContinueBlock, ReturnBlock)):
                            ends_context.add(node)

            # Add all region edges. Edges leaving a break, continue, or return block are never taken.
            for edge in self.edges():
                src = block_to_state_map[edge.src] if edge.src in block_to_state_map else edge.src
                dst = block_to_state_map[edge.dst] if edge.dst in block_to_state_map else edge.dst
                if isinstance(edge.src, (BreakBlock, ContinueBlock, ReturnBlock)):
                    parent.add_edge(src, dst, dace.InterstateEdge(condition="False"))
                else:
                    parent.add_edge(src, dst, edge.data)

            # Redirect all edges to the region to the internal start state.
            start_block = block_to_state_map.get(self.start_block, self.start_block)
            for b_edge in parent.in_edges(self):
                parent.add_edge(b_edge.src, start_block, b_edge.data)
                parent.remove_edge(b_edge)

            end_state = None
            if len(to_connect) > 0:
                end_state = parent.add_state(self.label + "_end")
                # Redirect all edges exiting the region to instead exit the end state.
                for a_edge in parent.out_edges(self):
                    parent.add_edge(end_state, a_edge.dst, a_edge.data)
                    parent.remove_edge(a_edge)

                for node in to_connect:
                    if node in ends_context:
                        parent.add_edge(node, end_state, dace.InterstateEdge(condition="False"))
                    else:
                        parent.add_edge(node, end_state, dace.InterstateEdge())
            # Remove the original control flow region (self) from the parent graph. The CFG list follows
            # every block move and the removal in place.
            parent.remove_node(self)

            return True, end_state

        return False, None

    def new_symbols(self, symbols: dict[str, dtypes.typeclass]) -> dict[str, dtypes.typeclass]:
        """
        Returns a mapping between the symbol defined by this control flow region and its type, if it exists.
        """
        return {}

    ###################################################################
    # CFG API methods

    def add_return(self, label=None) -> ReturnBlock:
        label = self._ensure_unique_block_name(label)
        block = ReturnBlock(label)
        self.add_node(block)
        return block

    def add_edge(self, src: ControlFlowBlock, dst: ControlFlowBlock, data: "dace.sdfg.InterstateEdge"):
        """Adds a new edge to the graph. Must be an InterstateEdge or a subclass thereof.

        :param u: Source node.
        :param v: Destination node.
        :param edge: The edge to add.
        """
        if not isinstance(src, ControlFlowBlock):
            raise TypeError("Expected ControlFlowBlock, got " + str(type(src)))
        if not isinstance(dst, ControlFlowBlock):
            raise TypeError("Expected ControlFlowBlock, got " + str(type(dst)))
        if not isinstance(data, dace.sdfg.InterstateEdge):
            raise TypeError("Expected InterstateEdge, got " + str(type(data)))
        # Only the DERIVED entry (`_cached_start_block`, resolved from the source nodes) goes stale
        # when `dst` gains a predecessor -- drop it and let `start_block` re-resolve. An EXPLICIT pin
        # (`_start_block`) is never touched: an entry with an incoming edge is the normal shape of any
        # cyclic region, whose back-edge necessarily targets the entry, so treating the new edge as
        # evidence the pin is wrong would discard the only thing that disambiguates such a region.
        if dst is self._cached_start_block:
            self._cached_start_block = None
        if data.assignments:
            self.extend_bound_names(assigned=data.assignments.keys())
        return super().add_edge(src, dst, data)

    def remove_edge(self, edge):
        self.forget_bound_names()
        super().remove_edge(edge)

    def _ensure_unique_block_name(self, proposed: str | None = None) -> str:
        # ``add_node`` and the ``label`` setter record every name; a removed block keeps its name reserved
        return utils.find_new_name(proposed or "block", self._labels)

    def add_node(
        self, node, is_start_block: bool = False, ensure_unique_name: bool = False, *, is_start_state: bool = None
    ):
        if not isinstance(node, ControlFlowBlock):
            raise TypeError("Expected ControlFlowBlock, got " + str(type(node)))

        if ensure_unique_name:
            node.label = self._ensure_unique_block_name(node.label)

        self._labels.add(node.label)
        super().add_node(node)
        self._cached_start_block = None
        if binds_names(node):
            self.forget_bound_names()
        node.parent_graph = self
        if isinstance(self, dace.SDFG):
            sdfg = self
        else:
            sdfg = self.sdfg
        # Claims ``node`` itself as well as everything below it, so a bare ``SDFGState`` carrying a
        # nested SDFG -- a cloned body state, say -- is re-homed like a region is.
        rehome_claimed_block(node, sdfg)
        if isinstance(node, SDFGState) and sdfg is not None:
            from dace.sdfg.symbol_repo import bound_names  # Avoid import loop

            sdfg.release_scope_bound_symbols(
                name for entry in node.nodes() if isinstance(entry, nd.EntryNode) for name in bound_names(entry)
            )
        # A loop the block brings binds its variable, which is then no SDFG symbol.
        if isinstance(node, AbstractControlFlowRegion) and sdfg is not None:
            sdfg.release_scope_bound_symbols(
                region.loop_variable
                for region in node.all_control_flow_regions()
                if isinstance(region, LoopRegion) and region.loop_variable and region.init_statement is not None
            )
        # ``cfg_id`` is a position in ``cfg_list``: the block's regions go where a reset would put them.
        register_regions(self, node, contributed_regions(node))
        start_block = is_start_block
        if is_start_state is not None:
            warnings.warn("is_start_state is deprecated, use is_start_block instead", DeprecationWarning)
            start_block = is_start_state

        if start_block:
            self._start_block = len(self.nodes()) - 1
            self._cached_start_block = node

    def remove_node(self, node: ControlFlowBlock) -> None:
        # Re-resolve the start-block index by identity around removal.
        if self._start_block is not None and 0 <= self._start_block < self.number_of_nodes():
            start_block = self.node(self._start_block)
        else:
            start_block = None
            self._start_block = None
        # A block already added to another region (and so re-parented) moved: nothing leaves the tree.
        released = contributed_regions(node) if node.parent_graph is self else []
        super().remove_node(node)
        unregister_regions(self, node, released)
        self._cached_start_block = None
        self.forget_bound_names()
        if start_block is node:
            # The pin named the block just removed. Re-pin to the region's new unique entry:
            # dropping it looks harmless because the getter falls back to source_nodes(), but that
            # fallback never writes _start_block and to_json() serializes it, so a graph rewritten
            # twice differs from the same graph rewritten once.
            sources = self.source_nodes()
            self._start_block = self.node_id(sources[0]) if len(sources) == 1 else None
        elif start_block is not None:
            self.start_block = self.node_id(start_block)
        else:
            self._start_block = None

    def reorder_nodes(self, order):
        # `_start_block` is an index too, so a permutation moves the pinned block out from under
        # it. Re-resolve by identity, like `remove_node` does.
        start_block = self.node(self._start_block) if self._start_block is not None else None
        before = contributed_regions(self)
        super().reorder_nodes(order)
        # The subtree keeps its place in the CFG list; only the order of the children's regions changes.
        cfg_list = cfg_tree_list(self) or []
        start = next((i for i, entry in enumerate(cfg_list) if entry is self), None)
        if start is not None and all(cfg_list[start + i] is r for i, r in enumerate(before)):
            cfg_list[start : start + len(before)] = contributed_regions(self)
        self._cached_start_block = None
        if start_block is not None:
            self._start_block = self.node_id(start_block)

    def add_state(self, label=None, is_start_block=False, *, is_start_state: bool | None = None) -> SDFGState:
        label = self._ensure_unique_block_name(label)
        state = SDFGState(label)
        start_block = is_start_block
        if is_start_state is not None:
            warnings.warn("is_start_state is deprecated, use is_start_block instead", DeprecationWarning)
            start_block = is_start_state
        self.add_node(state, is_start_block=start_block)
        return state

    def add_state_before(
        self,
        state: ControlFlowBlock,
        label=None,
        is_start_block=False,
        condition: CodeBlock | None = None,
        assignments: dict | None = None,
        *,
        is_start_state: bool | None = None,
    ) -> SDFGState:
        """Adds a new SDFG state before an existing state, reconnecting predecessors to it instead.

        :param state: The block to prepend the new state before.
        :param label: State label.
        :param is_start_block: If True, resets scope block starting state to this state.
        :param condition: Transition condition of the newly created edge between state and the new state.
        :param assignments: Assignments to perform upon transition.
        :return: A new SDFGState object.
        """
        new_state = self.add_state(label, is_start_block=is_start_block, is_start_state=is_start_state)
        # Reconnect
        for e in self.in_edges(state):
            self.remove_edge(e)
            self.add_edge(e.src, new_state, e.data)
        # Add the new edge
        self.add_edge(new_state, state, dace.sdfg.InterstateEdge(condition=condition, assignments=assignments))
        return new_state

    def add_state_after(
        self,
        state: ControlFlowBlock,
        label=None,
        is_start_block=False,
        condition: CodeBlock | None = None,
        assignments: dict | None = None,
        *,
        is_start_state: bool | None = None,
    ) -> SDFGState:
        """Adds a new SDFG state after an existing state, reconnecting it to the successors instead.

        :param state: The block to append the new state after.
        :param label: State label.
        :param is_start_block: If True, resets scope block starting state to this state.
        :param condition: Transition condition of the newly created edge between state and the new state.
        :param assignments: Assignments to perform upon transition.
        :return: A new SDFGState object.
        """
        new_state = self.add_state(label, is_start_block=is_start_block, is_start_state=is_start_state)
        # Reconnect
        for e in self.out_edges(state):
            self.remove_edge(e)
            self.add_edge(new_state, e.dst, e.data)
        # Add the new edge
        self.add_edge(state, new_state, dace.sdfg.InterstateEdge(condition=condition, assignments=assignments))
        return new_state

    ###################################################################
    # Traversal methods

    def all_control_flow_regions(
        self, recursive=False, load_ext=False, parent_first=True
    ) -> Iterator["AbstractControlFlowRegion"]:
        """Iterate over this and all nested control flow regions."""
        if parent_first:
            yield from self.control_flow_regions_preorder(recursive, load_ext)
            return
        for block in self.nodes():
            if isinstance(block, SDFGState) and recursive:
                for node in block.nodes():
                    if isinstance(node, nd.NestedSDFG):
                        if node.sdfg:
                            yield from node.sdfg.all_control_flow_regions(
                                recursive=recursive, load_ext=load_ext, parent_first=parent_first
                            )
                        elif load_ext:
                            node.load_external(block)
                            yield from node.sdfg.all_control_flow_regions(
                                recursive=recursive, load_ext=load_ext, parent_first=parent_first
                            )
            elif isinstance(block, AbstractControlFlowRegion):
                yield from block.all_control_flow_regions(
                    recursive=recursive, load_ext=load_ext, parent_first=parent_first
                )
        if not parent_first:
            yield self

    def control_flow_regions_preorder(self, recursive: bool, load_ext: bool) -> Iterator["AbstractControlFlowRegion"]:
        """``all_control_flow_regions(parent_first=True)`` with an explicit stack instead of one generator per level."""
        yield self
        # (remaining items, their state, or None for a region's blocks)
        stack: list[tuple[Iterator[Any], SDFGState | None]] = [(iter(self.nodes()), None)]
        while stack:
            items, owner = stack[-1]
            item = next(items, None)
            if item is None:
                stack.pop()
            elif owner is not None:
                if isinstance(item, nd.NestedSDFG):
                    if not item.sdfg and load_ext:
                        item.load_external(owner)
                    if item.sdfg:
                        yield item.sdfg
                        stack.append((iter(item.sdfg.nodes()), None))
            elif isinstance(item, SDFGState):
                if recursive and item.number_of_nodes() > 0:
                    stack.append((iter(item.nodes()), item))
            elif isinstance(item, AbstractControlFlowRegion):
                yield item
                stack.append((iter(item.nodes()), None))

    def all_sdfgs_recursive(self, load_ext=False) -> Iterator["SDFG"]:
        """Iterate over this and all nested SDFGs."""
        for cfg in self.all_control_flow_regions(recursive=True, load_ext=load_ext):
            if isinstance(cfg, dace.SDFG):
                yield cfg

    def states(self) -> Iterator[SDFGState]:
        """Iterate over all states in this control flow graph, recursing into nested control flow regions."""
        for block in self.nodes():
            if isinstance(block, SDFGState):
                yield block
            elif isinstance(block, AbstractControlFlowRegion):
                yield from block.states()

    def num_states(self) -> int:
        """The number of states in this control flow graph, nested control flow regions included."""
        # ``len(list(self.states()))`` would build a list of every state only to count it
        return sum(1 for _ in self.states())

    def all_control_flow_blocks(self, recursive=False) -> Iterator[ControlFlowBlock]:
        """Iterate over all control flow blocks in this control flow graph."""
        for cfg in self.all_control_flow_regions(recursive=recursive):
            yield from cfg.nodes()

    def all_interstate_edges(self, recursive=False) -> Iterator[Edge["dace.sdfg.InterstateEdge"]]:
        """Iterate over all interstate edges in this control flow graph."""
        for cfg in self.all_control_flow_regions(recursive=recursive):
            yield from cfg.edges()

    ###################################################################
    # Inherited / Overrides

    def _used_symbols_internal(
        self,
        all_symbols: bool,
        defined_syms: set | None = None,
        free_syms: set | None = None,
        used_before_assignment: set | None = None,
        keep_defined_in_mapping: bool = False,
        with_contents: bool = True,
        partially_defined: set | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        """``partially_defined`` holds the symbols in ``defined_syms`` that only some paths assign (one arm of a
        conditional): a read of one still needs the caller's value."""
        defined_syms = set() if defined_syms is None else defined_syms
        free_syms = set() if free_syms is None else free_syms
        used_before_assignment = set() if used_before_assignment is None else used_before_assignment
        partially_defined = set() if partially_defined is None else partially_defined
        if with_contents:
            try:
                ordered_blocks = self.bfs_nodes(self.start_block)
            except ValueError:  # Failsafe (e.g., for invalid or empty SDFGs)
                ordered_blocks = self.nodes()

            for block in ordered_blocks:
                state_symbols = set()
                if isinstance(block, (ControlFlowRegion, ConditionalBlock)):
                    b_free_syms, b_defined_syms, b_used_before_syms = block._used_symbols_internal(
                        all_symbols,
                        defined_syms,
                        free_syms,
                        used_before_assignment,
                        keep_defined_in_mapping,
                        with_contents,
                        partially_defined=partially_defined,
                    )
                    free_syms |= b_free_syms
                    defined_syms |= b_defined_syms
                    used_before_assignment |= b_used_before_syms
                    state_symbols = b_free_syms
                else:
                    state_symbols = block.used_symbols(all_symbols, keep_defined_in_mapping, with_contents)
                    free_syms |= state_symbols
                    # A block reading a symbol nothing has assigned yet needs the caller's value
                    used_before_assignment.update(state_symbols - (defined_syms - partially_defined))

                # Add free inter-state symbols
                for e in self.out_edges(block):
                    # NOTE: First we get the true InterstateEdge free symbols, then we compute the newly defined symbols
                    # by subracting the (true) free symbols from the edge's assignment keys. This way we can correctly
                    # compute the symbols that are used before being assigned.
                    efsyms = e.data.used_symbols(all_symbols)
                    # collect symbols representing data containers
                    dsyms = {sym for sym in efsyms if sym in self.sdfg.arrays}
                    for d in dsyms:
                        efsyms |= {str(sym) for sym in self.sdfg.arrays[d].used_symbols(all_symbols)}
                    assigned = set(e.data.assignments.keys()) - (efsyms | state_symbols)
                    used_before_assignment.update(efsyms - (defined_syms - partially_defined))
                    defined_syms |= assigned
                    partially_defined -= assigned
                    free_syms |= efsyms

        # Remove symbols that were used before they were assigned.
        defined_syms -= used_before_assignment

        if isinstance(self, dace.SDFG):
            # Remove from defined symbols those that are in the symbol mapping
            if self.parent_nsdfg_node is not None and keep_defined_in_mapping:
                defined_syms -= set(self.parent_nsdfg_node.symbol_mapping.keys())

            # Add the set of SDFG symbol parameters
            # If all_symbols is False, those symbols would only be added in the case of non-Python tasklets
            if all_symbols:
                free_syms |= set(self.symbols.keys())

        # Subtract symbols defined in inter-state edges and constants from the list of free symbols.
        free_syms -= defined_syms

        return free_syms, defined_syms, used_before_assignment

    def to_json(self, parent=None):
        graph_json = OrderedDiGraph.to_json(self)
        block_json = ControlFlowBlock.to_json(self, parent)
        graph_json.update(block_json)

        graph_json["cfg_list_id"] = int(self.cfg_id)
        graph_json["start_block"] = self._start_block

        return graph_json

    @classmethod
    def from_json(cls, json_obj, context=None):
        context = context or {"sdfg": None, "parent_graph": None}
        _type = json_obj["type"]
        if _type != cls.__name__:
            raise TypeError("Class type mismatch")

        nodes = json_obj["nodes"]
        edges = json_obj["edges"]

        ret = cls(label=json_obj["label"], sdfg=context["sdfg"])

        dace.serialize.set_properties_from_json(ret, json_obj, context=context)

        nodelist = []
        for n in nodes:
            nci = copy.copy(context)
            nci["parent_graph"] = ret

            block = dace.serialize.from_json(n, context=nci)
            ret.add_node(block)
            nodelist.append(block)

        for e in edges:
            e = dace.serialize.from_json(e, context=context)
            ret.add_edge(nodelist[int(e.src)], nodelist[int(e.dst)], e.data)

        if json_obj.get("start_block") is not None:
            ret._start_block = json_obj["start_block"]

        return ret

    ###################################################################
    # Getters, setters, and builtins

    def __str__(self):
        return ControlFlowBlock.__str__(self)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__} ({self.label})"

    @property
    def cfg_list(self) -> list["ControlFlowRegion"]:
        return self._cfg_list

    @property
    def cfg_id(self) -> int:
        """
        Returns the unique index of the current CFG within the current tree of CFGs (Top-level CFG/SDFG is 0, nested
        CFGs/SDFGs are greater).
        """
        cfg_list = self.cfg_list
        # The index found last time is still correct if this CFG is still at that position
        index = self._cfg_id_cache
        if index is None or index >= len(cfg_list) or cfg_list[index] is not self:
            index = cfg_list.index(self)
            self._cfg_id_cache = index
        return index

    @property
    def start_block(self):
        """Returns the starting block of this ControlFlowGraph."""
        if self._cached_start_block is not None:
            return self._cached_start_block

        source_nodes = self.source_nodes()
        if len(source_nodes) == 1:
            self._cached_start_block = source_nodes[0]
            return source_nodes[0]
        # If the starting block is ambiguous allow manual override.
        if self._start_block is not None:
            self._cached_start_block = self.node(self._start_block)
            return self._cached_start_block
        raise ValueError(
            "Ambiguous or undefined starting block for ControlFlowGraph, "
            'please use "is_start_block=True" when adding the '
            'starting block with "add_state" or "add_node"'
        )

    @start_block.setter
    def start_block(self, block_id):
        """Manually sets the starting block of this ControlFlowGraph.

        :param block_id: The node ID (use `node_id(block)`) of the block to set.
        """
        if block_id < 0 or block_id >= self.number_of_nodes():
            raise ValueError("Invalid state ID")
        self._start_block = block_id
        self._cached_start_block = None


@make_properties
class ControlFlowRegion(AbstractControlFlowRegion):
    """
    A ``ControlFlowRegion`` represents a control flow graph node that itself contains a control flow graph.

    This can be an arbitrary control flow graph, but may also be a specific type of control flow region with additional
    semantics, such as a loop or a function call.
    """

    def __init__(self, label="", sdfg=None, parent=None):
        super().__init__(label, sdfg, parent)


@make_properties
class LoopRegion(ControlFlowRegion):
    """
    A control flow region that represents a loop.

    Like in traditional programming languages, a loop has a condition that is checked before each iteration.
    It may have zero or more initialization statements that are executed before the first loop iteration, and zero or
    more update statements that are executed after each iteration. For example, a loop with only a condition and neither
    an initialization nor an update statement is equivalent to a while loop, while a loop with initialization and update
    statements represents a for loop. Loops may additionally be inverted, meaning that the condition is checked after
    the first iteration instead of before.

    A loop region, like any other control flow region, has a single distinct entry / start block, and one or more
    exit blocks. Exit blocks are blocks that have no outgoing edges or only conditional outgoing edges. Whenever an
    exit block finshes executing, one iteration of the loop is completed.

    Loops may have an arbitrary number of break states. Whenever a break state finishes executing, the loop is exited
    immediately. A loop may additionally have an arbitrary number of continue states. Whenever a continue state finishes
    executing, the next iteration of the loop is started immediately (with execution of the update statement(s), if
    present).
    """

    update_statement = CodeProperty(
        serialize_if=lambda ustmnt: ustmnt is not None,
        allow_none=True,
        default=None,
        category="Semantics",
        desc="The loop update statement. May be None if the update happens elsewhere.",
    )
    init_statement = CodeProperty(
        serialize_if=lambda istmnt: istmnt is not None,
        allow_none=True,
        default=None,
        category="Semantics",
        desc="The loop init statement. May be None if the initialization happens elsewhere.",
    )
    loop_condition = CodeProperty(allow_none=True, default=None, category="Semantics", desc="The loop condition")
    inverted = Property(
        dtype=bool,
        default=False,
        category="Semantics",
        desc="If True, the loop condition is checked after the first iteration.",
    )
    update_before_condition = Property(
        dtype=bool,
        default=True,
        category="Semantics",
        desc="If False, the loop condition is checked before the update statement is"
        " executed. This only applies to inverted loops, turning them from a typical "
        "do-while style into a while(true) with a break before the update (at the end "
        "of an iteration) if the condition no longer holds.",
    )
    loop_variable = Property(dtype=str, default="", category="Semantics", desc="The loop variable, if given")
    unroll = Property(
        dtype=bool,
        default=False,
        category="Scheduling",
        desc="If True, indicates that this loop should be unrolled during code generation.",
    )
    unroll_factor = Property(
        dtype=int,
        default=0,
        category="Scheduling",
        desc="If unrolling is enabled, the factor by which to unroll the loop.",
    )
    pinned_sequential = Property(
        dtype=bool,
        default=False,
        desc="If True, this loop is a deliberate sequential fallback (e.g. the else branch of an "
        "``if cond: parallel else: sequential`` specialization) and parallelizing passes "
        "(``LoopToMap`` / ``LoopToReduce``) must leave it as a loop.",
    )
    pinned_by = Property(
        dtype=str,
        default="",
        desc="Who set ``pinned_sequential``: the pass that pinned the loop and why, which the CPF comment names; "
        "empty for a pin the input SDFG carries (a user schedule).",
    )
    known_parallel = Property(
        dtype=bool,
        default=False,
        desc="If True, the iterations were independent by construction (a map lowered to this loop, or a piece of "
        "one) when ``known_parallel_signature`` was taken; it holds only while the loop still matches it "
        "(``loop_analysis.is_known_parallel``), and ``LoopToMap`` then lifts it without a dependence test.",
        serialize_if=lambda loop: loop.known_parallel,
    )
    known_parallel_signature = Property(
        dtype=str,
        default="",
        desc="The header and body of the loop when it was marked known-parallel",
        serialize_if=lambda loop: bool(loop.known_parallel_signature),
    )
    conflict_free_writes = ListProperty(
        element_type=str,
        desc="Containers whose writes no two iterations collide on (the containers the map this loop came from "
        "wrote); they hold while the header still matches ``conflict_free_header``, whatever the body becomes.",
        serialize_if=lambda loop: bool(loop.conflict_free_writes),
    )
    conflict_free_header = Property(
        dtype=str,
        default="",
        desc="The loop header when ``conflict_free_writes`` was recorded",
        serialize_if=lambda loop: bool(loop.conflict_free_header),
    )
    pipeline_depth = Property(
        dtype=int,
        default=0,
        category="Scheduling",
        desc="Number of buffers the staged loads of this loop rotate through (multiple buffering). 0 or 1 disables "
        "it. ``LowerMultipleBuffering`` lowers loops with a depth of 2 or more, and ``InsertAsyncWaits`` pipelines their "
        "asynchronous memory engine (TMA) loads.",
    )

    def __init__(
        self,
        label: str,
        condition_expr: str | CodeBlock | None = None,
        loop_var: str | None = None,
        initialize_expr: str | CodeBlock | None = None,
        update_expr: str | CodeBlock | None = None,
        inverted: bool = False,
        sdfg: Optional["SDFG"] = None,
        update_before_condition: bool = True,
        unroll: bool = False,
        unroll_factor: int = 0,
        pipeline_depth: int = 0,
    ):
        super().__init__(label, sdfg)

        if initialize_expr is None or isinstance(initialize_expr, CodeBlock):
            self.init_statement = initialize_expr
        else:
            self.init_statement = CodeBlock(initialize_expr)

        if condition_expr is None:
            self.loop_condition = CodeBlock("True")
        elif isinstance(condition_expr, CodeBlock):
            self.loop_condition = condition_expr
        else:
            self.loop_condition = CodeBlock(condition_expr)

        if update_expr is None or isinstance(update_expr, CodeBlock):
            self.update_statement = update_expr
        else:
            self.update_statement = CodeBlock(update_expr)

        self.loop_variable = loop_var or ""
        self.inverted = inverted
        self.update_before_condition = update_before_condition
        self.unroll = unroll
        self.unroll_factor = unroll_factor
        self.pipeline_depth = pipeline_depth
        self._new_symbols_key = None
        self._new_symbols_value = {}

    def inline(self, lower_returns: bool = False) -> tuple[bool, Any]:
        """
        Inlines the loop region into its parent control flow region.

        :param lower_returns: Whether or not to remove explicit return blocks when inlining where possible. Defaults to
                              False.
        :return: True if the inlining succeeded, false otherwise.
        """
        parent = self.parent_graph
        if not parent:
            raise RuntimeError("No top-level SDFG present to inline into")

        # Avoid circular imports
        from dace.frontend.python import astutils

        # Check that the loop initialization and update statements each only contain assignments, if the loop has any.
        if self.init_statement is not None:
            if isinstance(self.init_statement.code, list):
                for stmt in self.init_statement.code:
                    if not isinstance(stmt, astutils.ast.Assign):
                        return False, None
        if self.update_statement is not None:
            if isinstance(self.update_statement.code, list):
                for stmt in self.update_statement.code:
                    if not isinstance(stmt, astutils.ast.Assign):
                        return False, None

        # First recursively inline any other contained control flow regions other than loops to ensure break, continue,
        # and return are inlined correctly.
        def recursive_inline_cf_regions(region: ControlFlowRegion) -> None:
            for block in region.nodes():
                if (isinstance(block, ControlFlowRegion) or isinstance(block, ConditionalBlock)) and not isinstance(
                    block, LoopRegion
                ):
                    recursive_inline_cf_regions(block)
                    block.inline(lower_returns=lower_returns)

        recursive_inline_cf_regions(self)

        # Add all boilerplate loop states necessary for the structure.
        init_state = parent.add_state(self.label + "_init")
        guard_state = parent.add_state(self.label + "_guard")
        end_state = parent.add_state(self.label + "_end")
        loop_latch_state = parent.add_state(self.label + "_latch")

        # Add all loop states and make sure to keep track of all the ones that need to be connected in the end.
        # Return blocks are inlined as-is. If the parent graph is an SDFG, they are converted to states, otherwise
        # they are left as explicit exit blocks.
        connect_to_latch: OrderedSet[SDFGState] = OrderedSet()
        connect_to_end: OrderedSet[SDFGState] = OrderedSet()
        block_to_state_map: dict[ControlFlowBlock, SDFGState] = dict()
        for node in self.nodes():
            node.label = self.label + "_" + node.label
            if isinstance(node, BreakBlock):
                newnode = parent.add_state(node.label)
                connect_to_end.add(newnode)
                block_to_state_map[node] = newnode
            elif isinstance(node, ContinueBlock):
                newnode = parent.add_state(node.label)
                connect_to_latch.add(newnode)
                block_to_state_map[node] = newnode
            elif isinstance(node, ReturnBlock) and isinstance(parent, dace.SDFG):
                newnode = parent.add_state(node.label)
                block_to_state_map[node] = newnode
            else:
                if self.out_degree(node) == 0:
                    connect_to_latch.add(node)
                parent.add_node(node, ensure_unique_name=True)

        # Add all internal loop edges. Edges leaving a break, continue, or return block are never taken.
        for edge in self.edges():
            src = block_to_state_map[edge.src] if edge.src in block_to_state_map else edge.src
            dst = block_to_state_map[edge.dst] if edge.dst in block_to_state_map else edge.dst
            if isinstance(edge.src, (BreakBlock, ContinueBlock, ReturnBlock)):
                parent.add_edge(src, dst, dace.InterstateEdge(condition="False"))
            else:
                parent.add_edge(src, dst, edge.data)

        # Redirect all edges to the loop to the init state.
        for b_edge in parent.in_edges(self):
            parent.add_edge(b_edge.src, init_state, b_edge.data)
            parent.remove_edge(b_edge)
        # Redirect all edges exiting the loop to instead exit the end state.
        for a_edge in parent.out_edges(self):
            parent.add_edge(end_state, a_edge.dst, a_edge.data)
            parent.remove_edge(a_edge)

        # Add an initialization edge that initializes the loop variable if applicable.
        init_edge = dace.InterstateEdge()
        if self.init_statement is not None:
            init_edge.assignments = {}
            for stmt in self.init_statement.code:
                assign: astutils.ast.Assign = stmt
                init_edge.assignments[assign.targets[0].id] = astutils.unparse(assign.value)
        start_block = block_to_state_map.get(self.start_block, self.start_block)
        if self.inverted:
            parent.add_edge(init_state, start_block, init_edge)
        else:
            parent.add_edge(init_state, guard_state, init_edge)

        # Connect the loop tail.
        update_edge = dace.InterstateEdge()
        if self.update_statement is not None:
            update_edge.assignments = {}
            for stmt in self.update_statement.code:
                assign: astutils.ast.Assign = stmt
                update_edge.assignments[assign.targets[0].id] = astutils.unparse(assign.value)
        parent.add_edge(loop_latch_state, guard_state, update_edge)

        # Add condition checking edges and connect the guard state.
        cond_expr = self.loop_condition.code
        parent.add_edge(guard_state, end_state, dace.InterstateEdge(CodeBlock(astutils.negate_expr(cond_expr)).code))
        parent.add_edge(guard_state, start_block, dace.InterstateEdge(CodeBlock(cond_expr).code))

        # Connect any end states from the loop's internal state machine to the tail state so they end a
        # loop iteration. Do the same for any continue states, and connect any break states to the end of the loop.
        for node in connect_to_latch:
            parent.add_edge(node, loop_latch_state, dace.InterstateEdge())
        for node in connect_to_end:
            parent.add_edge(node, end_state, dace.InterstateEdge())

        parent.remove_node(self)

        sdfg = parent if isinstance(parent, dace.SDFG) else parent.sdfg
        sdfg.reset_cfg_list()

        return True, (init_state, guard_state, end_state)

    def can_normalize(self) -> tuple[bool, bool]:
        """
        Checks if the loop region can be normalized, meaning that it starts from 0 and increments by 1.

        :return: A tuple of two booleans indicating if the loop init and step can be normalized.
        """

        # Avoid cyclic import
        from dace.transformation.passes.analysis import loop_analysis

        # If loop information cannot be determined, we cannot normalize
        start = loop_analysis.get_init_assignment(self)
        step = loop_analysis.get_loop_stride(self)
        itervar = self.loop_variable
        if start is None or step is None or itervar is None:
            return False, False

        # If we cannot symbolically match the loop condition, we cannot normalize
        condition = symbolic.pystr_to_symbolic(self.loop_condition.as_string)
        itersym = symbolic.pystr_to_symbolic(itervar)
        a = sympy.Wild("a")
        if (
            condition.match(itersym < a) is None
            and condition.match(itersym <= a) is None
            and condition.match(itersym > a) is None
            and condition.match(itersym >= a) is None
        ):
            return False, False

        # Get a list of all defined symbols in the loop body
        defined_syms = set()
        for edge, _ in self.all_edges_recursive():
            if isinstance(edge.data, dace.InterstateEdge):
                defined_syms.update(edge.data.assignments.keys())

        # Check if we can normalize loop init
        # Iteration variable not altered in the loop body and Init is not zero
        can_norm_init = itervar not in defined_syms and symbolic.resolve_symbol_to_constant(start, self.sdfg) != 0

        # Check if we can normalize loop step
        # Iteration variable not altered in the loop body, increment not altered in body, step does not contain iteration variable, and Step is not one
        step_free_syms = {str(s) for s in step.free_symbols}
        can_norm_step = (
            itervar not in defined_syms
            and step_free_syms.isdisjoint(defined_syms)
            and step_free_syms.isdisjoint({itervar})
            and symbolic.resolve_symbol_to_constant(step, self.sdfg) != 1
        )

        # Return the results
        return can_norm_init, can_norm_step

    def normalize(self) -> bool:
        """
        Normalizes the loop region, meaning that it starts from 0 and increments by 1, if possible.
        Partially normalizes if only one of the two is possible.

        :return: True if the loop was normalized, False otherwise.
        """

        # Avoid cyclic import
        from dace.transformation.passes.analysis import loop_analysis

        # Check if the loop can be normalized
        norm_init, norm_step = self.can_normalize()
        if not (norm_init or norm_step):
            return False

        start = loop_analysis.get_init_assignment(self)
        step = loop_analysis.get_loop_stride(self)
        itervar = self.loop_variable

        # Create the conversion expression
        if norm_init and norm_step:
            val = f"{itervar} * {step} + {start}"
        elif norm_init:
            val = f"{itervar} + {start}"
        elif norm_step:
            val = f"{itervar} * {step}"

        # Replace each occurrence of the old iteration variable with the new one in the loop body, but not in the loop header
        new_iter = self.sdfg.find_new_symbol(f"{itervar}_norm")
        old_loop_init = copy.deepcopy(self.init_statement)
        old_loop_cond = copy.deepcopy(self.loop_condition)
        old_loop_step = copy.deepcopy(self.update_statement)

        self.replace_dict({itervar: new_iter}, replace_keys=False)
        self.init_statement = old_loop_init
        self.loop_condition = old_loop_cond
        self.update_statement = old_loop_step

        # Add new state before the loop to compute the new iteration symbol
        start_state = self.start_block
        self.add_state_before(start_state, is_start_block=True, assignments={new_iter: val})

        # Adjust loop header
        if norm_init:
            self.init_statement = CodeBlock(f"{itervar} = 0")
        if norm_step:
            self.update_statement = CodeBlock(f"{itervar} = {itervar} + 1")

        # Compute new condition
        condition = symbolic.pystr_to_symbolic(self.loop_condition.as_string)
        itersym = symbolic.pystr_to_symbolic(itervar)

        # Find condition by matching expressions
        end: sympy.Expr | None = None
        a = sympy.Wild("a")
        op = ""
        match = condition.match(itersym < a)
        if match:
            op = "<"
            end = match[a]
        if end is None:
            match = condition.match(itersym <= a)
            if match:
                op = "<="
                end = match[a]
        if end is None:
            match = condition.match(itersym > a)
            if match:
                op = ">"
                end = match[a]
        if end is None:
            match = condition.match(itersym >= a)
            if match:
                op = ">="
                end = match[a]
        if len(op) == 0:
            raise ValueError("Cannot match loop condition for loop normalization")

        # Invert the operator for reverse loops
        is_reverse = step < 0
        if is_reverse:
            if op == "<":
                op = ">="
            elif op == "<=":
                op = ">"
            elif op == ">":
                op = "<="
            elif op == ">=":
                op = "<"

            # swap start and end
            start, end = end, start

            # negate step
            step = -step

        if norm_init and norm_step:
            new_condition = f"{itersym} {op} (({end}) - ({start})) / {step}"
        elif norm_init:
            new_condition = f"{itersym} {op} ({end}) - ({start})"
        elif norm_step:
            new_condition = f"{itersym} {op} ({end}) / {step}"

        if is_reverse:
            new_condition = f"{new_condition} + 1"

        self.loop_condition = CodeBlock(new_condition)
        return True

    def get_meta_codeblocks(self):
        codes = [self.loop_condition]
        if self.init_statement:
            codes.append(self.init_statement)
        if self.update_statement:
            codes.append(self.update_statement)
        return codes

    def get_meta_read_memlets(
        self, arrays: dict[str, dt.Data] | None = None, include_scalars: bool = False
    ) -> list[mm.Memlet]:
        """
        Get a list of all (read) memlets in meta codeblocks.

        :param arrays: An optional dictionary mapping array names to their data descriptors.
            If not not given defaults to ``self.sdfg.arrays``.
        :param include_scalars: If True, include Memlets for scalar accesses. Defaults to False to be backwards compatible.
        """
        # Avoid cyclic imports.
        from dace.sdfg.sdfg import memlets_in_ast

        arrays = arrays if arrays is not None else self.sdfg.arrays

        read_memlets = memlets_in_ast(self.loop_condition.code[0], arrays, include_scalars=include_scalars)
        if self.init_statement:
            read_memlets.extend(memlets_in_ast(self.init_statement.code[0], arrays, include_scalars=include_scalars))
        if self.update_statement:
            read_memlets.extend(memlets_in_ast(self.update_statement.code[0], arrays, include_scalars=include_scalars))
        return read_memlets

    def read_and_write_sets(self) -> tuple[set[AnyStr], set[AnyStr]]:
        read_set, write_set = super().read_and_write_sets()
        if self.sdfg is not None:
            # Init / condition / update are the loop's own reads, invisible to nodes()/edges() below.
            arrays = self.sdfg.arrays.keys()
            for code in self.get_meta_codeblocks():
                read_set |= code.get_free_symbols() & arrays
        return read_set, write_set

    def replace_meta_accesses(self, replacements):
        if self.loop_variable in replacements:
            self.loop_variable = str(replacements[self.loop_variable])
        replace_in_codeblock(self.loop_condition, replacements)
        if self.init_statement:
            replace_in_codeblock(self.init_statement, replacements)
        if self.update_statement:
            replace_in_codeblock(self.update_statement, replacements)

    def propagate_memlets(
        self, border_memlets: dict[str, dict[str, mm.Memlet | None]], symbols: "SymbolResolver"
    ) -> None:
        """
        Propagate memlets across a loop region boundary.

        When the loop trip count can be derived from the loop metadata, the
        region propagates its candidate memlets through that symbolic iteration
        range. Inverted loops are split into their unconditional first
        iteration and the remaining iterations. Loops that cannot be analyzed
        precisely fall back to the conservative base-region behavior.

        :param border_memlets: A mapping from connector direction and name to
                               the accumulated border memlet. The mapping is
                               updated in-place.
        :param symbols: The ``SymbolResolver`` of the ongoing propagation.
        :note: ``border_memlets`` mapping is updated in-place.
        """
        # The range holds for the candidates in the body, not for the border memlets around the loop
        body_facts = symbols.facts_at(self)
        facts = symbols.facts_at(self.parent_graph)
        # Avoid cyclic import
        from dace.transformation.passes.analysis import loop_analysis

        if self.has_break:
            super().propagate_memlets(border_memlets, symbols)
            return

        init = loop_analysis.get_init_assignment(self)
        end = loop_analysis.get_loop_end(self)
        stride = loop_analysis.get_loop_stride(self)
        if not self.loop_variable or init is None or end is None or stride in (None, 0):
            super().propagate_memlets(border_memlets, symbols)
            return

        candidates = sdprop._make_border_memlets(border_memlets, as_lists=True)
        sdprop._collect_region_meta_read_candidates(self, candidates)

        for block in self.nodes():
            if isinstance(block, SDFGState):
                sdprop._collect_state_border_memlet_candidates(block, candidates)
            elif isinstance(block, AbstractControlFlowRegion):
                nested_memlets = sdprop._make_border_memlets(border_memlets)
                block.propagate_memlets(nested_memlets, symbols)
                sdprop._append_border_memlet_candidates(candidates, nested_memlets)

        def _range_is_definitely_empty(start, stop) -> bool:
            """Returns True only when the remaining inverted-loop range is provably empty."""
            simplified_start = symbolic.simplify(start, facts)
            simplified_stop = symbolic.simplify(stop, facts)
            simplified_stride = symbolic.simplify(stride, facts)
            if any(
                getattr(expr, "free_symbols", set()) for expr in (simplified_start, simplified_stop, simplified_stride)
            ):
                return False
            if simplified_stride > 0:
                return (simplified_start > simplified_stop) == True
            return (simplified_start < simplified_stop) == True

        def _propagate_range(start, stop, target_memlets: dict[str, dict[str, mm.Memlet | None]]) -> None:
            """Propagates all candidate memlets through one loop-iteration range."""
            # A backward loop covers its iteration space with a negative stride
            # (e.g. ``i = 39; i >= 0; i = i - 1`` gives (39, 0, -1)); rewrite it
            # into the equivalent positive-step form so that the propagated
            # subsets stay canonical.
            first, last, step = sdprop._positive_step_range(start, stop, stride)
            loop_range = Range([(first, last, step)])
            for direction in target_memlets:
                for connector in target_memlets[direction]:
                    propagated = sdprop._propagate_border_memlet_candidates(
                        candidates,
                        self.sdfg.arrays,
                        direction,
                        connector,
                        body_facts,
                        params=[self.loop_variable],
                        rng=loop_range,
                        scale_by_range=True,
                    )
                    if propagated is None:
                        continue

                    array_name = propagated.data if propagated.data is not None else connector
                    target_memlets[direction][connector] = sdprop._merge_border_memlet(
                        target_memlets[direction][connector], propagated, self.sdfg.arrays[array_name], facts
                    )

        if not self.inverted:
            _propagate_range(init, end, border_memlets)
            return

        first_iteration_memlets = sdprop._make_border_memlets(border_memlets)
        _propagate_range(init, init, first_iteration_memlets)

        remaining_iterations_memlets = sdprop._make_border_memlets(border_memlets)
        remaining_start = symbolic.simplify(init + stride, facts)
        # For inverted loops with update-before-condition disabled, the body can
        # execute once at ``end + stride`` before the termination condition is
        # observed, so the propagated range must include that final iteration.
        remaining_end = end if self.update_before_condition else symbolic.simplify(end + stride, facts)
        if not _range_is_definitely_empty(remaining_start, remaining_end):
            _propagate_range(remaining_start, remaining_end, remaining_iterations_memlets)

        for direction in border_memlets:
            for connector in border_memlets[direction]:
                for propagated in (
                    first_iteration_memlets[direction][connector],
                    remaining_iterations_memlets[direction][connector],
                ):
                    if propagated is None:
                        continue

                    array_name = propagated.data if propagated.data is not None else connector
                    border_memlets[direction][connector] = sdprop._merge_border_memlet(
                        border_memlets[direction][connector], propagated, self.sdfg.arrays[array_name], facts
                    )

    def _used_symbols_internal(
        self,
        all_symbols: bool,
        defined_syms: set | None = None,
        free_syms: set | None = None,
        used_before_assignment: set | None = None,
        keep_defined_in_mapping: bool = False,
        with_contents: bool = True,
        partially_defined: set | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        defined_syms = set() if defined_syms is None else defined_syms
        free_syms = set() if free_syms is None else free_syms
        used_before_assignment = set() if used_before_assignment is None else used_before_assignment

        if self.init_statement is not None:
            # Loops with no initialization statement do not redefine the loop variable. The init statement may
            # also define further loop-carried symbols (e.g. address cursors), one assignment per statement.
            defined_syms.add(self.loop_variable)
            for stmt in self.init_statement.code if isinstance(self.init_statement.code, list) else []:
                if isinstance(stmt, ast.Assign):
                    defined_syms.update(t.id for t in stmt.targets if isinstance(t, ast.Name))

            free_syms |= self.init_statement.get_free_symbols()
        if self.update_statement is not None:
            free_syms |= self.update_statement.get_free_symbols()
        cond_free_syms = self.loop_condition.get_free_symbols()
        if self.loop_variable and self.loop_variable in cond_free_syms:
            cond_free_syms.remove(self.loop_variable)

        b_free_symbols, b_defined_symbols, b_used_before_assignment = super()._used_symbols_internal(
            all_symbols, keep_defined_in_mapping=keep_defined_in_mapping, with_contents=with_contents
        )
        outside_defined = (
            defined_syms - used_before_assignment - (set() if partially_defined is None else partially_defined)
        )
        used_before_assignment |= (b_used_before_assignment - {self.loop_variable}) - outside_defined
        free_syms |= b_free_symbols
        defined_syms |= b_defined_symbols

        defined_syms -= used_before_assignment
        free_syms -= defined_syms
        free_syms |= cond_free_syms

        return free_syms, defined_syms, used_before_assignment

    def new_symbols(self, symbols) -> dict[str, dtypes.typeclass]:
        # Avoid cyclic import
        from dace.transformation.passes.analysis import loop_analysis

        if self.init_statement and self.loop_variable:
            # Reuse the inferred type while the header text and the types of the names it reads are unchanged
            texts = (
                self.loop_variable,
                self.init_statement.as_string,
                self.loop_condition.as_string,
                self.update_statement.as_string if self.update_statement else "",
            )
            if self._new_symbols_key is not None and self._new_symbols_key[0] == texts:
                names = self._new_symbols_key[1]
            else:
                names = tuple(sorted(set(re.findall(r"[A-Za-z_]\w*", " ".join(texts)))))
            arrays = self.sdfg.arrays
            key = (
                texts,
                names,
                tuple(symbols.get(n) for n in names),
                tuple(arrays[n].dtype if n in arrays else None for n in names),
            )
            if key == self._new_symbols_key:
                return dict(self._new_symbols_value)
            self._new_symbols_key = key
            self._new_symbols_value = {}
            # As the key, the inferred type only depends on the data containers named in the header
            alltypes = collections.ChainMap({n: arrays[n].dtype for n in names if n in arrays}, symbols)
            l_end = loop_analysis.get_loop_end(self)
            l_start = loop_analysis.get_init_assignment(self)
            l_step = loop_analysis.get_loop_stride(self)
            # Infer from the parts that are actually readable. ``get_loop_end`` returns None for any
            # condition that is not ``i <op> X`` -- a compound test like ``i <= N - 2 and i * i < N``
            # is one -- and passing that to ``infer_expr_type`` raised ``Cannot convert type
            # <class 'NoneType'> to a Python AST``, from inside codegen, for a loop that is otherwise
            # perfectly well formed. The iterator's TYPE comes from the statements that define it,
            # its init and its update; the end bound only ever participates through a comparison, so
            # dropping it when unreadable narrows nothing.
            parts = [expr for expr in (l_start, l_step, l_end) if expr is not None]
            if not parts:
                return {}
            inferred_type = dtypes.result_type_of(*(infer_expr_type(part, alltypes) for part in parts))
            init_rhs = loop_analysis.get_init_assignment(self)
            if self.loop_variable not in symbolic.free_symbols_and_functions(init_rhs):
                self._new_symbols_value = {self.loop_variable: inferred_type}
            return dict(self._new_symbols_value)
        return {}

    def replace_dict(
        self,
        repl: dict[str, str],
        symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType] | None = None,
        replace_in_graph: bool = True,
        replace_keys: bool = True,
    ):
        if replace_keys:
            if self.loop_variable and self.loop_variable in repl:
                self.loop_variable = str(repl[self.loop_variable])

        from dace.sdfg.replace import replace_properties_dict

        replace_properties_dict(self, repl, symrepl)

        super().replace_dict(repl, symrepl, replace_in_graph, replace_keys)

    def add_break(self, label=None) -> BreakBlock:
        label = self._ensure_unique_block_name(label)
        block = BreakBlock(label)
        self.add_node(block)
        return block

    def add_continue(self, label=None) -> ContinueBlock:
        label = self._ensure_unique_block_name(label)
        block = ContinueBlock(label)
        self.add_node(block)
        return block

    @property
    def has_continue(self) -> bool:
        for node, _ in self.all_nodes_recursive(lambda n, _: not isinstance(n, (LoopRegion, SDFGState))):
            if isinstance(node, ContinueBlock):
                return True
        return False

    @property
    def has_break(self) -> bool:
        for node, _ in self.all_nodes_recursive(lambda n, _: not isinstance(n, (LoopRegion, SDFGState))):
            if isinstance(node, BreakBlock):
                return True
        return False

    @property
    def has_return(self) -> bool:
        for node, _ in self.all_nodes_recursive(lambda n, _: not isinstance(n, (LoopRegion, SDFGState))):
            if isinstance(node, ReturnBlock):
                return True
        return False


@make_properties
class ConditionalBlock(AbstractControlFlowRegion):
    """
    A control flow region that represents conditional code exectution (if/elif/else).

    Add branches with `add_branch(condition, region)`, where the condition is optional.
    """

    _branches: list[tuple[CodeBlock | None, ControlFlowRegion]]

    def __init__(self, label: str = "", sdfg: Optional["SDFG"] = None, parent: Optional["ControlFlowRegion"] = None):
        super().__init__(label, sdfg, parent)
        self._branches = []

    def sub_regions(self):
        return [b for _, b in self.branches]

    def replace_meta_accesses(self, replacements):
        for c, _ in self.branches:
            if c is not None:
                replace_in_codeblock(c, replacements)

    def __str__(self):
        return self._label

    def __repr__(self) -> str:
        return f"ConditionalBlock ({self.label})"

    @property
    def branches(self) -> list[tuple[CodeBlock | None, ControlFlowRegion]]:
        return self._branches

    def add_branch(self, condition: CodeBlock | str | None, branch: ControlFlowRegion):
        if condition is not None and not isinstance(condition, CodeBlock):
            condition = CodeBlock(condition)
        # Same check ``add_node`` makes, for the same reason: a branch reached only through this list
        # is never type-checked anywhere else, so a wrong object here would surface as a failure in
        # some later pass instead of at the point that accepted it.
        if not isinstance(branch, ControlFlowRegion):
            raise TypeError("Expected ControlFlowRegion, got " + str(type(branch)))
        self._branches.append([condition, branch])
        self._labels.add(branch.label)
        branch.parent_graph = self
        # A branch is added through this list rather than through ``add_node``, so the claim the
        # generic path makes has to be made here instead -- the same claim, not a lesser one.
        # Propagating only ``sdfg`` left the branch's nested SDFGs pointing at whatever they were
        # copied from, which is how ``ConditionFusion`` produced an SDFG that failed validation.
        rehome_claimed_block(branch, self.sdfg)
        register_regions(self, branch, subtree_regions(branch))

    def remove_branch(self, branch: ControlFlowRegion):
        released = subtree_regions(branch) if any(b is branch for _, b in self._branches) else []
        self._branches = [(c, b) for c, b in self._branches if b is not branch]
        unregister_regions(self, branch, released)

    def get_meta_codeblocks(self):
        codes = []
        for c, _ in self.branches:
            if c is not None:
                codes.append(c)
        return codes

    def get_meta_read_memlets(
        self, arrays: dict[str, dt.Data] | None = None, include_scalars: bool = False
    ) -> list[mm.Memlet]:
        """
        Get a list of all (read) memlets in meta codeblocks.

        :param arrays: An optional dictionary mapping array names to their data descriptors.
            If not not given defaults to ``self.sdfg.arrays``.
        :param include_scalars: If True, include Memlets for scalar accesses. Defaults to False to be backwards compatible.
        """
        # Avoid cyclic imports.
        from dace.sdfg.sdfg import memlets_in_ast

        arrays = arrays if arrays is not None else self.sdfg.arrays

        read_memlets = []
        for c, _ in self.branches:
            if c is not None:
                read_memlets.extend(memlets_in_ast(c.code[0], arrays, include_scalars=include_scalars))
        return read_memlets

    def read_and_write_sets(self) -> tuple[set[AnyStr], set[AnyStr]]:
        read_set, write_set = super().read_and_write_sets()
        if self.sdfg is not None:
            # Branch conditions are the block's own reads, invisible to nodes()/edges() below (empty for branches).
            arrays = self.sdfg.arrays.keys()
            for code in self.get_meta_codeblocks():
                read_set |= code.get_free_symbols() & arrays
        return read_set, write_set

    def propagate_memlets(
        self, border_memlets: dict[str, dict[str, mm.Memlet | None]], symbols: "SymbolResolver"
    ) -> None:
        """
        Propagate memlets across a conditional region boundary.

        Each branch is propagated independently and then merged into a single
        boundary memlet. Because at most one branch executes per traversal, the
        merged subset is the union of branch subsets while the merged volume is
        an upper bound over branch volumes instead of their sum.

        :param border_memlets: A mapping from connector direction and name to
                               the accumulated border memlet. The mapping is
                               updated in place.
        :param symbols: The ``SymbolResolver`` of the ongoing propagation.
        :note: ``border_memlets`` mapping is updated in-place.
        """
        from dace.sdfg import propagation as sdprop

        # Branch conditions are evaluated regardless of which branch is taken.
        sdprop._merge_meta_read_candidates(self, border_memlets, self.sdfg.arrays, symbols)

        has_condition = False
        facts = symbols.facts_at(self)

        for condition, region in self._branches:
            has_condition = has_condition or condition is not None
            branch_memlets = sdprop._make_border_memlets(border_memlets)
            region.propagate_memlets(branch_memlets, symbols)

            for direction in border_memlets:
                for connector in border_memlets[direction]:
                    propagated = branch_memlets[direction][connector]
                    if propagated is None:
                        continue

                    if has_condition:
                        propagated = copy.deepcopy(propagated)
                        propagated.dynamic = True

                    array_name = propagated.data if propagated.data is not None else connector
                    border_memlets[direction][connector] = sdprop._merge_border_memlet_upper_bound(
                        border_memlets[direction][connector], propagated, self.sdfg.arrays[array_name], facts
                    )

    def _used_symbols_internal(
        self,
        all_symbols: bool,
        defined_syms: set | None = None,
        free_syms: set | None = None,
        used_before_assignment: set | None = None,
        keep_defined_in_mapping: bool = False,
        with_contents: bool = True,
        partially_defined: set | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        defined_syms = set() if defined_syms is None else defined_syms
        free_syms = set() if free_syms is None else free_syms
        used_before_assignment = set() if used_before_assignment is None else used_before_assignment

        partially_defined = set() if partially_defined is None else partially_defined

        # Only one branch runs, and every condition is tested before it: each starts from the entry set.
        entry_defined, entry_partial = set(defined_syms), set(partially_defined)
        # Assigned on every path through the block; without an else arm, the path that skips every branch
        conditions = tuple(condition.as_string for condition, _ in self._branches if condition is not None)
        has_else = len(conditions) < len(self._branches) or last_condition_negates_the_others(conditions)
        must_defined: set[str] | None = None if has_else else entry_defined - entry_partial
        for condition, region in self._branches:
            branch_defined, branch_partial = set(entry_defined), set(entry_partial)
            if condition is not None:
                condition_syms = condition.get_free_symbols(branch_defined - branch_partial)
                free_syms |= condition_syms
                used_before_assignment |= condition_syms
            b_free_symbols, b_defined_symbols, b_used_before_assignment = region._used_symbols_internal(
                all_symbols,
                branch_defined,
                free_syms,
                used_before_assignment,
                keep_defined_in_mapping,
                with_contents,
                partially_defined=branch_partial,
            )
            free_syms |= b_free_symbols
            defined_syms |= b_defined_symbols
            used_before_assignment |= b_used_before_assignment
            definite = b_defined_symbols - branch_partial
            must_defined = definite if must_defined is None else must_defined & definite
        partially_defined |= defined_syms - (must_defined or set())
        partially_defined -= must_defined or set()

        defined_syms -= used_before_assignment
        free_syms -= defined_syms

        return free_syms, defined_syms, used_before_assignment

    def replace_dict(
        self,
        repl: dict[str, str],
        symrepl: dict[symbolic.SymbolicType, symbolic.SymbolicType] | None = None,
        replace_in_graph: bool = True,
        replace_keys: bool = True,
    ):
        # Avoid circular imports
        from dace.sdfg.replace import replace_in_codeblock

        if replace_keys:
            from dace.sdfg.replace import replace_properties_dict

            replace_properties_dict(self, repl, symrepl)

        for cond, region in self._branches:
            region.replace_dict(repl, symrepl, replace_in_graph, replace_keys)
            if cond is not None:
                replace_in_codeblock(cond, repl)

    def to_json(self, parent=None):
        # Not ``super().to_json``: its nodes are the branches, so every nested conditional would serialize them twice
        json = {"type": type(self).__name__, "attributes": None, **ControlFlowBlock.to_json(self, parent)}
        json["cfg_list_id"] = int(self.cfg_id)
        json["start_block"] = self._start_block
        json["branches"] = [
            (condition.to_json() if condition is not None else None, cfg.to_json()) for condition, cfg in self._branches
        ]
        return json

    @classmethod
    def from_json(cls, json_obj, context=None):
        context = context or {"sdfg": None, "parent_graph": None}
        _type = json_obj["type"]
        if _type != cls.__name__:
            raise TypeError("Class type mismatch")

        ret = cls(label=json_obj["label"], sdfg=context["sdfg"])

        dace.serialize.set_properties_from_json(ret, json_obj, context=context)

        for condition, region in json_obj["branches"]:
            if condition is not None:
                ret.add_branch(CodeBlock.from_json(condition, context), ControlFlowRegion.from_json(region, context))
            else:
                ret.add_branch(None, ControlFlowRegion.from_json(region, context))
        return ret

    def inline(self, lower_returns: bool = False) -> tuple[bool, Any]:
        """
        Inlines the conditional region into its parent control flow region.

        :param lower_returns: Whether or not to remove explicit return blocks when inlining where possible. Defaults to
                              False.
        :return: True if the inlining succeeded, false otherwise.
        """
        parent = self.parent_graph
        if not parent:
            raise RuntimeError("No top-level SDFG present to inline into")

        # Add all boilerplate states necessary for the structure.
        guard_state = parent.add_state(self.label + "_guard")
        end_state = parent.add_state(self.label + "_end")

        # Redirect all edges to the region to the init state.
        for b_edge in parent.in_edges(self):
            parent.add_edge(b_edge.src, guard_state, b_edge.data)
            parent.remove_edge(b_edge)
        # Redirect all edges exiting the region to instead exit the end state.
        for a_edge in parent.out_edges(self):
            parent.add_edge(end_state, a_edge.dst, a_edge.data)
            parent.remove_edge(a_edge)

        from dace.sdfg.sdfg import InterstateEdge

        else_branch = None
        full_cond_expression: list[ast.AST] | None = None
        for condition, region in self._branches:
            if condition is None:
                else_branch = region
            else:
                if full_cond_expression is None:
                    full_cond_expression = condition.code[0]
                else:
                    full_cond_expression = astutils.or_expr(full_cond_expression, condition.code[0])
                parent.add_node(region)
                parent.add_edge(guard_state, region, InterstateEdge(condition=condition))
                parent.add_edge(region, end_state, InterstateEdge())
                region.inline(lower_returns=lower_returns)
        if full_cond_expression is not None:
            negative_full_cond = astutils.negate_expr(full_cond_expression)
            negative_cond = CodeBlock([negative_full_cond])
        else:
            negative_cond = CodeBlock("1")

        if else_branch is not None:
            parent.add_node(else_branch)
            parent.add_edge(guard_state, else_branch, InterstateEdge(condition=negative_cond))
            parent.add_edge(else_branch, end_state, InterstateEdge())
            else_branch.inline(lower_returns=lower_returns)
        else:
            parent.add_edge(guard_state, end_state, InterstateEdge(condition=negative_cond))

        parent.remove_node(self)

        sdfg = parent if isinstance(parent, dace.SDFG) else parent.sdfg
        sdfg.reset_cfg_list()

        return True, (guard_state, end_state)

    # Abstract control flow region overrides

    @property
    def start_block(self):
        return None

    @start_block.setter
    def start_block(self, _):
        pass

    # Graph API overrides.

    def node_id(self, node: "ControlFlowBlock") -> int:
        try:
            return next(i for i, (_, b) in enumerate(self._branches) if b is node)
        except StopIteration:
            raise NodeNotFoundError(node)

    def nodes(self) -> list["ControlFlowBlock"]:
        return [node for _, node in self._branches]

    def number_of_nodes(self):
        return len(self._branches)

    def edges(self) -> list[Edge["dace.sdfg.InterstateEdge"]]:
        return []

    def in_edges(self, _: "ControlFlowBlock") -> list[Edge["dace.sdfg.InterstateEdge"]]:
        return []

    def out_edges(self, _: "ControlFlowBlock") -> list[Edge["dace.sdfg.InterstateEdge"]]:
        return []

    def all_edges(self, _: "ControlFlowBlock") -> list[Edge["dace.sdfg.InterstateEdge"]]:
        return []


@make_properties
class UnstructuredControlFlow(ControlFlowRegion):
    """Special control flow region to represent a region of unstructured control flow."""

    def __repr__(self):
        return f"UnstructuredCF ({self.label})"


@make_properties
class NamedRegion(ControlFlowRegion):
    debuginfo = DebugInfoProperty(allow_none=True, category="Frontend")

    def __init__(self, label: str, sdfg: Optional["SDFG"] = None, debuginfo: dtypes.DebugInfo | None = None):
        super().__init__(label, sdfg)
        self.debuginfo = debuginfo


@make_properties
class FunctionCallRegion(NamedRegion):
    arguments = DictProperty(str, str, category="Frontend")

    def __init__(
        self,
        label: str,
        arguments: dict[str, str] = {},
        sdfg: "SDFG" = None,
        debuginfo: dtypes.DebugInfo | None = None,
    ):
        super().__init__(label, sdfg, debuginfo)
        self.arguments = arguments


def as_state(block: ControlFlowBlock) -> SDFGState:
    """``block`` as an :class:`~dace.sdfg.state.SDFGState`; the control-flow region it came from must hold a state."""
    if not isinstance(block, SDFGState):
        raise TypeError(f"expected an SDFGState, got {type(block).__name__}")
    return block


def as_loop(region: ControlFlowRegion | ControlFlowBlock | None) -> LoopRegion:
    """``region`` as a :class:`~dace.sdfg.state.LoopRegion`; parent-graph walks answer with the abstract region."""
    if not isinstance(region, LoopRegion):
        raise TypeError(f"expected a LoopRegion, got {type(region).__name__}")
    return region
