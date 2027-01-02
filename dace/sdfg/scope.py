# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
import collections
import copy

from ordered_set import OrderedSet

import dace
from dace import dtypes, symbolic
from dace.config import Config
from dace.sdfg import nodes as nd
from dace.sdfg.state import StateSubgraphView

ScopeDictType = dict[nd.Node, list[nd.Node]]


class ScopeTree:
    """A class defining a scope, its parent and children scopes, and
    scope entry/exit nodes."""

    def __init__(self, entrynode: nd.EntryNode, exitnode: nd.ExitNode):
        self.parent: ScopeTree = None
        self.children: list[ScopeTree] = []
        self.entry: nd.EntryNode = entrynode
        self.exit: nd.ExitNode = exitnode

    def __copy__(self):
        """Performs a "recursive shallow copy" of `self`."""
        cls = self.__class__
        result = cls.__new__(cls)
        result.__dict__.update(self.__dict__)

        # Recursively shallow copy the children.
        result.children = [copy.copy(child) for child in self.children]

        return result


class ScopeSubgraphView(StateSubgraphView):
    """An extension to SubgraphView that enables the creation of scope
    dictionaries in subgraphs and free symbols."""

    def __init__(self, graph, subgraph_nodes, entry_node):
        super().__init__(graph, subgraph_nodes)
        self.entry = entry_node

    @property
    def parent(self):
        return self._graph.parent

    def top_level_transients(self):
        """Iterate over top-level transients of this subgraph."""
        schildren = self.scope_children()
        sdfg = self.parent
        result = set()
        for node in schildren[self.entry]:
            if isinstance(node, nd.AccessNode) and node.desc(sdfg).transient:
                result.add(node.data)
        return result


def _scope_subgraph(graph, entry_node, include_entry, include_exit) -> ScopeSubgraphView:
    if not isinstance(entry_node, nd.EntryNode):
        raise TypeError(f"Received {type(entry_node).__name__}: should be dace.nodes.EntryNode")
    node_to_children = graph.scope_children()
    if include_exit:
        children_nodes = OrderedSet(node_to_children[entry_node])
    else:
        children_nodes = OrderedSet(n for n in node_to_children[entry_node] if not isinstance(n, nd.ExitNode))
    map_nodes = [node for node in children_nodes if isinstance(node, nd.EntryNode)]
    while len(map_nodes) > 0:
        next_map_nodes = []
        # Traverse children map nodes
        for map_node in map_nodes:
            # Get child map subgraph (1 level)
            more_nodes = OrderedSet(node_to_children[map_node])
            # Unionize children_nodes with new nodes
            children_nodes |= more_nodes
            # Add nodes of the next level to next_map_nodes
            next_map_nodes.extend([node for node in more_nodes if isinstance(node, nd.EntryNode)])
        map_nodes = next_map_nodes

    if include_entry:
        children_nodes.add(entry_node)

    # Preserve order of nodes
    return ScopeSubgraphView(graph, [n for n in graph.nodes() if n in children_nodes], entry_node)


def _scope_dict_inner(graph, node_queue, current_scope, node_to_children, result):
    """Returns a queue of nodes that are external to the current scope."""
    # Initialize an empty list, if necessary
    if node_to_children and current_scope not in result:
        result[current_scope] = []

    external_queue = collections.deque()

    visited = set()
    while len(node_queue) > 0:
        node = node_queue.popleft()

        # If this node has been visited already, skip it
        if node in visited:
            continue
        visited.add(node)

        # Set the node parent (or its parent's children)
        if not node_to_children:
            result[node] = current_scope
        else:
            result[current_scope].append(node)

        successors = [n for n in graph.successors(node) if n not in visited]

        # If this is an Entry Node, we need to recurse further
        if isinstance(node, nd.EntryNode):
            node_queue.extend(_scope_dict_inner(graph, collections.deque(successors), node, node_to_children, result))
        # If this is an Exit Node, we push the successors to the external
        # queue
        elif isinstance(node, nd.ExitNode):
            external_queue.extend(successors)
        # Otherwise, it is a plain node, and we push its successors to the
        # same queue
        else:
            node_queue.extend(successors)

    return external_queue


def _scope_dict_to_ids(state: "dace.sdfg.SDFGState", scope_dict: ScopeDictType):
    """Return a JSON-serializable dictionary of a scope dictionary,
    using integral node IDs instead of object references."""

    def node_id_or_none(node):
        if node is None:
            return -1
        return state.node_id(node)

    return {node_id_or_none(k): [node_id_or_none(vi) for vi in v] for k, v in scope_dict.items()}


def scope_contains_scope(sdict: ScopeDictType, node: nd.Node, other_node: nd.Node) -> bool:
    """
    Returns true iff scope of `node` contains the scope of  `other_node`.
    """
    curnode = other_node
    nodescope = sdict[node]
    while curnode is not None:
        curnode = sdict[curnode]
        if curnode == nodescope:
            return True
    return False


def _scope_path(sdict: ScopeDictType, scope: nd.Node) -> list[nd.Node]:
    """Returns the scopes from ``scope`` (inclusive) up to the outermost one that contains it."""
    result = []
    curnode = scope
    while curnode is not None:
        result.append(curnode)
        curnode = sdict[curnode]
    return result


def common_parent_scope(sdict: ScopeDictType, scope_a: nd.Node, scope_b: nd.Node) -> nd.Node:
    """
    Finds a common parent scope for both input scopes, or None if the scopes
    are in different connected components.

    :param sdict: Scope parent dictionary.
    :param scope_a: First scope.
    :param scope_b: Second scope.
    :return: Scope node or None for top-level scope.
    """
    if scope_a is scope_b:
        return scope_a

    # Walk both paths from the outermost scope inwards: the last scope they share is the innermost common one, which
    # is also one of the scopes if it contains the other
    spath_a = _scope_path(sdict, scope_a)
    spath_b = _scope_path(sdict, scope_b)
    common = None
    for spa, spb in zip(reversed(spath_a), reversed(spath_b)):
        if spa is spb:
            common = spa
        else:
            break
    return common


def enclosing_schedules(state: "dace.sdfg.SDFGState", node: nd.Node | None) -> list[dtypes.ScheduleType]:
    """
    Lists the schedules of all the scopes that a node is inside of: the scopes of its state, the scopes around the
    nested SDFG node that holds its SDFG, and so on up to the top-level SDFG.

    :param state: The state that contains the node.
    :param node: The node, or None for the schedules of the scopes around the state itself.
    :return: The schedules, outermost first. The schedule of the node itself is not among them.
    """
    schedules: list[dtypes.ScheduleType] = []
    while state is not None:
        if node is not None:
            sdict = state.scope_dict()
            scope = sdict[node]
            while scope is not None:
                schedules.append(scope.schedule)
                scope = sdict[scope]
        node = state.sdfg.parent_nsdfg_node
        state = state.sdfg.parent
    schedules.reverse()
    return schedules


def schedule_nesting_error(
    state: "dace.sdfg.SDFGState", node: nd.Node, above_state: list[dtypes.ScheduleType] | None = None
) -> str | None:
    """
    Says why a scope or library node cannot have its schedule inside of the scopes that it is in
    (:func:`dace.dtypes.can_nest_schedule`).

    :param state: The state that contains the node.
    :param node: A scope entry node or a library node.
    :param above_state: The schedules of the scopes around the state, outermost first, if they are known
                        (``enclosing_schedules(state, None)``); they are looked up otherwise.
    :return: None if the schedule can be used there, else a message.
    """
    if node.schedule in (dtypes.ScheduleType.Sequential, dtypes.ScheduleType.Default):
        return None
    if above_state is None:
        schedules = enclosing_schedules(state, node)
    else:
        schedules = []
        sdict = state.scope_dict()
        scope = sdict[node]
        while scope is not None:
            schedules.append(scope.schedule)
            scope = sdict[scope]
        schedules.reverse()
        schedules = above_state + schedules
    if dtypes.can_nest_schedule(schedules, node.schedule):
        return None
    around = ", ".join(str(schedule) for schedule in schedules) or "none"
    return f"Schedule {node.schedule} cannot be used inside of the schedules around it ({around})"


def get_node_schedule(sdfg: "dace.sdfg.SDFG", state: "dace.sdfg.SDFGState", node: nd.Node) -> dtypes.ScheduleType:
    """
    Returns the current schedule of the scope in which the given node resides, including scopes in parent SDFGs.

    :param sdfg: The SDFG in which the node resides.
    :param state: The SDFG state in which the node resides.
    :param node: The node in question.
    :return: The schedule of the scope in which the node resides.
    """
    while sdfg is not None:
        if state is not None and node is not None:
            sdict = state.scope_dict()
            scope = sdict[node]
            while scope is not None:
                if scope.schedule != dtypes.ScheduleType.Default:
                    return scope.schedule
                scope = sdict[scope]
        # Traverse up nested SDFGs
        if sdfg.parent is not None:
            parent = sdfg.parent_sdfg
            state = sdfg.parent
            node = sdfg.parent_nsdfg_node
        else:
            parent = sdfg.parent
        sdfg = parent
    return dtypes.ScheduleType.Default


def is_in_scope(
    sdfg: "dace.sdfg.SDFG", state: "dace.sdfg.SDFGState", node: nd.Node, schedules: list[dtypes.ScheduleType]
) -> bool:
    """Tests whether a node in an SDFG is contained within a certain set of
    scope schedules.

    :param sdfg: The SDFG in which the node resides.
    :param state: The SDFG state in which the node resides.
    :param node: The node in question
    :return: True if node is in device-level code, False otherwise.
    """
    while sdfg is not None:
        if state is not None and node is not None:
            sdict = state.scope_dict()
            scope = sdict[node]
            while scope is not None:
                if scope.schedule in schedules:
                    return True
                scope = sdict[scope]
        # Traverse up nested SDFGs
        if sdfg.parent is not None:
            parent = sdfg.parent_sdfg
            state = sdfg.parent
            node = sdfg.parent_nsdfg_node
        else:
            parent = sdfg.parent
        sdfg = parent
    return False


def is_devicelevel_gpu(sdfg: "dace.sdfg.SDFG", state: "dace.sdfg.SDFGState", node: nd.Node) -> bool:
    """Tests whether a node in an SDFG is contained within GPU device-level code.

    :param sdfg: The SDFG in which the node resides.
    :param state: The SDFG state in which the node resides.
    :param node: The node in question
    :return: True if node is in device-level code, False otherwise.
    """
    return is_in_scope(
        sdfg,
        state,
        node,
        dtypes.GPU_SCHEDULES,
    )


def is_devicelevel_gpu_kernel(sdfg: "dace.sdfg.SDFG", state: "dace.sdfg.SDFGState", node: nd.Node) -> bool:
    """Tests whether a node in an SDFG is contained within an actual GPU kernel.
    The main difference from :func:`is_devicelevel_gpu` is that it returns False for NestedSDFGs that have a GPU
    device-level schedule, but are not within an actual GPU kernel.
    :param sdfg: The SDFG in which the node resides.
    :param state: The SDFG state in which the node resides.
    :param node: The node in question
    :return: True if node is in GPU kernel code, False otherwise.
    """
    is_parent_nested = sdfg.parent is not None
    if is_parent_nested:
        return is_devicelevel_gpu(sdfg.parent.parent, sdfg.parent, sdfg.parent_nsdfg_node)
    else:
        return is_devicelevel_gpu(state.parent, state, node)


def devicelevel_block_size(
    sdfg: "dace.sdfg.SDFG", state: "dace.sdfg.SDFGState", node: nd.Node
) -> tuple[symbolic.SymExpr]:
    """Returns the current thread-block size if the given node is enclosed in
    a GPU kernel, or None otherwise.

    :param sdfg: The SDFG in which the node resides.
    :param state: The SDFG state in which the node resides.
    :param node: The node in question
    :return: A tuple of sizes or None if the node is not in device-level
             code.
    """
    kernel_schedule = None
    while sdfg is not None:
        sdict = state.scope_dict()
        scope = sdict[node]
        while scope is not None:
            if dtypes.is_static_thread_block(scope.schedule):
                return tuple(scope.map.range.size())
            elif scope.schedule in dtypes.GPU_KERNEL_SCHEDULES:
                # Kernel maps may be nested (e.g., in a persistent kernel): the outermost one is launched
                kernel_schedule = scope.schedule

            scope = sdict[scope]
        # Traverse up nested SDFGs (which may be in states of control flow regions, e.g., branches)
        if sdfg.parent is not None:
            state, node, parent = sdfg.parent, sdfg.parent_nsdfg_node, sdfg.parent_sdfg
        else:
            parent = None
        sdfg = parent

    if kernel_schedule is None:
        return None
    # No static thread-block map, use the size given in the kernel schedule or the config default
    if kernel_schedule.block_size is not None:
        return kernel_schedule.block_size + (1,) * (3 - len(kernel_schedule.block_size))
    return tuple(int(s) for s in Config.get("compiler", "cuda", "default_block_size").split(","))


def nesting_level(levels_up: int, num_levels: int) -> int:
    """Converts the level of an allocation lifetime, which may be negative, to the closest one of the existing levels."""
    return min(levels_up, num_levels - 1) if levels_up >= 0 else max(num_levels + levels_up, 0)


def allocating_scope_level(entries: list[nd.EntryNode], desc: "dace.data.Data") -> int:
    """
    Finds the dataflow scope that allocates a data container that is only used in one state.

    :param entries: The entry nodes of the scopes around all uses, starting with the innermost.
    :param desc: The descriptor of the data container.
    :return: The index of the scope in ``entries``, or the length of ``entries`` if no scope allocates the container.
    """
    if desc.lifetime.is_automatic:
        level = 0
    elif desc.lifetime.is_scope:
        level = nesting_level(desc.lifetime.levels_up, len(entries) + 1)
    else:
        level = len(entries)
    if desc.storage in (dtypes.StorageType.Register, dtypes.StorageType.GPU_Shared):
        # A GPU kernel cannot access registers and shared memory from outside of the kernel
        kernels = [index for index, entry in enumerate(entries) if entry.schedule in dtypes.GPU_KERNEL_SCHEDULES]
        if kernels:
            level = min(level, kernels[-1])
    return level
