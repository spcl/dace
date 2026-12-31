# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Facts about containers and nodes shared by the offloading phases."""

import ast
from collections.abc import Callable, Iterable

import sympy
from ordered_set import OrderedSet

from dace import data, dtypes, subsets, symbolic
from dace.libraries.standard import nodes as stdnodes
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import Edge, MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, LoopRegion
from dace.transformation.passes.move_array_out_of_kernel import Scope, find_kernel

#: Connectors the Python frontend wires to ``__pystate`` around a callback, to block reordering.
PYSTATE_CONNECTORS = frozenset({"__istate", "__ostate"})

#: Expansions of a library node that emit code for inside a kernel; any other chosen expansion is a call
#: only host code can issue (a cub device reduce, a vendor BLAS call).
IN_KERNEL_IMPLEMENTATIONS = frozenset({"auto", "pure", "pure-seq", "CUDA (block)", "CUDA (block allreduce)"})


def callback_symbol_names(sdfg: SDFG) -> OrderedSet[str]:
    """Names of the ``dace.callback`` symbols declared in ``sdfg`` or any SDFG nested in it."""
    return OrderedSet(
        name
        for scope in sdfg.all_sdfgs_recursive()
        for name, stype in scope.symbols.items()
        if isinstance(stype, dtypes.callback)
    )


def is_callback_tasklet(node: nodes.Node, callbacks: OrderedSet[str]) -> bool:
    """A tasklet calling back into Python (``__pystate`` connectors or a ``dace.callback`` symbol): host only."""
    if not isinstance(node, nodes.Tasklet):
        return False
    if PYSTATE_CONNECTORS.intersection(node.in_connectors) or PYSTATE_CONNECTORS.intersection(node.out_connectors):
        return True
    return bool(symbolic.symbols_in_code(node.code.as_string, callbacks))


def holds(node: nodes.Node, predicate: Callable[[nodes.Node], bool]) -> bool:
    """``predicate`` holds for ``node``, or for a node at any depth of the nested SDFG ``node`` is."""
    if isinstance(node, nodes.NestedSDFG):
        return any(predicate(inner) for inner, _ in node.sdfg.all_nodes_recursive())
    return predicate(node)


def is_kernel(node: nodes.Node) -> bool:
    """A map, at its entry or exit, or a library node that is scheduled on the device."""
    return (
        isinstance(node, (nodes.EntryNode, nodes.ExitNode, nodes.LibraryNode)) and node.schedule in dtypes.GPU_SCHEDULES
    )


def is_device_wide_libnode(node: nodes.Node) -> bool:
    """A library node with a chosen expansion that host code issues, so no kernel can contain it."""
    return (
        isinstance(node, nodes.LibraryNode)
        and not isinstance(node, (stdnodes.CopyLibraryNode, stdnodes.FillLibraryNode))
        and node.implementation is not None
        and node.implementation not in IN_KERNEL_IMPLEMENTATIONS
    )


def interstate_reads(sdfg: SDFG, edges: Iterable[Edge]) -> OrderedSet[str]:
    """The containers of ``sdfg`` whose data ``edges`` read; interstate edges are host code."""
    reads: OrderedSet[str] = OrderedSet()
    for edge in edges:
        code = [*edge.data.condition.code, *(ast.parse(value) for value in edge.data.assignments.values())]
        reads |= OrderedSet(edge.data.used_arrays(sdfg.arrays)) - only_tested_for_none(code)
    return reads


def header_reads(sdfg: SDFG, block: ControlFlowBlock) -> OrderedSet[str]:
    """The containers whose data a loop's or a conditional's header reads on the host."""
    if not isinstance(block, (ConditionalBlock, LoopRegion)):
        return OrderedSet()
    reads = OrderedSet(memlet.data for memlet in block.get_meta_read_memlets() if memlet.data in sdfg.arrays)
    return reads - only_tested_for_none([part for code in block.get_meta_codeblocks() for part in code.code])


def only_tested_for_none(code: Iterable[ast.AST]) -> OrderedSet[str]:
    """The names that ``code`` compares with None and uses nowhere else: that reads a pointer, and no data."""
    tested: list[str] = []
    used: list[str] = []
    for node in (node for part in code for node in ast.walk(part)):
        if isinstance(node, ast.Name):
            used.append(node.id)
        elif (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and len(node.comparators) == 1
            and isinstance(node.comparators[0], ast.Constant)
            and node.comparators[0].value is None
        ):
            tested.append(node.left.id)
    return OrderedSet(name for name in tested if used.count(name) == tested.count(name))


def is_array_stored_on_GPU(sdfg: SDFG, array_name: str) -> bool:
    return sdfg.arrays[array_name].storage in GPU_RESIDENT_STORAGES


def overwrites_all_elements(state: SDFGState, node: nodes.AccessNode) -> bool:
    """
    Checks whether a state overwrites a data container completely, such that its previous contents are not necessary.
    Writes through views are followed to the nodes that write the view.

    :param state: The state that contains the access node.
    :param node: The access node of the container that is written.
    :return: True if one of the writes to the access node sets all elements, or False if this is not certain.
    """
    full_subset = subsets.Range.from_array(node.desc(state.sdfg))
    for edge in state.in_edges(node):
        if edge.data.is_empty() or edge.data.get_dst_subset(edge, state) != full_subset:
            continue
        for write in state.memlet_tree(edge):
            if write.data.dynamic or write.data.wcr is not None:
                break
            if isinstance(write.src, (nodes.NestedSDFG, nodes.LibraryNode)):
                break  # its memlet is what it may write, and it may keep old values
            if isinstance(write.src, (nodes.Tasklet, nodes.AccessNode)) and not writes_without_gaps(state, write, node):
                break
            volume, size = write.data.volume, write.data.get_dst_subset(write, state).num_elements()
            if volume / size != sympy.floor(volume / size):
                break
            if isinstance(write.src, nodes.AccessNode) and isinstance(write.src.desc(state.sdfg), data.View):
                # If the view is of the written container, the memlet only describes the viewed elements
                view_edge = sdutil.get_view_edge(state, write.src)
                writes_view = view_edge is not None and view_edge.src is write.src
                if writes_view and not overwrites_all_elements(state, write.src):
                    break
        else:
            return True
    return False


def writes_without_gaps(state: SDFGState, write: MultiConnectorEdge, target: nodes.AccessNode) -> bool:
    """The maps between ``write`` and ``target`` skip no element: each index follows one parameter at most, in steps no
    longer than what one iteration writes, and each parameter moves one index at most."""
    scopes = state.scope_dict()
    steps: dict[str, symbolic.SymbolicType] = {}
    scope = scopes[write.src]
    while scope is not scopes[target]:
        steps.update({param: step for param, (_, _, step) in zip(scope.map.params, scope.map.range.ndrange())})
        scope = scopes[scope]
    moved: list[str] = []
    written = write.data.get_dst_subset(write, state)
    for (begin, _, stride), length in zip(written.ndrange(), written.size()):
        if stride != 1:
            return False
        begin = symbolic.pystr_to_symbolic(begin)
        used = [symbol for symbol in begin.free_symbols if str(symbol) in steps]
        if len(used) > 1:
            return False
        if used:
            slope = sympy.diff(begin, used[0])
            if slope.has(used[0]) or (abs(slope * steps[str(used[0])]) <= length) != True:
                return False
            moved.append(str(used[0]))
    return len(set(moved)) == len(moved)


def is_array(data_name: str, sdfg: SDFG) -> bool:
    """A buffer with a location of its own: not a view (placed with its container), not a structure or container of
    containers, and not a constant (declared on both sides)."""
    desc = sdfg.arrays[data_name]
    return (
        isinstance(desc, data.Array)
        and not isinstance(desc, (data.View, data.Structure, data.ContainerArray))
        and data_name not in sdfg.constants
    )


def get_data_used_by_access_nodes(sdfg: SDFG, state: SDFGState, node: nodes.Node, downstream: bool) -> OrderedSet[str]:
    """Arrays reachable from ``node`` through access nodes, along copies and ordering edges."""
    arrays: OrderedSet[str] = OrderedSet()
    visited: OrderedSet[nodes.Node] = OrderedSet()
    stack = [node]
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        children: list[nodes.Node] = []
        if isinstance(current, nodes.AccessNode):
            if is_array(current.data, sdfg):
                arrays.add(current.data)
            if isinstance(sdfg.arrays[current.data], data.View):
                origin = sdutil.get_last_view_node(state, current)
                children = [] if origin is None else [origin]
        neighbors = state.successors(current) if downstream else state.predecessors(current)
        children += [neighbor for neighbor in neighbors if isinstance(neighbor, nodes.AccessNode)]
        stack.extend(reversed(children))
    return arrays


def data_written_by_device_code(sdfg: SDFG) -> OrderedSet[str]:
    """The arrays and scalars a kernel writes that outlive it: through its exit, or inside it and accessed elsewhere too."""
    touching = kernels_touching(sdfg)
    written: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.nodes():
            if is_kernel(node) and not isinstance(node, nodes.EntryNode):
                for edge in state.out_edges(node):
                    if edge.data.is_empty() or not isinstance(edge.dst, nodes.AccessNode):
                        continue
                    access = edge.dst
                    if isinstance(access.desc(sdfg), data.View):
                        access = sdutil.get_last_view_node(state, access) or access
                    if is_array(access.data, sdfg) or isinstance(access.desc(sdfg), data.Scalar):
                        written.add(access.data)
            elif isinstance(node, nodes.AccessNode) and node.has_writes(state) and len(touching[node.data]) > 1:
                if find_kernel(scopes, scopes[node], state, None) is not None:
                    written.add(node.data)
    return written


def kernels_touching(sdfg: SDFG) -> dict[str, OrderedSet[Scope | None]]:
    """The kernels each container of ``sdfg`` is accessed in, with their states; None for an access outside every
    kernel."""
    touching: dict[str, OrderedSet[Scope | None]] = {}
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.data_nodes():
            touching.setdefault(node.data, OrderedSet()).add(find_kernel(scopes, scopes[node], state, None))
    return touching


def with_views(state: SDFGState, names: OrderedSet[str]) -> OrderedSet[str]:
    """``names``, the views of them in ``state``, and the containers behind those that are views."""
    found = OrderedSet(names)
    for node in state.data_nodes():
        if isinstance(node.desc(state.sdfg), data.View):
            origin = sdutil.get_last_view_node(state, node)
            if origin is not None and (node.data in names or origin.data in names):
                found |= [node.data, origin.data]
    return found
