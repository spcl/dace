# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Questions about containers and nodes that several steps of offloading ask."""

import ast
from collections.abc import Iterable

from ordered_set import OrderedSet

from dace import Memlet, data, dtypes, symbolic
from dace.libraries.comm.nodes.node import BUFFER_CONNECTORS, CommNode
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import Edge
from dace.sdfg.state import AbstractControlFlowRegion
from dace.transformation.passes.move_array_out_of_kernel import Scope, find_kernel


def callback_symbol_names(sdfg: SDFG) -> OrderedSet[str]:
    """The names of the ``dace.callback`` symbols in ``sdfg`` and its nested SDFGs."""
    return OrderedSet(
        name
        for scope in sdfg.all_sdfgs_recursive()
        for name, stype in scope.symbols.items()
        if isinstance(stype, dtypes.callback)
    )


def is_callback_tasklet(node: nodes.Node, callbacks: OrderedSet[str]) -> bool:
    """Checks for a tasklet that calls back into Python. Only the host can run it."""
    if not isinstance(node, nodes.Tasklet):
        return False
    # The Python frontend keeps callbacks in order through these connectors
    ordered = {"__istate", "__ostate"} & (node.in_connectors.keys() | node.out_connectors.keys())
    return bool(ordered or symbolic.symbols_in_code(node.code.as_string, callbacks))


def must_run_on_host(node: nodes.Node, callbacks: OrderedSet[str]) -> bool:
    """Checks for a callback, a tasklet with side effects, and a communication node without an implementation for device
    memory."""
    if isinstance(node, CommNode):
        return "NCCL" not in node.implementations
    return is_callback_tasklet(node, callbacks) or (isinstance(node, nodes.Tasklet) and bool(node.side_effects))


def host_operands(state: SDFGState, node: nodes.Node) -> OrderedSet[str]:
    """The data that a communication node always uses on the host, such as ranks, tags and requests."""
    if not isinstance(node, CommNode):
        return OrderedSet()
    ends = [(edge, edge.dst_conn if edge.dst is node else edge.src_conn) for edge in state.all_edges(node)]
    return OrderedSet(
        edge.data.data for edge, connector in ends if not edge.data.is_empty() and connector not in BUFFER_CONNECTORS
    )


def is_kernel(node: nodes.Node | None) -> bool:
    """Checks for a library node, a map entry or a map exit with a GPU schedule."""
    return (
        isinstance(node, (nodes.EntryNode, nodes.ExitNode, nodes.LibraryNode)) and node.schedule in dtypes.GPU_SCHEDULES
    )


def kernels_of(state: SDFGState) -> list[nodes.MapEntry | nodes.LibraryNode]:
    """The kernels of ``state``. A map entry stands for its map."""
    return [node for node in state.scope_children()[None] if is_kernel(node)]


def interstate_code(edge: Edge) -> list[ast.AST]:
    """The condition and the assigned values of an interstate edge."""
    return [*edge.data.condition.code, *(ast.parse(str(value)) for value in edge.data.assignments.values())]


def interstate_reads(sdfg: SDFG, edges: Iterable[Edge]) -> OrderedSet[str]:
    """The data that ``edges`` read. A test for None reads no data."""
    reads: OrderedSet[str] = OrderedSet()
    for edge in edges:
        reads |= OrderedSet(edge.data.used_arrays(sdfg.arrays)) - only_tested_for_none(interstate_code(edge))
    return reads


def header_reads(sdfg: SDFG, block: AbstractControlFlowRegion) -> OrderedSet[str]:
    """The data that the header of a loop or a conditional reads."""
    reads = OrderedSet(memlet.data for memlet in block.get_meta_read_memlets() if memlet.data in sdfg.arrays)
    return reads - only_tested_for_none([part for code in block.get_meta_codeblocks() for part in code.code])


def control_flow_reads(sdfg: SDFG) -> OrderedSet[str]:
    """The data that any condition, loop header or interstate edge reads."""
    reads: OrderedSet[str] = OrderedSet()
    for region in sdfg.all_control_flow_regions():
        reads |= interstate_reads(sdfg, region.edges()) | header_reads(sdfg, region)
    return reads


def none_tests(code: Iterable[ast.AST]) -> list[str]:
    """The names that ``code`` compares with None, once for each comparison."""
    return [
        node.left.id
        for part in code
        for node in ast.walk(part)
        if isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and len(node.comparators) == 1
        and isinstance(node.comparators[0], ast.Constant)
        and node.comparators[0].value is None
    ]


def only_tested_for_none(code: list[ast.AST]) -> OrderedSet[str]:
    """The names that ``code`` compares with None and does not use otherwise. The test reads a pointer and no data."""
    tested = none_tests(code)
    used = [node.id for part in code for node in ast.walk(part) if isinstance(node, ast.Name)]
    return OrderedSet(name for name in tested if used.count(name) == tested.count(name))


def is_array_stored_on_GPU(sdfg: SDFG, array_name: str) -> bool:
    return sdfg.arrays[array_name].storage in GPU_RESIDENT_STORAGES


def is_array(data_name: str, sdfg: SDFG) -> bool:
    """Checks for an array with storage of its own. Scalars, streams, views, structures, constants and container
    arrays do not count."""
    desc = sdfg.arrays[data_name]
    return (
        isinstance(desc, data.Array)
        and not isinstance(desc, (data.View, data.ContainerArray))
        and data_name not in sdfg.constants
    )


def scalars_written_by_kernels(sdfg: SDFG) -> OrderedSet[str]:
    """The scalars that a kernel writes and that other code can read."""
    touching = kernels_touching(sdfg)
    written: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        for kernel in kernels_of(state):
            for edge in state.out_edges(state.exit_node(kernel) if isinstance(kernel, nodes.MapEntry) else kernel):
                if edge.data.is_empty() or not isinstance(edge.dst, nodes.AccessNode):
                    continue
                if edge.data.data in host_operands(state, kernel):
                    continue
                access = sdutil.get_last_view_node(state, edge.dst) or edge.dst
                if isinstance(access.desc(sdfg), data.Scalar):
                    written.add(access.data)
        scopes = state.scope_dict()
        for node in state.data_nodes():
            if isinstance(node.desc(sdfg), data.Scalar) and node.has_writes(state) and len(touching[node.data]) > 1:
                if find_kernel(scopes, scopes[node], state, None) is not None:
                    written.add(node.data)
    return written


def kernels_touching(sdfg: SDFG) -> dict[str, OrderedSet[Scope | None]]:
    """The kernels that access each container, with their states. None stands for an access outside every kernel."""
    touching: dict[str, OrderedSet[Scope | None]] = {}
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.data_nodes():
            touching.setdefault(node.data, OrderedSet()).add(find_kernel(scopes, scopes[node], state, None))
    for name in control_flow_reads(sdfg):
        touching.setdefault(name, OrderedSet()).add(None)
    return touching


def separate_output_nodes(state: SDFGState, end: nodes.Node) -> None:
    """Gives ``end`` its own node for each container that other code writes through the same node. A state can only be
    split around code that does not share its output nodes."""
    for node in OrderedSet(state.successors(end)):
        if not isinstance(node, nodes.AccessNode) or isinstance(node.desc(state), (data.View, data.Reference)):
            continue
        if all(edge.src is end for edge in state.in_edges(node)):
            continue
        own = state.add_access(node.data)
        for edge in state.edges_between(end, node):
            state.remove_edge(edge)
            state.add_edge(edge.src, edge.src_conn, own, edge.dst_conn, edge.data)
        state.add_nedge(own, node, Memlet())  # later readers still wait for this write


def with_views(state: SDFGState, names: OrderedSet[str]) -> OrderedSet[str]:
    """``names``, their views in ``state``, and the containers that they view."""
    found = OrderedSet(names)
    for node in state.data_nodes():
        origin = sdutil.get_last_view_node(state, node)
        if origin is not None and (node.data in names or origin.data in names):
            found |= [node.data, origin.data]
    return found
