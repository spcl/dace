# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Facts about containers and nodes shared by the offloading phases."""

import ast
from collections.abc import Iterable

from ordered_set import OrderedSet

from dace import data, dtypes, symbolic
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import Edge
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, LoopRegion
from dace.transformation.passes.move_array_out_of_kernel import Scope, find_kernel

#: Connectors the Python frontend wires to ``__pystate`` around a callback, to block reordering.
PYSTATE_CONNECTORS = frozenset({"__istate", "__ostate"})

#: Expansions of a library node that call a host library, or run on the host's threads.
HOST_IMPLEMENTATIONS = frozenset({"HPTT", "MKL", "OpenBLAS", "OpenMP", "PBLAS", "TTGT"})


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


def is_kernel(node: nodes.Node) -> bool:
    """A map, at its entry or exit, or a library node that is scheduled on the device."""
    return (
        isinstance(node, (nodes.EntryNode, nodes.ExitNode, nodes.LibraryNode)) and node.schedule in dtypes.GPU_SCHEDULES
    )


def kernels_of(state: SDFGState) -> list[nodes.MapEntry | nodes.LibraryNode]:
    """The kernels of ``state``: maps, by their entry, and library nodes."""
    return [node for node in state.scope_children()[None] if is_kernel(node) and not isinstance(node, nodes.ExitNode)]


def interstate_code(edge: Edge) -> list[ast.AST]:
    """The condition and the assigned values of an interstate edge."""
    return [*edge.data.condition.code, *(ast.parse(str(value)) for value in edge.data.assignments.values())]


def interstate_reads(sdfg: SDFG, edges: Iterable[Edge]) -> OrderedSet[str]:
    """The containers of ``sdfg`` whose data ``edges`` read; interstate edges are host code."""
    reads: OrderedSet[str] = OrderedSet()
    for edge in edges:
        reads |= OrderedSet(edge.data.used_arrays(sdfg.arrays)) - only_tested_for_none(interstate_code(edge))
    return reads


def header_reads(sdfg: SDFG, block: ControlFlowBlock) -> OrderedSet[str]:
    """The containers whose data a loop's or a conditional's header reads on the host."""
    if not isinstance(block, (ConditionalBlock, LoopRegion)):
        return OrderedSet()
    reads = OrderedSet(memlet.data for memlet in block.get_meta_read_memlets() if memlet.data in sdfg.arrays)
    return reads - only_tested_for_none([part for code in block.get_meta_codeblocks() for part in code.code])


def none_tests(code: Iterable[ast.AST]) -> list[str]:
    """The name in each comparison with None in ``code``."""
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
    """The names that ``code`` compares with None and uses nowhere else: that reads a pointer, and no data."""
    tested = none_tests(code)
    used = [node.id for part in code for node in ast.walk(part) if isinstance(node, ast.Name)]
    return OrderedSet(name for name in tested if used.count(name) == tested.count(name))


def is_array_stored_on_GPU(sdfg: SDFG, array_name: str) -> bool:
    return sdfg.arrays[array_name].storage in GPU_RESIDENT_STORAGES


def is_array(data_name: str, sdfg: SDFG) -> bool:
    """A buffer with a location of its own: not a view (placed with its container), not a structure or container of
    containers, and not a constant (declared on both sides)."""
    desc = sdfg.arrays[data_name]
    return (
        isinstance(desc, data.Array)
        and not isinstance(desc, (data.View, data.Structure, data.ContainerArray))
        and data_name not in sdfg.constants
    )


def data_written_by_device_code(sdfg: SDFG) -> OrderedSet[str]:
    """The arrays and scalars a kernel writes that outlive it: through its exit, or inside it if other code accesses them."""
    touching = kernels_touching(sdfg)
    written: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        for kernel in kernels_of(state):
            for edge in state.out_edges(state.exit_node(kernel) if isinstance(kernel, nodes.MapEntry) else kernel):
                if edge.data.is_empty() or not isinstance(edge.dst, nodes.AccessNode):
                    continue
                access = sdutil.get_last_view_node(state, edge.dst) or edge.dst
                if is_array(access.data, sdfg) or isinstance(access.desc(sdfg), data.Scalar):
                    written.add(access.data)
        scopes = state.scope_dict()
        for node in state.data_nodes():
            if node.has_writes(state) and len(touching[node.data]) > 1:
                if find_kernel(scopes, scopes[node], state, None) is not None:
                    written.add(node.data)
    return written


def kernels_touching(sdfg: SDFG) -> dict[str, OrderedSet[Scope | None]]:
    """The kernels each container of ``sdfg`` is accessed in, with their states; None for an access outside every
    kernel, also by control flow."""
    touching: dict[str, OrderedSet[Scope | None]] = {}
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.data_nodes():
            touching.setdefault(node.data, OrderedSet()).add(find_kernel(scopes, scopes[node], state, None))
    for region in sdfg.all_control_flow_regions():
        for name in interstate_reads(sdfg, region.edges()) | header_reads(sdfg, region):
            touching.setdefault(name, OrderedSet()).add(None)
    return touching


def with_views(state: SDFGState, names: OrderedSet[str]) -> OrderedSet[str]:
    """``names``, the views of them in ``state``, and the containers behind those that are views."""
    found = OrderedSet(names)
    for node in state.data_nodes():
        origin = sdutil.get_last_view_node(state, node)
        if origin is not None and (node.data in names or origin.data in names):
            found |= [node.data, origin.data]
    return found
