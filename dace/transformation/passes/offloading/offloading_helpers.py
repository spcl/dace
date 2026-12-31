# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import re

from ordered_set import OrderedSet

from dace import data, dtypes
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.utils import get_last_view_node

#: Connectors the Python frontend wires to ``__pystate`` around a callback, to block reordering.
PYSTATE_CONNECTORS = frozenset({"__istate", "__ostate"})


def callback_symbol_names(sdfg: SDFG) -> OrderedSet:
    """Names of the ``dace.callback`` symbols declared in ``sdfg`` or any SDFG nested in it."""
    names: OrderedSet[str] = OrderedSet()
    for scope in sdfg.all_sdfgs_recursive():
        for name, stype in scope.symbols.items():
            if isinstance(stype, dtypes.callback):
                names.add(name)
    return names


def is_callback_tasklet(node: nodes.Node, callback_names: OrderedSet) -> bool:
    """A tasklet that calls back into Python, so it can only run on the host.

    Neither kind of callback can be offloaded: a Python callback needs the interpreter, and a GPU
    callback is itself a launch, so a kernel cannot issue it. Two markers, because either can be
    absent -- the frontend wires ``__pystate`` through ``__istate``/``__ostate`` to pin the
    ordering, and the callee itself is a ``dace.callback`` symbol the tasklet's code names.

    :param callback_names: :func:`callback_symbol_names` of the SDFG holding ``node``.
    """
    if not isinstance(node, nodes.Tasklet):
        return False
    if PYSTATE_CONNECTORS & (OrderedSet(node.in_connectors) | OrderedSet(node.out_connectors)):
        return True
    if not callback_names:
        return False
    # Whole names: ``float`` calls no callback ``f``
    return not callback_names.isdisjoint(re.findall(r"[A-Za-z_]\w*", node.code.as_string or ""))


def scope_holds_callback(
    state: SDFGState,
    entry: nodes.MapEntry | None,
    scope_children: dict[nodes.Node | None, list[nodes.Node]],
    callback_names: OrderedSet,
) -> bool:
    """``entry``'s scope contains a callback, at any depth, so the scope is host code; ``callback_names`` is
    :func:`callback_symbol_names` of ``state``'s SDFG."""
    for node in scope_children.get(entry, ()):
        if is_callback_tasklet(node, callback_names):
            return True
        if isinstance(node, nodes.MapEntry) and scope_holds_callback(state, node, scope_children, callback_names):
            return True
        if isinstance(node, nodes.NestedSDFG) and sdfg_holds_callback(node.sdfg):
            return True
    return False


def sdfg_holds_callback(sdfg: SDFG) -> bool:
    for scope in sdfg.all_sdfgs_recursive():
        names = callback_symbol_names(scope)
        for state in scope.states():
            for node in state.nodes():
                if is_callback_tasklet(node, names):
                    return True
    return False


# SDFG Traversal

# Get Arrays Used by Access Nodes

# Map Creation Helper


def enclosing_kernel(scopes: dict, node: nodes.Node) -> nodes.MapEntry | None:
    """The nearest enclosing map with a GPU schedule, or None outside every kernel."""
    scope = scopes[node]
    while scope is not None:
        if isinstance(scope, nodes.MapEntry) and scope.map.schedule in dtypes.GPU_SCHEDULES:
            return scope
        scope = scopes[scope]
    return None


def outermost_kernel(scopes: dict, node: nodes.Node) -> nodes.MapEntry | None:
    """The outermost enclosing map with a GPU schedule, or None outside every kernel."""
    kernel = enclosing_kernel(scopes, node)
    while kernel is not None and (outer := enclosing_kernel(scopes, kernel)) is not None:
        kernel = outer
    return kernel


def is_scalar(data_name: str, sdfg: SDFG):
    assert data_name in sdfg.arrays
    desc = sdfg.arrays[data_name]
    return isinstance(desc, data.Scalar)


def is_stream(data_name: str, sdfg: SDFG):
    assert data_name in sdfg.arrays
    desc = sdfg.arrays[data_name]
    return isinstance(desc, data.Stream)


def is_view(data_name: str, sdfg: SDFG):
    assert data_name in sdfg.arrays
    desc = sdfg.arrays[data_name]
    return isinstance(desc, data.View)


def is_array(data_name: str, sdfg: SDFG):
    assert data_name in sdfg.arrays
    desc = sdfg.arrays[data_name]
    return isinstance(desc, data.Array)


def is_length1_array(data_name: str, sdfg: SDFG):
    assert data_name in sdfg.arrays
    desc = sdfg.arrays[data_name]
    return isinstance(desc, data.Array) and len(desc.shape) == 1 and desc.shape[0] == 1


def has_GPU_schedule(node):
    return get_schedule(node) in dtypes.GPU_SCHEDULES


def get_schedule(node):
    if isinstance(node, (nodes.MapEntry, nodes.MapExit)):
        return node.map.schedule
    if isinstance(node, nodes.LibraryNode):
        return node.schedule
    raise TypeError(f"node {node} of type {type(node).__name__} carries no schedule")


def is_array_stored_on_GPU(sdfg, array_name):
    storage = sdfg.arrays[array_name].storage
    if storage in GPU_RESIDENT_STORAGES:
        return True
    elif storage in {
        dtypes.StorageType.Default,
        dtypes.StorageType.Register,
        dtypes.StorageType.CPU_Heap,
        dtypes.StorageType.CPU_Pinned,
        dtypes.StorageType.CPU_ThreadLocal,
    }:
        return False
    else:
        raise NotImplementedError(f"array {array_name!r} lives in {storage}, which this pass does not offload")


def get_data_used_by_access_nodes(
    sdfg: SDFG,
    state: SDFGState,
    node: nodes.Node,
    downstream: bool,
    include_scalars: bool = False,
    ordering: bool = True,
    through_copies: bool = True,
) -> OrderedSet[str]:
    """Data of the access nodes ``downstream`` or upstream of ``node``; ``ordering`` follows empty memlets too.

    Placement follows them, and relies on it (tsvc_2_5 ``reduce_inner_carry`` keeps its taskloop's
    output on the device that way). A write analysis must not: an empty memlet only orders, so the
    scalars CloudSC orders after ``zpsupsatsrce`` are not written by the kernel before them. Nor
    does it follow ``through_copies``: past the first non-view access node an edge is a copy the
    host issues, so polybench durbin's staged ``alpha_host`` is not written by the kernel before it.
    """
    arrays: OrderedSet[str] = OrderedSet()
    visited: OrderedSet[nodes.Node] = OrderedSet()

    def visit(node: nodes.Node) -> None:
        if node in visited:  # a view and its container can refer to each other
            return
        visited.add(node)
        if isinstance(node, nodes.AccessNode):
            if is_array(node.data, sdfg) or (include_scalars and is_scalar(node.data, sdfg)):
                arrays.add(node.data)
            elif is_view(node.data, sdfg):
                visit(get_last_view_node(state, node))
            if not through_copies and not is_view(node.data, sdfg):
                return
        for edge in state.out_edges(node) if downstream else state.in_edges(node):
            neighbor = edge.dst if downstream else edge.src
            if isinstance(neighbor, nodes.AccessNode) and (ordering or not edge.data.is_empty()):
                visit(neighbor)

    visit(node)
    return arrays


def get_new_map_identifiers(state: SDFGState, map_label: str, map_param: str):
    existing_labels = OrderedSet(node.label for node in state.nodes())
    existing_params = OrderedSet()
    for node in state.nodes():
        if isinstance(node, nodes.MapEntry):
            existing_params |= OrderedSet(node.map.params)

    suffix = 0
    new_label = map_label
    while new_label in existing_labels:
        suffix += 1
        new_label = f"{map_label}_{suffix}"

    suffix = 0
    new_param = map_param
    while new_param in existing_params:
        suffix += 1
        new_param = f"{map_param}_{suffix}"

    return new_label, new_param


def host_connector_data(state: SDFGState) -> OrderedSet[str]:
    """Containers ``state``'s library nodes reach through host-resident connectors, scalars included."""
    return OrderedSet(
        edge.data.data
        for node in state.nodes()
        if isinstance(node, nodes.LibraryNode) and node.host_connectors
        for edge in state.all_edges(node)
        if not edge.data.is_empty() and (edge.src_conn if edge.src is node else edge.dst_conn) in node.host_connectors
    )


def control_flow_reads(sdfg: SDFG) -> OrderedSet[str]:
    """The containers that conditions, loop headers and interstate edges of ``sdfg`` read: host code outside every
    kernel, which no access node shows."""
    names = OrderedSet(name for edge in sdfg.all_interstate_edges() for name in edge.data.used_arrays(sdfg.arrays))
    for block in sdfg.all_control_flow_blocks():
        for code in block.get_meta_codeblocks():
            names.update(name for name in sdfg.arrays if name in code.get_free_symbols())
    return names
