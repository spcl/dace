# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Facts about containers and nodes shared by the offloading phases."""

import math
from collections.abc import Callable, Container, Iterable

from ordered_set import OrderedSet

from dace import data, dtypes, symbolic, utils
from dace.libraries.standard import nodes as stdnodes
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg import scope as sdscope
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import Edge
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion

#: Connectors the Python frontend wires to ``__pystate`` around a callback, to block reordering.
PYSTATE_CONNECTORS = frozenset({"__istate", "__ostate"})

#: Expansions of a library node that emit code for inside a kernel; any other chosen expansion is a call
#: only host code can issue (a cub device reduce, a vendor BLAS call).
IN_KERNEL_IMPLEMENTATIONS = frozenset({"pure", "pure-seq", "CUDA (block)", "CUDA (block allreduce)"})


def callback_symbol_names(sdfg: SDFG) -> OrderedSet[str]:
    """Names of the ``dace.callback`` symbols declared in ``sdfg`` or any SDFG nested in it."""
    return OrderedSet(
        name
        for scope in sdfg.all_sdfgs_recursive()
        for name, stype in scope.symbols.items()
        if isinstance(stype, dtypes.callback)
    )


def is_callback_tasklet(node: nodes.Node, callbacks: Container[str]) -> bool:
    """A tasklet calling back into Python (``__pystate`` connectors or a ``dace.callback`` symbol): host only."""
    if not isinstance(node, nodes.Tasklet):
        return False
    if PYSTATE_CONNECTORS.intersection(node.in_connectors) or PYSTATE_CONNECTORS.intersection(node.out_connectors):
        return True
    code = node.code.as_string or ""
    return any(name in code for name in callbacks)  # type: ignore[attr-defined]


def scope_holds_callback(state: SDFGState, entry: nodes.MapEntry, callbacks: Container[str]) -> bool:
    """``entry``'s scope contains a callback, at any depth, so the scope is host code."""
    for node in state.scope_subgraph(entry, include_entry=False, include_exit=False).nodes():
        inner = (
            [inner for inner, _ in node.sdfg.all_nodes_recursive()] if isinstance(node, nodes.NestedSDFG) else [node]
        )
        if any(is_callback_tasklet(candidate, callbacks) for candidate in inner):
            return True
    return False


def holds(node: nodes.Node, predicate: Callable[[nodes.Node], bool]) -> bool:
    """``predicate`` holds for ``node``, or for a node at any depth of the nested SDFG ``node`` is."""
    if isinstance(node, nodes.NestedSDFG):
        return any(predicate(inner) for inner, _ in node.sdfg.all_nodes_recursive())
    return predicate(node)


def host_level_nested_sdfgs(state: SDFGState) -> list[nodes.NestedSDFG]:
    """The nested SDFGs outside every map of ``state``: one in a map is device code."""
    return [node for node in state.scope_children()[None] if isinstance(node, nodes.NestedSDFG)]


def is_device_node(node: nodes.Node) -> bool:
    """A map or library node scheduled on the device."""
    return isinstance(node, (nodes.MapEntry, nodes.LibraryNode)) and node.schedule in dtypes.GPU_SCHEDULES


def is_device_work(node: nodes.Node) -> bool:
    """A map or library node scheduled on the device, or a nested SDFG holding one."""
    return holds(node, is_device_node)


def is_device_wide_libnode(node: nodes.Node) -> bool:
    """A library node with a chosen expansion that host code issues, so no kernel can contain it."""
    return (
        isinstance(node, nodes.LibraryNode)
        and not isinstance(node, (stdnodes.CopyLibraryNode, stdnodes.FillLibraryNode))
        and node.implementation is not None
        and node.implementation not in IN_KERNEL_IMPLEMENTATIONS
    )


def interstate_reads(sdfg: SDFG, edges: Iterable[Edge]) -> OrderedSet[str]:
    """The containers of ``sdfg`` that ``edges`` read; interstate edges are host code."""
    return OrderedSet(name for edge in edges for name in edge.data.used_arrays(sdfg.arrays))


def header_reads(sdfg: SDFG, block: ControlFlowBlock) -> OrderedSet[str]:
    """The containers a loop's or a conditional's header reads on the host."""
    if not isinstance(block, (ConditionalBlock, LoopRegion)):
        return OrderedSet()
    return OrderedSet(memlet.data for memlet in block.get_meta_read_memlets() if memlet.data in sdfg.arrays)


def control_flow_reads(sdfg: SDFG, region: ControlFlowRegion) -> OrderedSet[str]:
    """What the interstate edges and the loop and branch headers in ``region`` read, at any depth."""
    reads = interstate_reads(sdfg, region.all_interstate_edges(recursive=True))
    for block in (region, *region.all_control_flow_blocks(recursive=True)):
        reads |= header_reads(sdfg, block)
    return reads


def is_array_stored_on_GPU(sdfg: SDFG, array_name: str) -> bool:
    return sdfg.arrays[array_name].storage in GPU_RESIDENT_STORAGES


def host_name(name: str) -> str:
    """Host twin of ``name``; a ``__return`` twin is a buffer, so it leaves the reserved namespace."""
    if name.startswith("__return"):
        return f"buffer__return{name[8:]}_host"
    return f"{name}_host"


def gpu_name(name: str) -> str:
    """Device twin of ``name``; see :func:`host_name`."""
    if name.startswith("__return"):
        return f"buffer__return{name[8:]}_gpu"
    return f"{name}_gpu"


def twin_name(sdfg: SDFG, name: str) -> str:
    """The name of ``name``'s copy on the side it does not live on."""
    return host_name(name) if is_array_stored_on_GPU(sdfg, name) else gpu_name(name)


def is_read(sdfg: SDFG, name: str, outside_kernels: bool = False) -> bool:
    """Something reads ``name``: an access node with an out-edge, or an interstate edge, a loop header or a branch
    condition naming it, in ``sdfg`` or in an SDFG nested in it. With ``outside_kernels`` an access node inside a kernel does not count."""
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            if any(
                node.data == name
                and state.out_degree(node) > 0
                and not (outside_kernels and sdscope.is_devicelevel_gpu(nested, state, node))
                for node in state.data_nodes()
            ):
                return True
        if any(name in edge.data.used_arrays(nested.arrays) for edge in nested.all_interstate_edges()):
            return True
        if any(
            name in region.used_symbols(all_symbols=False, with_contents=False)
            for region in nested.all_control_flow_regions()
        ):
            return True
    return False


def is_overwritten_by_a_map(sdfg: SDFG, state: SDFGState, name: str) -> bool:
    """The only access to ``name`` in ``state`` writes each of its elements in a map outside every other map: the map
    has as many iterations as ``name`` has elements, and no two of them write the same one."""
    accesses = [node for node in state.data_nodes() if node.data == name]
    if len(accesses) != 1 or state.in_degree(accesses[0]) != 1 or state.out_degree(accesses[0]) != 0:
        return False
    path = state.memlet_path(state.in_edges(accesses[0])[0])
    write = path[0].data
    maps = [edge.dst.map for edge in path[:-1]]
    if not isinstance(path[0].src, nodes.Tasklet) or not maps or write.dynamic or write.wcr is not None:
        return False
    params = [param for scope in maps for param in scope.params]
    shifted: list[str] = []
    for begin, end, _ in write.subset.ndrange():
        used = [symbol for symbol in symbolic.pystr_to_symbolic(begin).free_symbols if str(symbol) in params]
        if begin != end or len(used) > 1:
            return False
        if used:
            if used[0] in (begin - used[0]).free_symbols:  # more than a shift: two iterations can meet
                return False
            shifted.append(str(used[0]))
    iterations = math.prod(scope.range.num_elements() for scope in maps)
    return sorted(shifted) == sorted(params) and bool(
        symbolic.equal(iterations, sdfg.arrays[name].total_size, is_length=False)
    )


def is_unoffloadable(desc: data.Data) -> bool:
    """A structure or container of containers: no single buffer to place."""
    return isinstance(desc, (data.Structure, data.StructureView, data.ContainerArray, data.ContainerView))


def is_array(data_name: str, sdfg: SDFG) -> bool:
    """A buffer with a location of its own: not a view (placed with its container), not a container kind, and
    not a constant (declared on both sides)."""
    desc = sdfg.arrays[data_name]
    return (
        isinstance(desc, data.Array)
        and not isinstance(desc, data.View)
        and not is_unoffloadable(desc)
        and data_name not in sdfg.constants
    )


def is_length1_array(data_name: str, sdfg: SDFG) -> bool:
    """A length-1 array, not a view (a Scalar cannot carry the ``views`` edge)."""
    desc = sdfg.arrays[data_name]
    return is_array(data_name, sdfg) and len(desc.shape) == 1 and desc.shape[0] == 1


def enclosing_kernel(scopes: dict[nodes.Node, nodes.Node | None], node: nodes.Node) -> nodes.MapEntry | None:
    """The kernel around ``node``, or None outside every kernel."""
    scope = scopes[node]
    while scope is not None:
        if isinstance(scope, nodes.MapEntry) and scope.map.schedule in dtypes.GPU_KERNEL_SCHEDULES:
            return scope
        scope = scopes[scope]
    return None


def get_data_used_by_access_nodes(
    sdfg: SDFG,
    state: SDFGState,
    node: nodes.Node,
    downstream: bool,
    include_scalars: bool = False,
    ordering: bool = True,
    through_copies: bool = True,
) -> OrderedSet[str]:
    """Arrays reachable from ``node`` through access nodes, following empty memlets and copies if asked."""
    arrays: OrderedSet[str] = OrderedSet()
    visited: OrderedSet[nodes.Node] = OrderedSet()
    stack = [node]
    while stack:
        current = stack.pop()
        if current in visited:
            continue
        visited.add(current)
        children: list[nodes.Node] = []
        stops = False
        if isinstance(current, nodes.AccessNode):
            desc = sdfg.arrays[current.data]
            if is_array(current.data, sdfg) or (include_scalars and isinstance(desc, data.Scalar)):
                arrays.add(current.data)
            if isinstance(desc, data.View):
                origin = sdutil.get_last_view_node(state, current)
                children = [] if origin is None else [origin]
            stops = not through_copies and not isinstance(desc, data.View)
        if not stops:
            edges = state.out_edges(current) if downstream else state.in_edges(current)
            children += [
                neighbor
                for neighbor, edge in ((edge.dst if downstream else edge.src, edge) for edge in edges)
                if isinstance(neighbor, nodes.AccessNode) and (ordering or not edge.data.is_empty())
            ]
        stack.extend(reversed(children))
    return arrays


def data_written_by_device_code(sdfg: SDFG) -> OrderedSet[str]:
    """Descriptors a kernel writes that outlive it: through its exit, or inside it and accessed elsewhere too."""
    through_the_exit: OrderedSet[str] = OrderedSet()
    written_inside: OrderedSet[str] = OrderedSet()
    kernels_per_data: dict[str, OrderedSet[nodes.MapEntry | None]] = {}
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.nodes():
            if isinstance(node, (nodes.MapExit, nodes.LibraryNode)) and node.schedule in dtypes.GPU_SCHEDULES:
                through_the_exit |= get_data_used_by_access_nodes(
                    sdfg, state, node, downstream=True, include_scalars=True, ordering=False, through_copies=False
                )
            if not isinstance(node, nodes.AccessNode) or node.data not in sdfg.arrays:
                continue
            kernel = enclosing_kernel(scopes, node)
            kernels_per_data.setdefault(node.data, OrderedSet()).add(kernel)
            if kernel is not None and state.in_degree(node) > 0:
                written_inside.add(node.data)
    return through_the_exit | OrderedSet(name for name in written_inside if len(kernels_per_data[name]) > 1)


def device_resident(sdfg: SDFG) -> OrderedSet[str]:
    """Every container left in a GPU storage, qualified by the id of the SDFG that holds it."""
    return OrderedSet(
        f"{nested.cfg_id}.{name}"
        for nested in sdfg.all_sdfgs_recursive()
        for name, desc in nested.arrays.items()
        if desc.storage in GPU_RESIDENT_STORAGES
    )


def refuse_by_value_scalars_the_device_writes(sdfg: SDFG) -> None:
    """Raise if a Scalar a kernel writes would reach that kernel by value, which discards the write."""
    offenders = [
        name
        for name in data_written_by_device_code(sdfg)
        if isinstance(sdfg.arrays[name], data.Scalar) and sdfg.arrays[name].storage != dtypes.StorageType.GPU_Global
    ]
    if offenders:
        raise ValueError(
            f"device code writes {offenders}, still Scalars in host storage; a kernel takes those "
            "by value, so the write would be lost"
        )


def kernels_touching(sdfg: SDFG) -> dict[str, OrderedSet[nodes.MapEntry | None]]:
    """The kernels each container of ``sdfg`` is accessed in; None stands for an access outside every kernel."""
    touching: dict[str, OrderedSet[nodes.MapEntry | None]] = {}
    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.data_nodes():
            touching.setdefault(node.data, OrderedSet()).add(enclosing_kernel(scopes, node))
    return touching


def register_kernel_local_transients(sdfg: SDFG) -> None:
    """Make a register of every ``Default`` transient that only one kernel accesses. In a kernel with thread-block maps
    it stays ``Default``: code generation knows whether the threads share it."""
    for nested in sdfg.all_sdfgs_recursive():
        with_blocks = OrderedSet(
            enclosing_kernel(state.scope_dict(), node)
            for state in nested.states()
            for node in state.nodes()
            if isinstance(node, nodes.MapEntry) and node.map.schedule in dtypes.GPU_THREAD_SCHEDULES
        )
        for name, owners in kernels_touching(nested).items():
            desc = nested.arrays.get(name)
            if (
                desc is not None
                and desc.transient
                and desc.storage == dtypes.StorageType.Default
                and not isinstance(desc, (data.View, data.Stream))
                and len(owners) == 1
                and owners[0] is not None
                and owners[0] not in with_blocks
            ):
                desc.storage = dtypes.StorageType.Register


def new_map_identifiers(state: SDFGState, map_label: str, map_param: str) -> tuple[str, str]:
    """A map label new to the state and a parameter new to every symbol, descriptor and map parameter of the
    SDFG tree the state is in."""
    root = state.sdfg
    while root.parent_sdfg is not None:
        root = root.parent_sdfg
    taken = {node.label for node in state.nodes()}
    reserved = {
        name for scope in root.all_sdfgs_recursive() for names in (scope.symbols, scope.arrays) for name in names
    }
    reserved.update(
        param for node, _ in root.all_nodes_recursive() if isinstance(node, nodes.MapEntry) for param in node.map.params
    )
    return utils.find_new_name(map_label, taken), utils.find_new_name(map_param, reserved)
