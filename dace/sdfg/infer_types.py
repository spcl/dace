# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import re
from collections import defaultdict
from collections.abc import Callable, Iterator

from dace import data, dtypes, symbolic
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes, validation
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import Edge, SubgraphView
from dace.sdfg.state import LoopRegion
from dace.sdfg.type_inference import infer_expr_type
from dace.sdfg.utils import dfs_topological_sort

#############################################################################
# Connector type inference


def infer_out_connector_type(sdfg: SDFG, state: SDFGState, node: nodes.CodeNode, cname: str) -> dtypes.typeclass | None:
    """
    Tries to infer a single output connector type on a Tasklet or Nested SDFG node.

    :param sdfg: The SDFG to infer in.
    :param state: The state in which the code node resides.
    :param node: The tasklet to infer.
    :param cname: An input/output connector name to infer.
    :return: The connector type, or None if a type could not be inferred.
    """
    e = next(state.out_edges_by_connector(node, cname))
    if cname is None:
        return None
    scalar = (
        bool(e.data.subset)
        and e.data.subset.num_elements() == 1
        and (not e.data.dynamic or (e.data.dynamic and e.data.wcr is not None))
    )
    if e.data.data is not None:
        allocated_as_scalar = sdfg.arrays[e.data.data].storage is not dtypes.StorageType.GPU_Global
    else:
        allocated_as_scalar = True

    # If nested SDFG, try to use internal array type
    if isinstance(node, nodes.NestedSDFG):
        scalar = isinstance(node.sdfg.arrays[cname], data.Scalar) and allocated_as_scalar
        dtype = node.sdfg.arrays[cname].dtype
        ctype = dtype if scalar else dtypes.pointer(dtype)
    elif e.data.data is not None:  # Obtain type from memlet
        scalar |= isinstance(sdfg.arrays[e.data.data], data.Scalar)
        if isinstance(node, nodes.LibraryNode):
            scalar &= allocated_as_scalar
        dtype = sdfg.arrays[e.data.data].dtype
        ctype = dtype if scalar else dtypes.pointer(dtype)
    else:
        return None

    return ctype


def infer_in_connector_type(sdfg: SDFG, state: SDFGState, node: nodes.Node, cname: str) -> dtypes.typeclass:
    """
    Infers a single input connector type of a node from the edge connected to it.

    :param sdfg: The SDFG to infer in.
    :param state: The state in which the node resides.
    :param node: The node to infer.
    :param cname: The input connector name.
    :return: The connector type.
    :raises TypeError: If the edge comes from a code node whose output type is not known.
    """
    e = next(state.in_edges_by_connector(node, cname))
    scalar = bool(e.data.subset) and e.data.subset.num_elements() == 1
    if e.data.data is not None:
        allocated_as_scalar = sdfg.arrays[e.data.data].storage is not dtypes.StorageType.GPU_Global
    else:
        allocated_as_scalar = True

    # If nested SDFG, try to use internal array type
    if isinstance(node, nodes.NestedSDFG):
        # NOTE: Scalars allocated on the host can be read by GPU kernels. Therefore, we do not need
        # to use the `allocated_as_scalar` check here.
        scalar = isinstance(node.sdfg.arrays[cname], data.Scalar)
        struct = isinstance(node.sdfg.arrays[cname], data.Structure)
        dtype = node.sdfg.arrays[cname].dtype
        return dtype if scalar or struct else dtypes.pointer(dtype)
    if e.data.data is not None:  # Obtain type from memlet
        scalar |= isinstance(sdfg.arrays[e.data.data], data.Scalar)
        if isinstance(node, nodes.LibraryNode):
            scalar &= allocated_as_scalar
        dtype = sdfg.arrays[e.data.data].dtype
        return dtype if scalar else dtypes.pointer(dtype)

    # Code->Code
    src_edge = state.memlet_path(e)[0]
    sconn = src_edge.src.out_connectors[src_edge.src_conn]
    if sconn.type is None:
        raise TypeError(f'Ambiguous or uninferable type in connector "{sconn}" of node "{src_edge.src}"')
    return sconn


def infer_connector_types(sdfg: SDFG):
    """
    Infers connector types throughout an SDFG and its nested SDFGs in-place.

    :param sdfg: The SDFG to infer.
    """
    # Loop over states, and in a topological sort over each state's nodes
    for state in sdfg.states():
        for node in dfs_topological_sort(state):
            # Try to infer input connector type from node type or previous edges
            for e in state.in_edges(node):
                cname = e.dst_conn
                if cname is None:
                    continue

                if node.in_connectors[cname].type is None:
                    node.in_connectors[cname] = infer_in_connector_type(sdfg, state, node, cname)

            # Try to infer outputs from output edges
            for e in state.out_edges(node):
                cname = e.src_conn
                if cname is None:
                    continue

                if node.out_connectors[cname].type is None:
                    ctype = infer_out_connector_type(sdfg, state, node, cname)
                    if ctype is not None:
                        node.out_connectors[cname] = ctype

            if isinstance(node, nodes.NestedSDFG):
                widen_mapped_symbols(state, node)

            # Let the node infer other output types on its own
            node.infer_connector_types(sdfg, state)

            # If there are any remaining uninferable connectors, fail
            for e in state.out_edges(node):
                cname = e.src_conn
                if cname and node.out_connectors[cname] is None:
                    raise TypeError(f'Ambiguous or uninferable type in connector "{cname}" of node "{node}"')


def mapped_symbol_types(
    state: SDFGState,
    node: nodes.NestedSDFG,
    defined_at: Callable[[SDFGState, nodes.Node], dict[str, dtypes.typeclass]] | None = None,
) -> Iterator[tuple[str, dtypes.typeclass, dtypes.typeclass]]:
    """
    Yields ``(name, declared, mapped)`` for each symbol of a nested SDFG that is declared there and whose mapped
    expression has an inferable type.

    :param state: The state that contains ``node``.
    :param node: The nested SDFG node.
    :param defined_at: The symbols visible at ``node``, by default ``state.symbols_defined_at``. A caller walking many
                       nodes passes a cached oracle.
    """
    outer_symbols = None
    for name, value in node.symbol_mapping.items():
        declared = node.sdfg.symbols.get(name)
        if declared is None:
            continue
        if outer_symbols is None:
            outer_symbols = defined_at(state, node) if defined_at is not None else state.symbols_defined_at(node)
        mapped = infer_expr_type(value, outer_symbols)
        if mapped is not None:
            yield name, declared, mapped


def same_scalar_kind(declared: dtypes.typeclass, mapped: dtypes.typeclass) -> bool:
    """Whether two dtypes are plain scalars of one kind (signed, unsigned or floating point)."""
    return (
        type(declared) is type(mapped) is dtypes.typeclass
        and declared.as_numpy_dtype().kind == mapped.as_numpy_dtype().kind
    )


def widen_mapped_symbols(state: SDFGState, node: nodes.NestedSDFG) -> None:
    """
    Widens each symbol of a nested SDFG that is declared narrower than the expression mapped to it, e.g., one declared
    by ``add_nested_sdfg`` before the node was placed in the map that defines the expression. The symbol keeps its kind
    (signed, unsigned or floating point).

    :param state: The state that contains ``node``.
    :param node: The nested SDFG node.
    """
    for name, declared, mapped in mapped_symbol_types(state, node):
        # Across kinds, a float value would make an integer symbol a double and an unsigned one would drop its sign
        if mapped is not None and mapped.bytes > declared.bytes and same_scalar_kind(declared, mapped):
            node.sdfg.set_symbol_type(name, mapped)


#############################################################################
# Default schedule and storage type inference


def set_default_schedule_and_storage_types(
    scope: SDFG | SDFGState | nodes.EntryNode,
    parent_schedules: list[dtypes.ScheduleType | None] | None = None,
    use_parent_schedule: bool = False,
    state: SDFGState | None = None,
    child_nodes: dict[nodes.Node, list[nodes.Node]] | None = None,
):
    """
    Sets default storage and schedule types throughout SDFG in-place.
    Replaces ``ScheduleType.Default`` and ``StorageType.Default``
    with the corresponding types according to the parent scope's schedule.

    The defaults for storage types are determined by the
    ``dtypes.SCOPEDEFAULT_STORAGE`` dictionary (for example, a GPU device
    schedule, by default, will allocate containers on the shared memory).
    Following storage type inference for a scope, nested scopes (e.g., map entry, nested SDFG)
    are evaluated using the ``dtypes.STORAGEDEFAULT_SCHEDULE`` dictionary (for example, a
    default map with only GPU arrays connected to it will execute on the GPU). This decision
    is superseded if the schedule is specified in ``dtypes.SCOPEDEFAULT_SCHEDULE`` (e.g.,
    a map nested in a CPU multi-core map will by default run within a single thread).
    If no default schedule is found while traversing the parent scopes, the chosen schedule will be
    determined based on the SDFG's device, as specified in ``dtypes.DEFAULT_TOPLEVEL_STORAGE`` and
    ``dtypes.DEFAULT_TOPLEVEL_SCHEDULE``.
    May raise ``InvalidSDFGNodeError`` if a default scope is ambiguous based on surrounding
    storage types.

    :param scope: The SDFG, state, or scope to infer.
    :param parent_schedules: A list of ScheduleType elements representing
                             an ordered list of schedules, from the global schedule
                             on the top-level SDFG (usually ``None``), up to this
                             point.
    :param use_parent_schedule: If True, uses the parent scope's schedule type
                                directly, instead of the default schedule type.
                                Used when expanding nested SDFGs to preserve their
                                top-level schedule.
    :param state: (Use when working with a single scope) The parent state.
    :param child_nodes: (Use when working with a single scope) A mapping of each scope entry
                        node to its children.
    """
    parent_schedules = parent_schedules or [None]

    if isinstance(scope, SDFG):
        # Set device for default top-level schedules and storages
        for state in scope.states():
            set_default_schedule_and_storage_types(
                state,
                parent_schedules,
                use_parent_schedule=use_parent_schedule,
                state=state,
                child_nodes=state.scope_children(),
            )

        # Take care of remaining scalars without access nodes. Data WITH an access node that is still
        # Default was left so by an undetermined parent schedule (an expansion inferred before its
        # parent was), and belongs to the inference that later resolves that parent, not to the stack.
        accessed = {node.data for state in scope.states() for node in state.data_nodes()}
        for aname, desc in scope.arrays.items():
            # If not transient in a nested SDFG, take storage from parent, regardless of current type
            if not desc.transient and scope.parent_sdfg is not None:
                desc.storage = get_storage_from_parent(aname, scope)
            elif (
                (desc.transient or scope.parent_sdfg is None)
                and desc.storage == dtypes.StorageType.Default
                and aname not in accessed
            ):
                # Indeterminate storage type, set to register
                desc.storage = dtypes.StorageType.Register
        return

    # Setup arguments
    parent_node = None if isinstance(scope, SDFGState) else scope
    if state is None:
        if isinstance(scope, SDFGState):
            state = scope
        else:
            raise ValueError("SDFG state cannot be None when inferring a scope")
    if child_nodes is None:
        child_nodes = state.scope_children()

    ############################################

    # Set default storage types in this scope
    _set_default_storage_in_scope(state, parent_node, parent_schedules, child_nodes)

    # Set default schedules in this scope based on parent schedule and inferred storage types
    nested_scopes = _set_default_schedule_in_scope(
        state, parent_node, parent_schedules, child_nodes, use_parent_schedule
    )

    # Loop over internal nested SDFGs and scope entry nodes
    for nnode in nested_scopes:
        # Continue through nested SDFGs
        if isinstance(nnode, nodes.NestedSDFG):
            nscope = nnode.sdfg
            child_nodes = None
            extra_parent_schedules = []
        else:
            nscope = nnode
            extra_parent_schedules = [nnode.schedule]
        set_default_schedule_and_storage_types(
            nscope,
            parent_schedules + extra_parent_schedules,
            use_parent_schedule=False,
            state=state,
            child_nodes=child_nodes,
        )


def enclosing_schedules(state: SDFGState, node: nodes.Node) -> list[dtypes.ScheduleType | None]:
    """The ``parent_schedules`` that :func:`set_default_schedule_and_storage_types` hands a nested SDFG at
    ``node``'s position: ``None`` for the outermost SDFG, then the schedule of every scope enclosing ``node``,
    outermost first, across the nested SDFGs around ``state``.

    A kernel whose thread blocks are implicit (no thread-block map under it) runs its body once per
    thread, so a ``GPU_ThreadBlock`` follows its ``GPU_Device``: the special case
    :func:`_set_default_storage_in_scope` applies to the kernel's own scope, recorded where it holds. Taken
    inside the nested SDFG instead, it would read that SDFG's own ``Default`` maps as thread-block maps.

    A library expansion inferred from its node's schedule alone saw a ``Sequential`` node in a kernel as
    host code -- ``Sequential`` defers to the scope around it, and there was none -- and placed its
    transients in ``CPU_Heap``, allocated outside the kernel.

    :param state: the state holding ``node``.
    :param node: the node, still in ``state``.
    :returns: the schedules, outermost first.
    """
    from dace.transformation.helpers import gpu_map_has_explicit_threadblocks  # Avoid import loops

    chain: list[dtypes.ScheduleType | None] = []  # innermost first
    while True:
        scope = state.entry_node(node)
        while scope is not None:
            if scope.schedule == dtypes.ScheduleType.GPU_Device and not gpu_map_has_explicit_threadblocks(state, scope):
                chain.append(dtypes.ScheduleType.GPU_ThreadBlock)
            chain.append(scope.schedule)
            scope = state.entry_node(scope)
        caller, outer = state.sdfg.parent_nsdfg_node, state.sdfg.parent
        if caller is None or not isinstance(outer, SDFGState):
            break
        node, state = caller, outer
    return [None, *reversed(chain)]


def _determine_child_schedule(parent_schedules: list[dtypes.ScheduleType]) -> dtypes.ScheduleType | None:
    for sched in reversed(parent_schedules):
        if sched is not None and sched in dtypes.SCOPEDEFAULT_SCHEDULE:
            child_sched = dtypes.SCOPEDEFAULT_SCHEDULE[sched]
            if child_sched is not None:
                return child_sched
    return None


def _determine_child_storage(parent_schedules: list[dtypes.ScheduleType]) -> dtypes.StorageType | None:
    for sched in reversed(parent_schedules):
        if sched is not None and sched in dtypes.SCOPEDEFAULT_STORAGE and sched != dtypes.ScheduleType.Sequential:
            child_sched = dtypes.SCOPEDEFAULT_STORAGE[sched]
            if child_sched is not None:
                return child_sched
    return None


def _determine_schedule_from_storage(state: SDFGState, node: nodes.Node) -> dtypes.ScheduleType | None:
    child_schedule = None
    memlets: set[str] = set()
    if node is None or isinstance(node, nodes.NestedSDFG):  # State or nested SDFG
        pass
    elif isinstance(node, nodes.EntryNode):
        # The containers that decide are the ones outside the scope: an edge on the inside may name
        # a buffer the scope gathers into, which says nothing about the schedule the scope should have
        memlets = {
            e.data.data
            for e in state.in_edges(node)
            if not e.data.is_empty() and e.dst_conn and e.dst_conn.startswith("IN_")
        }
        exit_node = state.exit_node(node)
        memlets.update(
            e.data.data
            for e in state.out_edges(exit_node)
            if not e.data.is_empty() and e.src_conn and e.src_conn.startswith("OUT_")
        )
    else:
        # A library node's ``host_connectors`` are the ones its expansion writes from host code even
        # when the rest of it runs on the device -- ArgReduce's CUB call answers into host scalars --
        # and its ``host_or_device_connectors`` are read from either memory. Their storage says nothing
        # about where the node runs, and counting it makes the node read as conflicted.
        host = frozenset()
        if isinstance(node, nodes.LibraryNode):
            host = node.host_connectors | node.host_or_device_connectors
        memlets = {
            e.data.data
            for e in state.all_edges(node)
            if not e.data.is_empty() and (e.dst_conn if e.dst is node else e.src_conn) not in host
        }

    # From memlets, use non-scalar data descriptors for decision
    constraints: set[dtypes.ScheduleType] = set()
    sdfg = state.parent
    for dname in memlets:
        if isinstance(sdfg.arrays[dname], data.Scalar):
            continue  # Skip scalars

        storage = sdfg.arrays[dname].storage
        if storage not in dtypes.STORAGEDEFAULT_SCHEDULE:
            continue
        sched = dtypes.STORAGEDEFAULT_SCHEDULE[storage]
        if sched is None:
            continue
        constraints.add(sched)

    # Some library nodes (e.g., copies, communication) legitimately bridge storages; schedule on the GPU if involved.
    if isinstance(node, nodes.LibraryNode) and node.bridges_storage and dtypes.ScheduleType.GPU_Device in constraints:
        return dtypes.ScheduleType.GPU_Device

    if not constraints:  # No constraints found
        child_schedule = None
    elif len(constraints) > 1:
        raise validation.InvalidSDFGNodeError(
            f"Cannot determine default schedule for node {node}. "
            "Multiple arrays that point to it say that it should be the following schedules: "
            f"{constraints}",
            state.parent,
            state.parent.node_id(state),
            state.node_id(node),
        )
    else:
        child_schedule = next(iter(constraints))

    # If no valid schedules are found and there are no conflicts with storage, use default top-level schedule
    if child_schedule is None:
        child_schedule = dtypes.SCOPEDEFAULT_SCHEDULE[None]

    return child_schedule


#: ``name = expression``, with the comparisons that are not assignments (``<=``, ``==``, ...) left
#: alone, so a loop condition keeps its whole text and a loop step yields only its right-hand side.
ASSIGNMENT = re.compile(r"^\s*[A-Za-z_]\w*\s*=(?!=)\s*(?P<rhs>.+)$", re.DOTALL)


def assigned_expression(statement: str) -> str:
    """The right-hand side of ``statement`` when it assigns, else ``statement`` unchanged."""
    match = ASSIGNMENT.match(statement)
    return match.group("rhs") if match else statement


def symbol_origins(definitions: list[tuple[str, str]]) -> dict[str, set[str]]:
    """``symbol -> the symbols its value is a function of``, resolved transitively.

    ``definitions`` pairs a symbol with the source text that gives it a value: a nested SDFG's
    symbol mapping, or a loop's init / condition / update. A loop iterator bounded by ``p`` is a
    function of ``p``, which is what makes a write indexed by that iterator move with ``p``.
    """
    direct: dict[str, set[str]] = {}
    for name, expression in definitions:
        try:
            symbols = {str(s) for s in symbolic.pystr_to_symbolic(expression).free_symbols}
        except Exception:  # not a symbolic expression (a call, a subscript): nothing to resolve
            symbols = set()
        direct.setdefault(name, set()).update(symbols - {name})

    origins: dict[str, set[str]] = {}
    for name in direct:
        reached: set[str] = set()
        stack = list(direct[name])
        while stack:
            symbol = stack.pop()
            if symbol in reached:
                continue
            reached.add(symbol)
            stack.extend(direct.get(symbol, ()))
        origins[name] = reached or {name}
    return origins


#: How far :func:`map_scope_carries_dependency` follows a write down through nested scopes before it
#: gives up and refuses the schedule. Three levels reach the shape canonicalization produces (map ->
#: NestedSDFG -> inner map or loop body).
WRITE_DESCENT_LIMIT = 3


def write_moves_with(state: SDFGState, edge, varying: set[str], depth: int = 0) -> bool | None:
    """Whether the write arriving on ``edge`` moves with every symbol in ``varying``.

    ``None`` means undecidable, which the caller reads as a conflict.

    A memlet arriving at a scope exit FROM A NESTED SCOPE has been propagated over that scope: the
    per-iteration ``aa[j, 0:N]`` of a row-wise map reads back as the whole ``aa[0:N, 0:N]``, whose
    free symbols name no map parameter at all. Judging that memlet directly calls every such map a
    carried dependency, which is how the gate below turned seven parallel TSVC kernels sequential.
    So a write that comes out of a nested scope is followed to the accesses that produced it, and a
    write this cannot follow stays undecided rather than being read off the widened subset.
    """
    memlet = edge.data
    if isinstance(edge.src, (nodes.MapExit, nodes.NestedSDFG)) and depth >= WRITE_DESCENT_LIMIT:
        return None

    if isinstance(edge.src, nodes.MapExit):
        inner = [e for e in state.in_edges(edge.src) if not e.data.is_empty() and e.data.data == memlet.data]
        if not inner:
            return None
        verdicts = [write_moves_with(state, e, varying, depth + 1) for e in inner]
        return None if None in verdicts else all(verdicts)

    if isinstance(edge.src, nodes.NestedSDFG):
        # Inside the nested SDFG the container is named by the connector and indexed in the nested
        # SDFG's own symbols, so a write index is asked what its value is a FUNCTION of rather than
        # which names it spells. A skewed wavefront writes ``a[_loop_it_0, _loop_it_1]``, whose
        # symbols are inner loop iterators; they move with the enclosing map because the loops that
        # define them are bounded by its parameter.
        conn = edge.src_conn
        if conn is None:
            return None
        definitions = [(str(name), str(outer)) for name, outer in edge.src.symbol_mapping.items()]
        for region in edge.src.sdfg.all_control_flow_regions(recursive=True):
            if not isinstance(region, LoopRegion) or not region.loop_variable:
                continue
            definitions.extend(
                (region.loop_variable, assigned_expression(block.as_string))
                for block in (region.init_statement, region.loop_condition, region.update_statement)
                if block is not None
            )
        origins = symbol_origins(definitions)

        verdicts = []
        for nested_state in edge.src.sdfg.states():
            for access in nested_state.data_nodes():
                if access.data != conn:
                    continue
                for inner_edge in nested_state.in_edges(access):
                    if inner_edge.data.is_empty() or inner_edge.data.wcr is not None:
                        continue
                    if inner_edge.data.subset is None:
                        return None
                    written_by = set()
                    for symbol in inner_edge.data.subset.free_symbols:
                        written_by |= origins.get(str(symbol), {str(symbol)})
                    verdicts.append(not (varying - written_by))
        if not verdicts:
            return None
        return all(verdicts)

    if memlet.subset is None:
        return None
    return not (varying - {str(s) for s in memlet.subset.free_symbols})


def map_scope_carries_dependency(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether ``entry``'s scope reads a container it also writes at an index that does not move with
    every map parameter -- a loop-carried dependency, which no parallel schedule preserves.

    Only the edges INSIDE the scope are read. The ones outside it are propagated, so a per-iteration
    write ``B[i]`` reads back as the whole ``B[0:N]`` and every map would look conflicted. The same
    widening happens one level down, on a write arriving from a nested scope, and there
    :func:`write_moves_with` follows the write to the accesses that produced it. A write that
    carries write-conflict resolution is a reduction the code generator already makes atomic, and a
    parameter with a single iteration cannot carry anything.
    """
    varying = {param for param, size in zip(entry.map.params, entry.map.range.size()) if size != 1}
    if not varying:
        return False
    try:
        exit_node = state.exit_node(entry)
    except (KeyError, StopIteration):  # scope without an exit: undecidable, so refuse the schedule
        return True
    read = {e.data.data for e in state.out_edges(entry) if not e.data.is_empty()}
    for edge in state.in_edges(exit_node):
        memlet = edge.data
        if memlet.is_empty() or memlet.wcr is not None or memlet.data not in read:
            continue
        if write_moves_with(state, edge, varying) is not True:
            return True
    return False


def _set_default_schedule_in_scope(
    state: SDFGState,
    parent_node: nodes.Node,
    parent_schedules: list[dtypes.ScheduleType],
    child_nodes: dict[nodes.Node, list[nodes.Node]],
    use_parent_schedule: bool = False,
) -> list[nodes.EntryNode | nodes.NestedSDFG]:
    nested_scopes: list[nodes.EntryNode | nodes.NestedSDFG] = []

    # Try to determine schedule based on parent schedule(s)
    if use_parent_schedule:
        child_schedule = parent_schedules[-1]
    else:
        child_schedule = _determine_child_schedule(parent_schedules)

        # Special case for dynamic thread-block neighboring schedules
        if child_schedule == dtypes.ScheduleType.GPU_ThreadBlock:
            from dace.transformation.helpers import gpu_map_has_explicit_dyn_threadblocks  # Avoid import loops

            if gpu_map_has_explicit_dyn_threadblocks(state, parent_node):
                child_schedule = dtypes.ScheduleType.GPU_ThreadBlock_Dynamic

    # Set child schedule type in scope
    for node in child_nodes[parent_node]:
        # Set default schedule types
        if isinstance(node, (nodes.EntryNode, nodes.NestedSDFG)):
            nested_scopes.append(node)
            if isinstance(node, nodes.EntryNode) and node.schedule == dtypes.ScheduleType.Default:
                # If parent schedules do not determine child schedule,
                # test for storage of the scope by collecting all neighboring memlets
                if child_schedule is None:
                    local_child_schedule = _determine_schedule_from_storage(state, node)
                else:
                    local_child_schedule = child_schedule
                node.schedule = local_child_schedule
        elif isinstance(node, nodes.LibraryNode):
            if node.schedule == dtypes.ScheduleType.Default:
                if child_schedule is None:
                    local_child_schedule = _determine_schedule_from_storage(state, node)
                else:
                    local_child_schedule = child_schedule
                node.schedule = local_child_schedule

    return nested_scopes


def storage_in_scope(
    desc: data.Data, sdfg: SDFG, child_storage: dtypes.StorageType, parent_schedules: list[dtypes.ScheduleType]
) -> dtypes.StorageType:
    """``child_storage`` for ``desc``, except for an array of a size known only at run time. A block's goes to
    ``GPU_Global``: shared memory is bounded, and ``MoveArrayOutOfKernel`` gives each block its slice of the global
    buffer (seidel_2d's skew tile rows, one ``N - 2`` row per block). A CPU thread's goes to ``CPU_Heap``, where
    codegen would put a ``Register`` one anyway, warning that it did."""
    if not symbolic.issymbolic(desc.total_size, sdfg.constants):
        return child_storage
    if child_storage == dtypes.StorageType.GPU_Shared:
        return dtypes.StorageType.GPU_Global
    if child_storage == dtypes.StorageType.Register and not any(s in dtypes.GPU_SCHEDULES for s in parent_schedules):
        return dtypes.StorageType.CPU_Heap
    return child_storage


def _set_default_storage_in_scope(
    state: SDFGState,
    parent_node: nodes.Node | None,
    parent_schedules: list[dtypes.ScheduleType],
    child_nodes: dict[nodes.Node, list[nodes.Node]],
):
    # Special case for GPU maps without explicit thread-block assignment
    if (
        dtypes.ScheduleType.GPU_Device in parent_schedules
        and dtypes.ScheduleType.GPU_ThreadBlock not in parent_schedules
        and dtypes.ScheduleType.GPU_ThreadBlock_Dynamic not in parent_schedules
    ):
        from dace.transformation.helpers import gpu_map_has_explicit_threadblocks  # Avoid import loops

        # Find GPU scopes without thread-block maps
        if not gpu_map_has_explicit_threadblocks(state, parent_node):
            # Do not modify external list
            parent_schedules = parent_schedules + [dtypes.ScheduleType.GPU_ThreadBlock]
    # End of special case

    sdfg = state.parent
    child_storage = _determine_child_storage(parent_schedules)
    if child_storage is None:
        child_storage = dtypes.SCOPEDEFAULT_STORAGE[None]

    exit_nodes = [state.exit_node(n) for n in child_nodes[parent_node] if isinstance(n, nodes.EntryNode)]
    scope_subgraph = SubgraphView(state, child_nodes[parent_node] + exit_nodes)

    # A view lives where the container behind it lives, which is known once that container has a storage
    view_nodes: list[nodes.AccessNode] = []
    for node in scope_subgraph.nodes():
        if not isinstance(node, nodes.AccessNode):
            continue
        desc = node.desc(sdfg)
        # If not transient in a nested SDFG, take storage from parent, regardless of current type
        if not desc.transient and sdfg.parent is not None:
            desc.storage = get_storage_from_parent(node.data, sdfg)
        elif desc.storage == dtypes.StorageType.Default:
            if isinstance(desc, data.View):
                view_nodes.append(node)
            else:
                desc.storage = storage_in_scope(desc, sdfg, child_storage, parent_schedules)

    for node in view_nodes:
        desc = node.desc(sdfg)
        if desc.storage != dtypes.StorageType.Default:  # Resolved through another access node
            continue
        viewed = sdutil.get_view_node(state, node)
        viewed_storage = (
            viewed.desc(sdfg).storage if isinstance(viewed, nodes.AccessNode) else dtypes.StorageType.Default
        )
        desc.storage = (
            viewed_storage
            if viewed_storage != dtypes.StorageType.Default
            else storage_in_scope(desc, sdfg, child_storage, parent_schedules)
        )

    # Take care of code->code edges that do not have access nodes
    for edge in scope_subgraph.edges():
        if not edge.data.is_empty():
            desc = sdfg.arrays[edge.data.data]
            # If not transient in a nested SDFG, take storage from parent, regardless of current type
            if not desc.transient and sdfg.parent is not None:
                desc.storage = get_storage_from_parent(edge.data.data, sdfg)
            elif desc.storage == dtypes.StorageType.Default:
                desc.storage = storage_in_scope(desc, sdfg, child_storage, parent_schedules)


def get_storage_from_parent(data_name: str, sdfg: SDFG) -> dtypes.StorageType:
    """
    Retrieves the storage type of an array from its parent SDFG.

    :param data_name: The name of the data descriptor.
    :param sdfg: The parent SDFG.
    :return: The storage type of the data descriptor.
    """
    nsdfg_node = sdfg.parent_nsdfg_node
    parent_state = sdfg.parent
    parent_sdfg = parent_state.parent

    # Find data descriptor in parent SDFG
    # NOTE: Assuming that all members of a Structure have the same storage type.
    data_name = data_name.split(".")[0]
    if data_name in nsdfg_node.in_connectors:
        e = next(iter(parent_state.in_edges_by_connector(nsdfg_node, data_name)))
        return parent_sdfg.arrays[e.data.data].storage
    elif data_name in nsdfg_node.out_connectors:
        e = next(iter(parent_state.out_edges_by_connector(nsdfg_node, data_name)))
        return parent_sdfg.arrays[e.data.data].storage

    raise ValueError(f"Could not find data descriptor {data_name} in parent SDFG")


def infer_aliasing(node: nodes.NestedSDFG, sdfg: SDFG, state: SDFGState) -> None:
    """
    Infers aliasing information on nested SDFG arrays based on external edges and connectors.
    Operates in-place on nested SDFG node.

    :param node: The nested SDFG node.
    :param sdfg: Parent SDFG of the nested SDFG node.
    :param state: Parent state of the nested SDFG node.
    """
    data_to_conn: dict[str, set[str]] = defaultdict(set)

    def _infer_aliased_connectors(
        get_edges: Callable[[nodes.NestedSDFG], list[Edge[Memlet]]],
        get_conn: Callable[[Edge[Memlet]], str],
        outgoing: bool,
    ):
        for e in get_edges(node):
            if e.data.is_empty():  # Skip empty memlets
                continue

            # Get all addressed arrays (through views)
            dnames = _get_addressed_arrays(state, e, outgoing=outgoing)

            # Register data name mapping to matching connectors
            conn = get_conn(e)
            for dname in dnames:
                data_to_conn[dname].add(conn)

    # Infer for input arrays
    _infer_aliased_connectors(state.in_edges, lambda e: e.dst_conn, False)

    # Infer for output arrays
    _infer_aliased_connectors(state.out_edges, lambda e: e.src_conn, True)

    # If array is already connected to the nested SDFG in multiple, different connector names;
    # it may alias with others.
    for dname, conns in data_to_conn.items():
        # If the original array may alias already, set the child to alias too
        if len(conns) > 1 or sdfg.arrays[dname].may_alias:
            for aname in conns:
                # Modify internal arrays
                if aname in node.sdfg.arrays:
                    desc = node.sdfg.arrays[aname]
                    if isinstance(desc, data.Array):  # The only data type where may_alias can be set
                        desc.may_alias = True


def _get_addressed_arrays(state: SDFGState, edge: Edge[Memlet], outgoing: bool) -> set[str]:
    """
    Helper function that returns the actual array data descriptor name from a memlet.
    Traces the memlet path out, including through views.
    """
    # Avoid import loop
    from dace.sdfg import utils as sdutil

    mpath = state.memlet_path(edge)
    last_node = mpath[-1].dst if outgoing else mpath[0].src
    if not isinstance(last_node, nodes.AccessNode):
        return {edge.data.data}

    # If access node, find viewed node
    last_node = sdutil.get_all_view_nodes(state, last_node)
    if last_node is None:
        return {edge.data.data}
    return {n.data for n in last_node}
