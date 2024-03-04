# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
from collections import defaultdict
from collections.abc import Callable

from dace import data, dtypes
from dace.memlet import Memlet
from dace.sdfg import SDFG, SDFGState, nodes, validation
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import Edge, SubgraphView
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
        struct = isinstance(node.sdfg.arrays[cname], data.Structure)
        dtype = node.sdfg.arrays[cname].dtype
        ctype = dtype if scalar or struct else dtypes.pointer(dtype)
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


def widen_mapped_symbols(state: SDFGState, node: nodes.NestedSDFG) -> None:
    """
    Widens each symbol of a nested SDFG that is declared narrower than the expression mapped to it, e.g., one declared
    by ``add_nested_sdfg`` before the node was placed in the map that defines the expression. The symbol keeps its kind
    (signed, unsigned or floating point).

    :param state: The state that contains ``node``.
    :param node: The nested SDFG node.
    """
    outer_symbols = None
    for name, value in node.symbol_mapping.items():
        declared = node.sdfg.symbols.get(name)
        if declared is None:
            continue
        if outer_symbols is None:
            outer_symbols = state.symbols_defined_at(node)
        mapped = infer_expr_type(value, outer_symbols)
        # Across kinds, a float value would make an integer symbol a double and an unsigned one would drop its sign
        if (
            mapped is not None
            and mapped.bytes > declared.bytes
            and type(declared) is type(mapped) is dtypes.typeclass
            and declared.as_numpy_dtype().kind == mapped.as_numpy_dtype().kind
        ):
            node.sdfg.symbols[name] = mapped


#############################################################################
# Default schedule and storage type inference


def set_default_schedule_and_storage_types(
    scope: SDFG | SDFGState | nodes.EntryNode,
    parent_schedules: list[dtypes.ScheduleType] = None,
    use_parent_schedule: bool = False,
    state: SDFGState = None,
    child_nodes: dict[nodes.Node, list[nodes.Node]] = None,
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

        # Take care of remaining scalars without access nodes
        for aname, desc in scope.arrays.items():
            # If not transient in a nested SDFG, take storage from parent, regardless of current type
            if sdutil.is_global_variable(scope, aname):
                desc.storage = _global_variable_storage(desc)
            elif not desc.transient and scope.parent_sdfg is not None:
                desc.storage = get_storage_from_parent(aname, scope)
            elif (desc.transient or scope.parent_sdfg is None) and desc.storage == dtypes.StorageType.Default:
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
        # Other nodes only need neighboring memlets
        memlets = {e.data.data for e in state.all_edges(node) if not e.data.is_empty()}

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


def _global_variable_storage(desc: data.Data) -> dtypes.StorageType:
    """Returns the storage of a global variable, which does not depend on where it is used."""
    return dtypes.StorageType.CPU_Heap if desc.storage == dtypes.StorageType.Default else desc.storage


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
        if sdutil.is_global_variable(sdfg, node.data):
            desc.storage = _global_variable_storage(desc)
        # If not transient in a nested SDFG, take storage from parent, regardless of current type
        elif not desc.transient and sdfg.parent is not None:
            desc.storage = get_storage_from_parent(node.data, sdfg)
        elif desc.storage == dtypes.StorageType.Default:
            if isinstance(desc, data.View):
                view_nodes.append(node)
            else:
                desc.storage = child_storage

    for node in view_nodes:
        desc = node.desc(sdfg)
        if desc.storage != dtypes.StorageType.Default:  # Resolved through another access node
            continue
        viewed = sdutil.get_view_node(state, node)
        viewed_storage = (
            viewed.desc(sdfg).storage if isinstance(viewed, nodes.AccessNode) else dtypes.StorageType.Default
        )
        desc.storage = viewed_storage if viewed_storage != dtypes.StorageType.Default else child_storage

    # Take care of code->code edges that do not have access nodes
    for edge in scope_subgraph.edges():
        if not edge.data.is_empty():
            desc = sdfg.arrays[edge.data.data]
            if sdutil.is_global_variable(sdfg, edge.data.data):
                desc.storage = _global_variable_storage(desc)
            # If not transient in a nested SDFG, take storage from parent, regardless of current type
            elif not desc.transient and sdfg.parent is not None:
                desc.storage = get_storage_from_parent(edge.data.data, sdfg)
            elif desc.storage == dtypes.StorageType.Default:
                desc.storage = child_storage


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
