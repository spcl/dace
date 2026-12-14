# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Exception classes and methods for validation of SDFGs."""

import copy
import functools
import itertools
import os
import warnings
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from dace import dtypes, subsets, symbolic
from dace import graphlib as nx
from dace import subsets as sbs
from dace.dtypes import DebugInfo

if TYPE_CHECKING:
    import dace
    from dace.memlet import Memlet
    from dace.sdfg import SDFG
    from dace.sdfg import graph as gr
    from dace.sdfg.state import ControlFlowRegion

###########################################
# Validation


def validate(graph: "dace.sdfg.graph.SubgraphView"):
    from dace.sdfg import SDFG, SDFGState
    from dace.sdfg.graph import SubgraphView

    gtype = graph.parent if isinstance(graph, SubgraphView) else graph
    if isinstance(gtype, SDFG):
        validate_sdfg(graph)
    elif isinstance(gtype, SDFGState):
        validate_state(graph)


def validate_control_flow_region(
    sdfg: "SDFG",
    region: "ControlFlowRegion",
    initialized_transients: set[str],
    symbols: dict,
    references: set[int] = None,
    **context: bool,
):
    from dace.sdfg.scope import is_in_scope
    from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState

    if len(region.source_nodes()) > 1:
        try:
            region.start_block
        except:
            raise InvalidSDFGError("Starting block is ambiguous or undefined.", sdfg, None)

    in_default_scope = None

    # Check every state separately
    start_block = region.start_block
    visited = set()
    visited_edges = set()
    # Run through blocks via DFS, ensuring that only the defined symbols are available for validation
    for edge in region.dfs_edges(start_block):
        # Source -> inter-state definition -> Destination
        ##########################################
        visited_edges.add(edge)

        # Reference check
        if id(edge) in references:
            raise InvalidSDFGInterstateEdgeError(
                f'Duplicate inter-state edge object detected: "{edge}". Please '
                "copy objects rather than using multiple references to the same one",
                region,
                region.edge_id(edge),
            )
        references.add(id(edge))
        if id(edge.data) in references:
            raise InvalidSDFGInterstateEdgeError(
                f'Duplicate inter-state edge object detected: "{edge}". Please '
                "copy objects rather than using multiple references to the same one",
                region,
                region.edge_id(edge),
            )
        references.add(id(edge.data))

        # Source
        if edge.src not in visited:
            visited.add(edge.src)
            if isinstance(edge.src, SDFGState):
                validate_state(
                    edge.src, region.node_id(edge.src), sdfg, symbols, initialized_transients, references, **context
                )
            elif isinstance(edge.src, ConditionalBlock):
                for _, r in edge.src.branches:
                    if r is not None:
                        validate_control_flow_region(sdfg, r, initialized_transients, symbols, references, **context)
            elif isinstance(edge.src, ControlFlowRegion):
                lsyms = copy.copy(symbols)
                if isinstance(edge.src, LoopRegion) and not edge.src.loop_variable in lsyms:
                    lsyms[edge.src.loop_variable] = None
                validate_control_flow_region(sdfg, edge.src, initialized_transients, lsyms, references, **context)

        ##########################################
        # Edge
        # Check inter-state edge for undefined symbols
        undef_syms = {s for s in edge.data.free_symbols if s not in symbols}
        if len(undef_syms) > 0:
            eid = region.edge_id(edge)
            raise InvalidSDFGInterstateEdgeError(
                f"Undefined symbols in edge: {undef_syms}. Add those with "
                "`sdfg.add_symbol()` or define outside with `dace.symbol()`",
                region,
                eid,
            )

        # Validate inter-state edge names
        issyms = edge.data.new_symbols(sdfg, symbols)
        if any(not dtypes.validate_name(s) for s in issyms):
            invalid = next(s for s in issyms if not dtypes.validate_name(s))
            eid = region.edge_id(edge)
            raise InvalidSDFGInterstateEdgeError(f"Invalid interstate symbol name {invalid}", region, eid)

        # Ensure accessed data containers in assignments and conditions are accessible in this context
        ise_memlets = edge.data.get_read_memlets(sdfg.arrays)
        for memlet in ise_memlets:
            container = memlet.data
            if not _accessible(sdfg, container, context):
                # Check context w.r.t. maps
                if in_default_scope is None:  # Lazy-evaluate in_default_scope
                    in_default_scope = False
                    if sdfg.parent_nsdfg_node is not None:
                        if is_in_scope(
                            sdfg.parent_sdfg, sdfg.parent, sdfg.parent_nsdfg_node, [dtypes.ScheduleType.Default]
                        ):
                            in_default_scope = True
                if in_default_scope is False:
                    eid = region.edge_id(edge)
                    raise InvalidSDFGInterstateEdgeError(
                        f'Trying to read an inaccessible data container "{container}" '
                        f"(Storage: {sdfg.arrays[container].storage}) in host code interstate edge",
                        region,
                        eid,
                    )

        # Check for race conditions on edge assignments
        for aname, aval in edge.data.assignments.items():
            syms = symbolic.free_symbols_and_functions(aval)
            also_assigned = (syms & edge.data.assignments.keys()) - {aname}
            if also_assigned:
                eid = region.edge_id(edge)
                raise InvalidSDFGInterstateEdgeError(
                    f"Race condition: inter-state assignment {aname} = {aval} uses "
                    f"variables {also_assigned}, which are also modified in the same "
                    "edge.",
                    region,
                    eid,
                )

        # Add edge symbols into defined symbols
        symbols.update(issyms)

        ##########################################
        # Destination
        if edge.dst not in visited:
            visited.add(edge.dst)
            if isinstance(edge.dst, SDFGState):
                validate_state(
                    edge.dst, region.node_id(edge.dst), sdfg, symbols, initialized_transients, references, **context
                )
            elif isinstance(edge.dst, ConditionalBlock):
                for _, r in edge.dst.branches:
                    if r is not None:
                        validate_control_flow_region(sdfg, r, initialized_transients, symbols, references, **context)
            elif isinstance(edge.dst, ControlFlowRegion):
                lsyms = copy.copy(symbols)
                if isinstance(edge.dst, LoopRegion) and not edge.dst.loop_variable in lsyms:
                    lsyms[edge.dst.loop_variable] = None
                validate_control_flow_region(sdfg, edge.dst, initialized_transients, lsyms, references, **context)
    # End of block DFS

    # If there is only one block, the DFS will miss it
    if start_block not in visited:
        if isinstance(start_block, SDFGState):
            validate_state(
                start_block, region.node_id(start_block), sdfg, symbols, initialized_transients, references, **context
            )
        elif isinstance(start_block, ConditionalBlock):
            for _, r in start_block.branches:
                if r is not None:
                    validate_control_flow_region(sdfg, r, initialized_transients, symbols, references, **context)
        elif isinstance(start_block, ControlFlowRegion):
            lsyms = copy.copy(symbols)
            if isinstance(start_block, LoopRegion) and not start_block.loop_variable in lsyms:
                lsyms[start_block.loop_variable] = None
            validate_control_flow_region(sdfg, start_block, initialized_transients, lsyms, references, **context)

    # Validate all inter-state edges (including self-loops not found by DFS)
    for eid, edge in enumerate(region.edges()):
        if edge in visited_edges:
            continue

        # Reference check
        if id(edge) in references:
            raise InvalidSDFGInterstateEdgeError(
                f'Duplicate inter-state edge object detected: "{edge}". Please '
                "copy objects rather than using multiple references to the same one",
                region,
                eid,
            )
        references.add(id(edge))
        if id(edge.data) in references:
            raise InvalidSDFGInterstateEdgeError(
                f'Duplicate inter-state edge object detected: "{edge}". Please '
                "copy objects rather than using multiple references to the same one",
                region,
                eid,
            )
        references.add(id(edge.data))

        issyms = edge.data.assignments.keys()
        if any(not dtypes.validate_name(s) for s in issyms):
            invalid = next(s for s in issyms if not dtypes.validate_name(s))
            raise InvalidSDFGInterstateEdgeError(f"Invalid interstate symbol name {invalid}", region, eid)

        # Ensure accessed data containers in assignments and conditions are accessible in this context
        ise_memlets = edge.data.get_read_memlets(sdfg.arrays)
        for memlet in ise_memlets:
            container = memlet.data
            if not _accessible(sdfg, container, context):
                # Check context w.r.t. maps
                if in_default_scope is None:  # Lazy-evaluate in_default_scope
                    in_default_scope = False
                    if sdfg.parent_nsdfg_node is not None:
                        if is_in_scope(
                            sdfg.parent_sdfg, sdfg.parent, sdfg.parent_nsdfg_node, [dtypes.ScheduleType.Default]
                        ):
                            in_default_scope = True
                if in_default_scope is False:
                    raise InvalidSDFGInterstateEdgeError(
                        f'Trying to read an inaccessible data container "{container}" '
                        f"(Storage: {sdfg.arrays[container].storage}) in host code interstate edge",
                        region,
                        eid,
                    )

    # Check for interstate edges that write to scalars or arrays. Per region: this runs once per region, so
    # passing the SDFG re-checked its edges every time and never checked a nested region's own
    _no_writes_to_scalars_or_arrays_on_interstate_edges(region)


def validate_sdfg(sdfg: "dace.sdfg.SDFG", references: set[int] = None, **context: bool):
    """Verifies the correctness of an SDFG by applying multiple tests.

    :param sdfg: The SDFG to verify.
    :param references: An optional set keeping seen IDs for object
                       miscopy validation.
    :param context: An optional dictionary of boolean attributes
                    used to understand the context of this validation
                    (e.g., is this in a GPU kernel).

    Raises an InvalidSDFGError with the erroneous node/edge
    on failure.
    """
    # Avoid import loop
    from dace import data as dt
    from dace.sdfg import nodes as nd
    from dace.sdfg.scope import is_devicelevel_gpu
    from dace.sdfg.state import ConditionalBlock
    from dace.sdfg.symbol_repo import scope_bound_names

    references = references or set()
    context.setdefault("_loop_carry_facts", {})

    # Reference check
    if id(sdfg) in references:
        raise InvalidSDFGError(
            f'Duplicate SDFG detected: "{sdfg.name}". Please copy objects '
            "rather than using multiple references to the same one",
            sdfg,
            None,
        )
    references.add(id(sdfg))

    try:
        # SDFG-level checks
        if not dtypes.validate_name(sdfg.name):
            raise InvalidSDFGError("Invalid name", sdfg, None)
        if sdfg.instrument == dtypes.InstrumentationType.GPU_Events:
            raise InvalidSDFGError(GPU_EVENTS_KERNELS_ONLY, sdfg, None)

        for cfg in sdfg.all_control_flow_regions():
            if isinstance(cfg, ConditionalBlock):
                continue
            blocks = cfg.nodes()
            if len(blocks) != len({s.label for s in blocks}):
                raise InvalidSDFGError("Found multiple blocks with the same name in " + cfg.name, sdfg, None)

        # Check the names of data descriptors and co.
        seen_names: set[str] = set()
        for obj_names in [sdfg.arrays.keys(), sdfg.symbols.keys()]:
            if not seen_names.isdisjoint(obj_names):
                raise InvalidSDFGError(
                    f'Found duplicated names: "{seen_names.intersection(obj_names)}". Please ensure '
                    "that the names of symbols and data descriptors are unique.",
                    sdfg,
                    None,
                )
            seen_names.update(obj_names)

        sdfg.symbol_repo.validate(sdfg)
        scoped = sorted(scope_bound_names(sdfg) & sdfg.symbols.keys())
        if scoped:
            raise InvalidSDFGError(
                f"Symbols {scoped} are bound by a loop or map scope, so they cannot also be SDFG symbols", sdfg, None
            )

        # Ensure that there is a mentioning of constants in either the array or symbol.
        for const_name, (const_type, _) in sdfg.constants_prop.items():
            if const_name in sdfg.arrays:
                if const_type.dtype != sdfg.arrays[const_name].dtype:
                    # This should actually be an error, but there is a lots of code that depends on it.
                    warnings.warn(
                        f'Mismatch between constant and data descriptor of "{const_name}", '
                        f'expected to find "{const_type}" but found "{sdfg.arrays[const_name]}".'
                    )
            elif const_name in sdfg.symbols:
                if const_type.dtype != sdfg.symbols[const_name]:
                    # This should actually be an error, but there is a lots of code that depends on it.
                    warnings.warn(
                        f'Mismatch between constant and symbol type of "{const_name}", '
                        f'expected to find "{const_type}" but found "{sdfg.symbols[const_name]}".'
                    )

        # Test the return value. Checked on the top-level SDFG only, not on nested SDFGs.
        returned_arguments = sdfg.returned_arguments
        for slot, argument in returned_arguments.items():
            if slot in sdfg._arrays or argument not in sdfg._arrays or sdfg._arrays[argument].transient:
                raise InvalidSDFGError(
                    f"Return slot `{slot}` must have no container and name a non-transient argument, not `{argument}`",
                    sdfg,
                    None,
                )
        slots = sdfg._arrays.keys() | returned_arguments.keys()
        tuple_return_args = {n for n in slots if n.startswith("__return_")}
        if sdfg.parent is not None:
            tuple_return_args = set()
        elif "__return" in slots and tuple_return_args:
            raise InvalidSDFGError(
                "Ambiguous return values: an SDFG cannot have both a `__return` (single value) "
                "and `__return_<i>` (tuple) data descriptor.",
                sdfg,
                None,
            )
        elif "__return" in slots:
            tuple_return_args = {"__return"}
        elif tuple_return_args and tuple_return_args != {f"__return_{i}" for i in range(len(tuple_return_args))}:
            raise InvalidSDFGError("Tuple return values are not consecutively named", sdfg, None)
        for ret_name_to_check in tuple_return_args - returned_arguments.keys():
            ret_desc = sdfg._arrays[ret_name_to_check]
            if ret_desc.transient:
                raise InvalidSDFGError(f"The return value `{ret_name_to_check}` can not be a transient.", sdfg, None)
            if sdfg.parent is None:
                # These are some top level specific test
                if isinstance(ret_desc, dt.Scalar):
                    # This is an implementation level constraint and is thus a separate error.
                    #  In certain cases the frontend will promote it to a length 1 array.
                    raise InvalidSDFGError(
                        f"{ret_name_to_check} is a scalar and scalars can not be returned.", sdfg, None
                    )
                if not isinstance(ret_desc, dt.Array):
                    # This is a limitation of the Python <-> Binary interface, because Python needs to allocate
                    #  the return value and for that NumPy/CuPy is used.
                    raise InvalidSDFGError(
                        f"Only arrays can be returned from SDFG, but `{ret_name_to_check}` is a "
                        f"`{type(ret_desc).__name__}`",
                        sdfg,
                        None,
                    )

        # Validate data descriptors
        for name, desc in sdfg._arrays.items():
            if id(desc) in references:
                raise InvalidSDFGError(
                    f'Duplicate data descriptor object detected: "{name}". Please copy objects '
                    "rather than using multiple references to the same one",
                    sdfg,
                    None,
                )
            references.add(id(desc))

            # Check for UndefinedSymbol in transient data shape (needed for memory allocation)
            if desc.transient:
                # Check dimensions
                for i, dim in enumerate(desc.shape):
                    if symbolic.is_undefined(dim):
                        raise InvalidSDFGError(
                            f'Transient data container "{name}" contains undefined symbol in dimension {i}, '
                            f"which is required for memory allocation",
                            sdfg,
                            None,
                        )

                for i, stride in enumerate(desc.strides):
                    if symbolic.is_undefined(stride):
                        raise InvalidSDFGError(
                            f'Transient data container "{name}" contains undefined symbol in stride {i}, '
                            f"which is required for memory allocation",
                            sdfg,
                            None,
                        )

                if symbolic.is_undefined(desc.total_size):
                    raise InvalidSDFGError(
                        f'Transient data container "{name}" has undefined total size, '
                        f"which is required for memory allocation",
                        sdfg,
                        None,
                    )

                # Check any other undefined symbols in the data descriptor
                if any(symbolic.is_undefined(s) for s in desc.used_symbols(all_symbols=False)):
                    raise InvalidSDFGError(
                        f'Transient data container "{name}" has undefined symbols, '
                        f"which are required for memory allocation",
                        sdfg,
                        None,
                    )

            # Validate array names
            if name is not None and not dtypes.validate_name(name):
                raise InvalidSDFGError(f"Invalid array name {name}", sdfg, None)
            # Allocation lifetime checks
            if isinstance(desc, (dt.View, dt.Reference)) and desc.lifetime != dtypes.AllocationLifetime.Scope:
                raise InvalidSDFGError(
                    f'View or reference "{name}" has {desc.lifetime} allocation lifetime; views and references '
                    "only support Scope lifetime",
                    sdfg,
                    None,
                )
            if (
                desc.lifetime in (dtypes.AllocationLifetime.Persistent, dtypes.AllocationLifetime.External)
                and desc.storage == dtypes.StorageType.Register
            ):
                raise InvalidSDFGError(
                    f"Array {name} cannot be both persistent/external and use Register as "
                    "storage type. Please use a different storage location.",
                    sdfg,
                    None,
                )

        token_nodes: dict[str, nd.AccessNode] = {}
        for state in sdfg.states():
            for node in state.data_nodes():
                if not isinstance(sdfg.arrays.get(node.data), dt.NonMaterial):
                    continue
                if node.data in token_nodes:
                    raise InvalidSDFGNodeError(
                        f'Token "{node.data}" is reused; create a fresh token for every dependency pair',
                        state.parent_graph,
                        state.parent_graph.node_id(state),
                        state.node_id(node),
                    )
                token_nodes[node.data] = node

        # Check if SDFG is located within a GPU kernel
        context["in_gpu"] = is_devicelevel_gpu(sdfg, None, None)

        initialized_transients = {"__pystate"}
        initialized_transients.update(sdfg.constants_prop.keys())
        symbols = dict(sdfg.symbols)
        symbols.update(sdfg.arrays)
        symbols.update({k: v for k, (v, _) in sdfg.constants_prop.items()})

        if len(sdfg.nodes()) == 0:
            raise InvalidSDFGError("SDFGs are required to contain at least one state.", sdfg, None)

        validate_control_flow_region(sdfg, sdfg, initialized_transients, symbols, references, **context)

    except InvalidSDFGError as ex:
        # If the SDFG is invalid, save it
        fpath = os.path.join("_dacegraphs", "invalid.sdfgz")
        sdfg.save(fpath, exception=ex, compress=True)
        ex.path = fpath
        raise


def _accessible(sdfg: "dace.sdfg.SDFG", container: str, context: dict[str, bool]):
    """
    Helper function that returns False if a data container cannot be accessed in the current SDFG context.
    """
    storage = sdfg.arrays[container].storage
    if storage == dtypes.StorageType.GPU_Global or storage in dtypes.GPU_STORAGES:
        return context.get("in_gpu", False)

    return True


@functools.lru_cache(maxsize=16384)
def _is_negative_index(index, offset) -> bool:
    """
    Returns True if an offset index is provably negative. Since the symbolic comparison is costly and the same
    expressions reappear in many memlets, results are cached (the comparison only depends on the expressions, which
    are integers or hashable symbolic expressions).

    :param index: The (symbolic) index.
    :param offset: The (symbolic) offset of the data container dimension.
    :return: True if ``index + offset < 0`` is provably true.
    """
    return ((index + offset) < 0) == True


@functools.lru_cache(maxsize=16384)
def _is_out_of_bounds_index(index, offset, size) -> bool:
    """
    Returns True if an offset index is provably out of the upper bound of a data container dimension. Results are
    cached as in ``_is_negative_index``.

    :param index: The (symbolic) index.
    :param offset: The (symbolic) offset of the data container dimension.
    :param size: The (symbolic) size of the data container dimension.
    :return: True if ``index + offset >= size`` is provably true.
    """
    return ((index + offset) >= size) == True


def _is_scalar(edge: "gr.MultiConnectorEdge[Memlet]", memlet_path: list["gr.MultiConnectorEdge[Memlet]"]):
    """
    Helper function that determines if a memlet is going to dereference a scalar value.
    Returns False in any case the memlet _may not_ be dereferenced (but could be).
    """
    # If any of the connectors is a pointer, it takes precedence
    src_conn = memlet_path[0].src_conn
    if src_conn and src_conn in memlet_path[0].src.out_connectors:
        src_conntype = memlet_path[0].src.out_connectors[src_conn]
    else:
        src_conntype = None
    dst_conn = memlet_path[-1].dst_conn
    if dst_conn and dst_conn in memlet_path[-1].dst.in_connectors:
        dst_conntype = memlet_path[-1].dst.in_connectors[dst_conn]
    else:
        dst_conntype = None
    for conntype in (src_conntype, dst_conntype):
        if isinstance(conntype, dtypes.pointer):
            return False

    # A nested SDFG that binds the connector to an array is handed a pointer, whatever window the edge names
    from dace import data as dt
    from dace.sdfg import nodes as nd

    dst = memlet_path[-1].dst
    if isinstance(dst, nd.NestedSDFG) and isinstance(dst.sdfg.arrays.get(dst_conn), dt.Array):
        return False

    # If the memlet is dynamically accessed, it may also not be a scalar
    if edge.data.dynamic and (edge.data.volume == -1 or edge.data.volume == 0):
        return False

    # If the memlet has more than one element, it is definitely not a scalar
    if edge.data.num_elements() != 1:
        return False

    # Otherwise, we can assume this is a scalar
    return True


def state_has_reachable_cycle(state: "dace.sdfg.SDFGState") -> bool:
    """``state.has_cycles()`` without the networkx dispatch: a cycle reachable from the state's source nodes, or
    anywhere when it has none, found by one colored depth-first walk over the out-edge index."""
    out_edges = state._nodes
    sources = [node for node, (in_index, _) in out_edges.items() if not in_index]
    starts = sources or list(out_edges)
    on_path = 1
    finished = 2
    color: dict[Any, int] = {}
    for start in starts:
        if start in color:
            continue
        color[start] = on_path
        stack = [(start, iter(out_edges[start][1]))]
        while stack:
            node, successors = stack[-1]
            advanced = False
            for edge in successors:
                target = edge.dst
                state_of_target = color.get(target)
                if state_of_target == on_path:
                    return True
                if state_of_target is None:
                    color[target] = on_path
                    stack.append((target, iter(out_edges[target][1])))
                    advanced = True
                    break
            if not advanced:
                color[node] = finished
                stack.pop()
    return False


def _validate_memlet_tree_roots(state: "dace.sdfg.SDFGState", state_id: int):
    """
    Checks that every non-empty memlet tree is rooted at an AccessNode, and that no semantic code-to-code ordering
    uses an empty memlet.

    :param state: The state to check.
    :param state_id: The index of the state, for error reporting.
    """
    from dace.sdfg import nodes as nd

    for eid, e in enumerate(state.edges()):
        if e.data.is_empty():
            if (e.src_conn or e.dst_conn) and isinstance(e.src, nd.CodeNode) and isinstance(e.dst, nd.CodeNode):
                raise InvalidSDFGEdgeError(
                    f'The empty memlet from "{e.src}" to "{e.dst}" names a connector; route data through an AccessNode',
                    state.parent_graph,
                    state_id,
                    eid,
                )
            continue
        if isinstance(e.dst, nd.EntryNode) and not isinstance(e.src, nd.EntryNode):
            ends = (e.src,)
        elif isinstance(e.src, nd.ExitNode) and not isinstance(e.dst, nd.ExitNode):
            ends = (e.dst,)
        elif not isinstance(e.src, nd.EntryNode) and not isinstance(e.dst, nd.ExitNode):
            ends = (e.src, e.dst)
        else:
            continue
        if not any(isinstance(n, nd.AccessNode) for n in ends):
            raise InvalidSDFGEdgeError(
                f'The memlet tree of "{e.data.data}" from "{e.src}" to "{e.dst}" must be rooted at an AccessNode; '
                f"route the data through an AccessNode",
                state.parent_graph,
                state_id,
                eid,
            )


#: Why ``GPU_Events`` instrumentation anywhere but on a kernel is invalid.
GPU_EVENTS_KERNELS_ONLY = (
    "GPU_Events instrumentation times kernels only: set it on a GPU_Device map entry, never on an SDFG, a state or "
    "another node (code generation reorganizes those, so their events would time nothing)."
)


def gpu_events_off_kernel(node: Any) -> bool:
    """Whether ``node`` carries ``GPU_Events`` instrumentation without being a kernel (``GPU_Device`` map) entry."""
    from dace.sdfg import nodes as nd

    if isinstance(node, (nd.MapEntry, nd.MapExit)):
        return (
            node.map.instrument == dtypes.InstrumentationType.GPU_Events
            and node.map.schedule != dtypes.ScheduleType.GPU_Device
        )
    if isinstance(node, (nd.ConsumeEntry, nd.ConsumeExit)):
        return node.consume.instrument == dtypes.InstrumentationType.GPU_Events
    return getattr(node, "instrument", None) == dtypes.InstrumentationType.GPU_Events


def validate_token_memlets(
    sdfg: "dace.sdfg.SDFG",
    state: "dace.sdfg.SDFGState",
    state_id: int,
) -> None:
    """Validates the local write/read pair represented by each token.

    :param sdfg: SDFG that owns the token descriptors.
    :param state: Dataflow state to validate.
    :param state_id: Index of the state, for error reporting.
    :raises InvalidSDFGNodeError: If a token does not form a local producer/consumer pair.
    :raises InvalidSDFGEdgeError: If a token memlet has invalid indexing or semantics.
    """
    from dace import data as dt
    from dace.sdfg import nodes as nd

    token_names = {name: None for name, desc in sdfg.arrays.items() if isinstance(desc, dt.NonMaterial)}
    token_nodes = [node for node in state.nodes() if isinstance(node, nd.AccessNode) and node.data in token_names]
    # Scopes of the whole state: without its tokens, a code node a token alone feeds becomes a source and the scope
    # walk would start it at the top level, inside a map.
    scope = state.scope_dict() if token_nodes else {}
    for node in token_nodes:
        incoming = list(state.in_edges(node))
        outgoing = list(state.out_edges(node))
        if (
            len(incoming) != 1
            or len(outgoing) != 1
            or incoming[0].data.data != node.data
            or outgoing[0].data.data != node.data
        ):
            raise InvalidSDFGNodeError(
                f'Token "{node.data}" must have exactly one incoming write and one outgoing read',
                state.parent_graph,
                state_id,
                state.node_id(node),
            )
        write = incoming[0]
        read = outgoing[0]
        if not isinstance(write.src, nd.CodeNode) or not isinstance(read.dst, nd.CodeNode):
            raise InvalidSDFGNodeError(
                f'Token "{node.data}" must connect two code nodes',
                state.parent_graph,
                state_id,
                state.node_id(node),
            )
        # The token itself pulls an unconnected endpoint into its partner's scope: inside a map, each endpoint must
        # also reach that scope through an edge of its own.
        unanchored = [
            end
            for end in (write.src, read.dst)
            if scope[end] is not None
            and all(e.data.data in token_names for e in (*state.in_edges(end), *state.out_edges(end)))
        ]
        if unanchored or scope[write.src] != scope[read.dst]:
            raise InvalidSDFGNodeError(
                f'Token "{node.data}" cannot cross a scope boundary',
                state.parent_graph,
                state_id,
                state.node_id(node),
            )

    for eid, edge in enumerate(state.edges()):
        memlet = edge.data
        if memlet.data not in token_names:
            continue
        if memlet.subset is not None and (
            not isinstance(memlet.subset, sbs.Range) or memlet.subset.ndrange() != [(0, 0, 1)]
        ):
            raise InvalidSDFGEdgeError(
                f'Memlets on token "{memlet.data}" must access the whole token at [0]',
                state.parent_graph,
                state_id,
                eid,
            )
        if memlet.other_subset is not None:
            raise InvalidSDFGEdgeError(
                f'Token memlet on "{memlet.data}" cannot reindex',
                state.parent_graph,
                state_id,
                eid,
            )
        if memlet.wcr is not None:
            raise InvalidSDFGEdgeError(
                f'Token memlet on "{memlet.data}" cannot have write-conflict resolution',
                state.parent_graph,
                state_id,
                eid,
            )
        for node, connector in ((edge.src, edge.src_conn), (edge.dst, edge.dst_conn)):
            if (
                connector is not None
                and isinstance(node, nd.Tasklet)
                and symbolic.symbols_in_code(node.code.as_string, {connector})
            ):
                raise InvalidSDFGEdgeError(
                    f'Token connector "{connector}" is referenced in tasklet "{node.label}"',
                    state.parent_graph,
                    state_id,
                    eid,
                )


#: Resource budget for one loop-carried-transient SMT query, in z3 resource units (no wall-clock):
#: guard proofs ask a single inequality, far below dependence-query budgets, keeping validation bounded.
LOOP_CARRY_SMT_RLIMIT = 100_000


def loop_carry_free_names(expr):
    """Free-symbol names of an expression, or None when it cannot be inspected (refuse then)."""
    if isinstance(expr, (bool, int, float)):
        return set()
    free = getattr(expr, "free_symbols", None)
    if free is None:
        return None
    try:
        return {str(s) for s in free}
    except Exception:
        return None


def loop_carry_is_data_dependent(expr, sdfg):
    """Whether an expression reads array data (uninspectable expressions refuse as well)."""
    from dace import data as dt
    from dace import symbolic

    value = expr.expr if isinstance(expr, symbolic.SymExpr) else expr
    if isinstance(value, (bool, int, float)):
        return False
    names = loop_carry_free_names(value)
    if names is None:
        return True
    materialized = {n for n, desc in sdfg.arrays.items() if isinstance(desc, (dt.Array, dt.View))}
    if names & materialized:
        return True
    try:
        return bool(symbolic.arrays(value))
    except Exception:
        return True


def loop_carry_bool_impossible(pred, sdfg):
    """Whether a predicate is provably false: exact simplification first, then SMT (bounded)."""
    from dace import symbolic

    try:
        if symbolic.simplify(pred) == False:  # noqa: E712 - intentional symbolic falsity check
            return True
    except Exception:
        pass
    try:
        if symbolic.simplify(symbolic.evaluate(pred, sdfg.constants)) == False:  # noqa: E712
            return True
    except Exception:
        pass
    try:
        from dace.optionals import required
        from dace.transformation.passes.analysis import smt_dependence
        from dace.transformation.passes.analysis.smt_dependence import z3 as z3mod

        if not smt_dependence.has_z3():
            return False
        converted = smt_dependence._bool_to_z3(pred, {}, {})
        if converted is None or converted is True:
            return False
        solver = required(z3mod)
        return smt_dependence.prove_unsat(solver.BoolVal(True), solver.Not(converted), LOOP_CARRY_SMT_RLIMIT) is True
    except Exception:
        return False


def loop_carry_expr_equal(first, second):
    """Whether two symbolic expressions are exactly equal (symbolic, never string compare)."""
    from dace import symbolic

    try:
        return bool(symbolic.simplify(first - second) == 0)
    except Exception:
        return False


def loop_carry_proves_le(small, big, sdfg):
    """Whether ``small <= big`` is provable (equality fast path, falsity of the negation else)."""
    if loop_carry_expr_equal(small, big):
        return True
    try:
        return loop_carry_bool_impossible(small > big, sdfg)
    except Exception:
        return False


def loop_carry_proof_facts(sdfg, loop, cache):
    """Per-loop facts for the carried-transient exemption, computed once per validated loop.

    One walk over the loop subtree collects the writes of every descriptor, the symbols
    assigned on interstate edges inside the loop, its inner loop variables and the
    view/nested writes; per-candidate checks below only filter these maps, never re-walk
    the graph. The cache lives in the validation context and dies with it.
    """
    from dace import data as dt
    from dace.sdfg import nodes as nd
    from dace.sdfg.state import ConditionalBlock, LoopRegion
    from dace.transformation.passes.analysis import loop_analysis

    key = ("loop_carry", id(loop))
    facts = cache.get(key)
    if facts is not None:
        return facts
    try:
        start = loop_analysis.get_init_assignment(loop)
    except Exception:
        start = None
    facts = {
        "start": start,
        "writes": {},
        "using_states": {},
        "inside": set(),
        "edge_assigned": set(),
        "inner_vars": set(),
        "succ": {},
        "view_write": set(),
        "view_ambiguous": set(),
        "nested_write": set(),
        "dotted_roots": set(),
    }
    # Region walk: CFG adjacency (for dominance), edge assignments, inner loop variables.
    stack = [loop]
    seen_regions = set()
    while stack:
        region = stack.pop()
        if id(region) in seen_regions:
            continue
        seen_regions.add(id(region))
        try:
            region_edges = list(region.edges())
            region_nodes = list(region.nodes())
        except Exception:
            continue
        succ = {}
        for block in region_nodes:
            try:
                succ[block] = [edge.dst for edge in region.out_edges(block)]
            except Exception:
                succ[block] = []
        facts["succ"][id(region)] = succ
        for edge in region_edges:
            data = getattr(edge, "data", None)
            assigns = getattr(data, "assignments", None) if data is not None else None
            if assigns:
                try:
                    facts["edge_assigned"].update(assigns.keys())
                except Exception:
                    pass
        for block in region_nodes:
            if isinstance(block, LoopRegion):
                if block is not loop and getattr(block, "loop_variable", None):
                    facts["inner_vars"].add(str(block.loop_variable))
                stack.append(block)
            elif isinstance(block, ConditionalBlock):
                try:
                    branches = list(block.branches)
                except Exception:
                    continue
                for branch_cond, branch in branches:
                    if branch is not None:
                        stack.append(branch)
    # State walk: descriptor uses and writes (nested SDFGs recorded, never entered).
    try:
        states = list(loop.states())
    except Exception:
        states = []
    for state in states:
        facts["inside"].add(id(state))
        try:
            nodes = list(state.nodes())
        except Exception:
            continue
        for node in nodes:
            if isinstance(node, nd.NestedSDFG):
                try:
                    out_edges = [e for e in state.out_edges(node) if e.data is not None and not e.data.is_empty()]
                    in_edges = [e for e in state.in_edges(node) if e.data is not None and not e.data.is_empty()]
                except Exception:
                    out_edges, in_edges = [], []
                for edge in out_edges:
                    name = getattr(edge.data, "data", None)
                    if isinstance(name, str) and name:
                        facts["nested_write"].add(name)
                        facts["using_states"].setdefault(name, set()).add(id(state))
                for edge in in_edges:
                    name = getattr(edge.data, "data", None)
                    if isinstance(name, str) and name:
                        facts["using_states"].setdefault(name, set()).add(id(state))
                continue
            if not isinstance(node, nd.AccessNode):
                continue
            name = node.data
            if not isinstance(name, str) or not name:
                continue
            if "." in name:
                facts["dotted_roots"].add(name.split(".")[0])
            facts["using_states"].setdefault(name, set()).add(id(state))
            desc = sdfg.arrays.get(name)
            if not isinstance(desc, dt.Data):
                continue
            try:
                in_edges = [e for e in state.in_edges(node) if e.data is not None and not e.data.is_empty()]
            except Exception:
                in_edges = []
            if isinstance(desc, dt.View):
                bound = None
                try:
                    from dace.sdfg import utils as sdutil

                    edge = sdutil.get_view_edge(state, node)
                    if edge is not None:
                        other = edge.dst if edge.src is node else edge.src
                        if isinstance(other, nd.AccessNode) and isinstance(other.data, str):
                            bound = other.data
                except Exception:
                    bound = None
                if bound is None:
                    if in_edges:
                        facts["view_ambiguous"].add(name)
                elif in_edges:
                    facts["view_write"].add(bound)
                continue
            for edge in in_edges:
                data = edge.data
                try:
                    wcr = data.wcr is not None
                except Exception:
                    wcr = True
                sub = None
                try:
                    sub = data.subset if data.data == name else data.other_subset
                except Exception:
                    sub = None
                facts["writes"].setdefault(name, []).append({"state": state, "node": node, "subset": sub, "wcr": wcr})
    cache[key] = facts
    return facts


def loop_carry_executes_every_iteration(block, region, facts):
    """Whether every iteration of ``region`` passes through ``block`` (a direct child of it)."""
    succ = facts["succ"].get(id(region))
    if succ is None:
        try:
            succ = {b: [e.dst for e in region.out_edges(b)] for b in region.nodes()}
        except Exception:
            return False
        facts["succ"][id(region)] = succ
    try:
        start = region.start_block
    except Exception:
        return False
    if start is None or block is None:
        return False
    if block is start:
        return True
    if block not in succ:
        return False
    white, gray, black = 0, 1, 2
    color = {start: gray}
    stack = [(start, iter(succ.get(start, ())))]
    while stack:
        node, it = stack[-1]
        descended = False
        for nxt in it:
            if nxt is block:
                continue
            state = color.get(nxt, white)
            if state == gray:
                return False
            if state == white:
                color[nxt] = gray
                stack.append((nxt, iter(succ.get(nxt, ()))))
                descended = True
                break
        if not descended:
            if not succ.get(node, ()):
                return False
            color[node] = black
            stack.pop()
    return True


def loop_carry_nested_path(state, loop, forbid_conditional):
    """Nested LoopRegions strictly inside ``loop`` enclosing ``state``, outermost first.

    Returns None when mis-nested, or (with ``forbid_conditional``) when a ConditionalBlock
    intervenes (a conditional write is never accepted as the covering producer).
    """
    from dace.sdfg.state import ConditionalBlock, LoopRegion

    chain = []
    region = state.parent_graph
    seen = set()
    while region is not None and region is not loop:
        if id(region) in seen:
            return None
        seen.add(id(region))
        if isinstance(region, LoopRegion):
            chain.append(region)
        elif isinstance(region, ConditionalBlock) and forbid_conditional:
            return None
        region = getattr(region, "parent_graph", None)
    if region is not loop:
        return None
    chain.reverse()
    return chain


def loop_carry_guard_excludes_first_trip(sdfg, loop, state, start):
    """Whether a conditional branch guarding the read excludes the first iteration."""
    from dace import symbolic
    from dace.sdfg.state import ConditionalBlock

    loopvar = getattr(loop, "loop_variable", None)
    region = state.parent_graph
    seen = set()
    while region is not None and region is not loop and region is not sdfg:
        if id(region) in seen:
            return False
        seen.add(id(region))
        parent = getattr(region, "parent_graph", None)
        if isinstance(parent, ConditionalBlock):
            try:
                branches = list(parent.branches)
            except Exception:
                return False
            taken = None
            matched = False
            for idx, (cond, branch) in enumerate(branches):
                if branch is not region:
                    continue
                matched = True
                try:
                    if cond is None:
                        negs = [symbolic.pystr_to_symbolic(c.as_string) for c, branch_b in branches if c is not None]
                        if not negs:
                            break
                        taken = negs[0]
                        for expr in negs[1:]:
                            taken = taken & ~expr
                    else:
                        taken = symbolic.pystr_to_symbolic(cond.as_string)
                        for prev, prev_branch in branches[:idx]:
                            if prev is not None:
                                taken = taken & ~symbolic.pystr_to_symbolic(prev.as_string)
                except Exception:
                    taken = None
                break
            if not matched:
                return False
            if taken is not None and taken is not True:
                try:
                    names = {str(s) for s in taken.free_symbols} if hasattr(taken, "free_symbols") else set()
                except Exception:
                    names = set()
                try:
                    if loopvar and loopvar in names and start is not None:
                        var = next(s for s in taken.free_symbols if str(s) == loopvar)
                        trial = taken.subs(var, start)
                    else:
                        trial = taken
                except Exception:
                    trial = None
                if trial is not None and loop_carry_bool_impossible(trial, sdfg):
                    return True
        region = parent
    return False


def loop_carry_affine_interval(expr, var_ranges):
    """Interval (low, high) of an affine expression over nest-variable ranges, or None."""
    names = loop_carry_free_names(expr)
    if names is None or not names <= set(var_ranges):
        return None
    try:
        expanded = expr.expand() if hasattr(expr, "expand") else expr
    except Exception:
        return None
    low = 0
    high = 0
    remainder = expanded
    for var_name, bounds in var_ranges.items():
        var_lo, var_hi = bounds
        try:
            var = next(s for s in expanded.free_symbols if str(s) == var_name)
        except Exception:
            continue
        try:
            coeff = expanded.coeff(var)
        except Exception:
            return None
        if coeff is None:
            continue
        try:
            if not getattr(coeff, "is_number", False):
                return None
            if int(coeff) != coeff:
                return None
            coeff = int(coeff)
        except Exception:
            return None
        if coeff == 0:
            continue
        remainder = remainder - coeff * var
        if coeff > 0:
            low = low + coeff * var_lo
            high = high + coeff * var_hi
        else:
            low = low + coeff * var_hi
            high = high + coeff * var_lo
    rest_names = loop_carry_free_names(remainder)
    if rest_names is None or (rest_names & set(var_ranges)):
        return None
    return (remainder + low, remainder + high)


def loop_carry_nest_bounds(chain, used_vars, outer_vary, inner_vars, sdfg):
    """Bounds ``{var: (start, end)}`` of a nested-loop chain, or None when not provable."""
    from dace import symbolic
    from dace.transformation.passes.analysis import loop_analysis

    result = {}
    forbidden = set(outer_vary) | set(inner_vars)
    for nested in chain:
        var = getattr(nested, "loop_variable", None)
        if not var or var in result:
            return None
        try:
            start = loop_analysis.get_init_assignment(nested)
            end = loop_analysis.get_loop_end(nested)
            stride = loop_analysis.get_loop_stride(nested)
        except Exception:
            return None
        if start is None or end is None or stride is None:
            return None
        if str(var) in used_vars:
            try:
                if symbolic.simplify(stride) != 1:
                    return None
            except Exception:
                return None
        for bound in (start, end):
            names = loop_carry_free_names(bound)
            if names is None or (names & forbidden):
                return None
            if loop_carry_is_data_dependent(bound, sdfg):
                return None
        result[str(var)] = (start, end)
    return result


def loop_carry_sweep_covers(sdfg, loop, facts, outer_vary, prod_chain, cons_chain, write_subset, read_subsets):
    """Whether the producer sweep covers every consumer read (interval proof per dimension)."""
    from dace import subsets as sbs
    from dace.transformation.passes.analysis import loop_analysis

    if not isinstance(write_subset, sbs.Range):
        return False
    loopvar = getattr(loop, "loop_variable", None)
    for chain in (prod_chain, cons_chain):
        for nested in chain:
            if getattr(nested, "loop_variable", None) == loopvar:
                return False
    write_names = loop_carry_free_names(write_subset)
    if write_names is None:
        return False
    prod_vars = {str(n.loop_variable) for n in prod_chain if getattr(n, "loop_variable", None)}
    cons_vars = {str(n.loop_variable) for n in cons_chain if getattr(n, "loop_variable", None)}
    if not write_names <= prod_vars:
        return False
    prod_bounds = loop_carry_nest_bounds(prod_chain, write_names, outer_vary, facts["inner_vars"], sdfg)
    if prod_bounds is None:
        return False
    # A producer sweep that may run zero times defines nothing, unless the consumer nest
    # has identical bounds (then the read never executes exactly when the write never does;
    # bounds are iteration-independent here, so emptiness is the same every outer trip).
    if write_names:
        prod_at_least_one = True
        for nested in prod_chain:
            if str(nested.loop_variable) in write_names:
                try:
                    if not loop_analysis.loop_provably_at_least_one_iteration(nested):
                        prod_at_least_one = False
                except Exception:
                    prod_at_least_one = False
        if not prod_at_least_one:
            cons_bounds_early = loop_carry_nest_bounds(cons_chain, set(), outer_vary, facts["inner_vars"], sdfg)
            if cons_bounds_early is None or set(cons_bounds_early) != set(prod_bounds):
                return False
            for var_name, bounds in prod_bounds.items():
                other = cons_bounds_early[var_name]
                if not (loop_carry_expr_equal(bounds[0], other[0]) and loop_carry_expr_equal(bounds[1], other[1])):
                    return False
    write_ranges = list(write_subset.ranges)
    for read_subset in read_subsets:
        if not isinstance(read_subset, sbs.Range):
            return False
        read_names = loop_carry_free_names(read_subset)
        if read_names is None or not read_names <= cons_vars:
            return False
        cons_bounds = loop_carry_nest_bounds(cons_chain, read_names, outer_vary, facts["inner_vars"], sdfg)
        if cons_bounds is None:
            return False
        read_ranges = list(read_subset.ranges)
        if len(read_ranges) != len(write_ranges):
            return False
        for dim in range(len(write_ranges)):
            w_lo, w_hi, w_step = write_ranges[dim]
            r_lo, r_hi, r_step = read_ranges[dim]
            try:
                from dace import symbolic

                if symbolic.simplify(w_step) != 1 or symbolic.simplify(r_step) != 1:
                    return False
            except Exception:
                return False
            w_lo_interval = loop_carry_affine_interval(w_lo, prod_bounds)
            w_hi_interval = loop_carry_affine_interval(w_hi, prod_bounds)
            r_lo_interval = loop_carry_affine_interval(r_lo, cons_bounds)
            r_hi_interval = loop_carry_affine_interval(r_hi, cons_bounds)
            if None in (w_lo_interval, w_hi_interval, r_lo_interval, r_hi_interval):
                return False
            if not loop_carry_proves_le(w_lo_interval[0], r_lo_interval[0], sdfg):
                return False
            if not loop_carry_proves_le(r_hi_interval[1], w_hi_interval[1], sdfg):
                return False
    return True


def loop_carry_producer_executes(sdfg, loop, write_state, facts):
    """Whether the producer write executes on every iteration of ``loop`` and enclosing nests."""
    chain = loop_carry_nested_path(write_state, loop, forbid_conditional=True)
    if chain is None:
        return False
    block = write_state
    for region in list(reversed(chain)) + [loop]:
        if not loop_carry_executes_every_iteration(block, region, facts):
            return False
        block = region
    return True


def loop_carry_persists(sdfg, desc, name, facts):
    """Whether the container survives loop iterations (SDFG-allocated or multistate-hoisted)."""
    if desc.lifetime in (
        dtypes.AllocationLifetime.SDFG,
        dtypes.AllocationLifetime.Persistent,
        dtypes.AllocationLifetime.External,
    ):
        return True
    return len(facts["using_states"].get(name, set())) >= 2


def loop_carry_has_external_use(sdfg, name, facts):
    """Whether ``name`` is used by any state outside the loop (stale external use refuses)."""
    from dace.sdfg import nodes as nd

    try:
        states = list(sdfg.states())
    except Exception:
        return True
    for state in states:
        if id(state) in facts["inside"]:
            continue
        try:
            nodes = list(state.nodes())
        except Exception:
            continue
        for node in nodes:
            try:
                if isinstance(node, nd.AccessNode) and node.data.split(".")[0] == name:
                    return True
                if isinstance(node, nd.NestedSDFG):
                    for edge in list(state.in_edges(node)) + list(state.out_edges(node)):
                        if edge.data is not None and getattr(edge.data, "data", None):
                            if str(edge.data.data).split(".")[0] == name:
                                return True
            except Exception:
                continue
    return False


def loop_carry_has_parent_name(sdfg, name):
    """Whether any enclosing SDFG already declares ``name`` (same-name shadowing refuses)."""
    try:
        parent = sdfg.parent_sdfg
    except Exception:
        return False
    while parent is not None:
        try:
            if name in parent.arrays:
                return True
            parent = parent.parent_sdfg
        except Exception:
            return False
    return False


def loop_carry_shape_is_static(sdfg, desc, forbidden):
    """Whether the descriptor shape is independent of carried-varying symbols and data."""
    try:
        for dim in desc.shape:
            names = loop_carry_free_names(dim)
            if names is None or (names & set(forbidden)):
                return False
            if loop_carry_is_data_dependent(dim, sdfg):
                return False
    except Exception:
        return False
    return True


def loop_carry_proves_read(sdfg, loop, state, node, desc, cache):
    """Whether one loop explains a carried read: guarded first trip, single covering write."""
    from dace import subsets as sbs

    facts = loop_carry_proof_facts(sdfg, loop, cache)
    loopvar = getattr(loop, "loop_variable", None)
    start = facts["start"]
    if start is None or not loopvar:
        return False
    name = node.data
    outer_assigned = set(facts["edge_assigned"]) - set(facts["inner_vars"]) - {str(loopvar)}
    outer_vary = outer_assigned | {str(loopvar)}
    start_names = loop_carry_free_names(start)
    if start_names is None or (start_names & (outer_vary | set(facts["inner_vars"]))):
        return False
    if loop_carry_is_data_dependent(start, sdfg):
        return False
    if name in facts["dotted_roots"]:
        return False
    if name in facts["view_write"] or name in facts["view_ambiguous"] or name in facts["nested_write"]:
        return False
    if not loop_carry_shape_is_static(sdfg, desc, outer_vary | set(facts["inner_vars"])):
        return False
    if not loop_carry_persists(sdfg, desc, name, facts):
        return False
    writes = facts["writes"].get(name, [])
    if any(w["wcr"] for w in writes):
        return False
    plain_writes = [w for w in writes if not w["wcr"]]
    if len(plain_writes) != 1:
        return False
    write = plain_writes[0]
    if write["subset"] is None or not isinstance(write["subset"], sbs.Range):
        return False
    if not loop_carry_guard_excludes_first_trip(sdfg, loop, state, start):
        return False
    if not loop_carry_producer_executes(sdfg, loop, write["state"], facts):
        return False
    try:
        read_subsets = []
        for edge in state.out_edges(node):
            data = edge.data
            if data is None or data.is_empty():
                continue
            sub = data.subset if getattr(data, "data", None) == name else data.other_subset
            if sub is None:
                return False
            read_subsets.append(sub)
    except Exception:
        return False
    if not read_subsets:
        return False
    prod_chain = loop_carry_nested_path(write["state"], loop, forbid_conditional=True)
    cons_chain = loop_carry_nested_path(state, loop, forbid_conditional=False)
    if prod_chain is None or cons_chain is None:
        return False
    if not loop_carry_sweep_covers(
        sdfg, loop, facts, outer_vary, prod_chain, cons_chain, write["subset"], read_subsets
    ):
        return False
    if loop_carry_has_external_use(sdfg, name, facts):
        return False
    return True


def loop_carried_transient_is_defined(sdfg, state, node, context):
    """Whether a read flagged as uninitialized is defined by a loop-carried covering write.

    Proves, for some enclosing loop: the read is unreachable on the first iteration
    (guarded branch), a single unconditional covering write dominates every iteration
    (backedge), the producer sweep covers the read, and no aliasing, view, reference,
    WCR or alternate write interferes. Anything unprovable keeps the warning.
    """
    try:
        from dace import data as dt
        from dace.sdfg.state import LoopRegion

        name = node.data
        desc = sdfg.arrays.get(name)
        if desc is None or isinstance(desc, (dt.View, dt.Reference)) or not isinstance(desc, dt.Array):
            return False
        if loop_carry_has_parent_name(sdfg, name):
            return False
        loops = []
        region = state.parent_graph
        seen = set()
        while region is not None and region is not sdfg:
            if id(region) in seen:
                break
            seen.add(id(region))
            if isinstance(region, LoopRegion):
                loops.append(region)
            region = getattr(region, "parent_graph", None)
        if not loops:
            return False
        cache = context.setdefault("_loop_carry_facts", {}) if isinstance(context, dict) else {}
        for loop in loops:
            if loop_carry_proves_read(sdfg, loop, state, node, desc, cache):
                return True
        return False
    except Exception:
        return False


def validate_state(
    state: "dace.sdfg.SDFGState",
    state_id: int = None,
    sdfg: "dace.sdfg.SDFG" = None,
    symbols: dict[str, dtypes.typeclass] = None,
    initialized_transients: set[str] = None,
    references: set[int] = None,
    **context: bool,
):
    """Verifies the correctness of an SDFG state by applying multiple
    tests. Raises an InvalidSDFGError with the erroneous node on
    failure.
    """
    # Avoid import loops
    from dace import data as dt
    from dace import subsets as sbs
    from dace.config import Config
    from dace.sdfg import nodes as nd
    from dace.sdfg import utils as sdutil
    from dace.sdfg.scope import is_devicelevel_gpu, scope_contains_scope

    sdfg = sdfg or state.parent
    state_id = state_id if state_id is not None else state.parent_graph.node_id(state)
    symbols = symbols or {}
    initialized_transients = initialized_transients if initialized_transients is not None else {"__pystate"}
    references = references or set()

    # Obtain whether we are already in an accelerator context. ``is_in_scope`` ignores the state
    # when the node is None, so the value validate_sdfg threaded down is the same one.
    if "in_gpu" not in context:
        context["in_gpu"] = is_devicelevel_gpu(sdfg, state, None)

    # Hoisted out of the per-edge loop below: the config cannot change mid-validation
    validate_undefs = Config.get_bool("experimental", "validate_undefs")

    # Reference check
    if id(state) in references:
        raise InvalidSDFGError(
            f'Duplicate SDFG state detected: "{state.label}". Please copy objects '
            "rather than using multiple references to the same one",
            state.parent_graph,
            state_id,
        )
    references.add(id(state))

    if not dtypes.validate_name(state._label):
        raise InvalidSDFGError("Invalid state name", state.parent_graph, state_id)

    if state.sdfg != sdfg:
        raise InvalidSDFGError("State does not point to the correct parent", state.parent_graph, state_id)

    if state.instrument == dtypes.InstrumentationType.GPU_Events:
        raise InvalidSDFGError(GPU_EVENTS_KERNELS_ONLY, state.parent_graph, state_id)

    # Unreachable
    ########################################
    if (
        state.parent_graph is sdfg
        and sdfg.number_of_nodes() > 1
        and sdfg.in_degree(state) == 0
        and sdfg.out_degree(state) == 0
    ):
        raise InvalidSDFGError("Unreachable state", state.parent_graph, state_id)

    if state_has_reachable_cycle(state):
        raise InvalidSDFGError("State should be acyclic but contains cycles", state.parent_graph, state_id)

    scope = state.scope_dict()

    for nid, node in enumerate(state.nodes()):
        # Reference check
        if id(node) in references:
            raise InvalidSDFGNodeError(
                f'Duplicate node detected: "{node}". Please copy objects '
                "rather than using multiple references to the same one",
                state.parent_graph,
                state_id,
                nid,
            )
        references.add(id(node))

        if gpu_events_off_kernel(node):
            raise InvalidSDFGNodeError(GPU_EVENTS_KERNELS_ONLY, state.parent_graph, state_id, nid)

        # Node validation
        try:
            if isinstance(node, nd.NestedSDFG):
                node.validate(sdfg, state, references, **context)
            else:
                node.validate(sdfg, state)
        except InvalidSDFGError:
            raise
        except Exception as ex:
            raise InvalidSDFGNodeError(f"Node validation failed: {ex}", state.parent_graph, state_id, nid) from ex

        # Isolated nodes
        ########################################
        if state.in_degree(node) + state.out_degree(node) == 0:
            # One corner case: OK if this is a code node
            if isinstance(node, nd.CodeNode):
                pass
            else:
                raise InvalidSDFGNodeError("Isolated node", state.parent_graph, state_id, nid)

        # Scope tests
        ########################################
        if isinstance(node, nd.EntryNode):
            try:
                exit_node = state.exit_node(node)
            except StopIteration:
                raise InvalidSDFGNodeError(
                    "Entry node does not have matching exit node",
                    state.parent_graph,
                    state_id,
                    nid,
                )

            # A scope's entry and exit are two views of one Map/Consume object, and code that pairs them relies on
            # that identity (CPU codegen keys the map's brace on it). Nodes cloned against separate deepcopy memos
            # each get their own object, which otherwise first surfaces as unbalanced C++.
            if isinstance(node, nd.MapEntry):
                shared_scope = node.map is exit_node.map
            elif isinstance(node, nd.ConsumeEntry):
                shared_scope = node.consume is exit_node.consume
            else:
                shared_scope = True
            if not shared_scope:
                raise InvalidSDFGNodeError(
                    "Entry and exit nodes do not share the same scope object (copied separately?)",
                    state.parent_graph,
                    state_id,
                    nid,
                )

        if isinstance(node, (nd.EntryNode, nd.ExitNode)):
            for iconn in node.in_connectors:
                if iconn is not None and iconn.startswith("IN_") and ("OUT_" + iconn[3:]) not in node.out_connectors:
                    raise InvalidSDFGNodeError(
                        f"No match for input connector {iconn} in output connectors",
                        state.parent_graph,
                        state_id,
                        nid,
                    )
            for oconn in node.out_connectors:
                if oconn is not None and oconn.startswith("OUT_") and ("IN_" + oconn[4:]) not in node.in_connectors:
                    raise InvalidSDFGNodeError(
                        f"No match for output connector {oconn} in input connectors",
                        state.parent_graph,
                        state_id,
                        nid,
                    )

        # Node-specific tests
        ########################################
        if isinstance(node, nd.AccessNode):
            if node.data not in sdfg.arrays:
                raise InvalidSDFGNodeError(
                    "Access node must point to a valid array name in the SDFG",
                    state.parent_graph,
                    state_id,
                    nid,
                )
            arr = sdfg.arrays[node.data]

            # Verify View references
            if isinstance(arr, dt.View):
                if sdutil.get_view_edge(state, node) is None:
                    raise InvalidSDFGNodeError(
                        "Ambiguous or invalid edge to/from a View access node", state.parent_graph, state_id, nid
                    )

            # Find uninitialized transients
            if node.data not in initialized_transients:
                if isinstance(arr, dt.Reference):  # References are considered more conservatively
                    if any(e.dst_conn == "set" for e in state.in_edges(node)):
                        initialized_transients.add(node.data)
                    else:
                        raise InvalidSDFGNodeError(
                            "Reference data descriptor was used before it was set. Set "
                            'it with an incoming memlet to the "set" connector',
                            state.parent_graph,
                            state_id,
                            nid,
                        )
                elif (
                    arr.transient
                    and state.in_degree(node) == 0
                    and state.out_degree(node) > 0
                    # Skips streams, tokens and the GPU stream handles codegen creates: they need no initialization
                    and not isinstance(arr, (dt.Stream, dt.NonMaterial))
                    and arr.dtype != dtypes.gpuStream_t
                ):
                    if node.setzero == False and not loop_carried_transient_is_defined(sdfg, state, node, context):
                        warnings.warn(f'WARNING: Use of uninitialized transient "{node.data}" in state "{state.label}"')

                # Register initialized transients
                if arr.transient and state.in_degree(node) > 0:
                    initialized_transients.add(node.data)

            nsdfg_node = sdfg.parent_nsdfg_node
            if nsdfg_node is not None:
                # Find unassociated non-transients access nodes
                node_data = node.data.split(".")[0]
                if (
                    not arr.transient
                    and node_data not in nsdfg_node.in_connectors
                    and node_data not in nsdfg_node.out_connectors
                ):
                    raise InvalidSDFGNodeError(
                        f'Data descriptor "{node_data}" is not transient and used in a nested SDFG, '
                        "but does not have a matching connector on the outer SDFG node.",
                        state.parent_graph,
                        state_id,
                        nid,
                    )

                # Find writes to input-only arrays
                only_empty_inputs = all(e.data.is_empty() for e in state.in_edges(node))
                if (not arr.transient) and (not only_empty_inputs):
                    if node_data not in nsdfg_node.out_connectors:
                        raise InvalidSDFGNodeError(
                            f"Data descriptor {node.data} is "
                            "written to, but only given to nested SDFG as an "
                            "input connector",
                            state.parent_graph,
                            state_id,
                            nid,
                        )

        if isinstance(node, nd.ConsumeEntry) and "IN_stream" not in node.in_connectors:
            raise InvalidSDFGNodeError(
                "Consume entry node must have an input stream", state.parent_graph, state_id, nid
            )
        if isinstance(node, nd.ConsumeEntry) and "OUT_stream" not in node.out_connectors:
            raise InvalidSDFGNodeError(
                "Consume entry node must have an internal stream",
                state.parent_graph,
                state_id,
                nid,
            )

        # Connector tests
        ########################################
        # Tasklet connector tests
        if not isinstance(node, (nd.NestedSDFG, nd.LibraryNode)):
            # Check for duplicate connector names (unless it's a nested SDFG)
            if len(node.in_connectors.keys() & node.out_connectors.keys()) > 0:
                dups = node.in_connectors.keys() & node.out_connectors.keys()
                raise InvalidSDFGNodeError("Duplicate connectors: " + str(dups), state.parent_graph, state_id, nid)

            for conn in node.in_connectors.keys() | node.out_connectors.keys():
                # Only names with a dot can refer to nested data (``arrays.keys()`` enumerates all of it)
                if (
                    conn in sdfg.constants_prop
                    or conn in sdfg.symbols
                    or (conn in sdfg.arrays.keys() if "." in conn else conn in sdfg.arrays)
                ):
                    if not isinstance(node, nd.EntryNode):  # Special case for dynamic map inputs
                        raise InvalidSDFGNodeError(
                            f"Connector name '{conn}' is already used as a symbol, constant, or array name",
                            state.parent_graph,
                            state_id,
                            nid,
                        )

        # Check for dangling connectors (incoming)
        for conn in node.in_connectors:
            incoming_edges = 0
            for e in state.in_edges(node):
                # Connector found
                if e.dst_conn == conn:
                    incoming_edges += 1

            if incoming_edges == 0:
                raise InvalidSDFGNodeError(f"Dangling in-connector {conn}", state.parent_graph, state_id, nid)
            # Connectors may have only one incoming edge
            # Due to input connectors of scope exit, this is only correct
            # in some cases:
            if incoming_edges > 1 and not isinstance(node, nd.ExitNode):
                raise InvalidSDFGNodeError(
                    "Connector '%s' cannot have more than one incoming edge, found %d" % (conn, incoming_edges),
                    state.parent_graph,
                    state_id,
                    nid,
                )

        # Check for dangling connectors (outgoing)
        for conn in node.out_connectors:
            outgoing_edges = 0
            for e in state.out_edges(node):
                # Connector found
                if e.src_conn == conn:
                    outgoing_edges += 1

            if outgoing_edges == 0:
                raise InvalidSDFGNodeError(f"Dangling out-connector {conn}", state.parent_graph, state_id, nid)

            # In case of scope exit or code node, only one outgoing edge per
            # connector is allowed.
            if outgoing_edges > 1 and isinstance(node, (nd.ExitNode, nd.CodeNode)):
                raise InvalidSDFGNodeError(
                    "Connector '%s' cannot have more than one outgoing edge, found %d" % (conn, outgoing_edges),
                    state.parent_graph,
                    state_id,
                    nid,
                )

        # Check for edges to nonexistent connectors
        for e in state.in_edges(node):
            if e.dst_conn is not None and e.dst_conn not in node.in_connectors:
                raise InvalidSDFGNodeError(
                    ("Memlet %s leading to " + "nonexistent connector %s") % (str(e.data), e.dst_conn),
                    state.parent_graph,
                    state_id,
                    nid,
                )
        for e in state.out_edges(node):
            if e.src_conn is not None and e.src_conn not in node.out_connectors:
                raise InvalidSDFGNodeError(
                    ("Memlet %s coming from " + "nonexistent connector %s") % (str(e.data), e.src_conn),
                    state.parent_graph,
                    state_id,
                    nid,
                )
        ########################################

    _validate_memlet_tree_roots(state, state_id)
    validate_token_memlets(sdfg, state, state_id)

    for eid, e in enumerate(state.edges()):
        # Reference check
        if id(e) in references:
            raise InvalidSDFGEdgeError(
                f'Duplicate memlet detected: "{e}". Please copy objects '
                "rather than using multiple references to the same one",
                state.parent_graph,
                state_id,
                eid,
            )
        references.add(id(e))
        if e.data.is_empty():
            pass
        elif id(e.data) in references:
            raise InvalidSDFGEdgeError(
                f'Duplicate memlet detected: "{e.data}". Please copy objects '
                "rather than using multiple references to the same one",
                state.parent_graph,
                state_id,
                eid,
            )
        references.add(id(e.data))

        for subset in (e.data.subset, e.data.other_subset):
            if subset is None:
                continue
            if id(subset) in references:
                raise InvalidSDFGEdgeError(
                    f'Duplicate subset detected in memlet "{e.data}". Please copy objects '
                    "rather than using multiple references to the same one",
                    state.parent_graph,
                    state_id,
                    eid,
                )
            references.add(id(subset))

        # Edge validation
        try:
            e.data.validate(sdfg, state)
        except InvalidSDFGError:
            raise
        except Exception as ex:
            raise InvalidSDFGEdgeError("Edge validation failed: " + str(ex), state.parent_graph, state_id, eid)

        # If the edge is a connection between two AccessNodes check if the subset has negative size.
        # NOTE: We _should_ do this check in `Memlet.validate()` however, this is not possible,
        #  because the connection between am AccessNode and a MapEntry, with a negative size, is
        #  legal because, the Map will not run in that case. However, this constellation can not
        #  be tested for in the Memlet's validation function, so we have to do it here.
        # NOTE: Zero size is explicitly allowed because it is essentially `memcpy(dst, src, 0)`
        #  which is save.
        # TODO: The AN to AN connection is the most obvious one, but it should be extended.
        if isinstance(e.src, nd.AccessNode) and isinstance(e.dst, nd.AccessNode):
            e_memlet: dace.Memlet = e.data
            if e_memlet.subset is not None:
                if any((ss < 0) == True for ss in e_memlet.subset.size()):
                    raise InvalidSDFGEdgeError(
                        f"`subset` of an AccessNode to AccessNode Memlet contains a negative size; the size was {e_memlet.subset.size()}",
                        state.parent_graph,
                        state_id,
                        eid,
                    )
            if e_memlet.other_subset is not None:
                if any((ss < 0) == True for ss in e_memlet.other_subset.size()):
                    raise InvalidSDFGEdgeError(
                        f"`other_subset` of an AccessNode to AccessNode Memlet contains a negative size; the size was {e_memlet.other_subset.size()}",
                        state.parent_graph,
                        state_id,
                        eid,
                    )

        # For every memlet, obtain its full path in the DFG
        path = state.memlet_path(e)
        src_node = path[0].src
        dst_node = path[-1].dst

        # Set up memlet-specific SDFG context
        memlet_context = copy.copy(context)
        for pe in path:
            for pn in (pe.src, pe.dst):
                if isinstance(pn, (nd.EntryNode, nd.ExitNode)):
                    if pn.schedule in dtypes.GPU_SCHEDULES:
                        memlet_context["in_gpu"] = True
                        break
                    if pn.schedule == dtypes.ScheduleType.Default:
                        # Default schedule memlet accessibility validation is deferred
                        # to after schedule/storage inference
                        memlet_context["in_default"] = True
                        break

        # Check if memlet data matches src or dst nodes
        name = e.data.data
        if isinstance(src_node, nd.AccessNode) and isinstance(sdfg.arrays[src_node.data], dt.Structure):
            name = None
        if isinstance(dst_node, nd.AccessNode) and isinstance(sdfg.arrays[dst_node.data], dt.Structure):
            name = None
        if (
            name is not None
            and (isinstance(src_node, nd.AccessNode) or isinstance(dst_node, nd.AccessNode))
            and (not isinstance(src_node, nd.AccessNode) or (name != src_node.data and name != e.src_conn))
            and (not isinstance(dst_node, nd.AccessNode) or (name != dst_node.data and name != e.dst_conn))
        ):
            raise InvalidSDFGEdgeError(
                "Memlet data does not match source or destination data nodes",
                state.parent_graph,
                state_id,
                eid,
            )

        # Check accessibility of scalar memlet data in tasklets and dynamic map ranges
        if (
            not e.data.is_empty()
            and _is_scalar(e, path)
            and (isinstance(e.src, nd.Tasklet) or isinstance(e.dst, nd.Tasklet) or isinstance(e.dst, nd.MapEntry))
        ):
            if not memlet_context.get("in_default", False) and not _accessible(sdfg, e.data.data, memlet_context):
                # Rerun slightly more expensive but foolproof test
                memlet_context["in_gpu"] = is_devicelevel_gpu(sdfg, state, e.dst)
                if not _accessible(sdfg, e.data.data, memlet_context):
                    raise InvalidSDFGEdgeError(
                        f'Data container "{e.data.data}" is stored as {sdfg.arrays[e.data.data].storage} '
                        "but accessed on host",
                        state.parent_graph,
                        state_id,
                        eid,
                    )

        # Ensure empty memlets are properly connected to tasklets:
        # Empty memlets may only connect two adjacent tasklets
        if e.data.is_empty():
            if len(path) == 1 and isinstance(src_node, nd.Tasklet) and isinstance(dst_node, nd.Tasklet):
                pass
            elif isinstance(dst_node, nd.Tasklet) and path[-1].dst_conn:
                raise InvalidSDFGEdgeError(
                    f'Empty memlet connected to tasklet input connector "{path[-1].dst_conn}". This '
                    "is only allowed when connecting two adjacent tasklets.",
                    state.parent_graph,
                    state_id,
                    eid,
                )
            elif isinstance(src_node, nd.Tasklet) and path[0].src_conn:
                raise InvalidSDFGEdgeError(
                    f'Empty memlet connected to tasklet output connector "{path[0].src_conn}". This '
                    "is only allowed when connecting two adjacent tasklets.",
                    state.parent_graph,
                    state_id,
                    eid,
                )

        # Check memlet subset validity with respect to source/destination nodes
        if e.data.data is not None and e.data.allow_oob == False:
            subset_node = dst_node if isinstance(dst_node, nd.AccessNode) and e.data.data == dst_node.data else src_node
            other_subset_node = (
                dst_node if isinstance(dst_node, nd.AccessNode) and e.data.data != dst_node.data else src_node
            )

            if isinstance(subset_node, nd.AccessNode):
                arr = sdfg.arrays[e.data.data]
                # Dimensionality
                if e.data.subset.dims() != len(arr.shape):
                    raise InvalidSDFGEdgeError(
                        "Memlet subset does not match node dimension "
                        "(expected %d, got %d)" % (len(arr.shape), e.data.subset.dims()),
                        state.parent_graph,
                        state_id,
                        eid,
                    )

                # Bounds
                if any(itertools.starmap(_is_negative_index, zip(e.data.subset.min_element(), arr.offset))):
                    # In case of dynamic memlet, only output a warning
                    if e.data.dynamic:
                        warnings.warn(f"Potential negative out-of-bounds memlet subset: {e}")
                    else:
                        raise InvalidSDFGEdgeError(
                            "Memlet subset negative out-of-bounds", state.parent_graph, state_id, eid
                        )
                if any(
                    _is_out_of_bounds_index(maxel, off, s)
                    for maxel, s, off in zip(e.data.subset.max_element(), arr.shape, arr.offset)
                ):
                    if e.data.dynamic:
                        warnings.warn(f"Potential out-of-bounds memlet subset: {e}")
                    else:
                        raise InvalidSDFGEdgeError("Memlet subset out-of-bounds", state.parent_graph, state_id, eid)

            # Test other_subset as well
            if e.data.other_subset is not None and isinstance(other_subset_node, nd.AccessNode):
                arr = sdfg.arrays[other_subset_node.data]
                # Dimensionality
                if e.data.other_subset.dims() != len(arr.shape):
                    raise InvalidSDFGEdgeError(
                        "Memlet other_subset does not match node dimension "
                        "(expected %d, got %d)" % (len(arr.shape), e.data.other_subset.dims()),
                        state.parent_graph,
                        state_id,
                        eid,
                    )

                # Bounds
                if any(itertools.starmap(_is_negative_index, zip(e.data.other_subset.min_element(), arr.offset))):
                    if e.data.dynamic:
                        warnings.warn(f"Potential negative out-of-bounds memlet other_subset: {e}")
                    else:
                        raise InvalidSDFGEdgeError(
                            "Memlet other_subset negative out-of-bounds", state.parent_graph, state_id, eid
                        )
                if any(
                    _is_out_of_bounds_index(maxel, off, s)
                    for maxel, s, off in zip(e.data.other_subset.max_element(), arr.shape, arr.offset)
                ):
                    if e.data.dynamic:
                        warnings.warn(f"Potential out-of-bounds memlet other_subset: {e}")
                    else:
                        raise InvalidSDFGEdgeError(
                            "Memlet other_subset out-of-bounds", state.parent_graph, state_id, eid
                        )

            # Test subset and other_subset for undefined symbols
            if validate_undefs:
                # TODO: Traverse by scopes and accumulate data
                defined_symbols = state.symbols_defined_at(e.dst)
                undefs = e.data.subset.free_symbols - set(defined_symbols.keys())
                if len(undefs) > 0:
                    raise InvalidSDFGEdgeError(
                        f"Undefined symbols {undefs} found in memlet subset", state.parent_graph, state_id, eid
                    )
                if e.data.other_subset is not None:
                    undefs = e.data.other_subset.free_symbols - set(defined_symbols.keys())
                    if len(undefs) > 0:
                        raise InvalidSDFGEdgeError(
                            f"Undefined symbols {undefs} found in memlet other_subset",
                            state.parent_graph,
                            state_id,
                            eid,
                        )
        #######################################

        # Memlet path scope lifetime checks
        # If scope(src) == scope(dst): OK
        if scope[src_node] == scope[dst_node] or src_node == scope[dst_node]:
            pass
        # If scope(src) contains scope(dst), then src must be a data node,
        # unless the memlet is empty in order to connect to a scope
        elif scope_contains_scope(scope, src_node, dst_node):
            pass
        # If scope(dst) contains scope(src), then dst must be a data node,
        # unless the memlet is empty in order to connect to a scope
        elif scope_contains_scope(scope, dst_node, src_node):
            if not isinstance(dst_node, nd.AccessNode):
                # It is also possible that edge leads to a tasklet that has no incoming or outgoing memlet
                # since the check is to be performed for all edges leading to the dst_node, it is sufficient
                # to check for the memlets of outgoing edges
                if e.data.is_empty():
                    if isinstance(dst_node, nd.ExitNode):
                        pass
                    if isinstance(dst_node, nd.Tasklet) and all(oe.data.is_empty() for oe in state.out_edges(dst_node)):
                        pass
                else:
                    raise InvalidSDFGEdgeError(
                        f"Memlet creates an invalid path (sink node {dst_node} should be a data node)",
                        state.parent_graph,
                        state_id,
                        eid,
                    )
        # If scope(dst) is disjoint from scope(src), it's an illegal memlet
        else:
            raise InvalidSDFGEdgeError("Illegal memlet between disjoint scopes", state.parent_graph, state_id, eid)

        # Check dimensionality of memory access
        if isinstance(e.data.subset, sbs.Range):
            if e.data.subset.dims() != len(sdfg.arrays[e.data.data].shape):
                raise InvalidSDFGEdgeError(
                    "Memlet subset uses the wrong dimensions"
                    " (%dD for a %dD data node)" % (e.data.subset.dims(), len(sdfg.arrays[e.data.data].shape)),
                    state.parent_graph,
                    state_id,
                    eid,
                )

        # Verify that source and destination subsets contain the same
        # number of elements
        if (
            not e.data.allow_oob
            and e.data.other_subset is not None
            and not (
                (isinstance(src_node, nd.AccessNode) and isinstance(sdfg.arrays[src_node.data], dt.Stream))
                or (isinstance(dst_node, nd.AccessNode) and isinstance(sdfg.arrays[dst_node.data], dt.Stream))
            )
        ):
            if isinstance(src_node, nd.AccessNode):
                src_expr = e.data.src_subset.num_elements() * sdfg.arrays[src_node.data].veclen
            elif isinstance(src_node, nd.CodeNode) and e.src.out_connectors[e.src_conn] is not None:
                # Get data from connector
                src_expr = e.data.src_subset.num_elements() * e.src.out_connectors[e.src_conn].veclen
            else:
                src_expr = e.data.src_subset.num_elements()

            if isinstance(dst_node, nd.AccessNode):
                dst_expr = e.data.dst_subset.num_elements() * sdfg.arrays[dst_node.data].veclen
            elif isinstance(dst_node, nd.CodeNode) and e.dst.in_connectors[e.dst_conn] is not None:
                # Get data from connector
                dst_expr = e.data.dst_subset.num_elements() * e.dst.in_connectors[e.dst_conn].veclen
            else:
                dst_expr = e.data.dst_subset.num_elements()

            mismatch = symbolic.inequal_symbols(src_expr, dst_expr)
            if mismatch:
                # a symbolic step needs the facts of the scope: ceiling((S * n + 1) / S) is n + 1 only for S >= 1
                from dace.sdfg.state import SymbolResolver

                mismatch = symbolic.inequal_symbols(src_expr, dst_expr, SymbolResolver().facts_at(state))
            if mismatch:
                error = InvalidSDFGEdgeError(
                    "Dimensionality mismatch between src/dst subsets", state.parent_graph, state_id, eid
                )
                # NOTE: Make an exception for Views and reference sets
                from dace.sdfg import utils

                # A path may also start or end at a code node, which has no container to view
                if (
                    isinstance(src_node, nd.AccessNode)
                    and isinstance(sdfg.arrays[src_node.data], dt.View)
                    and utils.get_view_edge(state, src_node) is e
                ):
                    warnings.warn(error.message)
                    continue
                if (
                    isinstance(dst_node, nd.AccessNode)
                    and isinstance(sdfg.arrays[dst_node.data], dt.View)
                    and utils.get_view_edge(state, dst_node) is e
                ):
                    warnings.warn(error.message)
                    continue
                if e.dst_conn == "set":
                    continue
                raise error

    if Config.get_bool("experimental.check_race_conditions"):
        from dace.sdfg.state import SymbolResolver

        facts = SymbolResolver().facts_at(state)
        node_labels = []
        write_accesses = defaultdict(list)
        read_accesses = defaultdict(list)
        for node in state.data_nodes():
            node_labels.append(node.label)
            write_accesses[node.label].extend(
                [{"subset": e.data.dst_subset, "node": node, "wcr": e.data.wcr} for e in state.in_edges(node)]
            )
            read_accesses[node.label].extend(
                [{"subset": e.data.src_subset, "node": node} for e in state.out_edges(node)]
            )

        for node_label in node_labels:
            writes = write_accesses[node_label]
            reads = read_accesses[node_label]
            # Check write-write data races.
            for i in range(len(writes)):
                for j in range(i + 1, len(writes)):
                    same_or_unreachable_nodes = writes[i]["node"] == writes[j]["node"] or not nx.has_path(
                        state.nx, writes[i]["node"], writes[j]["node"]
                    )
                    no_wcr = writes[i]["wcr"] is None and writes[j]["wcr"] is None
                    if same_or_unreachable_nodes and no_wcr:
                        if subsets.intersects(writes[i]["subset"], writes[j]["subset"], facts) is symbolic.Truth.TRUE:
                            warnings.warn(f'Memlet range overlap while writing to "{node}" in state "{state.label}"')
            # Check read-write data races.
            for write in writes:
                for read in reads:
                    if (
                        not nx.has_path(state.nx, read["node"], write["node"])
                        and subsets.intersects(write["subset"], read["subset"], facts) is symbolic.Truth.TRUE
                    ):
                        warnings.warn(f'Memlet range overlap while writing to "{node}" in state "{state.label}"')

    ########################################


###########################################
# Exception classes


def validate_declared_symbols(sdfg: "dace.sdfg.SDFG", used: set[str]) -> None:
    """Raises if a symbol the SDFG uses is not declared. Ignores ``__dace`` names."""
    undeclared = sorted(name for name in used - sdfg.symbols.keys() if not name.startswith("__dace"))
    if undeclared:
        raise InvalidSDFGError(f"Free symbols {undeclared} are not declared as SDFG symbols", sdfg, None)


class InvalidSDFGError(Exception):
    """A class of exceptions thrown when SDFG validation fails."""

    def __init__(self, message: str, sdfg: "SDFG", state_id: int | None):
        self.message = message
        self.sdfg = sdfg
        self.state_id = state_id
        self.path = None

    def _getlineinfo(self, obj) -> str:
        """
        Tries to retrieve the source line information of an entity, if exists.

        :param obj: The entity to retrieve.
        :return: A string that contains the file and line of the issue, or an empty string if
                 cannot be evaluated.
        """
        if not hasattr(obj, "debuginfo"):
            return ""

        lineinfo: DebugInfo = obj.debuginfo
        if lineinfo is None or not lineinfo.filename:
            return ""

        if lineinfo.start_line >= 0:
            if lineinfo.start_column > 0:
                return f'File "{lineinfo.filename}", line {lineinfo.start_line}, column {lineinfo.start_column}'
            return f'File "{lineinfo.filename}", line {lineinfo.start_line}'

        return f'File "{lineinfo.filename}"'

    def to_json(self):
        return dict(message=self.message, cfg_id=self.sdfg.cfg_id, state_id=self.state_id)

    def __str__(self):
        if self.state_id is not None:
            # The id may name a control flow block that is not a state, such as a conditional
            # block, in which case only its label is available.
            block = self.sdfg.node(self.state_id)
            locinfo = self._getlineinfo(block)
            suffix = f" (at state {block.label})"
        else:
            suffix = ""
            if self.sdfg.number_of_nodes() >= 1:
                locinfo = self._getlineinfo(self.sdfg.node(0))
            else:
                locinfo = ""

        if locinfo:
            locinfo = "\nOriginating from source code at " + locinfo

        if self.path:
            locinfo += f"\nInvalid SDFG saved for inspection in {os.path.abspath(self.path)}"

        return f"{self.message}{suffix}{locinfo}"


class InvalidSDFGInterstateEdgeError(InvalidSDFGError):
    """Exceptions of invalid inter-state edges in an SDFG.

    ``sdfg`` is the control flow region that OWNS the edge -- the SDFG only for a top-level edge -- and
    ``edge_id`` its index among that region's edges, the same convention the state-level errors follow
    with ``state.parent_graph``. An index into a nested loop's edges looked up in the SDFG's named the
    wrong edge, or raised ``IndexError`` while the message was being formatted.
    """

    def __init__(self, message: str, sdfg: "ControlFlowRegion", edge_id: int):
        self.message = message
        self.sdfg = sdfg
        self.edge_id = edge_id
        self.path = None

    def to_json(self):
        return dict(message=self.message, cfg_id=self.sdfg.cfg_id, isedge_id=self.edge_id)

    def __str__(self):
        if self.edge_id is not None:
            e = self.sdfg.edges()[self.edge_id]
            edgestr = f" (at edge {str(e.src)} -> {str(e.dst)})"
            locinfo_src = self._getlineinfo(e.src)
            locinfo_dst = self._getlineinfo(e.dst)
        else:
            edgestr = ""
            locinfo_src = locinfo_dst = ""

        if locinfo_src or locinfo_dst:
            if locinfo_src == locinfo_dst:
                locinfo = f"at {locinfo_src}"
            elif locinfo_src and not locinfo_dst:
                locinfo = f"at {locinfo_src}"
            elif locinfo_dst and not locinfo_src:
                locinfo = f"at {locinfo_src}"
            else:
                locinfo = f"between\n {locinfo_src}\n and\n {locinfo_dst}"

            locinfo = f"\nOriginating from source code {locinfo}"
        else:
            locinfo = ""

        if self.path:
            locinfo += f"\nInvalid SDFG saved for inspection in {os.path.abspath(self.path)}"

        return f"{self.message}{edgestr}{locinfo}"


class InvalidSDFGNodeError(InvalidSDFGError):
    """Exceptions of invalid nodes in an SDFG state."""

    def __init__(self, message: str, sdfg: "SDFG", state_id: int, node_id: int):
        self.message = message
        self.sdfg = sdfg
        self.state_id = state_id
        self.node_id = node_id
        self.path = None

    def to_json(self):
        return dict(message=self.message, cfg_id=self.sdfg.cfg_id, state_id=self.state_id, node_id=self.node_id)

    def __str__(self):
        from dace.sdfg.state import SDFGState  # Avoid import loop

        state = self.sdfg.node(self.state_id)
        locinfo = ""

        # A control flow block that is not a state has no nodes to index into
        if self.node_id is not None and isinstance(state, SDFGState):
            from dace.sdfg.nodes import Node

            node: Node = state.node(self.node_id)
            nodestr = f", node {node}"
            locinfo = self._getlineinfo(node)
        else:
            nodestr = ""
            locinfo = self._getlineinfo(state)

        if locinfo:
            locinfo = "\nOriginating from source code at " + locinfo

        if self.path:
            locinfo += f"\nInvalid SDFG saved for inspection in {os.path.abspath(self.path)}"

        return f"{self.message} (at state {state.label}{nodestr}){locinfo}"


class NodeNotExpandedError(InvalidSDFGNodeError):
    """
    Exception that is raised whenever a library node was not expanded
    before code generation.
    """

    def __init__(self, sdfg: "SDFG", state_id: int, node_id: int):
        super().__init__("Library node not expanded", sdfg, state_id, node_id)


class InvalidSDFGEdgeError(InvalidSDFGError):
    """Exceptions of invalid edges in an SDFG state."""

    def __init__(self, message: str, sdfg: "SDFG", state_id: int, edge_id: int):
        self.message = message
        self.sdfg = sdfg
        self.state_id = state_id
        self.edge_id = edge_id
        self.path = None

    def to_json(self):
        return dict(message=self.message, cfg_id=self.sdfg.cfg_id, state_id=self.state_id, edge_id=self.edge_id)

    def __str__(self):
        from dace.sdfg.state import SDFGState  # Avoid import loop

        state = self.sdfg.node(self.state_id)

        # A control flow block that is not a state has no edges to index into
        if self.edge_id is not None and isinstance(state, SDFGState):
            e = state.edges()[self.edge_id]
            edgestr = f", edge {str(e.data)} ({str(e.src)}:{e.src_conn} -> {str(e.dst)}:{e.dst_conn})"
            locinfo = self._getlineinfo(e.data)
        else:
            edgestr = ""
            locinfo = self._getlineinfo(state)

        if locinfo:
            locinfo = "\nOriginating from source code at " + locinfo

        if self.path:
            locinfo += f"\nInvalid SDFG saved for inspection in {os.path.abspath(self.path)}"

        return f"{self.message} (at state {state.label}{edgestr}){locinfo}"


def validate_memlet_data(memlet_data: str, access_data: str) -> bool:
    """Validates that the src/dst access node data matches the memlet data.

    :param memlet_data: The data of the memlet.
    :param access_data: The data of the access node.
    :return: True if the memlet data matches the access node data.
    """
    if memlet_data == access_data:
        return True
    if memlet_data is None or access_data is None:
        return False
    access_tokens = access_data.split(".")
    memlet_tokens = memlet_data.split(".")
    mem_root = ".".join(memlet_tokens[: len(access_tokens)])
    return mem_root == access_data


def _no_writes_to_scalars_or_arrays_on_interstate_edges(cfg: "dace.ControlFlowRegion"):
    from dace.sdfg import InterstateEdge

    for edge in cfg.edges():
        if edge.data is not None and isinstance(edge.data, InterstateEdge):
            # sdfg.arrays return arrays and scalars, it is invalid to write to them
            if any(key in cfg.sdfg.arrays for key in edge.data.assignments):
                raise InvalidSDFGInterstateEdgeError(
                    f'Assignment to a scalar or an array detected in an interstate edge: "{edge}"',
                    cfg,
                    cfg.edge_id(edge),
                )
