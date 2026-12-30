# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Exception classes and methods for validation of SDFGs."""

import copy
import functools
import itertools
import os
import warnings
from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import sympy

from dace import dtypes, subsets, symbolic
from dace import graphlib as nx
from dace import subsets as sbs
from dace.config import debug_graph_path
from dace.dtypes import DebugInfo

if TYPE_CHECKING:
    import dace
    from dace.memlet import Memlet
    from dace.properties import CodeBlock
    from dace.sdfg import SDFG
    from dace.sdfg import graph as gr
    from dace.sdfg.nodes import AccessNode, ConsumeEntry
    from dace.sdfg.state import ControlFlowRegion, SDFGState

###########################################
# Validation


def validate(graph: "gr.SubgraphView[Any, Any]") -> None:
    from dace.sdfg import SDFG, SDFGState
    from dace.sdfg.graph import SubgraphView

    gtype = graph.parent if isinstance(graph, SubgraphView) else graph  # type: ignore[attr-defined]  # views carry their graph in parent
    if isinstance(gtype, SDFG):
        validate_sdfg(graph)  # type: ignore[arg-type]  # a view is validated as the graph it views
    elif isinstance(gtype, SDFGState):
        validate_state(graph)  # type: ignore[arg-type]  # a view is validated as the graph it views


def validate_control_flow_region(
    sdfg: "SDFG",
    region: "ControlFlowRegion",
    initialized_transients: set[str],
    symbols: dict[str, Any],
    references: set[int] | None = None,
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
    references = references if references is not None else set()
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


def _validate_symbol_repo(sdfg: "dace.sdfg.SDFG") -> None:
    """Raises ``InvalidSDFGError`` if a scope binds a symbol of the SDFG, or if premises use unknown names or contradict
    each other."""
    from dace.sdfg.symbol_scopes import binding_elements, opens_scope  # Avoid import loop

    known = set(sdfg.symbols)
    for element in binding_elements(sdfg):
        names = element.bound_names()
        known |= names
        both = sorted(names & sdfg.symbols.keys()) if opens_scope(element) else []
        if both:
            raise InvalidSDFGError(
                f'{element} binds "{both[0]}", which is also a symbol of the SDFG. Rename one of them. If the shape of '
                f"a data container declared the symbol, pass bound_names to add_datadesc.",
                sdfg,
                None,
            )
    relations = sdfg.symbol_repo.declared_relations()
    unknown = {name for relation in relations for name in symbolic.relation_names(relation)} - known
    if unknown:
        raise InvalidSDFGError(f"The premises use the undeclared names {sorted(unknown)}", sdfg, None)
    try:
        sdfg.facts()
    except (ValueError, TypeError) as error:
        raise InvalidSDFGError(str(error), sdfg, None) from error


def _validate_declared_symbols(sdfg: "dace.sdfg.SDFG") -> None:
    """Raises ``InvalidSDFGError`` if a data descriptor uses a symbol that nothing declares. The generated code defines
    names that start with ``__dace``."""
    users = {
        str(free): name
        for name, desc in sdfg.arrays.items()
        for free in desc.free_symbols
        if not isinstance(free, symbolic.UndefinedSymbol)
    }
    users = {symbol: name for symbol, name in users.items() if not symbol.startswith("__dace")}
    undeclared = users.keys() - sdfg.symbols.keys()
    for symbol in sorted(undeclared & sdfg.free_symbols if undeclared else ()):
        raise InvalidSDFGError(
            f'Data descriptor "{users[symbol]}" uses the undeclared symbol "{symbol}". Declare it with add_symbol.',
            sdfg,
            None,
        )


def validate_sdfg(sdfg: "dace.sdfg.SDFG", references: set[int] | None = None, **context: bool):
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
    from dace.sdfg.scope import is_devicelevel_gpu
    from dace.sdfg.state import ConditionalBlock, SymbolResolver

    references = references or set()
    # Shared by all nested SDFGs, whose facts build on those of their parents
    context.setdefault("symbol_resolver", SymbolResolver())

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

        _validate_symbol_repo(sdfg)
        _validate_declared_symbols(sdfg)
        sdfg.premise_repo.validate(sdfg)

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
        tuple_return_args = {n for n in sdfg._arrays if n.startswith("__return_")}
        if sdfg.parent is not None:
            tuple_return_args = set()
        elif "__return" in sdfg._arrays and tuple_return_args:
            raise InvalidSDFGError(
                "Ambiguous return values: an SDFG cannot have both a `__return` (single value) "
                "and `__return_<i>` (tuple) data descriptor.",
                sdfg,
                None,
            )
        elif "__return" in sdfg._arrays:
            tuple_return_args = {"__return"}
        elif tuple_return_args and tuple_return_args != {f"__return_{i}" for i in range(len(tuple_return_args))}:
            raise InvalidSDFGError("Tuple return values are not consecutively named", sdfg, None)
        for ret_name_to_check in tuple_return_args:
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
            if isinstance(desc, (dt.View, dt.Reference)) and not desc.lifetime.is_automatic:  # type: ignore[union-attr]  # lifetime is a Data property
                raise InvalidSDFGError(
                    f'View or reference "{name}" has {desc.lifetime} allocation lifetime; views and references '  # type: ignore[union-attr]  # see above
                    "only support Automatic lifetime",
                    sdfg,
                    None,
                )
            if desc.lifetime.outlives_call and desc.storage == dtypes.StorageType.Register:
                raise InvalidSDFGError(
                    f"Array {name} cannot be both persistent/external and use Register as "
                    "storage type. Please use a different storage location.",
                    sdfg,
                    None,
                )

        # Check if SDFG is located within a GPU kernel
        context["in_gpu"] = is_devicelevel_gpu(sdfg, None, None)  # type: ignore[arg-type]  # None means the whole SDFG

        initialized_transients = {"__pystate"}
        initialized_transients.update(sdfg.constants_prop.keys())
        symbols: dict[str, Any] = dict(sdfg.symbols)
        symbols.update(sdfg.arrays)
        symbols.update({k: v for k, (v, _) in sdfg.constants_prop.items()})

        if len(sdfg.nodes()) == 0:
            raise InvalidSDFGError("SDFGs are required to contain at least one state.", sdfg, None)

        validate_control_flow_region(sdfg, sdfg, initialized_transients, symbols, references, **context)
        validate_condition_names(sdfg)

    except InvalidSDFGError as ex:
        # If the SDFG is invalid, save it
        fpath = debug_graph_path("invalid.sdfgz")
        sdfg.save(fpath, exception=ex, compress=True)
        ex.path = fpath
        raise


def validate_condition_names(sdfg: "dace.sdfg.SDFG") -> None:
    """Raises if a branch or loop condition of ``sdfg`` reads a name that nothing in ``sdfg`` defines: no container,
    symbol, constant, loop variable or interstate assignment. Ignores ``__dace`` names."""
    from dace.sdfg.state import ConditionalBlock, LoopRegion

    conditions: list[tuple[str, CodeBlock]] = []
    defined = sdfg.arrays.keys() | sdfg.symbols.keys() | sdfg.constants_prop.keys()
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, ConditionalBlock):
            conditions.extend((region.label, condition) for condition, _ in region.branches if condition is not None)
        elif isinstance(region, LoopRegion):
            conditions.append((region.label, region.loop_condition))
            defined.add(region.loop_variable)
    for edge in sdfg.all_interstate_edges():
        defined.update(edge.data.assignments)
    for label, condition in conditions:
        undefined = sorted(n for n in condition.get_free_symbols(defined) if not n.startswith("__dace"))
        if undefined:
            raise InvalidSDFGError(
                f'The condition "{condition.as_string}" of "{label}" reads {undefined}, '
                "which nothing in the SDFG defines",
                sdfg,
                None,
            )


def is_host_array(sdfg: "dace.sdfg.SDFG", name: str) -> bool:
    """Whether ``name`` is an array in memory only the host addresses. The caller's array decides for an argument of a
    nested SDFG; ``Default`` storage is not decided yet, and a constant is written into the code."""
    from dace import data as dt  # Avoid import loops

    host = (dtypes.StorageType.Register, dtypes.StorageType.CPU_Heap, dtypes.StorageType.CPU_ThreadLocal)
    while name in sdfg.arrays and type(sdfg.arrays[name]) is dt.Array and name not in sdfg.constants_prop:
        desc, node, state = sdfg.arrays[name], sdfg.parent_nsdfg_node, sdfg.parent
        if desc.storage not in host:
            return False
        if desc.transient or node is None:
            return True
        edges = [*state.in_edges_by_connector(node, name), *state.out_edges_by_connector(node, name)]
        if not edges:
            return True
        sdfg, name = state.sdfg, edges[0].data.data
    return False


def _accessible(sdfg: "dace.sdfg.SDFG", container: str, context: dict[str, bool]):
    """
    Helper function that returns False if a data container cannot be accessed in the current SDFG context.
    """
    storage = sdfg.arrays[container].storage
    if storage == dtypes.StorageType.GPU_Global or storage in dtypes.GPU_STORAGES:
        return context.get("in_gpu", False)

    return True


def only_guarded_below(state: "dace.sdfg.SDFGState", edge: Any, resolver: Any) -> bool:
    """Whether every access behind the nested SDFG connector(s) ``edge`` leads to is in a branch or provably not below
    its container. A dynamic memlet propagated out of such a read (``s[k - 1]`` under ``k != 0``) states the range
    without the guard."""
    # Avoid import loop
    from dace.sdfg import nodes as nd

    for leaf in state.memlet_tree(edge).leaves():
        node, conn = (leaf.dst, leaf.dst_conn) if isinstance(leaf.dst, nd.NestedSDFG) else (leaf.src, leaf.src_conn)
        if not isinstance(node, nd.NestedSDFG):
            return False
        for inner in node.sdfg.states():
            if in_branch(inner):
                continue
            for access in inner.data_nodes():
                if access.data != conn:
                    continue
                for access_edge in inner.all_edges(access):
                    memlet = access_edge.data
                    subset = memlet.subset if memlet.data == conn else memlet.other_subset
                    if memlet.is_empty() or subset is None:
                        continue
                    offsets = node.sdfg.arrays[conn].offset
                    provable = all(
                        symbolic.holds(
                            symbolic.Relation(
                                symbolic.RelationKind.LE,
                                sympy.Integer(0),
                                (low.expr if isinstance(low, symbolic.SymExpr) else low) + off,
                            ),
                            resolver.facts_at(inner, access),
                        )
                        for low, off in zip(subset.min_element(), offsets)
                    )
                    if not provable and not only_guarded_below(inner, access_edge, resolver):
                        return False
    return True


@functools.lru_cache(maxsize=16384)
def _is_negative_index(index: symbolic.SymbolicType | int, offset: symbolic.SymbolicType | int) -> bool:
    """
    Returns True if an offset index is provably negative. Since the symbolic comparison is costly and the same
    expressions reappear in many memlets, results are cached (the comparison only depends on the expressions, which
    are integers or hashable symbolic expressions).

    :param index: The (symbolic) index.
    :param offset: The (symbolic) offset of the data container dimension.
    :return: True if ``index + offset < 0`` is provably true.
    """
    return ((index + offset) < 0) == True


def in_branch(state: "dace.sdfg.SDFGState") -> bool:
    """Whether ``state`` is inside a branch of a conditional, of its own SDFG or of one around it."""
    # Avoid import loop
    from dace.sdfg.state import ConditionalBlock

    region = state
    while region is not None:
        if isinstance(region.parent_graph, ConditionalBlock):
            return True
        region = region.sdfg.parent if region.parent_graph is region.sdfg else region.parent_graph
    return False


def constant_negative(state: "dace.sdfg.SDFGState", subset: sbs.Subset, offsets: Any) -> bool:
    """Whether a lower bound of ``subset`` is negative without any facts. As in :func:`negative_under_facts`, nothing in
    a branch is rejected: a table entry that marks "no index" (``-99``) folds into an arm its guard keeps from running."""
    return any(itertools.starmap(_is_negative_index, zip(subset.min_element(), offsets))) and not in_branch(state)


def negative_under_facts(
    state: "dace.sdfg.SDFGState", subset: sbs.Subset, offsets: Any, facts: Callable[[], symbolic.Facts]
) -> bool:
    """Whether a symbolic lower bound of ``subset`` in ``state`` is provably negative under the facts: an index never
    wraps. A proof inside a branch may rest on its condition, and a valid run may never enter the branch (the
    ``k >= 1`` arm a pass makes for ``c[i - k]``), so nothing in a branch is rejected.

    Only a bound that leads with a minus sign is asked (``-k``, ``3 - i``): the facts cost more than the rest of the
    validation, and an ascending stencil offset such as ``i - 1`` is the common case.
    """
    for low, off in zip(subset.min_element(), offsets):
        bound = (low.expr if isinstance(low, symbolic.SymExpr) else low) + off
        if (
            isinstance(bound, sympy.Expr)
            and bound.free_symbols
            and bound.could_extract_minus_sign()
            and not in_branch(state)
            and symbolic.holds(symbolic.Relation(symbolic.RelationKind.LT, bound, sympy.Integer(0)), facts())
        ):
            return True
    return False


@functools.lru_cache(maxsize=16384)
def _is_out_of_bounds_index(
    index: symbolic.SymbolicType | int, offset: symbolic.SymbolicType | int, size: symbolic.SymbolicType | int
) -> bool:
    """
    Returns True if an offset index is provably out of the upper bound of a data container dimension. Results are
    cached as in ``_is_negative_index``.

    :param index: The (symbolic) index.
    :param offset: The (symbolic) offset of the data container dimension.
    :param size: The (symbolic) size of the data container dimension.
    :return: True if ``index + offset >= size`` is provably true.
    """
    return ((index + offset) >= size) == True  # type: ignore[operator]  # SymExpr compares like sympy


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
    Checks that every non-empty memlet tree is rooted at an AccessNode, and that an empty memlet between two code
    nodes uses no connector.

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
        ends: tuple[nd.Node, ...]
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


def edge_into_exit_from_outside(state: "SDFGState") -> "gr.MultiConnectorEdge[Memlet] | None":
    """The first edge that enters a scope's exit from a node outside that scope, or ``None``. ``scope_dict`` reaches
    such an exit both from inside and from outside its scope, so it cannot answer which scope the exit is in."""
    from dace.sdfg import nodes as nd

    exits = {
        id(node.consume if isinstance(node, nd.ConsumeExit) else node.map): node
        for node in state.nodes()
        if isinstance(node, nd.ExitNode)
    }
    for entry in state.scope_entries():
        exit_node = exits.get(id(entry.consume if isinstance(entry, nd.ConsumeEntry) else entry.map))
        if exit_node is None:
            continue  # An entry without its exit has an error of its own
        inside: set[nd.Node] = {entry}
        stack: list[nd.Node] = [entry]
        while stack:
            for successor in state.successors(stack.pop()):
                if successor is not exit_node and successor not in inside:
                    inside.add(successor)
                    stack.append(successor)
        for edge in state.in_edges(exit_node):
            if edge.src not in inside:
                return edge
    return None


def stored_before_read(state: "SDFGState", node: "AccessNode") -> bool:
    """Whether every read of ``node`` is in a nested SDFG that first stores, in the same run, each element it reads.
    What another scope or another run stores does not count."""
    from dace.sdfg.nodes import NestedSDFG
    from dace.transformation.passes.scalar_fission import AccessIndex, CarriedDefinition, DefiniteWrites

    reads = [edge for edge in state.out_edges(node) if not edge.data.is_empty()]  # the others only order
    for leaf in (leaf for edge in reads for leaf in state.memlet_tree(edge).leaves()):
        body, name = leaf.dst, leaf.dst_conn
        if not isinstance(body, NestedSDFG) or body.sdfg is None or name not in body.out_connectors:
            return False
        if CarriedDefinition(DefiniteWrites(name, body.sdfg.facts()), AccessIndex(body.sdfg)).exposed(body.sdfg):
            return False
    return True


def _consume_condition_scope_symbols(sdfg: "SDFG", state: "SDFGState", entry: "ConsumeEntry") -> set[str]:
    """Find stop-condition symbols originating in this or an enclosing dataflow scope."""
    from dace.sdfg import nodes as nd

    symbols = entry.consume.condition.get_free_symbols()
    local = {entry.consume.pe_index} | {conn for conn in entry.in_connectors if not conn.startswith("IN_")}
    node: nd.Node = entry
    while symbols:
        scopes = state.scope_dict()
        scope = scopes[node]
        while scope is not None:
            assert isinstance(scope, nd.EntryNode)
            if isinstance(scope, nd.MapEntry):
                local.update(scope.map.params)
            elif isinstance(scope, nd.ConsumeEntry):
                local.add(scope.consume.pe_index)
            local.update(conn for conn in scope.in_connectors if not conn.startswith("IN_"))
            scope = scopes[scope]
        if varying := symbols & local:
            return varying
        nsdfg_node = sdfg.parent_nsdfg_node
        if nsdfg_node is None:
            break
        node = nsdfg_node
        symbols = set().union(
            *(
                symbolic.free_symbols_and_functions(nsdfg_node.symbol_mapping[name])
                for name in symbols & nsdfg_node.symbol_mapping.keys()
            )
        )
        state, sdfg = sdfg.parent, sdfg.parent_sdfg
        local = set()
    return set()


def validate_state(
    state: "dace.sdfg.SDFGState",
    state_id: int | None = None,
    sdfg: "dace.sdfg.SDFG | None" = None,
    symbols: dict[str, Any] | None = None,
    initialized_transients: set[str] | None = None,
    references: set[int] | None = None,
    **context: bool,
) -> None:
    """Verifies the correctness of an SDFG state by applying multiple
    tests. Raises an InvalidSDFGError with the erroneous node on
    failure.
    """
    # Avoid import loops
    from dace import data as dt
    from dace.config import Config
    from dace.sdfg import nodes as nd
    from dace.sdfg import utils as sdutil
    from dace.sdfg.scope import is_devicelevel_gpu, scope_contains_scope
    from dace.sdfg.state import SymbolResolver

    sdfg = sdfg or state.parent
    state_id = state_id if state_id is not None else state.parent_graph.node_id(state)
    symbols = symbols or {}
    initialized_transients = initialized_transients if initialized_transients is not None else {"__pystate"}
    references = references or set()

    # Obtain whether we are already in an accelerator context. ``is_in_scope`` ignores the state
    # when the node is None, so the value validate_sdfg threaded down is the same one.
    if "in_gpu" not in context:
        context["in_gpu"] = is_devicelevel_gpu(sdfg, state, None)  # type: ignore[arg-type]  # None means the whole state

    # Hoisted out of the per-edge loop below: the config cannot change mid-validation
    validate_undefs = Config.get_bool("experimental", "validate_undefs")
    # Facts prove a symbolic subset bound negative. The resolver of a whole-SDFG validation derives each SDFG's and
    # scope's facts once for all states, so a state on its own brings its own
    resolver = context["symbol_resolver"] if "symbol_resolver" in context else SymbolResolver()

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

    outside = edge_into_exit_from_outside(state)
    if outside is not None:
        raise InvalidSDFGEdgeError(
            f'Edge from "{outside.src}" enters the scope exit "{outside.dst}" from outside its scope. To order a node '
            "before the scope, connect it to the scope's entry",
            state.parent_graph,
            state_id,
            state.edge_id(outside),
        )

    scope = state.scope_dict()

    # In a loop body, a transient written in any iteration is available in the next one, so a
    # read of it (in_degree == 0) is not "uninitialized" even though it precedes its write in
    # the (single) pass validation performs over the body. Collect those transients here.
    loop_written_transients = set()
    parent_region = state.parent_graph
    from dace.sdfg.state import LoopRegion

    if isinstance(parent_region, LoopRegion):
        from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState

        def collect_states(region: "ControlFlowRegion | SDFGState") -> list["SDFGState"]:
            result: list[SDFGState] = []
            if isinstance(region, SDFGState):
                result.append(region)
            elif isinstance(region, (LoopRegion, ControlFlowRegion)):
                for child in region.nodes():
                    result.extend(collect_states(child))  # type: ignore[arg-type]  # blocks of a region are regions or states
            elif isinstance(region, ConditionalBlock):
                for _, branch in region.branches:
                    if branch is not None:
                        result.extend(collect_states(branch))
            else:
                # Conservatively ignore blocks that hold no dataflow states (e.g. break/continue): a
                # transient they reference is still checked in the states that actually access it.
                pass
            return result

        for loop_state in collect_states(parent_region):
            for loop_node in loop_state.nodes():
                if not isinstance(loop_node, nd.AccessNode):
                    continue
                arr = sdfg.arrays.get(loop_node.data)
                if arr is None or not arr.transient:
                    continue
                if loop_state.in_degree(loop_node) > 0:
                    loop_written_transients.add(loop_node.data)

    read_uninitialized: list[nd.AccessNode] = []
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
                assert isinstance(exit_node, nd.MapExit)
                shared_scope = node.map is exit_node.map
            elif isinstance(node, nd.ConsumeEntry):
                assert isinstance(exit_node, nd.ConsumeExit)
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
                    # Skips streams and the GPU stream handles codegen creates: they need no initialization
                    and not isinstance(arr, dt.Stream)
                    and arr.dtype != dtypes.gpuStream_t
                    # A transient written later in the same loop body is carried across iterations, so a
                    # read of it in an earlier position of the body is not an uninitialized use.
                    and node.data not in loop_written_transients
                ):
                    if node.setzero == False:
                        read_uninitialized.append(node)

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

        if isinstance(node, nd.ConsumeEntry):
            stream_edges = list(state.in_edges_by_connector(node, "IN_stream"))
            if len(stream_edges) != 1 or not isinstance(sdfg.arrays.get(stream_edges[0].data.data), dt.Stream):
                raise InvalidSDFGNodeError(
                    "Consume entry node must have one input stream connected to IN_stream",
                    state.parent_graph,
                    state_id,
                    nid,
                )
            if "OUT_stream" not in node.out_connectors:
                raise InvalidSDFGNodeError(
                    "Consume entry node must have an internal stream", state.parent_graph, state_id, nid
                )
            if node.consume.condition is not None:
                varying = _consume_condition_scope_symbols(sdfg, state, node)
                if varying:
                    raise InvalidSDFGNodeError(
                        f"Consume stop condition must not depend on scope-local symbols: {', '.join(sorted(varying))}",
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
                assert isinstance(e_memlet.subset, subsets.Range)
                if any((ss < 0) == True for ss in e_memlet.subset.size()):
                    raise InvalidSDFGEdgeError(
                        f"`subset` of an AccessNode to AccessNode Memlet contains a negative size; the size was {e_memlet.subset.size()}",
                        state.parent_graph,
                        state_id,
                        eid,
                    )
            if e_memlet.other_subset is not None:
                assert isinstance(e_memlet.other_subset, subsets.Range)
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
                    if pn.schedule in dtypes.GPU_SCHEDULES:  # type: ignore[union-attr]  # scope nodes forward schedule to their map or consume
                        memlet_context["in_gpu"] = True
                        break
                    if pn.schedule == dtypes.ScheduleType.Default:  # type: ignore[union-attr]  # see above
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

        # A host array, on its stack or heap, is no memory a kernel can address, whatever host maps the path crosses. A
        # scalar goes by value, and a dynamic input of the map (a connector without ``IN_``) is read by the host at the
        # launch
        for kernel, conn, access in ((e.dst, e.dst_conn, src_node), (e.src, e.src_conn, dst_node)):
            if (
                not e.data.is_empty()
                and isinstance(access, nd.AccessNode)
                and isinstance(kernel, nd.MapEntry if kernel is e.dst else nd.MapExit)
                and kernel.map.schedule in dtypes.GPU_KERNEL_SCHEDULES
                and str(conn).startswith(("IN_", "OUT_"))
                and not context.get("in_gpu", False)
                and is_host_array(sdfg, access.data)
                and not is_devicelevel_gpu(sdfg, state, access)
            ):
                raise InvalidSDFGEdgeError(
                    f'Data container "{access.data}" is stored as {sdfg.arrays[access.data].storage} on the host but '
                    f'accessed by the GPU map "{kernel.map.label}"',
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
                assert isinstance(e.data.subset, subsets.Range)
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
                if constant_negative(
                    state,
                    e.data.subset,
                    arr.offset,  # type: ignore[union-attr]  # Array offset
                ) or negative_under_facts(
                    state,
                    e.data.subset,
                    arr.offset,  # type: ignore[union-attr]  # Array offset
                    lambda: resolver.facts_at(state, subset_node),
                ):
                    # In case of dynamic memlet, only output a warning
                    if e.data.dynamic:
                        if not only_guarded_below(state, e, resolver):
                            warnings.warn(f"Potential negative out-of-bounds memlet subset: {e}")
                    else:
                        raise InvalidSDFGEdgeError(
                            "Memlet subset negative out-of-bounds", state.parent_graph, state_id, eid
                        )
                if any(
                    _is_out_of_bounds_index(maxel, off, s)
                    for maxel, s, off in zip(e.data.subset.max_element(), arr.shape, arr.offset)  # type: ignore[union-attr]  # Array offset
                ):
                    if e.data.dynamic:
                        warnings.warn(f"Potential out-of-bounds memlet subset: {e}")
                    else:
                        raise InvalidSDFGEdgeError("Memlet subset out-of-bounds", state.parent_graph, state_id, eid)

            # Test other_subset as well
            if e.data.other_subset is not None and isinstance(other_subset_node, nd.AccessNode):
                arr = sdfg.arrays[other_subset_node.data]
                assert isinstance(e.data.other_subset, subsets.Range)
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
                if constant_negative(
                    state,
                    e.data.other_subset,
                    arr.offset,  # type: ignore[union-attr]  # Array offset
                ) or negative_under_facts(
                    state,
                    e.data.other_subset,
                    arr.offset,  # type: ignore[union-attr]  # Array offset
                    lambda: resolver.facts_at(state, other_subset_node),
                ):
                    if e.data.dynamic:
                        if not only_guarded_below(state, e, resolver):
                            warnings.warn(f"Potential negative out-of-bounds memlet other_subset: {e}")
                    else:
                        raise InvalidSDFGEdgeError(
                            "Memlet other_subset negative out-of-bounds", state.parent_graph, state_id, eid
                        )
                if any(
                    _is_out_of_bounds_index(maxel, off, s)
                    for maxel, s, off in zip(e.data.other_subset.max_element(), arr.shape, arr.offset)  # type: ignore[union-attr]  # Array offset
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
                assert e.data.subset is not None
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
        elif scope_contains_scope(scope, src_node, dst_node):  # type: ignore[arg-type]  # scope maps nodes to parents
            pass
        # If scope(dst) contains scope(src), then dst must be a data node,
        # unless the memlet is empty in order to connect to a scope
        elif scope_contains_scope(scope, dst_node, src_node):  # type: ignore[arg-type]  # scope maps nodes to parents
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
                mismatch = symbolic.inequal_symbols(src_expr, dst_expr, resolver.facts_at(state))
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

    # Only now: looking into the bodies that read them needs a valid state
    for node in read_uninitialized:
        if not stored_before_read(state, node):
            warnings.warn(f'WARNING: Use of uninitialized transient "{node.data}" in state "{state.label}"')

    if Config.get_bool("experimental.check_race_conditions"):
        facts = resolver.facts_at(state)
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


class InvalidSDFGError(Exception):
    """A class of exceptions thrown when SDFG validation fails."""

    def __init__(self, message: str, sdfg: "ControlFlowRegion", state_id: int | None):
        self.message = message
        self.sdfg = sdfg
        self.state_id = state_id
        self.path: str | None = None

    def _getlineinfo(self, obj: Any) -> str:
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
        # A transformation that fails validation may have removed the block it names
        if self.state_id is not None and 0 <= self.state_id < self.sdfg.number_of_nodes():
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

    def __init__(self, message: str, sdfg: "ControlFlowRegion", state_id: int, node_id: int):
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

    def __init__(self, sdfg: "ControlFlowRegion", state_id: int, node_id: int):
        super().__init__("Library node not expanded", sdfg, state_id, node_id)


class InvalidSDFGEdgeError(InvalidSDFGError):
    """Exceptions of invalid edges in an SDFG state."""

    def __init__(self, message: str, sdfg: "ControlFlowRegion", state_id: int, edge_id: int):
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
