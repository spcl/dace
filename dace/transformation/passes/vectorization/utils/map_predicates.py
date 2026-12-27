# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Boolean predicates and defensive assertions on maps / SDFGs."""

import ast
import itertools
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

import sympy
from ordered_set import OrderedSet

import dace
from dace import SDFGState, subsets, symbolic, symbolic_facts
from dace import data as dt
from dace.frontend.operations import detect_reduction_type
from dace.libraries.tileops.nodes import TILE_NODES
from dace.memlet import Memlet
from dace.optionals import required
from dace.sdfg.analysis.injectivity import scatter_write_is_injective, wrapped_write_is_injective
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, LoopRegion, SymbolResolver
from dace.symbolic import as_expr
from dace.transformation.passes.analysis import map_scope
from dace.transformation.passes.lift_trivial_if import relaxed_bounds
from dace.transformation.passes.vectorization.utils.tile_access import (
    PerDimKind,
    build_symbol_definition_map,
    classify_tile_access,
)


def has_maps(sdfg: dace.SDFG) -> bool:
    """True if the SDFG or any nested SDFG contains a MapEntry."""
    for n, g in sdfg.all_nodes_recursive():
        if isinstance(n, dace.nodes.MapEntry):
            return True
    return False


def is_innermost_map(state: SDFGState, map_entry: dace.nodes.MapEntry) -> bool:
    """True if a map has no nested maps, including inside nested SDFGs."""
    nodes_between = map_scope.map_body_nodes(state, map_entry)
    if any(isinstance(node, dace.nodes.MapEntry) for node in nodes_between):
        return False
    return not any(isinstance(node, dace.nodes.NestedSDFG) and has_maps(node.sdfg) for node in nodes_between)


def _sdfg_has_self_recurrent_assign(root_sdfg: dace.SDFG) -> bool:
    """True if some interstate assignment is self-referential (``k = f(k)``)."""
    for sd in root_sdfg.all_sdfgs_recursive():
        for e in sd.all_interstate_edges():
            for lhs, rhs in (e.data.assignments or {}).items():
                try:
                    rhs_syms = {str(s) for s in dace.symbolic.pystr_to_symbolic(rhs).free_symbols}
                except Exception:  # noqa: BLE001 -- unparseable rhs is not a recurrence we model
                    rhs_syms = set()
                if lhs in rhs_syms:
                    return True
    return False


def _inner_syms_for(node: dace.nodes.NestedSDFG, param_syms: set[str]) -> set[str]:
    """Inner names bound to an expression over any of ``param_syms`` via ``symbol_mapping``."""
    inner = set()
    for inner_key, outer_val in node.symbol_mapping.items():
        try:
            free = {str(s) for s in dace.symbolic.pystr_to_symbolic(str(outer_val)).free_symbols}
        except Exception:  # noqa: BLE001 -- unparseable mapping expr: cannot bind, skip
            continue
        if param_syms & free:
            inner.add(inner_key)
    return inner


def _loop_bound_uses_symbols(region: LoopRegion, param_syms: set[str]) -> bool:
    """True if the loop init/condition/update references any name in ``param_syms``."""
    for code in (region.loop_condition, region.init_statement, region.update_statement):
        if code is None:
            continue
        try:
            used = {str(s) for s in dace.symbolic.symbols_in_code(code.as_string)}
        except Exception:  # noqa: BLE001 -- unparseable loop head is not a dependence we model
            continue
        if used & param_syms:
            return True
    return False


def lane_varying_names(sdfg: dace.SDFG, names: set[str]) -> set[str]:
    """``names`` plus every symbol transitively assigned from one on an interstate edge."""
    varying = set(names)
    changed = True
    while changed:
        changed = False
        for edge in sdfg.all_interstate_edges():
            for name, value in edge.data.assignments.items():
                if name not in varying and dace.symbolic.symbols_in_code(str(value)) & varying:
                    varying.add(name)
                    changed = True
    return varying


def _sdfg_loops_depend_on_symbols(sdfg: dace.SDFG, param_syms: set[str]) -> bool:
    """True if some LoopRegion bound references ``param_syms`` (via symbol mappings)."""
    param_syms = lane_varying_names(sdfg, param_syms)
    for region in sdfg.all_control_flow_regions(recursive=False):
        if isinstance(region, LoopRegion) and _loop_bound_uses_symbols(region, param_syms):
            return True
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, dace.nodes.NestedSDFG):
                continue
            inner_syms = _inner_syms_for(node, param_syms)
            if inner_syms and _sdfg_loops_depend_on_symbols(node.sdfg, inner_syms):
                return True
    return False


def nested_sdfg_matches(
    state: SDFGState,
    map_entry: dace.nodes.MapEntry,
    iter_vars: Iterable[str],
    predicate: Callable[[dace.SDFG, set[str]], bool],
    require_mapped: bool = True,
) -> bool:
    """True if any direct nested SDFG of the map satisfies ``predicate`` on its mapped params."""
    params = {str(p) for p in iter_vars}
    for node in map_scope.map_body_nodes(state, map_entry):
        if not isinstance(node, dace.nodes.NestedSDFG):
            continue
        inner_syms = _inner_syms_for(node, params)
        if (inner_syms or not require_mapped) and predicate(node.sdfg, inner_syms):
            return True
    return False


def map_body_has_param_dependent_loop(state: SDFGState, map_entry: dace.nodes.MapEntry) -> bool:
    """True if a nested loop bound depends on a tiled map param (divergent trip counts)."""
    return nested_sdfg_matches(state, map_entry, map_entry.map.params, _sdfg_loops_depend_on_symbols)


def map_body_has_lane_varying_loop(state: SDFGState, map_entry: dace.nodes.MapEntry) -> bool:
    """True if a body loop has a lane-varying head or assignment at any nesting depth."""
    return nested_sdfg_matches(
        state, map_entry, map_entry.map.params, _loops_assign_lane_varying_symbols, require_mapped=False
    )


def _loops_assign_lane_varying_symbols(sdfg: dace.SDFG, param_syms: set[str]) -> bool:
    """True if a loop head or inner assignment reads a container or ``param_syms``."""
    param_syms = lane_varying_names(sdfg, param_syms)
    for region in sdfg.all_control_flow_regions():
        if not isinstance(region, LoopRegion):
            continue
        heads = [
            code.as_string for code in (region.loop_condition, region.init_statement, region.update_statement) if code
        ]
        assigned = [str(v) for edge in region.all_interstate_edges() for v in edge.data.assignments.values()]
        for text in heads + assigned:
            names = dace.symbolic.symbols_in_code(text)
            if names & param_syms or names & sdfg.arrays.keys():
                return True
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, dace.nodes.NestedSDFG) and _loops_assign_lane_varying_symbols(
                node.sdfg, _inner_syms_for(node, param_syms)
            ):
                return True
    return False


def _sdfg_conditions_depend_on_symbols(sdfg: dace.SDFG, param_syms: set[str]) -> bool:
    """True if some ConditionalBlock guard constrains a symbol in ``param_syms``."""
    # Function-local: utils/ is the leaf layer (utils/__init__ eagerly imports this module), so a
    # module-level edge to a pass module would close the cycle the package already dodges.
    # branch_normalization.py:669 defers the same module for the same reason.
    from dace.transformation.passes.vectorization.same_write_set_if_else_to_ite_cfg import condition_guards_symbols

    for region in sdfg.all_control_flow_regions(recursive=False):
        if isinstance(region, ConditionalBlock) and condition_guards_symbols(region, param_syms):
            return True
    for state in sdfg.states():
        for node in state.nodes():
            if not isinstance(node, dace.nodes.NestedSDFG):
                continue
            inner_syms = _inner_syms_for(node, param_syms)
            if inner_syms and _sdfg_conditions_depend_on_symbols(node.sdfg, inner_syms):
                return True
    return False


def map_body_has_tiled_param_dependent_branch(
    state: SDFGState, map_entry: dace.nodes.MapEntry, iter_vars: tuple[str, ...]
) -> bool:
    """True if the map body has a conditional guarding one of ``iter_vars``.

    Tiling rebinds tiled params to the tile base, so lane 0 would decide for all lanes.
    ``iter_vars`` is the caller's ``params[-K:]``: a guard over a non-tiled leading
    param stays lane-uniform and tileable.

    :param state: state holding ``map_entry``.
    :param map_entry: the candidate map.
    :param iter_vars: the params that will be strided to the tile width.
    :returns: ``True`` if the map must be left scalar.
    """
    return nested_sdfg_matches(state, map_entry, iter_vars, _sdfg_conditions_depend_on_symbols)


NO_VECTORIZE_MARKER = "__no_vectorize"
"""Label suffix marking a map as scaffolding the vectorizer must never touch."""


def mark_maps_no_vectorize(sdfg: dace.SDFG, labels: tuple[str, ...]) -> set[str]:
    """Append :data:`NO_VECTORIZE_MARKER` to maps labelled one of ``labels``.

    :param sdfg: the SDFG whose maps are marked in place.
    :param labels: map labels to mark.
    :returns: the labels that matched at least one map; empty when none did.
    """
    wanted = set(labels)
    marked: set[str] = set()
    if not wanted:
        return marked
    for node, _ in sdfg.all_nodes_recursive():
        if (
            isinstance(node, dace.nodes.MapEntry)
            and node.map.label in wanted
            and not node.map.label.endswith(NO_VECTORIZE_MARKER)
        ):
            marked.add(node.map.label)
            node.map.label += NO_VECTORIZE_MARKER
    return marked


def innermost_enclosing_map(sdfg: dace.SDFG) -> dace.nodes.Map | None:
    """The innermost map around nested SDFG ``sdfg``."""
    while sdfg.parent_nsdfg_node is not None:
        state = sdfg.parent
        entry = state.entry_node(sdfg.parent_nsdfg_node)
        if isinstance(entry, dace.nodes.MapEntry):
            return entry.map
        sdfg = state.sdfg
    return None


def innermost_enclosing_map_label(sdfg: dace.SDFG) -> tuple[str, ...]:
    """Label of the innermost map around nested SDFG ``sdfg``, or ``()`` when none."""
    enclosing = innermost_enclosing_map(sdfg)
    return () if enclosing is None else (enclosing.label,)


def clamped_to_one_iteration(lb: sympy.Basic | int | str, ub: sympy.Basic | int | str) -> bool:
    """Whether a Max/Min clamp in a map bound leaves at most one iteration."""
    lb, ub = sympy.sympify(lb), sympy.sympify(ub)
    if not (lb.has(sympy.Max) or ub.has(sympy.Min)):
        return False
    widest = itertools.product(relaxed_bounds(lb, sympy.Max), relaxed_bounds(ub, sympy.Min))
    return any((high - low).is_number and high - low <= 0 for low, high in widest)


def is_tile_eligible(state: SDFGState, map_entry: dace.nodes.MapEntry, K: int | None = None) -> bool:
    """True if ``map_entry`` can be safely tiled/vectorized.

    Refuses self-recurrent bodies, param-dependent loop bounds or branch guards, and
    reduction targets without one accumulator per lane. ``K`` scopes the guard check
    to ``params[-K:]``; width checks belong to the width-aware passes, not here.
    """
    for node in map_scope.map_body_nodes(state, map_entry):
        if isinstance(node, dace.nodes.NestedSDFG) and _sdfg_has_self_recurrent_assign(node.sdfg):
            return False
    if map_body_has_param_dependent_loop(state, map_entry):
        return False
    params = list(map_entry.map.params)
    iter_vars = tuple(params[-K:]) if K else tuple(params)
    # A reduction target indexed by one of these params needs its own accumulator per lane.
    if tiled_param_count(state, map_entry, len(iter_vars)) < len(iter_vars):
        return False
    if map_body_has_tiled_param_dependent_branch(state, map_entry, iter_vars):
        return False
    return True


def data_assigned_symbols(sdfg: dace.SDFG) -> set[str]:
    """Symbols assigned from a container on an interstate edge (``ip_index = ip[i]``)."""
    found = set()
    for edge in sdfg.all_interstate_edges():
        for name, value in edge.data.assignments.items():
            if dace.symbolic.symbols_in_code(str(value)) & sdfg.arrays.keys():
                found.add(name)
    return found


def is_scatter_add(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether the WCR ``edge`` adds into elements named by a data-dependent index."""
    if edge.data.wcr is None or detect_reduction_type(edge.data.wcr) is not dace.dtypes.ReductionType.Sum:
        return False
    source = state.memlet_path(edge)[0] if isinstance(edge.src, dace.nodes.MapExit) else edge
    if not isinstance(source.src, dace.nodes.NestedSDFG):
        indexed = {str(s) for s in required(source.data.get_dst_subset(source, state)).free_symbols}
        return bool(indexed & data_assigned_symbols(state.sdfg))
    inner = source.src.sdfg
    assigned = data_assigned_symbols(inner)
    for inner_state in inner.states():
        for write in inner_state.edges():
            if isinstance(write.dst, dace.nodes.AccessNode) and write.dst.data == source.src_conn and write.data.wcr:
                indexed = {str(s) for s in required(write.data.get_dst_subset(write, inner_state)).free_symbols}
                if indexed & assigned:
                    return True
    return False


def reduction_index_symbols(edge: MultiConnectorEdge[Memlet]) -> set[str]:
    """Symbols indexing the element a WCR ``edge`` into a map exit accumulates into."""
    if not isinstance(edge.src, dace.nodes.NestedSDFG) or edge.src_conn is None:
        return {str(s) for s in required(edge.data.subset).free_symbols}
    nsdfg = edge.src
    names: set[str] = set()
    for inner_state in nsdfg.sdfg.states():
        for inner in inner_state.edges():
            if (
                inner.data.data != edge.src_conn
                or inner.data.subset is None
                or not isinstance(inner.dst, dace.nodes.AccessNode)
                or inner.dst.data != edge.src_conn
            ):
                continue
            for sym in inner.data.subset.free_symbols:
                outer = nsdfg.symbol_mapping.get(str(sym), sym)
                names |= {str(s) for s in symbolic.pystr_to_symbolic(str(outer)).free_symbols}
    return names


def tiled_param_count(state: SDFGState, map_entry: dace.nodes.MapEntry, K: int) -> int:
    """How many innermost params of ``map_entry`` a ``K``-dim tiling strides.

    Counts inward-out, stopping at a param indexing a reduction target: that param
    keeps one accumulator per lane instead of tiling. Zero when the innermost param
    itself indexes the target.

    :param state: state holding ``map_entry``.
    :param map_entry: the candidate map.
    :param K: the tile rank the caller requests.
    :returns: the number of trailing params to tile, at most ``K``.
    """
    if len(map_entry.map.params) < K:
        return K
    reduced = set()
    for e in state.in_edges(state.exit_node(map_entry)):
        # A scatter-add stores every lane, atomically, so its index does not keep a param untiled
        if e.data.wcr is not None and not is_scatter_add(state, e):
            reduced |= reduction_index_symbols(e)
    params = map_entry.map.params
    count = 0
    for param in reversed(params[len(params) - K :]):
        if param in reduced:
            break
        count += 1
    return count


#: Per-map tile widths the vectorizer tracks for the duration of one run, keyed by the
#: ``MapEntry`` they were chosen for. Lives in the pipeline's ``pipeline_results`` dict, never on the IR.
TileWidthsState = dict[dace.nodes.MapEntry, tuple[int, ...]]
TILE_WIDTHS_KEY = "TileWidths"


def tile_widths_state(pipeline_results: dict[str, Any]) -> TileWidthsState:
    """The vectorizer's per-map tile-width state carried in ``pipeline_results``."""
    if TILE_WIDTHS_KEY not in pipeline_results:
        pipeline_results[TILE_WIDTHS_KEY] = {}
    return pipeline_results[TILE_WIDTHS_KEY]


#: The maps :class:`StrideMapByTileWidths` gave a tile stride, a set of map entries in the pipeline results.
STRIDED_MAPS_KEY = "StridedMaps"


def strided_maps(pipeline_results: dict[str, Any] | None) -> set[dace.nodes.MapEntry] | None:
    """The maps the stride pass gave a tile stride, possibly none; ``None`` if it did not run before this pass."""
    return None if pipeline_results is None else pipeline_results.get(STRIDED_MAPS_KEY)


def map_tile_widths(
    state: SDFGState, map_entry: dace.nodes.MapEntry, widths: tuple[int, ...], tile_widths: TileWidthsState
) -> tuple[int, ...]:
    """Tile widths of the tiled params: widths tracked by the vectorizer, else innermost widths narrowed to extents."""
    if map_entry in tile_widths:
        return tile_widths[map_entry]
    if len(map_entry.map.params) < len(widths):
        return ()
    count = tiled_param_count(state, map_entry, len(widths))
    if count == 0:
        return ()
    extents = [symbolic.simplify(as_expr(ub) - as_expr(lb) + 1) for lb, ub, step in map_entry.map.range[-count:]]
    constant = all(sympy.sympify(as_expr(extent)).is_number for extent in extents)
    facts = symbolic.Facts.none() if constant else SymbolResolver().facts_at(state, map_entry)
    return tuple(extent_tile_width(extent, w, facts) for extent, w in zip(extents, widths[-count:], strict=True))


def record_tile_widths(
    state: SDFGState, map_entry: dace.nodes.MapEntry, widths: tuple[int, ...], tile_widths: TileWidthsState
) -> tuple[int, ...]:
    """Track :func:`map_tile_widths` for ``map_entry`` in the vectorizer state and return it."""
    map_widths = map_tile_widths(state, map_entry, widths, tile_widths)
    tile_widths[map_entry] = map_widths
    return map_widths


def store_tile_widths(map_entry: dace.nodes.MapEntry, widths: tuple[int, ...], tile_widths: TileWidthsState) -> None:
    """Track ``widths`` for a replicated ``map_entry`` verbatim, without recomputing from its tightened extent."""
    tile_widths[map_entry] = tuple(widths)


def extent_tile_width(extent: sympy.Expr, width: int, facts: symbolic.Facts) -> int:
    """Tile width for a dim of ``extent``: smallest power of two covering a provable bound, at most ``width``."""
    lanes = 1
    while lanes < width:
        if symbolic.provably_le(extent, sympy.Integer(lanes), facts):
            return lanes
        lanes *= 2
    if symbolic.is_small(extent, facts):
        return min(width, 1 << (symbolic_facts.SMALL_CONSTANT_EXTENT - 1).bit_length())
    return width


def check_tile_widths(owner: str, widths: tuple[int, ...] | list[int]) -> None:
    """Raise ``ValueError`` unless ``widths`` has 1 to 3 entries."""
    if not (1 <= len(widths) <= 3):
        raise ValueError(f"{owner}: widths length {len(widths)} not in {{1, 2, 3}}")


def lane_widths(widths: tuple[int, ...], iter_vars: tuple[str, ...]) -> tuple[int, ...]:
    """Innermost ``widths`` matching a map's tiled ``iter_vars``."""
    return tuple(int(w) for w in widths[len(widths) - len(iter_vars) :])


def tile_body_nsdfgs(
    sdfg: dace.SDFG, widths: tuple[int, ...], strided: set[dace.nodes.MapEntry] | None = None
) -> Iterator[tuple[SDFGState, dace.nodes.NestedSDFG, dace.nodes.MapEntry]]:
    """Yield ``(state, nsdfg_node, map_entry)`` for every tile-tagged body NSDFG.

    Skips scalar and K=1 tails. All maps are selected on the graph as passed in,
    before the caller rewrites any body.

    :param sdfg: The SDFG to walk, recursively.
    :param widths: Per-dim tile widths, innermost-last.
    :param strided: :func:`strided_maps`. They alone are the tile maps, whatever the gate says about a body the passes
        since then rewrote: a copy between two widened transients looks like a slice copy of the program. The gate
        selects only for a pass that runs alone (``None``).
    """
    from dace.transformation.passes.vectorization.split_map_for_tile_remainder import (
        SCALAR_TAIL_MARKER,
        TILE_K1_TAIL_MARKER,
    )

    scan_cache: dict[int, Any] = {}
    selected = []
    for node, parent in sdfg.all_nodes_recursive():
        if not isinstance(node, dace.nodes.MapEntry) or not isinstance(parent, SDFGState):
            continue
        try:
            if strided is not None:
                selects = node in strided
            else:
                selects = is_vectorizable_map(parent, node, len(widths), scan_cache=scan_cache)
            if not selects:
                continue
        except (StopIteration, ValueError):
            continue
        if len(node.map.params) < len(widths):
            continue
        if node.map.label.endswith(SCALAR_TAIL_MARKER) or node.map.label.endswith(TILE_K1_TAIL_MARKER):
            continue
        try:
            scope_nodes = parent.scope_subgraph(node, include_entry=False, include_exit=False).nodes()
        except (StopIteration, ValueError):
            continue
        nsdfgs = [n for n in scope_nodes if isinstance(n, dace.nodes.NestedSDFG)]
        if len(nsdfgs) == 1:
            selected.append((parent, nsdfgs[0], node))
    yield from selected


def is_foreign_language_tasklet(node: dace.nodes.Node) -> bool:
    """True for a non-Python tasklet: the tile emitters mint library nodes, so it is the program's own."""
    return isinstance(node, dace.nodes.Tasklet) and node.language != dace.dtypes.Language.Python


def map_body_has_foreign_language_tasklet(state: SDFGState, map_entry: dace.nodes.MapEntry) -> bool:
    """True if the map body holds a non-Python tasklet (recursively)."""
    for node in map_scope.map_body_nodes(state, map_entry):
        if is_foreign_language_tasklet(node):
            return True
        if isinstance(node, dace.nodes.NestedSDFG) and any(
            is_foreign_language_tasklet(n) for n, _ in node.sdfg.all_nodes_recursive()
        ):
            return True
    return False


def copies_a_slice_per_lane(subset: subsets.Subset | None, lane_vars: tuple[str, ...]) -> bool:
    """True if ``subset`` spans multiple elements with no lane-driven dim start."""
    if not isinstance(subset, subsets.Range):
        return False
    spans = any(symbolic.simplify(size) != 1 for size in subset.size())
    driven = any(any(var in symbolic.free_symbols_and_functions(dim[0]) for var in lane_vars) for dim in subset.ranges)
    return spans and not driven


def map_body_copies_a_slice(state: SDFGState, map_entry: dace.nodes.MapEntry) -> bool:
    """True if the map body copies a slice from one access node to another per iteration."""
    params = tuple(map_entry.map.params)
    body = dict.fromkeys(map_scope.map_body_nodes(state, map_entry))
    graphs: list[tuple[SDFGState, tuple[str, ...]]] = [(state, params)]
    for node in body:
        if isinstance(node, dace.nodes.NestedSDFG):
            lanes = _inner_lane_vars(params, node)
            graphs += [
                (s, lanes) for s in node.sdfg.all_control_flow_blocks(recursive=True) if isinstance(s, SDFGState)
            ]
    # Before the body is nested, a copy runs from an access node outside the map through its entry or exit
    scope = body | {map_entry: None, state.exit_node(map_entry): None}
    for graph, lanes in graphs:
        for edge in graph.edges():
            if edge.data.is_empty():
                continue
            if graph is state:
                if edge.src not in scope or edge.dst not in scope:
                    continue
                path = graph.memlet_path(edge)
                ends = (path[0].src, path[-1].dst)
            else:
                ends = (edge.src, edge.dst)
            if not all(isinstance(end, dace.nodes.AccessNode) for end in ends):
                continue
            # A register tile's load or store is the tile passes' own staging, not the program's copy
            if any(end.desc(graph.sdfg).storage is dace.dtypes.StorageType.Register for end in ends):
                continue
            # A widened copy moves a lane-driven window on one side (``A[i:i+8] -> stage[0:8]``); a program's slice
            # copy has no lane-driven side
            sides = [s for s in (edge.data.subset, edge.data.other_subset) if s is not None]
            if all(copies_a_slice_per_lane(side, lanes) for side in sides):
                return True
    return False


def map_body_copies_within_one_array(state: SDFGState, map_entry: dace.nodes.MapEntry) -> bool:
    """True if the map body is unconnected access nodes whose every edge names the node's own array: copies inside one
    array (conv_2d's border rows, ``p[0, i] = p[1, i]``). Nesting such a body, which every tile pass needs, leaves an
    isolated access node. A body the map entry feeds from another container is a copy into the array, and tiles."""
    body = OrderedSet(map_scope.map_body_nodes(state, map_entry))
    return (
        bool(body)
        and all(isinstance(node, dace.nodes.AccessNode) for node in body)
        and not any(edge.dst in body for node in body for edge in state.out_edges(node))
        and all(edge.data.is_empty() or edge.data.data == node.data for node in body for edge in state.all_edges(node))
    )


def map_body_has_library_node(state: SDFGState, map_entry: dace.nodes.MapEntry) -> bool:
    """True if the map body contains an opaque library node (recursively)."""

    def _opaque(n: dace.nodes.Node) -> bool:
        return isinstance(n, dace.nodes.LibraryNode) and not isinstance(n, TILE_NODES)

    for node in map_scope.map_body_nodes(state, map_entry):
        if _opaque(node):
            return True
        if isinstance(node, dace.nodes.NestedSDFG) and any(_opaque(n) for n, _ in node.sdfg.all_nodes_recursive()):
            return True
    return False


def _inner_lane_vars(outer_params: tuple[str, ...], nsdfg_node: dace.nodes.NestedSDFG) -> tuple[str, ...]:
    """Tile lane vars as named inside a body NestedSDFG (outer params plus mapped aliases)."""
    op = set(outer_params)
    lane = set(outer_params)
    for isym, mexpr in nsdfg_node.symbol_mapping.items():
        try:
            syms = {str(s) for s in symbolic.pystr_to_symbolic(str(mexpr)).free_symbols}
        except Exception:  # noqa: BLE001 -- unparseable mapping expr: cannot bind, skip
            continue
        if syms & op:
            lane.add(str(isym))
    return tuple(lane)


def lane_param_aliases(outer_params: tuple[str, ...], nsdfg_node: dace.nodes.NestedSDFG) -> dict[str, str]:
    """Inner names that rename an outer map param (bare-symbol bindings only)."""
    aliases: dict[str, str] = {}
    for isym, mexpr in nsdfg_node.symbol_mapping.items():
        try:
            expr = symbolic.pystr_to_symbolic(str(mexpr))
        except Exception:  # noqa: BLE001 -- unparseable mapping expr: not a renaming we can trust
            continue
        if expr.is_Symbol and str(expr) in outer_params:
            aliases[str(isym)] = str(expr)
    return aliases


@dataclass(frozen=True, slots=True)
class PerLaneWrite:
    """One per-lane write in a map body."""

    subset: subsets.Range
    sdfg: dace.SDFG
    state: SDFGState
    iter_vars: tuple[str, ...]
    desc: dt.Data
    lane_aliases: dict[str, str]


def map_body_per_lane_subsets(state: SDFGState, map_entry: dace.nodes.MapEntry) -> Iterator[PerLaneWrite]:
    """Yield every per-lane write (map-exit edges and nested-SDFG AN in-edges), into transients too.

    :raises StopIteration: at the call, not on first iteration, when ``map_entry`` has no exit;
        surfaces as ``RuntimeError`` (PEP 479) past callers catching ``StopIteration``.
    """
    mx = state.exit_node(map_entry)

    def writes() -> Iterator[PerLaneWrite]:
        sdfg = state.sdfg
        outer_params = tuple(map_entry.map.params)
        flat_aliases = {p: p for p in outer_params}
        for e in list(state.in_edges(mx)):  # writes OUT of the body, each at the written container's side
            if e.data is None or e.data.is_empty():
                continue
            written = state.memlet_path(e)[-1].dst
            subset = e.data.get_dst_subset(e, state)
            if isinstance(written, dace.nodes.AccessNode) and subset is not None:
                desc = sdfg.arrays.get(written.data)
                if desc is not None:
                    yield PerLaneWrite(subset, sdfg, state, outer_params, desc, flat_aliases)
        for node in map_scope.map_body_nodes(state, map_entry):
            if isinstance(node, dace.nodes.NestedSDFG):
                inner_iter = _inner_lane_vars(outer_params, node)
                inner_aliases = lane_param_aliases(outer_params, node)
                for ist in node.sdfg.states():
                    for an in ist.nodes():
                        if not isinstance(an, dace.nodes.AccessNode):
                            continue
                        d = node.sdfg.arrays.get(an.data)
                        if d is None:
                            continue
                        for e in ist.in_edges(an):  # writes into the AN, at its own side of a copy
                            subset = None if e.data is None or e.data.is_empty() else e.data.get_dst_subset(e, ist)
                            if subset is not None:
                                yield PerLaneWrite(subset, node.sdfg, ist, inner_iter, d, inner_aliases)

    return writes()


def map_body_is_tile_lowerable(
    state: SDFGState, map_entry: dace.nodes.MapEntry, K: int | None = None, scan_cache: dict[int, Any] | None = None
) -> bool:
    """True unless the body has a per-lane write the tile emitter cannot soundly lower.

    Fails closed: an unclassifiable store is refused. Gather reads stay eligible;
    at ``K == 1`` a diagonal store may pass via the injectivity proof.

    :param state: state holding ``map_entry``.
    :param map_entry: the candidate map.
    :param K: number of innermost dims the caller would tile.
    :param scan_cache: optional dict memoizing the symbol-definition scan across calls.
    :returns: ``True`` if every per-lane write can be soundly widened.
    """
    # One symbol-definition map per body, not per subset. Building it scans every interstate edge and
    # scalar write in the body, and a large tiled state yields many subsets that all share the same
    # body -- rebuilding per subset made this predicate quadratic in the state size, enough to look
    # like a hang on a two-level tiled stencil. Scoped to this call, so no pass can mutate the body
    # out from under it.
    sym_defs_cache: dict[tuple[int, int], dict[str, Any]] = {}
    # ``scan_cache`` shares the raw body scan across CALLS, and only a caller that owns an unmutated
    # span may keep one. A call-scoped one is sound unconditionally -- nothing mutates inside a
    # predicate -- and without it a body NestedSDFG spanning S states is re-scanned once per state,
    # since ``sym_defs_cache`` keys on the state too.
    if scan_cache is None:
        scan_cache = {}
    lane_param = map_entry.map.params[-1] if K == 1 and map_entry.map.params else None
    for write in map_body_per_lane_subsets(state, map_entry):
        key = (id(write.sdfg), id(write.state))
        if key not in sym_defs_cache:
            sym_defs_cache[key] = build_symbol_definition_map(write.sdfg, write.state, scan_cache=scan_cache)
        try:
            rec = classify_tile_access(
                write.subset,
                iter_vars=write.iter_vars,
                inner_sdfg=write.sdfg,
                state=write.state,
                sym_defs=sym_defs_cache[key],
            )
        except Exception:  # noqa: BLE001 -- a store we cannot classify, we cannot prove injective:
            if write.desc.transient:
                continue
            return False  # fail closed, keep the map scalar (bit-exact) rather than risk a race.
        # ``py_floor(i, k)``: a window of consecutive elements is right to load from and replicate, never to store to
        if PerDimKind.REPLICATE in rec.per_dim_kind:
            return False
        if write.desc.transient:
            continue  # the collision rules below are about memory the program sees
        if lane_param is not None:
            # Exactly one SPELLING of the widened param may occur: two names for one lane fall
            # outside the single-variable argument the proof rests on.
            names = {n for n, outer in write.lane_aliases.items() if outer == lane_param}
            lane_names = names & write.subset.free_symbols
            if len(lane_names) == 1 and scatter_write_is_injective(write.subset, next(iter(lane_names)), write.desc):
                continue
            if len(lane_names) == 1 and wrapped_write_is_injective(
                write.subset,
                next(iter(lane_names)),
                map_entry.map.range.ranges[-1],
                write.desc,
                SymbolResolver().facts_at(state, map_entry),
            ):
                continue
        for d, kind in enumerate(rec.per_dim_kind):
            if kind is not PerDimKind.GATHER:
                continue
            # Distinguish an EXPRESSION gather (function of the iter-var, non-injective scatter)
            # from an ARRAY-index gather (``idx[i]`` -- author-asserted injective). Only the former
            # (a begin with a tile iter-var and no array subscript) is refused.
            try:
                beg = symbolic.pystr_to_symbolic(str(write.subset.ranges[d][0]))
                beg_syms = {str(s) for s in beg.free_symbols}
                has_subscript = len(beg.atoms(symbolic.Subscript)) > 0
            except Exception:  # noqa: BLE001 -- unparseable gather begin: cannot prove injective
                return False
            if not has_subscript and any(v in beg_syms for v in write.iter_vars):
                return False
    return True


def _tasklet_mixes_statements_with_conditional(tasklet: dace.nodes.Tasklet) -> bool:
    """True if a Python tasklet mixes straight-line statements with control flow."""
    if tasklet.language is not dace.dtypes.Language.Python:
        return False
    try:
        body = ast.parse(tasklet.code.as_string).body
    except (SyntaxError, ValueError):
        return False  # not the shape modelled here; other gates decide
    return len(body) > 1 and any(isinstance(s, (ast.If, ast.For, ast.While)) for s in body)


def map_body_has_mixed_conditional_tasklet(state: SDFGState, map_entry: dace.nodes.MapEntry) -> bool:
    """True if the map body holds a tasklet mixing statements with control flow."""
    for node in map_scope.map_body_nodes(state, map_entry):
        if isinstance(node, dace.nodes.Tasklet):
            if _tasklet_mixes_statements_with_conditional(node):
                return True
        elif isinstance(node, dace.nodes.NestedSDFG):
            for inner, _ in node.sdfg.all_nodes_recursive():
                if isinstance(inner, dace.nodes.Tasklet) and _tasklet_mixes_statements_with_conditional(inner):
                    return True
    return False


def is_vectorizable_map(
    state: SDFGState, map_entry: dace.nodes.MapEntry, K: int | None = None, scan_cache: dict[int, Any] | None = None
) -> bool:
    """Shared tile-candidate gate: innermost, eligible, and tile-lowerable.

    :param state: state holding ``map_entry``.
    :param map_entry: the candidate map.
    :param K: number of innermost dims the caller would tile.
    :param scan_cache: optional dict memoizing the symbol-definition scan; keep only
        while the SDFG is unmutated.
    :returns: ``True`` if every tile pass may treat this map as a candidate.
    """
    if map_entry.map.label.endswith(NO_VECTORIZE_MARKER):
        return False
    if not is_innermost_map(state, map_entry):
        return False
    if K:
        K = tiled_param_count(state, map_entry, K)
        if K == 0:
            return False
    if any(clamped_to_one_iteration(lb, ub) for lb, ub, _ in map_entry.map.range.ranges[-(K or 0) :]):
        return False
    if not is_tile_eligible(state, map_entry, K):
        return False
    if map_body_has_library_node(state, map_entry):
        return False
    if map_body_has_foreign_language_tasklet(state, map_entry):
        return False
    if map_body_copies_a_slice(state, map_entry) or map_body_copies_within_one_array(state, map_entry):
        return False
    if map_body_has_lane_varying_loop(state, map_entry):
        return False
    if map_body_has_mixed_conditional_tasklet(state, map_entry):
        return False
    return map_body_is_tile_lowerable(state, map_entry, K, scan_cache=scan_cache)


def is_gpu_resident_map(state: SDFGState, map_entry: dace.nodes.MapEntry) -> bool:
    """True if a map runs inside a GPU kernel (directly or via enclosing scopes)."""
    gpu_device = dace.dtypes.ScheduleType.GPU_Device
    if map_entry.map.schedule == gpu_device:
        return True
    # Walk scope tree up, crossing NestedSDFG boundaries; accept if any ancestor map is GPU_Device.
    node: dace.nodes.Node = map_entry
    cur_state = state
    while cur_state is not None:
        scope = cur_state.scope_dict()
        parent: dace.nodes.Node | SDFGState | None = scope.get(node)
        while parent is not None:
            if isinstance(parent, dace.nodes.MapEntry) and parent.map.schedule == gpu_device:
                return True
            assert isinstance(parent, dace.nodes.Node)
            parent = scope.get(parent)
        # Top scope of this state → ascend into enclosing NestedSDFG node (parent state) and
        # keep walking. ``parent_nsdfg_node`` is None at the top-level SDFG → terminates.
        owning_sdfg = cur_state.sdfg
        nsdfg_node = owning_sdfg.parent_nsdfg_node
        if nsdfg_node is None:
            return False
        node = nsdfg_node
        cur_state = owning_sdfg.parent
    return False


def get_single_nsdfg_inside_map(graph: dace.SDFGState, map_entry: dace.nodes.MapEntry) -> dace.nodes.NestedSDFG | None:
    """Return the sole NestedSDFG inside a map, or ``None`` if not exactly one."""
    all_nodes = [
        k
        for k in map_scope.map_body_nodes(graph, map_entry)
        if not isinstance(k, (dace.nodes.MapEntry, dace.nodes.MapExit))
    ]
    if len(all_nodes) == 1 and isinstance(all_nodes[0], dace.nodes.NestedSDFG):
        return all_nodes[0]
    return None
