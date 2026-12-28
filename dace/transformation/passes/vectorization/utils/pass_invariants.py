# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Invariant checkers for K-dim vectorization passes.

Each pass calls checkers directly from ``apply_pass``; see ``assert_invariant``.
"""

import math
from collections.abc import Iterator
from typing import NamedTuple

import sympy

import dace
import dace.data as data
import dace.dtypes as dtypes
from dace import subsets, symbolic
from dace.dtypes import ReductionType
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.tileops import TileBinop, TileMaskGen
from dace.libraries.tileops.alignment import TILE_MAIN_MARKER
from dace.libraries.tileops.validation import edge_moves_a_tile
from dace.memlet import Memlet
from dace.optionals import required
from dace.sdfg import SDFG, SDFGState
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.nodes import AccessNode, Map, MapEntry, MapExit, NestedSDFG, Tasklet
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.subsets import as_range
from dace.symbolic import as_expr
from dace.transformation.dataflow.wcr_conversion import nested_connector_subset
from dace.transformation.passes.analysis.map_scope import map_body_nodes
from dace.transformation.passes.vectorization.resolve_mixed_dtype_binops import ite_operands, masked_write_operand
from dace.transformation.passes.vectorization.utils.map_predicates import (
    NO_VECTORIZE_MARKER,
    TileWidthsState,
    innermost_enclosing_map,
    is_innermost_map,
    is_scatter_add,
    map_body_has_tiled_param_dependent_branch,
    map_tile_widths,
    tiled_param_count,
)
from dace.transformation.passes.vectorization.utils.tile_access import (
    PerDimKind,
    ScanCache,
    TileAccess,
    build_symbol_definition_map,
    classify_tile_access,
    data_is_lane_indexed,
    index_reads,
    jointly_indexed_dims,
    pair_buffer,
    pair_window,
)

#: Associative reduction ops allowed on a lifted boundary WCR.
_ASSOCIATIVE_REDUCTIONS: tuple[ReductionType, ...] = (
    ReductionType.Sum,
    ReductionType.Product,
    ReductionType.Min,
    ReductionType.Max,
    ReductionType.Min_Or_NaN,
    ReductionType.Max_Or_NaN,
    ReductionType.Bitwise_And,
    ReductionType.Bitwise_Or,
    ReductionType.Bitwise_Xor,
    ReductionType.Logical_And,
    ReductionType.Logical_Or,
)


def assert_invariant(violation: str | None, pass_name: str, description: str) -> None:
    """Raise :class:`AssertionError` if ``violation`` is non-None."""
    if violation is None:
        return
    raise AssertionError(f"{pass_name}: invariant violated -- {description}: {violation}")


# Generic structural invariants (work at SDFG or per-state level).


def no_memlet_dim_mismatch(scope: SDFG | SDFGState) -> str | None:
    """Memlet ``subset``/``other_subset`` ranks must match, except AN-AN copies and map plumbing."""
    states = _iter_states(scope)
    for sd, state in states:
        for edge in state.edges():
            mem = edge.data
            if mem is None or mem.subset is None or mem.other_subset is None:
                continue
            # AN -> AN copies: different-rank subsets allowed (see docstring)
            if isinstance(edge.src, AccessNode) and isinstance(edge.dst, AccessNode):
                continue
            # Map entry/exit pass-through edges: out of scope (see docstring)
            if isinstance(edge.src, (MapEntry, MapExit)) or isinstance(edge.dst, (MapEntry, MapExit)):
                continue
            if len(as_range(mem.subset).size()) != len(as_range(mem.other_subset).size()):
                return (
                    f"{sd.name}.{state.label}: memlet ``{mem.data}`` subset dim={len(as_range(mem.subset).size())} "
                    f"!= other_subset dim={len(as_range(mem.other_subset).size())}"
                )
    return None


def no_transient_scalar_stores(scope: SDFG | SDFGState) -> str | None:
    """No multi-element memlet may store into a transient Scalar."""
    for sd, state in _iter_states(scope):
        for edge in state.edges():
            dst = edge.dst
            if not isinstance(dst, AccessNode):
                continue
            desc = sd.arrays.get(dst.data)
            if not (isinstance(desc, dace.data.Scalar) and desc.transient):
                continue
            mem = edge.data
            if mem is None or mem.subset is None:
                continue
            try:
                multi_element = any(bool(dace.symbolic.simplify(sz - 1) != 0) for sz in as_range(mem.subset).size())
            except Exception:  # noqa: BLE001 -- symbolic / non-Range subset: treat as scalar (skip)
                multi_element = False
            if multi_element:
                return (
                    f"{sd.name}.{state.label}: tile (multi-element {tuple(as_range(mem.subset).size())}) stored into "
                    f"transient Scalar ``{dst.data}`` -- widen the transient to a tile "
                    f"(scalar stores are only allowed to a non-transient program output)"
                )
    return None


def no_isolated_access_nodes(scope: SDFG | SDFGState) -> str | None:
    """No AccessNode may be isolated (zero in-edges and zero out-edges)."""
    for sd, state in _iter_states(scope):
        for node in state.nodes():
            if not isinstance(node, AccessNode):
                continue
            if state.in_degree(node) == 0 and state.out_degree(node) == 0:
                return f"{sd.name}.{state.label}: isolated AccessNode ``{node.data}``"
    return None


def no_duplicate_connector_edges(scope: SDFG | SDFGState) -> str | None:
    """Every node connector has at most one edge per direction (map entry/exit excepted)."""
    for sd, state in _iter_states(scope):
        for node in state.nodes():
            if isinstance(node, (MapEntry, MapExit)):
                continue
            in_counts: dict[str, int] = {}
            for e in state.in_edges(node):
                if e.dst_conn is None:
                    continue
                in_counts.setdefault(e.dst_conn, 0)
                in_counts[e.dst_conn] += 1
            for conn, count in in_counts.items():
                if count > 1:
                    return (
                        f"{sd.name}.{state.label}: {type(node).__name__} ``{node.label}``"
                        f"in-connector ``{conn}`` has {count} edges (max 1)"
                    )
            out_counts: dict[str, int] = {}
            for e in state.out_edges(node):
                if e.src_conn is None:
                    continue
                out_counts.setdefault(e.src_conn, 0)
                out_counts[e.src_conn] += 1
            for conn, count in out_counts.items():
                if count > 1:
                    return (
                        f"{sd.name}.{state.label}: {type(node).__name__} ``{node.label}``"
                        f"out-connector ``{conn}`` has {count} edges (max 1)"
                    )
    return None


def mask_connectors_are_bool(scope: SDFG | SDFGState) -> str | None:
    """Every ``_mask`` edge must source from a ``bool`` array."""
    for sd, state in _iter_states(scope):
        for edge in state.edges():
            if edge.dst_conn != "_mask":
                continue
            mem = edge.data
            if mem is None or mem.data is None:
                continue
            desc = sd.arrays.get(mem.data)
            if desc is None:
                continue
            if desc.dtype != dtypes.bool_:
                return (
                    f"{sd.name}.{state.label}: ``_mask`` connector on "
                    f"{type(edge.dst).__name__} ``{edge.dst.label}`` is fed by "
                    f"``{mem.data}`` of dtype {desc.dtype} (must be bool)"
                )
    return None


def tile_mask_gen_dominates_consumers(scope: SDFG | SDFGState) -> str | None:
    """Every ``TileMaskGen`` must sit in the start block of its own SDFG."""
    for sd, state in _iter_states(scope):
        if not any(isinstance(n, TileMaskGen) for n in state.nodes()):
            continue
        if state is not sd.start_block:
            return (
                f"{sd.name}.{state.label}: TileMaskGen lives outside the SDFG start block "
                f"``{sd.start_block.label}`` -- the iteration mask producer must dominate every "
                f"masked consumer (emit it in the ``_tile_mask_init`` start state)"
            )
    return None


def memlet_subset_matches_descriptor(scope: SDFG | SDFGState) -> str | None:
    """Every memlet ``subset`` rank must match the accessed descriptor rank."""
    for sd, state in _iter_states(scope):
        for edge in state.edges():
            mem = edge.data
            if mem is None or mem.data is None or mem.subset is None:
                continue
            desc = sd.arrays.get(mem.data)
            if desc is None:
                continue
            if len(as_range(mem.subset).size()) != len(desc.shape):
                src = edge.src.label
                dst = edge.dst.label
                return (
                    f"{sd.name}.{state.label}: memlet ``{mem.data}`` subset rank "
                    f"{len(as_range(mem.subset).size())} != descriptor rank {len(desc.shape)} "
                    f"(shape {tuple(desc.shape)}) on edge {src} -> {dst}"
                )
    return None


def logical_binops_are_bool(scope: SDFG | SDFGState) -> str | None:
    """Every logical (``&&``/``||``) ``TileBinop`` must have ``bool`` inputs and output."""
    for sd, state in _iter_states(scope):
        for node in state.nodes():
            if not isinstance(node, TileBinop) or node.op not in ("&&", "||"):
                continue
            for conn in ("_a", "_b", "_c"):
                edges = [e for e in state.in_edges(node) if e.dst_conn == conn] + [
                    e for e in state.out_edges(node) if e.src_conn == conn
                ]
                for e in edges:
                    if e.data is None or e.data.data is None:
                        continue
                    desc = sd.arrays.get(e.data.data)
                    if desc is not None and desc.dtype != dtypes.bool_:
                        return (
                            f"{sd.name}.{state.label}: logical TileBinop ``{node.label}`` (op {node.op}) "
                            f"connector ``{conn}`` is ``{e.data.data}`` of dtype {desc.dtype} (must be bool)"
                        )
    return None


def map_body_wcr_violations(scope: SDFG | SDFGState) -> Iterator[tuple[str, Map]]:
    """Every unsafe map-body WCR as ``(message, map)``."""
    for sd, state in _iter_states(scope):
        for node in state.nodes():
            if not isinstance(node, MapEntry):
                continue
            body = map_body_nodes(state, node)
            if not body:
                continue
            for edge in state.all_edges(*body):
                if edge.data is None or edge.data.wcr is None:
                    continue
                # Allowed: a LIFTED reduction boundary (``partial -wcr-> MapExit -> AN``, e.g.
                # ``acc = sum(A)`` or the per-row ``mean[j] = sum_i data[i, j]``); resolved at the
                # boundary, no lane race. A per-element scatter (``a[idx[i]] (op)= ...``) stays
                # flagged. See _is_lifted_reduction_wcr.
                if _is_lifted_reduction_wcr(sd, state, edge) or is_scatter_add(state, edge):
                    continue
                # WCRToAugAssign converts in-body read-modify-write only: no pattern
                # has a map-entry endpoint and batched writes are refused. A WCR on
                # entry/exit plumbing drains nowhere a single lane could accumulate
                # into (no boundary sink), so prescribing AugAssign is inapplicable
                # there -- point at LiftMapReductionToReduce / nest normalization.
                origin = _reduction_chain_origin(state, edge)
                if origin is not None and _boundary_sink(state, origin) is None:
                    message = (
                        f"{sd.name}.{state.label}: edge {edge.src} -> {edge.dst} carries WCR "
                        f"``{edge.data.wcr}`` across map entry/exit plumbing (not an in-body "
                        f"read-modify-write: normalize with LiftMapReductionToReduce / nest "
                        f"normalization before vectorizing; WCRToAugAssign does not apply)"
                    )
                else:
                    message = (
                        f"{sd.name}.{state.label}: edge {edge.src} -> {edge.dst} carries WCR "
                        f"``{edge.data.wcr}`` inside a map body (convert it to an explicit "
                        f"read-modify-write via WCRToAugAssign before vectorizing)"
                    )
                yield message, node.map


def innermost_tile_maps(
    sdfg: SDFG, widths: tuple[int, ...]
) -> Iterator[tuple[SDFG, SDFGState, MapEntry, tuple[str, ...]]]:
    """Every innermost map the ``len(widths)``-dim tiling strides, as ``(sdfg, state, entry, tile iter-vars)``."""
    for sd, state in _iter_states(sdfg):
        for node in state.nodes():
            if not isinstance(node, MapEntry) or not is_innermost_map(state, node):
                continue
            count = tiled_param_count(state, node, len(widths))
            if count == 0 or len(node.map.params) < len(widths):
                continue
            yield sd, state, node, tuple(node.map.params[len(node.map.params) - count :])


class TileAccessSite(NamedTuple):
    """One end of a data edge in the body of an innermost tile map."""

    sdfg: SDFG
    state: SDFGState
    edge: MultiConnectorEdge[Memlet]
    #: The container accessed and the elements of it
    name: str
    subset: subsets.Range
    #: Whether the end is written
    stored: bool
    entry: MapEntry
    iter_vars: tuple[str, ...]
    #: The symbol definitions of ``state``, built once per state: the SDFG is not mutated while the checks read it
    defs: dict[str, sympy.Expr]

    def __str__(self) -> str:
        return f"{self.sdfg.name}.{self.state.label}: {self.name}[{self.subset}]"

    def kinds(self) -> tuple[PerDimKind, ...]:
        return self.classified().per_dim_kind

    def classified(self) -> TileAccess:
        return classify_tile_access(self.subset, self.iter_vars, self.sdfg, self.state, self.defs)


def edge_accesses(edge: MultiConnectorEdge[Memlet], state: SDFGState) -> Iterator[tuple[str, subsets.Range, bool]]:
    """The ``(container, elements, written)`` of ``edge``: both ends of a copy, else the end its memlet names."""
    if isinstance(edge.src, AccessNode) and isinstance(edge.dst, AccessNode):
        for node, subset, stored in (
            (edge.src, edge.data.get_src_subset(edge, state), False),
            (edge.dst, edge.data.get_dst_subset(edge, state), True),
        ):
            if subset is not None:
                yield node.data, as_range(subset), stored
    elif edge.data.subset is not None:
        yield required(edge.data.data), as_range(edge.data.subset), isinstance(edge.dst, (AccessNode, MapExit))


def tile_body_accesses(sdfg: SDFG, widths: tuple[int, ...]) -> Iterator[TileAccessSite]:
    """Every data access in the body of an innermost tile map, nested SDFGs included."""
    definitions: dict[int, dict[str, sympy.Expr]] = {}
    scan_cache: dict[int, ScanCache] = {}
    for sd, state, entry, iter_vars in innermost_tile_maps(sdfg, widths):
        body = map_body_nodes(state, entry)
        edges = [(sd, state, edge) for edge in state.all_edges(*body)]
        for nested in body:
            if isinstance(nested, NestedSDFG):
                edges += [(inner, st, e) for inner, st in _iter_states(nested.sdfg) for e in st.edges()]
        for owner, owner_state, edge in edges:
            if edge.data.is_empty():
                continue
            if id(owner_state) not in definitions:
                definitions[id(owner_state)] = build_symbol_definition_map(owner, owner_state, scan_cache)
            for name, subset, stored in edge_accesses(edge, owner_state):
                defs = definitions[id(owner_state)]
                yield TileAccessSite(owner, owner_state, edge, name, subset, stored, entry, iter_vars, defs)


def jointly_indexed_violations(sdfg: SDFG, widths: tuple[int, ...]) -> Iterator[tuple[str, Map]]:
    """Every access of an innermost tile map that indexes one array dim jointly by several of the tile iter-vars,
    as ``(message, map)``: the lane set is a strided box over one dim, which a per-dim tile window cannot
    express (:func:`refuse_linearized_multi_var_dim` raises on the same shape once tiling has begun)."""
    for access in tile_body_accesses(sdfg, widths):
        joint = jointly_indexed_dims(access.classified())
        if joint:
            yield (
                f"{access} dim {joint[0]} is indexed jointly by several of the tile iter-vars {access.iter_vars} "
                f"(a linearized multi-dimensional access)",
                access.entry.map,
            )


def computed_from(state: SDFGState, edge: MultiConnectorEdge[Memlet], name: str) -> bool:
    """Whether the value ``edge`` carries is computed from the container ``name`` inside the scope of ``edge``."""
    pending, seen = [edge], set()
    while pending:
        current = pending.pop()
        if current.data.data == name:
            return True
        if not isinstance(current.src, MapEntry) and current.src not in seen:
            seen.add(current.src)
            pending.extend(state.in_edges(current.src))
    return False


def carried_selection_violations(sdfg: SDFG, widths: tuple[int, ...]) -> Iterator[tuple[str, Map]]:
    """Every conditional overwrite of one element that all lanes share (``if col[k] == row: diag = val[k]``), as
    ``(message, map)``: the last lane that takes the branch wins, which no tile op expresses. A guarded fold
    (``if c: s += a[k]``) reads the element to compute the new value and is not one."""
    for access in tile_body_accesses(sdfg, widths):
        tasklet, state = access.edge.src, access.state
        if not (access.stored and isinstance(tasklet, Tasklet)):
            continue
        blend, masked = ite_operands(tasklet), masked_write_operand(tasklet)
        if (blend is None and masked is None) or any(kind != PerDimKind.CONSTANT for kind in access.kinds()):
            continue
        outward = isinstance(access.edge.dst, MapExit) or any(
            isinstance(e.dst, MapExit) for e in state.out_edges(access.edge.dst)
        )
        if access.sdfg.arrays[access.name].transient and not outward:
            continue  # private to the iteration
        # ``IT(c, v)`` writes ``v`` or nothing; ``ITE(c, t, e)`` is conditional where one arm is the element itself
        arms = [e for e in state.in_edges(tasklet) if e.dst_conn in (blend[1] if blend else masked[1:])]
        taken = [e for e in arms if e.data.data != access.name]
        if (masked or len(taken) < len(arms)) and not any(computed_from(state, e, access.name) for e in taken):
            yield f"{access} is overwritten by the last lane that takes the branch", access.entry.map


def pair_gather_violations(sdfg: SDFG, widths: tuple[int, ...]) -> Iterator[tuple[str, Map]]:
    """Every gather or scatter of an innermost tile map that takes a whole complex float pair
    (``vc[i, i, 0:2]``), as ``(message, map)``: a pair tile moves as a copy of its window only, so
    :class:`InsertTileLoadStore` would take the pair dim as a lane dim."""
    for access in tile_body_accesses(sdfg, widths):
        if PerDimKind.GATHER in access.kinds() and pair_window(access.sdfg.arrays[access.name], access.subset):
            kind = "scatter" if access.stored else "gather"
            yield f"{access}: a {kind} of the float pairs", access.entry.map


def nested_gather_violations(sdfg: SDFG, widths: tuple[int, ...]) -> Iterator[tuple[str, Map]]:
    """Every gather or scatter of an innermost tile map whose index is read through an index that is itself a gather
    (``psic[nl[igk[i]]]``), as ``(message, map)``: the index tile of the inner read has no tile-op lowering."""
    for access in tile_body_accesses(sdfg, widths):
        for d, kind in enumerate(access.kinds()):
            if kind != PerDimKind.GATHER:
                continue
            parsed, reads = index_reads(access.sdfg, access.state, str(access.subset.ranges[d][0]))
            for read in (parsed,) if isinstance(parsed, symbolic.Subscript) else reads.values():
                inner = access._replace(subset=subsets.Range([(e, e, 1) for e in read.args[1:]]))
                if PerDimKind.GATHER in inner.kinds():
                    kind_of_index = "scatter" if access.stored else "gather"
                    yield (
                        f"{access}: the {kind_of_index} index {read} of dim {d} is itself a gather, which no tile op "
                        f"lowers",
                        access.entry.map,
                    )


def _reduction_chain_origin(state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> MultiConnectorEdge[Memlet] | None:
    """Innermost ``body -> MapExit`` edge of the boundary chain ``edge`` sits on."""
    cur = edge
    while isinstance(cur.src, MapExit):
        conn = cur.src_conn
        if not conn or not conn.startswith("OUT_"):
            return None
        ins = [e for e in state.in_edges(cur.src) if e.dst_conn == "IN_" + conn[len("OUT_") :]]
        if len(ins) != 1:
            return None
        cur = ins[0]
    if not isinstance(cur.dst, MapExit) or not cur.dst_conn or not cur.dst_conn.startswith("IN_"):
        return None
    return cur


def _boundary_sink(state: SDFGState, origin: MultiConnectorEdge[Memlet]) -> AccessNode | None:
    """AccessNode the lifted reduction at ``origin`` drains into, one map scope out."""
    outs = [e for e in state.out_edges(origin.dst) if e.src_conn == "OUT_" + origin.dst_conn[len("IN_") :]]
    if len(outs) != 1 or not isinstance(outs[0].dst, AccessNode):
        return None
    return outs[0].dst


def _iteration_symbols_in_scope(sdfg: SDFG, state: SDFGState) -> set[str]:
    """Symbol names bound by an iteration construct visible from ``state``."""
    names = {str(s) for s in sdfg.free_symbols}
    for node in state.nodes():
        if isinstance(node, MapEntry):
            names |= set(node.map.params)
    region = state.parent_graph
    while region is not None and region is not sdfg:
        if isinstance(region, LoopRegion) and region.loop_variable:
            names.add(region.loop_variable)
        region = region.parent_graph
    return names


def _precise_write_subset(origin: MultiConnectorEdge[Memlet]) -> subsets.Subset | None:
    """Per-iteration write subset of ``body -> MapExit`` edge ``origin``."""
    if isinstance(origin.src, NestedSDFG) and origin.src_conn is not None:
        precise = nested_connector_subset(origin.src, origin.src_conn, writes=True, boundary_subset=origin.data.subset)
        if precise is not None:
            return precise
    return origin.data.subset


def slot_indexed_by_every_param(map_entry: MapEntry, subset: subsets.Subset) -> bool:
    """Every map param names a bare index of the one-element write subset (one slot per iteration)."""
    indices = {str(lb) for lb, _, _ in as_range(subset).ranges}
    return all(param in indices for param in map_entry.map.params)


def _is_lifted_reduction_wcr(sdfg: SDFG, state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> bool:
    """True if ``edge`` is an allowed lifted-reduction boundary (scalar or fixed slot, associative op)."""
    origin = _reduction_chain_origin(state, edge)
    if origin is None:
        return False
    sink = _boundary_sink(state, origin)
    if sink is None:
        return False
    desc = sdfg.arrays.get(sink.data)
    if desc is None:
        return False
    # Scalar / length-1 array accumulator: the classic lifted scalar reduction.
    if isinstance(desc, dace.data.Scalar):
        return True
    if isinstance(desc, dace.data.Array) and (desc.total_size == 1) == True:  # noqa: E712 -- sympy
        return True
    subset = _precise_write_subset(origin)
    if subset is None or subset.num_elements() != 1:
        return False
    if detect_reduction_type(origin.data.wcr) not in _ASSOCIATIVE_REDUCTIONS:
        return False
    map_entry = state.entry_node(origin.dst)
    if map_entry is None:
        return False
    assert isinstance(map_entry, MapEntry)
    if not map_entry.map.params:
        return False
    # The accumulator array must not also be READ inside the map: lu's ``A[i, j] (+)= -A[i, k] *
    # A[k, j]`` routes reads and the reduction write through ONE connector, so the body is a
    # recurrence over the same array rather than a fold of independent addends -- the tile
    # staging cannot separate the accumulator from its operands. Mirrors the same guard in
    # ``PrepareReductionForWidening``.
    if any(e.data is not None and e.data.data == sink.data for e in state.out_edges(map_entry)):
        return False
    syms = {str(s) for s in subset.free_symbols}
    if not syms <= _iteration_symbols_in_scope(sdfg, state):
        return False
    if map_entry.map.params[-1] not in syms:
        return True
    # A lift nested in a top-level map leaves its folded value on the OUTER map's exit: ``Reduce -wcr->
    # MapExit -> AN``, one slot per iteration, so each lane resolves its own accumulator. Match that
    # boundary by shape (a Reduce feeding the exit, every param a bare slot index), never an origin mark.
    return isinstance(origin.src, Reduce) and slot_indexed_by_every_param(map_entry, subset)


def boundary_carries_same_wcr(sd: SDFG, edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether the parent writes the same container through a boundary edge with the same WCR."""
    node, parent = sd.parent_nsdfg_node, sd.parent
    if node is None or parent is None or not isinstance(edge.dst, AccessNode):
        return False
    return any(out.data.wcr == edge.data.wcr for out in parent.out_edges_by_connector(node, edge.dst.data))


def nested_sdfg_wcr_violations(
    scope: SDFG | SDFGState, allow_boundary_duplicates: bool = False
) -> Iterator[tuple[str, Map | None]]:
    """Every unsafe nested-SDFG WCR as ``(message, innermost map around it)``."""
    for sd, state in _iter_states(scope):
        if sd.parent_nsdfg_node is None:
            continue
        for edge in state.edges():
            if edge.data is None or edge.data.wcr is None:
                continue
            if _is_lifted_reduction_wcr(sd, state, edge) or is_scatter_add(state, edge):
                continue
            if allow_boundary_duplicates and boundary_carries_same_wcr(sd, edge):
                continue
            message = (
                f"{sd.name}.{state.label}: edge {edge.src} -> {edge.dst} carries WCR "
                f"``{edge.data.wcr}`` inside a nested SDFG (lift genuine reductions to the "
                f"NSDFG -> MapExit boundary; convert in-place RMW via WCRToAugAssign before tiling)"
            )
            inner = state.entry_node(edge.dst) or state.entry_node(edge.src)
            yield message, inner.map if isinstance(inner, MapEntry) else innermost_enclosing_map(sd)


# K-dim pipeline invariants (require widths / K context).


def no_widened_scalar_tasklets(
    sdfg: SDFG, widths: tuple[int, ...], tile_widths: TileWidthsState
) -> tuple[str, str] | None:
    """No plain-Python tasklet in a tile-tagged body may still read/write a tile. A tile of one lane has no lane a
    scalar tasklet could miss, and its shape ``(1,)`` is every length-1 array's."""
    for _state, nsdfg_node, map_entry, map_widths in _tile_tagged_bodies(sdfg, widths, tile_widths):
        if math.prod(map_widths) == 1:
            continue
        inner_sdfg = nsdfg_node.sdfg
        for state in inner_sdfg.states():
            for node in state.nodes():
                # Only PYTHON tasklets: a hand-written per-lane C++ body (the lane-id materialiser's
                # ``DACE_LANE_SIMD for (__l0 ...)``) is already tile-aware by construction and is never
                # meant to become a lib node.
                if not isinstance(node, dace.nodes.Tasklet) or node.language is not dace.dtypes.Language.Python:
                    continue
                for edge in (*state.in_edges(node), *state.out_edges(node)):
                    if edge.data is None or edge.data.data is None:
                        continue
                    desc = inner_sdfg.arrays.get(edge.data.data)
                    if not edge_moves_a_tile(edge, map_widths) and (
                        not isinstance(desc, data.Array) or tuple(desc.shape) != map_widths
                    ):
                        continue
                    return map_entry.map.label, (
                        f"{inner_sdfg.name}.{state.label}: tasklet ``{node.label}`` still holds "
                        f"the scalar body ``{node.code.as_string.strip()!r}`` while its operand "
                        f"``{edge.data.data}`` was widened to a {map_widths} tile "
                        f"(ConvertTaskletsToTileOps could not classify it)"
                    )
    return None


def no_lane_collapsing_nested_sdfgs(
    sdfg: SDFG, widths: tuple[int, ...], tile_widths: TileWidthsState
) -> tuple[str, str] | None:
    """No NestedSDFG in a tile-tagged body may collapse a tile of several lanes through a single-element connector."""
    for _state, nsdfg_node, map_entry, map_widths in _tile_tagged_bodies(sdfg, widths, tile_widths):
        if math.prod(map_widths) == 1:
            continue
        inner_sdfg = nsdfg_node.sdfg
        for state in inner_sdfg.states():
            for node in state.nodes():
                if not isinstance(node, NestedSDFG):
                    continue
                edges = [(e, e.dst_conn) for e in state.in_edges(node) if e.dst_conn]
                edges += [(e, e.src_conn) for e in state.out_edges(node) if e.src_conn]
                for edge, conn in edges:
                    if edge.data is None or edge.data.data is None:
                        continue
                    outer = inner_sdfg.arrays.get(edge.data.data)
                    if not isinstance(outer, data.Array) or tuple(outer.shape) != map_widths:
                        continue
                    inner = node.sdfg.arrays.get(conn)
                    if inner is None:
                        continue
                    try:
                        collapsed = int(as_expr(inner.total_size)) == 1
                    except (TypeError, ValueError):
                        collapsed = False
                    if collapsed:
                        return map_entry.map.label, (
                            f"{inner_sdfg.name}.{state.label}: nested SDFG ``{node.label}`` reads/writes "
                            f"tile ``{edge.data.data}`` {map_widths} through single-element connector "
                            f"``{conn}`` -- it would run once at the tile base (lane 0 for all lanes)"
                        )
    return None


def lane_dep_transients_widened(sdfg: SDFG, widths: tuple[int, ...], tile_widths: TileWidthsState) -> str | None:
    """Every lane-dependent transient in a tile-tagged body must be at tile shape (exempt bridges excepted)."""
    for _state, nsdfg_node, map_entry, map_widths in _tile_tagged_bodies(sdfg, widths, tile_widths):
        inner_sdfg = nsdfg_node.sdfg
        iter_vars = tuple(map_entry.map.params[-len(map_widths) :])
        for name, desc in inner_sdfg.arrays.items():
            # An SDFG constant is never written, so it is never lane-dependent
            if not desc.transient or name in inner_sdfg.constants_prop:
                continue
            if name.startswith("_idx_") or name.startswith("_ite_sym_tile") or name.startswith("_cond_bcast"):
                continue
            if isinstance(desc, data.Scalar):
                continue
            if isinstance(desc, data.View):
                continue  # alias of the viewed array: widened in place, never descriptor-swapped
            if not isinstance(desc, data.Array):
                continue
            shape = tuple(desc.shape)
            # A float pair keeps its two parts after the lanes
            if shape in (map_widths, (*map_widths, 2)) or pair_buffer(inner_sdfg, name):
                continue
            try:
                if all(bool(dace.symbolic.simplify(s - 1) == 0) for s in shape):
                    continue
            except Exception:  # noqa: BLE001
                pass
            # A transient the memlets index BY a tile iter-var carries the lane axis in its own
            # shape, so ``widths`` is not the shape to expect -- WidenAccesses deliberately leaves
            # it alone, and flagging it here would contradict the pass this invariant guards.
            if data_is_lane_indexed(inner_sdfg, name, iter_vars):
                continue
            return (
                f"{inner_sdfg.name}: lane-dep transient ``{name}`` has shape {shape} "
                f"!= widths {map_widths} (expected widened or Scalar bridge)"
            )
    return None


def tile_main_map_step_is_widths(
    sdfg: SDFG, K: int, widths: tuple[int, ...], tile_widths: TileWidthsState
) -> str | None:
    """Every TILE_MAIN map must have tiled-dim steps equal to its tile widths."""
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for node in state.nodes():
                if not isinstance(node, MapEntry):
                    continue
                if not node.map.label.endswith(TILE_MAIN_MARKER):
                    continue
                if len(node.map.range) < K:
                    continue
                map_widths = map_tile_widths(state, node, tuple(widths), tile_widths)
                tail_steps = tuple(rng[2] for rng in node.map.range[len(node.map.range) - len(map_widths) :])
                if tuple(str(s) for s in tail_steps) != tuple(str(s) for s in map_widths):
                    return (
                        f"{sd.name}.{state.label}: TILE_MAIN map ``{node.map.label}`` tiled steps "
                        f"{tail_steps} != expected widths {map_widths}"
                    )
    return None


def no_strided_map_param_in_surviving_condition(sdfg: SDFG, K: int) -> str | None:
    """No strided map may still guard one of its own params."""
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for node in state.nodes():
                if not isinstance(node, MapEntry) or len(node.map.range) < K or len(node.map.params) < K:
                    continue
                strided = tuple(
                    param for param, (_, _, step) in zip(node.map.params[-K:], node.map.range[-K:]) if str(step) != "1"
                )
                if not strided:
                    continue  # not strided: nothing was rebound to a tile base
                if map_body_has_tiled_param_dependent_branch(state, node, strided):
                    return (
                        f"{sd.name}.{state.label}: strided map ``{node.map.label}`` still holds a "
                        f"conditional guarding its own param -- that guard is evaluated once per "
                        f"tile, not per lane"
                    )
    return None


def lane_varying_interstate_guard(
    sdfg: SDFG, widths: tuple[int, ...], tile_widths: TileWidthsState
) -> tuple[ConditionalBlock, str] | None:
    """No ConditionalBlock guarded by widened data may survive branch lowering."""
    narrowed = (
        w
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, MapEntry) and n in tile_widths
        for w in tile_widths[n]
    )
    widths = (*widths, *(w for w in narrowed if w > 1))
    bindings: dict[SDFG, dict[str, set[str]]] = {}
    for block in sdfg.all_control_flow_blocks(recursive=True):
        if not isinstance(block, ConditionalBlock):
            continue
        if block.sdfg not in bindings:
            bindings[block.sdfg] = {
                name: symbolic.free_symbols_and_functions(rhs)
                for edge in block.sdfg.all_interstate_edges()
                for name, rhs in edge.data.assignments.items()
            }
        for condition, region in block.branches:
            if condition is None:
                continue
            assigned = [
                e for r in region.all_control_flow_regions(recursive=True) for e in r.edges() if e.data.assignments
            ]
            # The guard may read the buffer through a symbol: ``cond = rlmin > tmp``, ``if cond``
            names = sorted(condition.get_free_symbols())
            for name in names:
                names += sorted(bindings[block.sdfg].get(name, set()).difference(names))
            for name in names:
                desc = block.sdfg.arrays.get(name)
                if desc is None or not desc.shape or desc.shape[-1] not in widths:
                    continue
                keys = sorted(k for e in assigned for k in e.data.assignments)
                if keys:
                    return block, (
                        f"{block.sdfg.name}.{block.label}: conditional on widened ``{name}`` "
                        f"{desc.shape} assigns {keys} on an interstate edge -- one symbol cannot "
                        f"hold a per-lane value, so the guard runs for every lane"
                    )
                return block, (
                    f"{block.sdfg.name}.{block.label}: conditional on widened ``{name}`` "
                    f"{desc.shape} survived branch lowering -- a scalar guard over a lane buffer"
                )
    return None


# Helpers (private).


def _iter_states(scope: SDFG | SDFGState) -> Iterator[tuple[SDFG, SDFGState]]:
    """Yield ``(sub_sdfg, state)`` for an SDFG or a single state."""
    if isinstance(scope, SDFGState):
        yield scope.sdfg, scope
        return
    if isinstance(scope, SDFG):
        for sd in scope.all_sdfgs_recursive():
            for state in sd.states():
                yield sd, state
        return
    raise TypeError(f"Invariant scope must be SDFG or SDFGState, got {type(scope).__name__}")


def _tile_tagged_bodies(
    sdfg: SDFG, widths: tuple[int, ...], tile_widths: TileWidthsState
) -> Iterator[tuple[SDFGState, NestedSDFG, MapEntry, tuple[int, ...]]]:
    """Yield ``(state, nsdfg_node, map_entry, map_widths)`` for every tile-tagged body; a map an entry gate left scalar
    holds none, whatever the extents of the arrays its tasklets access."""
    from dace.transformation.passes.vectorization.split_map_for_tile_remainder import (
        SCALAR_TAIL_MARKER,
        TILE_K1_TAIL_MARKER,
    )

    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for node in state.nodes():
                if not isinstance(node, MapEntry) or node.map.label.endswith(NO_VECTORIZE_MARKER):
                    continue
                try:
                    if not is_innermost_map(state, node):
                        continue
                except (StopIteration, ValueError):
                    continue
                map_widths = map_tile_widths(state, node, tuple(widths), tile_widths)
                if not map_widths:
                    continue
                if node.map.label.endswith(SCALAR_TAIL_MARKER) or node.map.label.endswith(TILE_K1_TAIL_MARKER):
                    continue
                try:
                    scope = state.scope_subgraph(node, include_entry=False, include_exit=False).nodes()
                except (StopIteration, ValueError):
                    continue
                nsdfgs = [n for n in scope if isinstance(n, NestedSDFG)]
                if len(nsdfgs) != 1:
                    continue
                yield state, nsdfgs[0], node, map_widths
