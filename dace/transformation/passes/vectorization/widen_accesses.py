# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Widen lane-dependent symbols, boundary subsets, and transient descriptors in one pass.

Gather and scatter obey symmetric rules. Lane-dependent transients widen to tile
shape; per-lane symbols seed Bypass-form gathers. Runs before tile conversion.
"""

import copy
import re
from collections.abc import Iterator
from typing import Any

from ordered_set import OrderedSet

import dace
from dace import data as dd
from dace import properties, subsets, symbolic
from dace.memlet import Memlet
from dace.sdfg import SDFG
from dace.sdfg.graph import Edge, MultiConnectorEdge
from dace.sdfg.nodes import AccessNode, Map, NestedSDFG, Tasklet
from dace.sdfg.sdfg import InterstateEdge
from dace.sdfg.state import ConditionalBlock, SDFGState, is_read
from dace.subsets import as_range
from dace.symbolic import as_basic, as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.dataflow.wcr_conversion import wcr_augassign_body
from dace.transformation.passes.analysis import array_facts, scopes
from dace.transformation.passes.analysis.map_scope import map_body_nodes
from dace.transformation.passes.prune_symbols import RemoveUnusedSymbols
from dace.transformation.passes.vectorization.convert_tasklets_to_tile_ops import (
    is_same_domain_constant,
    lane_invariant_source,
)
from dace.transformation.passes.vectorization.split_constant_indexed_buffers import split_constant_indexed_buffer
from dace.transformation.passes.vectorization.utils.errors import VectorizeUnsupported
from dace.transformation.passes.vectorization.utils.map_predicates import (
    check_tile_widths,
    lane_widths,
    map_tile_widths,
    strided_maps,
    tile_body_nsdfgs,
    tile_widths_state,
)
from dace.transformation.passes.vectorization.utils.name_schemes import LaneIdScheme
from dace.transformation.passes.vectorization.utils.pass_invariants import (
    assert_invariant,
    innermost_tile_maps,
    lane_dep_transients_widened,
    no_memlet_dim_mismatch,
)
from dace.transformation.passes.vectorization.utils.subsets import an_side_subset
from dace.transformation.passes.vectorization.utils.tile_access import (
    PerDimKind,
    build_symbol_definition_map,
    classify_tile_access,
    data_is_lane_indexed,
    pair_buffer,
)


def lane_varying_guard_violations(sdfg: SDFG, widths: tuple[int, ...]) -> Iterator[tuple[str, Map]]:
    """Every ``ConditionalBlock`` of an innermost tile map's body whose guard reads data that varies per lane, as
    ``(message, map)``: branch lowering left it, so widening would turn the guard into a lane buffer that a scalar
    ``if`` decides once for all lanes. A guard on the map parameters alone is not data and stays for the mask."""
    analysis = WidenAccesses(widths)
    for owner, state, entry, iter_vars in innermost_tile_maps(sdfg, widths):
        for nested in (n for n in map_body_nodes(state, entry) if isinstance(n, NestedSDFG)):
            body = nested.sdfg
            blocks = [
                b
                for b in body.all_control_flow_blocks(recursive=True)
                if isinstance(b, ConditionalBlock) and b.sdfg is body
            ]
            if not blocks:
                continue
            lane_dep = analysis._classify_non_transients(body, iter_vars)
            # A value the map body computed from lane data ahead of the call is per lane: its connector holds one
            lane_dep |= {
                edge.dst_conn
                for edge in state.in_edges(nested)
                if isinstance(edge.src, AccessNode)
                and owner.arrays[edge.src.data].transient
                and not lane_invariant_source(state, edge, iter_vars)
            }
            lane_dep |= analysis._propagate_lane_dep(body, iter_vars, lane_dep)
            for block in blocks:
                bound: dict[str, set[str]] = {}
                for edge in block.sdfg.all_interstate_edges():
                    for name, rhs in edge.data.assignments.items():
                        read = symbolic.free_symbols_and_functions(rhs) | symbolic.arrays(rhs)
                        bound.setdefault(name, set()).update(read)
                for condition, _ in block.branches:
                    if condition is None:
                        continue
                    names = sorted(condition.get_free_symbols())
                    for name in names:  # the guard may read the data through a symbol: ``cond = x > y``, ``if cond``
                        names += sorted(bound.get(name, set()).difference(names))
                    varying = [name for name in names if name in lane_dep and name in block.sdfg.arrays]
                    # ``j = idx[k]``, ``if j < i``: an element each lane picks for itself, held in one symbol
                    varying += [
                        name
                        for name in names
                        if set(iter_vars) & bound.get(name, set()) and block.sdfg.arrays.keys() & bound[name]
                    ]
                    if varying:
                        yield (
                            f"{block.sdfg.name}.{block.label}: a lane-varying guard over ``{varying[0]}`` survived "
                            f"branch lowering -- widened, one scalar ``if`` would decide it for every lane",
                            entry.map,
                        )


def _state_defs(
    inner_sdfg: SDFG, state: SDFGState, cache: dict[int, dict[str, Any]], scan_cache: dict[int, Any]
) -> dict[str, Any]:
    # Memoised ``build_symbol_definition_map(inner_sdfg, state)`` per state.
    defs = cache.get(id(state))
    if defs is None:
        defs = cache[id(state)] = build_symbol_definition_map(inner_sdfg, state, scan_cache)
    return defs


def _is_single_element(size: symbolic.SymbolicType | int) -> bool:
    # True iff ``size`` is provably one element.
    try:
        return int(as_expr(size)) == 1
    except (TypeError, ValueError):
        return False


def an_side_reads_lane_dependent(
    edge: MultiConnectorEdge[Memlet],
    an: AccessNode,
    inner_sdfg: SDFG,
    state: SDFGState,
    iter_vars: tuple[str, ...],
    sym_defs: dict[str, Any] | None,
) -> bool:
    # True if ``an``'s side of ``edge`` has no dim or >=1 non-CONSTANT (lane-dependent) dim.
    record = classify_tile_access(
        an_side_subset(edge, an, inner_sdfg, state),
        iter_vars=iter_vars,
        inner_sdfg=inner_sdfg,
        state=state,
        sym_defs=sym_defs,
    )
    return not record.per_dim_kind or not all(k == PerDimKind.CONSTANT for k in record.per_dim_kind)


class LaneTrace:
    """Where the containers of one tile map's body get their values: from data that differs per lane, and through a
    tasklet whose result is no integer term over array elements (:func:`array_facts.scalar_term`), such as a cast."""

    def __init__(self, iter_vars: tuple[str, ...]) -> None:
        self.iter_vars = iter_vars
        self.scan_caches: dict[SDFG, dict[int, Any]] = {}
        self.state_defs: dict[int, dict[str, Any]] = {}
        self.known: dict[tuple[SDFG, str], tuple[bool, bool]] = {}
        self.visited: set[tuple[SDFG, str]] = set()

    def of(self, sdfg: SDFG, name: str) -> tuple[bool, bool]:
        """``(varies, computed)``: whether some value stored in ``name`` differs per lane, and whether such a
        value has no term over array elements."""
        while True:  # a fixed point: a loop feeds a container from itself
            before = dict(self.known)
            self.visited = set()
            result = self.value(sdfg, name)
            if self.known == before:
                return result

    def value(self, sdfg: SDFG, name: str) -> tuple[bool, bool]:
        """One round of :meth:`of`."""
        key = (sdfg, name)
        if key in self.visited:
            return self.known.get(key, (False, False))
        self.visited.add(key)
        stores = [self.along(state, edge) for state in sdfg.states() for edge in self.stores_to(state, name)]
        if not sdfg.arrays[name].transient and sdfg.parent_nsdfg_node is not None:
            outer = sdfg.parent.in_edges_by_connector(sdfg.parent_nsdfg_node, name)
            stores += [self.along(sdfg.parent, edge) for edge in outer]
        self.known[key] = (any(varies for varies, _ in stores), any(computed for _, computed in stores))
        return self.known[key]

    @staticmethod
    def stores_to(state: SDFGState, name: str) -> list[MultiConnectorEdge[Memlet]]:
        return [e for n in state.data_nodes() if n.data == name for e in state.in_edges(n) if not e.data.is_empty()]

    def along(self, state: SDFGState, edge: MultiConnectorEdge[Memlet]) -> tuple[bool, bool]:
        """One round of :meth:`of` for the value ``edge`` carries."""
        source, sdfg = edge.src, state.sdfg
        if isinstance(source, AccessNode):
            defs = _state_defs(sdfg, state, self.state_defs, self.scan_caches.setdefault(sdfg, {}))
            varies, computed = self.value(sdfg, source.data)
            return varies or an_side_reads_lane_dependent(edge, source, sdfg, state, self.iter_vars, defs), computed
        if isinstance(source, NestedSDFG):
            return self.value(source.sdfg, edge.src_conn)
        if isinstance(source, Tasklet):
            inputs = [self.along(state, e) for e in state.in_edges(source) if not e.data.is_empty()]
            varies = any(v for v, _ in inputs) or bool(source.free_symbols & set(self.iter_vars))
            term = array_facts.scalar_term(state, edge, sdfg.arrays[edge.data.data].dtype)
            return varies, varies if term is None else any(c for _, c in inputs)
        # The map entry: one element of an array outside
        return bool(edge.data.free_symbols & set(self.iter_vars)), False


def conditional_index_symbols(sdfg: SDFG) -> set[str]:
    """The symbols that an index of ``sdfg`` tests to choose between elements (``a[IfExpr(j > n - 1, n - 1, j)]``)."""
    return {
        str(symbol)
        for state in sdfg.states()
        for edge in state.edges()
        for subset in (edge.data.subset, edge.data.other_subset)
        if subset is not None
        for rng in subset.ranges
        for choice in symbolic.as_basic(rng[0]).atoms(symbolic.IfExpr)
        for symbol in choice.free_symbols
    }


def computed_symbol_violations(sdfg: SDFG, widths: tuple[int, ...]) -> Iterator[tuple[str, Map]]:
    """Every interstate assignment in an innermost tile map's body that reads a scalar computed per lane (``t = int(x[i])
    + lo``, ``j = t``, ``A[j]``), as ``(message, map)``: one symbol holds one value, and only an index that is a term
    over array elements (``t = k[i] - 1``, which :class:`InlineHeldIndexLoads` writes into ``j``) has a form per lane."""
    for _, state, entry, iter_vars in innermost_tile_maps(sdfg, widths):
        trace = LaneTrace(iter_vars)
        for nested in (n for n in map_body_nodes(state, entry) if isinstance(n, NestedSDFG)):
            for body in nested.sdfg.all_sdfgs_recursive():
                selected = conditional_index_symbols(body)
                for edge in body.all_interstate_edges():
                    for symbol, rhs in edge.data.assignments.items():
                        for name in sorted(symbolic.free_symbols_and_functions(rhs) & body.arrays.keys()):
                            varies, computed = trace.of(body, name)
                            if symbol in selected and varies:
                                yield (
                                    f"{body.name}: an index chooses between elements by a condition on ``{symbol}``, "
                                    f"which varies per lane, and no index tile holds a choice",
                                    entry.map,
                                )
                            if computed:
                                yield (
                                    f"{body.name}: the symbol ``{symbol}`` takes ``{name}``, which a tasklet computes "
                                    f"per lane, and one symbol holds one value for every lane",
                                    entry.map,
                                )


def _find_iedge_defining_symbol(inner_sdfg: SDFG, sym_name: str) -> tuple[Edge[InterstateEdge] | None, str | None]:
    # Iedge defining ``sym_name`` and its RHS, else ``(None, None)``.
    for iedge in inner_sdfg.all_interstate_edges():
        if sym_name in iedge.data.assignments:
            return iedge, iedge.data.assignments[sym_name]
    return None, None


def emit_per_lane_symbol_fanout(
    sdfg: SDFG,
    sym_name: str,
    iter_vars: tuple[str, ...],
    widths: tuple[int, ...],
    iter_var_ubs: dict[str, Any] | None = None,
    resolver: scopes.ScopedSymbolResolver | None = None,
) -> dict[tuple[int, ...], str] | None:
    """Emit per-lane SDFG symbols + iedge assignments for a Bypass-form gather.

    Idempotent: returns the existing map if symbols were already seeded.

    Remainder safety: with ``iter_var_ubs``, the per-lane shift ``iv -> iv + lane`` is clamped to
    ``Min(iv + lane, ub)`` so ``idx[i + lane]`` never reads past the array bound on the masked
    tail.

    :param sdfg: Inner SDFG hosting the bare symbol.
    :param sym_name: Bare interstate symbol (e.g. ``__sym``).
    :param iter_vars: Tile iter-var names (length K, innermost-last).
    :param widths: Per-dim tile widths (length K).
    :param iter_var_ubs: Optional ``{iter_var: ub_expr}``; clamps shift to ``Min(iv + lane, ub)``.
    :param resolver: Shared symbol resolver; one is built here when absent.
    :returns: ``{dep_idx_tuple: plane_sym_name}`` over the dep-dim Cartesian product, or ``None``
        if the symbol has no iedge definition, no iter-var dependency, or no walkable RHS.
    :raises UndeterminedSymbolDType: when nothing declares ``sym_name``.
    """
    import itertools

    iedge, rhs_template = _find_iedge_defining_symbol(sdfg, sym_name)
    if iedge is None or rhs_template is None:
        return None
    rhs_sym = symbolic.pystr_to_symbolic(rhs_template)
    rhs_free = set(map(str, rhs_sym.free_symbols))
    dep_iter_var_indices = [d for d, iv in enumerate(iter_vars) if iv in rhs_free]
    if not dep_iter_var_indices:
        return None
    dep_widths_iter = tuple(widths[d] for d in dep_iter_var_indices)
    dep_iter_var_names = tuple(iter_vars[d] for d in dep_iter_var_indices)
    per_lane_syms: dict[tuple[int, ...], str] = {}
    import sympy

    # Must resolve via the binding edge, not fall back to int64: every per-lane plane inherits
    # this dtype, and a mismatched guess forks the fanout onto a second symbol of the same name.
    origin_dtype = (resolver or scopes.ScopedSymbolResolver()).resolve_dtype(sym_name, sdfg, interstate_edge=iedge.data)
    for dep_idx in itertools.product(*(range(w) for w in dep_widths_iter)):
        chunks = tuple(zip(dep_iter_var_indices, dep_idx))
        plane = LaneIdScheme.make_multi(sym_name, chunks)
        per_lane_syms[dep_idx] = plane
        if plane not in sdfg.symbols:
            sdfg.add_symbol(plane, origin_dtype)
        if plane not in iedge.data.assignments:
            repl: dict[Any, Any] = {}
            for iv, lane in zip(dep_iter_var_names, dep_idx):
                shifted = symbolic.symbol(iv) + lane
                if iter_var_ubs is not None and iv in iter_var_ubs:
                    # Clamp: lane-fanout must not read past source on masked tail (mask still gates the write).
                    # evaluate=False: sympy's Min.__new__ proves orderings of the symbolic bound per lane (ms each, x W lanes)
                    shifted = sympy.Min(shifted, iter_var_ubs[iv], evaluate=False)
                repl[symbolic.symbol(iv)] = shifted
            # Preserve the expression without re-sorting every Add's operands once per lane.
            iedge.data.assignments[plane] = sympy.sstr(rhs_sym.xreplace(repl), order="none")
    return per_lane_syms


class UnwidenableLaneBuffer(NotImplementedError):
    """A lane-dependent transient with more than one element, which :class:`WidenAccesses` cannot widen."""

    def __init__(self, name: str, message: str) -> None:
        super().__init__(message)
        self.name = name


@properties.make_properties
@transformation.explicit_cf_compatible
class WidenAccesses(ppl.Pass):
    """Unified widening: non-transient boundary subsets + transient descriptors,
    lane-dep gated, symmetric between gather and scatter.

    :ivar widths: Per-tile-dim widths; same shape contract as the staging walker.
    """

    CATEGORY: str = "Vectorization"

    widths = properties.Property(
        dtype=tuple,
        default=(8,),
        desc="Per-dim tile widths, innermost-last; length in {1, 2, 3}.",
    )
    body_widths = properties.Property(
        dtype=tuple,
        default=(8,),
        desc="Widths of the map whose body is being widened (map_tile_widths), narrower than ``widths`` on a short dim.",
    )
    seed_lane_symbols = properties.Property(
        dtype=bool,
        default=True,
        desc="Seed one interstate symbol per lane for each gather index (step 5). A tile program reads its gather "
        "indices as an index tile, so its block-wide W planes would only be pruned again.",
    )

    def __init__(self, widths: tuple[int, ...] = (8,), seed_lane_symbols: bool = True) -> None:
        super().__init__()
        check_tile_widths("WidenAccesses", widths)
        self.widths = tuple(widths)
        self.body_widths = self.widths
        self.seed_lane_symbols = seed_lane_symbols

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Descriptors | ppl.Modifies.Memlets

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    # Step 1: classify non-transient ANs
    def _classify_non_transients(self, inner_sdfg: SDFG, iter_vars: tuple[str, ...]) -> set[str]:
        # Non-transient AN data names with >=1 non-CONSTANT adjacent edge; seed the lane-dep propagation.
        lane_dep: set[str] = set()
        # Safe: step 1 classifies only, so the whole-SDFG symbol scan is loop-invariant here.
        scan_cache: dict[int, Any] = {}
        state_defs: dict[int, dict[str, Any]] = {}
        for state in inner_sdfg.states():
            for an in state.nodes():
                if not isinstance(an, AccessNode):
                    continue
                desc = inner_sdfg.arrays.get(an.data)
                if desc is None:
                    continue
                # View (alias) and lane-indexed transient (lane axis in own shape) are widened in
                # place, not descriptor-swapped; skipping them left memlets scalar while their
                # consumers became tiles.
                if desc.transient and not isinstance(desc, dd.View):
                    if not data_is_lane_indexed(inner_sdfg, an.data, iter_vars):
                        continue
                if an.data in lane_dep:
                    continue
                sym_defs = _state_defs(inner_sdfg, state, state_defs, scan_cache)
                if any(
                    an_side_reads_lane_dependent(edge, an, inner_sdfg, state, iter_vars, sym_defs)
                    for edge in list(state.out_edges(an)) + list(state.in_edges(an))
                ):
                    lane_dep.add(an.data)
        return lane_dep

    # Step 2: widen non-transient boundary memlets
    def _widen_subset_inplace(
        self,
        sub: subsets.Subset,
        iter_vars: tuple[str, ...],
        inner_sdfg: SDFG | None = None,
        state: SDFGState | None = None,
        sym_defs: dict[str, Any] | None = None,
    ) -> subsets.Range | None:
        # Widen LINEAR/AFFINE/REPLICATE/MODULAR single-element dims of a subset.
        widths = lane_widths(self.body_widths, iter_vars)
        K = len(iter_vars)
        if sub is None:
            return None
        try:
            ranges = list(as_range(sub).ranges)
        except TypeError:  # SubsetUnion
            return None
        # Per-dim classification; skip GATHER dims (begin is an array subscript).
        per_dim_kinds = None
        if inner_sdfg is not None:
            per_dim_kinds = classify_tile_access(
                sub, iter_vars=iter_vars, inner_sdfg=inner_sdfg, state=state, sym_defs=sym_defs
            ).per_dim_kind
        modified = False
        facts = None
        for d in range(len(ranges)):
            beg, end, step = ranges[d]
            if not bool(dace.symbolic.simplify(end - beg) == 0):
                continue
            beg_syms = as_basic(dace.symbolic.SymExpr(str(beg))).free_symbols
            dominating_k = None
            for k in range(K):
                if dace.symbolic.pystr_to_symbolic(iter_vars[k]) in beg_syms:
                    dominating_k = k
                    break
            if dominating_k is None:
                continue
            # Skip GATHER dims (see docstring): widening ``idx[i]`` falsely claims contiguity.
            if per_dim_kinds is not None and d < len(per_dim_kinds) and per_dim_kinds[d] == PerDimKind.GATHER:
                continue
            w = widths[dominating_k]
            if facts is None:
                facts = inner_sdfg.facts() if inner_sdfg is not None else symbolic.Facts.none()
            lane_stride = self._lane_stride(beg, iter_vars[dominating_k], facts)
            if lane_stride is None:
                new_end, new_step = dace.symbolic.pystr_to_symbolic(f"({beg}) + {w} - 1"), step
            else:
                new_end = dace.symbolic.simplify(beg + lane_stride * w - 1)
                new_step = lane_stride
            ranges[d] = (beg, new_end, new_step)
            modified = True
        return subsets.Range(ranges) if modified else None

    @staticmethod
    def _lane_stride(beg: symbolic.SymbolicType, iter_var: str, facts: symbolic.Facts) -> symbolic.SymbolicType | None:
        # Per-lane element step of index expression ``beg`` along ``iter_var``.
        if not dace.symbolic.issymbolic(beg):
            return None
        # Resolve the iter-var INSTANCE out of ``beg`` instead of minting one from its name: a
        # fresh ``symbol(name)`` carries different sympy assumptions / dtype, so ``subs`` and
        # ``in free_symbols`` answer against the wrong object and the stride silently reads as
        # "not affine" (see the symbol-identity rule in dace/symbolic.py).
        iv = next((sym for sym in as_basic(beg).free_symbols if str(sym) == iter_var), None)
        if iv is None:
            return None
        step = dace.symbolic.simplify(beg.subs(iv, as_expr(iv) + 1) - beg)
        # A descending stride (by the facts) is left to the contiguous fallback; an unknown sign keeps the stride
        negative = symbolic.predicate_relation(symbolic.Predicate.NEGATIVE, as_basic(step))
        if any(str(sym) == iter_var for sym in as_basic(step).free_symbols) or (
            symbolic.ask(negative, facts) is symbolic.Truth.TRUE
        ):
            return None
        return step

    def _widen_non_transient_memlets(self, inner_sdfg: SDFG, name: str, iter_vars: tuple[str, ...]) -> bool:
        # Widen single-element memlets on edges incident to a non-transient AN. One symbol-definition scan
        # per body: widening keeps each subset's first element, the only part of a memlet the scan reads.
        changed = False
        scan_cache: dict[int, Any] = {}
        state_defs: dict[int, dict[str, Any]] = {}
        for inner_state in inner_sdfg.states():
            for edge in inner_state.edges():
                if edge.data is None:
                    continue
                if edge.data.data != name:
                    # A copy whose memlet names the other end keeps ``name``'s side as its other subset.
                    if edge.data.other_subset is None or not any(
                        isinstance(ep, AccessNode) and ep.data == name for ep in (edge.src, edge.dst)
                    ):
                        continue
                    defs = _state_defs(inner_sdfg, inner_state, state_defs, scan_cache)
                    new_other = self._widen_subset_inplace(
                        edge.data.other_subset, iter_vars, inner_sdfg, inner_state, defs
                    )
                    if new_other is not None:
                        edge.data.other_subset = new_other
                        changed = True
                    continue
                edge_changed = False
                defs = _state_defs(inner_sdfg, inner_state, state_defs, scan_cache)
                new_sub = self._widen_subset_inplace(edge.data.subset, iter_vars, inner_sdfg, inner_state, defs)
                if new_sub is not None:
                    edge.data.subset = new_sub
                    edge_changed = True
                new_other = self._widen_subset_inplace(edge.data.other_subset, iter_vars, inner_sdfg, inner_state, defs)
                if new_other is not None:
                    edge.data.other_subset = new_other
                    edge_changed = True
                if edge_changed:
                    if edge.data.subset is not None:
                        edge.data.volume = edge.data.subset.num_elements()
                    changed = True
        return changed

    # Step 3: propagate lane-dep through Tasklets (DFS / topological)
    @staticmethod
    def _tasklet_references_iter_var(tasklet: Tasklet, iter_vars: tuple[str, ...]) -> bool:
        # True iff ``tasklet``'s code body references any tile iter-var name.
        if tasklet.code is None:
            return False
        code_str = tasklet.code.as_string or ""
        if not code_str:
            return False
        tokens = set(re.findall(r"\b[A-Za-z_]\w*\b", code_str))
        return any(v in tokens for v in iter_vars)

    @staticmethod
    def _data_names_of_edge(edge: MultiConnectorEdge[Memlet], side: str) -> list[str]:
        # Collect all data names that ``edge`` references on ``side``.
        # An ordering edge references no data at all; its endpoint's array name is not a touch.
        if edge.data is not None and edge.data.is_empty():
            return []
        names = []
        endpoint = edge.src if side == "src" else edge.dst
        if isinstance(endpoint, AccessNode):
            names.append(endpoint.data)
        if edge.data and edge.data.data:
            names.append(edge.data.data)
        return names

    @staticmethod
    def _index_promoted_names(inner_sdfg: SDFG) -> set[str]:
        # Data names consumed as *index symbols*: appear as a free symbol in some interstate-edge assignment RHS
        # (``__sym_i_plus_offset1 = i_plus_offset1`` promotes scalar ``i_plus_offset1`` to an index symbol used in
        # subsets).
        promoted: set[str] = set()
        names = set(inner_sdfg.arrays.keys())
        for edge in inner_sdfg.all_interstate_edges():
            assigns = edge.data.assignments if edge.data is not None else {}
            for rhs in assigns.values():
                expr = dace.symbolic.pystr_to_symbolic(str(rhs))
                promoted |= {str(s) for s in expr.free_symbols} & names
        return promoted

    def staged_lane_dependent_index(
        self, inner_sdfg: SDFG, iter_vars: tuple[str, ...], nt_lane_dep: set[str]
    ) -> str | None:
        """The name of a per-lane gather index staged through a transient scalar, if any.

        The per-lane fanout (:func:`emit_per_lane_symbol_fanout`) needs the Bypass form
        ``__sym = idx[i]``: the iter-var must appear in the interstate assignment itself so lane
        ``l`` can be given ``idx[i + l]``. When the read is instead staged -- ``idx[i]`` copied
        into a scalar in one state, promoted by ``__sym = scalar`` on the edge out of it -- the
        assignment carries no iter-var, every lane resolves to the same index, and the scatter
        would write one element W times. The staging cannot be folded away either: the source is
        typically a reshape ``View``, which an interstate assignment cannot read.

        Returns the staged scalar so the caller can refuse the kernel instead of mis-lowering it.
        """
        index_symbols = self._index_promoted_names(inner_sdfg)
        if not index_symbols:
            return None
        scan_cache: dict[int, Any] = {}  # read-only query: nothing here mutates ``inner_sdfg``
        state_defs: dict[int, dict[str, Any]] = {}
        for state in inner_sdfg.states():
            for edge in state.edges():
                if not (isinstance(edge.src, AccessNode) and isinstance(edge.dst, AccessNode)):
                    continue
                if edge.dst.data not in index_symbols or edge.src.data not in nt_lane_dep:
                    continue
                desc = inner_sdfg.arrays.get(edge.dst.data)
                if desc is None or not desc.transient:
                    continue
                if an_side_reads_lane_dependent(
                    edge, edge.src, inner_sdfg, state, iter_vars, _state_defs(inner_sdfg, state, state_defs, scan_cache)
                ):
                    return edge.dst.data
        return None

    def _propagate_lane_dep(self, inner_sdfg: SDFG, iter_vars: tuple[str, ...], nt_lane_dep: set[str]) -> set[str]:
        # Forward-propagate lane-dep through Tasklets AND AN -> AN copies to a fixed point.
        lane_dep_transients: set[str] = set()
        # Index symbols (scalars promoted to symbols in subsets) are addresses,
        # not data -> stay scalar; excluded even if their tasklet uses an iter-var.
        index_symbols = self._index_promoted_names(inner_sdfg)
        # Safe for the whole fixpoint: this method only grows ``lane_dep_transients`` (or raises),
        # so no graph-derived answer below can change between rounds.
        scan_cache: dict[int, Any] = {}
        state_defs: dict[int, dict[str, Any]] = {}
        edge_lane_dep: dict[int, bool] = {}
        narrowed: dict[str, bool] = {}
        lane_indexed: dict[str, bool] = {}
        changed = True
        max_iters = 32
        while changed and max_iters > 0:
            changed = False
            max_iters -= 1
            for state in inner_sdfg.states():
                # Rule 1: AN -> AN copies.
                for edge in state.edges():
                    if edge.data is None or edge.data.data is None:
                        continue
                    if not isinstance(edge.src, AccessNode) or not isinstance(edge.dst, AccessNode):
                        continue
                    src_name = edge.src.data
                    dst_name = edge.dst.data
                    if src_name not in nt_lane_dep and src_name not in lane_dep_transients:
                        continue
                    # A constant read (``a[0]``) from a lane-dep source is identical across lanes and must stay a Scalar
                    # broadcast; propagate lane-dep only when this edge's source subset is lane-dependent. Exception: a
                    # full copy of a scalar-like lane-dep transient is per-lane and must widen with its source.
                    src_desc = inner_sdfg.arrays.get(src_name)
                    src_is_scalar_like = (
                        src_desc is not None and src_desc.transient and self.widenable(inner_sdfg, src_name)
                    )
                    if not src_is_scalar_like:
                        lane_dep_read = edge_lane_dep.get(id(edge))
                        if lane_dep_read is None:
                            lane_dep_read = an_side_reads_lane_dependent(
                                edge,
                                edge.src,
                                inner_sdfg,
                                state,
                                iter_vars,
                                _state_defs(inner_sdfg, state, state_defs, scan_cache),
                            )
                            edge_lane_dep[id(edge)] = lane_dep_read
                        if not lane_dep_read:
                            continue
                    desc = inner_sdfg.arrays.get(dst_name)
                    if desc is None or not desc.transient or isinstance(desc, dd.View):
                        continue
                    if self._accesses_bind_a_tile_var(inner_sdfg, dst_name, iter_vars, lane_indexed):
                        continue  # lane axis is in the data: step 2 widened its memlets in place
                    if dst_name in index_symbols:
                        continue  # index/address symbol -> stays scalar
                    if self._is_narrowed_constant_transient(inner_sdfg, dst_name, narrowed):
                        continue  # narrowed compile-time constant -> stays a Scalar broadcast
                    if not self.widenable(inner_sdfg, dst_name):
                        raise self._unwidenable_lane_dep_error(dst_name, desc)
                    if dst_name not in lane_dep_transients:
                        lane_dep_transients.add(dst_name)
                        changed = True
                # Rule 2: Tasklets.
                for node in state.nodes():
                    if not isinstance(node, Tasklet):
                        continue
                    is_lane_dep = self._tasklet_references_iter_var(node, iter_vars)
                    if not is_lane_dep:
                        for e in state.in_edges(node):
                            for nm in self._data_names_of_edge(e, "src"):
                                if nm in nt_lane_dep or nm in lane_dep_transients:
                                    is_lane_dep = True
                                    break
                            if is_lane_dep:
                                break
                    if not is_lane_dep:
                        continue
                    for e in state.out_edges(node):
                        for nm in self._data_names_of_edge(e, "dst"):
                            desc = inner_sdfg.arrays.get(nm)
                            if desc is None or not desc.transient or isinstance(desc, dd.View):
                                continue
                            if self._accesses_bind_a_tile_var(inner_sdfg, nm, iter_vars, lane_indexed):
                                continue  # lane axis is in the data: step 2 widened its memlets
                            if nm in index_symbols:
                                continue  # index/address symbol -> stays scalar
                            if self._is_narrowed_constant_transient(inner_sdfg, nm, narrowed):
                                continue  # narrowed compile-time constant -> stays a Scalar broadcast
                            if not self.widenable(inner_sdfg, nm):
                                raise self._unwidenable_lane_dep_error(nm, desc)
                            if nm not in lane_dep_transients:
                                lane_dep_transients.add(nm)
                                changed = True
        return lane_dep_transients

    def _lane_dep_splitting_buffers(
        self, inner_sdfg: SDFG, iter_vars: tuple[str, ...], nt_lane_dep: set[str]
    ) -> set[str]:
        # Step 3, splitting a lane-dependent buffer accessed at constant elements (a fused map's per-iteration buffer,
        # CloudSC's ``zpfplsx`` species pair) into one scalar per element when it cannot be widened as it is: each
        # element is then a per-lane temporary like any other. Only such a buffer is split, so the rest of the body
        # is exactly what it was.
        while True:
            try:
                return self._propagate_lane_dep(inner_sdfg, iter_vars, nt_lane_dep)
            except UnwidenableLaneBuffer as refusal:
                if not split_constant_indexed_buffer(inner_sdfg, refusal.name, scopes=True):
                    raise

    @staticmethod
    def _is_narrowed_constant_transient(inner_sdfg: SDFG, name: str, memo: dict[str, bool] | None = None) -> bool:
        # True iff transient ``name`` is produced SOLELY by pure compile-time constant assignments -- ``out = <numeric
        # literal>`` or a SAME-DOMAIN dtype cast ``out = TYPE(<numeric literal>)`` (fp -> fp / int -> int) with NO data
        # inputs.
        if memo is not None and name in memo:
            return memo[name]
        result = WidenAccesses._scan_narrowed_constant_transient(inner_sdfg, name)
        if memo is not None:
            memo[name] = result
        return result

    @staticmethod
    def _scan_narrowed_constant_transient(inner_sdfg: SDFG, name: str) -> bool:
        # Uncached body of :meth:`_is_narrowed_constant_transient`.
        desc = inner_sdfg.arrays.get(name)
        if desc is None:
            return False
        found_producer = False
        for state in inner_sdfg.states():
            for node in state.nodes():
                if not (isinstance(node, AccessNode) and node.data == name):
                    continue
                for edge in state.in_edges(node):
                    if not isinstance(edge.src, Tasklet):
                        return False  # a copy / lib-node producer -> not a pure constant
                    tasklet = edge.src
                    if any(e.data is not None and e.data.data is not None for e in state.in_edges(tasklet)):
                        return False  # has a DATA input -> a produced per-lane value, not a constant
                    body = tasklet.code.as_string if tasklet.code is not None else ""
                    body = body.strip().rstrip(";").strip()
                    out_conn = next(iter(tasklet.out_connectors), None)
                    if out_conn is None or not body.startswith(f"{out_conn} = "):
                        return False
                    rhs = body[len(f"{out_conn} = ") :].strip()
                    if rhs.startswith("(") and rhs.endswith(")"):
                        rhs = rhs[1:-1].strip()
                    if not is_same_domain_constant(rhs, desc.dtype):
                        return False
                    found_producer = True
        return found_producer

    # Step 4: widen lane-dep transient descriptors
    def _accesses_bind_a_tile_var(
        self, inner_sdfg: SDFG, name: str, iter_vars: tuple[str, ...], memo: dict[str, bool]
    ) -> bool:
        hit = memo.get(name)
        if hit is None:
            hit = data_is_lane_indexed(inner_sdfg, name, iter_vars)
            memo[name] = hit
        return hit

    @staticmethod
    def _is_widenable(desc: dd.Data) -> bool:
        # ``Scalar`` or any length-1 ``Array`` transient -> widenable to tile.
        if isinstance(desc, dd.Scalar):
            return True
        if isinstance(desc, dd.Array):
            shape = tuple(desc.shape)
            if not shape:
                return False
            return all(bool(dace.symbolic.simplify(s - 1) == 0) for s in shape)
        return False

    def widenable(self, inner_sdfg: SDFG, name: str) -> bool:
        """Whether the transient ``name`` widens to a tile: one value, or one float pair to a pair tile."""
        return self._is_widenable(inner_sdfg.arrays[name]) or pair_buffer(inner_sdfg, name)

    @staticmethod
    def _unwidenable_lane_dep_error(name: str, desc: dd.Data) -> NotImplementedError:
        # Build the refusal for a lane-dependent transient we cannot widen.
        return UnwidenableLaneBuffer(
            name,
            f"WidenAccesses: lane-dependent transient '{name}' has non-scalar shape "
            f"{tuple(desc.shape)}; widening a multi-element per-lane buffer to (W, ...) is "
            f"unsupported. Refusing rather than emitting an under-widened tile.",
        )

    # Step 5: seed per-lane symbols for Bypass-form gathers
    def _seed_per_lane_symbols(
        self, inner_sdfg: SDFG, iter_vars: tuple[str, ...], iter_var_ubs: dict[str, Any] | None = None
    ) -> int:
        # Seed per-lane symbols + iedge assignments (via :func:`emit_per_lane_symbol_fanout`) for every Bypass-form
        # gather memlet on a non-transient AN (begin is a bare interstate symbol from ``__sym = idx[i]``).
        widths = lane_widths(self.body_widths, iter_vars)
        seeded = 0
        # Fanout adds interstate assignments, so both caches are dropped after every success.
        scan_cache: dict[int, Any] = {}
        state_defs: dict[int, dict[str, Any]] = {}
        resolver = scopes.ScopedSymbolResolver()
        for inner_state in inner_sdfg.states():
            for an in list(inner_state.nodes()):
                if not isinstance(an, AccessNode):
                    continue
                desc = inner_sdfg.arrays.get(an.data)
                if desc is None or desc.transient:
                    continue
                for edge in list(inner_state.out_edges(an)) + list(inner_state.in_edges(an)):
                    sub = an_side_subset(edge, an, inner_sdfg, inner_state)
                    record = classify_tile_access(
                        sub,
                        iter_vars=iter_vars,
                        inner_sdfg=inner_sdfg,
                        state=inner_state,
                        sym_defs=_state_defs(inner_sdfg, inner_state, state_defs, scan_cache),
                    )
                    if not record.per_dim_kind or PerDimKind.GATHER not in record.per_dim_kind:
                        continue
                    for k, kind in enumerate(record.per_dim_kind):
                        if kind != PerDimKind.GATHER:
                            continue
                        begin_str = str(sub.ranges[k][0]).strip()
                        if re.fullmatch(r"[A-Za-z_]\w*", begin_str) is None:
                            continue
                        if (
                            emit_per_lane_symbol_fanout(
                                inner_sdfg, begin_str, iter_vars, widths, iter_var_ubs=iter_var_ubs, resolver=resolver
                            )
                            is not None
                        ):
                            seeded += 1
                            scan_cache.clear()
                            state_defs.clear()
                            resolver.invalidate_sdfg(inner_sdfg)  # fanout added SDFG symbols
        return seeded

    def _widen_transient(
        self, inner_sdfg: SDFG, name: str, to_widen: set[str], widths: tuple[int, ...] | None = None
    ) -> bool:
        # Swap descriptor to ``Array(widths)`` + rewrite touching memlets.
        desc = inner_sdfg.arrays.get(name)
        if desc is None or not desc.transient or not self.widenable(inner_sdfg, name):
            return False
        widths = self.body_widths if widths is None else widths
        # A float pair keeps its two parts after the lanes
        shape = (*widths, 2) if pair_buffer(inner_sdfg, name) else tuple(widths)
        target_subset = ", ".join(f"0:{w}" for w in shape)
        target_range = subsets.Range.from_string(target_subset)
        inner_sdfg.arrays[name] = dd.Array(
            dtype=desc.dtype,
            shape=shape,
            transient=True,
            storage=desc.storage,
        )
        for state in inner_sdfg.states():
            for edge in state.edges():
                if edge.data is None:
                    continue
                if edge.data.data == name:
                    own = "subset"
                elif edge.data.other_subset is not None and any(
                    isinstance(ep, AccessNode) and ep.data == name for ep in (edge.src, edge.dst)
                ):
                    # Which side ``subset`` describes follows the memlet orientation, not the endpoint being widened;
                    # matching on ``data`` alone skipped copies built from the other end.
                    own = "other_subset"
                else:
                    continue
                new_sub = subsets.Range(list(target_range.ranges))
                if own == "subset":
                    edge.data.subset = new_sub
                else:
                    edge.data.other_subset = new_sub
                # CRITICAL: update ``volume`` too -- codegen sizes CopyND from it, NOT
                # ``subset.num_elements()``. Stale ``volume=1`` from the Scalar memlet would copy
                # only 1 element of the W-element tile.
                edge.data.volume = new_sub.num_elements()
                # Widen the opposite side symmetrically (``a[i] -> b[0]``) unless it is a single-element WCR target
                # or broadcast source the tile folds into or reads from. Only when ``subset`` is this name's side:
                # on the flipped orientation the other side is another array's own region (``A[i]``).
                if (
                    own == "subset"
                    and edge.data.other_subset is not None
                    and self._other_endpoint_widens(edge, name, inner_sdfg, to_widen)
                ):
                    edge.data.other_subset = subsets.Range(list(target_range.ranges))
        return True

    @staticmethod
    def _other_endpoint_widens(
        edge: MultiConnectorEdge[Memlet], name: str, inner_sdfg: SDFG, to_widen: set[str]
    ) -> bool:
        # True if the endpoint of ``edge`` OPPOSITE the ``name`` side becomes a tile -- so its ``other_subset`` must
        # widen too.
        if isinstance(edge.src, AccessNode) and edge.src.data == name:
            other = edge.dst
        else:
            other = edge.src
        if not isinstance(other, AccessNode):
            return True  # non-AN endpoint (tasklet/lib node): keep symmetric widening
        other_desc = inner_sdfg.arrays.get(other.data)
        if other_desc is None:
            return True
        if other.data in to_widen:
            return True  # the other endpoint is itself being widened to a tile
        if not other_desc.transient:
            return False  # a non-transient keeps its own region, widened lane-wise in step 2
        try:
            return int(as_expr(other_desc.total_size)) != 1
        except (TypeError, ValueError):
            return True

    # Step 0: lower seeded reduction copybacks to a fold tasklet
    def _boundary_reduction_wcr(self, state: SDFGState, nsdfg_node: NestedSDFG, oc: str) -> str | None:
        # The reduction WCR lambda on the OUTER boundary of output connector ``oc``, else ``None``.
        for oe in state.out_edges(nsdfg_node):
            if oe.src_conn != oc:
                continue
            if oe.data is not None and oe.data.wcr is not None:
                return oe.data.wcr
            cur = oe.dst
            seen: set[int] = set()
            while isinstance(cur, AccessNode) and id(cur) not in seen:
                seen.add(id(cur))
                nxt = None
                for e2 in state.out_edges(cur):
                    if e2.data is not None and e2.data.wcr is not None:
                        return e2.data.wcr
                    nxt = e2.dst
                cur = nxt
        return None

    def _lower_reduction_copybacks(self, state: SDFGState, nsdfg_node: NestedSDFG, inner_sdfg: SDFG) -> int:
        # Rewrite each seeded reduction copyback ``priv[0] -> oc[0]`` (plain body-local copy into a write-only output
        # connector whose boundary carries a reduction WCR) into a ``reduce_accum`` fold tasklet ``oc = oc <op> priv``.

        rewritten = 0
        for oc in list(nsdfg_node.out_connectors):
            wcr = self._boundary_reduction_wcr(state, nsdfg_node, oc)
            if wcr is None:
                continue
            try:
                body_expr = wcr_augassign_body(wcr)
            except NotImplementedError:  # non-augmentable WCR: leave the copyback untouched
                continue
            oc_desc = inner_sdfg.arrays.get(oc)
            # A per-row reduction (``mean[j] (+)= data[i, j]``) keeps the FULL accumulator array on
            # the connector, so ``total_size`` is symbolic -- ``int()`` on it raises. Only a
            # provably single-element accumulator has a copyback to fold; anything else (symbolic
            # or genuinely larger) is left alone.
            if oc_desc is None or not _is_single_element(oc_desc.total_size):
                continue
            for ist in inner_sdfg.states():
                for edge in list(ist.edges()):
                    m = edge.data
                    if m is None or m.wcr is not None or m.subset is None:
                        continue
                    if not (isinstance(edge.dst, AccessNode) and edge.dst.data == oc and not is_read(ist, edge.dst)):
                        continue
                    if not isinstance(edge.src, AccessNode):
                        continue
                    src_desc = inner_sdfg.arrays.get(edge.src.data)
                    if src_desc is None or not src_desc.transient:
                        continue
                    if not _is_single_element(m.subset.num_elements()):  # single-element copy only
                        continue
                    self._rewrite_copyback_to_fold(ist, edge, oc, body_expr)
                    rewritten += 1
        return rewritten

    def _rewrite_copyback_to_fold(
        self, ist: SDFGState, edge: MultiConnectorEdge[Memlet], oc: str, body_expr: str
    ) -> None:
        # Replace one ``priv[0] -> oc[0]`` copyback edge with ``oc = oc <op> priv``.
        priv_node = edge.src
        # A side the memlet leaves unnamed starts at element zero
        first = subsets.Range([(0, 0, 1)])
        priv_sub = copy.deepcopy(edge.data.get_src_subset(edge, ist) or first)
        oc_sub = copy.deepcopy(edge.data.get_dst_subset(edge, ist) or first)
        tasklet = ist.add_tasklet("reduce_accum", OrderedSet(("__in1", "__in2")), {"__out"}, f"__out = {body_expr}")
        ist.add_edge(ist.add_access(oc), None, tasklet, "__in1", Memlet(data=oc, subset=copy.deepcopy(oc_sub)))
        ist.add_edge(priv_node, None, tasklet, "__in2", Memlet(data=priv_node.data, subset=priv_sub))
        ist.add_edge(tasklet, "__out", edge.dst, None, Memlet(data=oc, subset=copy.deepcopy(oc_sub)))
        ist.remove_edge(edge)

    # Driver
    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Run the unified widening over every tile-tagged body NSDFG.

        :returns: Total widenings (descriptor swaps + memlet rewrites on non-transients) across
            the SDFG, or ``None`` if zero.
        """
        widths = tile_widths_state(pipeline_results)
        total = 0
        for state, nsdfg_node, map_entry in tile_body_nsdfgs(sdfg, self.widths, strided_maps(pipeline_results)):
            map_widths = map_tile_widths(state, map_entry, self.widths, widths)
            self.body_widths = map_widths
            K = len(map_widths)
            iter_vars = tuple(map_entry.map.params[len(map_entry.map.params) - K :])
            inner_sdfg = nsdfg_node.sdfg
            # Per-iter-var inclusive ub for the lane-fanout clamp (remainder
            # safety: ``idx[i + lane]`` -> ``idx[Min(i + lane, ub)]``).
            iter_var_ubs: dict[str, Any] = {}
            for d in range(K):
                full_d = len(map_entry.map.params) - K + d
                iter_var_ubs[iter_vars[d]] = map_entry.map.range[full_d][1]
            # Step 0: lower a seeded reduction copyback (``priv[0] -> oc[0]`` into a WCR output connector) to a
            # ``reduce_accum`` tasklet before widening, so it folds into a TileReduce instead of over-widening.
            total += self._lower_reduction_copybacks(state, nsdfg_node, inner_sdfg)
            # Step 1: classify non-transients (which need lane-dep treatment).
            nt_lane_dep = self._classify_non_transients(inner_sdfg, iter_vars)
            # A per-lane gather index that only reaches its subset through a staged scalar has
            # no Bypass form to fan out, so every lane would share lane 0's index. Refuse here, before
            # this body widens; earlier bodies have already widened, so the SDFG is not rolled back.
            staged_index = self.staged_lane_dependent_index(inner_sdfg, iter_vars, nt_lane_dep)
            if staged_index is not None:
                raise VectorizeUnsupported(
                    f"gather index staged through transient scalar ``{staged_index}`` in "
                    f"{inner_sdfg.name}: the per-lane fanout needs the ``__sym = idx[i]`` form"
                )
            # Step 2: widen non-transient boundary memlets. SYMMETRIC over
            # gather/scatter edges.
            for name in sorted(nt_lane_dep):
                if self._widen_non_transient_memlets(inner_sdfg, name, iter_vars):
                    total += 1
            # Step 3: propagate lane-dep through Tasklets (fixed point).
            to_widen = self._lane_dep_splitting_buffers(inner_sdfg, iter_vars, nt_lane_dep)
            # Step 4: widen lane-dep transient descriptors.
            for name in sorted(to_widen):
                if self._widen_transient(inner_sdfg, name, to_widen, map_widths):
                    total += 1
            # Step 5: seed per-lane symbols for Bypass-form gathers. Idempotent;
            # InsertTileLoadStore/materialiser consume them. Pass per-iter-var ub
            # for the remainder OOB-clamp.
            if self.seed_lane_symbols:
                total += self._seed_per_lane_symbols(inner_sdfg, iter_vars, iter_var_ubs=iter_var_ubs)
        self.body_widths = self.widths
        # Post-conditions (always run).
        assert_invariant(
            no_memlet_dim_mismatch(sdfg), "WidenAccesses", "memlet subset and other_subset have matching dimensionality"
        )
        assert_invariant(
            lane_dep_transients_widened(sdfg, tuple(self.widths), widths),
            "WidenAccesses",
            "lane-dep transients widened to (W_0,...,W_{K-1}) or kept as Scalar bridge",
        )
        return total or None


@properties.make_properties
@transformation.explicit_cf_compatible
class PruneUnreadLaneSymbols(ppl.Pass):
    """Drop the per-lane symbols :func:`emit_per_lane_symbol_fanout` seeds, and the symbols they fan out, where no lowering
    reads them.

    A gather lowered to an index tile reads its indices with a tile load, so the ``W`` interstate assignments seeded
    for a scalar form are dead; under a BLOCK tile ``W`` is the whole block, one scalar load per lane.
    """

    CATEGORY: str = "Vectorization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, _: dict[str, Any]) -> int | None:
        removed = 0
        for nested in sdfg.all_sdfgs_recursive():
            edges = list(nested.all_interstate_edges())
            fanned = {name for edge in edges for name in edge.data.assignments if LaneIdScheme.is_lane_fanned(name)}
            if not fanned:
                continue
            unread = (fanned | {LaneIdScheme.base_of(name) for name in fanned}) - RemoveUnusedSymbols().used_symbols(
                nested
            )
            for edge in edges:
                for name in unread & edge.data.assignments.keys():
                    del edge.data.assignments[name]
                    removed += 1
            for name in unread & nested.symbols.keys():
                nested.remove_symbol(name)
        return removed or None
