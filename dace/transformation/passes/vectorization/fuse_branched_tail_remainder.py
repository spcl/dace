# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fuse a tiled main map and its remainder map into ONE map with an ``if/else`` body.

Full tile -> mask-free tile ops; else -> masked tile (``branched_masked_tail``,
GPU K=1 default) or scalar lane loop (``branched_tail``). Both bodies are
reused unchanged; only the partial tile start reaches the ``else``. K=1 only.
"""

import copy
from typing import Any

import dace
from dace import properties, symbolic
from dace.libraries.tileops.alignment import TILE_MAIN_MARKER
from dace.optionals import required
from dace.properties import CodeBlock
from dace.sdfg.nodes import MapEntry, NestedSDFG
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.symbolic import as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import scopes
from dace.transformation.passes.vectorization.split_map_for_tile_remainder import MASKED_TAIL_MARKER, SCALAR_TAIL_MARKER
from dace.transformation.passes.vectorization.utils.map_predicates import map_tile_widths, tile_widths_state

#: Tail markers this pass folds into the ``else`` arm. ``__masked_tail`` is a tile body placed as
#: is; ``__scalar_tail`` is a step-1 body that needs the lane loop around it.
_TAIL_MARKERS: tuple[str, ...] = (MASKED_TAIL_MARKER, SCALAR_TAIL_MARKER)


def connector_symbol_mapping(nsdfg: NestedSDFG, mapping: dict[str, Any]) -> dict[str, Any]:
    """Copy ``mapping`` plus identity entries for symbols the connector descriptors name."""
    result = copy.deepcopy(mapping)
    for conn in list(nsdfg.in_connectors) + list(nsdfg.out_connectors):
        for sym in sorted(str(s) for s in nsdfg.sdfg.arrays[conn].free_symbols):
            if sym not in result:
                result[sym] = symbolic.pystr_to_symbolic(sym)
    return result


@properties.make_properties
class FuseBranchedTailRemainder(ppl.Pass):
    """Fuse each ``__tile_main`` map + its ``__masked_tail`` / ``__scalar_tail`` sibling into ONE
    map with an ``if(full-tile)/else(remainder)`` ``ConditionalBlock`` body (GPU only).

    Implements the ``branched_masked_tail`` (masked ``else``) and ``branched_tail`` (scalar
    ``else``) remainder strategies."""

    CATEGORY: str = "Vectorization"

    widths = properties.ListProperty(
        element_type=int,
        default=[8],
        desc="Per-dim tile widths, innermost-last. This strategy supports K=1 (a single tiled dim).",
    )

    def __init__(self, widths: tuple[int, ...] = (8,)) -> None:
        """Build the pass.

        :param widths: Per-dim tile widths, innermost-last. Only K=1 (one tiled dim) is
            supported; the innermost width is used.
        :raises ValueError: If ``widths`` is empty.
        """
        super().__init__()
        if len(widths) != 1:
            raise ValueError(f"FuseBranchedTailRemainder supports K=1 (one tiled dim); got widths={widths!r}")
        self.widths = list(widths)

    def modifies(self) -> ppl.Modifies:
        """Pass replaces map bodies and removes the remainder scope.

        :returns: ``Nodes | States | Scopes | Symbols``.
        """
        return ppl.Modifies.Nodes | ppl.Modifies.States | ppl.Modifies.Scopes | ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        """Runs once at the end of the GPU pipeline.

        :param modified: Earlier passes' modifications (unused).
        :returns: ``False``.
        """
        return False

    @staticmethod
    def _base_label(label: str, marker: str) -> str:
        # Strip a tile-remainder marker suffix to recover the shared base label.
        return label.removesuffix(marker)

    @staticmethod
    def _tail_marker(label: str) -> str | None:
        # The remainder marker ``label`` carries, or ``None`` if it is not a fusable tail.
        return next((m for m in _TAIL_MARKERS if label.endswith(m)), None)

    @staticmethod
    def _is_split_sibling(main_entry: MapEntry, rem_entry: MapEntry) -> bool:
        # Is ``rem_entry`` the tail :class:`SplitMapForTileRemainder` peeled off ``main_entry``?
        main_ranges, rem_ranges = list(main_entry.map.range.ranges), list(rem_entry.map.range.ranges)
        if len(main_ranges) != len(rem_ranges) or not main_ranges:
            return False
        if main_entry.map.params != rem_entry.map.params:
            return False
        if any(str(a) != str(b) for a, b in zip(main_ranges[:-1], rem_ranges[:-1])):
            return False
        return symbolic.simplify(rem_ranges[-1][0] - main_ranges[-1][1] - 1) == 0

    def _find_pairs(self, state: dace.SDFGState) -> list[tuple[MapEntry, MapEntry]]:
        # Pair every top-level ``__tile_main`` map with the remainder sibling it split from.
        scope = state.scope_dict()
        mains: dict[str, list[MapEntry]] = {}
        tails: dict[str, list[MapEntry]] = {}
        for node in state.nodes():
            if not isinstance(node, MapEntry) or scope[node] is not None:
                continue  # only top-level (kernel-level) maps
            if node.map.label.endswith(TILE_MAIN_MARKER):
                mains.setdefault(self._base_label(node.map.label, TILE_MAIN_MARKER), []).append(node)
                continue
            marker = self._tail_marker(node.map.label)
            if marker is not None:
                tails.setdefault(self._base_label(node.map.label, marker), []).append(node)

        pairs: list[tuple[MapEntry, MapEntry]] = []
        for base, main_entries in mains.items():
            available = list(tails.get(base, []))
            for main_entry in main_entries:
                sibling = next((t for t in available if self._is_split_sibling(main_entry, t)), None)
                if sibling is not None:
                    available.remove(sibling)
                    pairs.append((main_entry, sibling))
        return pairs

    @staticmethod
    def _sole_body_nsdfg(state: dace.SDFGState, entry: MapEntry) -> NestedSDFG | None:
        # Return the single nested SDFG forming ``entry``'s body, or ``None`` if not that shape.
        # ``all_nodes_between`` deliberately, and it is inert here. The walk discards its whole result
        # on a body node with no out-edge, but an emptied body only ever REFUSES this predicate --
        # ``len(body) == 1`` fails on the empty list, both bodies must be recognised before anything is
        # mutated, and the pair is left as two correct un-fused maps. The refusal also matches the
        # scope-based body: a walk empties only through a dead-end node, which is either one of several
        # body nodes (``len(body) == 1`` fails again) or the sole one -- and a sole body NSDFG with no
        # out-edge writes nothing, which no ``__tile_main``/tail body does. Verified both ways on a body
        # carrying a write-only scratch scalar; see ``tile_mask_and_tail_fusion_see_write_only_sink_test.py``.
        exit_node = state.exit_node(entry)
        body = list(state.all_nodes_between(entry, required(exit_node)))
        nsdfgs = [n for n in body if isinstance(n, NestedSDFG)]
        if len(nsdfgs) == 1 and len(body) == 1:
            return nsdfgs[0]
        return None

    @staticmethod
    def _symbol_dtype(
        resolver: scopes.ScopedSymbolResolver, sdfg: dace.SDFG, sym: str, state: dace.SDFGState, node: NestedSDFG
    ) -> dace.dtypes.typeclass:
        # The dtype of an outer-scope symbol the fused body will re-declare.
        return resolver.resolve_dtype(sym, sdfg, state=state, node=node)

    def apply_pass(self, sdfg: dace.SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Fuse every ``(__tile_main, tail)`` sibling pair in the SDFG.

        :param sdfg: SDFG to transform in place.
        :param pipeline_results: Pipeline state carrying the vectorizer's per-map tile widths.
        :returns: Number of pairs fused, or ``None`` if none.
        """
        self.tile_widths = tile_widths_state(pipeline_results)
        fused = 0
        resolver = scopes.ScopedSymbolResolver()
        for sd in list(sdfg.all_sdfgs_recursive()):
            for state in list(sd.states()):
                for main_entry, rem_entry in self._find_pairs(state):
                    if self._fuse_one(resolver, sd, state, main_entry, rem_entry):
                        fused += 1
                        resolver.invalidate_state(state)  # a fuse deleted one map scope and restrided another
        return fused or None

    def _fuse_one(
        self,
        resolver: scopes.ScopedSymbolResolver,
        sd: dace.SDFG,
        state: dace.SDFGState,
        main_entry: MapEntry,
        rem_entry: MapEntry,
    ) -> bool:
        # Fuse one main-tiled + remainder pair into a single conditional-body map.
        main_exit = state.exit_node(main_entry)
        rem_exit = state.exit_node(rem_entry)
        main_nsdfg = self._sole_body_nsdfg(state, main_entry)
        rem_nsdfg = self._sole_body_nsdfg(state, rem_entry)
        if main_nsdfg is None or rem_nsdfg is None:
            return False  # not the canonical single-NSDFG body shape -> leave as two maps
        # The fused map carries the MAIN map's boundary edges, so a tail that touches an array the
        # main body does not would end up in a body with no edge feeding it. Refuse the pair (two
        # correct maps) rather than build that.
        if not (
            set(rem_nsdfg.in_connectors) <= set(main_nsdfg.in_connectors)
            and set(rem_nsdfg.out_connectors) <= set(main_nsdfg.out_connectors)
        ):
            return False

        W = map_tile_widths(state, main_entry, tuple(self.widths), self.tile_widths)[-1]
        tiled_param = main_entry.map.params[-1]
        main_ranges = list(main_entry.map.range.ranges)
        rem_ranges = list(rem_entry.map.range.ranges)
        tiled_lb = symbolic.simplify(main_ranges[-1][0])
        # The tail's innermost dim is [main_end+1 : ub : step]; ``ub`` (its inclusive end) is the
        # ORIGINAL extent's upper bound -- the clean value the fused map + branch condition reuse.
        tail_ub = symbolic.simplify(rem_ranges[-1][1])

        # Capture the main map's boundary memlets before we detach its body, keyed by the
        # nested-SDFG connector name so we can rewire them onto the fused body verbatim.
        in_edge_by_conn = {e.dst_conn: (e.src_conn, e.data) for e in state.out_edges(main_entry) if e.dst is main_nsdfg}
        out_edge_by_conn = {e.src_conn: (e.dst_conn, e.data) for e in state.in_edges(main_exit) if e.src is main_nsdfg}

        masked_tail = rem_entry.map.label.endswith(MASKED_TAIL_MARKER)
        fused_body = self._build_fused_body(
            resolver, sd, state, main_entry, main_nsdfg, rem_nsdfg, W, tiled_param, tail_ub, masked_tail
        )

        symbol_mapping = {s: symbolic.pystr_to_symbolic(s) for s in sorted(str(s) for s in fused_body.free_symbols)}
        fused_nsdfg = state.add_nested_sdfg(
            fused_body,
            inputs=copy.deepcopy(main_nsdfg.in_connectors),
            outputs=copy.deepcopy(main_nsdfg.out_connectors),
            symbol_mapping=symbol_mapping,
        )

        # Detach the two original bodies + the whole remainder scope from the state.
        state.remove_node(main_nsdfg)
        state.remove_node(rem_nsdfg)
        state.remove_node(rem_entry)
        state.remove_node(required(rem_exit))

        # Reuse the main map as the fused map, iterating the ORIGINAL element range strided by W:
        # extend the (already-original) innermost lower bound to the tail's upper bound ``ub`` so
        # the single strided map ``[lb : ub : W]`` covers the partial tile too. Same param, step W.
        new_ranges = main_ranges[:-1] + [(tiled_lb, tail_ub, symbolic.SymExpr(W))]
        main_entry.map.range = dace.subsets.Range(new_ranges)
        main_entry.map.label = self._base_label(main_entry.map.label, TILE_MAIN_MARKER)

        # Wire the fused body NSDFG under the (now fused) map, reusing the captured memlets.
        for conn, (src_conn, memlet) in in_edge_by_conn.items():
            state.add_edge(main_entry, src_conn, fused_nsdfg, conn, dace.Memlet.from_memlet(memlet))
        for conn, (dst_conn, memlet) in out_edge_by_conn.items():
            state.add_edge(fused_nsdfg, conn, main_exit, dst_conn, dace.Memlet.from_memlet(memlet))
        return True

    def _build_fused_body(
        self,
        resolver: scopes.ScopedSymbolResolver,
        sd: dace.SDFG,
        state: dace.SDFGState,
        main_entry: MapEntry,
        main_nsdfg: NestedSDFG,
        rem_nsdfg: NestedSDFG,
        W: int,
        tiled_param: str,
        tail_ub: symbolic.SymbolicType,
        masked_tail: bool,
    ) -> dace.SDFG:
        # Construct the fused-body SDFG: one ``ConditionalBlock`` over the two reused bodies.
        base = self._base_label(main_entry.map.label, TILE_MAIN_MARKER)
        body = dace.SDFG(f"{base}_fused_remainder")

        # Boundary arrays (the nested-SDFG connectors) become non-transient descriptors. Ordered
        # dedup, not a set: this is the order the arrays are declared in, hence in the emitted code.
        # A connector need not share its outer array's name (a GPU offload feeds ``x`` from ``gpu_x``), so each
        # descriptor comes from the array the connector's edge carries.
        outer_data = {e.dst_conn: e.data.data for e in state.in_edges(main_nsdfg)}
        outer_data.update({e.src_conn: e.data.data for e in state.out_edges(main_nsdfg)})
        conn_arrays = dict.fromkeys(list(main_nsdfg.in_connectors) + list(main_nsdfg.out_connectors))

        # Symbols the two reused bodies reference from the outer (fused-map) scope. Sorted per
        # mapping value, because ``free_symbols`` is an unordered sympy set and the insertion order
        # here is observable in the emitted declarations. Declared BEFORE the descriptors so
        # their shapes (e.g. ``N``) never auto-declare at the default type.
        outer_syms = dict.fromkeys(main_entry.map.params)  # every fused-map param is a body symbol
        for nsdfg in (main_nsdfg, rem_nsdfg):
            for value in nsdfg.symbol_mapping.values():
                free = symbolic.pystr_to_symbolic(str(value)).free_symbols
                outer_syms.update(dict.fromkeys(sorted(str(s) for s in free)))
        # Boundary shapes and the reused extent bound live in the outer scope too.
        for name in conn_arrays:
            outer_desc = sd.arrays[required(outer_data[name])]
            outer_syms.update(dict.fromkeys(sorted(str(s) for s in outer_desc.free_symbols)))
        outer_syms.update(dict.fromkeys(sorted(str(s) for s in symbolic.pystr_to_symbolic(str(tail_ub)).free_symbols)))
        # The reused bodies assume facts about their mapped symbols (``R > 0``): the fused body declares the same, or
        # the bodies' assumptions are not provable inside it.
        assumed: dict[str, frozenset[symbolic.Predicate]] = {}
        for nsdfg in (main_nsdfg, rem_nsdfg):
            for name, predicates in nsdfg.sdfg.symbol_repo.params.predicates.items():
                outer = str(nsdfg.symbol_mapping.get(name))
                if outer in outer_syms:
                    assumed[outer] = assumed.get(outer, frozenset()) | predicates
        for s in outer_syms:
            if s not in body.symbols:
                body.add_symbol(
                    s, self._symbol_dtype(resolver, sd, s, state, main_nsdfg), predicates=assumed.get(s, frozenset())
                )

        for name in conn_arrays:
            desc = copy.deepcopy(sd.arrays[required(outer_data[name])])
            desc.transient = False
            body.add_datadesc(name, desc)

        cond_block = ConditionalBlock(f"{base}_remainder_cond", sdfg=body)
        body.add_node(cond_block, ensure_unique_name=True)

        # if-branch: the vectorized tile body runs when the whole W-tile is inside the original
        # extent. The predicate collapses the split's inner/remainder boundary into ONE clean check
        # over the ORIGINAL extent end ``ub`` and width ``W`` -- a W-tile at start i is fully in
        # bounds iff its last lane ``i + W - 1 <= ub`` <=> ``i <= ub - W + 1`` (simplified, so the
        # emitted CUDA reads as a plain expression in N and W, not a residue of the split).
        full_cond = self._full_tile_condition(tiled_param, W, tail_ub)
        full_region = ControlFlowRegion(f"{cond_block.label}_full", sdfg=body)
        cond_block.add_branch(CodeBlock(full_cond), full_region)
        self._populate_tile_branch(body, full_region, main_nsdfg, "full_tile")

        # else-branch: either the MASKED tile body placed as is (the one partial tile reaching here
        # is exactly the tile start the peeled slab map ran, so its mask + subsets already hold, and
        # no scalar loop is emitted), or the scalar body under a Sequential loop over its lanes.
        rem_region = ControlFlowRegion(f"{cond_block.label}_remainder", sdfg=body)
        cond_block.add_branch(None, rem_region)
        if masked_tail:
            self._populate_tile_branch(body, rem_region, rem_nsdfg, "masked_tile")
        else:
            self._populate_scalar_branch(body, rem_region, rem_nsdfg, tiled_param, tail_ub)
        return body

    @staticmethod
    def _full_tile_condition(tiled_param: str, W: int, ub: symbolic.SymbolicType) -> str:
        # Clean ``if``-branch predicate: a W-tile at start ``i`` is fully inside the extent.
        bound = symbolic.simplify(as_expr(symbolic.pystr_to_symbolic(str(ub))) - W + 1)
        return f"{tiled_param} <= {symbolic.symstr(bound)}"

    @staticmethod
    def _populate_tile_branch(body: dace.SDFG, region: ControlFlowRegion, tile_nsdfg: NestedSDFG, label: str) -> None:
        # Place a reused TILE body NSDFG (mask-free main, or masked tail) into a branch state.
        st = region.add_state(label, is_start_block=True)
        node = st.add_nested_sdfg(
            tile_nsdfg.sdfg,
            inputs=copy.deepcopy(tile_nsdfg.in_connectors),
            outputs=copy.deepcopy(tile_nsdfg.out_connectors),
            symbol_mapping=connector_symbol_mapping(tile_nsdfg, tile_nsdfg.symbol_mapping),
        )
        for conn in tile_nsdfg.in_connectors:
            an = st.add_access(conn)
            st.add_edge(an, None, node, conn, dace.Memlet.from_array(conn, body.arrays[conn]))
        for conn in tile_nsdfg.out_connectors:
            an = st.add_access(conn)
            st.add_edge(node, conn, an, None, dace.Memlet.from_array(conn, body.arrays[conn]))

    @staticmethod
    def _populate_scalar_branch(
        body: dace.SDFG,
        region: ControlFlowRegion,
        rem_nsdfg: NestedSDFG,
        tiled_param: str,
        tail_ub: symbolic.SymbolicType,
    ) -> None:
        # Place the reused scalar body (remainder NSDFG) into the ``else`` branch, wrapped in a Sequential loop over
        # this partial tile's lanes ``[i : ub]`` of the innermost dim.
        st = region.add_state("scalar_tail", is_start_block=True)
        loop_var = f"__rem_{tiled_param}"
        loop_lb = symbolic.pystr_to_symbolic(tiled_param)
        me, mx = st.add_map(
            f"{region.label}_loop",
            {loop_var: dace.subsets.Range([(loop_lb, symbolic.simplify(tail_ub), 1)])},
            schedule=dace.dtypes.ScheduleType.Sequential,
        )
        # Remap the scalar body's tiled iter-symbol to this loop var; every other mapping is kept.
        sym_map = connector_symbol_mapping(rem_nsdfg, rem_nsdfg.symbol_mapping)
        sym_map[tiled_param] = symbolic.pystr_to_symbolic(loop_var)
        node = st.add_nested_sdfg(
            rem_nsdfg.sdfg,
            inputs=copy.deepcopy(rem_nsdfg.in_connectors),
            outputs=copy.deepcopy(rem_nsdfg.out_connectors),
            symbol_mapping=sym_map,
        )
        # No data edge to the entry/exit: an empty memlet keeps the node inside the scope.
        if not rem_nsdfg.in_connectors:
            st.add_nedge(me, node, dace.Memlet())
        if not rem_nsdfg.out_connectors:
            st.add_nedge(node, mx, dace.Memlet())
        for conn in rem_nsdfg.in_connectors:
            an = st.add_access(conn)
            st.add_memlet_path(an, me, node, dst_conn=conn, memlet=dace.Memlet.from_array(conn, body.arrays[conn]))
        for conn in rem_nsdfg.out_connectors:
            an = st.add_access(conn)
            st.add_memlet_path(node, mx, an, src_conn=conn, memlet=dace.Memlet.from_array(conn, body.arrays[conn]))
