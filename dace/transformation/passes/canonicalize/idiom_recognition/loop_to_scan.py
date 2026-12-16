# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Composite-body and scalar-carry scan matchers used by :class:`LiftScans`.

These are separate spellings of the scan idiom, not a separate pass. The family driver
runs them between its general scan rounds because their rewrites can expose another
array-carried or affine scan.
"""

import ast
import copy
from collections.abc import Callable
from typing import Any, NamedTuple

import dace
from dace import SDFG, dtypes, subsets, symbolic
from dace import memlet as mm
from dace.libraries.standard.nodes.scan import (
    INIT_CONNECTOR_NAME,
    INPUT_CONNECTOR_NAME,
    OUTPUT_CONNECTOR_NAME,
    Scan,
    ScanOp,
)
from dace.optionals import required
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
    is_written,
)

# Re-export the supported associative ops via :class:`ScanOp`; the matcher recognises
# the same four ops the libnode expansions cover.
from dace.sdfg.tasklet_utils import copy_input_connector, tasklet_assignment
from dace.sdfg.utils import data_in_edges, data_out_edges
from dace.symbolic import as_basic, as_expr
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.array_facts import scalar_like
from dace.transformation.passes.analysis.recurrence import (
    classify_subset,
    scan_update,
)
from dace.transformation.passes.canonicalize.idiom_recognition.candidates import (
    candidate_loops,
    index_loops,
    selected_loop_candidates,
)
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import (
    _DELTA_BUF_PREFIX,
    _SCAN_BUF_PREFIX,
    _SEED_SCALAR_PREFIX,
    _acc_used_outside_body,
    _build_subset,
    _carrier_read_edge,
    _emit_scan_nested,
    _emit_seed_add_nested,
    _find_carried_arrays,
    _find_carried_write_an,
    _lift_nonempty,
    _read_survives_rewrite,
    _resolve_input,
    _same_other_indices,
    _Scan,
    _trip,
    contiguous_scan_span,
    descend_to_content_state_candidates,
    match_carrier_slots,
)


class _CompositeBodyScan(NamedTuple):
    """Composite-body scan: carry-copy plus accumulating writes forming one prefix sum."""

    out_name: str
    scan_axis: int
    other_indices: list[Any]
    iter_start: Any
    iter_end: Any
    carry_copy_state: SDFGState
    carry_copy_tasklet: nodes.Tasklet
    carry_copy_carry_anchor: nodes.Node
    carry_copy_in_conn: str
    carry_copy_out_conn: str
    accumulate_states: list[SDFGState] = []


class _ScalarCarryScan(NamedTuple):
    """Scalar-carry prefix scan with a scalar accumulator and a per-iteration output array."""

    op: ScanOp
    acc_name: str
    out_name: str
    out_scan_axis: int
    out_offset: Any
    out_other_indices: list[Any]
    delta_name: str
    delta_scan_axis: int
    delta_offset: Any
    delta_other_indices: list[Any]
    iter_start: Any
    iter_end: Any
    body_state: SDFGState
    scan_update_tasklet: nodes.Tasklet
    acc_in_conn: str
    delta_in_conn: str
    out_conn: str
    acc_read_an: nodes.AccessNode
    acc_write_an: nodes.AccessNode
    acc_used_post_loop: bool
    #: ``out`` stores the value ``acc`` holds BEFORE the iteration's update (``out[i] = acc; acc = acc OP d[i]``):
    #: an exclusive scan seeded with ``acc``.
    exclusive: bool = False


def lift_composite_and_scalar_carries(
    sdfg: SDFG,
    pipeline_results: dict[str, Any],
    interchange_carry_with_map: bool,
    only: list[LoopRegion] | None,
) -> int:
    """Lift composite-body, scalar-carry and map-interchange scan spellings; returns how many loops were lifted."""
    count = 0
    interchanged_loop_ids = set()
    if only is not None and not only:
        return 0
    if interchange_carry_with_map:
        for loop, parent, owner in selected_loop_candidates(candidate_loops(sdfg, pipeline_results), only):
            shape = _detect_carry_loop_with_inner_map(loop)
            if shape is None:
                continue
            relocated = _rewrite_interchange_carry_with_map(shape)
            if relocated is None:
                continue
            if isinstance(relocated, LoopRegion):
                interchanged_loop_ids.add(id(relocated))
            count += 1

    for loop, parent, owner in selected_loop_candidates(index_loops(sdfg), only):
        if id(loop) in interchanged_loop_ids or loop.pinned_by:
            continue
        composite = _match_composite_body(loop, owner)
        if composite is not None:
            if _lift_nonempty(
                parent, loop, owner, lambda region: _rewrite_composite_body(region, loop, composite, owner)
            ):
                count += 1
                continue
        scalar = _match_scalar_carry(loop, owner)
        if scalar is not None:
            _lift_nonempty(parent, loop, owner, lambda region: _rewrite_scalar_carry(region, loop, scalar, owner))
            count += 1
    if count:
        propagate_memlets_sdfg(sdfg)
    return count


# Loop-interchange path for the Map-wrapped carry shape (cloudsc for_1133).
# Gated by the ``LiftScans.interchange_carry_with_map`` Property.


class _CarryMapShape(NamedTuple):
    """Outer carry loop whose body holds the carry inside a Map."""

    loop: LoopRegion  # outer carry-axis LoopRegion (e.g. jk in 1:KLEV)
    parent: ControlFlowRegion  # parent of ``loop`` (insertion site for the rewrite)
    body_state: SDFGState  # the single state inside ``loop``
    map_entry: nodes.MapEntry  # the inner Map's entry (e.g. jl in 0:KLON)
    map_exit: nodes.MapExit
    nsdfg: nodes.NestedSDFG  # the NestedSDFG node inside the Map's scope
    inner_state: SDFGState  # the single state inside ``nsdfg.sdfg``
    inner_scan: _Scan  # the scan-update info derived from inner memlets
    inner_carry_name: (
        str  # ``nsdfg.symbol_mapping`` key bound to the carry axis (may differ from ``loop.loop_variable``)
    )


def _detect_carry_loop_with_inner_map(loop: LoopRegion) -> _CarryMapShape | None:
    """Recognise a carry loop wrapped around a single Map plus NestedSDFG."""
    # 1. Unit-stride loop variable.
    if not loop.loop_variable:
        return None
    stride = loop_analysis.get_loop_stride(loop)
    if stride is None or stride != 1:
        return None
    iter_start = loop_analysis.get_init_assignment(loop)
    iter_end = loop_analysis.get_loop_end(loop)
    if iter_start is None or iter_end is None:
        return None
    parent = loop.parent_graph
    if parent is None:
        return None
    # 2. Single content state in the body.
    body_blocks = [b for b in loop.nodes() if isinstance(b, SDFGState)]
    if len(body_blocks) != 1 or any(not isinstance(b, SDFGState) for b in loop.nodes()):
        return None
    body_state: SDFGState = body_blocks[0]
    # 3. Exactly one MapEntry, one matching MapExit, and one NestedSDFG.
    map_entries = [n for n in body_state.nodes() if isinstance(n, nodes.MapEntry)]
    map_exits = [n for n in body_state.nodes() if isinstance(n, nodes.MapExit)]
    nsdfgs = [n for n in body_state.nodes() if isinstance(n, nodes.NestedSDFG)]
    if len(map_entries) != 1 or len(map_exits) != 1 or len(nsdfgs) != 1:
        return None
    map_entry, map_exit, nsdfg = map_entries[0], map_exits[0], nsdfgs[0]
    if map_exit.map is not map_entry.map:
        return None
    # The Map must be data-parallel (single iteration variable; symbolic
    # bounds are fine), and the NSDFG must live inside its scope (every
    # path NSDFG -> MapExit and MapEntry -> NSDFG).
    if not any(e.src is map_entry for e in body_state.in_edges(nsdfg)):
        return None
    if not any(e.dst is map_exit for e in body_state.out_edges(nsdfg)):
        return None
    # 4. NSDFG body has a single state.
    inner_sdfg = nsdfg.sdfg
    inner_states = list(inner_sdfg.states())
    if len(inner_states) != 1:
        return None
    inner_state = inner_states[0]
    # 5. Find the single-carrier scan-update pattern inside the inner state.
    # The inner state references the outer carry variable through the NSDFG
    # ``symbol_mapping``. Build a copy of the symbol_mapping inverse so the
    # matcher can look for the outer name's inner alias.
    inner_carry_name = None
    for inner_sym, outer_expr in nsdfg.symbol_mapping.items():
        try:
            outer_syms = {str(s) for s in symbolic.pystr_to_symbolic(str(outer_expr)).free_symbols}
        except Exception:
            outer_syms = {str(outer_expr)}
        if loop.loop_variable in outer_syms:
            inner_carry_name = inner_sym
            break
    if inner_carry_name is None:
        return None
    # 6. Find the single carrier inside the inner state via the inner alias.
    inner_carriers = _find_carried_arrays(inner_state, inner_sdfg, inner_carry_name)
    # ``_find_carried_arrays`` returns the inner descriptor names; map back to
    # outer-side names via the NSDFG's connectors. The matcher restricts to
    # connector-named arrays anyway.
    if len(inner_carriers) != 1:
        return None
    inner_carrier_name = inner_carriers[0]
    # 7. Match the scan-update pattern on the inner state using the inner alias.
    slots = match_carrier_slots(inner_carry_name, inner_sdfg, inner_state, inner_carrier_name, iter_start, iter_end)
    if not slots:
        return None
    inner_match = slots[0]
    return _CarryMapShape(
        loop=loop,
        parent=parent,
        body_state=body_state,
        map_entry=map_entry,
        map_exit=map_exit,
        nsdfg=nsdfg,
        inner_state=inner_state,
        inner_scan=inner_match,
        inner_carry_name=inner_carry_name,
    )


def _rewrite_interchange_carry_with_map(shape: _CarryMapShape) -> LoopRegion | None:
    """Interchange the carry loop inside the Map so each thread runs it sequentially."""
    parent = shape.parent
    loop = shape.loop
    nsdfg_node = shape.nsdfg
    inner_state = shape.inner_state

    # 1. Create a fresh state in the parent graph that will replace ``loop``.
    new_state = parent.add_state(label=f"{loop.label}_interchanged", is_start_block=(parent.start_block is loop))
    # Rewire interstate edges of the parent around the old LoopRegion -> new state.
    for ie in list(parent.in_edges(loop)):
        parent.add_edge(ie.src, new_state, ie.data)
        parent.remove_edge(ie)
    for oe in list(parent.out_edges(loop)):
        parent.add_edge(new_state, oe.dst, oe.data)
        parent.remove_edge(oe)
    parent.remove_node(loop)
    if parent.start_block is loop:
        parent.start_block = parent.node_id(new_state)

    # 2. Move ALL nodes and edges of the original body state (which holds
    #    the Map + AccessNodes + NSDFG) into ``new_state``.
    body_state = shape.body_state
    for n in list(body_state.nodes()):
        new_state.add_node(n)
    for e in list(body_state.edges()):
        new_state.add_edge(e.src, e.src_conn, e.dst, e.dst_conn, e.data)

    # 3. Inside the NestedSDFG, replace its single state with a new
    #    LoopRegion[carry] whose body is that same single state. This is
    #    the actual interchange: the outer carry-loop becomes the NSDFG's
    #    new top-level CFR, executed per Map thread.
    inner_sdfg = nsdfg_node.sdfg
    carry_var = loop.loop_variable
    # The matched inner alias (``shape.inner_carry_name``, from ``symbol_mapping``) can
    # differ from the outer loop variable's own name. The new LoopRegion below is always
    # named after the OUTER variable (its condition/init/update text says so); re-point
    # every inner reference at that name so the alias is not left dangling.
    if shape.inner_carry_name != carry_var:
        inner_sdfg.replace(shape.inner_carry_name, carry_var)
    # Materialise the loop's init / cond / update statements so they don't
    # share Python objects with the soon-removed outer ``LoopRegion``.
    new_inner_loop = LoopRegion(
        label=f"{carry_var}_inner_carry",
        condition_expr=copy.deepcopy(loop.loop_condition),
        loop_var=carry_var,
        initialize_expr=copy.deepcopy(loop.init_statement),
        update_expr=copy.deepcopy(loop.update_statement),
        inverted=loop.inverted,
    )
    # Move ``inner_state`` (and any other blocks the inner SDFG had) into
    # the new ``LoopRegion``. The inner SDFG already had ``inner_state`` as
    # its only state; we relocate it.
    old_inner_blocks = list(inner_sdfg.nodes())
    old_start = inner_sdfg.start_block
    # Remove inner SDFG -> add the new LoopRegion as its single block ->
    # move the old blocks into the LoopRegion.
    for blk in old_inner_blocks:
        inner_sdfg.remove_node(blk)
    inner_sdfg.add_node(new_inner_loop, is_start_block=True)
    for blk in old_inner_blocks:
        new_inner_loop.add_node(blk, is_start_block=(blk is old_start))

    # 4. The inner SDFG previously had the carry axis coming in via
    #    ``symbol_mapping``, keyed by the MATCHED inner alias (which the rename
    #    above may not have touched -- ``symbol_mapping`` lives on the outer
    #    NestedSDFG node, not inside ``inner_sdfg``). Now the carry axis is OWNED
    #    by the new inner LoopRegion (it's the loop variable), so drop the
    #    symbol_mapping entry to avoid a redundant, now-dangling binding.
    if shape.inner_carry_name in nsdfg_node.symbol_mapping:
        del nsdfg_node.symbol_mapping[shape.inner_carry_name]
    if carry_var in inner_sdfg.symbols:
        # The carry variable is now the loop's own iterator; remove it
        # from the inner SDFG's external symbol set so codegen doesn't
        # expect it as a kernel argument.
        inner_sdfg.symbol_repo.remove(carry_var)

    # 5. Clean up the (now empty) ``body_state``. We can't remove it from
    #    its parent because it's the body of the original LoopRegion which
    #    has just been removed; the orphaned reference is harmless.
    return new_inner_loop


def _walk_back_to_computation(state: SDFGState, sdfg: SDFG, src_node, carrier: str):
    """Walk back through copies to the computational tasklet or carrier read."""
    cur = src_node
    seen = set()
    incoming_edge = None  # edge whose dst is ``cur`` (or last-traversed transient)
    while True:
        if id(cur) in seen:
            return None, [], None
        seen.add(id(cur))
        if isinstance(cur, nodes.AccessNode):
            desc = sdfg.arrays.get(cur.data)
            if desc is None:
                return None, [], None
            if not desc.transient:
                # Non-transient source AccessNode. If it's the carrier itself,
                # we've reached a pure data copy from the carrier -- treat the
                # AN as the primary and the chain's last edge as the carrier
                # read whose subset determines carry-copy vs accumulate
                # classification.
                if cur.data == carrier and incoming_edge is not None:
                    return cur, [incoming_edge], incoming_edge
                return None, [], None
            ins = list(state.in_edges(cur))
            if len(ins) != 1:
                return None, [], None
            incoming_edge = ins[0]
            cur = ins[0].src
            continue
        if isinstance(cur, nodes.Tasklet):
            assign = tasklet_assignment(cur)
            if assign is None:
                return None, [], None
            rhs = assign.value
            ie = [e for e in state.in_edges(cur) if e.data is not None and not e.data.is_empty()]
            # Identity-assign: walk through it (its sole input source is the
            # next node back in the chain).
            if isinstance(rhs, ast.Name) and len(ie) == 1:
                # Stop if this identity-tasklet reads carrier directly (the
                # carry-copy case): return it as the primary so the matcher's
                # carry-copy classification handles it.
                src_name, _src_sub = _resolve_input(state, ie[0])
                if src_name == carrier:
                    return cur, ie, ie[0]
                incoming_edge = ie[0]
                cur = ie[0].src
                continue
            # Non-identity: this is the primary.
            return cur, ie, None
        return None, [], None


def _match_composite_body(loop: LoopRegion, sdfg: SDFG) -> _CompositeBodyScan | None:
    """Match a carry-copy state plus accumulating writes on one carrier."""
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None or stride != 1:
        return None
    loop_var = loop.loop_variable
    if not loop_var:
        return None
    # Per-carrier collection of write sites with their classification.
    # write_sites[carrier] = [(state, primary_tasklet, w_axis, w_others, kind, in_conn, carry_anchor, carry_read)]
    # kind: 'carry_copy' if the chain into the carrier resolves to a pure read of
    #       carrier at offset -1 (no binop -- identity assign)
    #       'accumulate'  if the chain has a binop tasklet whose carry input
    #       resolves to carrier at offset 0
    write_sites: dict[str, list] = {}
    for state in loop.states():
        # Walk backward from each non-transient AccessNode of any array that
        # has in-edges in this state. The first non-identity tasklet upstream
        # is the "primary" tasklet whose shape determines the kind.
        for an in state.data_nodes():
            if state.in_degree(an) == 0:
                continue
            desc = sdfg.arrays.get(an.data)
            if desc is None or desc.transient:
                continue
            carrier = an.data
            in_edges = list(state.in_edges(an))
            if len(in_edges) != 1:
                continue
            write_subset = in_edges[0].data.subset if in_edges[0].data is not None else None
            if write_subset is None:
                continue
            w_axis, k_w, w_others, w_coef = classify_subset(write_subset, loop_var)
            if w_axis is None or w_coef != 1 or k_w != 0:
                continue
            # Walk back: find the first BinOp tasklet upstream (the
            # computational tasklet) by traversing identity-assign tasklets and
            # transient AccessNodes. The walk stops at the first non-identity
            # tasklet OR returns None if it reaches a non-transient source.
            primary, primary_in_edges, primary_carry_in_edge = _walk_back_to_computation(
                state, sdfg, in_edges[0].src, carrier
            )
            if primary is None:
                continue
            kind = None
            in_conn = None
            carry_anchor = None
            # Special case: primary is an AccessNode (post-TTE pure data copy
            # from the carrier itself). Classify the chain's source-edge
            # subset directly.
            if isinstance(primary, nodes.AccessNode):
                if primary.data != carrier or primary_carry_in_edge is None:
                    continue
                src_subset = primary_carry_in_edge.data.subset
                if src_subset is None:
                    continue
                r_axis, k_r, r_others, r_coef = classify_subset(src_subset, loop_var)
                if r_axis == w_axis and r_coef == 1 and _same_other_indices(r_others, w_others) and k_r is not None:
                    try:
                        diff = int(as_expr(symbolic.simplify(k_w - k_r)))
                    except Exception:
                        diff = None
                    if diff == 1:
                        kind = "carry_copy_pure"
                        # No tasklet to mutate -- the rewrite must replace the
                        # AN-source with a tasklet emitting 0.
                        carry_anchor = primary_carry_in_edge.src
                if kind is not None:
                    read = _carrier_read_edge(state, sdfg, primary_carry_in_edge)
                    write_sites.setdefault(carrier, []).append(
                        (state, primary, w_axis, w_others, kind, in_conn, carry_anchor, read)
                    )
                continue
            # Parse the primary tasklet's body.
            assign = tasklet_assignment(primary)
            if assign is None:
                continue
            rhs = assign.value
            carry_read = None
            # Identity-assign primary: the chain into the carrier is a pure
            # read of carrier at SOME subset. Walk back from primary's input to
            # find the source AccessNode subset.
            if isinstance(rhs, ast.Name) and len(primary_in_edges) == 1:
                ie = primary_in_edges[0]
                src_name, src_subset = _resolve_input(state, ie)
                if src_name == carrier and src_subset is not None:
                    r_axis, k_r, r_others, r_coef = classify_subset(src_subset, loop_var)
                    if r_axis == w_axis and r_coef == 1 and _same_other_indices(r_others, w_others) and k_r is not None:
                        try:
                            diff = int(as_expr(symbolic.simplify(k_w - k_r)))
                        except Exception:
                            diff = None
                        if diff == 1:
                            kind = "carry_copy"
                            in_conn = ie.dst_conn
                            carry_anchor = ie.src
                            carry_read = ie
            # BinOp primary tasklet (the accumulate): two inputs, one is the
            # carrier at offset 0.
            update = scan_update(primary)
            if kind is None and update is not None and update.literal is None and len(primary_in_edges) == 2:
                if update.op == ScanOp.SUM:
                    for ie in primary_in_edges:
                        src_name, src_subset = _resolve_input(state, ie)
                        if src_name != carrier or src_subset is None:
                            continue
                        r_axis, k_r, r_others, r_coef = classify_subset(src_subset, loop_var)
                        if r_axis == w_axis and r_coef == 1 and _same_other_indices(r_others, w_others) and k_r == k_w:
                            kind = "accumulate"
                            carry_read = ie
                            break
            if kind is None:
                continue
            read = _carrier_read_edge(state, sdfg, carry_read)
            write_sites.setdefault(carrier, []).append(
                (state, primary, w_axis, w_others, kind, in_conn, carry_anchor, read)
            )

    # Look for a carrier with EXACTLY one carry-copy + at least one accumulate.
    for carrier, sites in write_sites.items():
        carry_copies = [s for s in sites if s[4] in ("carry_copy", "carry_copy_pure")]
        accumulates = [s for s in sites if s[4] == "accumulate"]
        if len(carry_copies) != 1 or not accumulates:
            continue
        cc_state, cc_tasklet, w_axis, w_others, _, cc_in_conn, cc_anchor, _ = carry_copies[0]
        cc_out_edges = [e for e in cc_state.out_edges(cc_tasklet) if e.data is not None and not e.data.is_empty()]
        if len(cc_out_edges) != 1:
            continue
        cc_out_conn = cc_out_edges[0].src_conn
        # Ensure every accumulate carries the SAME other_indices as the carry-copy
        # (same axis assignments). Composite bodies that write different slots
        # would need per-slot handling; out of scope.
        if not all(_same_other_indices(s[3], w_others) and s[2] == w_axis for s in accumulates):
            continue
        # The accumulates keep adding onto the slot, but into the delta buffer: its other reads would see the delta.
        if _read_survives_rewrite(loop, sdfg, {carrier}, [s[7] for s in sites]):
            continue
        return _CompositeBodyScan(
            out_name=carrier,
            scan_axis=w_axis,
            other_indices=w_others,
            iter_start=start,
            iter_end=end,
            carry_copy_state=cc_state,
            carry_copy_tasklet=cc_tasklet,
            carry_copy_carry_anchor=cc_anchor,
            carry_copy_in_conn=cc_in_conn,
            carry_copy_out_conn=cc_out_conn,
            accumulate_states=[s[0] for s in accumulates],
        )
    return None


def _rewrite_composite_body(parent: ControlFlowRegion, loop: LoopRegion, info: _CompositeBodyScan, sdfg: SDFG) -> bool:
    """Rewrite a composite body into a contiguous delta buffer plus Scan and seed-add."""

    # Determine the inner-loop variable and its range. The inner var is the
    # symbol in ``other_indices`` whose value comes from an enclosing
    # ``LoopRegion`` (the "column" loop). For cloudsc ``for_1133``,
    # ``other_indices = [(0, jl)]`` and ``jl`` is the iterator of the
    # ``for_jl`` LoopRegion that contains the carry-copy state.
    inner_info = _find_composite_inner_loop_range(info)
    if inner_info is None:
        return False
    inner_var, inner_start, inner_end = inner_info
    inner_size = symbolic.simplify(as_expr(inner_end) - as_expr(inner_start) + 1)

    out_desc = sdfg.arrays[info.out_name]
    trip = _trip(info.iter_start, info.iter_end, SymbolResolver().facts_at(parent))
    delta_buf, _ = sdfg.add_array(
        f"{_DELTA_BUF_PREFIX}{info.out_name}", [trip, inner_size], out_desc.dtype, transient=True, find_new_name=True
    )
    scan_buf, _ = sdfg.add_array(
        f"{_SCAN_BUF_PREFIX}{info.out_name}", [trip, inner_size], out_desc.dtype, transient=True, find_new_name=True
    )

    # The OUTER scan loop variable is ``loop.loop_variable`` (the matched
    # outer ``LoopRegion`` that owns the prefix-scan recurrence). The carry-
    # copy state's immediate parent_graph is typically an INNER LoopRegion
    # (e.g. ``for_jl`` in the cloudsc shape) -- walking up to the first
    # ``LoopRegion`` would land on that inner iterator instead of the outer
    # scan axis.
    outer_var = loop.loop_variable
    if not outer_var:
        return False

    # Mutate carry-copy state: write ``0`` to ``delta_buf[outer-iter_start,
    # inner-inner_start]`` instead of the carrier-copy chain.
    if not _composite_replace_carry_copy(info, delta_buf, outer_var, inner_var, inner_start):
        return False

    # Mutate each accumulate state: redirect every carrier AccessNode + memlet
    # to ``delta_buf`` with the [outer, inner] subset. The read+write at the
    # SAME carrier slot becomes read+write at the SAME delta_buf slot
    # (the accumulator semantic is preserved).
    for acc_state in info.accumulate_states:
        _composite_redirect_carrier_to_delta_buf(acc_state, info, delta_buf, outer_var, inner_var, inner_start)

    # Synthesize a ``_Scan`` info to reuse the nested-scan emit helpers. These
    # produce the [trip, inner_size] Scan + 2-D seed-add Map.
    synth = _Scan(
        op=ScanOp.SUM,
        out_name=info.out_name,
        scan_axis=info.scan_axis,
        k_w=0,
        k_r=-1,
        scan_stride=1,
        other_indices=info.other_indices,
        iter_start=info.iter_start,
        iter_end=info.iter_end,
        body_state=info.carry_copy_state,
        scan_update_tasklet=info.carry_copy_tasklet if isinstance(info.carry_copy_tasklet, nodes.Tasklet) else None,
        carry_in_conn="",
        delta_in_conn=None,
        out_conn="",
        carry_anchor=info.carry_copy_carry_anchor,
        literal_delta=None,
        coef=1,
    )

    out_edges = list(parent.out_edges(loop))
    s_scan = parent.add_state(loop.label + "_scan")
    s_apply = parent.add_state(loop.label + "_scan_apply")
    parent.add_edge(loop, s_scan, dace.InterstateEdge())
    parent.add_edge(s_scan, s_apply, dace.InterstateEdge())
    for e in out_edges:
        parent.remove_edge(e)
        parent.add_edge(s_apply, e.dst, e.data)

    _emit_scan_nested(s_scan, sdfg, synth, delta_buf, scan_buf, trip, inner_var, inner_start, inner_end)
    _emit_seed_add_nested(s_apply, sdfg, synth, scan_buf, trip, inner_var, inner_start, inner_end)
    return True


def _find_composite_inner_loop_range(info: _CompositeBodyScan):
    """Inner-loop range covering the composite carrier writes."""
    other_syms = set()
    for _axis, expr in info.other_indices:
        try:
            for s in symbolic.pystr_to_symbolic(str(expr)).free_symbols:
                other_syms.add(str(s))
        except Exception:
            pass
    cur = info.carry_copy_state.parent_graph
    while cur is not None:
        if isinstance(cur, LoopRegion) and cur.loop_variable in other_syms:
            start = loop_analysis.get_init_assignment(cur)
            end = loop_analysis.get_loop_end(cur)
            stride = loop_analysis.get_loop_stride(cur)
            if start is not None and end is not None and stride == 1:
                return cur.loop_variable, start, end
        cur = cur.parent_graph
    return None


def _composite_replace_carry_copy(
    info: _CompositeBodyScan, delta_buf: str, outer_var: str, inner_var: str, inner_start: Any
) -> bool:
    """Replace the carry copy with a zero emit into the delta buffer."""
    state = info.carry_copy_state
    write_an = _find_carried_write_an(state, info.out_name)
    if write_an is None:
        return False
    # Shared-carrier-chain refusal: the cloudsc ``for_1133`` two-carrier
    # shape chains ``pfsqlf[jk-1] -> pfsqlf_index -> pfsqlf[jk] (written) ->
    # pfsqrf_slice -> pfsqrf[jk]``. The just-written carrier feeds the
    # sibling carrier's slice via an outgoing edge. Removing ``write_an``
    # via the prune walk below would sever the edge, leaving the sibling's
    # slice transient with ``in_degree == 0`` while still read by the
    # sibling write -- silent garbage on the second carrier. The
    # carry-copy state should terminate at ``write_an`` with NO downstream
    # consumers in the same state; downstream consumption happens in a
    # subsequent state (e.g. the inner accumulate LoopRegion). Any
    # outgoing edge from ``write_an`` here signals a sibling-chain hazard
    # and we refuse the lift.
    if state.out_degree(write_an) > 0:
        return False
    write_in_edges = list(state.in_edges(write_an))
    if len(write_in_edges) != 1:
        return False
    write_in = write_in_edges[0]
    state.remove_edge(write_in)
    # Sever the carry-read chain. Walk back through transients pruning
    # nodes that become orphaned.
    src = write_in.src
    if isinstance(src, nodes.Tasklet):
        state.remove_node(src)  # the removal cascades to everything feeding the tasklet
    while isinstance(src, nodes.AccessNode):
        if state.out_degree(src) > 0:
            break
        ins = list(state.in_edges(src))
        next_src = ins[0].src if len(ins) == 1 else None
        for ie in ins:
            state.remove_edge(ie)
        state.remove_node(src)
        src = next_src
    # Remove the original write AN entirely; we'll add a fresh delta_buf AN.
    state.remove_node(write_an)
    # Insert ``0``-emit tasklet writing delta_buf at [outer_idx, inner_idx].
    outer_idx = symbolic.simplify(symbolic.pystr_to_symbolic(outer_var) - info.iter_start)
    inner_idx = symbolic.simplify(symbolic.pystr_to_symbolic(inner_var) - inner_start)
    zero_t = state.add_tasklet(state.label + "_zero", inputs=set(), outputs={"_o"}, code="_o = 0")
    db_an = state.add_write(delta_buf)
    state.add_edge(
        zero_t,
        "_o",
        db_an,
        None,
        mm.Memlet(data=delta_buf, subset=subsets.Range([(outer_idx, outer_idx, 1), (inner_idx, inner_idx, 1)])),
    )
    return True


def _composite_redirect_carrier_to_delta_buf(
    state: SDFGState,
    info: _CompositeBodyScan,
    delta_buf: str,
    outer_var: str,
    inner_var: str,
    inner_start: Any,
):
    """Retarget carrier accesses to the delta buffer."""
    outer_idx = symbolic.simplify(symbolic.pystr_to_symbolic(outer_var) - info.iter_start)
    inner_idx = symbolic.simplify(symbolic.pystr_to_symbolic(inner_var) - inner_start)
    new_subset = subsets.Range([(outer_idx, outer_idx, 1), (inner_idx, inner_idx, 1)])
    carrier_ans = [n for n in list(state.nodes()) if isinstance(n, nodes.AccessNode) and n.data == info.out_name]
    for an in carrier_ans:
        # Create the fresh delta_buf AN to replace this carrier endpoint.
        new_an = state.add_access(delta_buf)
        # Move every in-edge to the new AN with a re-subset memlet.
        for e in list(state.in_edges(an)):
            state.remove_edge(e)
            state.add_edge(e.src, e.src_conn, new_an, None, mm.Memlet(data=delta_buf, subset=copy.deepcopy(new_subset)))
        # Move every out-edge from the new AN with a re-subset memlet.
        for e in list(state.out_edges(an)):
            state.remove_edge(e)
            state.add_edge(new_an, None, e.dst, e.dst_conn, mm.Memlet(data=delta_buf, subset=copy.deepcopy(new_subset)))
        state.remove_node(an)


def _match_scalar_carry(loop: LoopRegion, sdfg: SDFG) -> _ScalarCarryScan | None:
    """Match a scalar-accumulator prefix scan with a per-iteration output write."""
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None or stride != 1:
        return None

    candidates = descend_to_content_state_candidates(loop)
    state, inner_loop = candidates[0] if candidates else (None, None)
    if state is None or inner_loop is not None or state.parent_graph is not loop:
        return None  # v1 keeps narrow on flat bodies; nested-scalar-carry is a follow-up.
    for n in state.nodes():
        if not isinstance(n, (nodes.Tasklet, nodes.AccessNode)):
            return None

    loop_var = loop.loop_variable

    # 1. Find a transient scalar accumulator with the RMW shape.
    candidates: list[_ScalarCarryScan] = []
    for acc_name in _find_scalar_carry_candidates(state, sdfg):
        m = _match_one_scalar_carry(loop, sdfg, state, acc_name, start, end, loop_var)
        if m is not None:
            candidates.append(m)
    if len(candidates) != 1:
        return None
    info = candidates[0]

    # 2. Body must not write any non-transient array other than ``info.out_name``. The rewrite drops the loop, so a
    # transient it fills besides the scan is lost too, unless nothing reads it afterwards.
    for n in state.data_nodes():
        if state.in_degree(n) == 0 or n.data in (info.acc_name, info.out_name):
            continue
        desc = sdfg.arrays.get(n.data)
        if desc is None or not desc.transient or _acc_used_outside_body(sdfg, n.data, state):
            return None
    return info


def _find_scalar_carry_candidates(state: SDFGState, sdfg: SDFG) -> list[str]:
    """Transient scalars read and written as candidate accumulators."""
    candidates: set = set()
    reads: set = set()
    writes: set = set()
    for n in state.data_nodes():
        desc = sdfg.arrays.get(n.data)
        if desc is None or not desc.transient:
            continue
        is_scalar = scalar_like(desc)
        if not is_scalar:
            continue
        candidates.add(n.data)
        if is_written(state, n):
            writes.add(n.data)
        if state.out_degree(n) > 0:
            reads.add(n.data)
    return sorted(candidates & reads & writes)


def _match_one_scalar_carry(
    loop: LoopRegion, sdfg: SDFG, state: SDFGState, acc_name: str, iter_start: Any, iter_end: Any, loop_var: str
) -> _ScalarCarryScan | None:
    """Match one scalar accumulator with its delta gather and output write."""
    # Locate the unique READ AN (in_degree == 0, out_degree > 0) and unique WRITE
    # AN (in_degree > 0, out_degree > 0 -- the write AN also feeds the per-iter
    # output, so out_degree must be > 0; pure sink ANs are not the target shape).
    read_an: nodes.AccessNode | None = None
    write_an: nodes.AccessNode | None = None
    sink_an: nodes.AccessNode | None = None
    for n in state.data_nodes():
        if n.data != acc_name:
            continue
        in_d, out_d = state.in_degree(n), state.out_degree(n)
        if in_d == 0 and out_d > 0:
            if read_an is not None:
                return None
            read_an = n
        elif in_d > 0 and out_d > 0:
            if write_an is not None:
                return None
            write_an = n
        elif in_d > 0 and out_d == 0:
            # Pure sink AN: the post-RMW value feeds no output. A scan only when the PRE-RMW value does (exclusive);
            # otherwise a plain reduction, LoopToReduce's job.
            if sink_an is not None:
                return None
            sink_an = n
        # in_d == 0 and out_d == 0 -- isolated AN, ignore.
    exclusive = write_an is None and sink_an is not None
    if exclusive:
        write_an = sink_an
    elif sink_an is not None:
        return None
    if read_an is None or write_an is None:
        return None

    # Walk back from the WRITE AN through copy chain to find the RMW tasklet.
    tasklet, acc_in_conn, delta_in_conn, out_conn, op = _trace_back_to_rmw_tasklet(state, write_an, acc_name)
    if tasklet is None or acc_in_conn is None or delta_in_conn is None or out_conn is None or op is None:
        return None

    # The acc_in_conn's source must trace back (through copies) to the READ AN.
    acc_in_edges = [e for e in state.in_edges(tasklet) if e.dst_conn == acc_in_conn]
    if len(acc_in_edges) != 1:
        return None
    if not trace_copy_chain(state, acc_in_edges[0].src, lambda node: node is read_an):
        return None

    # The delta_in_conn's source must trace back to a per-iter gather of a
    # non-transient array at offset ``delta[loop_var + d', ...]``.
    delta_in_edges = [e for e in state.in_edges(tasklet) if e.dst_conn == delta_in_conn]
    if len(delta_in_edges) != 1:
        return None
    delta_info = _resolve_per_iter_gather(state, delta_in_edges[0], sdfg, loop_var)
    if delta_info is None:
        return None
    delta_name, delta_axis, delta_offset, delta_others = delta_info
    if delta_others is None:
        return None

    # The WRITE AN's out-edges feed exactly one per-iter array write; for an exclusive scan the READ AN's do, besides
    # the edge into the update.
    if exclusive:
        write_out_edges = [
            e for e in state.out_edges(read_an) if not e.data.is_empty() and not _feeds(state, e.dst, tasklet)
        ]
    else:
        write_out_edges = list(state.out_edges(write_an))
    if len(write_out_edges) != 1:
        return None
    out_info = _resolve_per_iter_write(state, write_out_edges[0], sdfg, loop_var)
    if out_info is None:
        return None
    out_name, out_axis, out_offset, out_others = out_info
    if delta_name == out_name:
        # In place: the scan reads the array as it was before the loop, so no iteration may read a slot an earlier one
        # (or, exclusively, the same one) has stored to. ``delta_axis``/``delta_others`` say which slots those are.
        ahead = symbolic.simplify(delta_offset - out_offset)
        if (
            delta_axis != out_axis
            or not _same_other_indices(delta_others, out_others)
            or not as_basic(ahead).is_Integer
            or int(as_expr(ahead)) < (1 if exclusive else 0)
        ):
            return None

    # Check if ``acc`` is read outside this loop's body (any other state of any
    # nested SDFG, or any interstate edge condition/assignments). When true the
    # rewrite emits a post-loop writeback to preserve the final value.
    acc_used_post_loop = _acc_used_outside_body(sdfg, acc_name, state) or _repeated_by_a_loop(loop)

    return _ScalarCarryScan(
        op=op,
        acc_name=acc_name,
        out_name=out_name,
        out_scan_axis=out_axis,
        out_offset=out_offset,
        out_other_indices=out_others,
        delta_name=delta_name,
        delta_scan_axis=delta_axis,
        delta_offset=delta_offset,
        delta_other_indices=delta_others,
        iter_start=iter_start,
        iter_end=iter_end,
        body_state=state,
        scan_update_tasklet=tasklet,
        acc_in_conn=acc_in_conn,
        delta_in_conn=delta_in_conn,
        out_conn=out_conn,
        acc_read_an=read_an,
        acc_write_an=write_an,
        acc_used_post_loop=acc_used_post_loop,
        exclusive=exclusive,
    )


def _trace_back_to_rmw_tasklet(state: SDFGState, write_an: nodes.AccessNode, acc_name: str):
    """Read-modify-write tasklet behind a scalar accumulator write."""
    ins = list(state.in_edges(write_an))
    if len(ins) != 1:
        return None, None, None, None, None
    src = ins[0].src
    # Optional one-hop intermediate transient scalar AN.
    if isinstance(src, nodes.AccessNode):
        sub_ins = list(state.in_edges(src))
        if len(sub_ins) != 1 or state.out_degree(src) != 1:
            return None, None, None, None, None
        src = sub_ins[0].src
    if not isinstance(src, nodes.Tasklet):
        return None, None, None, None, None
    tasklet = src

    # The tasklet body: ``__out = __acc OP __delta`` (or ``op(a, b)`` call)
    update = scan_update(tasklet)
    if update is None or update.literal is not None:
        return None, None, None, None, None
    out_conn, op = update.out_conn, update.op

    # Identify which input connector is the accumulator by tracing each input
    # edge's source back: the one whose source AN is ``acc_name`` is __acc.
    in_data_edges = [e for e in state.in_edges(tasklet) if e.data is not None and not e.data.is_empty()]
    if len(in_data_edges) != 2:
        return None, None, None, None, None
    acc_conn: str | None = None
    delta_conn: str | None = None
    for e in in_data_edges:
        if trace_copy_chain(state, e.src, lambda node: isinstance(node, nodes.AccessNode) and node.data == acc_name):
            if acc_conn is not None:
                return None, None, None, None, None
            acc_conn = e.dst_conn
        else:
            delta_conn = e.dst_conn
    if acc_conn is None or delta_conn is None:
        return None, None, None, None, None
    if {acc_conn, delta_conn} != set(update.operands):
        return None, None, None, None, None
    return tasklet, acc_conn, delta_conn, out_conn, op


def _feeds(state: SDFGState, node, target) -> bool:
    """Whether ``node`` is ``target`` or reaches it along copies (access nodes and copy tasklets)."""
    seen = set()
    while node not in seen:
        seen.add(node)
        if node is target:
            return True
        if not (isinstance(node, nodes.AccessNode) or _identity_input(state, node) is not None):
            return False
        outs = data_out_edges(state, node)
        if len(outs) != 1:
            return False
        node = outs[0].dst
    return False


def _identity_input(state: SDFGState, node: Any) -> Any:
    """The one data edge into ``node`` when it is a copy tasklet (``out = in``), else ``None``."""
    if not isinstance(node, nodes.Tasklet) or len(node.out_connectors) != 1 or len(node.in_connectors) != 1:
        return None
    ins = [e for e in state.in_edges(node) if e.data is not None and not e.data.is_empty()]
    if len(ins) != 1:
        return None
    copied = copy_input_connector(node)
    return ins[0] if copied is not None and copied == ins[0].dst_conn else None


def trace_copy_chain(state: SDFGState, src: Any, matches: Callable[[Any], bool]) -> bool:
    """Whether ``src`` satisfies ``matches`` directly or via single-input AccessNode / copy-tasklet hops."""
    cur = src
    seen: set[Any] = set()
    while cur not in seen:
        seen.add(cur)
        if matches(cur):
            return True
        if isinstance(cur, nodes.AccessNode):
            ins = list(state.in_edges(cur))
            if len(ins) != 1:
                return False
            cur = ins[0].src
            continue
        copied = _identity_input(state, cur)
        if copied is None:
            return False
        cur = copied.src
    return False


def _resolve_per_iter_gather(state: SDFGState, edge, sdfg: SDFG, loop_var: str):
    """Per-iteration gather array and offsets behind a delta edge."""
    cur = edge.src
    last_edge = edge
    seen = set()
    while cur not in seen:
        seen.add(cur)
        if not isinstance(cur, nodes.AccessNode):
            copied = _identity_input(state, cur)
            if copied is None:
                return None
            last_edge = copied
            cur = copied.src
            continue
        desc = sdfg.arrays.get(cur.data)
        if desc is None:
            return None
        # A transient the body only reads is as good a source as an argument
        read_only = state.in_degree(cur) == 0 and not any(
            dn.data == cur.data and is_written(state, dn) for dn in state.data_nodes()
        )
        if not desc.transient or (read_only and classify_subset(last_edge.data.subset, loop_var)[0] is not None):
            # Reached the non-transient source. The array-level gather subset
            # is on ``last_edge`` (the most recent edge we traversed: it goes
            # from this source AN to the first transient intermediate; its
            # memlet's ``data`` is the source array's name).
            sub = last_edge.data.subset if last_edge.data is not None else None
            if sub is None or required(last_edge.data).data != cur.data:
                # Fall back: check the AN's out-edge (chain start) for the
                # case where the chain has zero transient hops -- the tasklet
                # reads directly from the non-transient.
                sub = last_edge.data.subset if last_edge.data is not None else None
                if sub is None:
                    return None
            scan_axis, offset, others, coef = classify_subset(sub, loop_var)
            if scan_axis is None or coef != 1:
                return None
            return cur.data, scan_axis, offset, others
        ins = data_in_edges(state, cur)
        if len(ins) != 1:
            return None
        last_edge = ins[0]
        cur = last_edge.src
    return None


def _resolve_per_iter_write(state: SDFGState, edge, sdfg: SDFG, loop_var: str):
    """Per-iteration output array and offsets fed by an accumulator write."""
    cur_edge = edge
    seen = set()
    while True:
        dst = cur_edge.dst
        if dst in seen:
            return None
        seen.add(dst)
        if isinstance(dst, nodes.AccessNode):
            desc = sdfg.arrays.get(dst.data)
            if desc is None:
                return None
            if not desc.transient:
                sub = cur_edge.data.subset
                if sub is None:
                    return None
                scan_axis, offset, others, coef = classify_subset(sub, loop_var)
                if scan_axis is None or coef != 1:
                    return None
                return dst.data, scan_axis, offset, others
            # passthrough transient: continue along the unique out-edge.
            if state.out_degree(dst) != 1:
                return None
            cur_edge = list(state.out_edges(dst))[0]
            continue
        if _identity_input(state, dst) is None or state.out_degree(dst) != 1:
            return None
        cur_edge = list(state.out_edges(dst))[0]


def _repeated_by_a_loop(loop: LoopRegion) -> bool:
    """Whether a loop around ``loop`` runs it again: its next run reads what this one left in the accumulator."""
    parent = loop.parent_graph
    while parent is not None and not isinstance(parent, LoopRegion):
        parent = parent.parent_graph
    return parent is not None


def _rewrite_scalar_carry(parent: ControlFlowRegion, loop: LoopRegion, info: _ScalarCarryScan, sdfg: SDFG):
    """Rewrite a scalar carry into delta-build plus Scan plus output write."""

    out_desc = sdfg.arrays[info.out_name]
    delta_desc = sdfg.arrays[info.delta_name]
    acc_desc = sdfg.arrays[info.acc_name]
    trip = _trip(info.iter_start, info.iter_end, SymbolResolver().facts_at(parent))

    # Staging elision. The delta build and the out-write are PURE COPIES whenever the delta source
    # and the output already ARE the contiguous 1-D runs the libnode's connectors want, and
    # materialising them costs four extra DRAM streams around a scan whose own traffic is 1R + 1W.
    # On a bandwidth-bound kernel that is the entire runtime -- s3112 measured 0.41x of the
    # sequential loop at LEN_1D = 8257536, where ``scan.hpp``'s own numbers put the best possible
    # scan at 1.3x, so no scan kernel can recover it and only dropping the copies can.
    in_span = contiguous_scan_span(
        delta_desc,
        info.delta_scan_axis,
        info.delta_other_indices,
        symbolic.simplify(info.iter_start + info.delta_offset),
        trip,
    )
    if delta_desc.dtype != out_desc.dtype:
        in_span = None  # the copy also CONVERTS: the buffer carries the output dtype, the source does not
    out_span = contiguous_scan_span(
        out_desc, info.out_scan_axis, info.out_other_indices, symbolic.simplify(info.iter_start + info.out_offset), trip
    )
    if info.exclusive:
        # A single exclusive chain seeds from the op's identity (``Scan``'s contract), so the seed is added on the
        # way to the output.
        out_span = None
    if in_span is not None and out_span is not None and info.delta_name == info.out_name:
        # Aliased delta and output keep one buffer: the blocked scan folds and then writes the same
        # block, so reading straight out of the array it is writing is not a shape scan.hpp promises.
        in_span = None

    delta_buf = None
    if in_span is None:
        delta_buf, _ = sdfg.add_array(
            f"{_DELTA_BUF_PREFIX}{info.out_name}", [trip], out_desc.dtype, transient=True, find_new_name=True
        )
        in_span = subsets.Range([(0, trip - 1, 1)])
    scan_buf = None
    if out_span is None:
        scan_buf, _ = sdfg.add_array(
            f"{_SCAN_BUF_PREFIX}{info.out_name}", [trip], out_desc.dtype, transient=True, find_new_name=True
        )
        out_span = subsets.Range([(0, trip - 1, 1)])

    in_edges = list(parent.in_edges(loop))
    out_edges = list(parent.out_edges(loop))
    is_start = parent.start_block is loop
    s_scan = parent.add_state(loop.label + "_scan_op")
    head_state = s_scan
    if delta_buf is not None:
        s_build = parent.add_state(loop.label + "_scan_build")
        parent.add_edge(s_build, s_scan, dace.InterstateEdge())
        head_state = s_build
    tail_state = s_scan
    if scan_buf is not None:
        s_write = parent.add_state(loop.label + "_scan_write")
        parent.add_edge(s_scan, s_write, dace.InterstateEdge())
        tail_state = s_write
    if info.acc_used_post_loop and loop_analysis._provably_le(1, trip, SymbolResolver().facts_at(parent)):
        s_acc_post = parent.add_state(loop.label + "_scan_acc_post")
        parent.add_edge(tail_state, s_acc_post, dace.InterstateEdge())
        tail_state = s_acc_post
    elif info.acc_used_post_loop:
        # A loop that may not run leaves the accumulator at its seed
        ran = ConditionalBlock(loop.label + "_scan_acc_post_ran", sdfg=sdfg, parent=parent)
        parent.add_node(ran)
        parent.add_edge(tail_state, ran, dace.InterstateEdge())
        branch = ControlFlowRegion(loop.label + "_scan_acc_post_branch", sdfg=sdfg, parent=ran)
        ran.add_branch(CodeBlock(f"({symbolic.symstr(trip)}) > 0"), branch)
        s_acc_post = branch.add_state(loop.label + "_scan_acc_post", is_start_block=True)
        tail_state = ran
    # Reroute predecessors of the loop to ``s_build`` and successors of the
    # loop from ``tail_state`` BEFORE removing the loop node; otherwise the
    # new states would be unreachable / dangling.
    #
    # ``e.data`` is the original :class:`InterstateEdge` object -- passing it
    # through ``add_edge`` preserves any iedge assignments (the symbol
    # bindings the pipeline cascades onto loop boundary edges) verbatim.
    # Conditions are intentionally not duplicated -- canonicalize pipeline
    # callers run after structural cleanup, which strips any non-trivial
    # condition off loop-boundary iedges.
    for e in in_edges:
        parent.remove_edge(e)
        parent.add_edge(e.src, head_state, e.data)
    for e in out_edges:
        parent.remove_edge(e)
        parent.add_edge(tail_state, e.dst, e.data)

    if delta_buf is not None:
        _emit_scalar_carry_delta_build(s_build, sdfg, info, delta_buf)
    _emit_scalar_carry_scan(
        s_scan, sdfg, info, delta_buf or info.delta_name, in_span, scan_buf or info.out_name, out_span
    )
    if scan_buf is not None:
        _emit_scalar_carry_out_write(s_write, sdfg, info, scan_buf, trip)
    if info.acc_used_post_loop:
        # The final running value is the LAST element the scan wrote, wherever it landed. An exclusive scan's last
        # output (seed included) precedes the last update, which the writeback applies.
        if info.exclusive:
            out_desc = sdfg.arrays[info.out_name]
            final = symbolic.simplify(info.iter_end + info.out_offset)
            last_out = _build_subset(out_desc, info.out_scan_axis, final, info.out_other_indices)
            last_delta = symbolic.simplify(in_span[0][1])
            _emit_scalar_carry_acc_post(
                s_acc_post, info, info.out_name, last_out, delta_buf or info.delta_name, last_delta
            )
        else:
            last = symbolic.simplify(out_span[0][1])
            _emit_scalar_carry_acc_post(s_acc_post, info, scan_buf or info.out_name, subsets.Range([(last, last, 1)]))

    # Remove the original loop now that its semantics are captured by the new states.
    parent.remove_node(loop)
    if is_start:
        parent.start_block = parent.node_id(head_state)


#: The combine of two values under each scalar op, as tasklet code.
_SCAN_OP_TO_EXPR = {
    ScanOp.SUM: "{a} + {b}",
    ScanOp.PRODUCT: "{a} * {b}",
    ScanOp.MIN: "min({a}, {b})",
    ScanOp.MAX: "max({a}, {b})",
}


def _emit_scalar_carry_delta_build(state: SDFGState, sdfg: SDFG, info: _ScalarCarryScan, delta_buf: str):
    """Map ``_i`` over ``[0, trip)`` copying
    ``delta[iter_start + _i + delta_offset, ...]`` into ``delta_buf[_i]``."""
    trip = _trip(info.iter_start, info.iter_end, sdfg.facts())
    delta_desc = sdfg.arrays[info.delta_name]
    _i = symbolic.pystr_to_symbolic("_i")
    delta_axis_expr = symbolic.simplify(info.iter_start + _i + info.delta_offset)
    delta_subset = _build_subset(delta_desc, info.delta_scan_axis, delta_axis_expr, info.delta_other_indices)
    state.add_mapped_tasklet(
        f"{state.label}_tasklet",
        {"_i": f"0:{trip}"},
        {"__d": mm.Memlet(data=info.delta_name, subset=delta_subset)},
        "__o = __d",
        {"__o": mm.Memlet(data=delta_buf, subset=subsets.Range([(_i, _i, 1)]))},
        external_edges=True,
    )


def _emit_scalar_carry_scan(
    state: SDFGState,
    sdfg: SDFG,
    info: _ScalarCarryScan,
    in_name: str,
    in_span: subsets.Range,
    out_name: str,
    out_span: subsets.Range,
):
    """Scan with the accumulator seed wired in."""
    node = Scan(name=f"{state.label}_op", op=info.op, exclusive=info.exclusive)
    state.add_node(node)
    delta_read = state.add_read(in_name)
    scan_write = state.add_write(out_name)
    state.add_edge(delta_read, None, node, INPUT_CONNECTOR_NAME, mm.Memlet(data=in_name, subset=copy.deepcopy(in_span)))
    state.add_edge(
        node, OUTPUT_CONNECTOR_NAME, scan_write, None, mm.Memlet(data=out_name, subset=copy.deepcopy(out_span))
    )
    if info.exclusive:
        return
    node.add_in_connector(INIT_CONNECTOR_NAME)
    acc_desc = sdfg.arrays[info.acc_name]
    seed_name, _ = sdfg.add_scalar(
        f"{_SEED_SCALAR_PREFIX}{info.out_name}", acc_desc.dtype, transient=True, find_new_name=True
    )
    acc_read = state.add_read(info.acc_name)
    seed_an = state.add_access(seed_name)

    state.add_edge(
        acc_read,
        None,
        seed_an,
        None,
        mm.Memlet(data=info.acc_name, subset=subsets.Range([(0, 0, 1)]), other_subset=subsets.Range([(0, 0, 1)])),
    )
    state.add_edge(
        seed_an, None, node, INIT_CONNECTOR_NAME, mm.Memlet(data=seed_name, subset=subsets.Range([(0, 0, 1)]))
    )


def _emit_scalar_carry_out_write(state: SDFGState, sdfg: SDFG, info: _ScalarCarryScan, scan_buf: str, trip: Any):
    """Map ``_i`` over ``[0, trip)`` copying ``scan_buf[_i]`` into
    ``out[iter_start + _i + out_offset, ...]``."""
    out_desc = sdfg.arrays[info.out_name]
    _i = symbolic.pystr_to_symbolic("_i")
    out_axis_expr = symbolic.simplify(info.iter_start + _i + info.out_offset)
    out_subset = _build_subset(out_desc, info.out_scan_axis, out_axis_expr, info.out_other_indices)
    inputs = {"__v": mm.Memlet(data=scan_buf, subset=subsets.Range([(_i, _i, 1)]))}
    code = "__o = __v"
    if info.exclusive:
        # The scan ran unseeded; the accumulator's value on entry is its seed
        inputs["__s"] = mm.Memlet(data=info.acc_name, subset=subsets.Range([(0, 0, 1)]))
        code = f"__o = {_SCAN_OP_TO_EXPR[info.op].format(a='__s', b='__v')}"
    state.add_mapped_tasklet(
        f"{state.label}_tasklet",
        {"_i": f"0:{trip}"},
        inputs,
        code,
        {"__o": mm.Memlet(data=info.out_name, subset=out_subset)},
        external_edges=True,
    )


def _emit_scalar_carry_acc_post(
    state: SDFGState,
    info: _ScalarCarryScan,
    scan_name: str,
    last: subsets.Range,
    delta_name: str | None = None,
    last_delta: Any = None,
):
    """Write back the final accumulator value when it is read downstream."""
    scan_read = state.add_read(scan_name)
    acc_write = state.add_write(info.acc_name)
    inputs = {"__v"} if last_delta is None else {"__v", "__d"}
    code = "__o = __v" if last_delta is None else f"__o = {_SCAN_OP_TO_EXPR[info.op].format(a='__v', b='__d')}"
    t = state.add_tasklet(
        name=f"{state.label}_writeback",
        inputs=inputs,
        outputs={"__o"},
        code=code,
        language=dtypes.Language.Python,
    )
    if last_delta is not None:
        state.add_edge(
            state.add_read(delta_name),
            None,
            t,
            "__d",
            mm.Memlet(data=delta_name, subset=subsets.Range([(last_delta, last_delta, 1)])),
        )
    state.add_edge(scan_read, None, t, "__v", mm.Memlet(data=scan_name, subset=copy.deepcopy(last)))
    state.add_edge(t, "__o", acc_write, None, mm.Memlet(data=info.acc_name, subset=subsets.Range([(0, 0, 1)])))


# AFFINE (first-order linear) recurrence: ``out[i + k_w] = c(i) * out[i + k_w - 1] + d(i)``
# Everything above lifts a loop whose carry is a VALUE combined by one associative scalar op.
# This section lifts the shape those matchers deliberately refuse (see :func:`_stores_scan_result`):
# a recurrence LINEAR in the carry rather than a plain combine. It is still a scan -- the carry is
# the affine map ``x -> a*x + b`` and map composition is associative -- so it lowers to the same
# ``Scan`` libnode with ``op=AFFINE``, which reads a second per-element array.
#
# WHAT IS AND IS NOT LIFTABLE. Linearity in the carry is the whole condition, and it is not a
# formality: ``out[i] = f(out[i-1]) + d[i]`` for a nonlinear ``f`` is still associative under
# composition, but the composed carry is then the FUNCTION and has no bounded-width representation
# to scan over. So the matcher proves linearity symbolically -- it differentiates the body's value
# with respect to the carry and requires the derivative to be carry-free AND the residual to
# vanish -- rather than pattern-matching a ``carry * X + Y`` AST shape, which would happily accept
# ``out[i-1] * out[i-1]`` written as a product of two reads of the same carry.
#
# WHY THE WHOLE BODY IS COMPOSED INTO ONE EXPRESSION. ``c[i]*x[i-1] + d[i]`` is never one tasklet:
# the frontend emits ``_Mult_`` feeding ``_Add_``, and the carry is read by the FIRST of them while
# the carrier is written from the last. Matching a single tasklet finds no carry at all. The walk
# below therefore composes the entire straight-line chain behind the write into one expression over
# LEAF reads, which is also what makes the coefficient and the offset emittable: each is rebuilt as
# a tasklet reading those same leaves, so no precision is lost to a two-point ``f(1) - f(0)``
# extraction and no intermediate of the original chain has to survive.
#
# SCOPE. The 1-D forward unit-stride direct-write shape only: ``out`` one-dimensional, ``k_r ==
# k_w - 1``, no other-axis indices, no enclosing conditional and no inner loop. That is exactly
# ``x[i] = c[i]*x[i-1] + d[i]``. The multi-dimensional, reverse, strided, masked, multi-slot and
# nested variants the scalar ops support have no affine lowering yet and are not matched -- the
# libnode refuses those shapes too, so there is nothing to mis-lower into.

#: Prefix for the per-iteration COEFFICIENT buffer, the affine sibling of ``_DELTA_BUF_PREFIX``.
_COEF_BUF_PREFIX = "_scan_coef_"
