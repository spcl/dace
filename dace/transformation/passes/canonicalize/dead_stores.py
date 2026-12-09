# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""No write to a transient survives that no read observes: no whole-array fill overwritten before a read, no element
or row nobody reads, no loop store only the last iteration's value of which is read, no state that does nothing.

This module holds the dead-store family: :func:`element_liveness` computes, for every write
to a transient, the part of its subset some later read can observe, plus every write a later write in its state
overwrites whole (transient or program argument, whose later writes the caller sees: the 11-S1 row).
:class:`EliminateDeadStores` rewrites each outcome, then runs DeadDataflowElimination once for the dataflow only
the dead writes fed; since 11-S1 it runs inside DeadWriteElimination in place of the covered-write member. The other
members still rewrite until their switch tickets (11-S2 .. 11-S4) remove their call sites.

Each entry reuses the member's own matching code (imported, not copied, so the analysis and the members cannot
diverge before the switch): the covered-write matchers (``overwriter``, ``overwritten_in_scope``), DeadFillElimination
(``dead_fill``, ``dead_part_of_fill_map``, ``dead_loop_fills``), DeadRowElimination (``live_rows`` and its row
predicates) and DeadCarriedStoreElimination (``find_killed_store`` and the last-only scan store search).

Rules the ticket fixes: only transients are reported, except the overwritten-write row (11-S1), which also
covers program arguments like the deleted covered-write member did; WCR writes are reported live (a WCR write reads its destination, so it is never dead -- DeadRowElimination
would drop a WCR write provably outside the live rows, this analysis keeps it, sound); empty memlets are ordering
edges and get no entry; a difference the analysis cannot represent (a dynamic or non-range subset, an undecidable
bound) is reported live.
"""

from dataclasses import dataclass
from typing import Any

import sympy

from dace import SDFG, data, properties, subsets, symbolic
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.narrowing import as_expr
from dace.sdfg.state import LoopRegion, SDFGState
from dace.sdfg.utils import data_in_edges
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.loop_peeling import LoopPeeling
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.dead_carried_store import (
    DeadCarriedStoreElimination,
    assigned_symbols,
    body_is_analyzable,
    control_flow_reads,
    drop_store,
    find_killed_store,
    last_subset,
    nest_last_subset,
    perfect_nest,
    same_subset,
    store_source,
)
from dace.transformation.passes.canonicalize.dead_writes import drop_writer, overwriter, overwritten_in_scope
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination
from dace.transformation.passes.dead_fill_elimination import (
    Reads,
    dead_fill,
    dead_loop_fills,
    dead_part_of_fill_map,
    drop_fill,
    fill_map_entry,
    narrow_fill_map,
)
from dace.transformation.passes.dead_row_elimination import (
    Rows,
    at_least,
    guard,
    guarded,
    live_rows,
    outside,
    remove_write,
    shrink_fill,
    shrink_map,
    single_row_store_state,
)


@dataclass(frozen=True)
class Liveness:
    """The part of one write to a transient that some later read can observe.

    ``live`` holds the observed part as boxes: ``[]`` means no read observes the write (delete it),
    ``[whole]`` means the write stays as it is, anything in between means the rewrite shrinks the write to it.
    ``guard`` holds the condition the write is live only under (the DeadRowElimination guard case).
    """

    container: str
    write: MultiConnectorEdge
    live: list[subsets.Range]
    guard: str | None


def is_transient_array(sdfg: SDFG, name: str) -> bool:
    """Whether ``name`` is a plain transient array of ``sdfg`` (never a view, a scalar or an argument)."""
    desc = sdfg.arrays.get(name)
    return type(desc) is data.Array and desc.transient


def is_coverable_array(sdfg: SDFG, name: str) -> bool:
    """Whether ``name`` is a plain array the covered-write row covers: transient or program argument, never a view."""
    desc = sdfg.arrays.get(name)
    return type(desc) is data.Array and not isinstance(desc, data.View)


def whole_of(desc: data.Array) -> subsets.Range:
    """The full range of ``desc``: a write nothing narrows keeps all of it."""
    return subsets.Range.from_array(desc)


def intersect_rows(axis: int, subset: subsets.Range, rows: Rows, facts: symbolic.Facts) -> subsets.Range | None:
    """``subset`` narrowed to the live ``rows`` along ``axis``; ``None`` when a narrowed bound is not decidable."""
    begin, end, step = subset.ranges[axis]
    low, high = rows
    new_begin = begin if at_least(begin, low, facts) else low if at_least(low, begin, facts) else None
    new_end = end if at_least(high, end, facts) else high if at_least(end, high, facts) else None
    if new_begin is None or new_end is None:
        return None
    dims = list(subset.ranges)
    dims[axis] = (new_begin, new_end, step)
    return subsets.Range(dims)


def computes_map(state: SDFGState, edge: Any) -> bool:
    """Whether ``edge`` leaves a map whose one tasklet reads data, as opposed to a fill of constants."""
    if not isinstance(edge.src, nodes.MapExit) or state.in_degree(edge.src) != 1:
        return False
    source = state.in_edges(edge.src)[0].src
    return isinstance(source, nodes.Tasklet) and any(
        not incoming.data.is_empty() for incoming in state.in_edges(source)
    )


def affine_row_live(
    sdfg: SDFG, state: SDFGState, edge: Any, axis: int, rows: Rows, bound: set[str]
) -> subsets.Range | None:
    """The observed part of the map write ``edge`` when it stores an affine row inside the live ``rows``.

    This is the pure half of DeadRowElimination's ``shrink_map``: the same refusal conditions, but it returns the
    narrowed box instead of rewriting the map. ``None`` means the map does not shrink (the write stays whole).
    """
    exit_node = edge.src
    if not isinstance(exit_node, nodes.MapExit) or state.out_degree(exit_node) != 1 or state.in_degree(exit_node) != 1:
        return None
    entry = state.entry_node(exit_node)
    inner = state.in_edges(exit_node)[0]
    if inner.data.wcr is not None or inner.data.dynamic or not isinstance(inner.src, nodes.Tasklet):
        return None
    scope = state.scope_subgraph(entry)
    if any(isinstance(node, nodes.Tasklet) and node.has_side_effects(sdfg) for node in scope.nodes()):
        return None
    if any(
        not isinstance(node, (nodes.Tasklet, nodes.MapEntry, nodes.MapExit))
        and not (isinstance(node, nodes.AccessNode) and node.desc(sdfg).transient)
        for node in scope.nodes()
    ):
        return None
    subset = inner.data.get_dst_subset(inner, state)
    if not isinstance(subset, subsets.Range) or subset[axis][0] != subset[axis][1]:
        return None
    index = subset[axis][0]
    params = entry.map.params
    used = (
        [param for param in params if symbolic.symbol(param) in index.free_symbols]
        if symbolic.issymbolic(index)
        else []
    )
    if len(used) != 1:
        return None
    param = symbolic.symbol(used[0])
    scale = symbolic.simplify(sympy.diff(index, param))
    offset = symbolic.simplify(index - scale * param)
    if symbolic.issymbolic(scale) or scale <= 0:
        return None
    offset_names = [str(s) for s in offset.free_symbols]
    if any(part in bound or part in params for part in offset_names):
        return None
    if any(symbolic.symbol(used[0]) in subset[dim][0].free_symbols for dim in range(len(subset)) if dim != axis):
        return None
    position = params.index(used[0])
    begin, end, step = entry.map.range[position]
    if step != 1:
        return None
    first = rows[0] - offset if scale == 1 else symbolic.int_ceil(rows[0] - offset, scale)
    last = rows[1] - offset if scale == 1 else symbolic.int_floor(rows[1] - offset, scale)
    facts = sdfg.facts()
    new_begin = begin if at_least(begin, first, facts) else first if at_least(first, begin, facts) else None
    new_end = end if at_least(last, end, facts) else last if at_least(end, last, facts) else None
    extent = sdfg.arrays[edge.dst.data].shape[axis]
    if new_begin is None and symbolic.equal(scale * begin + offset, 0, is_length=False) is True:
        new_begin = first
    if new_end is None and symbolic.equal(scale * end + offset, extent - 1, is_length=False) is True:
        new_end = last
    if new_begin is None or new_end is None:
        return None
    if (
        symbolic.equal(new_begin, begin, is_length=False) is True
        and symbolic.equal(new_end, end, is_length=False) is True
    ):
        return None
    dims = list(subset.ranges)
    dims[axis] = (scale * new_begin + offset, scale * new_end + offset, 1)
    return subsets.Range(dims)


def nested_store_liveness(
    state: SDFGState, outer: MultiConnectorEdge, container: str, axis: int, rows: Rows
) -> list[Liveness]:
    """The liveness of the nested SDFG stores behind the outer write ``outer`` into ``container``.

    The pure half of DeadRowElimination's ``drop_dead_nested_rows`` plus ``guard_nested_stores``: the member rewrites
    the nest's stores when it processes the outer edge, never when it visits the inner states (the inner SDFG alone
    never sees the outer reads). Entries whose inner row provably misses the live ``rows`` are dead; states that only
    store a single run-time row are guarded by it; anything else (undecidable mapping, an inner read, several rows)
    keeps every inner write live. The outer write itself is always reported live by the caller.
    """
    source = state.memlet_path(outer)[0]
    nested = source.src
    if not isinstance(nested, nodes.NestedSDFG) or nested.sdfg is None:
        return []
    inner = source.src_conn
    inner_sdfg = nested.sdfg
    names = [str(s) for bound in rows for s in symbolic.pystr_to_symbolic(str(bound)).free_symbols]
    if any(str(nested.symbol_mapping.get(part)) != part for part in names):
        # The member spells the rows alike inside the nest before it touches a store.
        return []
    if any(edge.dst_conn == inner for edge in state.in_edges(nested)):
        # The nest takes the array as an input: a removed store could still show through it.
        return []
    for inner_state in inner_sdfg.states():
        for node in inner_state.data_nodes():
            if node.data == inner and inner_state.out_degree(node) > 0:
                # The nested SDFG reads what it writes.
                return []
    found: list[Liveness] = []
    inner_desc = inner_sdfg.arrays.get(inner)
    outer_subset = source.data.subset
    outer_desc = state.sdfg.arrays.get(container)
    whole_pass = (
        isinstance(outer_subset, subsets.Range)
        and isinstance(inner_desc, data.Array)
        and outer_desc is not None
        and len(outer_subset.ranges) == len(inner_desc.shape)
        and len(outer_subset.ranges) == len(outer_desc.shape)
        and symbolic.equal(outer_subset[axis][0], 0, is_length=False) is True
        and symbolic.equal(inner_desc.shape[axis], outer_desc.shape[axis]) is True
    )
    if whole_pass and isinstance(inner_desc, data.Array):
        inner_facts = inner_sdfg.facts()
        for inner_state in inner_sdfg.states():
            for node in inner_state.data_nodes():
                if node.data != inner:
                    continue
                for edge in inner_state.in_edges(node):
                    if edge.data.is_empty() or edge.data.wcr is not None:
                        continue
                    subset = edge.data.get_dst_subset(edge, inner_state)
                    if isinstance(subset, subsets.Range) and outside(
                        subset[axis][0], subset[axis][1], rows, inner_facts
                    ):
                        found.append(Liveness(inner, edge, [], None))
    guarded: dict[int, str] = {}
    for inner_state in inner_sdfg.states():
        writes = any(node.data == inner and data_in_edges(inner_state, node) for node in inner_state.data_nodes())
        if not writes:
            continue
        row = single_row_store_state(inner_state, inner, axis)
        if row is None:
            return found
        guarded[id(inner_state)] = f"(({rows[0]}) <= ({row})) and (({row}) <= ({rows[1]}))"
    for inner_state in inner_sdfg.states():
        condition = guarded.get(id(inner_state))
        if condition is None:
            continue
        for node in inner_state.data_nodes():
            if node.data != inner:
                continue
            for edge in inner_state.in_edges(node):
                if edge.data.is_empty():
                    continue
                subset = edge.data.get_dst_subset(edge, inner_state)
                if isinstance(subset, subsets.Range):
                    found.append(Liveness(inner, edge, [subset], condition))
                elif isinstance(inner_desc, data.Array):
                    found.append(Liveness(inner, edge, [whole_of(inner_desc)], condition))
    return found


def scan_sink_stores(sdfg: SDFG) -> dict[int, subsets.Range]:
    """The loop stores only the last iteration's value of which a later read observes, by write edge id.

    This is the store search of DeadCarriedStoreElimination's last-only scan case (``apply_loop`` without the sink
    rewrite): a perfect nest of unit loops from zero, each store a point indexed by the iterators, read only outside
    the loop at its last element, its accumulator written only by the store. The peel case needs no search here: it
    kills stores into program arguments, which this analysis does not track (transients only).
    """
    probe = DeadCarriedStoreElimination()
    accesses: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {}
    nested_parents: dict[str, dict[str, Any]] = {}
    for state in sdfg.states():
        for node in state.data_nodes():
            desc = sdfg.arrays[node.data]
            if type(desc) is not data.Array:
                continue
            if desc.transient:
                accesses.setdefault(node.data, []).append((state, node))
                continue
            parent = probe.nested_parent(sdfg, node.data)
            if parent is not None:
                accesses.setdefault(node.data, []).append((state, node))
                nested_parents[node.data] = parent
    if not accesses:
        return {}
    named, edge_reads = control_flow_reads(sdfg)
    assigned = assigned_symbols(sdfg)
    found: dict[int, subsets.Range] = {}
    for loop in [region for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)]:
        nest = perfect_nest(loop)
        ends: dict[str, Any] = {}
        valid = True
        for level in nest:
            if not level.loop_variable or loop_analysis.loop_jumps(level):
                valid = False
                break
            init = loop_analysis.get_init_assignment(level)
            stride = loop_analysis.get_loop_stride(level)
            end = loop_analysis.get_loop_end(level)
            if init is None or stride is None or end is None:
                valid = False
                break
            if (
                symbolic.equal(init, 0, is_length=False) is not True
                or symbolic.equal(stride, 1, is_length=False) is not True
            ):
                valid = False
                break
            if any(part in assigned or part in ends for part in symbolic.symlist(end)):
                valid = False
                break
            ends[level.loop_variable] = end
        if not valid:
            continue
        loop_var = loop.loop_variable
        end = ends.get(loop_var if loop_var is not None else "")
        if loop_var is None or end is None:
            continue
        loop_states: dict[SDFGState, bool] = dict.fromkeys(loop.states(), True)
        loop_regions: dict[Any, bool] = dict.fromkeys(loop.all_control_flow_regions(), True)
        for state in nest[-1].nodes():
            if not isinstance(state, SDFGState):
                continue
            for node in state.data_nodes():
                if node.data not in accesses or node.data in named or state.in_degree(node) != 1:
                    continue
                edge = state.in_edges(node)[0]
                if edge.data.wcr is not None or edge.data.data is None:
                    continue
                parent = nested_parents.get(node.data)
                if parent is not None and len(nest) > 1:
                    continue
                subset = edge.data.get_dst_subset(edge, state)
                if len(nest) > 1:
                    last = nest_last_subset(subset, ends, assigned)
                else:
                    last = last_subset(subset, loop_var, end, allow_independent=parent is not None)
                acc = store_source(state, edge) if last is not None else None
                if acc is None or not DeadCarriedStoreElimination.scan_ok(
                    sdfg, node, last, loop_states, accesses[node.data]
                ):
                    continue
                if any(
                    region in loop_regions or not same_subset(read, last)
                    for region, read in edge_reads.get(node.data, ())
                ):
                    continue
                if parent is not None:
                    subset_axes = next(
                        axis for axis, bounds in enumerate(subset.ranges) if loop_var in symbolic.symlist(bounds)
                    )
                    replacements = symbolic.symbol_replacements(parent["node"].symbol_mapping)
                    parent_end = symbolic.replace_symbols(symbolic.pystr_to_symbolic(end), replacements)
                    mapped = subsets.Range(
                        [
                            tuple(symbolic.replace_symbols(bound, replacements) for bound in bounds)
                            for bounds in last.ranges
                        ]
                    )
                    outer_last = DeadCarriedStoreElimination.independent_last_subset(sdfg, mapped, subset_axes)
                    if (
                        outer_last is None
                        or parent["name"] in parent["named"]
                        or any(part in parent["assigned"] for part in symbolic.symlist(parent_end))
                        or not DeadCarriedStoreElimination.scan_ok(
                            parent["sdfg"], node, outer_last, set(), parent["accesses"], data_name=parent["name"]
                        )
                        or any(
                            not same_subset(read, outer_last)
                            for region, read in parent["edge_reads"].get(parent["name"], ())
                        )
                    ):
                        continue
                if not DeadCarriedStoreElimination.acc_final(state, acc, loop_states):
                    continue
                found[id(edge)] = last
    return found


def element_liveness(sdfg: SDFG, peel: bool = True) -> list[Liveness]:
    """Return every write to a transient in ``sdfg`` with the part some later read can observe.

    Reads only: decides from the members' matching code, never rewrites. Program arguments get an entry only when
    a later write overwrites them whole (the 11-S1 row); every other non-transient write gets none. Entries come in SDFG order (each nested
    SDFG after its parent, states and nodes in graph order). Empty memlets get no entry; WCR, dynamic and
    non-range writes are reported whole; anything no rule narrows is reported whole (sound). With ``peel``
    off, the loop-carried stores the peel case would drop stay live: the sink case before LoopToScan runs so.
    """
    found: list[Liveness] = []
    handled: dict[int, bool] = {}
    for sd in sdfg.all_sdfgs_recursive():
        reads = Reads(sd)
        reads.boxes = reads.gather()
        facts = sd.facts()
        loops = [region for region in sd.all_control_flow_regions() if isinstance(region, LoopRegion)]

        row_of: dict[str, tuple[int, Rows]] = {}
        for name, desc in sd.arrays.items():
            if type(desc) is data.Array and desc.transient and desc.shape:
                rows = live_rows(sd, name, reads.bound)
                if rows is not None:
                    row_of[name] = rows

        victim: dict[int, bool] = {}
        for state in sd.states():
            for node in state.data_nodes():
                if is_coverable_array(sd, node.data) and overwriter(state, node) is not None:
                    victim[id(node)] = True

        scoped: dict[int, bool] = {}
        scope_edges: dict[int, Any] = {}
        for state in sd.states():
            for entry in [node for node in state.nodes() if isinstance(node, nodes.MapEntry)]:
                exit_node = state.exit_node(entry)
                for edge in list(state.in_edges(exit_node)):
                    writer = edge.src
                    if not isinstance(writer, (nodes.Tasklet, nodes.MapExit)) or writer is exit_node:
                        continue
                    if overwritten_in_scope(state, entry, writer):
                        scoped[id(edge)] = True
                        scope_edges[id(edge)] = edge

        peeled: dict[int, bool] = {}
        if peel:
            for loop in loops:
                stride = loop_analysis.get_loop_stride(loop)
                if stride is None or not symbolic.pystr_to_symbolic(stride).is_Integer:
                    continue
                if int(as_expr(symbolic.pystr_to_symbolic(stride))) != 1 or loop.inverted:
                    continue
                body = body_is_analyzable(loop)
                if body is None:
                    continue
                match = find_killed_store(loop, body, 1)
                # Transients only: the peel case kills stores into program arguments, which never appear here.
                if match is None or not 1 <= match[1].distance <= 4:
                    continue
                peeled[id(match[1].dead_edge)] = True

        sunk = scan_sink_stores(sd)

        fill_left: dict[int, tuple[int, tuple]] = {}
        for state in sd.states():
            for fill in [node for node in state.nodes() if isinstance(node, FillLibraryNode)]:
                dead = dead_fill(state, fill, reads)
                if dead is not None and is_transient_array(sd, dead[0].data):
                    fill_left[id(dead[0])] = dead[1]
            for entry in [
                node for node, scope in state.scope_dict().items() if isinstance(node, nodes.MapEntry) and scope is None
            ]:
                dead = dead_part_of_fill_map(state, entry, reads)
                if dead is not None and is_transient_array(sd, dead[0].data):
                    fill_left[id(dead[0])] = dead[1]

        loop_filled: dict[str, list[tuple[SDFGState, nodes.AccessNode]]] = {}
        for state in sd.states():
            for node in state.data_nodes():
                if not is_transient_array(sd, node.data):
                    continue
                if any(isinstance(edge.src, FillLibraryNode) for edge in state.in_edges(node)):
                    loop_filled.setdefault(node.data, []).append((state, node))
                elif fill_map_entry(state, node) is not None:
                    loop_filled.setdefault(node.data, []).append((state, node))
        loop_dead: dict[int, bool] = {}
        if loop_filled:
            for loop in loops:
                candidates = {
                    node.data: True
                    for block in loop.all_control_flow_blocks()
                    if isinstance(block, SDFGState)
                    for node in block.data_nodes()
                    if node.data in loop_filled
                }
                if not candidates:
                    continue
                for loop_fill in dead_loop_fills(sd, loop, candidates):
                    loop_dead[id(loop_fill[1])] = True

        for state in sd.states():
            for node in state.data_nodes():
                transient = is_transient_array(sd, node.data)
                if not transient and not is_coverable_array(sd, node.data):
                    continue
                for edge in state.in_edges(node):
                    if edge.data.is_empty() or id(edge) in handled:
                        continue
                    if not transient:
                        # Program argument: only the overwritten-write row (11-S1) applies; every narrower
                        # row stays with its member until its switch ticket moves it.
                        if id(node) in victim:
                            found.append(Liveness(node.data, edge, [], None))
                        continue
                    desc = sd.arrays[node.data]
                    whole = whole_of(desc)
                    if node.data in row_of and isinstance(state.memlet_path(edge)[0].src, nodes.NestedSDFG):
                        # The member rewrites the nest's stores when it processes this outer edge; the
                        # outer write itself stays.
                        axis, rows = row_of[node.data]
                        for inner_found in nested_store_liveness(state, edge, node.data, axis, rows):
                            handled[id(inner_found.write)] = True
                            found.append(inner_found)
                        found.append(Liveness(node.data, edge, [whole], None))
                        continue
                    subset = edge.data.get_dst_subset(edge, state)
                    if edge.data.dynamic or not isinstance(subset, subsets.Range):
                        # Not representable as boxes: sound is live.
                        found.append(Liveness(node.data, edge, [whole], None))
                        continue
                    if edge.data.wcr is not None:
                        # A WCR write reads its destination: live while the destination is live, and it makes
                        # the destination live before it, so it is never dead here.
                        found.append(Liveness(node.data, edge, [whole], None))
                        continue
                    if id(node) in victim or id(node) in loop_dead or id(edge) in peeled:
                        found.append(Liveness(node.data, edge, [], None))
                        continue
                    if id(node) in fill_left:
                        axis, kept = fill_left[id(node)]
                        if axis == -1:
                            found.append(Liveness(node.data, edge, [], None))
                        else:
                            dims = [(0, extent - 1, 1) for extent in desc.shape]
                            dims[axis] = kept
                            found.append(Liveness(node.data, edge, [subsets.Range(dims)], None))
                        continue
                    if id(edge) in sunk:
                        found.append(Liveness(node.data, edge, [sunk[id(edge)]], None))
                        continue
                    if node.data in row_of:
                        axis, rows = row_of[node.data]
                        if outside(subset[axis][0], subset[axis][1], rows, facts):
                            found.append(Liveness(node.data, edge, [], None))
                            continue
                        if subset.covers(whole, facts) and not computes_map(state, edge):
                            # A fill of the whole container defines it (fusion keeps it whole); only maps
                            # computing the whole container from inputs shrink like any other write.
                            found.append(Liveness(node.data, edge, [whole], None))
                            continue
                        narrowed: subsets.Range | None = None
                        if isinstance(edge.src, FillLibraryNode):
                            narrowed = intersect_rows(axis, subset, rows, facts)
                        else:
                            narrowed = affine_row_live(sd, state, edge, axis, rows, reads.bound)
                        if narrowed is not None:
                            found.append(Liveness(node.data, edge, [narrowed], None))
                        else:
                            found.append(Liveness(node.data, edge, [whole], None))
                        continue
                    found.append(Liveness(node.data, edge, [whole], None))

        found.extend(
            Liveness(edge.data.data, edge, [], None)
            for edge in scope_edges.values()
            if not edge.data.is_empty() and is_coverable_array(sd, edge.data.data)
        )
    return found


def locate_edge(sdfg: SDFG, edge: MultiConnectorEdge) -> tuple[SDFG, SDFGState] | None:
    """The SDFG and state owning ``edge``, by identity, or ``None`` when a rewrite already removed it."""
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for candidate in state.edges():
                if candidate is edge:
                    return sd, state
    return None


def peeled_edges(sd: SDFG) -> dict[int, bool]:
    """The write edges the peel case drops, by id: a loop-carried store a later iteration overwrites unread.

    Empty while the analysis is transients-only: ``find_killed_store`` marks every transient ambiguous, so only
    stores into program arguments match, and those never become rows. The branch awaits 11-S4 moving them over.
    """
    found: dict[int, bool] = {}
    for loop in [region for region in sd.all_control_flow_regions() if isinstance(region, LoopRegion)]:
        stride = loop_analysis.get_loop_stride(loop)
        if stride is None or not symbolic.pystr_to_symbolic(stride).is_Integer:
            continue
        if int(as_expr(symbolic.pystr_to_symbolic(stride))) != 1 or loop.inverted:
            continue
        body = body_is_analyzable(loop)
        if body is None:
            continue
        match = find_killed_store(loop, body, 1)
        if match is not None and 1 <= match[1].distance <= 4:
            found[id(match[1].dead_edge)] = True
    return found


def fill_kept(sd: SDFG, state: SDFGState, node: nodes.AccessNode) -> tuple[int, tuple] | None:
    """What of ``node``'s fill survives: the ``(axis, kept)`` a copy leaves, ``(-1, ())`` when nothing does, or
    ``None`` when no fill rule fires (the same two checks the analysis runs, for this node alone)."""
    reads = Reads(sd)
    reads.boxes = reads.gather()
    for fill in [item for item in state.nodes() if isinstance(item, FillLibraryNode)]:
        dead = dead_fill(state, fill, reads)
        if dead is not None and dead[0] is node:
            return dead[1]
    for entry in [
        item for item, scope in state.scope_dict().items() if isinstance(item, nodes.MapEntry) and scope is None
    ]:
        dead = dead_part_of_fill_map(state, entry, reads)
        if dead is not None and dead[0] is node:
            return dead[1]
    return None


def narrow_to_kept(state: SDFGState, edge: Any, kept: tuple[int, tuple]) -> bool:
    """Narrow the fill or fill map writing ``edge`` to the ``kept`` part a copy leaves; whether it changed."""
    axis, bounds = kept
    if isinstance(edge.src, FillLibraryNode):
        current = edge.data.get_dst_subset(edge, state)
        if not isinstance(current, subsets.Range):
            return False
        dims = list(current.ranges)
        dims[axis] = bounds
        narrowed = subsets.Range(dims)
        if same_subset(current, narrowed):
            return False
        if edge.data.dst_subset is not None:
            edge.data.dst_subset = narrowed
        else:
            edge.data.subset = narrowed
        return True
    if isinstance(edge.src, nodes.MapExit):
        entry = state.entry_node(edge.src)
        if entry is None:
            return False
        narrow_fill_map(state, entry, edge.dst, kept)
        return True
    return False


def delete_write(state: SDFGState, edge: Any) -> bool:
    """Remove the dead write ``edge`` ends, keeping every order it gave; whether the graph changed."""
    if isinstance(edge.dst, nodes.MapExit):
        drop_writer(state, edge.src)
        return True
    if not isinstance(edge.dst, nodes.AccessNode):
        return False
    if isinstance(edge.src, FillLibraryNode) and all(
        incoming.data.is_empty() for incoming in state.out_edges(edge.dst)
    ):
        drop_fill(state, edge.src, edge.dst)
        return True
    if isinstance(edge.src, nodes.MapExit) and fill_map_entry(state, edge.dst) is not None:
        narrow_fill_map(state, state.entry_node(edge.src), edge.dst, (-1, ()))
        return True
    remove_write(state, edge)
    return True


def shrink_write(sd: SDFG, state: SDFGState, edge: Any, live: subsets.Range) -> bool:
    """Narrow the partly live write ``edge`` to ``live``; whether the graph changed.

    A fill or fill map narrows to what a copy leaves (never to the live rows: the copy overwrites those, so the
    fill only shows where the copy does not reach); any other map narrows to the live rows of its affine index.
    """
    if not isinstance(edge.dst, nodes.AccessNode):
        return False
    kept = fill_kept(sd, state, edge.dst)
    if kept is not None and kept[0] != -1:
        return narrow_to_kept(state, edge, kept)
    reads = Reads(sd)
    reads.boxes = reads.gather()
    found = live_rows(sd, edge.dst.data, reads.bound)
    if found is None:
        # No row analysis fires: narrow the write to the live box itself.
        current = edge.data.get_dst_subset(edge, state)
        if isinstance(current, subsets.Range) and same_subset(current, live):
            return False
        if edge.data.dst_subset is not None:
            edge.data.dst_subset = live
        else:
            edge.data.subset = live
        return True
    axis, rows = found
    if isinstance(edge.src, FillLibraryNode):
        return bool(shrink_fill(state, edge, axis, rows, sd.facts()))
    return bool(shrink_map(sd, state, edge, axis, rows, reads.bound))


def peel_and_drop(sd: SDFG, state: SDFGState, edge: Any) -> bool:
    """Peel the tail iterations keeping the loop-carried store ``edge``, then drop it from the rest."""
    for loop in [region for region in sd.all_control_flow_regions() if isinstance(region, LoopRegion)]:
        if state not in loop.states():
            continue
        body = body_is_analyzable(loop)
        if body is None or state not in body:
            continue
        match = find_killed_store(loop, body, 1)
        if match is None or match[1].dead_edge is not edge or not 1 <= match[1].distance <= 4:
            continue
        try:
            LoopPeeling().apply_to(
                sdfg=loop.sdfg,
                loop=loop,
                verify=False,
                options={"count": match[1].distance, "begin": False, "guarded": True},
            )
        except Exception:  # noqa: BLE001 -- an unpeelable loop keeps its store
            return False
        again_body = body_is_analyzable(loop)
        if again_body is None:
            return False
        again = find_killed_store(loop, again_body, 1)
        if again is None:
            return False
        drop_store(again[0], again[1].dead_edge)
        return True
    return False


@properties.make_properties
class EliminateDeadStores(ppl.Pass):
    """Delete, shrink or guard the transient writes no read observes, then drop the dataflow only they fed.

    One function per analysis outcome: a write nothing observes goes with its producer (a loop-carried store
    first peels the tail iterations keeping it), a partly live one shrinks to the live rows (a scan store read
    only at its last element moves after its loop), a conditionally live one is guarded by its condition.
    ``peel`` off keeps the loop-carried stores peeling would drop, the mode before LoopToScan runs.
    """

    CATEGORY: str = "Canonicalization"

    peel = properties.Property(dtype=bool, default=True, desc="Run the peel case.")

    def __init__(self, peel: bool = True) -> None:
        """``peel`` off keeps the loop-carried stores, like DeadCarriedStoreElimination with ``peel`` off."""
        super().__init__()
        self.peel = peel

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(
            modified
            & (ppl.Modifies.Nodes | ppl.Modifies.Memlets | ppl.Modifies.States | ppl.Modifies.CFG | ppl.Modifies.Edges)
        )

    def depends_on(self) -> list[type[ppl.Pass] | ppl.Pass]:
        return []

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Rewrite every dead, shrinkable or guardable transient write, then drop the dataflow only they fed.

        :returns: how many writes changed plus what DeadDataflowElimination drops, or ``None`` if none did
        (then ``sdfg`` is left as it was).
        """
        count = 0
        while True:
            rows = element_liveness(sdfg, peel=self.peel)
            made = self.apply_one(sdfg, rows)
            if not made:
                break
            count += made
        # A Pipeline: DeadDataflowElimination's reachability dependency resolves only there.
        result = ppl.Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
        dropped = (result or {}).get("DeadDataflowElimination")
        if isinstance(dropped, dict):
            # DeadDataflowElimination reports per element, not a total: count the elements it rewrote.
            count += len(dropped)
        else:
            count += dropped or 0
        return count or None

    def apply_one(self, sdfg: SDFG, rows: list[Liveness]) -> int:
        """Rewrite the first actionable row of one cached liveness; how many writes changed (0 or more)."""
        for row in rows:
            located = locate_edge(sdfg, row.write)
            if located is None:
                continue
            sd, state = located
            if row.guard is not None:
                if guarded(state, row.guard):
                    continue
                guard(state, row.guard)
                return 1
            if not row.live:
                if self.peel and id(row.write) in peeled_edges(sd):
                    if peel_and_drop(sd, state, row.write):
                        return 1
                    continue
                if delete_write(state, row.write):
                    return 1
                continue
            if len(row.live) != 1:
                continue
            desc = sd.arrays.get(row.container)
            if not isinstance(desc, data.Array):
                continue
            if same_subset(row.live[0], whole_of(desc)):
                continue
            if id(row.write) in scan_sink_stores(sd):
                loops = [region for region in sd.all_control_flow_regions() if isinstance(region, LoopRegion)]
                moved = DeadCarriedStoreElimination().apply_sdfg(sd, loops)
                if moved:
                    return moved
                continue
            if shrink_write(sd, state, row.write, row.live[0]):
                return 1
        return 0
