# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Moves a loop around a map into the map"""

import copy
import dataclasses

import sympy
from ordered_set import OrderedSet
from sympy import diff

import dace.transformation.helpers as helpers
from dace import Memlet, dtypes, nodes, properties, symbol, symbolic
from dace import data as dt
from dace import graphlib as nx
from dace import sdfg as sd
from dace import subsets as sbs
from dace.libraries.standard.nodes.copy import node as copy_node
from dace.libraries.standard.nodes.fill import node as fill_node
from dace.sdfg import graph as gr
from dace.sdfg import propagation
from dace.sdfg import utils as sdutil
from dace.sdfg.scope import ScopeTree
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    ConditionalBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
    is_written,
)
from dace.transformation import transformation
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.analysis.kernel_access import kernel_can_address
from dace.utils import find_new_name


def fold(memlet_subset_ranges, itervar, lower, upper):
    return [
        (r[0].replace(symbol(itervar), lower), r[1].replace(symbol(itervar), upper), r[2]) for r in memlet_subset_ranges
    ]


def offset(memlet_subset_ranges, value):
    return (memlet_subset_ranges[0] + value, memlet_subset_ranges[1] + value, memlet_subset_ranges[2])


def _collect_nested_lane_accesses(body: SDFGState, nsdfg: nodes.NestedSDFG, reads: list, writes: list) -> bool:
    """Append the per-lane accesses hidden inside ``nsdfg`` to ``reads`` / ``writes``.

    ``LoopToMap`` nests the map body, leaving WHOLE-ARRAY memlets on the NestedSDFG's connectors
    -- the per-lane indices that decide whether a carry crosses map lanes only exist inside. The
    inner subsets are rewritten into the outer symbol and index space; ``False`` where the offsets
    cannot be restated there. An inner symbol with no mapping (a nested loop's own iterator) is left
    alone, which can only make two subsets look MORE different, i.e. can only lead to a refusal.
    """
    outer_data = {}
    for e in body.in_edges(nsdfg):
        if e.dst_conn and e.data is not None and e.data.data is not None:
            outer_data[e.dst_conn] = e.data.data
    for e in body.out_edges(nsdfg):
        if e.src_conn and e.data is not None and e.data.data is not None:
            outer_data[e.src_conn] = e.data.data
    subs = {symbol(k): symbolic.pystr_to_symbolic(v) for k, v in nsdfg.symbol_mapping.items()}
    for state in nsdfg.sdfg.states():
        for node in state.data_nodes():
            name = outer_data.get(node.data)
            if name is None:
                continue
            shift = propagation.connector_offset_shift(
                nsdfg.sdfg.arrays[node.data], body.sdfg.arrays[name], nsdfg.symbol_mapping
            )
            if shift is None:
                return False
            for edge, bucket, incoming in [(ie, writes, True) for ie in state.in_edges(node)] + [
                (oe, reads, False) for oe in state.out_edges(node)
            ]:
                if edge.data is None:
                    continue
                # ``get_*_subset`` resolves which side of the memlet indexes ``node`` even when the
                # memlet's ``data`` names the OTHER endpoint (a copy edge), where ``.subset`` would
                # be the other container's range.
                sub = edge.data.get_dst_subset(edge, state) if incoming else edge.data.get_src_subset(edge, state)
                sub = sub if sub is not None else edge.data.subset
                if sub is None:
                    continue
                rewritten = [tuple(symbolic.pystr_to_symbolic(t).subs(subs) for t in dim) for dim in sub.ndrange()]
                outer = sbs.Range(rewritten)
                if any(shift):
                    outer.offset(shift, False)
                bucket.append((name, outer))
    return True


def scatters_off_lane(body: SDFGState, nsdfg: nodes.NestedSDFG, mparams: set[str]) -> bool:
    """Whether ``nsdfg`` stores into a container of ``body`` without WCR at a position that names symbols but no map
    parameter (``fx[nodelist[e, c]]`` through a symbol it loads): the lanes then write apart only by a property of the
    index data for one loop iteration, which the interchange no longer keeps apart."""
    written = {e.src_conn for e in body.out_edges(nsdfg) if e.src_conn and e.data.data is not None}
    mapping = {k: symbolic.free_symbol_names([v]) for k, v in nsdfg.symbol_mapping.items()}
    for state in nsdfg.sdfg.states():
        for node in state.data_nodes():
            if node.data not in written:
                continue
            for edge in state.in_edges(node):
                sub = None if edge.data.data is None else edge.data.get_dst_subset(edge, state)
                if sub is None or edge.data.wcr is not None:
                    continue
                names = {o for n in map(str, sub.free_symbols) for o in mapping.get(n, {n: None})}
                if names and not names & mparams:
                    return True
    return False


def pins_lane(subset: sbs.Subset, mparams: set[str]) -> bool:
    """Whether some dimension of ``subset`` is indexed by a map parameter."""
    return any(names_of(token) & mparams for dim in subset.ndrange() for token in dim)


def _differs_on_map_axis(read: sbs.Subset, write: sbs.Subset, mparams: set[str]) -> bool:
    """True if ``read`` and ``write`` address a different position on some dimension indexed by
    a map parameter.

    That is a dependence that crosses map LANES. Before the interchange the map is re-entered
    once per loop iteration, so the loop's sequential order separates lane ``p``'s read from
    lane ``q``'s write; afterwards the map is the outer parallel axis and both run
    concurrently, so the interchange would introduce a race. The classic distance-vector
    statement: swapping the two axes turns a dependence ``(d_loop, d_map)`` into
    ``(d_map, d_loop)``, which stays a legal *parallel* outer map only when ``d_map == 0``.
    """
    rnd, wnd = list(read.ndrange()), list(write.ndrange())
    if len(rnd) != len(wnd):
        return True  # shape mismatch -> cannot pair the axes up; stay safe
    for r, w in zip(rnd, wnd):
        names = set()
        for token in (*r, *w):
            if symbolic.issymbolic(token):
                names |= {str(s) for s in token.free_symbols}
        if not (names & mparams):
            continue
        for rt, wt in zip(r, w):
            # One name can be TWO sympy symbols -- identity folds in the assumptions and the DaCe
            # dtype, and a subset rebuilt through arithmetic carries a differently-tagged ``i`` from
            # the one a bound was reparsed into. They never cancel, so ``i - i`` would read as a
            # nonzero lane distance and refuse a legal interchange.
            if symbolic.issymbolic(rt) and symbolic.issymbolic(wt):
                rt, wt = symbolic.equalize_symbols(rt, wt)
            if symbolic.simplify(rt - wt) != 0:
                return True
    return False


#: Library nodes that act element by element on their memlet subsets, so one lane's share of the node is the node
#: restricted to that lane's element.
ELEMENTWISE_LIBRARY_NODES = (copy_node.CopyLibraryNode, fill_node.FillLibraryNode)

#: One lane-indexed dimension of an access: ``(dimension, lane position, offset)``, indexing ``lane + offset``.
LaneDim = tuple[int, int, symbolic.SymbolicType]


@dataclasses.dataclass(slots=True)
class LaneFacts:
    """What the lane analysis of a loop body found; ``refusal`` is ``None`` when the interchange is legal."""

    lanes: list[tuple[SDFGState, nodes.MapEntry]]
    lane_containers: OrderedSet
    narrow: list[tuple[gr.MultiConnectorEdge, tuple[LaneDim, ...]]]
    refusal: str | None = None
    #: The dimensions of each lane map that are the lane axes (``lane_axis``), in the order of the axes.
    dims: dict[nodes.MapEntry, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    #: With ``lane_axis``, take as lanes every axis all lane maps span, not only the most common one.
    shared: bool = False
    #: Maps without the lane axis that hold lane maps; each lane runs them whole.
    transparent: list[tuple[SDFGState, nodes.MapEntry]] = dataclasses.field(default_factory=list)
    #: Copies between containers outside the maps that move one lane's slice: ``(edge, source sig, destination sig)``.
    copies: list[tuple[SDFGState, gr.MultiConnectorEdge, tuple[LaneDim, ...], tuple[LaneDim, ...]]] = dataclasses.field(
        default_factory=list
    )


def single_map_body(loop: LoopRegion) -> SDFGState | None:
    """The body state if ``loop`` has the one-state, one-map, one-component shape of the classic interchange."""
    if len(loop.nodes()) != 1 or not isinstance(loop.nodes()[0], SDFGState):
        return None
    body = loop.nodes()[0]
    if len(list(nx.weakly_connected_components(body._nx))) > 1:
        return None
    if sum(1 for node in body.nodes() if isinstance(node, nodes.MapEntry)) != 1:
        return None
    return body


def lane_maps(loop: LoopRegion) -> list[tuple[SDFGState, nodes.MapEntry]]:
    """Every top-level map of every state in ``loop``'s body, nested control flow included, nested SDFGs not."""
    found = []
    for state in loop.states():
        scope = state.scope_dict()
        found.extend(
            (state, node) for node in state.nodes() if isinstance(node, nodes.MapEntry) and scope[node] is None
        )
    return found


def names_of(expr) -> OrderedSet:
    return OrderedSet(str(s) for s in expr.free_symbols) if symbolic.issymbolic(expr) else OrderedSet()


def renamed(expr, rename: dict[str, str]):
    expr = symbolic.pystr_to_symbolic(expr)
    if not symbolic.issymbolic(expr):
        return expr
    return expr.subs({s: symbolic.symbol(rename[str(s)]) for s in expr.free_symbols if str(s) in rename})


def lane_signature(
    subset: sbs.Range, rename: dict[str, str], lanes: list[str], invariant: OrderedSet
) -> tuple[LaneDim, ...] | None:
    """The lane dimensions of a map access, its parameters renamed onto the common ``lanes``; ``None`` unless every
    lane indexes exactly one dimension as ``lane + offset`` with a loop-invariant offset."""
    dims = []
    for d, (begin, end, _) in enumerate(subset.ndrange()):
        begin, end = (renamed(x, rename) for x in (begin, end))
        hit = [j for j, lane in enumerate(lanes) if lane in names_of(begin) | names_of(end)]
        if not hit:
            continue
        if len(hit) != 1 or not symbolic.provably_equal(begin, end):
            return None
        lane = next(s for s in begin.free_symbols if str(s) == lanes[hit[0]])
        offset = symbolic.simplify(begin - lane)
        if not names_of(offset) <= invariant:
            return None
        dims.append((d, hit[0], offset))
    return tuple(dims) if sorted(j for _, j, _ in dims) == list(range(len(lanes))) else None


def footprint_signature(
    subset: sbs.Range, ref: sbs.Range, invariant: OrderedSet, axis: bool = False
) -> tuple[LaneDim, ...] | None:
    """The lane dimensions of an elementwise access outside the maps: each non-point dimension must be one lane's
    range shifted by a loop-invariant offset. ``()`` for an all-point subset, ``None`` for any other range. With
    ``axis`` the one dimension spanning the lane axis ``ref`` is the lane and the others need loop-invariant bounds."""
    if axis:
        return axis_footprint(subset, ref, invariant)
    dims = []
    for d, (begin, end, step) in enumerate(subset.ndrange()):
        if symbolic.provably_equal(begin, end):
            continue
        hit = [
            j
            for j, (rb, re, rs) in enumerate(ref)
            if symbolic.provably_equal(step, 1)
            and symbolic.provably_equal(rs, 1)
            and symbolic.provably_equal(end - begin, re - rb)
        ]
        if len(hit) != 1:
            return None
        offset = symbolic.simplify(symbolic.pystr_to_symbolic(begin) - symbolic.pystr_to_symbolic(ref[hit[0]][0]))
        if not names_of(offset) <= invariant:
            return None
        dims.append((d, hit[0], offset))
    return tuple(dims)


def axis_footprint(subset: sbs.Range, ref: sbs.Range, invariant: OrderedSet) -> tuple[LaneDim, ...] | None:
    """:func:`footprint_signature` for lane axes ``ref``: each axis is spanned by exactly one dimension, shifted by a
    loop-invariant offset, and no dimension could span two axes. The other dimensions stay within the lane's slice,
    so they may vary with the loop."""
    if subset is None:
        return None
    dims = []
    for d, (begin, end, step) in enumerate(subset.ndrange()):
        hit = [
            j
            for j, (rb, re, rs) in enumerate(ref)
            if symbolic.provably_equal(step, 1)
            and symbolic.provably_equal(rs, 1)
            and symbolic.provably_equal(end - begin, re - rb)
        ]
        if len(hit) > 1:
            return None
        if hit:
            offset = symbolic.simplify(symbolic.pystr_to_symbolic(begin) - symbolic.pystr_to_symbolic(ref[hit[0]][0]))
            if not names_of(offset) <= invariant:
                return None
            dims.append((d, hit[0], offset))
    return tuple(dims) if sorted(j for _, j, _ in dims) == list(range(len(ref))) else None


def lane_copy(src_sig: tuple | None, dst_sig: tuple | None, ref: sbs.Range, axis: bool) -> bool:
    """Whether a copy outside the maps with these side signatures moves one lane's slice per lane, like a map over
    the lanes would: with ``axis`` each side spans the lane axis, else each side spans every lane dimension once."""
    if not src_sig or not dst_sig:
        return False
    return axis or all(sorted(dim[1] for dim in sig) == list(range(len(ref))) for sig in (src_sig, dst_sig))


def copy_side(edge: gr.MultiConnectorEdge, state: SDFGState, source: bool) -> sbs.Range | None:
    """The subset a copy between two access nodes moves on one side; a side the memlet leaves unset is its whole
    container."""
    subset = edge.data.get_src_subset(edge, state) if source else edge.data.get_dst_subset(edge, state)
    if subset is not None:
        return subset
    return sbs.Range.from_array(state.sdfg.arrays[(edge.src if source else edge.dst).data])


def view_keeps_lane(loop: LoopRegion, view: str, ref: sbs.Range, invariant: OrderedSet) -> bool:
    """Whether every binding of ``view`` in ``loop`` puts the lane axis ``ref`` at the same dimension of the view and
    of the container it views, unshifted: a lane's elements of the view are then that lane's of the container."""
    sdfg = loop.sdfg
    own = axis_footprint(sbs.Range.from_array(sdfg.arrays[view]), ref, invariant)
    if own is None or not all(symbolic.provably_equal(offset, 0) for _, _, offset in own):
        return False
    for state in loop.states():
        for node in state.data_nodes():
            if node.data != view:
                continue
            edge = sdutil.get_view_edge(state, node)
            if edge is None:
                return False
            viewed = copy_side(edge, state, edge.dst is node)
            bound = axis_footprint(viewed, ref, invariant)
            if bound is None or not same_signature(bound, own):
                return False
    return True


def narrowed(subset: sbs.Range, sig: tuple[LaneDim, ...], spans: list[tuple]) -> sbs.Range:
    """``subset`` with each lane dimension of ``sig`` narrowed to its lane's ``(first, last)`` span."""
    dims = list(subset.ndrange())
    for d, j, offset in sig:
        dims[d] = (spans[j][0] + offset, spans[j][1] + offset, 1)
    return sbs.Range(dims)


def same_signature(a: tuple[LaneDim, ...], b: tuple[LaneDim, ...]) -> bool:
    return len(a) == len(b) and all(x[:2] == y[:2] and symbolic.provably_equal(x[2], y[2]) for x, y in zip(a, b))


def viewed_name(state: SDFGState, access: nodes.AccessNode) -> str:
    """The container ``access`` stands for. A whole-array view (same shape, full subset) stands for the container it
    views, since indices into the view are indices into that container; any other access stands for itself."""
    arrays = state.sdfg.arrays
    if not isinstance(arrays[access.data], dt.View):
        return access.data
    edge = sdutil.get_view_edge(state, access)
    viewed = sdutil.get_view_node(state, access)
    if edge is None or not isinstance(viewed, nodes.AccessNode) or isinstance(arrays[viewed.data], dt.View):
        return access.data
    whole = sbs.Range.from_array(arrays[viewed.data])
    same_shape = len(arrays[access.data].shape) == len(arrays[viewed.data].shape) and all(
        symbolic.provably_equal(x, y) for x, y in zip(arrays[access.data].shape, arrays[viewed.data].shape)
    )
    covers = edge.data.data == viewed.data and all(
        symbolic.provably_equal(x, y) for r, q in zip(edge.data.subset, whole) for x, y in zip(r, q)
    )
    return viewed.data if same_shape and covers else access.data


def is_view_binding(state: SDFGState, edge: gr.MultiConnectorEdge) -> bool:
    ends = [n for n in (edge.src, edge.dst) if isinstance(n, nodes.AccessNode)]
    return any(isinstance(state.sdfg.arrays[n.data], dt.View) and sdutil.get_view_edge(state, n) is edge for n in ends)


def ends_in_nested_sdfg(state: SDFGState, edge: gr.MultiConnectorEdge) -> nodes.NestedSDFG | None:
    path = state.memlet_path(edge)
    return next((n for n in (path[0].src, path[-1].dst) if isinstance(n, nodes.NestedSDFG)), None)


def nested_accesses(state: SDFGState, nsdfg: nodes.NestedSDFG, outer_name, subs: dict) -> list | None:
    """``(container, subset, is_write)`` of the accesses inside ``nsdfg`` and every SDFG nested deeper, in the
    symbols of the scope that holds ``nsdfg``. Subsets come from the innermost memlets, which are exact; a connector
    memlet is coarse. ``outer_name`` gives a container's name in that scope and the offset shift to it, or ``None``.
    ``None`` where a connector's indices cannot be restated in the container's."""
    outer = {}
    for e in state.all_edges(nsdfg):
        conn = e.dst_conn if e.dst is nsdfg else e.src_conn
        path = state.memlet_path(e)
        end = path[0].src if e.dst is nsdfg else path[-1].dst
        above = outer_name(end.data) if conn and isinstance(end, nodes.AccessNode) else None
        if above is not None:
            name, shift = above
            here = propagation.connector_offset_shift(
                nsdfg.sdfg.arrays[conn], state.sdfg.arrays[end.data], nsdfg.symbol_mapping
            )
            if here is None:
                return None
            if any(here):
                here = [symbolic.pystr_to_symbolic(s).subs(subs) for s in here]
                shift = [a + b for a, b in zip(shift, here)] if shift else here
            outer[conn] = (name, shift)
    inner_subs = {symbol(k): symbolic.pystr_to_symbolic(v).subs(subs) for k, v in nsdfg.symbol_mapping.items()}
    found = []
    for inner in nsdfg.sdfg.states():
        for node in inner.data_nodes():
            if node.data not in outer:
                continue
            name, shift = outer[node.data]
            for edge in inner.all_edges(node):
                if edge.data.is_empty() or ends_in_nested_sdfg(inner, edge) is not None:
                    continue
                write = edge.dst is node
                sub = edge.data.get_dst_subset(edge, inner) if write else edge.data.get_src_subset(edge, inner)
                sub = sub if sub is not None else edge.data.subset
                rewritten = [
                    tuple(symbolic.pystr_to_symbolic(t).subs(inner_subs) for t in dim) for dim in sub.ndrange()
                ]
                subset = sbs.Range(rewritten)
                if shift:
                    subset.offset(shift, False)
                found.append((name, subset, write))
        for node in inner.nodes():
            if isinstance(node, nodes.NestedSDFG):
                deeper = nested_accesses(inner, node, outer.get, inner_subs)
                if deeper is None:
                    return None
                found.extend(deeper)
    return found


def map_accesses(state: SDFGState, entry: nodes.MapEntry) -> list[tuple[str, sbs.Range, bool]] | None:
    """``(container, subset, is_write)`` of every access a map scope makes, nested SDFGs included. A nested
    SDFG's connector memlet bounds every access behind it, so it stands for them when it pins each
    dimension a map parameter indexes to one point; any coarser connector memlet is looked through. ``None``
    where :func:`nested_accesses` is."""
    found = []
    scope = state.scope_subgraph(entry)
    params = OrderedSet(entry.map.params)
    bound = {}  # nested SDFG -> (container, written) its connector memlets already bind per iteration
    for e in scope.edges():
        if e.data.is_empty():
            continue
        path = state.memlet_path(e)
        src, dst = path[0].src, path[-1].dst
        nested = ends_in_nested_sdfg(state, e)
        if nested is not None:
            at = path[0] if src is nested else path[-1]
            dims = [(b, x) for b, x, _ in at.data.subset.ndrange() if (names_of(b) | names_of(x)) & params]
            if not dims or not all(symbolic.provably_equal(b, x) for b, x in dims):
                continue
            # Per direction: a point write connector says nothing of the reads behind a coarse read connector
            bound.setdefault(nested, OrderedSet()).add((at.data.data, src is nested))
        if is_view_binding(state, e):
            continue  # binds the view to its container and accesses no data
        if isinstance(e.src, nodes.AccessNode) and isinstance(state.sdfg.arrays[e.src.data], dt.View):
            src = e.src
        if isinstance(e.dst, nodes.AccessNode) and isinstance(state.sdfg.arrays[e.dst.data], dt.View):
            dst = e.dst
        if isinstance(src, nodes.AccessNode) and src.data == e.data.data:
            found.append((viewed_name(state, src), e.data.get_src_subset(e, state) or e.data.subset, False))
        if isinstance(dst, nodes.AccessNode) and dst.data == e.data.data:
            found.append((viewed_name(state, dst), e.data.get_dst_subset(e, state) or e.data.subset, True))
    for node in scope.nodes():
        if isinstance(node, nodes.NestedSDFG):
            skip = bound.get(node, OrderedSet())
            nested = nested_accesses(state, node, lambda name: (name, []), {})
            if nested is None:
                return None
            found.extend(access for access in nested if (access[0], access[2]) not in skip)
    return found


def escaping_symbol(loop: LoopRegion, sdfg: sd.SDFG) -> str | None:
    """A symbol the loop assigns that ``nest_sdfg_subgraph`` would export out of the nest, where every lane would
    race on it. Mirrors that helper's own internal/external split."""
    use_sites, descriptor_symbols = loop_analysis.symbol_use_sites(sdfg)
    incoming = sdfg.free_symbols
    for edge in loop.all_interstate_edges():
        for name, value in edge.data.assignments.items():
            if (
                name in symbolic.free_symbols_and_functions(value)
                or name in incoming
                or loop_analysis.counter_used_outside_loop(name, loop, sdfg, use_sites, descriptor_symbols)
            ):
                return name
    for region in loop.all_control_flow_regions():
        if not isinstance(region, LoopRegion) or not region.loop_variable:
            continue
        init = loop_analysis.get_init_assignment(region) if region.init_statement else None
        outright = not region.init_statement or (
            init is not None and region.loop_variable not in symbolic.free_symbols_and_functions(init)
        )
        if not outright or loop_analysis.counter_used_outside_loop(
            region.loop_variable, region, sdfg, use_sites, descriptor_symbols
        ):
            return region.loop_variable
    return None


def names_outside_loop(loop: LoopRegion, sdfg: sd.SDFG) -> OrderedSet:
    """Containers referenced outside ``loop``, by the same rule ``nest_sdfg_subgraph`` uses to keep them outside."""
    inside = OrderedSet([loop]) | OrderedSet(loop.all_control_flow_blocks())
    names = OrderedSet()
    for block in sdfg.all_control_flow_blocks():
        if block in inside:
            continue
        if isinstance(block, SDFGState):
            names.update(n.data for n in block.data_nodes())
        elif isinstance(block, ConditionalBlock):
            names.update(s for c, _ in block.branches if c is not None for s in c.get_free_symbols())
        elif isinstance(block, LoopRegion):
            names.update(block.loop_condition.get_free_symbols())
    for edge in sdfg.all_interstate_edges():
        if edge.src not in inside or edge.dst not in inside:
            names.update(edge.data.free_symbols)
    return names


def edge_containers(state: SDFGState, e: gr.MultiConnectorEdge) -> OrderedSet:
    path = state.memlet_path(e)
    ends = [n.data for n in (path[0].src, path[-1].dst) if isinstance(n, nodes.AccessNode)]
    return OrderedSet([e.data.data] + ends)


def elementwise_refusal(
    state: SDFGState,
    node: nodes.LibraryNode,
    ref: sbs.Range,
    invariant: OrderedSet,
    accesses: dict,
    uniform: tuple[OrderedSet, OrderedSet],
    narrow: list,
    wide: list,
    axis: bool = False,
) -> str | None:
    """Classify one top-level Copy/Fill: lane-shaped edges are narrowed to the lane, all-point edges are uniform, and
    a Fill over whole dimensions goes to ``wide`` for :func:`wide_fill_refusal`."""
    lane_edges, plain_edges = [], []
    for e in state.all_edges(node):
        if e.data.is_empty():
            continue
        sig = footprint_signature(e.data.subset, ref, invariant, axis)
        if sig is None and isinstance(node, fill_node.FillLibraryNode) and e.src is node:
            if not isinstance(e.dst, nodes.AccessNode) or e.data.wcr is not None or e.data.other_subset is not None:
                return f"{node.label} has an ambiguous memlet {e.data}"
            wide.append((node, e))
            continue
        if sig is None or (sig and sorted(j for _, j, _ in sig) != list(range(len(ref)))):
            return f"{node.label} covers {e.data.subset}, which is not the lanes"
        (lane_edges if sig else plain_edges).append((e, sig))
    if not lane_edges:
        for e, _ in plain_edges:
            uniform[e.src is node].update(edge_containers(state, e))
        return None
    if any(e.dst_conn != fill_node.FillLibraryNode.VALUE_CONNECTOR_NAME for e, _ in plain_edges):
        return f"{node.label} mixes lane and non-lane subsets"
    for e, sig in lane_edges:
        end = e.dst if e.src is node else e.src
        if not isinstance(end, nodes.AccessNode) or end.data != e.data.data or e.data.other_subset is not None:
            return f"{node.label} has an ambiguous memlet {e.data}"
        if e.data.wcr is not None:
            return f"{node.label} writes {e.data.data} with a conflict resolution"
        accesses.setdefault(end.data, []).append((e.src is node, sig))
        narrow.append((e, sig))
    for e, _ in plain_edges:
        uniform[False].update(edge_containers(state, e))
    return None


def wide_fill_refusal(
    loop: LoopRegion,
    sdfg: sd.SDFG,
    node: nodes.LibraryNode,
    edge: gr.MultiConnectorEdge,
    sig: tuple[LaneDim, ...] | None,
    ref: sbs.Range,
) -> str | None:
    """A Fill wider than the lanes may shrink to each lane's element when the part outside the lanes is dead: the
    container is a transient the maps index per lane (``sig``), the Fill spans its whole lane dimensions (so it
    covers every lane), and every read of it anywhere in ``sdfg`` stays within the lanes."""
    data = edge.dst.data
    desc = sdfg.arrays[data]
    if sig is None or not desc.transient:
        return f"{node.label} fills {data} beyond the lanes"
    dims = list(edge.data.subset.ndrange())
    lane_dims = {d for d, _, _ in sig}
    for d, (begin, end, _) in enumerate(dims):
        whole = symbolic.provably_equal(begin, 0) and symbolic.provably_equal(end, desc.shape[d] - 1)
        if (d in lane_dims and not whole) or (d not in lane_dims and not symbolic.provably_equal(begin, end)):
            return f"{node.label} fills {data}[{edge.data.subset}], neither the lanes nor whole dimensions"
    if data in control_flow_reads_outside(loop, sdfg):
        return f"{data}, filled beyond the lanes, is read by control flow outside the loop"
    inside = OrderedSet(loop.states())
    for state in sdfg.states():
        if state in inside:
            continue
        for access in state.data_nodes():
            if access.data != data:
                continue
            reads = [(e, e.data.get_src_subset(e, state)) for e in state.out_edges(access) if not e.data.is_empty()]
            reads += [(e, e.data.get_dst_subset(e, state)) for e in state.in_edges(access) if e.data.wcr is not None]
            for e, sub in reads:
                sub = sub if sub is not None else e.data.subset
                for d, j, offset in sig:
                    begin, end, _ = sub.ndrange()[d]
                    if not (
                        symbolic.provably_nonnegative(begin - ref[j][0] - offset, SymbolResolver().facts_at(state))
                        and symbolic.provably_nonnegative(ref[j][1] + offset - end, SymbolResolver().facts_at(state))
                    ):
                        return f"{data}, filled beyond the lanes, is read outside them in {state.label}"
    return None


def control_flow_reads_outside(loop: LoopRegion, sdfg: sd.SDFG) -> OrderedSet:
    """Containers read by conditions and interstate edges outside ``loop``."""
    inside = OrderedSet([loop]) | OrderedSet(loop.all_control_flow_blocks())
    names = OrderedSet()
    for edge in sdfg.all_interstate_edges():
        if edge.src not in inside or edge.dst not in inside:
            names.update(edge.data.free_symbols)
    for region in sdfg.all_control_flow_regions():
        if region in inside:
            continue
        if isinstance(region, ConditionalBlock):
            names.update(s for c, _ in region.branches if c is not None for s in c.get_free_symbols())
        elif isinstance(region, LoopRegion):
            for code in (region.loop_condition, region.init_statement, region.update_statement):
                if code is not None:
                    names.update(code.get_free_symbols())
    return OrderedSet(n for n in names if n in sdfg.arrays)


def axis_dim(entry: nodes.MapEntry, axis: tuple, taken: tuple[int, ...] = ()) -> int | None:
    """The first dimension of ``entry``'s map spanning ``axis``, other than ``taken``, or ``None``."""
    return next(
        (
            d
            for d, r in enumerate(entry.map.range)
            if d not in taken and all(symbolic.provably_equal(x, y) for x, y in zip(r, axis))
        ),
        None,
    )


def share_lane_axes(facts: LaneFacts) -> None:
    """Widen each lane map's one lane dimension to every axis all lane maps span, in the first lane map's order."""
    first = facts.lanes[0][1]
    for d, axis in enumerate(first.map.range):
        if d in facts.dims[first]:
            continue
        found = {entry: axis_dim(entry, axis, facts.dims[entry]) for owner, entry in facts.lanes}
        if all(dim is not None for dim in found.values()):
            for entry, dim in found.items():
                facts.dims[entry] += (dim,)
    order = sorted(range(len(facts.dims[first])), key=lambda j: facts.dims[first][j])
    for owner, entry in facts.lanes:
        facts.dims[entry] = tuple(facts.dims[entry][j] for j in order)


def common_axis(maps: list[tuple[SDFGState, nodes.MapEntry]]) -> tuple:
    """The one range most of ``maps`` span."""
    counts: dict[str, tuple[int, tuple]] = {}
    for owner, entry in maps:
        for r in OrderedSet(str(r) for r in entry.map.range):
            seen, axis = counts.get(r, (0, None))
            counts[r] = (seen + 1, axis or next(q for q in entry.map.range if str(q) == r))
    return max(counts.values(), key=lambda c: c[0])[1]


def gather_axis_lanes(facts: LaneFacts) -> str | None:
    """Re-gather ``facts.lanes`` around the one range most of the body's top-level maps span: a map spanning it is a
    lane, a map without it that holds maps is transparent and its maps are gathered in turn. Why not, or ``None``."""
    axis = common_axis(facts.lanes)
    pending, facts.lanes = list(facts.lanes), []
    while pending:
        state, entry = pending.pop(0)
        d = axis_dim(entry, axis)
        if d is not None:
            facts.lanes.append((state, entry))
            facts.dims[entry] = (d,)
            continue
        inner = [n for n in state.scope_children()[entry] if isinstance(n, nodes.MapEntry)]
        if not inner:
            return f"map {entry.map.label} spans {entry.map.range}, not the lane axis {axis}"
        facts.transparent.append((state, entry))
        pending.extend((state, n) for n in inner)
    if facts.shared and facts.lanes:
        share_lane_axes(facts)
    return None


def fresh_lane_names(facts: LaneFacts, count: int) -> list[str]:
    """Names for the common lanes that no lane map's parameter takes: a map's own dimensions stay inside it, and
    may carry another map's lane parameter name."""
    taken = OrderedSet(p for owner, entry in facts.lanes for p in entry.map.params)
    return [find_new_name(f"__lane{j}", taken) for j in range(count)]


def tiled_spans(lane_syms: list, ref: sbs.Range, tile: int) -> tuple[list[tuple], sbs.Range]:
    """Each lane's ``(first, last)`` span and the lane map's range: the last lane steps by ``tile`` and spans the
    ``tile`` positions from it, the last tile stopping at the range's end."""
    spans = [(lane, lane) for lane in lane_syms]
    if tile > 1:
        begin, end, step = ref[-1]
        spans[-1] = (lane_syms[-1], sympy.Min(lane_syms[-1] + tile - 1, end))
        ref = sbs.Range(list(ref)[:-1] + [(begin, end, tile)])
    return spans, ref


def with_viewed(loop: LoopRegion, names: OrderedSet[str]) -> OrderedSet[str]:
    """``names`` and every container that one of them views, directly or through another view, in ``loop``."""
    viewed: dict[str, OrderedSet[str]] = {}
    for state in loop.states():
        for e in state.edges():
            if (
                isinstance(e.src, nodes.AccessNode)
                and isinstance(e.dst, nodes.AccessNode)
                and is_view_binding(state, e)
            ):
                for view, container in ((e.src, e.dst), (e.dst, e.src)):
                    if isinstance(view.desc(state.sdfg), dt.View):
                        viewed.setdefault(view.data, OrderedSet()).add(container.data)
    found, pending = OrderedSet(names), list(names)
    while pending:
        for container in viewed.get(pending.pop(), ()):
            if container not in found:
                found.add(container)
                pending.append(container)
    return found


def lane_refusal(loop: LoopRegion, sdfg: sd.SDFG, facts: LaneFacts, axis: bool = False) -> str | None:
    """Why ``loop`` cannot become one parallel map over its maps' common range with the loop inside, or ``None``.

    The body may be any control flow of states, branches and loops. Every top-level map in it must span the same
    range: these are the lanes. With ``axis`` the lane is the one axis the maps share, at any position of each map,
    which keeps its other dimensions inside the loop; a map without that axis that holds lane maps runs whole on
    each lane, like code outside the maps. A container a map writes must be indexed ``lane + c`` (``c`` loop-invariant) by
    every access, so no lane ever touches another lane's element; Copy/Fill nodes outside the maps count as maps
    when their range is exactly the lanes, or is a whole-dimension Fill whose remainder is dead
    (:func:`wide_fill_refusal`). Everything else must be lane-independent: control flow and code outside
    the maps may not read what the maps write, and what it writes becomes a private copy per lane, so it must not be
    observed outside the loop.
    """
    for block in loop.all_control_flow_blocks():
        if not isinstance(block, (SDFGState, AbstractControlFlowRegion)):
            return f"{type(block).__name__} {block.label} in the body"
    if not facts.lanes:
        return "no map in the body"
    if axis:
        reason = gather_axis_lanes(facts)
        if reason is not None:
            return reason
    ref_state, ref_entry = facts.lanes[0]
    lane_dims = {
        entry: list(facts.dims[entry]) if axis else list(range(len(entry.map.range))) for state, entry in facts.lanes
    }
    ref = sbs.Range([ref_entry.map.range[d] for d in lane_dims[ref_entry]])
    lanes = fresh_lane_names(facts, len(lane_dims[ref_entry]))
    invariant = (OrderedSet(sdfg.symbols) | OrderedSet(sdfg.constants)) - loop_analysis.assigned_symbols(loop)
    renames = {}
    for state, entry in facts.lanes:
        own = sbs.Range([entry.map.range[d] for d in lane_dims[entry]])
        if len(own) != len(ref) or not all(
            symbolic.provably_equal(x, y) for r, q in zip(own, ref) for x, y in zip(r, q)
        ):
            return f"map {entry.map.label} spans {entry.map.range}, not {ref}"
        renames[entry] = {entry.map.params[d]: lane for d, lane in zip(lane_dims[entry], lanes)}
        if any(not c.startswith("IN_") for c in entry.in_connectors):
            return f"map {entry.map.label} has a dynamic range"
    if all(symbolic.provably_equal(b, e) for b, e, _ in ref):
        return "the maps span a single lane"
    if not OrderedSet(str(s) for s in ref.free_symbols) <= invariant:
        return f"the lane range {ref} changes inside the loop"

    accesses: dict[str, list[tuple[bool, tuple[LaneDim, ...] | None]]] = {}
    uniform = (OrderedSet(), OrderedSet())  # (reads, writes) of lane-independent code
    top_names = OrderedSet()
    wide = []
    for state, entry in facts.lanes:
        found = map_accesses(state, entry)
        if found is None:
            return "a nested SDFG's indices cannot be restated in its containers'"
        for data, subset, write in found:
            accesses.setdefault(data, []).append((write, lane_signature(subset, renames[entry], lanes, invariant)))
    # The code no lane map holds: outside the maps, or in a transparent map around them
    in_lanes = {node for state, entry in facts.lanes for node in state.scope_subgraph(entry).nodes()}
    for state in loop.states():
        for node in state.nodes():
            if node in in_lanes or isinstance(node, (nodes.MapEntry, nodes.MapExit)):
                continue
            if state.entry_node(node) is not None and not any(
                state.entry_node(node) is entry for _, entry in facts.transparent
            ):
                continue
            if isinstance(node, nodes.AccessNode):
                top_names.add(node.data)
                # A copy through the exit of a transparent map moves the whole lane axis from every lane
                leaving = next(
                    (
                        e
                        for e in state.out_edges(node)
                        if isinstance(e.dst, nodes.MapExit)
                        and not e.data.is_empty()
                        and e.data.other_subset is not None
                    ),
                    None,
                )
                if leaving is not None:
                    return f"a copy of {node.data} leaves map {leaving.dst.map.label} through its exit"
                for e in state.out_edges(node):
                    if isinstance(e.dst, nodes.AccessNode) and not e.data.is_empty():
                        if axis and is_view_binding(state, e):
                            continue  # aliases, checked by view_keeps_lane
                        if e.data.wcr is None and not is_view_binding(state, e):
                            src_sig = footprint_signature(copy_side(e, state, True), ref, invariant, axis)
                            dst_sig = footprint_signature(copy_side(e, state, False), ref, invariant, axis)
                            if lane_copy(src_sig, dst_sig, ref, axis):
                                accesses.setdefault(node.data, []).append((False, src_sig))
                                accesses.setdefault(e.dst.data, []).append((True, dst_sig))
                                facts.copies.append((state, e, src_sig, dst_sig))
                                continue
                        uniform[0].add(node.data)
                        uniform[1].add(e.dst.data)
            elif isinstance(node, ELEMENTWISE_LIBRARY_NODES):
                reason = elementwise_refusal(state, node, ref, invariant, accesses, uniform, facts.narrow, wide, axis)
                if reason is not None:
                    return reason
            else:
                for e in state.all_edges(node):
                    if not e.data.is_empty():
                        uniform[e.src is node].update(edge_containers(state, e))
                        if e.src is node and e.data.wcr is not None:
                            uniform[0].update(edge_containers(state, e))
    uniform[0].update(name for name in loop_analysis.control_reads(loop) if name in sdfg.arrays)
    # A library node over a view of a container touches the container, all of its lanes
    uniform = (with_viewed(loop, uniform[0]), with_viewed(loop, uniform[1]))

    lane_written = OrderedSet(d for d, found in accesses.items() if any(w for w, _ in found))
    outside = names_outside_loop(loop, sdfg)
    if any(entry.map.schedule in dtypes.GPU_SCHEDULES for _, entry in facts.lanes):
        # The lane map becomes a kernel, which would take a host pointer: CloudSC's ``llfall_host``, read by a guard
        for data in uniform[0] | uniform[1]:
            private = sdfg.arrays[data].transient and data not in outside
            if not private and not kernel_can_address(sdfg, data, loop):
                return f"host code around the kernels accesses {data}, which no kernel can address"
    for data in uniform[1] | lane_written:
        desc = sdfg.arrays[data]
        private = desc.transient and data not in outside
        if data in uniform[1]:
            if data in lane_written:
                return f"{data} is written both per lane and by lane-independent code"
            if not private:
                return f"lane-independent code writes {data}, which is observed outside the loop"
            continue
        if isinstance(desc, dt.View) and not (axis and view_keeps_lane(loop, data, ref, invariant)):
            return f"the maps write through the view {data}"
        if data not in top_names and data not in uniform[0] and private:
            continue  # map-internal scratch: each lane gets its own copy
        if data in uniform[0]:
            return f"lane-independent code reads {data}, which the maps write per lane"
        signatures = [sig for _, sig in accesses[data]]
        if signatures[0] is None or not all(s is not None and same_signature(signatures[0], s) for s in signatures):
            return f"{data} is accessed across lanes"
        facts.lane_containers.add(data)
    for node, edge in wide:
        sig = next((s for _, s in accesses.get(edge.dst.data, ()) if s), None)
        reason = wide_fill_refusal(loop, sdfg, node, edge, sig if edge.dst.data in facts.lane_containers else None, ref)
        if reason is not None:
            return reason
        facts.narrow.append((edge, sig))

    escaped = escaping_symbol(loop, sdfg)
    if escaped is not None:
        return f"symbol {escaped}, set in the loop, is read after it"
    return None


def analyze_lanes(loop: LoopRegion, sdfg: sd.SDFG, axis: bool = False, shared: bool = False) -> LaneFacts:
    facts = LaneFacts(lane_maps(loop), OrderedSet(), [], shared=shared)
    facts.refusal = lane_refusal(loop, sdfg, facts, axis)
    return facts


def move_loop_into_lane_maps(
    loop: LoopRegion, sdfg: sd.SDFG, axis: bool = False, shared: bool = False, tile: int = 1
) -> nodes.MapEntry:
    """Rewrite ``for(...) { body }`` into ``map(lanes) { for(...) { body' } }``, where ``body'`` runs every map of
    ``body`` on its own lane only. Each map keeps its scope, its lane dimensions narrowed to the one-iteration range
    ``[lane, lane]``, so no memlet inside it changes. With ``tile`` the last lane steps by ``tile`` and each lane
    sweeps the ``tile`` positions from it: lanes that never touch each other's points never touch each other's
    tiles. The caller has checked :func:`lane_refusal` with ``axis``.

    :returns: The entry of the new lane map.
    """
    facts = analyze_lanes(loop, sdfg, axis, shared)
    graph = loop.parent_graph
    ref_state, ref_entry = facts.lanes[0]
    lane_dims = {
        entry: list(facts.dims[entry]) if axis else list(range(len(entry.map.range))) for state, entry in facts.lanes
    }
    ref = sbs.Range([copy.deepcopy(ref_entry.map.range[d]) for d in lane_dims[ref_entry]])
    types = ref_entry.new_symbols(sdfg, ref_state, sdfg.symbols)
    taken = (
        OrderedSet(sdfg.symbols) | OrderedSet(sdfg.arrays) | OrderedSet(p for _, e in facts.lanes for p in e.map.params)
    )
    lane_syms = [
        symbolic.symbol(find_new_name(f"{ref_entry.map.params[d]}_lane", taken), types[ref_entry.map.params[d]])
        for d in lane_dims[ref_entry]
    ]

    state = helpers.nest_sdfg_subgraph(sdfg, gr.SubgraphView(graph, [loop]), keep_outside=facts.lane_containers)
    nsdfg = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
    for lane in lane_syms:
        nsdfg.sdfg.add_symbol(lane.name, lane.dtype)
        nsdfg.symbol_mapping[lane.name] = lane
    spans, ref = tiled_spans(lane_syms, ref, tile)
    for _, entry in facts.lanes:
        ranges = list(entry.map.range.ranges)
        for d, span in zip(lane_dims[entry], spans):
            ranges[d] = (span[0], span[1], 1)
        entry.map.range = sbs.Range(ranges)
    for edge, sig in facts.narrow:
        edge.data.subset = narrowed(edge.data.subset, sig, spans)
        edge.data.volume = edge.data.subset.num_elements()
    # Each copy between containers outside the maps moves only its lane's slice
    for copy_state, edge, src_sig, dst_sig in facts.copies:
        src, dst = copy_side(edge, copy_state, True), copy_side(edge, copy_state, False)
        # The side setters follow the memlet's own direction: a copy within one container names it on both ends
        edge.data.src_subset = narrowed(src, src_sig, spans)
        edge.data.dst_subset = narrowed(dst, dst_sig, spans)
        edge.data.volume = edge.data.subset.num_elements()

    # Over device maps the lane map is a host loop that launches them until the GPU specialization makes it the
    # kernel; left Default, schedule inference would make it a device map around the kernels it launches.
    on_device = any(e.map.schedule in dtypes.GPU_SCHEDULES for _, e in facts.lanes)
    schedule = dtypes.ScheduleType.Sequential if on_device else dtypes.ScheduleType.Default
    entry, _ = wrap_code_node_in_unit_map(state, nsdfg, schedule, "_lanes")
    entry.map.label = f"{loop.label}_lanes"
    entry.map.params = [lane.name for lane in lane_syms]
    entry.map.range = ref
    propagation.propagate_memlets_state(sdfg, state)
    return entry


@properties.make_properties
@transformation.explicit_cf_compatible
class MoveLoopIntoMap(transformation.MultiStateTransformation):
    """
    Moves a loop around a map into the map.

    With ``cfg_body`` the body may also be any control flow whose maps share one range (see :func:`lane_refusal`):
    the loop then moves into one map over that range and every map of the body runs on its own lane. With
    ``lane_axis`` the lane is the one axis the maps share, and each map keeps its other dimensions inside the
    loop; with ``shared_axes`` the lanes are every axis the maps share. A body of the classic one-state, one-map
    shape takes the classic path either way.
    """

    loop = transformation.PatternNode(LoopRegion)

    cfg_body = properties.Property(
        dtype=bool, default=False, desc="Also interchange a loop whose body is control flow over maps of one range"
    )
    lane_axis = properties.Property(
        dtype=bool, default=False, desc="With cfg_body, take as the lane the one axis the maps share"
    )
    shared_axes = properties.Property(
        dtype=bool, default=False, desc="With lane_axis, take as lanes every axis all the maps share"
    )
    lane_tile = properties.Property(
        dtype=int, default=1, desc="With cfg_body, positions of the last lane axis each lane sweeps inside the loop"
    )

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.loop)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        if self.cfg_body and single_map_body(self.loop) is None:
            return analyze_lanes(self.loop, sdfg, self.lane_axis, self.shared_axes).refusal is None

        # If loop information cannot be determined, fail.
        start = loop_analysis.get_init_assignment(self.loop)
        end = loop_analysis.get_loop_end(self.loop)
        step = loop_analysis.get_loop_stride(self.loop)
        itervar = self.loop.loop_variable
        if start is None or end is None or step is None or itervar is None:
            return False

        if step not in [-1, 1]:
            return False

        # Body must contain a single state
        if len(self.loop.nodes()) != 1 or not isinstance(self.loop.nodes()[0], SDFGState):
            return False
        body: SDFGState = self.loop.nodes()[0]

        # Body must have only a single connected component
        # NOTE: This is a strict check that can be potentially relaxed.
        # If only one connected component includes a Map and the others do not create RW dependencies, then we could
        # proceed with the transformation. However, that would be a case of an SDFG with redundant computation/copying,
        # which is unlikely after simplification transformations. Alternatively, we could try to apply the
        # transformation to each component separately, but this would require a lot more checks.
        if len(list(nx.weakly_connected_components(body._nx))) > 1:
            return False

        # Check if body contains exactly one map
        maps = [node for node in body.nodes() if isinstance(node, nodes.MapEntry)]
        if len(maps) != 1:
            return False

        map_entry = maps[0]
        map_exit = body.exit_node(map_entry)
        subgraph = body.scope_subgraph(map_entry)
        read_set, write_set = body.read_and_write_sets()

        # Check for iteration variable in map and data descriptors
        if str(itervar) in map_entry.free_symbols:
            return False
        for arr in read_set | write_set:
            if str(itervar) in set(map(str, sdfg.arrays[arr].free_symbols)):
                return False

        # Check that everything else outside the Map is independent of the loop's itervar
        for e in body.edges():
            if e.src in subgraph.nodes() or e.dst in subgraph.nodes():
                continue
            if e.dst is map_entry and isinstance(e.src, nodes.AccessNode):
                continue
            if e.src is map_exit and isinstance(e.dst, nodes.AccessNode):
                continue
            if str(itervar) in e.data.free_symbols:
                return False
            if isinstance(e.dst, nodes.AccessNode) and e.dst.data in read_set:
                # Outside the Map it runs once after the interchange: fine for a repeat of the same value, not for
                # what a later iteration reads back (``x[0] += 1`` ahead of the Map). The Map's own writes count too.
                return False
        for n in body.nodes():
            if n in subgraph.nodes():
                continue
            if str(itervar) in n.free_symbols:
                return False

        facts = SymbolResolver().facts_at(body)

        def test_subset_dependency(subset: sbs.Subset, mparams: set[int], read: bool) -> tuple[bool, list[int]]:
            dims = []
            for i, r in enumerate(subset):
                if not isinstance(r, (list, tuple)):
                    r = [r]
                fsymbols = set()
                for token in r:
                    if symbolic.issymbolic(token):
                        fsymbols = fsymbols.union({str(s) for s in token.free_symbols})
                if itervar in fsymbols:
                    if fsymbols.intersection(mparams):
                        return (False, [])
                    else:
                        # Strong checks, on writes only: a read stays in its lane whatever positions of the loop axis
                        # it spans (a growing prefix ``a[0:k + 1, i]`` included), because each lane keeps its loop
                        # order and the map-axis checks below refuse a read of another lane
                        if not permissive and not read:
                            # Only indices allowed
                            if len(r) > 1 and r[0] != r[1]:
                                return (False, [])
                            derivative = diff(r[0], symbol(itervar))
                            # Index function must be injective
                            if not any(
                                symbolic.ask(symbolic.Relation(symbolic.RelationKind.LT, lhs, rhs), facts)
                                is symbolic.Truth.TRUE
                                for lhs, rhs in ((0, derivative), (derivative, 0))
                            ):
                                return (False, [])
                        dims.append(i)
            return (True, dims)

        # Check that Map memlets depend on itervar in a consistent manner
        # a. A container must either not depend at all on itervar, or depend on it always in the same dimensions.
        # b. Abort when a dimension depends on both the itervar and a Map parameter.
        # Only a container the body writes can carry a dependence from one loop iteration to the next; a read-only
        # one may be read at any positions (its propagated subset can be a union such as ``Min(0, i):Max(i, N)``).
        mparams = set(map_entry.map.params)
        data_dependency = dict()
        written = {n.data for n in subgraph.nodes() if isinstance(n, nodes.AccessNode) and is_written(body, n)}
        written |= {e.data.data for e in body.out_edges(body.exit_node(map_entry)) if e.data.data}
        for e in body.edges():
            if e.src in subgraph.nodes() and e.dst in subgraph.nodes():
                if itervar in e.data.free_symbols and e.data.data in written:
                    e.data.try_initialize(sdfg, subgraph, e)
                    for i, subset in enumerate((e.data.src_subset, e.data.dst_subset)):
                        if subset:
                            if i == 0:
                                access = body.memlet_path(e)[0].src
                            else:
                                access = body.memlet_path(e)[-1].dst
                            passed, dims = test_subset_dependency(subset, mparams, read=i == 0)
                            if not passed:
                                return False
                            if dims:
                                if access.data in data_dependency:
                                    if data_dependency[access.data] != dims:
                                        return False
                                else:
                                    data_dependency[access.data] = dims

        # A container both read and written INSIDE the map may carry a dependence from one loop
        # iteration to the next. The interchange only preserves it while that dependence stays
        # inside a single map lane; a read/write pair that lands on different positions of a
        # map-parameter axis (``a[i-1, j+1]`` read vs ``a[i, j]`` write) crosses lanes, and after
        # the swap the lanes run concurrently -- a race. Refuse. The ``for(seq) { map }``
        # recurrence sweeps this pass exists for (TSVC s231 / s233 / s235,
        # ``aa[j, i] = aa[j-1, i] + ...``) carry only on the loop axis and read the map axis at the
        # same position, so they still interchange.
        lane_reads: list[tuple[str, sbs.Subset]] = []
        lane_writes: list[tuple[str, sbs.Subset]] = []
        for e in body.edges():
            if e.src not in subgraph.nodes() or e.dst not in subgraph.nodes():
                continue
            if e.data is None or e.data.data is None:
                continue
            if isinstance(e.src, nodes.NestedSDFG) or isinstance(e.dst, nodes.NestedSDFG):
                continue  # coarse connector memlet; the descent below reads the precise indices
            path = body.memlet_path(e)
            src, dst = path[0].src, path[-1].dst
            if isinstance(src, nodes.AccessNode) and src.data == e.data.data:
                sub = e.data.get_src_subset(e, body) or e.data.subset
                if sub is not None:
                    lane_reads.append((src.data, sub))
            if isinstance(dst, nodes.AccessNode) and dst.data == e.data.data:
                sub = e.data.get_dst_subset(e, body) or e.data.subset
                if sub is not None:
                    lane_writes.append((dst.data, sub))
        for node in subgraph.nodes():
            if isinstance(node, nodes.NestedSDFG):
                if scatters_off_lane(body, node, mparams):
                    return False
                if not _collect_nested_lane_accesses(body, node, lane_reads, lane_writes):
                    return False
        for wdata, wsub in lane_writes:
            for rdata, rsub in lane_reads:
                if rdata == wdata and _differs_on_map_axis(rsub, wsub, mparams):
                    return False
        # A container the map hands on without conflict resolution is shared by all lanes: the loop order kept lanes
        # of different iterations apart, the interchange runs them at once. Every access to it must stay in its lane,
        # by a map parameter, or two lanes may meet on one element (a scatter ``y[idx[i]]`` injective per color only).
        exported = OrderedSet(e.data.data for e in body.out_edges(map_exit) if e.data.data and e.data.wcr is None)
        if symbolic.simplify(map_entry.map.range.num_elements()) != 1:
            found = map_accesses(body, map_entry)
            if found is None or any(a[0] in exported and not pins_lane(a[1], mparams) for a in found):
                return False

        return True

    def apply(self, graph: ControlFlowRegion, sdfg: sd.SDFG):
        if self.cfg_body and single_map_body(self.loop) is None:
            move_loop_into_lane_maps(self.loop, sdfg, self.lane_axis, self.shared_axes, self.lane_tile)
            return
        body: sd.SDFGState = self.loop.nodes()[0]
        itervar = self.loop.loop_variable

        for node in body.nodes():
            if isinstance(node, nodes.MapEntry):
                map_entry = node
            if isinstance(node, nodes.MapExit):
                map_exit = node

        # nest map's content in sdfg
        map_subgraph = body.scope_subgraph(map_entry, include_entry=False, include_exit=False)
        # The nested SDFG binds the iterator
        nsdfg = helpers.nest_state_subgraph(sdfg, body, map_subgraph, bound_inside={itervar})
        nested_state: SDFGState = nsdfg.sdfg.nodes()[0]

        # replicate loop in nested sdfg
        inner_loop = LoopRegion(
            self.loop.label,
            self.loop.loop_condition,
            self.loop.loop_variable,
            self.loop.init_statement,
            self.loop.update_statement,
            self.loop.inverted,
            nsdfg.sdfg,
            self.loop.update_before_condition,
        )
        # The replica is the same loop around the nest: it stays as pinned as the original
        inner_loop.pinned_by = self.loop.pinned_by
        inner_loop.add_node(nested_state, is_start_block=True)
        nsdfg.sdfg.remove_node(nested_state)
        nsdfg.sdfg.add_node(inner_loop, is_start_block=True)

        # ``body`` was created inside the LoopRegion, so its label is only unique *there*.
        #  Hoisting it into ``graph`` with a raw ``add_node`` bypasses the block-name
        #  uniquifier that ``add_state`` applies, and the label it carries is a fixed one
        #  (``LoopToMap`` names every one of them ``single_state_body``). The second loop in
        #  a region to go through LoopToMap + this transformation therefore produced a
        #  duplicate, and ``validate_sdfg`` rejects the SDFG with "Found multiple blocks with
        #  the same name". Rename against the labels actually present rather than the CFG's
        #  cached ``_labels`` set, which a re-parenting like this one leaves stale.
        body.label = find_new_name(body.label, {block.label for block in graph.nodes()})
        graph.add_node(body, is_start_block=(graph.start_block is self.loop), ensure_unique_name=True)
        for ie in graph.in_edges(self.loop):
            graph.add_edge(ie.src, body, ie.data)
        for oe in graph.out_edges(self.loop):
            graph.add_edge(body, oe.dst, oe.data)
        graph.remove_node(self.loop)

        if itervar in sdfg.symbols:
            sdfg.remove_symbol(itervar)
        # The replicated loop binds its iterator inside the nest now, which therefore neither declares nor maps it
        if itervar in nsdfg.sdfg.symbols:
            nsdfg.sdfg.remove_symbol(itervar)
        nsdfg.symbol_mapping.pop(itervar, None)

        # Add missing data/symbols. The iterator of a loop around the nest is no SDFG symbol, but it is defined here.
        defined = body.symbols_defined_at(map_entry)
        for s in nsdfg.sdfg.free_symbols:
            if s in nsdfg.symbol_mapping:
                continue
            if s in defined and s not in sdfg.arrays:
                nsdfg.symbol_mapping[s] = s
                if s not in nsdfg.sdfg.symbols:
                    nsdfg.sdfg.add_symbol(s, defined[s])
            elif s in sdfg.arrays:
                desc = sdfg.arrays[s]
                access = body.add_access(s)
                conn = nsdfg.sdfg.add_datadesc(s, copy.deepcopy(desc))
                nsdfg.sdfg.arrays[s].transient = False
                nsdfg.add_in_connector(conn)
                body.add_memlet_path(access, map_entry, nsdfg, memlet=Memlet.from_array(s, desc), dst_conn=conn)
            else:
                raise NotImplementedError(f"Free symbol {s} is neither a symbol nor data.")
        to_delete = set()
        for s in nsdfg.symbol_mapping:
            if s not in nsdfg.sdfg.free_symbols:
                to_delete.add(s)
        for s in to_delete:
            del nsdfg.symbol_mapping[s]

        # propagate scope for correct volumes
        scope_tree = ScopeTree(map_entry, map_exit)
        scope_tree.parent = ScopeTree(None, None)
        # The first execution helps remove apperances of symbols
        # that are now defined only in the nested SDFG in memlets.
        propagation.propagate_memlets_scope(sdfg, body, scope_tree)

        # ``is_symbol_unused`` walks every descriptor, every state and every interstate edge PER
        # symbol. It never reads ``sdfg.symbols``, and ``remove_symbol`` touches only that (plus the
        # PARENT nested-SDFG node's symbol_mapping, which lives outside ``sdfg``), so one union of
        # the used names answers all of them.
        used_symbols = set()
        for desc in sdfg.arrays.values():
            used_symbols.update(str(s) for s in desc.free_symbols)
        for state in sdfg.states():
            used_symbols.update(state.free_symbols)
        for e in sdfg.all_interstate_edges():
            used_symbols.update(e.data.free_symbols)
        for s in to_delete:
            if s not in used_symbols:
                sdfg.remove_symbol(s)

        sdfg.reset_cfg_list()


def wrap_code_node_in_unit_map(
    state: SDFGState, node: nodes.CodeNode, schedule: dtypes.ScheduleType, suffix: str = "_umap"
) -> tuple[nodes.MapEntry, nodes.MapExit]:
    """
    Wraps a free (top-level) code node in a one-iteration map of the given schedule, so that the
    node executes inside that scope instead of at the state's top level.

    All edges of the node are rerouted through the new map entry/exit. Edges without connectors
    (empty dependency memlets, common in autodiff-generated graphs) are rerouted without
    connectors instead of being turned into ``IN_None``/``OUT_None`` connector names.

    :param state: The state in which the code node resides.
    :param node: The code node to wrap. Must be at the top level of the state.
    :param schedule: The schedule of the new map.
    :param suffix: Appended to the node's label to name the map and its parameter.
    :return: The new map entry and exit nodes.
    """
    me, mx = state.add_map(node.label + suffix, {node.label + suffix + "i": "0:1"}, schedule=schedule)
    in_edges = list(state.in_edges(node))
    out_edges = list(state.out_edges(node))
    me.in_connectors = {("IN_" + e.dst_conn): None for e in in_edges if e.dst_conn is not None}
    me.out_connectors = {("OUT_" + e.dst_conn): None for e in in_edges if e.dst_conn is not None}
    mx.in_connectors = {("IN_" + e.src_conn): None for e in out_edges if e.src_conn is not None}
    mx.out_connectors = {("OUT_" + e.src_conn): None for e in out_edges if e.src_conn is not None}

    # A data edge to/from the wrapped code node always carries a named connector, so a connector-less
    # edge must be an empty-memlet ORDERING edge -- routing a non-empty memlet with no IN_/OUT_
    # connector would silently drop its data path; assert the invariant to fail loud. Every new edge
    # gets its own Memlet: never hand two live edges the same object.
    for e in in_edges:
        state.remove_edge(e)
        if e.dst_conn is None:
            assert e.data is None or e.data.is_empty(), (
                f"connector-less in-edge into {node.label} carries a non-empty memlet {e.data}"
            )
            state.add_edge(e.src, e.src_conn, me, None, Memlet())
            state.add_edge(me, None, e.dst, None, Memlet())
        else:
            state.add_edge(e.src, e.src_conn, me, "IN_" + e.dst_conn, copy.deepcopy(e.data))
            state.add_edge(me, "OUT_" + e.dst_conn, e.dst, e.dst_conn, copy.deepcopy(e.data))
    for e in out_edges:
        state.remove_edge(e)
        if e.src_conn is None:
            assert e.data is None or e.data.is_empty(), (
                f"connector-less out-edge from {node.label} carries a non-empty memlet {e.data}"
            )
            state.add_edge(e.src, None, mx, None, Memlet())
            state.add_edge(mx, None, e.dst, e.dst_conn, Memlet())
        else:
            state.add_edge(e.src, e.src_conn, mx, "IN_" + e.src_conn, copy.deepcopy(e.data))
            state.add_edge(mx, "OUT_" + e.src_conn, e.dst, e.dst_conn, copy.deepcopy(e.data))

    # Keep the node inside the new scope even if it has no (remaining) inputs
    if len(in_edges) == 0:
        state.add_nedge(me, node, Memlet())

    return me, mx
