# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Which axes of a map own the elements its write-conflict-resolved outputs update, and which ones it reduces.

A map accumulating into elements that only some of its axes name (tsvc ``s176``'s ``a[i] += b[...] * c[j]``, QE
``addusxx_g``'s ``rhoc[nl[ig]] += aux[na, ig]`` with ``nl`` declared ``DISTINCT``) updates each element from every
iteration of the other axes. Walked with the owner axes outside and the reduced ones in order inside, one iteration of
the owner axes updates its elements alone, so no update needs an atomic. The CPU shares the owner axes out over the
OpenMP team (:mod:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes`), the GPU makes them the
kernel's threads (:mod:`~dace.transformation.passes.gpu_specialization.owner_axes_to_threads`); both read the
classification here.
"""

import itertools
from typing import Any

import sympy
from ordered_set import OrderedSet

from dace import Memlet, subsets, symbolic
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlet
from dace.sdfg.state import LoopRegion, SDFGState, SymbolResolver
from dace.transformation.dataflow.wcr_conversion import (
    injective_entries,
    loaded_from_injective_point,
    read_only_outward,
)
from dace.transformation.passes.analysis.element_ranges import segment_owned_params
from dace.transformation.passes.analysis.smt_dependence import prove_disjoint_access_boxes


def writes_meet(state: SDFGState, entry: nodes.MapEntry, name: str, params: set[str]) -> bool:
    """Whether two writes of ``name`` at the exit of ``entry`` may reach one element from different iterations of
    ``params``, although each write alone is distinct in them: ``a[j] += x`` beside ``a[j + 1] += y``, or
    ``c[i, j] += x`` beside ``c[j, i] += y``. They do not when every write names the same index in the dimensions that
    name ``params``, or when the elements the whole map writes through them are disjoint."""
    exit_node = state.exit_node(entry)
    edges = [e for e in state.in_edges(exit_node) if not e.data.is_empty() and e.data.data == name]
    if len(edges) < 2:
        return False
    written = [e.data.get_dst_subset(e, state) for e in edges]
    if any(subset is None for subset in written):
        return True
    if one_position(written, params):
        return False
    windows = [propagate_memlet(state, Memlet(data=name, subset=w), entry, False).subset for w in written]
    return windows_meet(windows, SymbolResolver().facts_at(state, entry))


def one_position(written: list[subsets.Subset], params: set[str]) -> bool:
    """Whether every write of ``written`` names the same index in the dimensions that name ``params``, and some
    dimension does."""
    positions = [
        [(dim, *rng) for dim, rng in enumerate(subset.ndrange()) if params & {str(s) for e in rng for s in names_of(e)}]
        for subset in written
    ]
    return bool(positions[0]) and all(same_position(positions[0], other) for other in positions[1:])


def windows_meet(windows: list[subsets.Subset], facts: symbolic.Facts) -> bool:
    """Whether two of ``windows``, the elements each write reaches over its whole scope, may share one."""
    return any(
        subsets.intersects(first, second, facts) is not symbolic.Truth.FALSE
        for first, second in itertools.combinations(windows, 2)
    )


def names_of(expression: Any) -> set[sympy.Symbol]:
    """The free symbols of a bound of a range, a number having none."""
    return symbolic.pystr_to_symbolic(expression).free_symbols


def same_position(first: list[tuple], second: list[tuple]) -> bool:
    """Whether two lists of ``(dimension, begin, end, step)`` name the same dimensions at the same bounds."""
    return len(first) == len(second) and all(
        a[0] == b[0] and all(symbolic.provably_equal(x, y) for x, y in zip(a[1:], b[1:])) for a, b in zip(first, second)
    )


def reduction_output_params(state: SDFGState, entry: nodes.MapEntry) -> set[str] | None:
    """The parameters of ``entry`` that index its write-conflict-resolved outputs.

    ``None`` when there is nothing to split: no such output, outputs indexed by DIFFERENT parameters
    (no one order serves them all), two writes of one container that meet across them (:func:`writes_meet`),
    every parameter indexes them (no axis is reduced) or none does
    (a reduction to one element, which OpenMP's ``reduction`` clause already serves), or a data-dependent
    scatter of rows (a dynamic write whose first dimension no parameter indexes, cp2k_trs4's
    ``sink[x0[i0], t0, t1]``): its parallel axis is the one that scatters, which
    the ``range_private`` implementation of
    :mod:`~dace.transformation.passes.cpu_specialization.range_private_scatter` serves by rows.
    """
    params = set(entry.map.params)
    indexing: set[str] | None = None
    for edge in state.in_edges(state.exit_node(entry)):
        if edge.data.is_empty() or edge.data.wcr is None:
            continue
        # The output's elements: a copy into the exit may name the container it reads instead.
        written = edge.data.get_dst_subset(edge, state)
        if written is None:
            return None
        begin, end, _ = written.ndrange()[0]
        used = {str(symbol) for symbol in written.free_symbols} & params
        if edge.data.dynamic and begin != end and not ({str(s) for s in written[0][0].free_symbols} & params):
            used = injective_scatter_params(state, entry, edge)
            if not used:
                return None
        if indexing is not None and used != indexing:
            return None
        indexing = used
    if not indexing or indexing == params:
        return None
    outputs = OrderedSet(e.data.data for e in state.in_edges(state.exit_node(entry)) if e.data.wcr is not None)
    if any(writes_meet(state, entry, name, indexing) for name in outputs):
        return None
    return indexing


def injective_scatter_params(
    state: SDFGState, entry: nodes.MapEntry, edge: MultiConnectorEdge, chain: list[nodes.MapEntry] | None = None
) -> set[str]:
    """The parameters of ``entry`` along which every write a nested SDFG makes through ``edge`` lands on a distinct
    element, the same one for all of them (two tables, or two entries of one, meet across iterations): the write's
    index is loaded from an array with pairwise distinct entries (an ``DISTINCT`` fact), at an argument that moves with one axis ``p`` of ``entry`` alone, and whose range over the maps between ``entry`` and
    the nested SDFG is disjoint across ``p``. QE ``addusxx_g``'s ``rhoc[nl[ig]] += aux[na, ig]`` over ``(ig, na)`` is
    distinct in ``ig`` and reduced over ``na``; its blocked form over ``(iblock, na)`` with ``ig`` in
    ``[iblock * bs, min(NGMS, (iblock + 1) * bs))`` inside is distinct in ``iblock``. Empty when ``edge`` does not
    come out of a nested SDFG. ``chain`` (``entry`` and the maps perfectly nested in it, outermost first) counts
    the axes of all of them as ``entry``'s, for a nest
    :func:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes.collapse_onto_injective_scatter`
    would merge."""
    path = state.memlet_path(edge)
    nsdfg, conn = path[0].src, path[0].src_conn
    if not isinstance(nsdfg, nodes.NestedSDFG) or conn is None:
        return set()
    own = chain if chain is not None else [entry]
    own_exits = [state.exit_node(e) for e in own]
    inner_maps = [e.dst for e in path if isinstance(e.dst, nodes.MapExit) and e.dst not in own_exits]
    inner_ranges = {
        param: rng for exit_node in inner_maps for param, rng in zip(exit_node.map.params, exit_node.map.range)
    }
    own_ranges = {param: rng for e in own for param, rng in zip(e.map.params, e.map.range)}
    params = set(own_ranges)
    inner = nsdfg.sdfg
    writes = [
        e.data.get_dst_subset(e, st)
        for st in inner.states()
        for dn in st.data_nodes()
        if dn.data == conn
        for e in st.in_edges(dn)
        if not e.data.is_empty()
    ]
    if not writes or any(w is None for w in writes):
        return set()
    loops = {r.loop_variable for r in inner.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)}
    bindings = [(e, k, v) for e in inner.all_interstate_edges(recursive=True) for k, v in e.data.assignments.items()]
    assigned = {k for key, k, value in bindings}
    # ``(axis, dimension, table, first and last entry)`` of the proofs that hold for every write so far
    found: set[tuple] | None = None
    for write in writes:
        axes: set[tuple] = set()
        for dim, (begin, end, step) in enumerate(write.ndrange()):
            name = str(begin)
            binding = [(e, v) for e, k, v in bindings if k == name]
            # One assignment and no outer binding: that assignment is the index's only definition, so every write
            # through it stores at the loaded element, also when a guard (QE's ``ityp(na) == nt``) encloses both
            if begin != end or len(binding) != 1 or name in nsdfg.symbol_mapping:
                continue
            load = symbolic.pystr_to_symbolic(binding[0][1])
            if not isinstance(load, symbolic.Subscript) or len(load.args) != 2:
                continue
            array, index = str(load.args[0]), load.args[1]
            if array not in inner.arrays or not read_only_outward(inner, array):
                continue
            # The argument in the names of ``entry``'s state
            mapping = {}
            ok = True
            for sym in index.free_symbols:
                if str(sym) in assigned or str(sym) in loops or str(sym) not in nsdfg.symbol_mapping:
                    ok = False
                    break
                mapping[sym] = symbolic.pystr_to_symbolic(nsdfg.symbol_mapping[str(sym)])
            if not ok:
                continue
            outer_index = index.subs(mapping, simultaneous=True)
            # the range the inner maps sweep, which a begin such as ``iblock * bs`` ties to an outer axis
            lo, hi = outer_index, outer_index
            for param, (rb, re, rs) in inner_ranges.items():
                sym = next((t for t in outer_index.free_symbols if str(t) == param), None)
                if sym is None:
                    continue
                slope = sympy.diff(outer_index, sym)
                if rs != 1 or not slope.is_number or slope <= 0:
                    ok = False
                    break
                lo, hi = lo.subs(sym, rb), hi.subs(sym, re)
            if not ok:
                continue
            direct = injective_entries(inner, binding[0][0].src, array)
            offset = None if direct else injective_connector_offset(state, nsdfg, array)
            moving = {str(t) for t in lo.free_symbols | hi.free_symbols} & params
            if len(moving) != 1 and offset is not None:
                moving = {str(t) for t in (lo + offset).free_symbols | (hi + offset).free_symbols} & params
            if len(moving) != 1:
                continue
            (p,) = moving
            if not direct and not loaded_from_injective_point(inner, array, {p}):
                if offset is None:
                    continue
                lo, hi = lo + offset, hi + offset
            p_begin, p_end, p_step = own_ranges[p]
            if prove_disjoint_access_boxes([(lo, hi)], [(lo, hi)], p, p_begin, p_end, p_step) is True:
                axes.add((p, dim, array, lo, hi))
        found = axes if found is None else found & axes
    if found:
        return {proof[0] for proof in found}
    # Rows confined to segments of the iteration space own their updates as well (cp2k_trs4's block rows)

    return segment_owned_params(state, edge, {**inner_ranges, **own_ranges}) & set(own_ranges)


def injective_connector_offset(state: SDFGState, nsdfg: nodes.NestedSDFG, name: str) -> Any:
    """Where connector ``name`` of ``nsdfg`` starts in a one-dimensional caller array whose entries are pairwise
    distinct (``DISTINCT`` without sentinel) and that nothing writes, or ``None``: entry ``x`` of the connector is
    then entry ``offset + x`` of that array."""
    edges = [e for e in state.in_edges(nsdfg) if e.dst_conn == name and e.data.data is not None]
    if len(edges) != 1 or edges[0].data.subset is None or len(edges[0].data.subset) != 1:
        return None
    source = state.memlet_path(edges[0])[0].src
    if not isinstance(source, nodes.AccessNode) or source.data != edges[0].data.data:
        return None
    if not read_only_outward(state.sdfg, source.data) or not injective_entries(state.sdfg, state, source.data):
        return None
    return edges[0].data.subset[0][0]


def injective_scatters(
    state: SDFGState, entry: nodes.MapEntry, indexing: set[str]
) -> list[tuple[nodes.NestedSDFG, str, str]]:
    """``(nested SDFG, connector, container)`` of each dynamic write-conflict-resolved output of ``entry`` whose
    scatter is distinct along the ``indexing`` axes (:func:`injective_scatter_params`)."""
    return [
        (state.memlet_path(edge)[0].src, state.memlet_path(edge)[0].src_conn, edge.data.data)
        for edge in state.in_edges(state.exit_node(entry))
        if not edge.data.is_empty()
        and edge.data.wcr is not None
        and edge.data.dynamic
        and indexing <= injective_scatter_params(state, entry, edge)
        and not writes_meet(state, entry, edge.data.data, indexing)
    ]


def row_major_distinct(index: sympy.Expr, names: list[str], ranges: dict[str, Any]) -> bool:
    """Whether the linear ``index`` in the parameters ``names`` takes a distinct value for every point of their
    ``ranges`` (``(begin, end, step)`` each): the strides nest, each one the stride below times that axis's extent
    (a row-major flattening, ``(i * NH + j) * NH + k``), the smallest one positive. Any other form is not proven."""
    if any(name not in ranges or ranges[name][2] != 1 for name in names):
        return False
    symbols = {name: next(s for s in index.free_symbols if str(s) == name) for name in names}
    strides = {name: sympy.diff(index, symbol) for name, symbol in symbols.items()}
    rest = sympy.expand(index - sum(strides[name] * symbols[name] for name in names))
    if any(str(s) in names for expr in [rest, *strides.values()] for s in expr.free_symbols):
        return False
    extents = {
        name: symbolic.simplify(symbolic.as_expr(ranges[name][1]) - symbolic.as_expr(ranges[name][0]) + 1)
        for name in names
    }
    return any(
        strides[order[0]].is_positive
        and all(symbolic.provably_equal(strides[b], strides[a] * extents[a]) for a, b in zip(order, order[1:]))
        for order in itertools.permutations(names)
    )


def owned_by_iteration(
    subset: subsets.Subset | None,
    params: list[str],
    ranges: dict[str, Any] | None = None,
    *,
    allow_slice: bool = False,
) -> bool:
    """Whether ``subset`` is distinct per iteration of the map over ``params``: every parameter is, plus a term free of
    parameters, the index of a dimension of its own, and the other dimensions name no parameter. One dimension may name
    several parameters when ``ranges`` (``param -> (begin, end, step)``) show it a row-major flattening of them
    (:func:`row_major_distinct`). When ``allow_slice`` is True, parameter-free dimensions may span a slice (e.g. a
    fixed tile ``0:10, 0:10`` owned per iteration). ``None``, a copy naming its source alone, is not owned."""
    if subset is None:
        return False
    owners: list[str] = []
    for begin, end, step in subset.ndrange():
        # A bound may be a ``SymExpr``: ownership is about its exact form, not the overapproximation it carries.
        begin, end = symbolic.as_expr(begin), symbolic.as_expr(end)
        if not symbolic.provably_equal(begin, end):
            if allow_slice and not any(str(s) in params for s in begin.free_symbols | end.free_symbols):
                continue
            return False
        index = symbolic.pystr_to_symbolic(begin)
        named = [s for s in index.free_symbols if str(s) in params]
        if not named:
            continue
        if len(named) > 1:
            if ranges is None or not row_major_distinct(index, [str(s) for s in named], ranges):
                return False
        else:
            rest = symbolic.simplify(index - named[0])
            if any(str(s) in params for s in rest.free_symbols):
                return False
        owners.extend(str(s) for s in named)
    return sorted(owners) == sorted(params)


def rows_owned(state: SDFGState, entry: nodes.MapEntry, name: str) -> bool:
    """Whether every iteration of ``entry`` folds into rows of ``name`` no other iteration touches: the dimensions the
    exit names by one index are owned by the map's parameters (``out[j, 0:M]`` in a map over ``j``)."""
    ranges = dict(zip(entry.map.params, entry.map.range.ndrange()))
    for edge in state.in_edges(state.exit_node(entry)):
        if edge.data.data != name or edge.data.is_empty():
            continue
        fixed = [dim for dim in edge.data.subset.ndrange() if symbolic.equal(dim[0], dim[1]) is True]
        if not fixed or not owned_by_iteration(subsets.Range(fixed), entry.map.params, ranges):
            return False
    return not writes_meet(state, entry, name, set(entry.map.params))
