# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The values an integer array element may hold, as a function of its index.

``row_of = repeat(arange(n), 3); c_pos[a, h] = 3 * row_of[a] + first_hit[a, h]; x[k] = where(ok, c_pos[k // 3, k % 3],
3n)`` stores into ``x[k]`` a row of the block row ``k // 9`` or the dump row ``3n``. :func:`element_ranges` derives
that from the stores alone: ``x[k]`` lies in ``[3 * (k // 9), 3 * (k // 9) + 2]`` or in ``[3n, 3n]``.

Each store into the array is read off its tasklet: the written index is inverted into the enclosing map parameters
(``row_of[3 * r + q] = r`` with ``q`` in ``[0, 2]`` gives ``r = a // 3``), the stored expression is evaluated over the
ranges of what it reads, recursively, and a select (``c if p else d``) takes either branch. A store a nested SDFG makes
contributes the hull of its stored values, independent of the index (``first_hit``'s ``0`` or loop variable ``j`` in
``[1, 2]``). Anything else -- a copy, a library node, a store whose index does not invert, a value that is not affine
in what it reads -- gives no answer.

:func:`segment_rows` reads the answer as confinement: the rows ``x[k]`` names, for ``k`` in segment ``b`` of ``s``
consecutive indices, lie in ``[c * b + lo, c * b + hi]`` with ``hi - lo < c``, so two segments never name one row.
"""

import itertools
from typing import Any

import sympy

from dace import SDFG, dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.propagation import connector_offset_shift
from dace.sdfg.state import SDFGState, is_read, is_written
from dace.transformation.passes.analysis.array_facts import (
    SELECTS,
    assignment_value,
    extreme,
    scope_ranges,
    store_bounds,
)
from dace.transformation.passes.canonicalize import dead_stores as dre
from dace.transformation.passes.canonicalize.dead_stores import Reads

__all__ = ["scatter_rows", "segment_owned_params", "segment_rows"]

#: ``(lo, hi)``, inclusive.
Interval = tuple[Any, Any]

#: Integer casts a stored expression may spell (``int64_t(0)``): the value is the argument.
INTEGER_CASTS = frozenset({"int", "int8", "int16", "int32", "int64", "int8_t", "int16_t", "int32_t", "int64_t"})

#: How deep the reads of a stored value are followed, and how many alternatives one value may have.
DEPTH = 6
MAX_ALTERNATIVES = 8


def plain(expr: Any) -> Any:
    """``expr`` with DaCe's integer division and Python modulo spelled with ``floor``, which sympy reasons about."""
    expr = symbolic.pystr_to_symbolic(str(expr)) if not isinstance(expr, sympy.Basic) else expr
    replaced = {}
    for call in expr.atoms(sympy.Function):
        name = type(call).__name__
        if name == "py_floor" and len(call.args) == 2:
            replaced[call] = sympy.floor(plain(call.args[0]) / plain(call.args[1]))
        elif name in INTEGER_CASTS and len(call.args) == 1:
            replaced[call] = plain(call.args[0])
        elif name == "py_mod" and len(call.args) == 2:
            a, b = plain(call.args[0]), plain(call.args[1])
            replaced[call] = a - b * sympy.floor(a / b)
    return expr.xreplace(replaced) if replaced else expr


def by_name(expr: Any, values: dict[str, Any]) -> Any:
    """``expr`` with every symbol named in ``values`` replaced, matched by name (assumptions differ)."""
    return expr.xreplace({s: values[str(s)] for s in expr.free_symbols if str(s) in values})


def invert(written: list[Any], index: list[Any], ranges: list[tuple[str, Any, Any]]) -> dict[str, Any] | None:
    """The map parameters of a store at ``written`` as functions of the element ``index``: a dimension written at a
    parameter ``p`` gives ``p = a``, one written at ``c * p + q`` with ``q`` over ``[0, c - 1]`` gives ``p = a // c``
    and ``q = a - c * (a // c)``; a constant dimension constrains nothing. ``None`` for any other dimension."""
    bounds = {name: (lo, hi) for name, lo, hi in ranges}
    solved: dict[str, Any] = {}
    for w, a in zip(written, index, strict=True):
        w = plain(w)
        names = {str(s) for s in w.free_symbols}
        if not names:
            continue
        if isinstance(w, sympy.Symbol) and str(w) in bounds:
            solved[str(w)] = a
            continue
        if len(names) != 2 or not names <= bounds.keys():
            return None
        w = sympy.expand(w)
        slopes = {str(sym): w.coeff(sym) for sym in w.free_symbols}
        linear = sum(slopes[str(sym)] * sym for sym in w.free_symbols)
        if sympy.expand(w - linear) != 0:
            return None  # an offset or a product of parameters
        unit = [n for n, c in slopes.items() if c == 1]
        if len(unit) != 1:
            return None
        q = unit[0]
        p = next(n for n in slopes if n != q)
        c = slopes[p]
        if not (c.is_Integer and c > 1) or symbolic.simplify(bounds[q][0]) != 0:
            return None
        if symbolic.simplify(bounds[q][1] - (c - 1)) != 0:
            return None
        solved[p] = sympy.floor(a / c)
        solved[q] = a - c * sympy.floor(a / c)
    return solved


def evaluate(value: Any, reads: dict[str, list[Interval]]) -> list[Interval] | None:
    """The intervals ``value`` takes while each connector of ``reads`` takes one of its intervals."""
    if isinstance(value, SELECTS):
        parts = [evaluate(branch, reads) for branch in value.args[1:]]
        return None if None in parts else [i for part in parts for i in part]
    names = sorted(str(s) for s in value.free_symbols if str(s) in reads)
    out = []
    for choice in itertools.product(*(reads[n] for n in names)):
        ranges = [(n, lo, hi) for n, (lo, hi) in zip(names, choice, strict=True)]
        lo, hi = extreme(value, ranges, False), extreme(value, ranges, True)
        if lo is None or hi is None:
            return None
        out.append((lo, hi))
    return out if len(out) <= MAX_ALTERNATIVES else None


def nested_hull(node: nodes.NestedSDFG, conn: str) -> list[Interval] | None:
    """The values ``node``'s body stores into ``conn``, as intervals in the caller's symbols."""
    body = node.sdfg
    invariant = set(node.symbol_mapping)
    out = []
    for state in body.states():
        for dn in state.data_nodes():
            if dn.data != conn:
                continue
            for edge in state.in_edges(dn):
                if edge.data.is_empty():
                    continue
                bounds = store_bounds(body, state, edge, invariant)
                if bounds is None:
                    return None
                mapping = {k: symbolic.pystr_to_symbolic(str(v)) for k, v in node.symbol_mapping.items()}
                out.append(tuple(by_name(plain(b), mapping) for b in bounds))
    return out or None


def store_ranges(
    sdfg: SDFG, state: SDFGState, edge: Any, index: list[Any], depth: int, kept: frozenset[str] = frozenset()
) -> list[Interval] | None:
    """The intervals the store ``edge`` puts into element ``index`` of its array, in ``index``'s symbols and the
    enclosing parameters ``kept`` (a reader in the same scope iteration shares them)."""
    inner = state.memlet_path(edge)[0]
    source = inner.src
    if inner.data.wcr is not None:
        return None
    if isinstance(source, nodes.NestedSDFG):
        return nested_hull(source, inner.src_conn) if source.sdfg is not None else None
    if not isinstance(source, nodes.Tasklet):
        return None
    text = assignment_value(source)
    subset = inner.data.get_dst_subset(inner, state)
    ranges = scope_ranges(sdfg, state, source)
    if text is None or subset is None or ranges is None or any(b != e for b, e, _ in subset):
        return None
    solved = invert([b for b, _, _ in subset], index, ranges)
    if solved is None:
        return None
    reads: dict[str, list[Interval]] = {}
    for read in state.in_edges(source):
        if read.data.is_empty() or read.dst_conn is None:
            continue
        desc = sdfg.arrays[read.data.data]
        if desc.dtype == dtypes.bool_:
            continue  # a select's condition
        at = read.data.get_src_subset(read, state)
        if at is None or any(b != e for b, e, _ in at):
            return None
        # A transient written in this very scope iteration shares its parameters with the reader
        local = frozenset(n for n, _, _ in ranges) if scope_local(state, read.data.data, source) else frozenset()
        found = element_ranges(sdfg, read.data.data, [b for b, _, _ in at], depth - 1, local)
        if found is None:
            return None
        reads[read.dst_conn] = found
    value = plain(symbolic.pystr_to_symbolic(text))
    intervals = evaluate(value, reads)
    if intervals is None:
        return None
    # The parameters the index fixes become functions of it; the others take their extremes
    free = [(n, lo, hi) for n, lo, hi in ranges if n not in solved and n not in kept]
    out = []
    for lo, hi in intervals:
        lo, hi = by_name(plain(lo), solved), by_name(plain(hi), solved)
        lo, hi = extreme(lo, free, False), extreme(hi, free, True)
        if lo is None or hi is None:
            return None
        out.append((lo, hi))
    return out


def scope_chain(state: SDFGState, node: nodes.Node) -> list[nodes.MapEntry]:
    """The map entries enclosing ``node`` in ``state``, innermost first."""
    chain = []
    scope = state.entry_node(node)
    while scope is not None:
        chain.append(scope)
        scope = state.entry_node(scope)
    return chain


def scope_local(state: SDFGState, name: str, reader: nodes.Node) -> bool:
    """Whether every store into the transient ``name`` is in ``state``, in a map scope that holds ``reader``."""
    desc = state.sdfg.arrays[name]
    if not desc.transient:
        return False
    scopes = []
    scope = state.entry_node(reader)
    while scope is not None:
        scopes.append(scope)
        scope = state.entry_node(scope)
    for other in state.sdfg.states():
        for dn in other.data_nodes():
            if dn.data == name and is_written(other, dn) and other is not state:
                return False
    stores = [e for dn in state.data_nodes() if dn.data == name for e in state.in_edges(dn) if not e.data.is_empty()]
    return bool(stores) and all(state.entry_node(state.memlet_path(e)[0].src) in scopes for e in stores)


def overwritten(state: SDFGState, node: nodes.AccessNode, edge: Any) -> bool:
    """Whether the store ``edge`` into ``node`` is dead: nothing reads ``node``, and a later store of ``state`` into a
    node of the same array covers it before any reader of the array in ``state`` (``row_of = zeros(n); row_of[:] =
    repeat(...)``)."""
    if any(not e.data.is_empty() for e in state.out_edges(node)):
        return False
    written = edge.data.get_dst_subset(edge, state)
    if written is None:
        return False
    readers = [n for n in state.data_nodes() if n.data == node.data and is_read(state, n)]
    for later in state.data_nodes():
        if later is node or later.data != node.data or node not in sdutil.find_upstream_nodes(later, state):
            continue
        cover = [e for e in state.in_edges(later) if not e.data.is_empty() and e.data.wcr is None]
        if not any(
            (at := e.data.get_dst_subset(e, state)) is not None and at.covers(written, state.sdfg.facts())
            for e in cover
        ):
            continue
        upstream = sdutil.find_upstream_nodes(later, state)
        if all(r is later or r not in upstream for r in readers if r is not node):
            return True
    return False


def outward(sdfg: SDFG, name: str) -> tuple[SDFG, str, list[Any] | None, dict[str, Any]] | None:
    """For a non-transient ``name`` of a nested ``sdfg``: the caller SDFG, the array the connector names there, the
    window's start in it (``None`` when the connector is the whole array) and the symbol mapping; else ``None``."""
    node, parent = sdfg.parent_nsdfg_node, sdfg.parent
    if node is None or parent is None or sdfg.arrays[name].transient or name in node.out_connectors:
        return None
    feeds = [e for e in parent.in_edges(node) if e.dst_conn == name and e.data.data is not None]
    if len(feeds) != 1 or feeds[0].data.subset is None:
        return None
    source = parent.memlet_path(feeds[0])[0].src
    if not isinstance(source, nodes.AccessNode):
        return None
    mapping = {str(k): symbolic.pystr_to_symbolic(str(v)) for k, v in node.symbol_mapping.items()}
    desc, container = sdfg.arrays[name], parent.sdfg.arrays[source.data]
    whole = desc.shape == container.shape
    shift = connector_offset_shift(desc, container, node.symbol_mapping)
    # A window with an origin of its own has no index in the array
    if shift is None or (not whole and any(shift)):
        return None
    if whole:
        start = [plain(s) for s in shift] if any(shift) else None
    else:
        start = [plain(b) for b, _, _ in feeds[0].data.subset]
    return parent.sdfg, source.data, start, mapping


def element_ranges(
    sdfg: SDFG, name: str, index: list[Any], depth: int = DEPTH, kept: frozenset[str] = frozenset()
) -> list[Interval] | None:
    """Intervals one of which holds the value of ``name[index]``, for every store ``sdfg`` makes into ``name``, as
    expressions of ``index`` (and of the enclosing parameters ``kept``); ``None`` where a store cannot be read
    (module docstring)."""
    desc = sdfg.arrays.get(name)
    if depth <= 0 or desc is None or desc.dtype not in dtypes.INTEGER_TYPES or len(index) != len(desc.shape):
        return None
    index = [plain(a) for a in index]
    outer = outward(sdfg, name)
    if outer is not None and not any(
        dn.data == name and is_written(st, dn) for st in sdfg.states() for dn in st.data_nodes()
    ):
        # Nothing here writes the connector: the caller's stores fill it
        caller, outer_name, start, mapping = outer
        at = [by_name(a, mapping) for a in index]
        if start is not None:
            if len(start) != len(at):
                return None
            at = [b + a for b, a in zip(start, at)]
        return element_ranges(caller, outer_name, at, depth - 1)
    out: list[Interval] = []
    for state in sdfg.states():
        for dn in state.data_nodes():
            if dn.data != name:
                continue
            for edge in state.in_edges(dn):
                if edge.data.is_empty() or overwritten(state, dn, edge):
                    continue
                found = store_ranges(sdfg, state, edge, index, depth, kept)
                if found is None:
                    return None
                out += [i for i in found if i not in out]
    return out or None


def unfloored(expr: Any) -> Any:
    """``expr`` with every ``floor(a)`` replaced by ``a``."""
    while expr.atoms(sympy.floor):
        expr = expr.xreplace({a: a.args[0] for a in expr.atoms(sympy.floor)})
    return expr


def floors_settled(expr: Any, offset: sympy.Symbol, size: int) -> Any:
    """``expr`` with each ``floor`` that ``offset`` over ``[0, size - 1]`` cannot move replaced by its value, outermost
    first: a floor nondecreasing in ``offset`` that takes one value at both ends takes it throughout
    (``floor(floor((9 b + o) / 3) / 3) = b``)."""
    while True:
        moving = sorted((a for a in expr.atoms(sympy.floor) if offset in a.free_symbols), key=lambda a: -len(str(a)))
        for atom in moving:
            slope = sympy.diff(unfloored(atom.args[0]), offset)
            if not (slope.is_Rational and slope >= 0):
                continue
            first, last = atom.subs(offset, 0), atom.subs(offset, size - 1)
            if sympy.expand(first - last) == 0:
                expr = sympy.expand(expr.xreplace({atom: first}))
                break
        else:
            return expr


def divisors(expr: Any) -> set[int]:
    """The integer divisors of the ``floor`` divisions in ``expr``, and the products of nested ones."""
    out = set()
    for atom in expr.atoms(sympy.floor):
        _, denominator = sympy.fraction(sympy.together(atom.args[0]))
        if denominator.is_Integer and denominator > 1:
            inner = divisors(atom.args[0]) or {1}
            out |= {int(denominator) * d for d in inner}
    return out


def segment_rows(intervals: list[Interval], counter: Any) -> tuple[int, int] | None:
    """``(segment size s, row stride c)`` when ``intervals``, functions of ``counter``, name for every ``counter`` in
    segment ``b`` (``counter = s * b + o``, ``o`` in ``[0, s - 1]``) rows in ``[c * b + lo, c * b + hi]`` with
    ``hi - lo < c``: two segments never name one row. ``None`` otherwise."""
    name = str(counter)
    sizes = {d for i in intervals for b in i for d in divisors(b)}
    segment = sympy.Symbol("__segment", integer=True, nonnegative=True)
    offset = sympy.Symbol("__offset", integer=True, nonnegative=True)
    for size in sorted(sizes, reverse=True):
        lows, highs, strides = [], [], set()
        for lo, hi in intervals:
            spread = []
            for bound in (lo, hi):
                value = by_name(bound, {name: size * segment + offset})
                value = sympy.expand(floors_settled(sympy.expand(value), offset, size))
                if offset in value.free_symbols:
                    break
                stride = value.coeff(segment)
                rest = sympy.expand(value - stride * segment)
                if not stride.is_Integer or rest.free_symbols:
                    break
                strides.add(int(stride))
                spread.append(rest)
            if len(spread) != 2:
                break
            lows.append(spread[0])
            highs.append(spread[1])
        else:
            if len(strides) == 1 and (stride := strides.pop()) > 0 and max(highs) - min(lows) < stride:
                return size, stride
    return None


def scatter_rows(state: SDFGState, edge: Any) -> list[Interval] | None:
    """The rows a nested SDFG's write-conflict-resolved scatter through ``edge`` may update, as intervals in the names
    of ``state``: each store's row is a symbol loaded from an index array ``X[i]`` on an interstate edge, and
    :func:`element_ranges` of ``X`` at ``i`` gives them. Rows a store's guard excludes (the dump row ``3n`` behind
    :class:`~dace.transformation.passes.canonicalize.dead_stores.EliminateDeadStores`'s ``0 <= r <= 3n - 1``) drop out.
    ``None`` for anything else."""
    path = state.memlet_path(edge)
    nsdfg, conn = path[0].src, path[0].src_conn
    if edge.data.wcr is None or not isinstance(nsdfg, nodes.NestedSDFG) or nsdfg.sdfg is None or conn is None:
        return None
    inner = nsdfg.sdfg
    stores = [
        (st, e)
        for st in inner.states()
        for dn in st.data_nodes()
        if dn.data == conn
        for e in st.in_edges(dn)
        if not e.data.is_empty()
    ]
    bindings = [(k, v) for e in inner.all_interstate_edges(recursive=True) for k, v in e.data.assignments.items()]
    owner, target = state.sdfg, edge.data.data
    while (outer := outward(owner, target)) is not None and outer[2] is None:
        owner, target = outer[0], outer[1]
    reads = Reads(owner)
    reads.gather()
    live = (
        dre.live_rows(owner, target, reads.bound, dre.read_subsets(owner), owner.facts())
        if owner.arrays[target].transient
        else None
    )
    out: list[Interval] = []
    for store_state, store in stores:
        written = store.data.get_dst_subset(store, store_state)
        if written is None or written[0][0] != written[0][1]:
            return None
        row = str(written[0][0])
        loads = [v for k, v in bindings if k == row]
        if len(loads) != 1 or row in nsdfg.symbol_mapping:
            return None
        load = symbolic.pystr_to_symbolic(loads[0])
        if isinstance(load, symbolic.Subscript) and len(load.args) == 2:
            array, index = str(load.args[0]), load.args[1]
        elif isinstance(load, sympy.Symbol):
            array, index = str(load), None  # a scalar: one element of what feeds it
        else:
            return None
        # The caller's stores are what element_ranges reads; the nested SDFG must not change the entries
        if array not in inner.arrays or array in nsdfg.out_connectors:
            return None
        if any(dn.data == array and is_written(st, dn) for st in inner.states() for dn in st.data_nodes()):
            return None
        feeds = [e for e in state.in_edges(nsdfg) if e.dst_conn == array]
        if len(feeds) != 1 or feeds[0].data.subset is None:
            return None
        source = state.memlet_path(feeds[0])[0].src
        if not isinstance(source, nodes.AccessNode):
            return None
        # A value computed in this very scope iteration (map fusion's per-iteration x0) keeps the scope's parameters
        local = scope_local(state, source.data, nsdfg)
        kept = frozenset(p for e in scope_chain(state, nsdfg) for p in e.map.params) if local else frozenset()
        if index is None:
            if feeds[0].data.subset.num_elements() != 1:
                return None
            found = element_ranges(state.sdfg, source.data, [plain(b) for b, _, _ in feeds[0].data.subset], kept=kept)
            argument = None
        else:
            if len(feeds[0].data.subset) != 1 or any(str(x) not in nsdfg.symbol_mapping for x in index.free_symbols):
                return None
            mapping = {str(k): symbolic.pystr_to_symbolic(str(v)) for k, v in nsdfg.symbol_mapping.items()}
            argument = by_name(plain(index), mapping)
            desc, container = inner.arrays[array], state.sdfg.arrays[source.data]
            whole = desc.shape == container.shape
            shift = connector_offset_shift(desc, container, nsdfg.symbol_mapping)
            if shift is None or (not whole and any(shift)):
                return None
            if any(shift):
                argument = plain(shift[0]) + argument
            if not whole:
                argument = plain(feeds[0].data.subset[0][0]) + argument  # the connector is a window of the array
            found = element_ranges(state.sdfg, source.data, [sympy.Symbol("__at", integer=True)], kept=kept)
        if found is None:
            return None
        if argument is not None:
            found = [(by_name(lo, {"__at": argument}), by_name(hi, {"__at": argument})) for lo, hi in found]
        if live is not None and live[0] == 0:
            condition = f"(({live[1][0]}) <= ({row})) and (({row}) <= ({live[1][1]}))"
            if dre.guarded(store_state, condition):
                found = [(lo, hi) for lo, hi in found if not dre.outside(lo, hi, live[1], owner.facts())]
        out += [i for i in found if i not in out]
    return out or None


def segment_owned_params(state: SDFGState, edge: Any, ranges: dict[str, Any]) -> set[str]:
    """The map parameters ``b`` that own the rows of the scatter through ``edge`` (:func:`scatter_rows`): with an
    offset ``o`` of the same maps over ``[0, s - 1]``, every row lies in ``[c * b + lo, c * b + hi]``, ``hi - lo <
    c``, so two values of ``b`` never update one row. ``ranges`` maps each parameter to its ``(begin, end, step)``."""
    rows = scatter_rows(state, edge)
    if rows is None:
        return set()
    owners = set()
    for owner, offset in itertools.permutations(ranges, 2):
        begin, end, step = ranges[offset]
        if symbolic.simplify(begin) != 0 or step != 1 or symbolic.issymbolic(symbolic.simplify(end)):
            continue
        size = int(symbolic.simplify(end)) + 1
        o = sympy.Symbol("__offset", integer=True, nonnegative=True)
        b = sympy.Symbol("__segment", integer=True, nonnegative=True)
        lows, highs, strides = [], [], set()
        for bound in [x for interval in rows for x in interval]:
            value = sympy.expand(floors_settled(sympy.expand(by_name(bound, {offset: o, owner: b})), o, size))
            stride = value.coeff(b)
            rest = sympy.expand(value - stride * b)
            if o in value.free_symbols or not sympy.sympify(stride).is_Integer or rest.free_symbols:
                break
            strides.add(int(stride))
            (lows if len(lows) == len(highs) else highs).append(rest)
        else:
            if len(strides) == 1 and (stride := strides.pop()) > 0 and max(highs) - min(lows) < stride:
                owners.add(owner)
    return owners
