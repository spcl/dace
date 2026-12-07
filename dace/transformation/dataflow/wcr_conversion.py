# Copyright 2019-2024 ETH Zurich and the DaCe authors. All rights reserved.
"""Transformations to convert subgraphs to write-conflict resolutions."""

import ast
import copy
from collections.abc import Sequence
from typing import Any

import sympy

from dace import SDFG, Memlet, SDFGState, data, dtypes, nodes, subsets, symbolic
from dace.frontend.python import astutils
from dace.optionals import required
from dace.ordered import OrderedSet
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlets_state
from dace.sdfg.state import LoopRegion, SymbolResolver, is_written, numeric_expression
from dace.transformation import transformation
from dace.transformation.helpers import get_parent_map_and_loop_scopes


def connect_through_scalar(
    state: SDFGState,
    sdfg: SDFG,
    src: nodes.Node,
    src_conn: str,
    dst: nodes.Node,
    dst_conn: str,
    dtype: dtypes.typeclass,
) -> None:
    """Route a value from one tasklet to another through a materialized transient scalar.

    A bare memlet straight between two tasklets names a container that no AccessNode carries, so every
    scan that counts uses through access nodes sees the container as dead: LoopToMap took minife's one
    such scalar for loop-unique data and removed it from the SDFG while the memlet still named it.
    """
    name, desc = sdfg.add_scalar(sdfg.find_new_name_avoiding_connectors("tmp"), dtype, transient=True)
    node = state.add_access(name)
    state.add_edge(src, src_conn, node, None, Memlet.from_array(name, desc))
    state.add_edge(node, None, dst, dst_conn, Memlet.from_array(name, desc))


def read_back_access(state: SDFGState, written: nodes.AccessNode) -> nodes.AccessNode:
    """A new read of ``written``'s data in ``state``; a view is bound to what ``written`` views, through every
    level of a view chain, or views nothing when ``written`` is unbound."""
    node = state.add_access(written.data)
    if isinstance(written.desc(state.sdfg), data.View):
        edge = sdutil.get_view_edge(state, written)
        if edge is not None:
            viewed = edge.dst if edge.src is written else edge.src
            state.add_edge(read_back_access(state, viewed), None, node, "views", copy.deepcopy(edge.data))
    return node


def _enclosing_map_params(state: SDFGState, node: nodes.Node) -> list[str]:
    """Iteration parameters of every Map enclosing ``node`` (innermost outward)."""
    params: list[str] = []
    scope = state.scope_dict()
    cur = scope.get(node)
    while cur is not None:
        if isinstance(cur, nodes.MapEntry):
            params.extend(cur.map.params)
        cur = scope.get(cur)
    return params


def _index_syms_across_nesting(sdfg: SDFG, names: set) -> set:
    """Every symbol NAME the write index names ``names`` depend on, in ``sdfg``'s namespace AND in each
    enclosing parent SDFG's namespace, following the nested-SDFG ``symbol_mapping`` chain
    outward.

    A body NSDFG renames the enclosing map's iterator through ``symbol_mapping`` (an inner
    ``_loop_it_2`` bound to the parent map param ``_loop_it_1``). The parent-map injectivity
    guard collects the outer map params in their OWN (parent) namespace, so a raw name
    comparison against the inner write subset (``b[_loop_it_2]``) misses that the write DOES
    vary with the parent param -- and wrongly keeps a conflict-free per-element WCR. Expanding
    each inner index symbol to the outer name(s) it aliases (accumulating both) lets the guard
    match the outer param regardless of which nesting level named it.

    :param sdfg: The SDFG whose namespace ``write_subset`` is expressed in (an inner body NSDFG).
    :param names: The symbol names of the WCR write's subset.
    :returns: The set of symbol names the write index depends on across the nesting chain.
    """
    syms = set(names)
    cur = sdfg
    while cur.parent_nsdfg_node is not None:
        mapping = cur.parent_nsdfg_node.symbol_mapping
        outer = set()
        for name in syms:
            if name in mapping and mapping[name] is not None:
                outer |= {str(s) for s in symbolic.pystr_to_symbolic(mapping[name]).free_symbols}
        syms |= outer
        cur = cur.parent_sdfg
    return syms


def outer_maps_vary_index(
    sdfg: SDFG,
    write_subset,
    data_name: str,
    outer_params: set,
    inner_params: Sequence[str] = (),
    ranges: Sequence[tuple[str, Any, Any]] | None = None,
) -> bool:
    """Whether every map parameter of ``outer_params``, outside ``sdfg``, varies the index of a write to
    ``data_name``, one to one wherever ``write_subset`` names it: ``int_floor(i, 1000)`` names ``i`` and repeats.
    One to one jointly with what varies inside one outer iteration (``inner_params``, the maps around the write in
    ``sdfg``, and ``sdfg``'s loops and assigned symbols): ``s[i + j]`` over an outer ``i`` and an inner ``j`` names
    ``i``, yet iterations ``i`` and ``i + 1`` both write ``s[i + 1]``. ``ranges`` are the ranges of every map around
    the write, innermost first, when the caller knows them (:func:`owns_segment`)."""
    names = {str(s) for s in write_subset.free_symbols}
    index_syms = _index_syms_across_nesting(sdfg, names) | boundary_write_index_syms(sdfg, data_name)
    if any(str(it) not in index_syms for it in outer_params):
        return index_loaded_injectively(sdfg, write_subset, outer_params) or (
            ranges is not None and owns_segment(sdfg, write_subset, {str(p) for p in outer_params}, ranges)
        )
    params = {str(it) for it in outer_params}
    varying = [name for name in names if params & _index_syms_across_nesting(sdfg, {name})]
    inside = OrderedSet(inner_params)
    inside.update(r.loop_variable for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion))
    inside.update(name for edge in sdfg.all_interstate_edges(recursive=True) for name in edge.data.assignments)
    inner = sorted(name for name in names if name in inside and name not in varying)
    # Avoid import loop: the vectorization package imports this module.
    from dace.transformation.passes.vectorization.utils.injectivity import write_subset_is_injective

    return not varying or write_subset_is_injective(write_subset, varying + inner)


def index_loaded_injectively(sdfg: SDFG, write_subset, outer_params: set) -> bool:
    """Whether a dimension of ``write_subset`` is a symbol ``sdfg`` loads once per call, on an unconditional edge of its
    top level, from ``X[e]``: ``X`` holds pairwise distinct entries by an ``INJECTIVE`` fact without sentinel and is not
    written in ``sdfg``, and ``e`` is one to one in every map parameter of ``outer_params``. Distinct outer iterations
    then write distinct elements (``out[perm[i]] += v`` over a declared permutation)."""
    # Avoid an import loop: the vectorization package imports this module.
    from dace.transformation.passes.vectorization.utils.injectivity import write_subset_is_injective

    params = {str(it) for it in outer_params}
    bindings = [(e, k, v) for e in sdfg.all_interstate_edges() for k, v in e.data.assignments.items()]
    for begin, end, _ in write_subset.ndrange():
        name = str(begin)
        found = [(e, v) for e, k, v in bindings if k == name]
        if (
            begin != end
            or len(found) != 1
            or found[0][0] not in sdfg.edges()
            or not found[0][0].data.is_unconditional()
        ):
            continue
        edge, value = found[0]
        load = symbolic.pystr_to_symbolic(value)
        if (
            isinstance(load, symbolic.Subscript)
            and len(load.args) == 3
            and column_entry_injective(sdfg, edge, load, params)
        ):
            return True
        if not isinstance(load, symbolic.Subscript) or len(load.args) != 2:
            continue
        array, index = str(load.args[0]), load.args[1]
        if array not in sdfg.arrays or not read_only_outward(sdfg, array):
            continue
        varying = [n for n in (str(s) for s in index.free_symbols) if params & _index_syms_across_nesting(sdfg, {n})]
        if not params <= _index_syms_across_nesting(sdfg, set(varying)):
            continue
        if not write_subset_is_injective(subsets.Range([(index, index, 1)]), varying):
            continue
        if injective_entries(sdfg, edge.src, array) or loaded_from_injective_point(sdfg, array, params):
            return True
    return False


def owns_segment(sdfg: SDFG, write_subset, params: set[str], ranges: Sequence[tuple[str, Any, Any]]) -> bool:
    """Whether a dimension of ``write_subset`` is ``s + r`` with ``s`` loaded once per call, on an unconditional edge
    of ``sdfg``'s top level, from ``T[e]``: ``T`` is not written and its segments of width ``W`` are disjoint (a
    ``DISJOINT_SEGMENTS`` fact over all of ``T``), ``e`` is one to one in the parameters of ``params`` it names, ``r``
    one to one in the others, and ``0 <= r < W`` over ``ranges``; or ``T`` is ``NONDECREASING`` over all of it and
    ``0 <= r < T[e + 1] - T[e]``, ``T[e + 1]`` loaded the same way (a ragged row of offsets). Two iterations then write distinct elements: in
    distinct segments, or at distinct offsets of one (lavaMD's ``fv[box_offsets[l] + j] += v``, ``j < ppb``)."""
    # Avoid an import loop: the vectorization package imports this module, and the facts reach the canonicalization.
    from dace.transformation.passes.analysis import array_facts
    from dace.transformation.passes.vectorization.utils.injectivity import write_subset_is_injective

    for begin, end, unused in write_subset.ndrange():
        if begin != end:
            continue
        expr = symbolic.pystr_to_symbolic(str(begin))
        for start in sorted(expr.free_symbols, key=str):
            found = segment_start(sdfg, str(start))
            if found is None:
                continue
            owner, block, array, index = found
            desc = owner.arrays[array]
            rest = symbolic.simplify(expr - start)
            if start in rest.free_symbols:
                continue
            by_index = [str(n) for n in index.free_symbols if params & _index_syms_across_nesting(sdfg, {str(n)})]
            others = params - _index_syms_across_nesting(sdfg, set(by_index))
            by_rest = [str(n) for n in rest.free_symbols if others & _index_syms_across_nesting(sdfg, {str(n)})]
            if not others <= _index_syms_across_nesting(sdfg, set(by_rest)):
                continue
            if by_index and not write_subset_is_injective(subsets.Range([(index, index, 1)]), by_index):
                continue
            if by_rest and not write_subset_is_injective(subsets.Range([(rest, rest, 1)]), by_rest):
                continue
            low, high = array_facts.extreme(rest, ranges, False), array_facts.extreme(rest, ranges, True)
            if low is None or high is None:
                continue
            facts = SymbolResolver().facts_at(block)
            for fact in array_facts.facts_at(owner, block, [array]):
                if fact.kind is array_facts.FactKind.DISJOINT_SEGMENTS and fact.width is not None:
                    width = fact.width
                elif fact.kind is array_facts.FactKind.NONDECREASING:
                    # A ragged segment ``[T[e], T[e + 1])``: ``r`` stays below ``T[e + 1] - T[e]``
                    width = next_segment_start(sdfg, high, owner, array, index)
                    if width is None:
                        continue
                    width -= start
                else:
                    continue
                relations = [
                    (symbolic.RelationKind.EQ, fact.lo, 0),
                    (symbolic.RelationKind.EQ, fact.hi, desc.shape[0] - 1),
                    (symbolic.RelationKind.LE, 0, low),
                    (symbolic.RelationKind.LT, high, width),
                ]
                if all(
                    symbolic.holds(symbolic.Relation(kind, *map(symbolic.pystr_to_symbolic, (lhs, rhs))), facts)
                    for kind, lhs, rhs in relations
                ):
                    return True
    return False


def next_segment_start(sdfg: SDFG, bound: Any, owner: SDFG, array: str, index: Any) -> Any | None:
    """The symbol of ``bound`` that :func:`segment_start` finds loaded from ``array[index + 1]`` of ``owner``, the end
    of the segment ``array[index]`` starts; None if no symbol of ``bound`` is."""
    for name in sorted(bound.free_symbols, key=str):
        found = segment_start(sdfg, str(name))
        if (
            found is not None
            and found[0] is owner
            and found[2] == array
            and symbolic.simplify(found[3] - index - 1) == 0
        ):
            return name
    return None


def segment_start(sdfg: SDFG, name: str) -> tuple[SDFG, Any, str, Any] | None:
    """``(owner, block, T, e)`` when symbol ``name`` of ``sdfg``, or the symbol it is passed down from, is assigned
    once, on an unconditional top-level edge of its SDFG, the load ``T[e]`` of a one-dimensional container nothing
    writes: ``T`` of ``owner`` read where ``block`` runs, or the caller's ``T[e]`` that connector binds alone."""
    owner = sdfg
    while True:
        assigned = [(e, e.data.assignments[name]) for e in owner.all_interstate_edges() if name in e.data.assignments]
        if assigned:
            break
        node = owner.parent_nsdfg_node
        outer = numeric_expression(node.symbol_mapping.get(name)) if node is not None else None
        if outer is None or not outer.is_Symbol:
            return None
        owner, name = owner.parent_sdfg, str(outer)
    if len(assigned) != 1 or assigned[0][0] not in owner.edges() or not assigned[0][0].data.is_unconditional():
        return None
    load = symbolic.pystr_to_symbolic(assigned[0][1])
    if not isinstance(load, symbolic.Subscript) or len(load.args) != 2:
        return None
    array, index = str(load.args[0]), load.args[1]
    desc = owner.arrays.get(array)
    if desc is None or len(desc.shape) != 1:
        return None
    node, state = owner.parent_nsdfg_node, owner.parent
    edges = [] if node is None or desc.transient else [e for e in state.in_edges(node) if e.dst_conn == array]
    if len(edges) == 1 and edges[0].data.data is not None and edges[0].data.subset.num_elements() == 1:
        # The connector binds one element of the caller's container, which the facts there describe while the
        # caller's state does not write it
        outer = edges[0].data.data
        if len(state.sdfg.arrays[outer].shape) != 1 or any(
            dn.data == outer and is_written(state, dn) for dn in state.data_nodes()
        ):
            return None
        return state.sdfg, state, outer, edges[0].data.subset[0][0]
    if len(edges) == 1 and edges[0].data.data is not None:
        # A window of the caller's container in the caller's index space (the connector is that container): the load
        # is the caller's ``T[e]``, with the facts there, while the caller's state does not write it
        outer = edges[0].data.data
        mapping = {symbolic.pystr_to_symbolic(k): symbolic.pystr_to_symbolic(v) for k, v in node.symbol_mapping.items()}
        outer_desc = state.sdfg.arrays[outer]
        same_space = (
            len(outer_desc.shape) == 1
            and symbolic.simplify(sympy.sympify(desc.shape[0]).subs(mapping) - outer_desc.shape[0]) == 0
            and list(desc.offset) == list(outer_desc.offset)
        )
        if not same_space or any(dn.data == outer and is_written(state, dn) for dn in state.data_nodes()):
            return None
        return state.sdfg, state, outer, sympy.sympify(index).subs(mapping)
    if not read_only_outward(owner, array):
        return None
    return owner, assigned[0][0].src, array, index


def enclosing_map_ranges(sdfg: SDFG, state: SDFGState, node: nodes.Node) -> list[tuple[str, Any, Any]]:
    """``(parameter, lo, hi)`` of every map around ``node``, innermost first: in ``state``, then around ``sdfg``."""
    scope = state.scope_dict()
    entries = []
    entry = scope.get(node)
    while entry is not None:
        entries.append(entry)
        entry = scope.get(entry)
    entries += [e for e in get_parent_map_and_loop_scopes(sdfg, node, state) if isinstance(e, nodes.MapEntry)]
    seen: set[int] = set()
    ranges = []
    for entry in entries:
        if id(entry) in seen:
            continue
        seen.add(id(entry))
        ranges += [(str(p), lo, hi) for p, (lo, hi, unused) in zip(entry.map.params, entry.map.range)]
    return ranges


def column_entry_injective(sdfg: SDFG, edge, load: symbolic.Subscript, params: set[str]) -> bool:
    """Whether ``load``, bound on ``edge``, reads ``X[r, c]`` of an input ``X`` that holds distinct entries in each
    column (``COLUMN_INJECTIVE``), ``r`` one to one in the map parameters ``params`` and ``c`` fixed while they vary,
    read here or through a connector binding one such element of the caller's ``X``: distinct outer iterations load
    distinct entries of one column (one corner of LULESH's ``nodelist``)."""
    array = str(load.args[0])
    if array not in sdfg.arrays or not read_only_outward(sdfg, array):
        return False
    inside = {r.loop_variable for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)}
    inside |= {name for e in sdfg.all_interstate_edges(recursive=True) for name in e.data.assignments}
    if column_point(sdfg, load.args[1], load.args[2], params, inside) and column_injective(sdfg, edge.src, array):
        return True
    node, state = sdfg.parent_nsdfg_node, sdfg.parent
    if node is None or state is None:
        return False
    edges = [e for e in state.in_edges(node) if e.dst_conn == array and e.data.data is not None]
    if len(edges) != 1 or edges[0].data.subset is None or edges[0].data.subset.num_elements() != 1:
        return False
    source = state.memlet_path(edges[0])[0].src
    if (
        not isinstance(source, nodes.AccessNode)
        or source.data != edges[0].data.data
        or edges[0].data.subset.dims() != 2
    ):
        return False
    row, col = (first for first, last, step in edges[0].data.subset.ndrange())
    outer = sdfg.parent_sdfg
    return (
        column_point(outer, row, col, params, set())
        and read_only_outward(outer, source.data)
        and column_injective(outer, state, source.data)
    )


def column_point(sdfg: SDFG, row, col, params: set[str], inside: set[str]) -> bool:
    """Whether ``row`` is one to one in the map parameters ``params`` and ``col`` names none of them nor a symbol of
    ``inside`` (the loop variables and assigned symbols of ``sdfg``)."""
    # Avoid an import loop: the vectorization package imports this module.
    from dace.transformation.passes.vectorization.utils.injectivity import write_subset_is_injective

    fixed = {str(s) for s in symbolic.pystr_to_symbolic(col).free_symbols}
    if fixed & inside or params & _index_syms_across_nesting(sdfg, fixed):
        return False
    names = [str(s) for s in symbolic.pystr_to_symbolic(row).free_symbols]
    varying = [n for n in names if params & _index_syms_across_nesting(sdfg, {n})]
    if not varying or not params <= _index_syms_across_nesting(sdfg, set(varying)):
        return False
    return write_subset_is_injective(subsets.Range([(row, row, 1)]), varying)


def column_injective(sdfg: SDFG, block, name: str) -> bool:
    """Whether the array facts on entry to ``block`` hold each column of ``name`` injective."""
    # Avoid an import loop: the facts reach the canonicalization.
    from dace.transformation.passes.analysis import array_facts

    return any(f.kind is array_facts.FactKind.COLUMN_INJECTIVE for f in array_facts.facts_at(sdfg, block, [name]))


def injective_entries(sdfg: SDFG, block, name: str) -> bool:
    """Whether the array facts on entry to ``block`` hold ``name``'s entries pairwise distinct, with no sentinel."""
    # Avoid an import loop: the facts reach the canonicalization.
    from dace.transformation.passes.analysis import array_facts

    return any(
        f.kind is array_facts.FactKind.INJECTIVE and f.sentinel is None
        for f in array_facts.facts_at(sdfg, block, [name])
    )


def loaded_from_injective_point(sdfg: SDFG, name: str, params: set) -> bool:
    """Whether connector ``name`` of ``sdfg`` binds one element ``X[g]`` of its caller's container, with ``g`` one to
    one in the map parameters ``params`` around the nest and ``X`` injective without sentinel there: whatever the nest
    loads from ``name`` is then distinct across those iterations."""
    from dace.transformation.passes.vectorization.utils.injectivity import write_subset_is_injective

    node, state = sdfg.parent_nsdfg_node, sdfg.parent
    if node is None or state is None:
        return False
    edges = [e for e in state.in_edges(node) if e.dst_conn == name and e.data.data is not None]
    if len(edges) != 1 or edges[0].data.subset is None or edges[0].data.subset.num_elements() != 1:
        return False
    source = state.memlet_path(edges[0])[0].src
    if not isinstance(source, nodes.AccessNode) or source.data != edges[0].data.data:
        return False
    if not write_subset_is_injective(edges[0].data.subset, sorted(params)):
        return False
    return read_only_outward(sdfg.parent_sdfg, source.data) and injective_entries(sdfg.parent_sdfg, state, source.data)


def read_only_outward(sdfg: SDFG, name: str) -> bool:
    """Whether nothing writes container ``name`` of ``sdfg``, nor, through the input connectors it enters by, the
    container it names in each enclosing SDFG: a fact on its contents then holds in every call of ``sdfg``."""
    cur = sdfg
    while True:
        if any(dn.data == name and is_written(st, dn) for st in cur.states() for dn in st.data_nodes()):
            return False
        node, state = cur.parent_nsdfg_node, cur.parent
        if node is None or state is None:
            return True
        if name in node.out_connectors:
            return False
        edges = [e for e in state.in_edges_by_connector(node, name) if e.data.data is not None]
        source = state.memlet_path(edges[0])[0].src if len(edges) == 1 else None
        if not isinstance(source, nodes.AccessNode):
            return False
        name, cur = source.data, cur.parent_sdfg


def boundary_write_index_syms(sdfg: SDFG, data_name: str) -> set:
    """Symbol NAMES the write index depends on in the PARENT namespace, for a write leaving
    ``sdfg`` through the nested-SDFG output connector ``data_name``.

    ``nest_state_subgraph`` rebases a boundary connector's descriptor onto the crossing memlet, so
    the INNER subset of a write to it (``__tmp[0]`` on a shape-(1,) connector) can NEVER mention
    the enclosing map's parameters -- even when the outer memlet that connector maps to
    (``A[i, j]``) varies with every one of them. ``_index_syms_across_nesting`` follows the
    ``symbol_mapping`` chain, which covers a renamed ITERATOR but not this DATA boundary; without
    the outer subset the parent-map guard reads every conflict-free through-connector WCR as an
    invariant reduction and keeps it (``A[i, j] += 2.0`` under ``dace.map[0:N, 0:N]``).

    Only the NSDFG node's OWN out-edge is read: its subset is the precise parent-namespace image of
    the connector. Edges further out are propagated over the enclosing map and have the map
    parameters unioned away, so they could only drop symbols, never add one. A connector that fans
    out to several writes stops the walk: the symbols are only sound per write path, and unioning
    them would let one injective path vouch for an invariant sibling.

    :param sdfg: The nested SDFG the write lives in.
    :param data_name: The written data descriptor's name inside ``sdfg``.
    :returns: The set of symbol names the outer write index depends on (empty if not a boundary).
    """
    syms = set()
    cur, conn = sdfg, data_name
    while cur.parent_nsdfg_node is not None and cur.parent is not None:
        node = cur.parent_nsdfg_node
        if conn not in node.out_connectors:
            break
        # Several different writes leave through one connector as the box of all of them (``zq[jn - 1:5]`` for the rows
        # ``jn - 1`` and ``4``): that box varies with an outer parameter the one write being asked about never does
        written = {
            str(e.data.get_dst_subset(e, st))
            for st in (b for b in cur.all_control_flow_blocks() if isinstance(b, SDFGState))
            for dn in st.data_nodes()
            if dn.data == conn
            for e in st.in_edges(dn)
            if not e.data.is_empty()
        }
        if len(written) > 1:
            break
        state = cur.parent
        edges = [e for e in state.out_edges_by_connector(node, conn) if e.data is not None and not e.data.is_empty()]
        if len(edges) != 1 or edges[0].data.data is None:
            break
        edge = edges[0]
        subset = edge.data.get_dst_subset(edge, state)
        if subset is None:
            subset = edge.data.subset
        if subset is None:
            break
        # Where each dimension starts, not how far it reaches: ``C[0:M - i - 1, j]`` over an outer ``i`` overlaps
        syms |= {str(s) for dim in subset.ndrange() for s in symbolic.pystr_to_symbolic(dim[0]).free_symbols}
        cur, conn = cur.parent_sdfg, edge.data.data
    return syms


def _wcr_augassign_body(wcr_str: str) -> str:
    """Render binary WCR ``lambda <acc>, <new>: <body>`` as a tasklet expr: acc (1st arg,
    existing dest value) → ``__in1``, incoming (2nd arg) → ``__in2``.

    Renames by ARGUMENT NAME not operand position → correct for non-commutative ops (``a-b`` vs
    ``b-a``; positional binding silently swapped them). ``min``/``max`` call body → ``max(__in1,
    __in2)`` (``_Rename`` handles Call args like BinOp), ``a and b`` → ``__in1 and __in2``. NotImplementedError for any other body.
    """
    lam = ast.parse(wcr_str).body[0].value
    if len(lam.args.args) != 2:
        raise NotImplementedError
    is_binop = isinstance(lam.body, ast.BinOp)
    is_minmax = (
        isinstance(lam.body, ast.Call)
        and isinstance(lam.body.func, ast.Name)
        and lam.body.func.id in ("min", "max")
        and len(lam.body.args) == 2
    )
    # Logical_And / Logical_Or reductions: ``lambda a, b: a and b``
    is_boolop = isinstance(lam.body, ast.BoolOp) and len(lam.body.values) == 2
    if not (is_binop or is_minmax or is_boolop):
        raise NotImplementedError
    acc_name, new_name = (a.arg for a in lam.args.args)

    class _Rename(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id == acc_name:
                node.id = "__in1"
            elif node.id == new_name:
                node.id = "__in2"
            return node

    return astutils.unparse(_Rename().visit(lam.body))


def _same_extent(shape_a, shape_b) -> bool:
    """Two symbolic shapes are provably the same extent, dim by dim."""
    if len(shape_a) != len(shape_b):
        return False
    try:
        return all(symbolic.simplify(a - b) == 0 for a, b in zip(shape_a, shape_b))
    except (TypeError, ValueError):
        return False


def nested_connector_subset(nsdfg_node: nodes.NestedSDFG, conn: str, writes: bool, boundary_subset=None):
    """The PRECISE subset a NestedSDFG accesses through connector ``conn``, in the PARENT namespace.

    Union of the inner memlets touching ``conn``, with the node's ``symbol_mapping`` applied so the
    parent's iterators name the same dimensions. The boundary memlet on a ``NestedSDFG -> MapExit``
    edge is over-approximated -- memlet propagation unions the connector's reads and writes into one
    bounding box -- so it cannot decide whether a write is a fixed reduction slot or an injective
    per-iteration store. The inner edges carry the real per-iteration slice.

    ``nest_state_subgraph`` sizes the inner descriptor to the boundary memlet and re-bases the inner
    subsets to ITS origin, so those coordinates are the parent's only after adding the origin back.
    Pass ``boundary_subset`` (the boundary memlet's subset) to have the re-basing undone; when the
    inner descriptor instead keeps the outer array's full shape, the origin is zero and nothing moves.

    :param nsdfg_node: The NestedSDFG node owning the connector.
    :param conn: The connector name (also the inner descriptor's name).
    :param writes: ``True`` for the written subset, ``False`` for the read subset.
    :param boundary_subset: The outer boundary memlet's subset, for the re-basing above.
    :returns: The union subset, or ``None`` if any access is unanalysable or a rank mismatch shows
        the inner descriptor is a reshaped view (then the subsets are not comparable across the
        boundary).
    """
    inner = nsdfg_node.sdfg
    idesc = inner.arrays.get(conn)
    if idesc is None:
        return None
    acc = None
    for st in inner.states():
        for node in st.data_nodes():
            if node.data != conn:
                continue
            for e in st.in_edges(node) if writes else st.out_edges(node):
                if e.data is None or e.data.data is None:
                    return None
                sub = e.data.subset if e.data.data == conn else e.data.other_subset
                if sub is None or len(sub.size()) != len(idesc.shape):
                    return None
                acc = copy.deepcopy(sub) if acc is None else subsets.union(acc, sub, nsdfg_node.sdfg.facts())
    if acc is None:
        return None
    acc.replace({k: symbolic.pystr_to_symbolic(v) for k, v in nsdfg_node.symbol_mapping.items()})
    if boundary_subset is not None and _same_extent(boundary_subset.size(), idesc.shape):
        acc.offset(boundary_subset, negative=False)
    return acc


def _multi_element_dims(subset):
    """``(dim_index, (lo, hi, step))`` for each ``Range`` dimension of ``subset`` that spans
    more than one element. A non-``Range`` subset or a whole single element
    yields an empty list -- the caller then emits a scalar RMW tasklet, no map."""
    if not isinstance(subset, subsets.Range):
        return []
    return [(i, rng) for i, rng in enumerate(subset.ranges) if (rng[1] - rng[0]) != 0]


def _index_dims(subset, dims, params):
    """Copy of ``subset`` with each multi-element dim in ``dims`` addressed at the single element
    ``lo + p*step`` picked out by the matching 0-based map ``param`` p (``p`` in ``0:count``).
    Each side offsets by its OWN ``lo``/``step``, so a shifted / strided source slice
    (``inp[k:k+n]``, ``inp[0:2n:2]``) is read at the right element rather than at the write's
    coordinates. Used to turn a slice write/read into the per-iteration single element."""
    out = copy.deepcopy(subset)
    ranges = list(out.ranges)
    for (di, (lo, _hi, step)), p in zip(dims, params):
        idx = lo + p * step
        ranges[di] = (idx, idx, 1)
    out.ranges = ranges
    return out


def wcr_operator(wcr: str) -> str | None:
    """The update operator ``wcr_lambda`` builds (``+ - * ^ or and min max``) when the WCR lambda applies exactly it to
    its two parameters (``a - b`` in parameter order); ``None`` for any other reducer."""
    try:
        tree = ast.parse(wcr.strip(), mode="eval").body
    except (SyntaxError, ValueError, TypeError):
        return None
    if not isinstance(tree, ast.Lambda) or len(tree.args.args) != 2:
        return None
    params = [a.arg for a in tree.args.args]
    body = tree.body
    if isinstance(body, ast.BinOp) and type(body.op) in AugAssignToWCR._BINOPS:
        op, operands = AugAssignToWCR._BINOPS[type(body.op)], [body.left, body.right]
    elif isinstance(body, ast.BoolOp) and type(body.op) in AugAssignToWCR._BOOLOPS:
        op, operands = AugAssignToWCR._BOOLOPS[type(body.op)], body.values
    elif isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id in AugAssignToWCR._FUNCTIONS:
        op, operands = body.func.id, body.args
        if body.keywords:
            return None
    else:
        return None
    names = [o.id if isinstance(o, ast.Name) else None for o in operands]
    if names == params or (op != "-" and names == params[::-1]):
        return op
    return None


def wcr_lambda(op: str) -> str:
    """The WCR of the update operator ``op``: a binary or boolean operator, or ``min``/``max``."""
    return f"lambda a,b: {op}(a, b)" if op in ("min", "max") else f"lambda a,b: a {op} b"


def reads_written_element(read, write) -> bool:
    """Whether the in-edge ``read`` reads the element the out-edge ``write`` writes: same container, same subset."""
    return read.data.data == write.data.data and read.data.subset == write.data.subset


def sole_access(sdfg: SDFG, node: nodes.AccessNode) -> bool:
    """Whether ``node`` is the only access node of its container in ``sdfg`` and no control flow names it."""
    name = node.data
    if any(other is not node and other.data == name for state in sdfg.states() for other in state.data_nodes()):
        return False
    for region in sdfg.all_control_flow_regions():
        if any(name in code.get_free_symbols() for code in region.get_meta_codeblocks()):
            return False
    return not any(name in edge.data.free_symbols for edge in sdfg.all_interstate_edges())


def reads_container(sdfg: SDFG, name: str) -> bool:
    """Whether ``sdfg`` reads ``name``: an access node of it with a successor, or an interstate edge, loop
    statement or branch condition naming it."""
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data == name and any(not e.data.is_empty() for e in state.out_edges(node)):
                return True
    for region in sdfg.all_control_flow_regions():
        if any(name in code.get_free_symbols() for code in region.get_meta_codeblocks()):
            return True
    return any(name in edge.data.free_symbols for edge in sdfg.all_interstate_edges())


class AugAssignToWCR(transformation.SingleStateTransformation):
    """
    Convert augmented assignment (``a += b``, ``a = a + b``) into a tasklet + WCR.

    3rd pattern: copy-wrapped RMW ``arr[S] -> copy_in -> tasklet -> copy_out -> arr[S]``.
    Materialization copies can't be folded by redundant-array passes (``arr`` read+written same
    state); matching the shape directly lets loop-carried reductions become WCR writes →
    parallelize via LoopToMap.

    4th pattern: combine-then-copyback ``arr[S] -> combine -> slice -> copyback -> arr[S]``
    (frontend shape for call-reduction ``acc = max(acc, x)``): combine reads acc DIRECTLY + one
    other input, writes a private transient; trivial copyback stores it back. Mirror of 3rd
    (direct-read + copy-after vs copy-before + direct-write); free-tasklet pattern misses it
    because combine writes the transient not ``arr``.
    """

    input = transformation.PatternNode(nodes.AccessNode)
    tasklet = transformation.PatternNode(nodes.Tasklet)
    output = transformation.PatternNode(nodes.AccessNode)
    map_entry = transformation.PatternNode(nodes.MapEntry)
    map_exit = transformation.PatternNode(nodes.MapExit)
    copy_in = transformation.PatternNode(nodes.AccessNode)
    copy_out = transformation.PatternNode(nodes.AccessNode)
    combine_out = transformation.PatternNode(nodes.AccessNode)
    copyback = transformation.PatternNode(nodes.Tasklet)

    #: Order-independent update operators and their WCR operator; subtraction takes the accumulator on its left only
    _BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.BitXor: "^", ast.BitAnd: "&", ast.BitOr: "|"}
    _BOOLOPS = {ast.Or: "or", ast.And: "and"}
    _FUNCTIONS = ("min", "max")

    @staticmethod
    def assignment(tasklet: nodes.Tasklet, target: str) -> ast.Assign | None:
        """The tasklet's code as the single assignment ``target = <expr>``, C++ code read as a Python expression;
        ``None`` if it is no such assignment."""
        if tasklet.language is dtypes.Language.Python:
            code = tasklet.code.code
        elif tasklet.language is dtypes.Language.CPP:
            cstr = tasklet.code.as_string.strip()
            if not cstr.endswith(";"):
                return None
            try:
                code = ast.parse(cstr[:-1]).body
            except SyntaxError:
                return None
        else:
            return None
        if len(code) != 1 or not isinstance(code[0], ast.Assign) or len(code[0].targets) != 1:
            return None
        lhs = code[0].targets[0]
        return code[0] if isinstance(lhs, ast.Name) and lhs.id == target else None

    @staticmethod
    def increment(rhs: ast.expr, acc: str) -> tuple[str, ast.expr] | None:
        """``(op, inc)`` when ``rhs`` is ``acc <op> inc`` (or ``op(acc, inc)``) with ``op`` order-independent and
        ``inc`` free of ``acc``; the operands may swap unless ``op`` is ``-``. ``None`` otherwise."""
        if isinstance(rhs, ast.BinOp) and type(rhs.op) in AugAssignToWCR._BINOPS:
            op, operands = AugAssignToWCR._BINOPS[type(rhs.op)], (rhs.left, rhs.right)
        elif isinstance(rhs, ast.BoolOp) and type(rhs.op) in AugAssignToWCR._BOOLOPS and len(rhs.values) == 2:
            op, operands = AugAssignToWCR._BOOLOPS[type(rhs.op)], tuple(rhs.values)
        elif (
            isinstance(rhs, ast.Call)
            and isinstance(rhs.func, ast.Name)
            and rhs.func.id in AugAssignToWCR._FUNCTIONS
            and len(rhs.args) == 2
            and not rhs.keywords
        ):
            op, operands = rhs.func.id, tuple(rhs.args)
        else:
            return None
        orders = (operands,) if op == "-" else (operands, operands[::-1])
        for mine, other in orders:
            if (
                isinstance(mine, ast.Name)
                and mine.id == acc
                and all(not (isinstance(n, ast.Name) and n.id == acc) for n in ast.walk(other))
            ):
                return op, other
        return None

    @staticmethod
    def update(
        tasklet: nodes.Tasklet, inedges: Sequence[MultiConnectorEdge], outedge: MultiConnectorEdge
    ) -> tuple[str, MultiConnectorEdge, ast.expr] | None:
        """``(op, inedge, inc)`` of the update ``out = in <op> inc``, where ``in`` reads the element ``out`` writes;
        ``None`` if the tasklet is no such update."""
        assign = AugAssignToWCR.assignment(tasklet, outedge.src_conn)
        if assign is None:
            return None
        for edge in inedges:
            # The accumulator reads the element written: ``A[i,j] = A[i,k] * A[k,j]`` is no update of ``A[i,j]``
            found = AugAssignToWCR.increment(assign.value, edge.dst_conn)
            if found is not None and reads_written_element(edge, outedge):
                return found[0], edge, found[1]
        return None

    @staticmethod
    def python_update(
        tasklet: nodes.Tasklet, inedges: Sequence[MultiConnectorEdge], outedge: MultiConnectorEdge
    ) -> tuple[str, MultiConnectorEdge, ast.expr] | None:
        """``update`` of a Python tasklet (main's name); ``None`` for any other language."""
        if tasklet.language is not dtypes.Language.Python:
            return None
        return AugAssignToWCR.update(tasklet, inedges, outedge)

    @staticmethod
    def another_writer(graph: SDFGState, out: nodes.AccessNode) -> bool:
        """Whether a node other than ``out`` writes its container in this state. ``apply`` drops the load edge and
        lets the WCR read the destination at write time instead -- but that load is what orders the RMW behind the
        other write. A scan seeds ``a[k+1] = a[k]`` through its own access node and then accumulates into
        ``a[k+1]``; without the load the WCR is unordered against the seed and the increment is applied to whichever
        value happens to be there. (CloudSC's vertical flux band, and TSVC's recurrences, are exactly this shape.)"""
        return any(
            other is not out
            and isinstance(other, nodes.AccessNode)
            and other.data == out.data
            and graph.in_degree(other) > 0
            for other in graph.nodes()
        )

    @staticmethod
    def write_increment(tasklet: nodes.Tasklet, target: str, op: str, inc: ast.expr) -> str:
        """Make the update ``target = acc <op> inc`` write ``inc`` alone; returns the WCR of ``op``. ``acc - inc`` is
        ``acc + (-inc)`` exactly, a sum, which atomics and privatization know."""
        assign = required(AugAssignToWCR.assignment(tasklet, target))
        if tasklet.language is dtypes.Language.Python:
            value = ast.UnaryOp(op=ast.USub(), operand=inc) if op == "-" else inc
            tasklet.code.code = [ast.copy_location(ast.Assign(targets=assign.targets, value=value), assign)]
        else:
            # The increment's own C++ text, so C++ precedence reads it as written
            text = ast.get_source_segment(tasklet.code.as_string.strip(), inc)
            tasklet.code.code = f"{target} = {f'-({text})' if op == '-' else text};"
        return wcr_lambda("+" if op == "-" else op)

    @staticmethod
    def name_increment(tasklet: nodes.Tasklet, target: str, acc: str) -> tuple[str, ast.Name] | None:
        """``(op, inc)`` of the update ``target = acc <op> inc`` whose increment is another input connector."""
        assign = AugAssignToWCR.assignment(tasklet, target)
        found = None if assign is None else AugAssignToWCR.increment(assign.value, acc)
        if found is None or not isinstance(found[1], ast.Name) or found[1].id not in tasklet.in_connectors:
            return None
        return found

    @staticmethod
    def is_copy(tasklet: nodes.Tasklet, target: str, source: str) -> bool:
        """Whether the tasklet is the copy ``target = source``."""
        assign = AugAssignToWCR.assignment(tasklet, target)
        return assign is not None and isinstance(assign.value, ast.Name) and assign.value.id == source

    @classmethod
    def expressions(cls):
        return [
            sdutil.node_path_graph(cls.input, cls.tasklet, cls.output),
            sdutil.node_path_graph(cls.input, cls.map_entry, cls.tasklet, cls.map_exit, cls.output),
            sdutil.node_path_graph(cls.input, cls.copy_in, cls.tasklet, cls.copy_out, cls.output),
            sdutil.node_path_graph(cls.input, cls.tasklet, cls.combine_out, cls.copyback, cls.output),
            sdutil.node_path_graph(
                cls.input, cls.map_entry, cls.tasklet, cls.combine_out, cls.copyback, cls.map_exit, cls.output
            ),
        ]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        # The tasklet then computes the increment alone, stored in the accumulator's type before the WCR applies it
        acc = sdfg.arrays[self.input.data].dtype
        reads = [sdfg.arrays[e.data.data].dtype for e in graph.in_edges(self.tasklet) if not e.data.is_empty()]
        if any(dtypes.result_type_of(acc, read) != acc for read in reads):
            return False
        if expr_index == 2:
            return self._can_be_applied_rmw_copy(graph, sdfg)
        if expr_index == 3:
            return self._can_be_applied_combine_copyback(graph, sdfg)
        if expr_index == 4:
            return self._can_be_applied_combine_copyback_map(graph, sdfg, permissive)

        inarr = self.input
        tasklet = self.tasklet
        outarr = self.output
        if inarr.data != outarr.data:
            return False

        # Free tasklet
        if expr_index == 0:
            if graph.entry_node(tasklet) is not None:
                return False

            inedges = graph.edges_between(inarr, tasklet)
            if len(graph.edges_between(tasklet, outarr)) > 1:
                return False

            # Make sure augmented assignment can be fissioned as necessary. ``apply`` only calls
            # ``isolate_tasklet`` when the accumulator is ALSO written in this state; with
            # ``in_degree(inarr) == 0`` nothing is relocated, so a producer that is not an
            # AccessNode is harmless. An indirect scatter-accumulate reaches here exactly that way
            # -- edge_laplacian's ``Lx[src[i]] += flux[i]`` takes its delta straight off the slice
            # tasklet -- and refusing it left the accumulate a plain write, which the scatter guard
            # then aborted on as a duplicate-index collision.
            if graph.in_degree(inarr) > 0 and any(
                not isinstance(e.src, nodes.AccessNode) for e in graph.in_edges(tasklet)
            ):
                return False

            outedge = graph.edges_between(tasklet, outarr)[0]
        else:  # Free map
            me = self.map_entry
            mx = self.map_exit

            # Only free maps supported for now
            if graph.entry_node(me) is not None:
                return False

            inedges = graph.edges_between(me, tasklet)
            if len(graph.edges_between(tasklet, mx)) > 1:
                return False

            # Make sure augmented assignment can be fissioned as necessary
            if any(
                e.src is not me and not isinstance(e.src, nodes.AccessNode)
                for e in graph.in_edges(me) + graph.in_edges(tasklet)
            ):
                return False

            outedge = graph.edges_between(tasklet, mx)[0]

            # If in map, only match if the subset is independent of any
            # map indices (otherwise no conflict)
            if not permissive and len(outedge.data.subset.free_symbols & set(me.map.params)) == len(me.map.params):
                return False

        return AugAssignToWCR.update(tasklet, inedges, outedge) is not None

    def apply(self, state: SDFGState, sdfg: SDFG):
        if self.expr_index == 2:
            return self._apply_rmw_copy(state, sdfg)
        if self.expr_index == 3:
            return self._apply_combine_copyback(state, sdfg)
        if self.expr_index == 4:
            return self._apply_combine_copyback_map(state, sdfg)

        input: nodes.AccessNode = self.input
        tasklet: nodes.Tasklet = self.tasklet
        output: nodes.AccessNode = self.output
        if self.expr_index == 1:
            me = self.map_entry
            mx = self.map_exit

        # If state fission is necessary to keep semantics, do it first
        if state.in_degree(input) > 0:
            new_state = self.isolate_tasklet(state)
        else:
            new_state = state

        if self.expr_index == 0:
            inedges = new_state.edges_between(input, tasklet)
            outedge = new_state.edges_between(tasklet, output)[0]
        else:
            inedges = new_state.edges_between(me, tasklet)
            outedge = new_state.edges_between(tasklet, mx)[0]

        op, inedge, inc = required(AugAssignToWCR.update(tasklet, inedges, outedge))
        wcr = AugAssignToWCR.write_increment(tasklet, outedge.src_conn, op, inc)
        outedge.data.wcr = wcr

        # Remove input node and connector
        new_state.remove_memlet_path(inedge)
        propagate_memlets_state(sdfg, new_state)

        # If outedge leads to non-transient, and this is a nested SDFG,
        # propagate outwards
        sd = sdfg
        while not sd.arrays[outedge.data.data].transient and sd.parent_nsdfg_node is not None:
            nsdfg = sd.parent_nsdfg_node
            nstate = sd.parent
            name = outedge.data.data
            # The update no longer reads the accumulator; a read connector left for it is a stale read of the
            # outer array, which keeps a loop around the nest refused on a read-after-write.
            # A read of a node written in that state stays: it orders the nest behind the write.
            reads = list(nstate.in_edges_by_connector(nsdfg, name))
            if (
                name in nsdfg.in_connectors
                and not reads_container(sd, name)
                and not any(nstate.in_degree(nstate.memlet_path(read)[0].src) for read in reads)
            ):
                for read in reads:
                    nstate.remove_memlet_path(read)
                nsdfg.remove_in_connector(name)
            sd = sd.parent_sdfg
            outedge = next(iter(nstate.out_edges_by_connector(nsdfg, outedge.data.data)))
            for outedge in nstate.memlet_path(outedge):
                outedge.data.wcr = wcr
            # At this point we are leading to an access node again and can
            # traverse further up

    def _rmw_copy_edges(self, graph):
        """Return the four spine edges ``(load, ine, oute, store)`` of the
        copy-wrapped RMW, or ``None`` if the spine is not a clean single path."""
        load = graph.edges_between(self.input, self.copy_in)
        ine = graph.edges_between(self.copy_in, self.tasklet)
        oute = graph.edges_between(self.tasklet, self.copy_out)
        store = graph.edges_between(self.copy_out, self.output)
        if len(load) != 1 or len(ine) != 1 or len(oute) != 1 or len(store) != 1:
            return None
        return load[0], ine[0], oute[0], store[0]

    def _can_be_applied_rmw_copy(self, graph, sdfg):
        """Match ``arr[S] -> copy_in -> tasklet -> copy_out -> arr[S]`` where the
        tasklet combines the loaded accumulator with one other input via an
        order-independent reduction. The copy nodes must be private single-use
        transients and the load / store must hit the same accumulator slice."""
        inp, cin, tlet, cout, out = (self.input, self.copy_in, self.tasklet, self.copy_out, self.output)
        if inp.data != out.data:
            return False
        # Only free RMWs: an enclosing map index would mean disjoint writes
        # (no conflict, hence no reduction to resolve).
        if graph.entry_node(tlet) is not None:
            return False
        # copy_in / copy_out must be private single-use transients.
        for node in (cin, cout):
            desc = sdfg.arrays.get(node.data)
            if desc is None or not desc.transient:
                return False
        if graph.in_degree(cin) != 1 or graph.out_degree(cin) != 1:
            return False
        if graph.in_degree(cout) != 1 or graph.out_degree(cout) != 1:
            return False

        edges = self._rmw_copy_edges(graph)
        if edges is None:
            return False
        load, ine, oute, store = edges
        if load.data.wcr is not None or store.data.wcr is not None:
            return False
        # Same accumulator slice loaded and stored.
        acc_subset = store.data.get_dst_subset(store, graph)
        load_subset = load.data.get_src_subset(load, graph)
        if acc_subset is None or load_subset is None or acc_subset != load_subset:
            return False

        # The tasklet updates the accumulator with one other input: two data inputs, one data output.
        data_in = [e for e in graph.in_edges(tlet) if e.data is not None and not e.data.is_empty()]
        data_out = [e for e in graph.out_edges(tlet) if e.data is not None and not e.data.is_empty()]
        if len(data_in) != 2 or len(data_out) != 1:
            return False

        if self.name_increment(tlet, oute.src_conn, ine.dst_conn) is None:
            return False

        return not self.another_writer(graph, out) and sole_access(sdfg, cin) and sole_access(sdfg, cout)

    def _apply_rmw_copy(self, state: SDFGState, sdfg: SDFG):
        """Rewrite the copy-wrapped RMW into a WCR write: drop the accumulator
        load, emit only the increment from the tasklet, and write it straight
        into the accumulator slice with the reduction WCR (the scalar copy-out
        transient is removed)."""
        inp, cin, tlet, cout, out = (self.input, self.copy_in, self.tasklet, self.copy_out, self.output)
        load, ine, oute, store = self._rmw_copy_edges(state)

        # The tasklet now emits only the increment (accumulator operand dropped).
        op, inc = required(self.name_increment(tlet, oute.src_conn, ine.dst_conn))
        wcr = self.write_increment(tlet, oute.src_conn, op, inc)

        # Write the increment straight into the accumulator with the WCR,
        # bypassing the scalar copy-out transient.
        acc_subset = store.data.get_dst_subset(store, state)
        state.remove_edge(oute)
        state.remove_edge(store)
        state.add_edge(tlet, oute.src_conn, out, store.dst_conn, Memlet(data=out.data, subset=acc_subset, wcr=wcr))
        if state.degree(cout) == 0:
            state.remove_node(cout)

        # Drop the accumulator load path (input -> copy_in -> tasklet); the
        # WCR now supplies the previous accumulator value at write time.
        acc_conn = ine.dst_conn
        state.remove_edge(ine)
        state.remove_edge(load)
        if acc_conn in tlet.in_connectors:
            tlet.remove_in_connector(acc_conn)
        if state.degree(cin) == 0:
            state.remove_node(cin)
        if state.degree(inp) == 0:
            state.remove_node(inp)

        propagate_memlets_state(sdfg, state)

    def _combine_copyback_edges(self, graph):
        """Return the four spine edges ``(acc_read, combine_store, copy_load,
        store)`` of the combine-then-copyback RMW, or ``None`` if the spine is
        not a clean single path.

        - ``acc_read``   : ``input -> tasklet`` (accumulator loaded straight
          into the combining tasklet).
        - ``combine_store``: ``tasklet -> combine_out`` (combine writes the
          private transient).
        - ``copy_load``  : ``combine_out -> copyback`` (copy tasklet reads it).
        - ``store``      : ``copyback -> output`` (writes the accumulator back).
        """
        acc_read = graph.edges_between(self.input, self.tasklet)
        combine_store = graph.edges_between(self.tasklet, self.combine_out)
        copy_load = graph.edges_between(self.combine_out, self.copyback)
        store = graph.edges_between(self.copyback, self.output)
        if len(acc_read) != 1 or len(combine_store) != 1 or len(copy_load) != 1 or len(store) != 1:
            return None
        return acc_read[0], combine_store[0], copy_load[0], store[0]

    def _can_be_applied_combine_copyback(self, graph, sdfg):
        """Match ``arr[S] -> combine -> slice -> copyback -> arr[S]`` where the
        combining tasklet reads the accumulator directly and one other input
        via an order-independent reduction, writes a private single-use
        transient, and a trivial copy tasklet stores it back to the same
        accumulator slice."""
        inp, combine, mid, cpy, out = (self.input, self.tasklet, self.combine_out, self.copyback, self.output)
        if inp.data != out.data:
            return False
        # Only free RMWs: an enclosing map index would mean disjoint writes
        # (no conflict, hence no reduction to resolve).
        if graph.entry_node(combine) is not None:
            return False
        # The intermediate must be a private single-use transient.
        desc = sdfg.arrays.get(mid.data)
        if desc is None or not desc.transient:
            return False
        if graph.in_degree(mid) != 1 or graph.out_degree(mid) != 1:
            return False

        edges = self._combine_copyback_edges(graph)
        if edges is None:
            return False
        acc_read, combine_store, copy_load, store = edges
        if acc_read.data.wcr is not None or store.data.wcr is not None:
            return False
        # Same accumulator slice loaded and stored.
        acc_subset = store.data.get_dst_subset(store, graph)
        load_subset = acc_read.data.get_src_subset(acc_read, graph)
        if acc_subset is None or load_subset is None or acc_subset != load_subset:
            return False

        # copyback must be a trivial single-in / single-out copy tasklet
        # ``<store_conn> = <copy_load_conn>``.
        if not self.is_copy(cpy, store.src_conn, copy_load.dst_conn):
            return False
        cb_in = [e for e in graph.in_edges(cpy) if e.data is not None and not e.data.is_empty()]
        cb_out = [e for e in graph.out_edges(cpy) if e.data is not None and not e.data.is_empty()]
        if len(cb_in) != 1 or len(cb_out) != 1:
            return False

        # The combining tasklet must be a single Python assignment with exactly
        # two data inputs (accumulator + increment) and one data output.
        data_in = [e for e in graph.in_edges(combine) if e.data is not None and not e.data.is_empty()]
        data_out = [e for e in graph.out_edges(combine) if e.data is not None and not e.data.is_empty()]
        if len(data_in) != 2 or len(data_out) != 1:
            return False

        if self.name_increment(combine, combine_store.src_conn, acc_read.dst_conn) is None:
            return False
        return not self.another_writer(graph, out) and sole_access(sdfg, mid)

    def _apply_combine_copyback(self, state: SDFGState, sdfg: SDFG):
        """Rewrite the combine-then-copyback RMW into a WCR write: drop the
        accumulator load, emit only the increment from the combining tasklet,
        and write it straight into the accumulator slice with the reduction
        WCR (the intermediate transient and the copyback tasklet are removed)."""
        inp, combine, mid, cpy, out = (self.input, self.tasklet, self.combine_out, self.copyback, self.output)
        acc_read, combine_store, copy_load, store = self._combine_copyback_edges(state)

        # The tasklet now emits only the increment (accumulator operand dropped).
        op, inc = required(self.name_increment(combine, combine_store.src_conn, acc_read.dst_conn))
        wcr = self.write_increment(combine, combine_store.src_conn, op, inc)

        # Write the increment straight into the accumulator with the WCR,
        # bypassing the intermediate transient and the copyback tasklet.
        acc_subset = store.data.get_dst_subset(store, state)
        state.remove_edge(combine_store)
        state.remove_edge(copy_load)
        state.remove_edge(store)
        state.add_edge(
            combine, combine_store.src_conn, out, store.dst_conn, Memlet(data=out.data, subset=acc_subset, wcr=wcr)
        )
        if state.degree(mid) == 0:
            state.remove_node(mid)
        if state.degree(cpy) == 0:
            state.remove_node(cpy)

        # Drop the accumulator load path; the WCR now supplies the previous
        # accumulator value at write time.
        acc_conn = acc_read.dst_conn
        state.remove_edge(acc_read)
        if acc_conn in combine.in_connectors:
            combine.remove_in_connector(acc_conn)
        if state.degree(inp) == 0:
            state.remove_node(inp)

        propagate_memlets_state(sdfg, state)

    def _combine_copyback_map_edges(self, graph):
        """Return the spine edges ``(acc_read, combine_store, copy_load, store, map_out)`` of the
        in-map combine-then-copyback, or ``None`` if the spine is not a clean single path.

        - ``acc_read``    : ``map_entry -> combine`` carrying the accumulator (``input.data``).
        - ``combine_store``: ``combine -> combine_out`` (combine writes the private transient).
        - ``copy_load``   : ``combine_out -> copyback`` (copy tasklet reads it).
        - ``store``       : ``copyback -> map_exit`` (writes the accumulator back out of the map).
        - ``map_out``     : ``map_exit -> output`` (the accumulator leaves the map).
        """
        me, mx = self.map_entry, self.map_exit
        inp, combine, mid, cpy, out = (self.input, self.tasklet, self.combine_out, self.copyback, self.output)
        acc_reads = [e for e in graph.edges_between(me, combine) if e.data is not None and e.data.data == inp.data]
        combine_store = graph.edges_between(combine, mid)
        copy_load = graph.edges_between(mid, cpy)
        store = graph.edges_between(cpy, mx)
        map_out = graph.edges_between(mx, out)
        if (
            len(acc_reads) != 1
            or len(combine_store) != 1
            or len(copy_load) != 1
            or len(store) != 1
            or len(map_out) != 1
        ):
            return None
        return acc_reads[0], combine_store[0], copy_load[0], store[0], map_out[0]

    def _can_be_applied_combine_copyback_map(self, graph, sdfg, permissive=False):
        """Match the in-map combine-then-copyback reduction
        ``arr[S] -> map_entry -> combine -> slice -> copyback -> map_exit -> arr[S]`` where ``arr[S]``
        is a LOOP-INVARIANT accumulator (write subset independent of the map params, so every lane
        writes the SAME element -- a genuine reduction, unlike a per-lane disjoint scatter). This is
        the map-scoped mirror of the free combine-copyback (:meth:`_can_be_applied_combine_copyback`);
        the ``dace.map`` form of ``acc = max(acc, x)`` lands here (the frontend emits the combine +
        private slice + trivial copyback inside the map), which the free pattern misses.

        ``permissive``: the caller knows an enclosing loop repeats the update, so a lane may own its element
        and any operator is a reduction."""
        me, mx = self.map_entry, self.map_exit
        inp, combine, mid, cpy, out = (self.input, self.tasklet, self.combine_out, self.copyback, self.output)
        if inp.data != out.data:
            return False
        # Free map only; the combine + copyback must live in THIS map.
        if graph.entry_node(me) is not None:
            return False
        if graph.entry_node(combine) is not me or graph.entry_node(cpy) is not me:
            return False
        # The intermediate must be a private single-use transient.
        desc = sdfg.arrays.get(mid.data)
        if desc is None or not desc.transient:
            return False
        if graph.in_degree(mid) != 1 or graph.out_degree(mid) != 1:
            return False

        edges = self._combine_copyback_map_edges(graph)
        if edges is None:
            return False
        acc_read, combine_store, copy_load, store, map_out = edges
        if map_out.data.wcr is not None or store.data.wcr is not None:
            return False
        # Reduction, not scatter: the element written OUT of the map must be loop-invariant
        # (independent of every map param) so all lanes conflict on the same slot.
        acc_subset = store.data.subset
        load_subset = acc_read.data.get_src_subset(acc_read, graph)
        if acc_subset is None or load_subset is None or acc_subset != load_subset:
            return False
        if not permissive and len(acc_subset.free_symbols & set(me.map.params)) != 0:
            return False

        # copyback must be a trivial single-in / single-out copy ``<store_conn> = <copy_load_conn>``.
        if not self.is_copy(cpy, store.src_conn, copy_load.dst_conn):
            return False

        # The combining tasklet: single assignment, two data inputs (accumulator + increment),
        # one data output, an order-independent reduction of the accumulator with one other input.
        data_in = [e for e in graph.in_edges(combine) if e.data is not None and not e.data.is_empty()]
        data_out = [e for e in graph.out_edges(combine) if e.data is not None and not e.data.is_empty()]
        if len(data_in) != 2 or len(data_out) != 1:
            return False
        found = self.name_increment(combine, combine_store.src_conn, acc_read.dst_conn)
        if found is None:
            return False
        op = found[0]
        # Restrict to the min/max CALL reductions: the combine-through-a-private-slice + trivial
        # copyback is exactly how the frontend lowers ``acc = max(acc, x)`` / ``min`` inside a
        # ``dace.map`` (a 2-arg Call), the one reduction shape no other pattern catches. A ``+`` / ``*``
        # combine-copyback in a map is a vectorizer intermediate (a NormalizeWCR seeded accumulator
        # whose copyback WidenAccesses folds); converting it here would strip that copyback. Sum/prod
        # reductions reach WCR via the direct augmented-assign (expr_index 1) instead.
        return (permissive or op in self._FUNCTIONS) and sole_access(sdfg, mid)

    def _apply_combine_copyback_map(self, state: SDFGState, sdfg: SDFG):
        """Rewrite the in-map combine-then-copyback into a map-exit WCR write: the combine emits
        only the increment (accumulator operand dropped), written straight to the map exit with the
        reduction WCR (the intermediate transient and the copyback tasklet are removed); the
        accumulator load path through the map entry is dropped. Mirror of
        :meth:`_apply_combine_copyback` with the map scope."""
        me, mx = self.map_entry, self.map_exit
        inp, combine, mid, cpy, out = (self.input, self.tasklet, self.combine_out, self.copyback, self.output)
        acc_read, combine_store, copy_load, store, map_out = self._combine_copyback_map_edges(state)

        op, inc = required(self.name_increment(combine, combine_store.src_conn, acc_read.dst_conn))
        wcr = self.write_increment(combine, combine_store.src_conn, op, inc)

        # Collapse ``combine -> combine_out -> copyback -> map_exit`` into ``combine -> map_exit``,
        # carrying the reduction WCR into the map exit (propagation carries it out to the accumulator).
        acc_subset = store.data.subset
        mx_in_conn = store.dst_conn
        state.remove_edge(combine_store)
        state.remove_edge(copy_load)
        state.remove_edge(store)
        state.add_edge(
            combine, combine_store.src_conn, mx, mx_in_conn, Memlet(data=out.data, subset=acc_subset, wcr=wcr)
        )
        if state.degree(mid) == 0:
            state.remove_node(mid)
        if state.degree(cpy) == 0:
            state.remove_node(cpy)

        # Drop the accumulator load path: ``map_entry -> combine`` and, if the accumulator is no
        # longer read inside the map, the map-entry connector pair + the ``input -> map_entry`` edge.
        acc_conn = acc_read.dst_conn
        me_out_conn = acc_read.src_conn
        state.remove_edge(acc_read)
        if acc_conn in combine.in_connectors:
            combine.remove_in_connector(acc_conn)
        if me_out_conn is not None and not any(e.src_conn == me_out_conn for e in state.out_edges(me)):
            in_conn = "IN_" + me_out_conn[len("OUT_") :] if me_out_conn.startswith("OUT_") else None
            if me_out_conn in me.out_connectors:
                me.remove_out_connector(me_out_conn)
            if in_conn is not None and in_conn in me.in_connectors:
                for e in list(state.in_edges_by_connector(me, in_conn)):
                    state.remove_edge(e)
                me.remove_in_connector(in_conn)
                # The dropped read ordered the map behind a write of the accumulator
                if state.in_degree(inp) > 0:
                    state.add_nedge(inp, me, Memlet())
        if state.degree(inp) == 0:
            state.remove_node(inp)

        propagate_memlets_state(sdfg, state)

    def isolate_tasklet(
        self,
        state: SDFGState,
    ) -> SDFGState:
        tlet: nodes.Tasklet = self.tasklet
        newstate = state.parent_graph.add_state_after(state)

        # Bookkeeping
        # Ordered: these drive ``add_nodes_from`` / ``add_edge`` below, and a plain set of node
        # objects iterates in id() order -- not even PYTHONHASHSEED-stable.
        nodes_to_move = OrderedSet([tlet])
        boundary_nodes = OrderedSet()
        orig_edges = OrderedSet()

        # A tasklet inside a map moves with its outermost scope: the map's other tasklets (a fused delta) stay
        # inside the entry and exit that move.
        anchor, last = tlet, tlet
        scope = state.entry_node(tlet)
        while scope is not None:
            anchor, scope = scope, state.entry_node(scope)
        if anchor is not tlet:
            last = state.exit_node(anchor)
            subgraph = state.scope_subgraph(anchor)
            nodes_to_move = OrderedSet(subgraph.nodes())
            orig_edges = OrderedSet(subgraph.edges())

        for edge in state.in_edges(anchor):
            for e in state.memlet_path(edge):
                nodes_to_move.add(e.src)
                orig_edges.add(e)
            if isinstance(e.src, nodes.AccessNode) and isinstance(e.src.desc(state.sdfg), data.View):
                assert state.in_degree(e.src) > 0
                view_edges = sdutil.get_all_view_edges(state, e.src)
                for edge in view_edges:
                    nodes_to_move.add(edge.src)
                    orig_edges.add(edge)

        # Find all consumer nodes of `tlet`.
        for edge in state.edge_bfs(last):
            nodes_to_move.add(edge.dst)
            orig_edges.add(edge)

            # If a consumer is not an AccessNode we also have to relocate its dependencies.
            if not isinstance(edge.dst, nodes.AccessNode):
                for iedge in state.in_edges(edge.dst):
                    if iedge == edge:
                        continue
                    for e in state.memlet_path(iedge):
                        nodes_to_move.add(e.src)
                        orig_edges.add(e)

        # Define boundary nodes
        for node in nodes_to_move:
            if isinstance(node, nodes.AccessNode):
                for iedge in state.in_edges(node):
                    if iedge.src not in nodes_to_move:
                        boundary_nodes.add(node)
                        break
                if node in boundary_nodes:
                    continue
                for oedge in state.out_edges(node):
                    if oedge.dst not in nodes_to_move:
                        boundary_nodes.add(node)
                        break
        # A view left behind keeps the chain binding it to its data.
        for node in list(boundary_nodes):
            if isinstance(node.desc(state.sdfg), data.View):
                chain = sdutil.get_all_view_edges(state, node)
                boundary_nodes.update(n for e in chain for n in (e.src, e.dst) if n in nodes_to_move)

        # A duplicated view needs the chain it views duplicated with it, or the copy views nothing.
        for node in list(boundary_nodes):
            if isinstance(node.desc(state.sdfg), data.View):
                for edge in sdutil.get_all_view_edges(state, node):
                    boundary_nodes.update(n for n in (edge.src, edge.dst) if n in nodes_to_move)

        # Duplicate boundary nodes
        new_nodes = {}
        for node in boundary_nodes:
            node_ = copy.deepcopy(node)
            state.add_node(node_)
            new_nodes[node] = node_

        for edge in state.edges():
            if edge.src in boundary_nodes and edge.dst in boundary_nodes:
                state.add_edge(
                    new_nodes[edge.src], edge.src_conn, new_nodes[edge.dst], edge.dst_conn, copy.deepcopy(edge.data)
                )
            elif edge.src in boundary_nodes:
                state.add_edge(new_nodes[edge.src], edge.src_conn, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
            elif edge.dst in boundary_nodes:
                state.add_edge(edge.src, edge.src_conn, new_nodes[edge.dst], edge.dst_conn, copy.deepcopy(edge.data))

        state.remove_nodes_from(nodes_to_move)

        # Set the new parent state
        # TODO: Note sure if `add_node()` does it on its own?
        for node in nodes_to_move:
            if isinstance(node, nodes.NestedSDFG):
                node.sdfg.parent = newstate

        newstate.add_nodes_from(nodes_to_move)
        for e in orig_edges:
            newstate.add_edge(e.src, e.src_conn, e.dst, e.dst_conn, e.data)

        return newstate


class WCRToAugAssign(transformation.SingleStateTransformation):
    """
    Converts a tasklet with a write-conflict resolution to an augmented assignment subgraph (e.g., "a = a + b").
    """

    tasklet = transformation.PatternNode(nodes.Tasklet)
    output = transformation.PatternNode(nodes.AccessNode)
    map_exit = transformation.PatternNode(nodes.MapExit)
    outer_map_exit = transformation.PatternNode(nodes.MapExit)
    inp = transformation.PatternNode(nodes.AccessNode)
    nested = transformation.PatternNode(nodes.NestedSDFG)

    @classmethod
    def expressions(cls):
        return [
            sdutil.node_path_graph(cls.tasklet, cls.output),
            sdutil.node_path_graph(cls.tasklet, cls.map_exit, cls.output),
            # ``AccessNode -[wcr]-> AccessNode`` copy: WCR copy with no producing tasklet
            # (canon lowers in-place ``a[i] = a[i] + b[i]`` to ``_wcr_priv -(+=)-> a``).
            # Converted to the same explicit RMW tasklet so no stray WCR survives. Soundness:
            # can_be_applied requires the write injective over any enclosing parallel map.
            sdutil.node_path_graph(cls.inp, cls.output),
            # ``AccessNode -[wcr]-> MapExit -> AccessNode``: privatized-source variant resolved
            # AT the map boundary (LoopToMap lowers ``a[i] = a[i] - x`` to
            # ``_wcr_priv -(a-b)-> MapExit -> a``). 3rd pattern misses it: MapExit sits between.
            sdutil.node_path_graph(cls.inp, cls.map_exit, cls.output),
            # ``Tasklet -> MapExit -[wcr]-> AccessNode``: the WCR is stranded on the OUTER
            # map-exit->output edge (over-approximated to the whole array), while the inner
            # tasklet->map-exit edge carries the PRECISE per-iteration write with no WCR.
            # AugAssignToWCR mints a reduction on the outer boundary to let LoopToMap parallelize
            # the loop; when the per-iteration write is injective over the map (distinct lane ->
            # distinct element, no reduction) and the tasklet already materialises the RMW
            # (reads the destination element back), the WCR is spurious -- an atomic over a
            # conflict-free store -- and reverts to a plain indexed write. Same node topology as
            # expr 1; distinguished by which edge holds the WCR (see ``_matched_wcr_edge``).
            sdutil.node_path_graph(cls.tasklet, cls.map_exit, cls.output),
            # ``NestedSDFG -[wcr]-> MapExit -> AccessNode``: expr 4 with the RMW materialised
            # inside a body NestedSDFG instead of a bare tasklet (gramschmidt's
            # ``A[:, j] -= Q[:, k] * R[k, j]``). The boundary memlet is over-approximated to the
            # whole array there, so injectivity is decided on the PRECISE inner write subset.
            sdutil.node_path_graph(cls.nested, cls.map_exit, cls.output),
            # ``AccessNode -[wcr]-> MapExit -> MapExit -> AccessNode``: expr 3 with the output one map further
            # out (a loop body inlined into a map nest: gramschmidt's ``A[j, i] -= Q[j, k] * R[k, i]``).
            sdutil.node_path_graph(cls.inp, cls.map_exit, cls.outer_map_exit, cls.output),
        ]

    def _matched_wcr_edge(self, graph, expr_index):
        """The single matched WCR edge for ``expr_index``, or ``None``."""
        if expr_index == 0:
            edges = graph.edges_between(self.tasklet, self.output)
        elif expr_index == 1:
            edges = graph.edges_between(self.tasklet, self.map_exit)
        elif expr_index == 2:
            edges = graph.edges_between(self.inp, self.output)
        elif expr_index in (3, 6):
            edges = graph.edges_between(self.inp, self.map_exit)
        elif expr_index == 4:
            # expr 4: WCR on the OUTER map_exit->output edge (inner tasklet->map_exit WCR-free,
            # else it is expr 1's match).
            inner = graph.edges_between(self.tasklet, self.map_exit)
            if len(inner) != 1 or inner[0].data.wcr is not None:
                return None
            edges = graph.edges_between(self.map_exit, self.output)
        else:
            # expr 5: WCR on the NestedSDFG -> MapExit edge (the whole boundary chain carries it).
            edges = [e for e in graph.edges_between(self.nested, self.map_exit) if e.data.wcr is not None]
        if len(edges) != 1 or edges[0].data.wcr is None:
            return None
        return edges[0]

    def _can_revert_mapexit_wcr(self, graph, sdfg):
        """expr 4: WCR stranded on the ``map_exit -> output`` edge. Revert (drop the WCR) only
        when the PRECISE per-iteration write on the inner ``tasklet -> map_exit`` edge is a single
        conflict-free element AND the tasklet already reads the destination element back, so the
        read-modify-write is already materialised and a plain indexed store is equivalent."""
        outer = self._matched_wcr_edge(graph, 4)
        if outer is None:
            return False
        inner = graph.edges_between(self.tasklet, self.map_exit)[0]
        sub = inner.data.subset
        if sub is None or inner.data.dynamic is True or outer.data.dynamic is True:
            return False
        # Precise single-element per-iteration write only.
        if sub.num_elements() != 1:
            return False
        # Injective over the enclosing map(s): distinct lane -> distinct element (not a reduction).
        params = _enclosing_map_params(graph, self.tasklet)
        # Avoid import loop: the vectorization package imports this module.
        from dace.transformation.passes.vectorization.utils.injectivity import (
            guarded_nonzero_symbols,
            write_subset_is_injective,
        )

        if not write_subset_is_injective(sub, params, guarded_nonzero_symbols(graph)):
            return False
        # Parent-map guard (mirrors the scalar-revert path): across a nested-SDFG boundary the
        # PARENT's enclosing maps are invisible to ``_enclosing_map_params``. If an outer map's
        # param does not vary the write index, every one of its (potentially parallel) iterations
        # writes the SAME element -- a race that is only correct as the reduction it currently is.
        dst_desc = sdfg.arrays.get(self.output.data)
        dst_scope_private = (
            dst_desc is not None and dst_desc.transient and dst_desc.lifetime == dtypes.AllocationLifetime.Scope
        )
        if sdfg.parent is not None and not dst_scope_private:
            outer_map_params = set()
            for scope in get_parent_map_and_loop_scopes(sdfg, self.tasklet, graph):
                if isinstance(scope, nodes.MapEntry):
                    outer_map_params |= set(scope.map.params)
            outer_map_params -= set(params)
            ranges = enclosing_map_ranges(sdfg, graph, self.tasklet)
            if not outer_maps_vary_index(sdfg, sub, self.output.data, outer_map_params, params, ranges):
                return False
        # The tasklet must already READ BACK the destination element (same data, same subset), so
        # ``__out`` already equals ``dest <op> incoming`` and dropping the WCR keeps the accumulate.
        for ie in graph.in_edges(self.tasklet):
            if ie.data.data != self.output.data or ie.data.subset is None:
                continue
            try:
                same = ie.data.subset == sub
            except Exception:
                same = str(ie.data.subset) == str(sub)
            if same:
                return True
        return False

    def _can_revert_nested_boundary_wcr(self, graph, sdfg):
        """expr 5: the WCR on a body NestedSDFG's ``-> MapExit -> AccessNode`` boundary is spurious.

        Same reasoning as :meth:`_can_revert_mapexit_wcr`, one nesting level down: the read-modify-
        write is already materialised INSIDE the NestedSDFG (it reads the destination slice back and
        writes the combined value), and the write is injective over the enclosing map, so the atomic
        buys nothing. Decided on the precise inner subsets, because the boundary memlet is
        over-approximated to the whole array.
        """
        edge = self._matched_wcr_edge(graph, 5)
        if edge is None or edge.data.dynamic is True:
            return False
        conn = edge.src_conn
        if conn is None or conn not in self.nested.out_connectors or conn not in self.nested.in_connectors:
            return False
        if edge.data.data != self.output.data:
            return False
        write = nested_connector_subset(self.nested, conn, writes=True, boundary_subset=edge.data.subset)
        if write is None:
            return False
        # Injective over the enclosing map: distinct iteration -> distinct element, no reduction.
        # Avoid import loop: the vectorization package imports this module.
        from dace.transformation.passes.vectorization.utils.injectivity import (
            guarded_nonzero_symbols,
            write_subset_is_injective,
        )

        if not write_subset_is_injective(
            write, _enclosing_map_params(graph, self.nested), guarded_nonzero_symbols(graph)
        ):
            return False
        # The RMW must already be materialised inside: the body reads back exactly what it writes,
        # so the written value already equals ``dest <op> incoming`` and a plain store is equivalent.
        read = nested_connector_subset(self.nested, conn, writes=False, boundary_subset=edge.data.subset)
        return read is not None and str(read) == str(write)

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        if expr_index == 4:
            return self._can_revert_mapexit_wcr(graph, sdfg)
        if expr_index == 5:
            return self._can_revert_nested_boundary_wcr(graph, sdfg)
        edge = self._matched_wcr_edge(graph, expr_index)
        if edge is None:
            return False
        # ``apply`` writes the WCR body out as a tasklet expression; a body it cannot render (a logical
        # ``a or b``) keeps its WCR
        try:
            _wcr_augassign_body(edge.data.wcr)
        except NotImplementedError:
            return False

        # ``output`` is bound as SOME successor of the map exit, and an exit with several outputs
        # has one valid binding per array -- nothing in the path pattern ties it to the container
        # the matched WCR edge writes. Applying a mismatched binding pairs this edge's memlet with
        # the other array's access node (CloudSC's flux band writes four arrays through one exit).
        if expr_index in (1, 3, 6) and self.output.data != edge.data.data:
            return False
        # expr 6: the matched outer exit and output must be where THIS connector's path leads.
        if expr_index == 6 and graph.memlet_path(edge)[-1].dst is not self.output:
            return False

        # Overapproximated WCR subset (access may be dynamic) → unsupported. The two
        # sizes can be SYMBOLIC (a scatter over a dataset-sized bin array compares
        # ``npt`` vs ``1``), and a raw ``>`` on two symbolic sizes raises
        # ``TypeError: cannot determine truth value of Relational: npt > 1``. Decide it
        # symbolically and PROCEED only when the write is provably within its volume;
        # an undecidable or provably-larger difference (the over-approximated /
        # dynamic case) refuses, keeping the WCR.
        # ``volume`` is a separately stored property -- reparsed on deserialization, recomputed by
        # passes -- so its symbols need not be the subset's own instances of the same names.
        written, volume = symbolic.equalize_symbols_across(edge.data.subset.num_elements(), edge.data.volume)
        diff = symbolic.simplify(written - volume)
        if diff.is_number:
            within_volume = bool(diff <= 0)
        else:
            within = symbolic.Relation(symbolic.RelationKind.LE, written, volume)
            within_volume = symbolic.ask(within, SymbolResolver().facts_at(graph, edge.src)) is symbolic.Truth.TRUE
        if not within_volume or edge.data.dynamic is True:
            return False

        # A multi-element (slice) WCR write is an ELEMENTWISE RMW, not a scalar one. Only the
        # AccessNode->AccessNode copy (expr 2) expands it into a Map over the sliced dims (see
        # ``apply``); the tasklet-sourced (0, 1) and through-map-exit (3) patterns emit a scalar
        # ``__out = __in1 op __in2`` tasklet, which over an array memlet would codegen a bogus
        # ``double* + double*``. Refuse a non-scalar write for those -- the conflict-free WCR
        # copy simply survives for codegen (correct, just un-reverted).
        if expr_index != 2 and edge.data.subset.num_elements() != 1:
            return False
        # expr 2: the elementwise map indexes the write's slice dims and the read source's slice
        # dims IN LOCKSTEP (the k-th source multi-element dim shares a map param with the k-th
        # write multi-element dim). That is a valid elementwise copy only when the two dim
        # sequences have the same count AND matching per-dim extents in order; otherwise the
        # zip pairs mismatched dims (a wrong address). A broadcast scalar source (no multi
        # dims) is always fine. Refuse anything else -- the conflict-free WCR copy survives.
        if expr_index == 2:
            out_sub = edge.data.get_dst_subset(edge, graph)
            in_sub = edge.data.get_src_subset(edge, graph)
            if out_sub is not None and in_sub is not None:
                in_dims = _multi_element_dims(in_sub)
                out_dims = _multi_element_dims(out_sub)
                if in_dims:
                    if len(in_dims) != len(out_dims):
                        return False
                    if any(
                        sympy.simplify((i[1][1] - i[1][0]) - (o[1][1] - o[1][0])) != 0
                        for i, o in zip(in_dims, out_dims)
                    ):
                        return False

        # Soundness: dropping WCR for explicit RMW safe only where write is conflict-free.
        # Sequential (no enclosing Map) always holds; parallel Map requires write subset
        # injective over map params. Reduction (constant target) NOT injective → keeps WCR
        # (lifted to Reduce libnode / OMP-reduction elsewhere); symbolic stride → guarded passes.
        params = _enclosing_map_params(graph, edge.src)
        # Avoid import loop: the vectorization package imports this module.
        from dace.transformation.passes.vectorization.utils.injectivity import (
            guarded_nonzero_symbols,
            write_subset_is_injective,
        )

        if params and not write_subset_is_injective(edge.data.subset, params, guarded_nonzero_symbols(graph)):
            return False

        # Nested-SDFG guard: inside a NestedSDFG the enclosing maps of the PARENT are invisible to
        # the local ``_enclosing_map_params`` check. Walk the real enclosing scopes across the
        # nested-SDFG boundary and collect every enclosing MAP's parameters. If such a param does NOT
        # appear in the write index, every value of it writes the SAME element -- if that map runs in
        # parallel this is a data race that is only correct as a WCR reduction (symm's extracted
        # ``C[k, j] +=``, invariant over the outer map's ``i``). Reverting to a plain RMW would
        # introduce the race (and drop the reduction, forcing a full-range clobbering boundary).
        #
        # Whether the revert is actually a race depends on the map's SCHEDULE: a Sequential map (like
        # a LoopRegion) accumulates in order and could revert safely; a parallel one cannot. But the
        # schedule is often still ``Default`` (unresolved) here, and a later schedule-setting pass may
        # make any Default map parallel -- so rather than depend on a not-yet-decided schedule (or run
        # that pass from inside ``can_be_applied``), we conservatively treat EVERY enclosing map as
        # potentially parallel and keep the WCR. Keeping a WCR that a Sequential schedule would have
        # let revert is merely less optimal; missing a real parallel race would be WRONG. Only
        # LoopRegions -- sequential by construction -- are excluded (their ordered accumulation
        # reverts safely, and a loop-remapped injective write like covariance / azimint, whose
        # boundary maps a distinct element per outer iteration, must still revert).
        # A WCR into a transient LOCAL to this nested SDFG with SCOPE lifetime is
        # per-invocation private: an enclosing parallel map invokes the body with its OWN
        # copy each iteration, so a constant-index write cannot race across iterations and
        # the aug-assign revert is sound regardless of whether the outer map params appear in
        # the write index. (``NormalizeWCR`` interposes exactly such a ``_nnr_priv`` seeded
        # scalar for a masked/nested reduction; without this the outer-map-param check below
        # would wrongly keep its WCR, trapping a loose in-NSDFG WCR the tile emitter drops.)
        dst_desc = sdfg.arrays.get(edge.dst.data) if isinstance(edge.dst, nodes.AccessNode) else None
        dst_scope_private = (
            dst_desc is not None and dst_desc.transient and dst_desc.lifetime == dtypes.AllocationLifetime.Scope
        )
        if sdfg.parent is not None and not dst_scope_private:
            outer_map_params = set()
            for scope in get_parent_map_and_loop_scopes(sdfg, edge.src, graph):
                if isinstance(scope, nodes.MapEntry):
                    outer_map_params |= set(scope.map.params)
            outer_map_params -= set(params)
            # Compare against the write index's symbols expanded across the nested-SDFG
            # ``symbol_mapping`` chain, so an outer map param aliased to an inner iterator
            # (``_loop_it_1`` -> body ``_loop_it_2``) is still recognised as varying the write
            # (an injective per-element in-place RMW like s212 ``b[i] += a[i+1]*d[i]``), not a
            # cross-iteration reduction that must keep its WCR.
            ranges = enclosing_map_ranges(sdfg, graph, edge.src)
            if not outer_maps_vary_index(sdfg, edge.data.subset, edge.data.data, outer_map_params, params, ranges):
                return False

        return True

    def clear_boundary_wcr(self, sdfg: SDFG, data: str) -> None:
        """Drop the reduction ``AugAssignToWCR`` stamped on the enclosing nested-SDFG boundaries.

        ``AugAssignToWCR.apply`` does not stop at the state it rewrites: while the written array is
        visible outside, it walks OUT of every nesting level and marks the connector's whole memlet
        path with the same WCR, because a reduction inside a NestedSDFG is still a reduction where
        the parent sees the write. Reverting the inner WCR without the mirror walk leaves that mark
        behind as residue -- a boundary claiming an atomic no producer asks for any more. It is not
        merely untidy: the multi-dim tile vectorizer refuses a whole kernel over a loose WCR inside
        a map body (tsvc ``s212_d_single``, whose in-chunk sweep is nested), and re-running memlet
        propagation erases the same edges, which is the definition of stale derived data.

        Stops at a level that still has another WCR writer for the array, whose reduction the
        boundary is legitimately carrying.
        """
        sd = sdfg
        while sd.parent_nsdfg_node is not None:
            desc = sd.arrays.get(data)
            # A transient is invisible to the parent, so no boundary was stamped for it.
            if desc is None or desc.transient:
                return
            if any(
                e.data is not None and e.data.wcr is not None and e.data.data == data
                for st in sd.states()
                for e in st.edges()
            ):
                return
            nsdfg = sd.parent_nsdfg_node
            nstate = sd.parent
            sd = sd.parent_sdfg
            outer = list(nstate.out_edges_by_connector(nsdfg, data))
            if not outer:
                return
            for oe in outer:
                path = nstate.memlet_path(oe)
                for pe in path:
                    pe.data.wcr = None
                data = path[-1].data.data

    def apply(self, state: SDFGState, sdfg: SDFG):
        # WCR convention ``lambda acc, new``: ``__in1`` = existing dest value (read back),
        # ``__in2`` = incoming value the edge writes. ``_wcr_augassign_body`` binds by arg name
        # so non-commutative ops (``a - b``) stay correct.
        if self.expr_index in (4, 5):
            # Spurious reduction on the outer boundary: the RMW is already materialised by the
            # producer (it reads the destination back) and the write is injective over the map, so
            # the conflict-free store needs no atomic. Drop the WCR along the whole memlet path.
            edge = self._matched_wcr_edge(state, self.expr_index)
            for pe in state.memlet_path(edge):
                pe.data.wcr = None
            self.clear_boundary_wcr(sdfg, self.output.data)
            return
        if self.expr_index == 0:
            edge = state.edges_between(self.tasklet, self.output)[0]
            code = _wcr_augassign_body(edge.data.wcr)
            edge.data.wcr = None
            in_access = read_back_access(state, self.output)
            new_tasklet = state.add_tasklet("augassign", OrderedSet(("__in1", "__in2")), {"__out"}, f"__out = {code}")
            state.add_edge(in_access, None, new_tasklet, "__in1", copy.deepcopy(edge.data))
            connect_through_scalar(
                state, sdfg, self.tasklet, edge.src_conn, new_tasklet, "__in2", sdfg.arrays[self.output.data].dtype
            )
            state.add_edge(new_tasklet, "__out", self.output, edge.dst_conn, edge.data)
            state.remove_edge(edge)
        elif self.expr_index == 1:
            edge = state.edges_between(self.tasklet, self.map_exit)[0]
            # Outermost first: the read-back enters through every map the write leaves through.
            entries = [
                state.entry_node(e.dst) for e in reversed(state.memlet_path(edge)) if isinstance(e.dst, nodes.MapExit)
            ]
            code = _wcr_augassign_body(edge.data.wcr)
            for e in state.memlet_path(edge):
                e.data.wcr = None
            in_access = read_back_access(state, self.output)
            new_tasklet = state.add_tasklet("augassign", OrderedSet(("__in1", "__in2")), {"__out"}, f"__out = {code}")
            state.add_memlet_path(in_access, *entries, new_tasklet, memlet=copy.deepcopy(edge.data), dst_conn="__in1")
            connect_through_scalar(
                state, sdfg, self.tasklet, edge.src_conn, new_tasklet, "__in2", sdfg.arrays[self.output.data].dtype
            )
            state.add_edge(new_tasklet, "__out", self.map_exit, edge.dst_conn, edge.data)
            state.remove_edge(edge)
        elif self.expr_index == 2:
            # inp -[wcr]-> output copy. Materialise RMW explicitly: ``output = output <op> inp``
            # (read dest back, drop WCR). ``inp`` = incoming value; read-back of ``output`` = acc.
            edge = state.edges_between(self.inp, self.output)[0]
            code = _wcr_augassign_body(edge.data.wcr)
            m = edge.data
            # ``__in1``/``__out`` address DEST (output); ``__in2`` reads SOURCE (inp). Resolve
            # each side from the edge via get_src/dst_subset so a SCALAR WCR source (per-iter
            # partial from NormalizeWCR, ``other_subset`` None) reads its OWN element
            # instead of inheriting dest's (possibly multi-dim) slice -- inheriting gave the
            # "expected 1, got 2" mismatch on 2-D writes (``aa[i, i]``). ``None`` side = whole array.
            out_subset = m.get_dst_subset(edge, state)
            in_subset = m.get_src_subset(edge, state)
            dims = _multi_element_dims(out_subset) if out_subset is not None else []
            read_back = read_back_access(state, self.output)
            new_tasklet = state.add_tasklet("augassign", OrderedSet(("__in1", "__in2")), {"__out"}, f"__out = {code}")

            if not dims:
                # Scalar RMW: ``__in1``/``__out`` address DEST (output); ``__in2`` reads SOURCE
                # (inp). Resolve each side from the edge via get_src/dst_subset so a SCALAR WCR
                # source (per-iter partial from NormalizeWCR, ``other_subset`` None) reads
                # its OWN element instead of inheriting dest's (possibly multi-dim) slice --
                # inheriting gave the "expected 1, got 2" mismatch on 2-D writes (``aa[i, i]``).
                # ``None`` side = whole array.
                def _dst_memlet() -> Memlet:  # a fresh copy per use (no shared subset refs)
                    if out_subset is not None:
                        return Memlet(data=self.output.data, subset=copy.deepcopy(out_subset))
                    return Memlet.from_array(self.output.data, sdfg.arrays[self.output.data])

                if in_subset is not None:
                    in_memlet = Memlet(data=self.inp.data, subset=copy.deepcopy(in_subset))
                else:
                    in_memlet = Memlet.from_array(self.inp.data, sdfg.arrays[self.inp.data])
                # A copy inside a map reads the destination back through the map entries it sits in, as expr 1
                # does; a read-back added beside the scope would cross into it without one.
                entries = []
                scope = state.entry_node(self.inp)
                while scope is not None:
                    entries.insert(0, scope)
                    scope = state.entry_node(scope)
                state.add_memlet_path(read_back, *entries, new_tasklet, memlet=_dst_memlet(), dst_conn="__in1")
                state.add_edge(self.inp, edge.src_conn, new_tasklet, "__in2", in_memlet)
                state.add_edge(new_tasklet, "__out", self.output, edge.dst_conn, _dst_memlet())
            else:
                # Slice-WCR ``out[slice] (wcr)= inp[slice]``: an elementwise RMW. Wrap the tasklet
                # in a fresh Map with one 0-based iterator per multi-element dim -- ``out[i] =
                # out[i] op inp[i]`` -- so codegen emits a per-element loop instead of a scalar
                # body over an array memlet (the ``double* + double*`` bug). Each side is addressed
                # at its OWN ``lo + q*step`` (``_index_dims``), so a shifted / strided source is
                # read correctly (``can_be_applied`` guarantees matching per-dim counts). The map
                # param counts come from the write's dims; a scalar / whole-array source broadcasts.
                params = [f"__wcr_i{k}" for k in range(len(dims))]
                psyms = [symbolic.pystr_to_symbolic(p) for p in params]
                me, mx = state.add_map(
                    "augassign_map",
                    {
                        p: subsets.Range([(0, symbolic.int_floor(rng[1] - rng[0], rng[2]), 1)])
                        for p, (_, rng) in zip(params, dims)
                    },
                )
                dst_pe = _index_dims(out_subset, dims, psyms)
                in_dims = _multi_element_dims(in_subset) if in_subset is not None else []
                if in_subset is not None and in_dims:
                    src_pe = _index_dims(in_subset, in_dims, psyms[: len(in_dims)])
                    in_memlet = Memlet(data=self.inp.data, subset=src_pe)
                elif in_subset is not None:
                    in_memlet = Memlet(data=self.inp.data, subset=copy.deepcopy(in_subset))  # scalar/broadcast
                else:
                    in_memlet = Memlet.from_array(self.inp.data, sdfg.arrays[self.inp.data])
                state.add_memlet_path(
                    read_back,
                    me,
                    new_tasklet,
                    dst_conn="__in1",
                    memlet=Memlet(data=self.output.data, subset=copy.deepcopy(dst_pe)),
                )
                state.add_memlet_path(
                    self.inp, me, new_tasklet, src_conn=edge.src_conn, dst_conn="__in2", memlet=in_memlet
                )
                state.add_memlet_path(
                    new_tasklet,
                    mx,
                    self.output,
                    src_conn="__out",
                    dst_conn=edge.dst_conn,
                    memlet=Memlet(data=self.output.data, subset=copy.deepcopy(dst_pe)),
                )
            state.remove_edge(edge)
        else:
            # inp -[wcr]-> MapExit -> output: privatized source resolved at map boundary.
            # Mirror expr 1 but read incoming operand from ``inp`` (AccessNode) not a tasklet:
            # ``output = output <op> inp``, reading dest back through the map entry, dropping WCR.
            edge = state.edges_between(self.inp, self.map_exit)[0]
            # Outermost first: the read-back enters through every map enclosing ``inp``, not only the ones the write
            # leaves through -- an output that sits inside an outer map (a nested loop body inlined into a map nest)
            # is still reached only through that outer map's entry.
            entries = []
            scope = state.entry_node(self.inp)
            while scope is not None:
                entries.insert(0, scope)
                scope = state.entry_node(scope)
            code = _wcr_augassign_body(edge.data.wcr)
            for e in state.memlet_path(edge):
                e.data.wcr = None
            in_access = read_back_access(state, self.output)
            new_tasklet = state.add_tasklet("augassign", OrderedSet(("__in1", "__in2")), {"__out"}, f"__out = {code}")
            state.add_memlet_path(in_access, *entries, new_tasklet, memlet=copy.deepcopy(edge.data), dst_conn="__in1")
            state.add_edge(
                self.inp,
                edge.src_conn,
                new_tasklet,
                "__in2",
                Memlet.from_array(self.inp.data, sdfg.arrays[self.inp.data]),
            )
            state.add_edge(new_tasklet, "__out", self.map_exit, edge.dst_conn, edge.data)
            state.remove_edge(edge)

        self.clear_boundary_wcr(sdfg, self.output.data)
