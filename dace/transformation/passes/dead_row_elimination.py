# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Remove, shrink or guard the writes into the rows of a transient that nothing reads.

``sink = np.zeros((n + 1, b)); sink[0:n] = c; pos = np.where(ok, x, n); sink[pos[i]] += v[i]; c[:] = sink[0:n]`` sends
every update it does not want into a dump row ``n``. Nothing reads row ``n``: its fill and every update that lands
there are dead. They are not harmless either: the dump row is one more row each scatter thread may write, so a
range-private copy spans from the thread's own rows to row ``n``, and no write of the scatter is confined to the
rows of its own iteration.

The live rows of a transient along one axis are the hull ``[lo, hi]`` of that axis over every subset read out of its
access nodes; a write-conflict-resolved store reads only the element it updates, which no one else sees through it. A
read whose tasklet writes the array alone (a recurrence ``t[i + 1, 1] = t[i, 1] * a[i]``) counts only once the rows
it feeds are live, so a column that only feeds itself is dead.
Where ``[lo, hi]`` lies strictly inside the axis's extent:

* a write whose rows all lie outside ``[lo, hi]`` (the dump row's fill) is removed;
* a map whose only write is into part of the array at an affine row ``a * p + b`` of its parameter ``p`` (``a > 0``)
  runs ``p`` over the live rows alone, and a fill library node of part of the array fills the live rows alone; a fill
  over the whole array stays whole, since it defines the array (adi's ``np.zeros`` fills fuse into one map), while a
  map computing the whole array from its inputs shrinks;
* a nested SDFG's store into the array at rows that all miss ``[lo, hi]`` is removed (``t[i, 1]`` written in both
  branches of a map body's ``if`` while only ``t[:, 0]`` is read), when the nest passes that axis whole;
* a nested SDFG's state that only stores into the array at one row ``r`` read at run time is guarded by
  ``lo <= r <= hi``: the select ``where(ok, x, n)`` becomes the guard ``if ok`` on the store.

Anything else -- a read in control flow, through a View or at an index a scope rebinds, reads whose hull is not
decidable, a nested SDFG reading what it writes -- keeps every write. Non-transient arrays are never touched.
"""

from typing import Any

import sympy

from dace import SDFG, data, properties, subsets, symbolic
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, SDFGState
from dace.sdfg.utils import data_in_edges
from dace.transformation import pass_pipeline as ppl

__all__ = [
    "DeadRowElimination",
    "Rows",
    "at_least",
    "guard",
    "guarded",
    "live_rows",
    "outside",
    "remove_write",
    "shrink_fill",
    "shrink_map",
    "single_row_store_state",
]

#: Live rows ``(lo, hi)`` along one axis, inclusive.
Rows = tuple[Any, Any]


def lower_bound(expr: Any, facts: symbolic.Facts) -> sympy.Expr | None:
    """A bound ``expr`` never falls below: each ``floor(x / c)`` and ``ceiling(x / c)`` (``c`` a positive integer)
    becomes the bound on the side that lowers ``expr``, and each symbol carries the sign and integrality ``facts``
    prove (an array extent is nonnegative by the canonical contract); ``None`` when a rounding is not of that form."""
    expr = sympy.expand(symbolic.relax_int_floor(sympy.sympify(expr)))
    for term in expr.atoms(sympy.floor, sympy.ceiling):
        numerator, denominator = term.args[0].as_numer_denom()
        scale = expr.coeff(term)
        if not denominator.is_Integer or denominator <= 0 or not scale.is_Number or term.args[0].has(sympy.floor):
            return None
        rounding_up = isinstance(term, sympy.ceiling)
        low = (numerator + (0 if rounding_up else 1 - denominator)) / denominator
        high = (numerator + (denominator - 1 if rounding_up else 0)) / denominator
        expr = sympy.expand(expr.subs(term, low if scale > 0 else high))
    return expr.xreplace({s: sympy.Symbol(s.name, **facts.assumptions(s.name)) for s in expr.free_symbols})


def positive(expr: Any, facts: symbolic.Facts | None = None) -> bool:
    """Whether ``expr`` is provably positive: a positive constant, or positive under ``facts``."""
    value = symbolic.simplify(expr)
    if not symbolic.issymbolic(value):
        return value > 0
    bound = None if facts is None else lower_bound(value, facts)
    return bound is not None and bound.is_positive is True


def at_least(expr: Any, other: Any, facts: symbolic.Facts | None = None) -> bool:
    """Whether ``expr >= other`` provably: their difference is a non-negative constant, or non-negative under
    ``facts``."""
    expr = sympy.sympify(expr)
    # A Min is at least ``other`` when every argument is, a Max when one is: sympy cannot decide it through the sum
    if isinstance(expr, sympy.Min):
        return all(at_least(arg, other, facts) for arg in expr.args)
    if isinstance(expr, sympy.Max):
        return any(at_least(arg, other, facts) for arg in expr.args)
    value = symbolic.simplify(expr - other)
    if not symbolic.issymbolic(value):
        return value >= 0
    bound = None if facts is None else lower_bound(value, facts)
    return bound is not None and bound.is_nonnegative is True


def hull(rows: Rows, begin: Any, end: Any, facts: symbolic.Facts) -> Rows | None:
    """The smallest range holding ``rows`` and ``[begin, end]``, or ``None`` when the bounds do not compare."""
    lo = rows[0] if at_least(begin, rows[0], facts) else begin if at_least(rows[0], begin, facts) else None
    hi = rows[1] if at_least(rows[1], end, facts) else end if at_least(end, rows[1], facts) else None
    return None if lo is None or hi is None else (lo, hi)


def self_feeds(state: SDFGState, edge: Any, name: str) -> list[subsets.Range] | None:
    """The subsets of ``name`` a read ``edge`` feeds when its reader is a tasklet that writes ``name`` alone, directly
    and without WCR (``t[i + 1, 1] = t[i, 1] * a[i]``); ``None`` when the read feeds anything else."""
    reader = edge.dst
    if not isinstance(reader, nodes.Tasklet) or reader.has_side_effects(state.sdfg):
        return None
    fed = []
    for out in state.out_edges(reader):
        if out.data.is_empty():
            continue
        if out.data.wcr is not None or not isinstance(out.dst, nodes.AccessNode) or out.dst.data != name:
            return None
        subset = out.data.get_dst_subset(out, state)
        if not isinstance(subset, subsets.Range):
            return None
        fed.append(subset)
    return fed or None


def read_subsets(sdfg: SDFG, name: str) -> list[tuple[subsets.Range, list[subsets.Range] | None]] | None:
    """Every subset of ``name`` read in ``sdfg``'s dataflow, each with the subsets of ``name`` alone it feeds
    (:func:`self_feeds`), or ``None`` where a read is not a range, control flow reads ``name`` or a view binds it."""
    # WHY lazy: dead_stores imports this module's row matchers at top level, so importing dead_stores here would cycle.
    from dace.transformation.passes.canonicalize.dead_stores import control_reads

    if any(name in control_reads(region) for region in sdfg.all_control_flow_regions()):
        return None
    found = []
    for state in sdfg.states():
        for node in state.data_nodes():
            desc = node.desc(sdfg)
            if isinstance(desc, data.View) and any(e.data.data == name for e in state.all_edges(node)):
                return None
            if node.data != name:
                continue
            for edge in state.out_edges(node):
                if edge.data.is_empty():
                    continue
                subset = edge.data.get_src_subset(edge, state)
                if not isinstance(subset, subsets.Range):
                    return None
                found.append((subset, self_feeds(state, edge, name)))
    return found


def axis_rows(
    reads: list[tuple[subsets.Range, list[subsets.Range] | None]], axis: int, bound: set[str], facts: symbolic.Facts
) -> Rows | None:
    """The live rows of one axis: the hull of the reads that feed anything but the array itself, grown by each read
    that feeds the array at rows that may be live, to a fixed point; ``None`` when a needed read's rows are not
    decidable (a symbol some scope rebinds) or nothing outside the array reads it."""

    def rows_of(subset: subsets.Range) -> Rows | None:
        begin, end = subset[axis][0], subset[axis][1]
        names = {str(s) for b in (begin, end) for s in symbolic.pystr_to_symbolic(str(b)).free_symbols}
        return None if names & bound else (begin, end)

    rows: Rows | None = None
    pending = []
    for subset, fed in reads:
        if fed is not None:
            pending.append((subset, fed))
            continue
        here = rows_of(subset)
        if here is None:
            return None
        rows = here if rows is None else hull(rows, here[0], here[1], facts)
        if rows is None:
            return None
    if rows is None:
        return None
    grown = True
    while grown and pending:
        grown = False
        for item in list(pending):
            subset, fed = item
            if all(outside(f[axis][0], f[axis][1], rows, facts) for f in fed):
                continue
            here = rows_of(subset)
            if here is None:
                return None
            rows = hull(rows, here[0], here[1], facts)
            if rows is None:
                return None
            pending.remove(item)
            grown = True
    return rows


def live_rows(sdfg: SDFG, name: str, bound: set[str]) -> tuple[int, Rows] | None:
    """The first axis of ``name`` whose live rows (:func:`axis_rows`) lie strictly inside its extent, with them; else
    ``None``."""
    desc = sdfg.arrays[name]
    facts = sdfg.facts()
    reads = read_subsets(sdfg, name)
    if not reads:
        return None
    for axis, extent in enumerate(desc.shape):
        rows = axis_rows(reads, axis, bound, facts)
        if rows is not None and inside(rows, extent, facts):
            return axis, rows
    return None


def inside(rows: Rows, extent: Any, facts: symbolic.Facts) -> bool:
    """Whether ``rows`` lie strictly inside ``[0, extent - 1]``: a positive gap at one end, or one end spelled apart from
    the extent's and not put there by the facts (``N // 2 - 1`` vs ``N - 1``: equal only when ``N`` is 0 or 1, where
    shrinking to the hull changes nothing; ``Min(H - 1, Max(0, H + r - 1))`` is ``H - 1`` for ``H >= 1``, ``r >= 0``, and
    a range respelled so would only keep fusion from matching it). The rows are the hull of reads, which are in bounds
    by the program's contract, so ``[N - 1, N - 1]`` is inside ``[0, N - 1]`` though ``N - 1 >= 0`` needs ``N >= 1``: a
    read of row ``N - 1`` says so."""
    if positive(rows[0], facts) or positive(extent - 1 - rows[1], facts):
        return True
    return not (at_least(0, rows[0], facts) and at_least(rows[1], extent - 1, facts))


def outside(begin: Any, end: Any, rows: Rows, facts: symbolic.Facts) -> bool:
    """Whether ``[begin, end]`` provably misses ``rows``: a positive gap on either side."""
    return positive(begin - rows[1], facts) or positive(rows[0] - end, facts)


def single_row_store_state(state: SDFGState, name: str, axis: int) -> Any | None:
    """The row ``r`` along ``axis`` at which ``state`` stores into ``name``, when that is all it writes; else
    ``None``."""
    row = None
    for node in state.data_nodes():
        written = data_in_edges(state, node)
        if not written:
            continue
        if node.data != name or state.out_degree(node) > 0:
            return None
        for edge in written:
            subset = edge.data.get_dst_subset(edge, state)
            if not isinstance(subset, subsets.Range) or subset[axis][0] != subset[axis][1]:
                return None
            if row is not None and symbolic.equal(row, subset[axis][0], is_length=False) is not True:
                return None
            row = subset[axis][0]
    return row


def guard(state: SDFGState, condition: str) -> None:
    """Run ``state`` only where ``condition`` holds: move it into the one branch of a new conditional block."""
    parent = state.parent_graph
    block = ConditionalBlock(f"{state.label}_rows", sdfg=state.sdfg, parent=parent)
    branch = ControlFlowRegion(f"{state.label}_rows_branch", sdfg=state.sdfg, parent=block)
    incoming, outgoing = parent.in_edges(state), parent.out_edges(state)
    start = parent.start_block is state
    parent.add_node(block, ensure_unique_name=True, is_start_block=start)
    for edge in incoming:
        parent.add_edge(edge.src, block, edge.data)
    for edge in outgoing:
        parent.add_edge(block, edge.dst, edge.data)
    parent.remove_node(state)
    state.parent_graph = branch
    branch.add_node(state, is_start_block=True)
    block.add_branch(CodeBlock(condition), branch)


def guarded(state: SDFGState, condition: str) -> bool:
    """Whether ``state`` already runs under ``condition`` alone."""
    branch = state.parent_graph
    block = branch.parent_graph if isinstance(branch, ControlFlowRegion) else None
    return (
        isinstance(block, ConditionalBlock)
        and len(block.branches) == 1
        and block.branches[0][1] is branch
        and block.branches[0][0] is not None
        and block.branches[0][0].as_string == CodeBlock(condition).as_string
    )


def spelled_alike(nested: nodes.NestedSDFG, rows: Rows) -> bool:
    """Whether ``rows`` mean the same inside ``nested``: each of their symbols is mapped to itself."""
    names = {str(s) for bound in rows for s in symbolic.pystr_to_symbolic(str(bound)).free_symbols}
    return all(str(nested.symbol_mapping.get(name)) == name for name in names)


def guard_nested_stores(state: SDFGState, nested: nodes.NestedSDFG, inner: str, axis: int, rows: Rows) -> int:
    """Guard every state of ``nested`` that only stores into ``inner`` at one row by ``rows``; how many it guarded."""
    if nested.sdfg is None or not spelled_alike(nested, rows):
        return 0
    if any(e.dst_conn == inner for e in state.in_edges(nested)):
        return 0
    body = nested.sdfg
    stores = []
    for inner_state in body.states():
        for node in inner_state.data_nodes():
            if node.data != inner:
                continue
            if inner_state.out_degree(node) > 0:
                return 0  # the nested SDFG reads what it writes
            if inner_state.in_degree(node) > 0:
                row = single_row_store_state(inner_state, inner, axis)
                if row is None:
                    return 0
                stores.append((inner_state, row))
    count = 0
    for inner_state, row in stores:
        condition = f"(({rows[0]}) <= ({row})) and (({row}) <= ({rows[1]}))"
        if not guarded(inner_state, condition):
            guard(inner_state, condition)
            count += 1
    return count


def drop_dead_nested_rows(
    state: SDFGState, entry: Any, nested: nodes.NestedSDFG, inner: str, axis: int, rows: Rows
) -> int:
    """Remove each store inside ``nested`` into ``inner`` whose rows along ``axis`` all miss ``rows``; how many.

    The nest passes the array along ``axis`` whole (its subset there starts at 0, the inner extent is the outer one),
    so an inner row is the outer row; it reads nothing of ``inner``, so a removed store is seen by no one."""
    if nested.sdfg is None or not spelled_alike(nested, rows):
        return 0
    if any(e.dst_conn == inner for e in state.in_edges(nested)):
        return 0
    outer = entry.data.subset
    inner_desc = nested.sdfg.arrays.get(inner)
    outer_desc = state.sdfg.arrays[entry.data.data]
    if not isinstance(outer, subsets.Range) or inner_desc is None or len(inner_desc.shape) != len(outer_desc.shape):
        return 0
    if symbolic.equal(outer[axis][0], 0, is_length=False) is not True:
        return 0
    if symbolic.equal(inner_desc.shape[axis], outer_desc.shape[axis]) is not True:
        return 0
    facts = nested.sdfg.facts()
    dead = []
    for inner_state in nested.sdfg.states():
        for node in inner_state.data_nodes():
            if node.data != inner:
                continue
            if inner_state.out_degree(node) > 0:
                return 0  # the nested SDFG reads what it writes
            for edge in inner_state.in_edges(node):
                if edge.data.is_empty() or edge.data.wcr is not None:
                    continue
                subset = edge.data.get_dst_subset(edge, inner_state)
                if isinstance(subset, subsets.Range) and outside(subset[axis][0], subset[axis][1], rows, facts):
                    dead.append((inner_state, edge))
    for inner_state, edge in dead:
        remove_write(inner_state, edge)
    return len(dead)


def remove_write(state: SDFGState, edge: Any) -> None:
    """Remove the write ``edge`` ends, and the tasklet and map that only produced it."""
    source = state.memlet_path(edge)[0].src
    state.remove_memlet_path(edge, remove_orphans=True)
    if not isinstance(source, nodes.Tasklet) or any(not e.data.is_empty() for e in state.out_edges(source)):
        return
    scope = state.entry_node(source)
    scope_exit = state.exit_node(scope) if scope is not None else None
    for incoming in state.in_edges(source):
        if incoming.data.is_empty():
            state.remove_edge(incoming)
        else:
            state.remove_memlet_path(incoming, remove_orphans=True)
    state.remove_node(source)  # with the empty edge that kept the scope connected
    # A map left with nothing in it goes too
    if scope is not None and all(e.dst is scope_exit for e in state.out_edges(scope)):
        if all(e.src is scope for e in state.in_edges(scope_exit)):
            state.remove_nodes_from([scope, scope_exit])
    state.remove_nodes_from([n for n in state.data_nodes() if state.degree(n) == 0])


def shrink_map(sdfg: SDFG, state: SDFGState, edge: Any, axis: int, rows: Rows, bound: set[str]) -> bool:
    """Run the map whose only write is ``edge`` over the live ``rows`` of its affine row index alone.

    :returns: whether the map range changed.
    """
    exit_node = edge.src
    # A map nested in another may shrink too (a scratch row ``tmp[j]`` under ``map[i]``): the live rows name no symbol a
    # scope rebinds (``live_rows``), so they mean the same at every level
    if not isinstance(exit_node, nodes.MapExit) or state.out_degree(exit_node) != 1 or state.in_degree(exit_node) != 1:
        return False
    entry = state.entry_node(exit_node)
    inner = state.in_edges(exit_node)[0]
    if inner.data.wcr is not None or inner.data.dynamic or not isinstance(inner.src, nodes.Tasklet):
        return False
    scope = state.scope_subgraph(entry)
    if any(isinstance(n, nodes.Tasklet) and n.has_side_effects(sdfg) for n in scope.nodes()):
        return False
    # The map exit has this one write, so a transient inside the scope is the scope's own (``tmp_slice``)
    if any(
        not isinstance(n, (nodes.Tasklet, nodes.MapEntry, nodes.MapExit))
        and not (isinstance(n, nodes.AccessNode) and n.desc(sdfg).transient)
        for n in scope.nodes()
    ):
        return False
    subset = inner.data.get_dst_subset(inner, state)
    if not isinstance(subset, subsets.Range) or subset[axis][0] != subset[axis][1]:
        return False
    index = subset[axis][0]
    params = entry.map.params
    used = [p for p in params if symbolic.symbol(p) in index.free_symbols] if symbolic.issymbolic(index) else []
    if len(used) != 1:
        return False
    param = symbolic.symbol(used[0])
    scale = symbolic.simplify(sympy.diff(index, param))
    offset = symbolic.simplify(index - scale * param)
    if symbolic.issymbolic(scale) or scale <= 0 or {str(s) for s in offset.free_symbols} & (bound | set(params)):
        return False
    if any(symbolic.symbol(used[0]) in subset[d][0].free_symbols for d in range(len(subset)) if d != axis):
        return False
    position = params.index(used[0])
    begin, end, step = entry.map.range[position]
    if step != 1:
        return False
    first = rows[0] - offset if scale == 1 else symbolic.int_ceil(rows[0] - offset, scale)
    last = rows[1] - offset if scale == 1 else symbolic.int_floor(rows[1] - offset, scale)
    facts = sdfg.facts()
    new_begin = begin if at_least(begin, first, facts) else first if at_least(first, begin, facts) else None
    new_end = end if at_least(last, end, facts) else last if at_least(end, last, facts) else None
    # A map writing the whole axis holds the live rows by the reads' in-bounds contract: they are its new range
    extent = sdfg.arrays[edge.dst.data].shape[axis]
    if new_begin is None and symbolic.equal(scale * begin + offset, 0, is_length=False) is True:
        new_begin = first
    if new_end is None and symbolic.equal(scale * end + offset, extent - 1, is_length=False) is True:
        new_end = last
    if new_begin is None or new_end is None:
        return False
    if (
        symbolic.equal(new_begin, begin, is_length=False) is True
        and symbolic.equal(new_end, end, is_length=False) is True
    ):
        return False
    ranges = list(entry.map.range.ranges)
    ranges[position] = (new_begin, new_end, 1)
    entry.map.range = subsets.Range(ranges)
    outer = edge.data.get_dst_subset(edge, state)
    if isinstance(outer, subsets.Range):
        dims = list(outer.ranges)
        dims[axis] = (scale * new_begin + offset, scale * new_end + offset, 1)
        if edge.data.dst_subset is not None or edge.data.data == edge.dst.data:
            outer_dims = subsets.Range(dims)
            if edge.data.dst_subset is not None:
                edge.data.dst_subset = outer_dims
            else:
                edge.data.subset = outer_dims
    return True


def computes(state: SDFGState, edge: Any) -> bool:
    """Whether ``edge`` leaves a map whose one tasklet reads data, as opposed to a fill of constants."""
    if not isinstance(edge.src, nodes.MapExit) or state.in_degree(edge.src) != 1:
        return False
    source = state.in_edges(edge.src)[0].src
    return isinstance(source, nodes.Tasklet) and any(not e.data.is_empty() for e in state.in_edges(source))


def shrink_fill(state: SDFGState, edge: Any, axis: int, rows: Rows, facts: symbolic.Facts) -> bool:
    """Fill the live ``rows`` alone of the fill library node ``edge`` comes from; whether the fill changed."""
    subset = edge.data.get_dst_subset(edge, state)
    if not isinstance(subset, subsets.Range) or subset[axis][2] != 1:
        return False
    begin, end, _ = subset[axis]
    new_begin = begin if at_least(begin, rows[0], facts) else rows[0] if at_least(rows[0], begin, facts) else None
    new_end = end if at_least(rows[1], end, facts) else rows[1] if at_least(end, rows[1], facts) else None
    if new_begin is None or new_end is None:
        return False
    if (
        symbolic.equal(new_begin, begin, is_length=False) is True
        and symbolic.equal(new_end, end, is_length=False) is True
    ):
        return False
    dims = list(subset.ranges)
    dims[axis] = (new_begin, new_end, 1)
    if edge.data.dst_subset is not None:
        edge.data.dst_subset = subsets.Range(dims)
    else:
        edge.data.subset = subsets.Range(dims)
    return True


@properties.make_properties
class DeadRowElimination(ppl.Pass):
    """Remove, shrink or guard the writes into rows of a transient that no read observes (module docstring)."""

    CATEGORY: str = "Simplification"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Nodes | ppl.Modifies.Edges | ppl.Modifies.CFG

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return bool(modified & (ppl.Modifies.Nodes | ppl.Modifies.Edges))

    def depends_on(self):
        return set()

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> int | None:
        """Remove, shrink or guard the dead row writes of ``sdfg`` and its nested SDFGs.

        :returns: how many writes changed, or ``None`` if none did (then ``sdfg`` is left as it was).
        """
        # WHY lazy: dead_stores imports this module's row matchers at top level, so importing dead_stores here
        # would cycle.
        from dace.transformation.passes.canonicalize.dead_stores import Reads

        changed = 0
        for sd in sdfg.all_sdfgs_recursive():
            reads = Reads(sd)
            reads.gather()
            for name, desc in list(sd.arrays.items()):
                if type(desc) is not data.Array or not desc.transient or not desc.shape:
                    continue
                found = live_rows(sd, name, reads.bound)
                if found is None:
                    continue
                axis, rows = found
                for state in list(sd.states()):
                    for node in [n for n in state.data_nodes() if n.data == name]:
                        for edge in list(state.in_edges(node)):
                            changed += self.handle_write(sd, state, edge, axis, rows, reads.bound)
        return changed or None

    @staticmethod
    def handle_write(sdfg: SDFG, state: SDFGState, edge: Any, axis: int, rows: Rows, bound: set[str]) -> int:
        """Remove, shrink or guard the one write ``edge``; how many writes changed."""
        if edge.data.is_empty():
            return 0
        source = state.memlet_path(edge)[0]
        if isinstance(source.src, nodes.NestedSDFG):
            dropped = drop_dead_nested_rows(state, source, source.src, source.src_conn, axis, rows)
            return dropped + guard_nested_stores(state, source.src, source.src_conn, axis, rows)
        subset = edge.data.get_dst_subset(edge, state)
        if edge.data.dynamic or not isinstance(subset, subsets.Range):
            return 0
        facts = sdfg.facts()
        if outside(subset[axis][0], subset[axis][1], rows, facts):
            remove_write(state, edge)
            return 1
        # A fill of the whole container is its definition, which fusion and memset lowering keep whole (adi's
        # np.zeros); a map computing the whole container from its inputs shrinks like any other write
        if subset.covers(subsets.Range.from_array(sdfg.arrays[edge.dst.data]), sdfg.facts()) and not computes(
            state, edge
        ):
            return 0
        if isinstance(edge.src, FillLibraryNode):
            return int(shrink_fill(state, edge, axis, rows, facts))
        return int(shrink_map(sdfg, state, edge, axis, rows, bound))
