# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Guarded fusion of adjacent-range sibling loops, and the symbolic and value-key helpers it shares."""

from collections.abc import Callable, Container
from typing import Any

import sympy

import dace
from dace import symbolic
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.narrowing import as_expr
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, SDFGState, SymbolResolver
from dace.transformation.passes.analysis import loop_analysis

#: Interned value keys: two nodes with one id compute one value, in any body they appear in.
ValueIds = dict[tuple, int]


def ceil_to_int_floor(expr: symbolic.SymbolicType) -> symbolic.SymbolicType:
    """Rewrite DaCe ``int_ceil(a, k)`` with positive integer constant ``k`` to ``int_floor(a + k - 1, k)``.

    Exact for all integers ``a`` and ``k >= 1``; lets :func:`dace.symbolic.provably_le` reason
    over ``WhileToFor``'s exit values (e.g. ``17 * Max(0, int_ceil(N - 16, 17))``) using its
    existing ``int_floor`` rules.
    """
    return expr.replace(
        lambda x: x.func.__name__ == "int_ceil" and len(x.args) == 2 and x.args[1].is_Integer and int(x.args[1]) > 0,
        lambda x: symbolic.int_floor(x.args[0] + x.args[1] - 1, x.args[1]),
    )


def int_floor_to_sympy(expr: symbolic.SymbolicType) -> symbolic.SymbolicType:
    """Rewrite DaCe ``int_floor`` / ``int_ceil`` sub-terms as SymPy ``floor`` / ``ceiling``.

    ``int_floor`` and ``int_ceil`` are opaque to :func:`sympy.simplify`, so genuine identities
    such as ``int_floor(N - 11, 11) + 1 == int_floor(N, 11)`` or
    ``int_ceil(N - 16, 17) == int_floor(N, 17)`` are left unproven. SymPy's ``floor`` knows
    ``floor(x + k) == floor(x) + k`` for integer ``k``, which is what an adjacency check between
    a tile bound and a remainder start needs.
    """
    expr = ceil_to_int_floor(expr)
    expr = expr.replace(
        lambda x: x.func.__name__ == "int_floor" and len(x.args) == 2, lambda x: sympy.floor(x.args[0] / x.args[1])
    )
    return expr.replace(
        lambda x: x.func.__name__ == "int_ceil" and len(x.args) == 2, lambda x: sympy.ceiling(x.args[0] / x.args[1])
    )


def simplify_extrema(expr: symbolic.SymbolicType, facts: symbolic.Facts | None) -> symbolic.SymbolicType:
    """Drop ``Max`` / ``Min`` operands that ``facts`` proves redundant (e.g. ``Max(0, int_floor(N, 17))``)."""
    expr = ceil_to_int_floor(as_expr(expr))
    if facts is None or not expr.atoms(sympy.Max, sympy.Min):
        return expr

    def collapse_max(node: sympy.Max) -> sympy.Expr:
        if len(node.args) == 2:
            a, b = node.args
            if provably_ordered(a, b, facts):
                return b
            if provably_ordered(b, a, facts):
                return a
        return node

    def collapse_min(node: sympy.Min) -> sympy.Expr:
        if len(node.args) == 2:
            a, b = node.args
            if provably_ordered(a, b, facts):
                return a
            if provably_ordered(b, a, facts):
                return b
        return node

    expr = expr.replace(lambda x: isinstance(x, sympy.Max), collapse_max)
    expr = expr.replace(lambda x: isinstance(x, sympy.Min), collapse_min)
    return expr


def symbolically_equal(a: symbolic.SymbolicType, b: symbolic.SymbolicType, facts: symbolic.Facts | None = None) -> bool:
    """Whether two symbolic expressions are provably equal, floor/ceil/facts-aware.

    :param a: First expression.
    :param b: Second expression.
    :param facts: Optional scope symbol facts (e.g. ``N >= 0`` for ``Max(0, int_ceil(...))``).
    :returns: ``True`` iff ``a - b`` simplifies to zero, else ``False``.
    """
    try:
        # The two expressions come from different sources (two memlets, a subset against a reparsed bound), so a shared
        # name can carry two symbol instances with different dtypes.
        pa, pb = symbolic.equalize_symbols_across(symbolic.pystr_to_symbolic(a), symbolic.pystr_to_symbolic(b))
        diff = symbolic.simplify(as_expr(pa) - as_expr(pb))
        if diff == 0:
            return True
        if symbolic.simplify(int_floor_to_sympy(diff)) == 0:
            return True
        if facts is not None:
            sa = simplify_extrema(pa, facts)
            sb = simplify_extrema(pb, facts)
            sdiff = symbolic.simplify(as_expr(sa) - as_expr(sb))
            if sdiff == 0 or symbolic.simplify(int_floor_to_sympy(sdiff)) == 0:
                return True
        return False
    except Exception:
        return False


def value_keys(
    state: SDFGState,
    node_key: Callable[[nodes.Node], Any],
    edge_key: Callable[[dace.Memlet], tuple],
    ids: ValueIds,
    stored: dict[str, int],
    inputs_of: Container[nodes.Node] | None = None,
) -> dict[nodes.Node, int] | None:
    """An interned key per node of ``state``, equal only for nodes computing one value: it folds in the keys of the
    node's sources, wired by connector, so one set of tasklets and memlets connected differently differs."""
    keys: dict[nodes.Node, int] = {}
    for node in sdutil.dfs_topological_sort(state):
        payload = node_key(node)
        if payload is None:
            return None
        inputs = []
        if inputs_of is None or node in inputs_of:
            # A memlet-path edge has None for a connector, a View's 'views'.
            inputs = [
                (keys[e.src], e.src_conn or "", e.dst_conn or "", *edge_key(e.data))
                for e in state.in_edges(node)
                if not e.data.is_empty()
            ]
        if not inputs and isinstance(node, nodes.AccessNode) and node.data in stored:
            keys[node] = stored[node.data]  # a read of what an access node before it wrote
            continue
        keys[node] = ids.setdefault((payload, tuple(sorted(inputs))), len(ids))
        if inputs and isinstance(node, nodes.AccessNode):
            stored[node.data] = keys[node]
    return keys


def provably_ordered(low: symbolic.SymbolicType, high: symbolic.SymbolicType, facts: symbolic.Facts) -> bool:
    """Whether ``low <= high`` is provable, floor/ceil-aware."""
    low, high = symbolic.equalize_symbols_across(as_expr(low), as_expr(high))
    if symbolic.provably_le(low, high, facts):
        return True
    nlow, nhigh = ceil_to_int_floor(low), ceil_to_int_floor(high)
    if (nlow is not low or nhigh is not high) and symbolic.provably_le(nlow, nhigh, facts):
        return True
    if nlow.atoms(sympy.Max, sympy.Min) or nhigh.atoms(sympy.Max, sympy.Min):
        slow = simplify_extrema(nlow, facts)
        shigh = simplify_extrema(nhigh, facts)
        if (slow != nlow or shigh != nhigh) and symbolic.provably_le(slow, shigh, facts):
            return True
    return bool(symbolic.simplify(int_floor_to_sympy(nhigh - nlow)).is_nonnegative)


__all__ = ["GuardedFusionPlan", "plan_guarded_fusion", "commit_guarded_fusion"]

# # Guarded fusion: the same adjacent-range rewrite for loops whose bodies DIFFER.


class GuardedFusionPlan:
    """Sibling loops that fuse into one guarded loop over the union of their ranges."""

    __slots__ = ("loops", "loop_vars", "var", "lo", "hi", "bounds", "guards")

    def __init__(
        self,
        loops: list[LoopRegion],
        loop_vars: list[str],
        var: str,
        lo: symbolic.SymbolicType,
        hi: symbolic.SymbolicType,
        bounds: list[tuple[symbolic.SymbolicType, symbolic.SymbolicType]],
        guards: list[list[symbolic.SymbolicType]],
    ) -> None:
        self.loops = loops
        self.loop_vars = loop_vars
        self.var = var
        self.lo = lo
        self.hi = hi
        self.bounds = bounds
        self.guards = guards


def sequenced_chain(region: ControlFlowRegion, loops: list[LoopRegion]) -> list[LoopRegion] | None:
    """``loops`` in the order their sequencing edges run them, from the one no loop points at; ``None`` if an edge
    between two of them assigns or decides anything."""
    heads = [l for l in loops if not any(isinstance(e.src, LoopRegion) for e in region.in_edges(l))]
    if len(heads) != 1:
        return None
    chain: list[LoopRegion] = [heads[0]]
    while True:
        out = region.out_edges(chain[-1])
        if len(out) != 1:
            return chain
        link, nxt = out[0], out[0].dst
        if not isinstance(nxt, LoopRegion) or nxt in chain or len(region.in_edges(nxt)) != 1:
            return chain
        if link.data.assignments:
            return None
        if link.data.condition is not None and link.data.condition.as_string not in ("1", "True"):
            return None
        chain.append(nxt)


def unit_stride_bounds(
    loops: list[LoopRegion],
) -> list[tuple[symbolic.SymbolicType, symbolic.SymbolicType]] | None:
    """The inclusive ``(start, end)`` of every loop, or ``None`` if one is not a stride-1 loop with known bounds."""
    bounds: list[tuple[symbolic.SymbolicType, symbolic.SymbolicType]] = []
    for loop in loops:
        stride = loop_analysis.get_loop_stride(loop)
        if stride is None or symbolic.simplify(stride) != 1:
            return None
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        if start is None or end is None:
            return None
        bounds.append((symbolic.pystr_to_symbolic(start), symbolic.pystr_to_symbolic(end)))
    return bounds


def plan_guarded_fusion(region: ControlFlowRegion) -> GuardedFusionPlan | None:
    """The maximal chain of adjacent-range sibling loops in ``region``, or ``None``."""
    loops = [b for b in region.nodes() if isinstance(b, LoopRegion)]
    if len(loops) < 2:
        return None
    for b in region.nodes():
        if b not in loops and isinstance(b, SDFGState) and len(list(b.nodes())) > 0:
            return None

    chain = sequenced_chain(region, loops)
    if chain is None or len(chain) != len(loops):
        return None

    var = chain[0].loop_variable
    loop_vars = [l.loop_variable for l in chain]
    # Renaming a later sibling onto ``var`` must not capture: refuse if ``var`` already means
    # something inside that sibling.
    if any(var in l.free_symbols for l in chain[1:]):
        return None
    bounds = unit_stride_bounds(chain)
    if bounds is None:
        return None
    for prev, nxt in zip(bounds, bounds[1:]):
        if not symbolically_equal(symbolic.simplify(prev[1] + 1), nxt[0]):
            return None
    # The guards partition the union only when no sibling's range is inverted.
    facts = SymbolResolver().facts_at(region)
    if not all(provably_ordered(lo, hi + 1, facts) for lo, hi in bounds):
        return None

    v = symbolic.pystr_to_symbolic(var)
    guards = [[symbolic.simplify(v - lo), symbolic.simplify(hi - v)] for (lo, hi) in bounds]
    return GuardedFusionPlan(chain, loop_vars, var, bounds[0][0], bounds[-1][1], bounds, guards)


def commit_guarded_fusion(plan: GuardedFusionPlan, region: ControlFlowRegion) -> LoopRegion:
    """Replace ``plan``'s chain in ``region`` with one loop over the union range whose body is a ``ConditionalBlock``
    selecting the original body per iteration."""
    var = plan.var
    sdfg = region.sdfg
    # Read before any mutation: if the chain led the region, the fused loop has to inherit that,
    # and ``add_node`` is the only sanctioned way to say so.
    was_start = region.start_block is plan.loops[0]
    merged = LoopRegion(
        f"{plan.loops[0].label}_fused",
        condition_expr=f"{var} < ({symbolic.symstr(plan.hi + 1)})",
        loop_var=var,
        initialize_expr=f"{var} = {symbolic.symstr(plan.lo)}",
        update_expr=f"{var} = {var} + 1",
        sdfg=sdfg,
    )
    selector = ConditionalBlock(f"{var}_range_select", sdfg=sdfg)
    for k, loop in enumerate(plan.loops):
        if plan.loop_vars[k] != var:
            loop.replace_dict({plan.loop_vars[k]: var})
        branch = ControlFlowRegion(f"{loop.label}_range", sdfg=sdfg)
        # Snapshot before moving: ``add_node`` re-homes each block's ``parent_graph``, so the
        # edge list has to be read off the loop while it still owns them.
        start, blocks, edges = loop.start_block, list(loop.nodes()), list(loop.edges())
        for blk in blocks:
            branch.add_node(blk, is_start_block=blk is start)
        for e in edges:
            branch.add_edge(e.src, e.dst, e.data)
        last = k == len(plan.loops) - 1
        selector.add_branch(None if last else f"{var} < ({symbolic.symstr(plan.bounds[k][1] + 1)})", branch)
    merged.add_node(selector, is_start_block=True)

    in_edges = list(region.in_edges(plan.loops[0]))
    out_edges = list(region.out_edges(plan.loops[-1]))
    region.add_node(merged, is_start_block=was_start, ensure_unique_name=True)
    for e in in_edges:
        region.add_edge(e.src, merged, e.data)
    for e in out_edges:
        region.add_edge(merged, e.dst, e.data)
    for loop in plan.loops:
        region.remove_node(loop)
    return merged
