# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Loop to map transformation"""

import copy
import warnings
from collections import defaultdict
from collections.abc import Iterator

import sympy as sp
from ordered_set import OrderedSet

from dace import data as dt
from dace import dtypes, memlet, nodes, properties, subsets, symbolic
from dace import sdfg as sd
from dace.sdfg import SDFG, SDFGState, dealias
from dace.sdfg import graph as gr
from dace.sdfg import utils as sdutil
from dace.sdfg.analysis import cfg as cfg_analysis
from dace.sdfg.state import (
    AbstractControlFlowRegion,
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
)
from dace.sdfg.type_inference import infer_expr_type
from dace.transformation import helpers
from dace.transformation import transformation as xf
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.refusal import Refusal

IndexExpr = str | int | symbolic.SymbolicType


def _iterations_disjoint(
    begin: IndexExpr, end: IndexExpr, itersym: symbolic.symbol, step: IndexExpr, extents: dict[str, IndexExpr | None]
) -> bool:
    """Whether ``begin:end`` moves by at least its width per iteration. ``extents`` is that of ``_varying_extents``."""
    begin, itersym = symbolic.equalize_symbols(symbolic.pystr_to_symbolic(begin), itersym)
    width = symbolic.pystr_to_symbolic(end) - begin + 1
    for inner in [s for s in begin.free_symbols if s.name in extents]:
        if extents[inner.name] is None or not begin.diff(inner).is_number:
            return False
        width += abs(begin.diff(inner)) * extents[inner.name]
    # Each argument bounds a clamped end such as ``min(i + 4, N)``
    clamp = next((term for term in sp.Add.make_args(width) if isinstance(term, sp.Min)), None)
    widths = [width] if clamp is None else [width - clamp + arg for arg in clamp.args]
    return any((symbolic.simplify(abs(begin.diff(itersym) * step) - w) >= 0) == True for w in widths)


def _varying_extents(loop: LoopRegion) -> dict[str, IndexExpr | None]:
    """``last - first`` of each symbol that varies inside an iteration of ``loop``, or None if unknown."""
    extents: dict[str, IndexExpr | None] = dict.fromkeys(loop_varying_symbols(loop))
    for inner in loop.all_control_flow_regions():
        if isinstance(inner, LoopRegion) and inner is not loop and inner.loop_variable:
            first, last = loop_analysis.get_init_assignment(inner), loop_analysis.get_loop_end(inner)
            if None not in (first, last):
                extents[inner.loop_variable] = sp.Max(extents[inner.loop_variable] or 0, abs(last - first))
    return extents


def _check_range(
    subset: subsets.Subset,
    a: IndexExpr,
    itersym: symbolic.symbol,
    b: IndexExpr,
    step: IndexExpr,
    extents: dict[str, IndexExpr | None] | None = None,
) -> bool:
    """Whether a dimension of ``subset`` moves with ``itersym``; given ``extents``, without overlap of iterations."""
    found = False
    for rb, re, _ in subset.ndrange():
        if rb != 0:
            m = rb.match(a * itersym + b)
            if m is None:
                continue
            if (abs(m[a]) >= 1) != True:
                continue
        else:
            m = re.match(a * itersym + b)
            if m is None:
                continue
            if (abs(m[a]) >= 1) != True:
                continue
        if extents is not None and not _iterations_disjoint(rb, re, itersym, step, extents):
            continue
        found = True
        break
    return found


def _through_symbol_mapping(subset: subsets.Subset, nsdfg_node: nodes.NestedSDFG) -> subsets.Subset:
    """Copy of an inner ``subset`` in terms of the outer symbols; matches by name, so the inner
    symbol's dtype does not matter."""
    outer = copy.deepcopy(subset)
    inner_syms = {s for rng in outer.ndrange() for x in rng if symbolic.issymbolic(x) for s in x.free_symbols}
    outer.replace(
        {
            s: symbolic.pystr_to_symbolic(nsdfg_node.symbol_mapping[s.name])
            for s in inner_syms
            if s.name in nsdfg_node.symbol_mapping
        }
    )
    return outer


def _nested_writes_iter_indexed(
    nsdfg_node: nodes.NestedSDFG,
    conn: str,
    itersym: symbolic.symbol,
    a: IndexExpr,
    b: IndexExpr,
    step: IndexExpr,
    extents: dict[str, IndexExpr | None],
) -> bool:
    """Every write to ``conn`` inside ``nsdfg_node`` is ``a*i+b``-indexed; the connector memlet is
    the union over the loop, so read the inner subsets through ``symbol_mapping``."""
    found = False
    for state in nsdfg_node.sdfg.states():
        for dn in state.data_nodes():
            if dn.data != conn or state.in_degree(dn) == 0:
                continue
            for e in state.in_edges(dn):
                if e.data is None or e.data.wcr is not None:
                    return False
                if isinstance(e.src, nodes.NestedSDFG):
                    if not _nested_writes_iter_indexed(e.src, e.src_conn, itersym, a, b, step, extents):
                        return False
                    found = True
                    continue
                dst_subset = e.data.get_dst_subset(e, state)
                if dst_subset is None:
                    return False
                outer = _through_symbol_mapping(dst_subset, nsdfg_node)
                # The nested SDFG's own symbols may vary
                own = dict.fromkeys({str(s) for s in dst_subset.free_symbols} - nsdfg_node.symbol_mapping.keys())
                if not _check_range(outer, a, itersym, b, step, {**extents, **own}):
                    return False
                found = True
    return found


def _nested_reads_match_writes(
    nsdfg_node: nodes.NestedSDFG, conn: str, itersym: symbolic.symbol, a: IndexExpr, b: IndexExpr, step: IndexExpr
) -> bool:
    """Every read of ``conn`` inside ``nsdfg_node`` matches the writes' ``a*i+b`` or is
    loop-invariant; write uniqueness alone lets ``a[i] = a[i+1]`` race."""
    for state in nsdfg_node.sdfg.states():
        for dn in state.data_nodes():
            if dn.data != conn or state.out_degree(dn) == 0:
                continue
            for e in state.out_edges(dn):
                if e.data is None:
                    continue
                if isinstance(e.dst, nodes.NestedSDFG):
                    if not _nested_reads_match_writes(e.dst, e.dst_conn, itersym, a, b, step):
                        return False
                    continue
                src_subset = e.data.get_src_subset(e, state)
                if src_subset is None:
                    return False
                outer = _through_symbol_mapping(src_subset, nsdfg_node)
                if itersym not in outer.free_symbols:
                    continue
                if not _check_range(outer, a, itersym, b, step):
                    return False
    return True


def _dependent_indices(itervar: str, subset: subsets.Subset) -> set[int]:
    """Finds the indices or ranges of a subset that depend on the iteration
    variable. Returns their index in the subset's indices/ranges list.
    """
    return {
        i
        for i, rng in enumerate(subset.ndrange())
        if any(symbolic.issymbolic(t) and itervar in {str(s) for s in t.free_symbols} for t in rng)
    }


def _sanitize_by_index(indices: set[int], subset: subsets.Subset) -> subsets.Range:
    """Keeps the indices or ranges of subsets that are in `indices`."""
    return subsets.Range([t for i, t in enumerate(subset.ndrange()) if i in indices])


def _affine_coeffs(
    expr: IndexExpr, itersym: symbolic.symbol
) -> tuple[symbolic.SymbolicType, symbolic.SymbolicType] | None:
    """``(a, b)`` with ``expr == a*itersym + b``, or ``None`` if not affine. Derivative and
    value at zero, since ``expand`` + ``coeff`` hung on tiled indices; a derivative still naming
    ``itersym`` is the degree test."""
    e, itersym = symbolic.equalize_symbols(symbolic.pystr_to_symbolic(expr), itersym)
    if not e.is_polynomial(itersym):
        return None
    a = sp.diff(e, itersym)
    if itersym in a.free_symbols:  # degree >= 2 -> not affine
        return None
    return a, e.subs(itersym, 0)


def _same_injective_index(idx1: IndexExpr, idx2: IndexExpr, itersym: symbolic.symbol) -> bool:
    """True iff ``idx1`` and ``idx2`` are the same injective affine ``a*i+b`` (``a != 0``) of ``itersym``."""
    e1, e2 = symbolic.equalize_symbols(symbolic.pystr_to_symbolic(idx1), symbolic.pystr_to_symbolic(idx2))
    coeffs = _affine_coeffs(e1, itersym)
    return coeffs is not None and coeffs[0] != 0 and sp.simplify(e1 - e2) == 0


def _dim_provably_disjoint(
    idx1: IndexExpr, idx2: IndexExpr, itersym: symbolic.symbol, step: IndexExpr = 1, start: IndexExpr = 0
) -> bool:
    """True iff ``idx1`` at any iteration can never equal ``idx2`` at any iteration. Over the
    counter ``t`` (``i == start + step*t``), ``A1*t1 + B1 == A2*t2 + B2`` is solvable iff
    ``gcd(A1, A2)`` divides ``B2 - B1``; ranging ``t`` over all integers is conservative."""
    f1 = _affine_coeffs(idx1, itersym)
    f2 = _affine_coeffs(idx2, itersym)
    if f1 is None or f2 is None:
        return False
    a1, b1 = f1
    a2, b2 = f2
    if not (a1.is_Integer and a2.is_Integer):
        return False
    step_s = symbolic.pystr_to_symbolic(step)
    start_s = symbolic.pystr_to_symbolic(start)
    # ``expand``, not ``simplify``: the latter looked like a hang on tiled write sets.
    A1 = a1 * step_s
    A2 = a2 * step_s
    B1 = a1 * start_s + b1
    B2 = a2 * start_s + b2
    diff = sp.expand(B2 - B1)
    # A symbolic step or start leaves ``A_k`` symbolic, and the gcd criterion undecidable.
    if not (A1.is_Integer and A2.is_Integer):
        return False
    g = sp.igcd(int(A1), int(A2))
    if g == 0:
        return diff.is_number and diff != 0
    if not diff.is_number:
        return False
    if not diff.is_Integer:
        return True
    return sp.Integer(diff) % g != 0


def loop_varying_symbols(loop: LoopRegion) -> OrderedSet[str]:
    """Symbols that can change while ``loop`` runs: nested iterators and interstate assignments.
    Every other symbol holds one value, which the tests below rely on."""
    varying: OrderedSet[str] = OrderedSet()
    for cfr in loop.all_control_flow_regions(recursive=True):
        if isinstance(cfr, LoopRegion) and cfr is not loop and cfr.loop_variable:
            varying.add(cfr.loop_variable)
    for state in loop.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapEntry):
                varying.update(node.map.params)
    for e in loop.all_interstate_edges():
        varying.update(e.data.assignments.keys())
    return varying


def _read_write_dims_ordered(
    read: subsets.Subset,
    write: subsets.Subset,
    itersym: symbolic.symbol,
    step: IndexExpr,
    start: IndexExpr,
    varying: OrderedSet[str],
) -> bool:
    """Some point dimension keeps read and write apart: disjoint for every pair of iterations
    (keeping the constant dimensions propagate+intersect drops), or indexed alike so any overlap
    stays within one iteration."""
    rnd = list(read.ndrange())
    wnd = list(write.ndrange())
    if len(rnd) != len(wnd) or len(rnd) == 0:
        return False
    for (rb, re_, _), (wb, we_, _) in zip(rnd, wnd):
        if rb != re_ or wb != we_:  # non-point dimension: cannot decide here
            continue
        if _same_injective_index(rb, wb, itersym):
            return True
        # SOUNDNESS: a body-varying symbol looks constant per dimension yet aliases as it sweeps.
        rw_syms = {s.name for s in symbolic.pystr_to_symbolic(rb).free_symbols}
        rw_syms |= {s.name for s in symbolic.pystr_to_symbolic(wb).free_symbols}
        if not rw_syms & varying and _dim_provably_disjoint(rb, wb, itersym, step, start):
            return True
    return False


def _collision_forces_same_iteration(
    sub1: subsets.Subset, sub2: subsets.Subset, itersym: symbolic.symbol, varying: OrderedSet[str]
) -> bool:
    """Prove two point subsets of one container collide only when their iterations coincide:
    with ``itersym`` replaced by ``p`` and ``q``, rationals ``lam_d`` with
    ``sum_d lam_d * (sub1[d]|p - sub2[d]|q) == p - q`` certify it for every parameter value.
    Catches transposes (``cov[i,j]`` vs ``cov[j,i]``)."""
    nd1 = list(sub1.ndrange())
    nd2 = list(sub2.ndrange())
    if len(nd1) != len(nd2) or len(nd1) == 0:
        return False
    p, q = sp.Dummy("p"), sp.Dummy("q")
    eqs = []
    params: OrderedSet[sp.Symbol] = OrderedSet()
    for (b1, e1, _), (b2, e2, _) in zip(nd1, nd2):
        if b1 != e1 or b2 != e2:  # only point subsets participate in the collision system
            return False
        x1 = symbolic.pystr_to_symbolic(b1)
        x2 = symbolic.pystr_to_symbolic(b2)
        # SOUNDNESS: a body-varying symbol would certify ``p == q`` for aliasing accesses.
        if any(str(s) in varying for s in x1.free_symbols) or any(str(s) in varying for s in x2.free_symbols):
            return False
        eqs.append(sp.expand(x1.subs(itersym, p) - x2.subs(itersym, q)))
        params |= {s for s in (set(x1.free_symbols) | set(x2.free_symbols)) if str(s) != str(itersym)}
    monomials = [p, q] + list(params)
    # Affine only: on ``A[i*i]`` a linear certificate lies.
    for eq in eqs:
        try:
            if sp.Poly(eq, *monomials).total_degree() > 1:
                return False
        except sp.PolynomialError:
            return False
    lambdas = list(sp.symbols(f"_l2m_lam0:{len(eqs)}"))
    diff = sp.expand(sum(l * e for l, e in zip(lambdas, eqs)) - (p - q))
    lin_eqs = [diff.coeff(mono) for mono in monomials]
    const = diff
    for mono in monomials:
        const = const.subs(mono, 0)
    lin_eqs.append(const)
    return len(sp.linsolve(lin_eqs, lambdas)) > 0


def _writes_may_overlap(
    m1: memlet.Memlet,
    m2: memlet.Memlet,
    itersym: symbolic.symbol,
    step: IndexExpr,
    start: IndexExpr,
    varying: OrderedSet[str],
) -> bool:
    """Whether two writes to one container may hit the same element from different iterations."""
    nd1 = list(m1.subset.ndrange())
    nd2 = list(m2.subset.ndrange())
    if len(nd1) != len(nd2):
        return True
    for (b1, e1, _), (b2, e2, _) in zip(nd1, nd2):
        if b1 != e1 or b2 != e2:  # non-point range dimension: cannot decide here
            continue
        # A collision then forces the two iterations equal, so order inside one holds.
        if _same_injective_index(b1, b2, itersym):
            return False
        if _dim_provably_disjoint(b1, b2, itersym, step, start):
            return False
    # A transpose puts the iter var in different dimensions, so try the whole subset.
    if _collision_forces_same_iteration(m1.subset, m2.subset, itersym, varying):
        return False
    return True


def _own_reads(block) -> set[str]:
    """The symbols ``block`` reads itself: a state's dataflow, a conditional's branch conditions, a loop's init,
    condition and update. A region's ``free_symbols`` also hold what its nested blocks read, possibly after a nested
    assignment; a recursive walk visits those blocks on their own."""
    if isinstance(block, SDFGState):
        return {str(s) for s in block.free_symbols}
    if isinstance(block, ConditionalBlock):
        return {
            str(s) for condition, _ in block.branches if condition is not None for s in condition.get_free_symbols()
        }
    if isinstance(block, LoopRegion):
        codes = (block.init_statement, block.loop_condition, block.update_statement)
        return {str(s) for code in codes if code is not None for s in code.get_free_symbols()} - {block.loop_variable}
    return set()


def _blocks_then_exits(loop: LoopRegion) -> Iterator[tuple[ControlFlowBlock, bool]]:
    """``(block, False)`` for each block of ``loop`` in execution order, and ``(block, True)`` once everything nested in
    it has run: a region's out-edges are taken after its body, so a value its branches assign reaches them."""
    order = list(cfg_analysis.blockorder_topological_sort(loop, recursive=True, ignore_nonstate_blocks=False))
    position = {block: i for i, block in enumerate(order)}
    exits_at: dict[int, list[ControlFlowBlock]] = defaultdict(list)
    for i, block in enumerate(order):
        nested = block.all_control_flow_blocks() if isinstance(block, AbstractControlFlowRegion) else ()
        exits_at[max((position[b] for b in nested if b in position), default=i)].append(block)
    for i, block in enumerate(order):
        yield block, False
        # Innermost first: a region closes after the regions nested in it
        for closing in reversed(exits_at[i]):
            yield closing, True


def symbols_assigned_before_use(loop: LoopRegion, itervar: str) -> set[str] | None:
    """The symbols ``loop``'s body assigns, plus ``itervar``; ``None`` if an iteration reads one before assigning it."""
    symbols_that_may_be_used: set[str] = {itervar}
    used_before_assignment: set[str] = set()
    # Blocks are visited in order, so a symbol not yet assigned in this iteration comes from the previous one.
    for block, leaving in _blocks_then_exits(loop):
        if not leaving:
            # ``read_symbols()`` sees only interstate-edge reads; a read in the block's dataflow (``b[im]``) counts too.
            used_before_assignment |= _own_reads(block) - symbols_that_may_be_used
            continue
        for e in block.parent_graph.out_edges(block):
            used_before_assignment |= e.data.read_symbols() - symbols_that_may_be_used
            assigned_symbols = set()
            for k, v in e.data.assignments.items():
                try:
                    fsyms = symbolic.pystr_to_symbolic(v).free_symbols
                except AttributeError:
                    fsyms = set()
                if k not in fsyms:
                    assigned_symbols.add(k)
            if assigned_symbols & used_before_assignment:
                return None
            symbols_that_may_be_used |= e.data.assignments.keys()
    return symbols_that_may_be_used


@properties.make_properties
class LoopToMap(xf.MultiStateTransformation):
    """
    Convert a control flow loop into a dataflow map. Currently only supports the simple case where there is no overlap
    between inputs and outputs in the body of the loop, and where the loop body only consists of a single state.
    """

    loop = xf.PatternNode(LoopRegion)

    @classmethod
    def expressions(cls):
        return [sdutil.node_path_graph(cls.loop)]

    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):

        # If loop information cannot be determined, fail.
        start = loop_analysis.get_init_assignment(self.loop)
        end = loop_analysis.get_loop_end(self.loop)
        step = loop_analysis.get_loop_stride(self.loop)
        itervar = self.loop.loop_variable
        if start is None or end is None or step is None or itervar is None:
            return Refusal("The start, end, step or variable of the loop could not be determined", self.loop)

        sset = {}
        sset.update(sdfg.symbols)
        sset.update(sdfg.arrays)
        t = dtypes.result_type_of(infer_expr_type(start, sset), infer_expr_type(step, sset), infer_expr_type(end, sset))
        if not t in dtypes.INTEGER_TYPES:
            return Refusal("The loop variable is not an integer", itervar, t)

        # Loops containing break, continue, or returns may not be turned into a map.
        for blk in self.loop.all_control_flow_blocks():
            if isinstance(blk, (BreakBlock, ContinueBlock, ReturnBlock)):
                return Refusal("The loop contains a break, continue or return", blk)

        # We cannot handle symbols read from data containers unless they are scalar.
        for expr in (start, end, step):
            if symbolic.contains_sympy_functions(expr):
                return Refusal("The start, end or step of the loop reads a data container or calls a function", expr)

        # A range symbol the body assigns moves into the NSDFG while the range does not.
        range_syms: OrderedSet[str] = OrderedSet()
        for expr in (start, end, step):
            try:
                range_syms |= {str(s) for s in expr.free_symbols}
            except AttributeError:
                pass
        body_assigned_syms: OrderedSet[str] = OrderedSet()
        for e in self.loop.all_interstate_edges():
            body_assigned_syms.update(e.data.assignments.keys())
        if range_syms & body_assigned_syms:
            return Refusal("The loop body assigns a symbol that the range of the loop uses", self.loop)

        loop_states = set(self.loop.states())
        all_loop_blocks = set(self.loop.all_control_flow_blocks())

        # Cannot have StructView in loop body
        for loop_state in loop_states:
            if [n for n in loop_state.data_nodes() if isinstance(n.desc(sdfg), dt.StructureView)]:
                return Refusal("The loop body uses a view of a structure", loop_state)

        # At most one iteration cannot carry a dependence; a clamped bound only confuses.
        if loop_analysis.loop_provably_at_most_one_iteration(self.loop):
            return True

        symbols_that_may_be_used: OrderedSet[str] = OrderedSet([itervar])
        used_before_assignment: OrderedSet[str] = OrderedSet()
        if any(
            e.data.assignments
            for block in self.loop.all_control_flow_blocks()
            for e in block.parent_graph.out_edges(block)
        ):
            in_order_loop_blocks = list(
                cfg_analysis.blockorder_topological_sort(self.loop, recursive=True, ignore_nonstate_blocks=False)
            )
            for block in in_order_loop_blocks:
                # The sort emits a ConditionalBlock before the branches its out-edges follow.
                if isinstance(block, ConditionalBlock) and any(c is None for c, _ in block.branches):
                    per_branch = []
                    for _cond, body in block.branches:
                        assigned_in_branch = OrderedSet()
                        for inner in body.all_control_flow_blocks():
                            for ie in inner.parent_graph.out_edges(inner):
                                assigned_in_branch |= OrderedSet(ie.data.assignments.keys())
                        per_branch.append(assigned_in_branch)
                    if per_branch:
                        # OrderedSet, so intersect through its own API -- ``set.intersection``
                        # is an unbound descriptor and raises on anything but a ``set``.
                        symbols_that_may_be_used |= per_branch[0].intersection(*per_branch[1:])

                # ``read_symbols()`` misses the block's own dataflow reads, which come first.
                block_reads = OrderedSet(_own_reads(block))
                used_before_assignment |= block_reads - symbols_that_may_be_used
                for e in block.parent_graph.out_edges(block):
                    read_symbols = e.data.read_symbols()
                    read_symbols -= symbols_that_may_be_used
                    used_before_assignment |= read_symbols
                    assigned_symbols = OrderedSet()
                    for k, v in e.data.assignments.items():
                        try:
                            fsyms = {str(s) for s in symbolic.pystr_to_symbolic(v).free_symbols}
                        except AttributeError:
                            fsyms = set()
                        if k in fsyms and k not in symbols_that_may_be_used:
                            # ``k = f(k)`` not assigned earlier reads the previous iteration.
                            return Refusal(
                                "A symbol is computed from the value that it has in the previous iteration", k, v
                            )
                        if k not in fsyms:
                            assigned_symbols.add(k)
                    if assigned_symbols & used_before_assignment:
                        return Refusal(
                            "The loop body reads a symbol before an edge assigns it, so it sees the previous iteration",
                            e,
                        )

                    symbols_that_may_be_used |= e.data.assignments.keys()
        assigned_before_use = symbols_assigned_before_use(self.loop, itervar)
        if assigned_before_use is None:
            return Refusal(
                "The loop body reads a symbol before assigning it, so the read sees the previous iteration", self.loop
            )
        symbols_that_may_be_used |= assigned_before_use

        # Get access nodes from other states to isolate local loop variables
        other_access_nodes: set[str] = set()
        for state in sdfg.states():
            if state in loop_states:
                continue
            other_access_nodes |= {n.data for n in state.data_nodes() if sdfg.arrays[n.data].transient}
        # Add non-transient nodes from loop state
        for state in loop_states:
            other_access_nodes |= {n.data for n in state.data_nodes() if not sdfg.arrays[n.data].transient}

        # Lazy: it walks every state and edge, and the cheap refusals above take 41k of 44k.
        _, write_set = self.loop.read_and_write_sets()

        write_memlets: dict[str, list[memlet.Memlet]] = defaultdict(list)

        itersym = symbolic.pystr_to_symbolic(itervar)
        a = sp.Wild("a", exclude=[itersym])
        b = sp.Wild("b", exclude=[itersym])

        extents = _varying_extents(self.loop)
        for state in loop_states:
            for dn in state.data_nodes():
                if dn.data not in other_access_nodes:
                    continue
                # Take all writes that are not conflicted into consideration
                if dn.data in write_set:
                    for e in state.in_edges(dn):
                        # An empty memlet is an ordering edge; it has no subset to test.
                        if e.data is None or e.data.is_empty():
                            continue
                        if e.data.dynamic and e.data.wcr is None:
                            dst_subset = e.data.get_dst_subset(e, state)
                            if not (dst_subset and _check_range(dst_subset, a, itersym, b, step, extents)):
                                return Refusal(
                                    "Several iterations may write the same elements through a dynamic memlet",
                                    dn.data,
                                    e.data,
                                )

                        # Unique per iteration: ``a*i+b`` with ``|a| >= 1`` and ``i`` used.
                        if e.data.wcr is None:
                            dst_subset = e.data.get_dst_subset(e, state)
                            ok = bool(dst_subset) and _check_range(dst_subset, a, itersym, b, step, extents)
                            # The connector memlet hides the inner per-iteration write.
                            if not ok and isinstance(e.src, nodes.NestedSDFG):
                                ok = _nested_writes_iter_indexed(e.src, e.src_conn, itersym, a, b, step, extents)
                                if ok and not _nested_reads_match_writes(e.src, e.src_conn, itersym, a, b, step):
                                    ok = False
                            if not ok and not permissive:
                                return Refusal(
                                    "Several iterations may write the same elements of a container", dn.data, e.data
                                )

                        write_memlets[dn.data].append(e.data)

        for state in loop_states:
            for dn in state.data_nodes():
                data = dn.data
                if data not in write_memlets:
                    continue
                for e in state.out_edges(dn):
                    if e.data is None:
                        continue
                    src_subset = e.data.get_src_subset(e, state)
                    if src_subset is None:
                        continue
                    if itersym not in src_subset.free_symbols:
                        continue
                    if not _check_range(src_subset, a, itersym, b, step) and not permissive:
                        return Refusal(
                            "A read of a written container does not advance by at least one element per iteration",
                            data,
                            src_subset,
                        )

        varying = loop_varying_symbols(self.loop)

        # Two injective writes still collide across iterations (``A[5*i]``, ``A[3*i]`` at 15).
        for data, mmlts in write_memlets.items():
            distinct: dict[str, memlet.Memlet] = {}
            for m in mmlts:
                if m.wcr is None:
                    distinct.setdefault(str(m.subset), m)
            reps = list(distinct.values())
            for x in range(len(reps)):
                for y in range(x + 1, len(reps)):
                    if _writes_may_overlap(reps[x], reps[y], itersym, step, start, varying) and not permissive:
                        return Refusal(
                            "Two writes to a container may reach the same element in different iterations",
                            data,
                            reps[x],
                            reps[y],
                        )

        # After looping over relevant writes, consider reads that may overlap
        for state in loop_states:
            for dn in state.data_nodes():
                if dn.data not in other_access_nodes:
                    continue
                data = dn.data
                if data in write_memlets:
                    for e in state.out_edges(dn):
                        if e.data is None or e.data.is_empty():
                            continue

                        src_subset = e.data.get_src_subset(e, state)
                        result = self.test_read_memlet(
                            sdfg,
                            state,
                            e,
                            itersym,
                            itervar,
                            start,
                            end,
                            step,
                            write_memlets,
                            e.data,
                            src_subset,
                            varying,
                        )
                        if not result:
                            return result

        # Consider reads in inter-state edges (could be in assignments or in condition)
        isread_set: set[memlet.Memlet] = set()
        for e in self.loop.all_interstate_edges():
            isread_set |= set(e.data.get_read_memlets(sdfg.arrays))
        for mmlt in isread_set:
            if mmlt.data in write_memlets:
                result = self.test_read_memlet(
                    sdfg, None, None, itersym, itervar, start, end, step, write_memlets, mmlt, mmlt.subset, varying
                )
                if not result:
                    return result

        # No later edge or block may read these symbols before reassigning them.
        in_order_blocks = list(
            cfg_analysis.blockorder_topological_sort(sdfg, recursive=True, ignore_nonstate_blocks=False)
        )
        # First check the outgoing edges of the loop itself.
        reassigned_symbols: set[str] = None
        for oe in graph.out_edges(self.loop):
            if symbols_that_may_be_used & oe.data.read_symbols():
                return Refusal("An edge out of the loop reads the loop variable or a symbol that the loop assigns", oe)
            # Check for symbols that are set by all outgoing edges
            # TODO: Handle case of subset of out_edges
            if reassigned_symbols is None:
                reassigned_symbols = set(oe.data.assignments.keys())
            else:
                reassigned_symbols &= oe.data.assignments.keys()
        # Remove reassigned symbols
        if reassigned_symbols is not None:
            symbols_that_may_be_used -= reassigned_symbols
        loop_idx = in_order_blocks.index(self.loop)
        for block in in_order_blocks[loop_idx + 1 :]:
            if block in all_loop_blocks:
                continue
            # Don't continue in this direction, as all loop symbols have been reassigned
            if not symbols_that_may_be_used:
                break

            # Check state contents
            if symbols_that_may_be_used & block.free_symbols:
                return Refusal(
                    "A block after the loop reads the loop variable or a symbol that the loop assigns", block
                )

            # Check inter-state edges
            reassigned_symbols = None
            for e in block.parent_graph.out_edges(block):
                if symbols_that_may_be_used & e.data.read_symbols():
                    return Refusal(
                        "An edge after the loop reads the loop variable or a symbol that the loop assigns", e
                    )

                # Check for symbols that are set by all outgoing edges
                # TODO: Handle case of subset of out_edges
                if reassigned_symbols is None:
                    reassigned_symbols = set(e.data.assignments.keys())
                else:
                    reassigned_symbols &= e.data.assignments.keys()

            # Remove reassigned symbols
            if reassigned_symbols is not None:
                symbols_that_may_be_used -= reassigned_symbols

        return True

    def test_read_memlet(
        self,
        sdfg: SDFG,
        state: SDFGState,
        edge: gr.MultiConnectorEdge[memlet.Memlet],
        itersym: symbolic.SymbolicType,
        itervar: str,
        start: symbolic.SymbolicType,
        end: symbolic.SymbolicType,
        step: symbolic.SymbolicType,
        write_memlets: dict[str, list[memlet.Memlet]],
        mmlt: memlet.Memlet,
        src_subset: subsets.Range,
        varying: set[str],
    ) -> bool | Refusal:
        from dace.sdfg.propagation import align_memlet, propagate_subset

        a = sp.Wild("a", exclude=[itersym])
        b = sp.Wild("b", exclude=[itersym])
        data = mmlt.data

        if mmlt.dynamic and mmlt.src_subset.num_elements() != 1:
            # If pointers are involved, give up
            return Refusal("A dynamic memlet may read several elements of a container that the loop writes", mmlt)
        if not _check_range(src_subset, a, itersym, b, step):
            # A loop-invariant read conflicts only if it overlaps a write; defer to below.
            if itersym in src_subset.free_symbols:
                return Refusal(
                    "A read of a written container does not advance by at least one element per iteration",
                    data,
                    src_subset,
                )

        # Always use the source data container for the memlet test
        if state is not None and edge is not None:
            mmlt = align_memlet(state, edge, dst=False)
            data = mmlt.data

        pread = propagate_subset([mmlt], sdfg.arrays[data], [itervar], subsets.Range([(start, end, step)]))
        for candidate in write_memlets[data]:
            # Simple case: read and write are in the same subset
            read = src_subset
            # A one-sided copy memlet (``a[0:N] -> a``) carries its subset in ``.subset``.
            write = candidate.dst_subset if candidate.dst_subset is not None else candidate.subset
            if read == write:
                continue
            # Step-aware; the fallback below drops constant dims and the stride.
            if _read_write_dims_ordered(read, write, itersym, step, start, varying):
                continue
            # A transpose settles no single dimension, yet the dependence is distance-0.
            if _collision_forces_same_iteration(read, write, itersym, varying):
                continue
            ridx = _dependent_indices(itervar, read)
            widx = _dependent_indices(itervar, write)
            indices = set(ridx) | set(widx)
            if not indices:
                indices = set(range(len(read)))
            read = _sanitize_by_index(indices, read)
            write = _sanitize_by_index(indices, write)
            if read == write:
                continue
            # Propagated read does not overlap with propagated write
            pwrite = propagate_subset(
                [candidate], sdfg.arrays[data], [itervar], subsets.Range([(start, end, step)]), use_dst=True
            )
            t_pread = _sanitize_by_index(indices, pread.src_subset if pread.src_subset is not None else pread.subset)
            pwrite = _sanitize_by_index(indices, pwrite.dst_subset if pwrite.dst_subset is not None else pwrite.subset)
            if subsets.intersects(t_pread, pwrite) is False:
                continue
            return Refusal("An iteration may read an element that another iteration writes", mmlt, candidate)

        return True

    def _is_array_thread_local(self, name: str, itervar: str, sdfg: SDFG, states: list[SDFGState]) -> bool:
        """
        This helper method checks whether an array used exclusively in the body of a detected for-loop is thread-local,
        i.e., its whole range is may be used in every loop iteration, or is can be shared by multiple iterations.

        For simplicity, it is assumed that the for-loop can be safely transformed to a Map. The method applies only to
        bodies that become a NestedSDFG.

        :param name: The name of array.
        :param itervar: The for-loop iteration variable.
        :param sdfg: The SDFG containing the states that comprise the body of the for-loop.
        :param states: A list of states that comprise the body of the for-loop.
        :return: True if the array is thread-local, otherwise False.
        """

        desc = sdfg.arrays[name]
        if not isinstance(desc, dt.Array):
            # Scalars are always thread-local.
            return True
        if itervar in (str(s) for s in desc.free_symbols):
            # If the shape or strides of the array depend on the iteration variable, then the array is thread-local.
            return True
        for state in states:
            for node in state.data_nodes():
                if node.data != name:
                    continue
                # itersym in the subset means not thread-local (assumes a valid Map).
                for e in state.out_edges(node):
                    src_subset = e.data.get_src_subset(e, state)
                    if src_subset and itervar in src_subset.free_symbols:
                        return False
                for e in state.in_edges(node):
                    dst_subset = e.data.get_dst_subset(e, state)
                    if dst_subset and itervar in dst_subset.free_symbols:
                        return False
        return True

    def apply(self, graph: ControlFlowRegion, sdfg: sd.SDFG):
        from dace.sdfg.propagation import _positive_step_range, align_memlet

        # Obtain loop information
        itervar = self.loop.loop_variable
        start = loop_analysis.get_init_assignment(self.loop)
        end = loop_analysis.get_loop_end(self.loop)
        step = loop_analysis.get_loop_stride(self.loop)

        nsdfg = None

        # Nest loop-body states
        states = set(self.loop.states())
        # Find read/write sets
        read_set, write_set = set(), set()
        for state in self.loop.states():
            rset, wset = state.read_and_write_sets()
            read_set |= rset
            write_set |= wset
            # Add to write set also scalars between tasklets
            for src_node in state.nodes():
                if not isinstance(src_node, nodes.Tasklet):
                    continue
                for dst_node in state.nodes():
                    if src_node is dst_node:
                        continue
                    if not isinstance(dst_node, nodes.Tasklet):
                        continue
                    for e in state.edges_between(src_node, dst_node):
                        if e.data.data and e.data.data in sdfg.arrays:
                            write_set.add(e.data.data)

        # Headers at EVERY depth: stopping at a branch loses the containers it reads.
        for block in self.loop.all_control_flow_blocks():
            if isinstance(block, (LoopRegion, ConditionalBlock)):
                free_syms = {s for c in block.get_meta_codeblocks() for s in c.get_free_symbols()}
                read_set |= {s for s in free_syms if s in sdfg.arrays}

        # Add data from edges
        for edge in self.loop.all_interstate_edges():
            for s in edge.data.free_symbols:
                if s in sdfg.arrays:
                    read_set.add(s)

        # Build mapping of view data to their root data
        view_to_data = {}
        for state in states:
            for node in state.data_nodes():
                if isinstance(sdfg.arrays[node.data], dt.View):
                    root_node = sdutil.get_last_view_node(state, node)
                    assert root_node is not None
                    if node.data in view_to_data:
                        assert view_to_data[node.data] == root_node.data

                    view_to_data[node.data] = root_node.data

        # Find NestedSDFG's / Loop's unique data
        rw_set = read_set | write_set
        # A constant array is declared in every nested SDFG it inherits ``constants_prop`` into: copied
        # in, never a connector, never moved out of the parent (other blocks may still read it).
        constant_set = {name for name in rw_set if name in sdfg.constants_prop}
        unique_set = set()
        for name in rw_set - constant_set:
            if not sdfg.arrays[name].transient:
                continue
            found = False
            for state in sdfg.states():
                if state in states:
                    continue
                for node in state.nodes():
                    if isinstance(node, nodes.AccessNode) and node.data == name:
                        found = True
                        break

            iatl_name = name
            if name in view_to_data:
                iatl_name = view_to_data[name]

            if not found and self._is_array_thread_local(iatl_name, itervar, sdfg, states):
                unique_set.add(name)

        # Find NestedSDFG's connectors
        read_set = {n for n in read_set if n not in unique_set or not sdfg.arrays[n].transient}
        write_set = {n for n in write_set if n not in unique_set or not sdfg.arrays[n].transient}

        # Do not route views through the NestedSDFG
        view_set = set(view_to_data.keys())
        read_set -= view_set | constant_set
        write_set -= view_set | constant_set

        # Create NestedSDFG and add the loop contents to it. Gather symbols defined in it.
        fsymbols = set(sdfg.free_symbols)
        body = graph.add_state_before(self.loop, "single_state_body")
        nsdfg = SDFG("loop_body", constants=sdfg.constants_prop, parent=body)
        nsdfg.add_node(self.loop.start_block, is_start_block=True)
        nsymbols = dict()
        for block in self.loop.nodes():
            if block is self.loop.start_block:
                continue
            nsdfg.add_node(block)
        for e in self.loop.edges():
            nsdfg.add_edge(e.src, e.dst, e.data)
        # Every symbol the body assigns, also inside its branches, keeps the type the parent declares; inferring it
        # from the assigned expression widens ``j = 1 if c else start`` from ``int`` to ``int64_t``.
        for e in self.loop.all_interstate_edges():
            nsymbols.update({s: sdfg.symbols[s] for s in e.data.assignments.keys() if s in sdfg.symbols})

        # Add NestedSDFG arrays
        for name in read_set | write_set:
            if "." in name:
                root_data_name = name.split(".")[0]
                name = root_data_name
            nsdfg.arrays[name] = copy.deepcopy(sdfg.arrays[name])
            nsdfg.arrays[name].transient = False
        for name in unique_set | view_set | constant_set:
            if "." in name:
                root_data_name = name.split(".")[0]
                name = root_data_name
            nsdfg.arrays[name] = copy.deepcopy(sdfg.arrays[name])

        # Add NestedSDFG node
        read_set, write_set = dict.fromkeys(sorted(read_set)), dict.fromkeys(sorted(write_set))
        cnode = body.add_nested_sdfg(nsdfg, read_set, write_set)
        if sdfg.parent:
            # Only what the loop body uses: a mapped symbol it never reads is an unused mapping
            used = nsdfg.free_symbols
            for s in sdfg.parent_nsdfg_node.symbol_mapping.keys():
                if s in used and s not in cnode.symbol_mapping:
                    cnode.symbol_mapping[s] = symbolic.pystr_to_symbolic(s)
                    # Other passes map symbols without declaring them; type it off the symbol.
                    nsdfg.symbols[s] = sdfg.symbols.get(s, symbolic.symbol(s).dtype)
        for name in read_set:
            r = body.add_read(name)
            body.add_edge(r, None, cnode, name, memlet.Memlet.from_array(name, sdfg.arrays[name]))
        for name in write_set:
            w = body.add_write(name)
            body.add_edge(cnode, name, w, None, memlet.Memlet.from_array(name, sdfg.arrays[name]))

        # Fix SDFG symbols
        for sym in sdfg.free_symbols - fsymbols:
            if sym in sdfg.symbols:
                sdfg.remove_symbol(sym)
        for sym, dtype in nsymbols.items():
            nsdfg.symbols[sym] = dtype

        # Mapping a symbol the nested SDFG assigns itself desyncs a later pruning pass.
        internally_defined = set()
        for e in nsdfg.all_interstate_edges():
            internally_defined.update(e.data.assignments.keys())

        # deepcopy carries shape/stride symbols but not their mapping entries.
        for desc in nsdfg.arrays.values():
            for sym in desc.free_symbols:
                sym_name = str(sym)
                if sym_name in internally_defined:
                    continue
                if sym_name in sdfg.symbols:
                    if sym_name not in nsdfg.symbols:
                        nsdfg.symbols[sym_name] = sdfg.symbols[sym_name]
                    if sym_name not in cnode.symbol_mapping:
                        cnode.symbol_mapping[sym_name] = symbolic.pystr_to_symbolic(sym_name)

        # Propagate symbols, where types cannot be inferred
        alltypes = copy.deepcopy(nsdfg.symbols)
        alltypes.update({k: v.dtype for k, v in nsdfg.arrays.items()})
        for e in self.loop.all_interstate_edges():
            for k, v in e.data.assignments.items():
                # Skip if the symbol is already in the SDFG
                if k in nsdfg.symbols:
                    continue

                # Should not happen: Cannot infer type and parent SDFG also does not have an explicit type
                vtype = infer_expr_type(v, alltypes)
                if k not in sdfg.symbols:
                    if vtype is None:
                        warnings.warn(f"Symbol {k} not found in parent SDFG symbols.")
                    continue

                # If the inferred type and the symbol type are the same, skip
                ktype: dtypes.typeclass = sdfg.symbols[k]
                if ktype == vtype:
                    continue

                # Only add explicit type, if it cannot be inferred
                if vtype is None:
                    nsdfg.symbols[k] = ktype

        # The registrations above can free a symbol after the mapping was fixed; validation
        # rejects one that is missing, so self-map the leftovers.
        nconnectors = cnode.in_connectors.keys() | cnode.out_connectors.keys()
        for sym in sorted(nsdfg.free_symbols):
            if sym in nconnectors or sym in cnode.symbol_mapping:
                continue
            cnode.symbol_mapping[sym] = symbolic.pystr_to_symbolic(sym)
            if sym not in nsdfg.symbols and sym in sdfg.symbols:
                nsdfg.symbols[sym] = sdfg.symbols[sym]

        # Maps are ascending
        start, end, step = _positive_step_range(start, end, step)

        source_nodes = body.source_nodes()
        sink_nodes = body.sink_nodes()

        # Check intermediate nodes
        intermediate_nodes: list[nodes.AccessNode] = []
        for node in body.nodes():
            if isinstance(node, nodes.AccessNode) and body.in_degree(node) > 0 and node not in sink_nodes:
                # Scalars written without WCR must be thread-local
                if isinstance(node.desc(sdfg), dt.Scalar) and any(e.data.wcr is None for e in body.in_edges(node)):
                    continue
                # Arrays written with subsets that do not depend on the loop variable must be thread-local
                map_dependency = False
                for e in body.in_edges(node):
                    subset = e.data.get_dst_subset(e, body)
                    if any(str(s) == itervar for s in subset.free_symbols):
                        map_dependency = True
                        break
                if not map_dependency:
                    continue
                intermediate_nodes.append(node)

        map_node = nodes.Map(body.label + "_map", [itervar], [(start, end, step)])
        entry = nodes.MapEntry(map_node)
        exit = nodes.MapExit(map_node)
        body.add_node(entry)
        body.add_node(exit)

        # If the map uses symbols from data containers, instantiate reads
        containers_to_read = entry.free_symbols & sdfg.arrays.keys()
        # Filter out views
        containers_to_read = {c for c in containers_to_read if not isinstance(sdfg.arrays[c], dt.View)}
        for rd in containers_to_read:
            # Guaranteed scalar: can_be_applied rejects sympy functions in the loop expressions.
            access_node = body.add_read(rd)
            body.add_memlet_path(access_node, entry, dst_conn=rd, memlet=memlet.Memlet(rd))

        # Add views as symbols
        views_to_read = (entry.free_symbols & sdfg.arrays.keys()) - containers_to_read
        view_assignments = {}
        for rd in views_to_read:
            rd_name = f"{rd}_map"
            view_assignments[rd_name] = rd

            rd_sym = symbolic.pystr_to_symbolic(rd)
            rd_name_sym = symbolic.pystr_to_symbolic(rd_name)

            for i in range(len(map_node.range)):
                lb, up, st = map_node.range[i]
                lb = lb.replace(rd_sym, rd_name_sym)
                up = up.replace(rd_sym, rd_name_sym)
                st = st.replace(rd_sym, rd_name_sym)
                map_node.range[i] = (lb, up, st)

        if view_assignments:
            graph.add_state_before(body, "map_views", assignments=view_assignments)

        # Direct edges among source and sink access nodes must pass through a tasklet; gather
        # them in a list, since ``MultiConnectorEdge`` hashes by id().
        direct_edges: list[gr.MultiConnectorEdge[memlet.Memlet]] = []
        for n1 in source_nodes:
            if not isinstance(n1, nodes.AccessNode):
                continue
            for n2 in sink_nodes:
                if not isinstance(n2, nodes.AccessNode):
                    continue
                for e in body.edges_between(n1, n2):
                    e.data.try_initialize(sdfg, body, e)
                    direct_edges.append(e)
                    body.remove_edge(e)

        # Reroute all memlets through the entry and exit nodes
        for n in source_nodes:
            if isinstance(n, nodes.AccessNode):
                for e in body.out_edges(n):
                    # Fix memlet to contain outer data as subset
                    new_memlet = align_memlet(body, e, dst=False)

                    body.remove_edge(e)
                    body.add_edge_pair(entry, e.dst, n, new_memlet, internal_connector=e.dst_conn)
            else:
                body.add_nedge(entry, n, memlet.Memlet())
        for n in sink_nodes:
            if isinstance(n, nodes.AccessNode):
                for e in body.in_edges(n):
                    # Fix memlet to contain outer data as subset
                    new_memlet = align_memlet(body, e, dst=True)

                    body.remove_edge(e)
                    body.add_edge_pair(exit, e.src, n, new_memlet, internal_connector=e.src_conn)
            else:
                body.add_nedge(n, exit, memlet.Memlet())
        intermediate_sinks: dict[str, nodes.AccessNode] = {}
        for n in intermediate_nodes:
            if isinstance(sdfg.arrays[n.data], dt.View):
                continue
            if n.data in intermediate_sinks:
                sink = intermediate_sinks[n.data]
            else:
                sink = body.add_access(n.data)
                intermediate_sinks[n.data] = sink
            helpers.make_map_internal_write_external(sdfg, body, exit, n, sink)

        # Here we handle the direct edges among source and sink access nodes.
        for e in direct_edges:
            src: str = e.src.data
            dst: str = e.dst.data
            if e.data.subset.num_elements() == 1:
                t = body.add_tasklet(f"{src}_{dst}", {"__inp"}, {"__out"}, "__out =  __inp")
                src_conn, dst_conn = "__out", "__inp"
            else:
                desc = sdfg.arrays[src]
                tname, _ = sdfg.add_transient(
                    "tmp", e.data.src_subset.size(), desc.dtype, desc.storage, find_new_name=True
                )
                t = body.add_access(tname)
                src_conn, dst_conn = None, None
            # Endpoints must come from ``e``; ``n1``/``n2`` here are the leftover values of the
            # collection loops above, so every edge would be wired to the same last-seen pair.
            body.add_memlet_path(
                e.src, entry, t, memlet=memlet.Memlet(data=src, subset=e.data.src_subset), dst_conn=dst_conn
            )
            body.add_memlet_path(
                t,
                exit,
                e.dst,
                memlet=memlet.Memlet(
                    data=dst, subset=e.data.dst_subset, wcr=e.data.wcr, wcr_nonatomic=e.data.wcr_nonatomic
                ),
                src_conn=src_conn,
            )

        if not source_nodes and not sink_nodes:
            body.add_nedge(entry, exit, memlet.Memlet())

        # Redirect outgoing edges connected to the loop to connect to the body state instead.
        for e in graph.out_edges(self.loop):
            graph.add_edge(body, e.dst, e.data)
        # Delete the loop and connected edges.
        graph.remove_node(self.loop)

        # Remove any variable this turned into a free symbol. Guard both branches with ``in
        # sdfg.symbols`` -- the array-descriptor-symbol propagation above may have cleared them.
        for var in sdfg.free_symbols - fsymbols:
            if var not in sdfg.symbols:
                continue
            if sdfg.parent_nsdfg_node:
                if var not in sdfg.parent_nsdfg_node.symbol_mapping:
                    sdfg.remove_symbol(var)
            else:
                sdfg.remove_symbol(var)

        # Deregistering does not un-free a symbol whose uses remain; the parent node must map it.
        if sdfg.parent_nsdfg_node is not None:
            pnode = sdfg.parent_nsdfg_node
            pconnectors = pnode.in_connectors.keys() | pnode.out_connectors.keys()
            for var in sorted((sdfg.free_symbols - fsymbols) - pnode.symbol_mapping.keys() - pconnectors):
                pnode.symbol_mapping[var] = symbolic.pystr_to_symbolic(var)

        # Also remove arrays that are unique to the loop body
        for name in unique_set:
            if name in sdfg.arrays:
                sdfg.remove_data(name)

        sdfg.reset_cfg_list()
        for n, p in sdfg.all_nodes_recursive():
            if isinstance(n, nodes.NestedSDFG):
                n.sdfg.parent = p
                n.sdfg.parent_nsdfg_node = n
                n.sdfg.parent_sdfg = p.sdfg

        # Integrate the nested SDFG into the parent SDFG
        dealias.integrate_nested_sdfg(nsdfg.sdfg)
