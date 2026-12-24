# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone parallelization-preparation passes: :class:`ShortLoopUnroll`, :class:`LoopPeelingPass`, and
:class:`ModuloBandSplit` rewrite loops so ``LoopToMap`` can parallelize more of them.

Transformations are imported lazily to avoid import cycles.
"""

import ast
import contextlib
from collections.abc import Callable, Iterator
from typing import Any

import sympy

from dace import properties, subsets, symbolic
from dace.codegen.common import sym2cpp
from dace.optionals import required
from dace.properties import CodeBlock
from dace.sdfg import SDFG, nodes
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.sdfg import InterstateEdge, forget_all_facts, memoize_facts
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    SymbolResolver,
)
from dace.symbolic import as_basic, as_expr
from dace.transformation import pass_pipeline as ppl
from dace.transformation.interstate.loop_peeling import LoopPeeling
from dace.transformation.interstate.loop_to_map import loop_varying_symbols
from dace.transformation.interstate.loop_unroll import LoopUnroll, per_iteration_sizes
from dace.transformation.interstate.state_fusion_with_happens_before import StateFusionExtended
from dace.transformation.passes import lift_trivial_if
from dace.transformation.passes.analysis import loop_analysis, scopes
from dace.transformation.passes.canonicalize.dependences import copied_side
from dace.transformation.passes.canonicalize.empty_state_elimination import EmptyStateElimination
from dace.transformation.passes.canonicalize.normalization.substitute_iterator import replace_subset_expressions
from dace.transformation.passes.fusion_inline import refusals_after_fusion
from dace.transformation.passes.lift_trivial_if import LiftTrivialIf
from dace.transformation.passes.loop_specialization import specialize_loop_under_condition
from dace.transformation.passes.parallelization.parallelize_loops import loop_parallelizes
from dace.transformation.passes.scalar_fission import edge_subset
from dace.transformation.passes.unique_loop_iterators import freshen_copied_loops

#: Trip-count threshold below which a constant-trip loop is unrolled.
DEFAULT_UNROLL_LIMIT = 10
DEFAULT_UNROLL_TASKLET_BUDGET = 200
#: Maximum number of iterations peeled (per side) when searching for a peel that unblocks parallelization.
DEFAULT_PEEL_LIMIT = 8
#: Modulo spellings the peel rewrite folds; ``CMod`` only over a nonnegative band.
_MODULO_FUNC_NAMES = frozenset({"Mod", "py_mod", "ftn_modulo", "ftn_mod", "c_mod", "CMod"})
#: Truncating modulo spellings; the floored ones emit ``py_mod`` and stay correct at wrap boundaries.
TRUNCATING_MODULO_NAMES = frozenset({"CMod", "FtnMod", "c_mod", "ftn_mod"})


def all_loops(sdfg: SDFG):
    return [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]


class _Surviving:
    """Loops present when created, yielded only while still in ``sdfg``; call :meth:`changed` after a rewrite."""

    def __init__(self, sdfg: SDFG):
        self.sdfg = sdfg
        self.loops = all_loops(sdfg)
        self.live: set[int] | None = None

    def changed(self) -> None:
        self.live = None

    def __iter__(self) -> Iterator[LoopRegion]:
        for loop in self.loops:
            if self.live is None:
                self.live = {id(l) for l in all_loops(self.sdfg)}
            if id(loop) in self.live:
                yield loop


def _loops_in(loop: LoopRegion) -> list[LoopRegion]:
    """``loop`` and its nested loops, excluding nested SDFGs."""
    return [r for r in loop.all_control_flow_regions() if isinstance(r, LoopRegion) and r.loop_variable]


#: Largest loop nest (control-flow blocks) the split search probes; larger nests skip the copy-heavy search.
SPLIT_SEARCH_MAX_BLOCKS = 1024


def _as_symbolic(expr):
    """``expr`` as a sympy expression, avoiding the expensive print-and-reparse when already ``sympy.Basic``."""
    if isinstance(expr, sympy.Basic):
        return expr
    return symbolic.pystr_to_symbolic(str(expr))


def _retyped(expr, sdfg, scoped: dict[str, Any] | None = None):
    """Rebind free symbols in ``expr`` to ``sdfg``'s declared dtypes so same-name symbols cancel in proofs."""
    if sdfg is None or not isinstance(expr, sympy.Basic):
        return expr
    repl = {}
    for sym in expr.free_symbols:
        if not isinstance(sym, symbolic.symbol):
            continue
        # ``scoped`` first: a loop iterator is typed by its loop, which no symbol table declares.
        declared = scoped[sym.name] if scoped is not None and sym.name in scoped else sdfg.symbols.get(sym.name)
        if declared is None or declared == sym.dtype:
            continue
        repl[sym] = symbolic.symbol(sym.name, dtype=declared)
    return expr.subs(repl) if repl else expr


def _unified(expr, *context):
    """Re-spell ``expr``'s free symbols to the widest dtype in ``context`` so comparisons share one symbol identity."""
    if not isinstance(expr, sympy.Basic):
        return expr
    widest: dict[str, Any] = {}
    for other in context:
        for sym in as_basic(other).free_symbols if isinstance(other, (sympy.Basic, symbolic.SymExpr)) else ():
            if not isinstance(sym, symbolic.symbol):
                continue
            best = widest.get(sym.name)
            if best is None or sym.dtype.bytes > best.dtype.bytes:
                widest[sym.name] = sym
    repl = {
        sym: widest[sym.name]
        for sym in expr.free_symbols
        if isinstance(sym, symbolic.symbol) and sym.name in widest and widest[sym.name].dtype != sym.dtype
    }
    return expr.subs(repl) if repl else expr


def _is_zero(expr) -> bool:
    """Whether ``expr`` is identically zero; ``expand`` is sufficient and much cheaper than ``simplify``."""
    if not isinstance(expr, sympy.Basic):
        return expr == 0
    return expr == 0 or sympy.expand(expr) == 0


def unique_block_label(sdfg: SDFG, base: str) -> str:
    """A control-flow-block label not currently used anywhere in ``sdfg``."""
    import itertools

    existing = {b.label for b in sdfg.all_control_flow_blocks()}
    for n in itertools.count():
        cand = f"{base}_p{n}"
        if cand not in existing:
            return cand


def constant_trip_count(loop: LoopRegion, sdfg: SDFG) -> int | None:
    """Exact iteration count of ``loop`` if constant and ascending, else ``None``."""
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None or not loop.loop_variable:
        return None
    if symbolic.issymbolic(stride, sdfg.constants) or symbolic.issymbolic(end - start, sdfg.constants):
        return None
    try:
        stride_val = int(symbolic.evaluate(stride, sdfg.constants))
        diff = int(symbolic.evaluate(end - start + 1, sdfg.constants))
    except (TypeError, ValueError):
        return None
    if stride_val <= 0 or diff <= 0:
        return None
    return len(range(0, diff, stride_val))


def _loop_depth(loop: LoopRegion) -> int:
    """Nesting depth up to the root SDFG, for bottom-up unrolling."""
    depth = 0
    graph = loop.parent_graph
    while graph is not None and not isinstance(graph, SDFG):
        depth += 1
        graph = graph.parent_graph
    return depth


def _body_references_symbol(region: ControlFlowRegion, name: str) -> bool:
    """Whether ``name`` is a free symbol anywhere in ``region``'s blocks/edges, excluding its own loop header."""
    for block in region.nodes():
        if isinstance(block, SDFGState):
            if name in block.used_symbols(all_symbols=True):
                return True
        elif isinstance(block, ConditionalBlock):
            for cond, branch in block.branches:
                if cond is not None and name in cond.get_free_symbols():
                    return True
                if _body_references_symbol(branch, name):
                    return True
        elif isinstance(block, ControlFlowRegion):
            if _body_references_symbol(block, name):
                return True
    for e in region.edges():
        if e.data is not None and name in e.data.used_symbols(all_symbols=True):
            return True
    return False


def _unfusable_branchy_body(loop: LoopRegion) -> bool:
    """Whether unrolling would clone identical branchy bodies that local state fusion cannot re-merge."""
    if not any(isinstance(b, ConditionalBlock) for b in loop.all_control_flow_blocks()):
        return False
    return not _body_references_symbol(loop, loop.loop_variable)


def _local_state_fusion(sdfg: SDFG, region) -> int:
    """Fuse adjacent states within ``region``'s subtree only and return the number fused."""
    fused = 0
    # Region list stays valid because state fusion neither creates nor removes regions.
    cfrs = [region] + list(region.all_control_flow_regions(recursive=True))
    # Reuse one configured instance; state-object override avoids per-pair id lookups.
    xform = StateFusionExtended()
    xform.resolver = SymbolResolver()
    xform.side_effect_cache = {}
    xform.shape_cache = {}
    for cfr in cfrs:
        cfg_id = cfr.cfg_id
        applied = True
        refused = set()
        while applied:
            applied = False
            # Restart after each fusion: state fusion is not confluent and must collapse left to right.
            for edge in list(cfr.edges()):
                u, v = edge.src, edge.dst
                if (u, v) in refused or not (isinstance(u, SDFGState) and isinstance(v, SDFGState)):
                    continue
                candidate = {StateFusionExtended.first_state: u, StateFusionExtended.second_state: v}
                xform.setup_match(sdfg, cfg_id, -1, candidate, 0, override=True)
                if not xform.can_be_applied(cfr, 0, sdfg, permissive=False):
                    refused.add((u, v))
                    continue
                xform.fuse(cfr, sdfg)
                refused = refusals_after_fusion(cfr, refused, u, v)
                fused += 1
                applied = True
                break
    return fused


def loop_body_census(loop: LoopRegion) -> tuple[int, bool]:
    """(tasklets, holds a map) over every state ``loop`` holds, map bodies and nested SDFGs included."""
    tasklets, holds_map = 0, False
    states = list(loop.states())
    while states:
        for node in states.pop().nodes():
            if isinstance(node, nodes.MapEntry):
                holds_map = True
            elif isinstance(node, nodes.Tasklet):
                tasklets += 1
            elif isinstance(node, nodes.NestedSDFG):
                states.extend(node.sdfg.states())
    return tasklets, holds_map


@properties.make_properties
class ShortLoopUnroll(ppl.Pass):
    """Unroll constant-trip loops bottom-up, fusing touched regions after each level.

    Loops over more than ``unroll_tasklet_budget`` tasklets (map bodies included) stay rolled, as do
    parallel loops over maps; total tasklet growth from unrolling is bounded by the program's initial count.
    """

    CATEGORY: str = "Optimization Preparation"

    unroll_limit = properties.Property(
        dtype=int,
        default=DEFAULT_UNROLL_LIMIT,
        desc="Fully unroll constant-trip loops with at most this many iterations (0 disables).",
    )

    unroll_tasklet_budget = properties.Property(
        dtype=int,
        default=DEFAULT_UNROLL_TASKLET_BUDGET,
        desc="Leave a loop rolled when its body, map bodies included, holds more than this many tasklets.",
    )

    def __init__(
        self, unroll_limit: int = DEFAULT_UNROLL_LIMIT, unroll_tasklet_budget: int = DEFAULT_UNROLL_TASKLET_BUDGET
    ):
        self.unroll_limit = unroll_limit
        self.unroll_tasklet_budget = unroll_tasklet_budget

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    def eligible(self, loop: LoopRegion, sdfg: SDFG, trips: dict[LoopRegion, int | None]) -> bool:
        """Whether ``loop`` passes every gate short of LoopUnroll's own applicability check."""
        if loop not in trips:
            trips[loop] = constant_trip_count(loop, sdfg)
        trip = trips[loop]
        if trip is None or trip > self.unroll_limit:
            return False
        tasklets, holds_map = loop_body_census(loop)
        if tasklets > self.unroll_tasklet_budget:
            return False  # a large body clones too much; leave for LoopToMap
        if holds_map and loop_parallelizes(loop):
            return False  # a parallel loop over maps is one map nest; unrolled, each copy is a launch
        return not _unfusable_branchy_body(loop)  # a branchy body local fusion cannot re-merge

    @staticmethod
    def unroll_one(loop: LoopRegion) -> bool:
        """Unroll ``loop``, or leave the graph untouched and return False when LoopUnroll refuses."""
        try:
            if not LoopUnroll.can_be_applied_to(sdfg=loop.sdfg, loop=loop):
                return False
        except Exception:
            return False
        LoopUnroll().apply_to(sdfg=loop.sdfg, loop=loop, annotate=False, verify=False)
        return True

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Unroll eligible short constant-trip loops; returns the count or ``None``."""
        if self.unroll_limit <= 0:
            return None
        unrolled = 0
        # Trip count per loop object; unrolling rewrites fresh copies, so cached keys stay valid.
        trips: dict[LoopRegion, int | None] = {}
        # Refused loops are re-judged next level because inner unrolling can remove a branchy guard.
        refused: set[LoopRegion] = set()
        allowance = max(
            self.unroll_tasklet_budget,
            sum(1 for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nodes.Tasklet)),
        )
        while True:
            # Unroll one depth level, then fuse touched regions before the next level.
            eligible = [loop for loop in all_loops(sdfg) if loop not in refused and self.eligible(loop, sdfg, trips)]
            if not eligible:
                break
            depth = max(_loop_depth(loop) for loop in eligible)
            touched: list[ControlFlowRegion] = []
            for loop in [loop for loop in eligible if _loop_depth(loop) == depth]:
                parent = loop.parent_graph
                added = (trips[loop] - 1) * loop_body_census(loop)[0]
                if added > allowance:
                    refused.add(loop)  # clones would overdraw the growth allowance
                    continue
                if not self.unroll_one(loop):
                    refused.add(loop)  # unrollable here; leave for LoopToMap
                    continue
                unrolled += 1
                allowance -= added
                if parent is not None and all(parent is not seen for seen in touched):
                    touched.append(parent)
            for region in touched:
                _local_state_fusion(sdfg, region)
        if unrolled:
            propagate_memlets_sdfg(sdfg)
            return unrolled
        return None


@properties.make_properties
class LoopPeelingPass(ppl.Pass):
    """Index-set-split stuck loops at body-derived points to unblock parallelization.

    Candidates are probed on the loop itself; only the split enabling the most mappable segments is built.
    """

    CATEGORY: str = "Optimization Preparation"

    peel_limit = properties.Property(
        dtype=int,
        default=DEFAULT_PEEL_LIMIT,
        desc="Bounds the wrapping-modulo peel to 1..peel_limit iterations (front/back/both), keeping "
        "the smallest peel that folds the wrap away; a shorter loop keeps its form behind a runtime check "
        "(0 disables).",
    )

    validate = properties.Property(
        dtype=bool,
        default=False,
        desc="Validate the SDFG once after the pass rewrote it. The candidate copies the searches probe are not "
        "validated: a whole-SDFG walk per candidate was the largest single cost of the pass.",
    )

    def __init__(
        self, peel_limit: int = DEFAULT_PEEL_LIMIT, segments: list[LoopRegion] | None = None, validate: bool = False
    ):
        self.peel_limit = peel_limit
        self.validate = validate
        # When given, receives every loop a rewrite left behind, so a later pass can revisit only those.
        self._segments = segments

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Everything

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return set()

    def _peel_one_loop(self, sdfg: SDFG, loop: LoopRegion, count: int, direction: str) -> bool:
        """Peel ``count`` iterations from ``direction``; callers prune. ``verify=False`` allows symbolic bounds."""
        sides = self._peel_sides(loop, count, direction)
        did = False
        for idx, begin in enumerate(sides):
            try:
                if idx > 0:
                    # Relabel the remainder so the second peel does not reuse generated region names.
                    loop.label = unique_block_label(loop.sdfg, loop.label)
                # Properties must go through options=; bare kwargs leave count at 0.
                LoopPeeling().apply_to(
                    sdfg=loop.sdfg, loop=loop, verify=False, options={"count": count, "begin": begin}
                )
                did = True
            except Exception:
                continue
        return did

    @staticmethod
    def _peel_sides(loop: LoopRegion, count: int, direction: str) -> list[bool]:
        """``begin`` flags for a peel of ``loop``, or ``[]`` when it must not peel."""
        # A peeled loop with break/continue would change control flow.
        if loop_analysis.loop_jumps(loop):
            return []
        sides = {"front": [True], "back": [False], "both": [True, False]}[direction]
        # Fully consumed loops belong to ShortLoopUnroll.
        trip = constant_trip_count(loop, loop.sdfg)
        if trip is not None and trip <= count * len(sides):
            return []
        return sides

    def _peel_loops(self, sdfg: SDFG, count: int, direction: str) -> int:
        """Peel every peelable loop in ``sdfg`` and prune dead boundary guards."""
        peeled = sum(int(self._peel_one_loop(sdfg, loop, count, direction)) for loop in all_loops(sdfg))
        if peeled:
            self._clean_peeled_remainder(sdfg)
        return peeled

    def _equality_guard_values(self, loop: LoopRegion):
        """Loop-invariant values ``x`` compared to the loop variable by an equality guard."""
        ivar_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
        values = []
        for cb in [b for b in loop.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]:
            for cond, _ in cb.branches:
                if cond is None:
                    continue
                try:
                    node = cond.code[0]
                except (AttributeError, IndexError, TypeError):
                    continue
                if isinstance(node, ast.Expr):
                    node = node.value
                if not isinstance(node, ast.Compare) or len(node.ops) != 1 or not isinstance(node.ops[0], ast.Eq):
                    continue
                left, right = node.left, node.comparators[0]

                def is_ivar(n):
                    return isinstance(n, ast.Name) and n.id == loop.loop_variable

                if is_ivar(left) and not is_ivar(right):
                    other = right
                elif is_ivar(right) and not is_ivar(left):
                    other = left
                else:
                    continue
                try:
                    x = symbolic.pystr_to_symbolic(ast.unparse(other))
                except Exception:
                    continue
                if symbolic.free_symbol_like(x, ivar_sym) is None and x not in values:
                    values.append(x)
        return values

    #: First iteration of the SECOND segment for ``i <op> k`` and the mirrored ``k <op> i``, as an
    #: offset from the compared value -- the split point a two-way :meth:`_split_loop_at` wants,
    #: which puts the run where the guard holds in one segment and the run where it does not in the
    #: other. Each side's guard is then constant over its own range, so the remainder cleanup drops
    #: the contradiction and lifts the tautology.
    _RANGE_GUARD_BOUNDARY = {
        (ast.Lt, False): 0,  # i < k  holds below k, so k opens the false run
        (ast.LtE, False): 1,  # i <= k holds through k
        (ast.Gt, False): 1,  # i > k  starts at k+1
        (ast.GtE, False): 0,  # i >= k starts at k
        (ast.Gt, True): 0,  # k > i  == i < k
        (ast.GtE, True): 1,  # k >= i == i <= k
        (ast.Lt, True): 1,  # k < i  == i > k
        (ast.LtE, True): 0,  # k <= i == i >= k
    }

    def range_guard_split_points(self, loop: LoopRegion):
        """Two-way split points for range guards holding over a prefix or suffix of the iteration space."""
        ivar_sym = symbolic.pystr_to_symbolic(loop.loop_variable)
        values = []
        for cb in [b for b in loop.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]:
            for cond, _ in cb.branches:
                if cond is None:
                    continue
                try:
                    node = cond.code[0]
                except (AttributeError, IndexError, TypeError):
                    continue
                if isinstance(node, ast.Expr):
                    node = node.value
                if not isinstance(node, ast.Compare) or len(node.ops) != 1:
                    continue
                left, right = node.left, node.comparators[0]

                def is_ivar(n):
                    return isinstance(n, ast.Name) and n.id == loop.loop_variable

                def mentions_ivar(n):
                    return any(is_ivar(sub) for sub in ast.walk(n))

                if mentions_ivar(left) and not mentions_ivar(right):
                    varying, other, mirrored = left, right, False
                elif mentions_ivar(right) and not mentions_ivar(left):
                    varying, other, mirrored = right, left, True
                else:
                    continue
                offset = self._RANGE_GUARD_BOUNDARY.get((type(node.ops[0]), mirrored))
                if offset is None:
                    continue
                try:
                    if is_ivar(varying):
                        x = as_expr(symbolic.pystr_to_symbolic(ast.unparse(other))) + offset
                    else:
                        # Solve where a monotone guard crosses its bound.
                        x = lift_trivial_if.guard_crossing(
                            ast.unparse(varying),
                            loop.loop_variable,
                            ast.unparse(other),
                            strict=offset == 0,
                            facts=SymbolResolver().facts_at(loop),
                        )
                except Exception:
                    continue
                if x is None:
                    continue
                if symbolic.free_symbol_like(x, ivar_sym) is None and x not in values:
                    values.append(x)
        return values

    @staticmethod
    def point_accesses(loop: LoopRegion):
        """``(reads, writes)`` over ``loop``'s body as ``{array: {ndrange: subset}}``, skipping empty memlets."""
        reads: dict[Any, dict] = {}
        writes: dict[Any, dict] = {}
        for state in loop.states():
            if not isinstance(state, SDFGState):
                continue
            for node in state.data_nodes():
                for edges, found in ((state.in_edges(node), writes), (state.out_edges(node), reads)):
                    for e in edges:
                        if e.data.is_empty():
                            continue
                        subset = copied_side(edge_subset(state, e, node), node, state)
                        found.setdefault(node.data, {}).setdefault(tuple(subset.ndrange()), subset)
        return reads, writes

    def direction_flip_split_points(self, loop: LoopRegion):
        """Iteration values where a moving read and moving write to the same array cross dependence direction."""
        ivar = symbolic.pystr_to_symbolic(loop.loop_variable)
        reads, writes = self.point_accesses(loop)
        values = []
        for data in [d for d in writes if d in reads]:
            wsubs = [w for w in writes[data].values() if self._varies_with(w, ivar)]
            rsubs = [r for r in reads[data].values() if self._varies_with(r, ivar)]
            for wsub in wsubs:
                for rsub in rsubs:
                    if len(wsub) != len(rsub):
                        continue
                    for x in self.solve_index_crossover(wsub, rsub, ivar):
                        # Canonical emit spelling: segment bounds re-parse this text, so symbols must match.
                        x = symbolic.pystr_to_symbolic(str(x))
                        if symbolic.free_symbol_like(x, ivar) is None and x not in values:
                            values.append(x)
        return values

    def solve_index_crossover(self, wsub, rsub, ivar):
        """Floor and ceil of the crossover solving ``write(x) == read(x)``, or ``()`` if none.

        Both ``py_floor`` spellings are returned because either may leave both sides disjoint depending on parity.
        """
        sol = None
        for (wb, we, _ws), (rb, re_, _rs) in zip(wsub.ndrange(), rsub.ndrange()):
            w = _as_symbolic(wb)
            r = _as_symbolic(rb)
            if not _is_zero(as_expr(_as_symbolic(we)) - as_expr(w)) or not _is_zero(
                as_expr(_as_symbolic(re_)) - as_expr(r)
            ):
                return ()  # a multi-element range in this dim is not a clean point access
            # Each side's OWN spelling of the loop variable: a differently-assumed instance is a
            # different sympy symbol, against which ``coeff`` silently answers 0.
            iw = symbolic.free_symbol_like(w, ivar)
            ir = symbolic.free_symbol_like(r, ivar)
            if iw is None and ir is None:
                if not _is_zero(as_expr(w) - as_expr(r)):
                    return ()  # loop-invariant dimension that does not match -> never aliases
                continue
            if iw is None:
                iw = ivar  # absent from this side: ``coeff`` correctly yields 0 for any spelling
            if ir is None:
                ir = ivar
            aw, ar = as_expr(w).coeff(iw, 1), as_expr(r).coeff(ir, 1)
            bw, br = symbolic.simplify(w - aw * iw), symbolic.simplify(r - ar * ir)
            if any(symbolic.free_symbol_like(t, ivar) is not None for t in (aw, ar, bw, br)):
                return ()  # not affine in the loop variable
            den, num = symbolic.simplify(required(aw) - ar), br - bw
            if not as_basic(den).is_Integer or den == 0:
                return ()  # equal (or non-integer) slopes -> no integer crossover to split at
            if den < 0:
                den, num = -den, -num
            if sol is not None and not _is_zero(num * sol[1] - sol[0] * den):
                return ()  # dimensions disagree on where the crossover is
            sol = (num, int(as_expr(den)))
        if sol is None:
            return ()
        num, den = sol
        return (symbolic.py_floor(num, den), symbolic.py_floor(num + den - 1, den))

    def _broadcast_conflict_split_points(self, loop: LoopRegion):
        """Iteration values where a moving write collides with a loop-invariant broadcast read."""
        ivar = symbolic.pystr_to_symbolic(loop.loop_variable)
        reads, writes = self.point_accesses(loop)
        values = []
        for data in [d for d in writes if d in reads]:
            # Only a write whose index varies with the loop variable can collide.
            wsubs = [w for w in writes[data].values() if self._varies_with(w, ivar)]
            if not wsubs:
                continue
            for rsub in reads[data].values():
                # A broadcast read touches no dimension that varies with the loop var.
                if self._varies_with(rsub, ivar):
                    continue
                for wsub in wsubs:
                    if len(wsub) != len(rsub):
                        continue
                    x = self._solve_write_eq_read(wsub, rsub, ivar)
                    if x is None:
                        continue
                    x = symbolic.pystr_to_symbolic(str(x))  # canonical emit spelling
                    if symbolic.free_symbol_like(x, ivar) is None and x not in values:
                        values.append(x)
        return values

    @staticmethod
    def _varies_with(sub, ivar) -> bool:
        """Whether any dimension of ``sub`` starts at an index depending on ``ivar`` (matched by name)."""
        return any(symbolic.free_symbol_like(_as_symbolic(b), ivar) is not None for (b, _e, _s) in sub.ndrange())

    def _solve_write_eq_read(self, wsub, rsub, ivar):
        """Solve ``write_index(i) == read_const`` for one clean affine point, or ``None``."""
        sol = None
        for (wb, we, _ws), (rb, re_, _rs) in zip(wsub.ndrange(), rsub.ndrange()):
            w = _as_symbolic(wb)
            r = _as_symbolic(rb)
            if not _is_zero(as_expr(_as_symbolic(we)) - as_expr(w)):
                return None  # multi-element write range in this dim -> not a clean point
            if not _is_zero(as_expr(_as_symbolic(re_)) - as_expr(r)):
                return None  # multi-element read range in this dim
            iv = symbolic.free_symbol_like(w, ivar)
            if iv is not None:
                a = as_expr(w).coeff(iv, 1)
                b = symbolic.simplify(w - a * iv)
                if symbolic.free_symbol_like(a, ivar) is not None or symbolic.free_symbol_like(b, ivar) is not None:
                    return None  # non-affine in the loop variable
                if not (required(a).is_number and _is_zero(required(a) * a - 1)):
                    return None  # |a| != 1 -> solution may be non-integer
                xi = symbolic.simplify((r - b) / a)
                if sol is not None and not _is_zero(xi - sol):
                    return None  # inconsistent solution across dimensions
                sol = xi
            elif not _is_zero(as_expr(w) - as_expr(r)):
                return None  # non-loop-var dimension does not match -> no collision
        return sol

    def _split_loop_at(
        self,
        sdfg: SDFG,
        loop: LoopRegion,
        x,
        middle_singleton: bool = True,
        clamp: frozenset[str] = frozenset(),
        reuse_loop: bool = False,
        freshen: bool = True,
    ) -> list[LoopRegion]:
        """Split unit-stride ``loop`` at iteration ``x`` into cloned segments wired in sequence.

        With ``middle_singleton=True``, carve ``{x}`` out as [start, x-1] + {x} + [x+1, end]; otherwise
        split at the band boundary [start, x-1] + [x, end]. Empty boundary sides are dropped.

        Contract: segments regroup the same iterations only while ``start <= x <= end``. Callers must
        either clamp uncovered sides (:meth:`_split_sides_needing_clamp`) or guard the split with the
        membership relations (:meth:`_split_range_relations`). ``reuse_loop`` keeps the original loop
        only for throwaway probes; ``freshen`` renames earlier segments' iterators.
        """
        import copy

        plan = self._split_plan(sdfg, loop, x, middle_singleton, clamp)
        if not plan:
            return []
        parent = loop.parent_graph
        # Record entry role before clones create multiple source blocks; chain head inherits it.
        is_start = parent.start_block is loop

        chain: list[LoopRegion] = []
        in_edges = list(parent.in_edges(loop))
        out_edges = list(parent.out_edges(loop))

        def clone_segment(last: bool = False) -> LoopRegion:
            label = unique_block_label(sdfg, loop.label)
            if last and reuse_loop:
                # Reusing the last loop avoids one deepcopy of the whole nest.
                parent.remove_node(loop)
                seg = loop
            else:
                seg = copy.deepcopy(loop)
            seg.label = label
            parent.add_node(seg, is_start_block=is_start and not chain)
            return seg

        for index, (init, condition, _singleton) in enumerate(plan):
            segment = clone_segment(last=index == len(plan) - 1)
            if init is not None:
                segment.init_statement = CodeBlock(init)
            if condition is not None:
                segment.loop_condition = CodeBlock(condition)
            chain.append(segment)

        # Reused loop took its own edges; otherwise move edges before removing the loop.
        for ie in in_edges:
            parent.add_edge(ie.src, chain[0], ie.data)
            if not reuse_loop:
                parent.remove_edge(ie)
        for prev, nxt in zip(chain, chain[1:]):
            parent.add_edge(prev, nxt, InterstateEdge())
        for oe in out_edges:
            parent.add_edge(chain[-1], oe.dst, oe.data)
            if not reuse_loop:
                parent.remove_edge(oe)
        if not reuse_loop:
            parent.remove_node(loop)
        # Rename earlier segments' iterators; the last keeps names read after the loop.
        if freshen:
            freshen_copied_loops(sdfg, chain[:-1])
        return chain

    def _split_plan(
        self, sdfg: SDFG, loop: LoopRegion, x, middle_singleton: bool = True, clamp: frozenset[str] = frozenset()
    ) -> list[tuple[str | None, str | None, bool]]:
        """Planned ``(init, condition, singleton)`` segments of the split at ``x``, or ``[]`` if refused."""
        # A break leaves only its own segment, and every segment after it would still run.
        if any(isinstance(block, BreakBlock) for block in loop_analysis.loop_jumps(loop)):
            return []
        # The segments would share a container each of them sizes anew
        sized = per_iteration_sizes(loop, sdfg)
        if sized is None or sized[0]:
            return []
        stride = loop_analysis.get_loop_stride(loop)
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        try:
            if stride is None or int(symbolic.evaluate(stride, sdfg.constants)) != 1:
                return []
        except (TypeError, ValueError):
            return []
        if start is None or end is None:
            return []
        # Reject x provably outside [start, end]; undecidable stays split behind caller guards.
        beyond = symbolic.simplify(symbolic.equalize_symbol(x - end))
        below = symbolic.simplify(symbolic.equalize_symbol(start - x))
        if any(gap.is_number and gap > 0 for gap in (beyond, below)):
            return []
        if not (beyond.is_number and below.is_number):
            facts = SymbolResolver().facts_at(loop.parent_graph)
            positive = symbolic.Predicate.POSITIVE
            if any(
                symbolic.ask(symbolic.predicate_relation(positive, gap), facts) is symbolic.Truth.TRUE
                for gap in (beyond, below)
            ):
                return []
        ivar = loop.loop_variable
        # Drop a range segment that is provably empty at a boundary split point.
        want_before = symbolic.simplify(x - start) != 0  # x != start -> [start, x-1] is non-empty
        want_after = symbolic.simplify(x - end) != 0  # x != end   -> [x+1, end] is non-empty
        if not middle_singleton and not want_before:
            return []  # [x, end] would be the whole loop -> nothing to split

        plan: list[tuple[str | None, str | None, bool]] = []
        if want_before:
            # Clamp to end + 1 when x <= end is unproven, avoiding overrun.
            hi = f"min(({x}), ({end}) + 1)" if "before" in clamp else f"({x})"
            plan.append((None, f"{ivar} < {hi}", False))
        if middle_singleton:
            # Singleton is clamped to the range; bare range bounds matter for LoopToMap.
            plan.append((f"{ivar} = max(({x}), ({start}))", f"{ivar} < min(({x}), ({end})) + 1", True))
            if want_after:
                lo = f"max(({x}) + 1, ({start}))" if "after" in clamp else f"({x}) + 1"
                plan.append((f"{ivar} = {lo}", None, False))  # [x+1, end], original condition
        else:
            lo = f"max(({x}), ({start}))" if "after" in clamp else f"({x})"
            plan.append((f"{ivar} = {lo}", None, False))  # [x, end]: x joins the second half, original condition
        return plan

    def _split_range_relations(self, loop: LoopRegion, x):
        """Unproven range-membership relations needed to guard a split at ``x``; ``None`` if bounds are unreadable.

        Requires ``x <= end`` when a ``before`` segment exists and ``start <= x`` when an ``after``
        segment exists, so bare range bounds cannot overrun or underrun the loop.
        """
        import sympy

        sides = self._split_sides_needing_clamp(loop, x)
        if sides is None:
            return None  # bounds unreadable -> membership cannot even be stated
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        relations = set()
        if "before" in sides:
            relations.add(sympy.LessThan(x, end))  # a `before` segment exists -> it must not overrun
        if "after" in sides:
            relations.add(sympy.LessThan(start, x))  # an `after` segment exists -> it must not underrun
        return frozenset(relations)

    def _split_sides_needing_clamp(self, loop: LoopRegion, x) -> frozenset[str] | None:
        """Range segments of a split at ``x`` not provably within ``loop``'s bounds; ``None`` if unreadable."""
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        if start is None or end is None:
            return None
        sides = set()
        if symbolic.simplify(x - start) != 0 and not self._nonneg_in_loop(loop, end + 1 - x):
            sides.add("before")
        if symbolic.simplify(x - end) != 0 and not self._nonneg_in_loop(loop, x - start):
            sides.add("after")
        return frozenset(sides)

    def _nonneg_in_loop(self, loop: LoopRegion, expr) -> bool:
        """Whether ``expr >= 0`` holds from concrete or symbolic nonnegative facts."""
        if self._provably_nonneg(expr):
            return True
        return self.provably_nonneg_symbolic(expr, SymbolResolver().facts_at(loop.parent_graph))

    def _specialize_index_set_split(
        self, sdfg: SDFG, loop: LoopRegion, x, relations, middle_singleton: bool = True, guarded: bool = False
    ) -> None:
        """Replace ``loop`` by the split at ``x``: clamped by default, or guarded with bare bounds if ``guarded``."""
        sides = self._split_sides_needing_clamp(loop, x)
        if sides is None:
            return
        if not guarded or not relations:
            if self._split_loop_at(sdfg, loop, x, middle_singleton=middle_singleton, clamp=sides):
                self._clean_peeled_remainder(sdfg)
            return

        # CodeBlock condition is Python; sympy's printer keeps py_floor unlike sym2cpp's C '/'.
        condition = " and ".join(f"({r})" for r in sorted(relations, key=str))

        def parallelize(par_loop, par_region, _owner):
            if self._split_loop_at(sdfg, par_loop, x, middle_singleton=middle_singleton):
                self._clean_peeled_remainder(par_region)

        specialize_loop_under_condition(loop, condition, parallelize, sdfg)

    def _best_split_for(self, loop: LoopRegion, sdfg: SDFG):
        """``(x, middle_singleton, guarded)`` for the split unblocking the most maps, or ``None``."""
        # Cheap syntactic candidate scan before probing any loop.
        candidates = self._equality_guard_values(loop)
        for x in self._broadcast_conflict_split_points(loop):
            if x not in candidates:
                candidates.append(x)
        for x in self.direction_flip_split_points(loop):
            if x not in candidates:
                candidates.append(x)
        two_way = {x for x in self.range_guard_split_points(loop) if x not in candidates}
        candidates += sorted(two_way, key=str)
        # Split points are baked into segment bounds, so they must be loop-invariant.
        varying = loop_varying_symbols(loop)
        candidates = [x for x in candidates if varying.isdisjoint(str(s) for s in x.free_symbols)]
        if not candidates or sum(1 for _ in loop.all_control_flow_blocks(recursive=True)) > SPLIT_SEARCH_MAX_BLOCKS:
            return None
        if loop_parallelizes(loop):
            return None
        best_count, best = 0, None
        # Share facts across probes until a branch edit invalidates them.
        with memoize_facts(sdfg):
            for x in candidates:
                singleton = x not in two_way
                clamp = self._split_sides_needing_clamp(loop, x) or frozenset()
                # Prefer clamped bounds; probe bare guarded bounds too when clamping may hide parallelism.
                for guarded in (False, True) if clamp else (False,):
                    mappable = self._mappable_segments(
                        sdfg, loop, x, singleton, frozenset() if guarded else clamp, best_count
                    )
                    if mappable > best_count:
                        best_count, best = mappable, (x, singleton, guarded)
        return best

    def _mappable_segments(
        self, sdfg: SDFG, loop: LoopRegion, x, middle_singleton: bool, clamp: frozenset[str], to_beat: int = 0
    ) -> int:
        """Number of mappable range segments in the split at ``x``, without mutating the graph."""
        ranges = [
            (init, condition)
            for init, condition, singleton in self._split_plan(sdfg, loop, x, middle_singleton, clamp)
            if not singleton
        ]
        if len(ranges) <= to_beat:
            return 0
        return sum(1 for init, condition in ranges if self._probe_segment(sdfg, loop, init, condition))

    def _probe_segment(self, sdfg: SDFG, loop: LoopRegion, init: str | None, condition: str | None) -> bool:
        """Whether ``loop`` as this header's segment maps after split cleanup; single-iteration segments score False."""
        with self._as_segment(loop, init, condition) as clean:
            if loop_analysis.loop_provably_at_most_one_iteration(loop):
                return False
            clean()
            return loop_parallelizes(loop)

    @contextlib.contextmanager
    def _as_segment(
        self, loop: LoopRegion, init: str | None, condition: str | None
    ) -> Iterator[Callable[[set | None], None]]:
        """Temporarily treat ``loop`` as a segment with the given header and expose reversible cleanup."""
        header = (loop.init_statement, loop.loop_condition)
        branches: dict[ConditionalBlock, list] = {}
        subsets: list[tuple[Any, list, list]] = []

        def clean(collect: set | None = None) -> None:
            self._lift_trivial_ifs_virtually(loop, branches)
            self._rewrite_modulo_over_range(loop, collect, saved=subsets)

        try:
            if init is not None:
                loop.init_statement = CodeBlock(init)
            if condition is not None:
                loop.loop_condition = CodeBlock(condition)
            yield clean
        finally:
            # Reverse order restores a subset shared by two memlets to its original value.
            for subset, ranges, tile_sizes in reversed(subsets):
                subset.ranges[:] = ranges
                subset.tile_sizes[:] = tile_sizes
            for cfb, entries in branches.items():
                cfb.branches[:] = entries
            loop.init_statement, loop.loop_condition = header
            if branches:
                forget_all_facts(loop)  # the restored branches hold their interstate assignments again

    @staticmethod
    def _lift_trivial_ifs_virtually(loop: LoopRegion, saved: dict[ConditionalBlock, list]) -> None:
        """Reversibly resolve conditionals that ``LiftTrivialIf`` would collapse, saving original branches in ``saved``."""
        lift = LiftTrivialIf()
        resolved: set[ConditionalBlock] = set()
        changed = True
        while changed:
            changed = False
            for cfb in [b for b in loop.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]:
                if cfb in resolved:
                    continue
                entries = cfb.branches
                # Snapshot before editing so a mid-sweep exception leaves nothing unrecorded.
                original = list(entries)
                index = 0
                while len(entries) > 2 and index < len(entries):
                    if lift.dead_branch(entries[index][0], cfb):
                        saved.setdefault(cfb, original)
                        del entries[index]
                        forget_all_facts(loop)  # the branch may have held interstate assignments
                        changed = True
                    else:
                        index += 1
                decided, taken = lift.taken_branch(cfb)
                if decided:
                    saved.setdefault(cfb, original)
                    entries[:] = [] if taken is None else [(None, taken)]
                    forget_all_facts(loop)
                    resolved.add(cfb)
                    changed = True

    def _prune_dead_loop_branches(self, sdfg: SDFG):
        """Collapse dead boundary guards with ``LiftTrivialIf`` to fixpoint, then eliminate empty states."""

        def num_conditionals() -> int:
            return sum(1 for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock))

        lift = LiftTrivialIf()
        prev = num_conditionals()
        while prev > 0:
            lift.apply_pass(sdfg, {})
            cur = num_conditionals()
            if cur >= prev:
                break  # no further trivial conditional to collapse
            prev = cur
        EmptyStateElimination().apply_pass(sdfg, {})

    def _clean_peeled_remainder(self, sdfg: SDFG, collect: set | None = None):
        """Prune dead boundary guards and fold modulo subsets made affine; collect relied-on relations."""
        self._prune_dead_loop_branches(sdfg)
        self._rewrite_modulo_over_range(sdfg, collect)

    @staticmethod
    def _provably_nonneg(x) -> bool:
        """Whether ``x`` simplifies to a concrete non-negative number."""
        s = symbolic.simplify(x)
        return as_basic(s).is_number and s >= 0

    @staticmethod
    def provably_nonneg_symbolic(x, facts: symbolic.Facts) -> bool:
        """Whether ``x >= 0`` holds under ``facts``, including floor/ceil over nonnegative bounds."""
        return symbolic.provably_nonnegative(x, facts)

    def _nonneg_assuming_large_modulus(self, x, m, offsets=frozenset()):
        """Prove ``x >= 0`` assuming ``m > peel_limit`` and offsets in ``[0, m - 1]``; return relied-on offsets or ``None``."""
        import sympy

        s = symbolic.simplify(x)
        if as_basic(s).is_number:
            return frozenset() if s >= 0 else None
        if not isinstance(m, sympy.Symbol):
            return None
        # Affine decomposition in m and each offset symbol; every coefficient numeric.
        coeffs: dict[Any, Any] = {}
        rem = s
        for sym in (m, *offsets):
            c = as_expr(s).coeff(sym, 1)
            if not required(c).is_number:
                return None  # nonlinear or a cross term (e.g. m*offset) -- cannot bound
            coeffs[sym] = c
            rem = rem - c * sym
        c0 = symbolic.simplify(rem)
        if not as_basic(c0).is_number:
            return None  # a free symbol we have no bound for remains
        # Fold each offset into the worst-case (C1*m + C0): a negative coefficient is
        # worst at o = m - 1 (contributing c*m - c, and needing o < m); a non-negative
        # one at o = 0. Record exactly the offsets whose lower extreme we relied on.
        C1 = coeffs[m]
        C0 = c0
        relied = set()
        for o in offsets:
            if coeffs[o] < 0:
                C1 += coeffs[o]
                C0 -= coeffs[o]
                relied.add(o)
        if not (C1.is_number and as_basic(C0).is_number):
            return None
        if C1 < 0:
            return None  # decreasing in m -> not bounded below as m grows
        if bool(C0 + C1 * (self.peel_limit + 1) >= 0):
            return frozenset(relied | ({m} if C0 + C1 < 0 else set()))
        return None

    def value_bounds(self, loop: LoopRegion, scoped: dict[str, Any]) -> tuple[Any, Any] | None:
        """``(lowest, highest)`` value of the variable of ``loop``: its start and end, swapped when it counts down;
        ``None`` when a bound or the direction is unknown."""
        start = loop_analysis.get_init_assignment(loop)
        end = loop_analysis.get_loop_end(loop)
        stride = loop_analysis.get_loop_stride(loop)
        if start is None or end is None or stride is None:
            return None
        first, last = (_retyped(_as_symbolic(bound), loop.sdfg, scoped) for bound in (start, end))
        if self._provably_nonneg(stride):
            return first, last
        return (last, first) if self._provably_nonneg(-stride) else None

    def _enclosing_loop_ranges(self, block) -> dict[Any, Any]:
        """``{loop_variable: value_bounds}`` for enclosing loops."""
        ranges: dict[Any, Any] = {}
        graph = block.parent_graph
        seen = set()
        while graph is not None and id(graph) not in seen:
            seen.add(id(graph))
            if isinstance(graph, LoopRegion) and graph.loop_variable:
                ranges.update(self._loop_own_ranges(graph))
            graph = graph.parent_graph
        return ranges

    @staticmethod
    def _modulo_operands(node):
        """``(arg, m)`` if ``node`` is a ``%`` modulo or recognized helper call, else ``None``."""
        import sympy

        if isinstance(node, sympy.Mod) and len(node.args) == 2:
            return node.args[0], node.args[1]
        name = node.func.__name__ if isinstance(node, sympy.Basic) else None
        if name in _MODULO_FUNC_NAMES and len(node.args) == 2:
            return node.args[0], node.args[1]
        return None

    @staticmethod
    def _modulo_nodes(expr) -> set:
        """Every modulo subexpression of ``expr`` in either spelling."""
        if not expr.args:
            return set()  # a bare symbol / number has no subexpression to search
        return {
            n
            for n in expr.atoms(sympy.Mod, sympy.Function)
            if isinstance(n, sympy.Mod) or n.func.__name__ in _MODULO_FUNC_NAMES
        }

    def _modulo_to_affine(self, mod, ranges: dict[Any, Any]):
        """Rewrite ``arg % m`` to affine ``(arg - t*m, relations)`` when one band covers ``arg`` over ``ranges``.

        ``relations`` holds relied-on ``offset < m`` facts; avoiding C's truncated ``%`` keeps negative or
        wrapped arguments floor-correct.
        """
        operands = self._modulo_operands(
            _unified(mod, *(b for bounds in ranges.values() if bounds is not None for b in bounds))
        )
        if operands is None:
            return None
        arg, m = operands
        # Wrap offsets lie in [0, m - 1]; exclude loop variables by name.
        not_offsets = {str(lv) for lv in ranges}
        not_offsets.add(str(m))
        offsets = frozenset(s for s in arg.free_symbols if str(s) not in not_offsets)
        # Affine arg reaches its extremes at the lowest and highest iterate, according to slope sign.
        lo = hi = arg
        for lv, bounds in ranges.items():
            iv = symbolic.free_symbol_like(arg, lv)
            if iv is None:
                continue
            if bounds is None:
                return None
            low, high = bounds
            a = as_expr(arg).coeff(iv, 1)
            rest = arg - a * iv
            if symbolic.free_symbol_like(a, lv) is not None or symbolic.free_symbol_like(rest, lv) is not None:
                return None  # not affine in this loop variable
            if self._provably_nonneg(a):
                lo, hi = lo.subs(iv, low), hi.subs(iv, high)
            elif self._provably_nonneg(-required(a)):
                lo, hi = lo.subs(iv, high), hi.subs(iv, low)
            else:
                return None  # indeterminate slope sign
        # Find band t with arg - t*m in [0, m-1]; bounded peels stay within peel_limit + 1.
        import sympy

        # C's % agrees with the floored band only for nonnegative arguments.
        first_band = 0 if isinstance(mod, symbolic.CMod) else -(self.peel_limit + 1)
        for t in range(first_band, self.peel_limit + 2):
            lo_relied = self._nonneg_assuming_large_modulus(lo - t * as_expr(m), m, offsets)
            if lo_relied is None:
                continue
            hi_relied = self._nonneg_assuming_large_modulus(as_expr(m) - 1 - (hi - t * as_expr(m)), m, offsets)
            if hi_relied is None:
                continue
            relied = lo_relied | hi_relied
            relations = frozenset(sympy.StrictLessThan(self.peel_limit if o == m else o, m) for o in relied)
            return arg - t * as_expr(m), relations
        return None

    def _loop_own_ranges(self, loop: LoopRegion) -> dict[Any, Any]:
        """``{loop_variable: value_bounds}`` for ``loop`` itself."""
        if not loop.loop_variable:
            return {}
        owner = loop.sdfg
        scoped = scopes.enclosing_region_symbols(loop, owner.symbols)
        scoped.update(loop.new_symbols(scoped))
        return {
            _retyped(symbolic.pystr_to_symbolic(loop.loop_variable), owner, scoped): self.value_bounds(loop, scoped)
        }

    def _affine_body_modulos(self, loop: LoopRegion, ranges: dict[Any, Any] | None = None):
        """Yield ``(mod, arg, m, a, b)`` for body modulos with affine argument ``a*ivar + b``."""
        if ranges is None:
            ranges = self._loop_own_ranges(loop)
        if not ranges:
            return
        ((ivar, _),) = ranges.items()
        for st in loop.states():
            for e in st.edges():
                if e.data is None:
                    continue
                for r in (e.data.subset, e.data.other_subset):
                    if not isinstance(r, subsets.Range):
                        continue
                    for rng in r.ranges:
                        for expr in rng:
                            if not isinstance(expr, sympy.Basic):
                                continue
                            for mod in self._modulo_nodes(expr):
                                operands = self._modulo_operands(mod)
                                if operands is None:
                                    continue
                                arg, m = operands
                                iv = symbolic.free_symbol_like(arg, ivar)
                                if iv is None:
                                    continue
                                a = as_expr(arg).coeff(iv, 1)
                                b = arg - a * iv
                                if (
                                    symbolic.free_symbol_like(a, ivar) is not None
                                    or symbolic.free_symbol_like(b, ivar) is not None
                                ):
                                    continue  # arg not affine in the loop variable
                                yield mod, arg, m, a, symbolic.simplify(b)

    @staticmethod
    def is_truncating_modulo(mod) -> bool:
        """Whether ``mod`` truncates toward zero (``CMod``/``c_mod``/``FtnMod``/``ftn_mod``), not floors."""
        name = mod.func.__name__ if isinstance(mod, sympy.Basic) else None
        return isinstance(mod, symbolic.CMod) or name in TRUNCATING_MODULO_NAMES

    def _has_wrapping_modulo(self, loop: LoopRegion) -> bool:
        """Whether a body modulo spans multiple bands over ``loop``."""
        ranges = self._loop_own_ranges(loop)
        for mod, _arg, _m, _a, _b in self._affine_body_modulos(loop, ranges):
            if self._modulo_to_affine(mod, ranges) is None:
                return True  # affine but genuinely wrapping
        return False

    def arg_may_be_negative(self, arg, ranges: dict[Any, Any]) -> bool:
        """Whether the affine modulo argument ``arg`` is not provably nonnegative over ``ranges``."""
        lo = arg
        for lv, bounds in ranges.items():
            iv = symbolic.free_symbol_like(arg, lv)
            if iv is None:
                continue
            if bounds is None:
                return True
            low, high = bounds
            a = as_expr(arg).coeff(iv, 1)
            rest = arg - a * iv
            if symbolic.free_symbol_like(a, lv) is not None or symbolic.free_symbol_like(rest, lv) is not None:
                return True
            if self._provably_nonneg(a):
                lo = lo.subs(iv, low)
            elif self._provably_nonneg(-required(a)):
                lo = lo.subs(iv, high)
            else:
                return True
        return not self._provably_nonneg(lo)

    def has_negative_truncating_wrap(self, loop: LoopRegion) -> bool:
        """Whether ``loop`` has a wrapping truncating modulo whose argument may be negative."""
        ranges = self._loop_own_ranges(loop)
        for mod, arg, _m, _a, _b in self._affine_body_modulos(loop, ranges):
            if not self.is_truncating_modulo(mod) or self._modulo_to_affine(mod, ranges) is not None:
                continue
            if self.arg_may_be_negative(arg, ranges):
                return True
        return False

    def needs_modulo_rewrite(self, loop: LoopRegion) -> bool:
        """Whether ``loop`` needs :class:`ModuloBandSplit`: a correctness peel for a negative truncating modulo, or a
        band split unblocking a loop ``LoopToMap`` refuses. A floored modulo emits ``py_mod``, correct at wraps."""
        if loop.pinned_by or not self._has_wrapping_modulo(loop):
            return False
        return self.has_negative_truncating_wrap(loop) or not loop_parallelizes(loop)

    def _modulo_split_points(self, loop: LoopRegion):
        """Candidate symbolic band-boundary split points ``(t*m - b)/a`` for wrapping body modulos."""
        ranges = self._loop_own_ranges(loop)
        if not ranges:
            return []
        ((ivar, bounds),) = ranges.items()
        if bounds is None:
            return []
        low, high = bounds
        points = []
        for _mod, _arg, m, a, b in self._affine_body_modulos(loop, ranges):
            if not (required(a).is_number and _is_zero(required(a) * a - 1)):
                continue  # |a| != 1: the crossing is not an exact integer in general
            for t in range(-(self.peel_limit + 1), self.peel_limit + 2):
                x = symbolic.pystr_to_symbolic(str(symbolic.simplify((t * as_expr(m) - b) / a)))  # emit spelling
                if symbolic.free_symbol_like(x, ivar) is not None:
                    continue
                # Drop x at/below the lowest iterate (empty/no-op before-segment) or above
                # the highest (empty after-segment) when that is PROVABLE; keep the rest.
                if self._provably_nonneg(low - x) or self._provably_nonneg(x - high - 1):
                    continue
                if x not in points:
                    points.append(x)
        return points

    def _best_modulo_peel_for(self, loop: LoopRegion, sdfg: SDFG):
        """Smallest ``(count, direction, relations, needs_fallback)`` peel that makes all body modulos affine, or ``None``.

        Runs even when the loop already maps only for a truncating modulo whose argument may be negative: peeling
        keeps its ``c_mod`` result exact. Floored ``Mod``/``py_mod`` loops that already map are left alone.
        Symbolic loops keep the original form behind the returned relations.
        """
        if not self.needs_modulo_rewrite(loop):
            return None
        start = loop_analysis.get_init_assignment(loop)
        # Smallest peel first (count ascending, single-side before both) so the
        # correctness fix touches as few iterations as possible.
        for count in range(1, self.peel_limit + 1):
            for direction in ("front", "back", "both"):
                segments = self._peel_segments(loop, count, direction)
                relations: set = set()
                if segments and self._folds_every_wrap(loop, segments, relations):
                    peeled = count * len(self._peel_sides(loop, count, direction))
                    distance = _as_symbolic(loop_analysis.get_loop_end(loop)) - _as_symbolic(start)
                    trip = symbolic.simplify(distance / loop_analysis.get_loop_stride(loop) + 1)
                    # Below a single peeled iteration the loop runs nothing, so only a fold's relation needs it.
                    needs_fallback = bool(relations) or peeled > 1
                    if not self._provably_nonneg(trip - peeled):
                        relations.add(sympy.LessThan(peeled, trip))
                    return count, direction, frozenset(relations), needs_fallback
        return None

    def _peel_segments(self, loop: LoopRegion, count: int, direction: str) -> list[tuple[str | None, str | None, bool]]:
        """``(init, condition, peeled)`` segments a peel would leave; raises-on-derive sides are skipped."""
        sides = self._peel_sides(loop, count, direction)
        init = condition = None
        values = []
        for begin in sides:
            peeling = LoopPeeling()
            peeling.count = count
            peeling.begin = begin
            try:
                iterations, side_init, side_condition = peeling.peel_plan(loop, loop.sdfg)
            except Exception:
                continue
            values.extend(value for _, value in iterations)
            init = side_init if side_init is not None else init
            condition = side_condition if side_condition is not None else condition
        if not values:
            return []
        segments: list[tuple[str | None, str | None, bool]] = [(init, condition, False)]
        if any(region is not loop for region in _loops_in(loop)):
            ivar = loop.loop_variable
            segments.extend((f"{ivar} = {value}", f"{ivar} <= {value}", True) for value in values)
        return segments

    def _folds_every_wrap(
        self, loop: LoopRegion, segments: list[tuple[str | None, str | None, bool]], collect: set | None = None
    ) -> bool:
        """Whether every segment folds all wrapping modulos after cleanup; collects relied-on relations."""
        for init, condition, peeled in segments:
            try:
                with self._as_segment(loop, init, condition) as clean:
                    clean(collect)
                    if any(
                        self._has_wrapping_modulo(region)
                        for region in _loops_in(loop)
                        if not (peeled and region is loop)
                    ):
                        return False
            except Exception:
                return False
        return True

    def _best_modulo_split_for(self, loop: LoopRegion, sdfg: SDFG):
        """``(x, condition_relations)`` for a band-crossing split folding all wrapping modulos, or ``None``. A loop that
        does not map is split only where a band then maps: ``c_mod`` is exact in a sequential loop."""
        if not self.needs_modulo_rewrite(loop):
            return None
        maps = loop_parallelizes(loop)
        for x in self._modulo_split_points(loop):
            plan = self._split_plan(loop.sdfg, loop, x, middle_singleton=False)
            if not plan:
                continue
            relations: set = set()  # the branch condition
            if not self._folds_every_wrap(loop, [(init, condition, False) for init, condition, _ in plan], relations):
                continue
            if maps or self._mappable_segments(sdfg, loop, x, middle_singleton=False, clamp=frozenset()):
                return x, frozenset(relations)
        return None

    def _rewrite_modulo_over_range(
        self, region: ControlFlowRegion, collect: set | None = None, saved: list[tuple[Any, list, list]] | None = None
    ):
        """Fold in-band modulo subsets to affine form, collecting relied-on relations and optional undo state."""
        import sympy

        for st in region.states():
            ranges = self._enclosing_loop_ranges(st)
            repl: dict[Any, Any] = {}
            for e in st.edges():
                if e.data is None:
                    continue
                for r in (e.data.subset, e.data.other_subset):
                    if not isinstance(r, subsets.Range):
                        continue
                    for rng in r.ranges:
                        for expr in rng:
                            if not isinstance(expr, sympy.Basic):
                                continue
                            for mod in self._modulo_nodes(expr):
                                if mod in repl:
                                    continue
                                result = self._modulo_to_affine(mod, ranges)
                                if result is not None:
                                    affine, relations = result
                                    repl[mod] = affine
                                    if collect is not None:
                                        collect.update(relations)
            replace_subset_expressions(st, repl, saved)

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Index-set split each stuck loop at a body-derived point; returns rewrite count or ``None``."""
        if self.peel_limit <= 0 or not all_loops(sdfg):
            return None
        before = {id(loop) for loop in all_loops(sdfg)}
        rewritten: list[LoopRegion] = []
        loops = _Surviving(sdfg)
        for loop in loops:
            found = self._best_split_for(loop, sdfg)
            if found is None:
                continue
            x, middle_singleton, guarded = found
            relations = self._split_range_relations(loop, x)
            if relations is None:
                continue
            self._specialize_index_set_split(
                sdfg, loop, x, relations, middle_singleton=middle_singleton, guarded=guarded
            )
            loops.changed()
            rewritten.append(loop)
        # Boundary peels are index-set splits at boundary points; wrapping modulos belong to ModuloBandSplit.
        return self._finish(sdfg, before, rewritten)

    def _finish(self, sdfg: SDFG, before: set[int], rewritten: list[LoopRegion]) -> int | None:
        """Report surviving rewritten loops to ``segments``, validate if requested, and return count or ``None``."""
        if rewritten and self._segments is not None:
            # Include new loops and rewritten loops that survive as segments.
            kept = {id(loop) for loop in rewritten}
            self._segments.extend(loop for loop in all_loops(sdfg) if id(loop) not in before or id(loop) in kept)
        if rewritten and self.validate:
            sdfg.validate()
        return len(rewritten) or None

    def _specialize_modulo_rewrite(self, sdfg: SDFG, loop: LoopRegion, rewrite, relations):
        """Apply ``rewrite`` directly or behind ``relations`` with the original loop as fallback."""
        if not relations:
            if rewrite(loop):
                self._clean_peeled_remainder(sdfg)
            return
        condition = " && ".join(sym2cpp(r) for r in sorted(relations, key=str))

        def _parallelize(par_loop, par_region, _owner):
            if rewrite(par_loop):
                self._clean_peeled_remainder(par_region)

        return specialize_loop_under_condition(loop, condition, _parallelize, sdfg)


class ModuloBandSplit(LoopPeelingPass):
    """Peel or band-split wrapping body modulos into floor-correct affine bands before lifting."""

    def apply_pass(self, sdfg: SDFG, _pipeline_results: dict[str, Any]) -> int | None:
        """Peel or band-split wrapping modulos, guarding symbolic splits with their fallback loop."""
        if self.peel_limit <= 0 or not all_loops(sdfg):
            return None
        before = {id(loop) for loop in all_loops(sdfg)}
        rewritten: list[LoopRegion] = []
        loops = _Surviving(sdfg)
        for loop in loops:
            best = self._best_modulo_peel_for(loop, sdfg)
            if best is not None:
                count, direction, relations, needs_fallback = best
                conditional = self._specialize_modulo_rewrite(
                    sdfg, loop, lambda target: self._peel_one_loop(sdfg, target, count, direction), relations
                )
                if conditional is not None and not needs_fallback:
                    conditional.remove_branch(conditional.branches[-1][1])
                loops.changed()
                rewritten.append(loop)
        # Only fires when a wrap survived the peel (constant offsets are handled there).
        loops = _Surviving(sdfg)
        for loop in loops:
            res = self._best_modulo_split_for(loop, sdfg)
            if res is not None:
                x, relations = res
                self._specialize_modulo_rewrite(
                    sdfg, loop, lambda target: self._split_loop_at(sdfg, target, x, middle_singleton=False), relations
                )
                loops.changed()
                rewritten.append(loop)
        return self._finish(sdfg, before, rewritten)
