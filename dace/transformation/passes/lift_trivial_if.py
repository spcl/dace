# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Simplification pass that removes ``ConditionalBlock`` nodes whose condition is provably constant."""

import ast
import itertools
import re
from functools import lru_cache
from typing import Any

import sympy

import dace
from dace import SDFG, ControlFlowRegion, symbolic
from dace.properties import CodeBlock
from dace.sdfg.sdfg import ConditionalBlock, forget_all_facts, memoize_facts
from dace.sdfg.state import BreakBlock, ContinueBlock, ReturnBlock, SymbolResolver
from dace.sdfg.type_inference import truncated_code
from dace.symbolic import (
    Facts,
    SymbolicType,
    int_ceil,
    int_floor,
    int_sqrt,
    integral_quotient,
    provably_nonnegative,
    pystr_to_symbolic,
)
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation
from dace.transformation.helpers import move_branch_cfg_up_discard_conditions


@lru_cache(maxsize=16384, typed=True)
def _trivial_cond_check_cached(code_string: str, val: bool) -> bool:
    """Whether ``code_string`` provably reduces to the constant ``val``.

    A pure function of the condition string, so its sympy-heavy evaluation is memoized across the many
    conditionals that share a guard and -- because the cache is module-level, not per-instance -- across
    the ``FixedPointPipeline``'s repeated ``LiftTrivialIf`` re-invocations (a fresh pass instance each
    time). ``typed=True`` per the codebase rule. The language gate lives in the calling method.
    """
    # Primary: pystr_to_symbolic already handles Python and/or/not and comparison operators. We require
    # a concrete literal back -- bool() of an unevaluated sympy expression (e.g. ``A[0]`` -> Function(0))
    # is truthy, which would mis-classify dynamic conditions as trivial.
    try:
        expr = symbolic.pystr_to_symbolic(code_string)
        result = symbolic.evaluate(expr, symbols={})
        if isinstance(result, (bool, int, sympy.Integer)) or result in (sympy.true, sympy.false):
            return bool(result) is val
    except Exception:
        pass

    # Fallback: Some SDFGs (e.g. Fortran frontend) produce nested comparisons like ``(a == 1) == 0`` that
    # sympy refuses to compare bool against an int. Try as best effort to rewrite boolean ops/literals to
    # arithmetic over 0/1 and let SymExpr.simplify reduce it.
    try:
        tokens = re.split(r"(\s+|[()\[\]])", code_string)
        replacements = {"True": "1", "False": "0", "and": "*", "or": "+"}
        rewritten = " ".join(replacements.get(t.strip(), t.strip()) for t in tokens).strip()
        # Cheap screen before the sledgehammer. ``evaluate`` below only ever returns a verdict for a
        # symbol-FREE expression, and ``sympy.simplify`` of a relational routes through
        # ``equals``/``is_constant``, which samples numerically via mpmath PSLQ -- on CLOUDSC that is
        # seconds spent proving that ``zqx_index_9 < yrecldp_rlmin`` is not a constant, once per
        # truth value per distinct guard. ``expand`` settles the cancellations an SDFG guard can
        # actually contain (polynomials over integer symbols, which sympy's own constructors already
        # fold most of) for a fraction of the cost; whatever it leaves holding a free symbol cannot
        # come back a literal, so there is nothing for the expensive path to find.
        if sympy.expand(symbolic.pystr_to_symbolic(rewritten)).free_symbols:
            return False
        simplified = dace.symbolic.SymExpr(rewritten).simplify()
        # symstr, not sympy's printer: this string is re-parsed by SymExpr, so it must stay in
        # DaCe's own vocabulary -- and sympy raises outright on int_floor/int_ceil, which the
        # bare ``except`` below would silently turn into "not a trivial condition".
        result = symbolic.evaluate(dace.symbolic.SymExpr(symbolic.symstr(simplified)), symbols={})
        if isinstance(result, (bool, int, sympy.Integer)) or result in (sympy.true, sympy.false):
            return bool(result) is val
    except Exception:
        pass
    return False


def _is_conjunction(expr) -> bool:
    # ``pystr_to_symbolic`` yields dace's own conjunction operator (whose ``func`` is named ``AND``), not ``sympy.And``.
    return isinstance(expr, sympy.And) or (isinstance(expr, sympy.Basic) and expr.func.__name__ == "AND")


def _flatten_conjuncts(expr) -> list:
    """All conjuncts of a (possibly nested) conjunction, flattened: conditional fusion nests its cartesian product as
    ``((c1 and c2) and c3)``, and an atom and its negation meet at any depth."""
    if not _is_conjunction(expr):
        return [expr]
    return [atom for arg in expr.args for atom in _flatten_conjuncts(arg)]


def contradiction(expr) -> bool:
    """Whether ``expr`` is a conjunction holding an atom and its negation, the ``c and not c`` of conditional fusion's
    cartesian product for identical guards. False with free symbols too."""
    if not _is_conjunction(expr):
        return False
    conjuncts = _flatten_conjuncts(expr)
    return any(sympy.Not(ci) == cj for i, ci in enumerate(conjuncts) for j, cj in enumerate(conjuncts) if i != j)


def is_inexact(name: str, sdfg: SDFG) -> bool:
    """Whether ``name`` is a floating-point or complex symbol or data container of ``sdfg``."""
    if name in sdfg.arrays:
        dtype = sdfg.arrays[name].dtype
    else:
        dtype = sdfg.symbols.get(name)
    return dtype is not None and dtype.as_numpy_dtype().kind in "fc"


def constant_truth(code: CodeBlock, sdfg: SDFG) -> bool | None:
    """The truth value ``code`` has wherever it is evaluated, or ``None`` when that takes knowing where.

    The one guard-folding prover of ``DeadStateElimination`` and ``LiftTrivialIf``; the latter adds what holds at one
    position (the iteration ranges and facts around a conditional).

    :param code: A branch or interstate-edge condition.
    :param sdfg: The SDFG whose arrays the condition names: a non-optional array is never ``None``.
    :returns: ``True`` or ``False`` when the condition is decided, else ``None``.
    """
    if code.language != dace.dtypes.Language.Python:
        return None
    # Symbolic names stand for finite integers, so comparisons of floating-point data fold wrongly: ``x == -inf``
    # reads as False and ``x != x``, the NaN test, too. Such a condition is decided at run time only.
    if any(is_inexact(name, sdfg) for name in code.get_free_symbols()):
        return None
    text = truncated_code(code.as_string, sdfg)
    if _trivial_cond_check_cached(text, True):
        return True
    if _trivial_cond_check_cached(text, False):
        return False
    try:
        expr = symbolic.pystr_to_symbolic(text)
    except Exception:
        return None
    if contradiction(expr):
        return False
    # The parser hands back NON-EVALUATING AND/OR nodes; fold literal arms first, else a condition such as AND(False,
    # x) never reads as constant (cloudsc's spliced boundary segment kept a dead branch with out-of-bounds memlets).
    expr = symbolic.evaluate_optional_arrays(symbolic.refold_booleans(expr), sdfg)
    if expr == True or expr == sympy.Not(sympy.logic.boolalg.BooleanFalse(), evaluate=False):  # noqa: E712
        return True
    if expr == False or expr == sympy.Not(sympy.logic.boolalg.BooleanTrue(), evaluate=False):  # noqa: E712
        return False
    return None


def relaxed_bounds(bound, clamp: type) -> list:
    """``bound`` and the bounds past it that drop a ``clamp`` (``Min`` for an upper bound, ``Max`` for a lower one).

    Dropping an argument of the clamp only widens the range, which holds wherever the clamp enters with a coefficient
    of 1, the form an index-set split writes (``i < min(x, N)``).
    """
    clamps = [c for c in bound.atoms(clamp) if not (bound - c).has(c)]
    return [bound, *(bound.subs(c, argument) for c in clamps for argument in c.args)]


def guard_crossing(
    expr: SymbolicType | str, var: str, bound: SymbolicType | str, strict: bool, facts: Facts
) -> SymbolicType | None:
    """First integer ``var`` where an increasing ``expr`` crosses ``bound``, or ``None`` for other shapes."""
    difference = sympy.expand(pystr_to_symbolic(expr) - pystr_to_symbolic(bound))
    symbol = next((s for s in difference.free_symbols if str(s) == var), None)
    if symbol is None or not difference.is_polynomial(symbol):
        return None
    poly = sympy.Poly(difference, symbol)
    coeffs = poly.all_coeffs()
    if poly.degree() == 1 and coeffs[0].is_number and coeffs[0] > 0:
        numerator, denominator = sympy.fraction(sympy.together(-coeffs[1] / coeffs[0]))
        if not (denominator.is_integer and denominator.is_number and denominator > 0):
            return None
        # The runtime rounds like C division, which is the ceiling / floor only for a nonnegative numerator. A shifted
        # guard (``(i + 1) * 4 < N``, an origin-normalized loop) has ``N - 4``: round ``N - 4 + 4k`` and take ``k`` back.
        constant = numerator.as_coeff_Add()[0]
        lift = int_ceil_number(-constant, denominator) if constant.is_integer and constant < 0 else 0
        if not provably_nonnegative(numerator + lift * denominator, facts):
            return None
        shifted = numerator + lift * denominator
        crossing = int_ceil(shifted, denominator) if strict else int_floor(shifted, denominator) + 1
        return crossing - lift
    if (
        poly.degree() == 2
        and coeffs[0] == 1
        and coeffs[1].is_integer
        and coeffs[1].is_number
        and coeffs[1] % 2 == 0
        and coeffs[1] >= 0
    ):
        # ``(var + s)**2 + d``, increasing for ``var >= 0``: ``var + s`` crosses where ``var**2 + d`` would
        shift = coeffs[1] / 2
        square = shift**2 - coeffs[2]
        if not integral_quotient(square):
            return None
        return (int_sqrt(square - 1) + 1 if strict else int_sqrt(square) + 1) - shift
    return None


def int_ceil_number(numerator: sympy.Integer, denominator: sympy.Integer) -> int:
    """``ceil(numerator / denominator)`` of two numbers, ``denominator > 0``."""
    return -((-int(numerator)) // int(denominator))


@transformation.explicit_cf_compatible
class LiftTrivialIf(ppl.Pass):
    """Remove ``ConditionalBlock`` nodes whose condition is provably constant.

    A condition is provably constant if it evaluates to a literal (e.g. ``1 < 2``), or if it is a comparison or
    its negation that the facts at the conditional decide (e.g. ``i == 0`` inside a loop over ``[2, N-1]``).

    Handles two shapes: a single-branch ``if`` (drop or replace with an empty
    branch depending on the truth value) and an ``if/else`` pair (drop the side
    that is unreachable). Runs to a fixed point at each region level and recurses
    into nested SDFGs.
    """

    #: Resolves the facts of every guard until a removal, inside ``apply_pass``; ``None`` outside it
    resolver: SymbolResolver | None = None
    #: Whether ``apply_pass`` is running, which sees every change to the graph it asks about
    keeps_resolver: bool = False

    def facts_at(self, cfb: ConditionalBlock) -> symbolic.Facts:
        if not self.keeps_resolver:
            return SymbolResolver().facts_at(cfb)
        if self.resolver is None:
            self.resolver = SymbolResolver()
        return self.resolver.facts_at(cfb)

    def forget(self, graph: ControlFlowRegion | SDFG) -> None:
        """Drop what was derived of ``graph``, after a removal: it may have held interstate assignments."""
        forget_all_facts(graph)
        self.resolver = None

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.CFG | ppl.Modifies.States

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        # Re-run only when the number of control-flow blocks changed -- a ConditionalBlock added or
        # removed, or a loop peel that shifts an enclosing iteration range and can make a boundary
        # guard newly trivial. Interstate-edge content changes (conditions/assignments) never create
        # or destroy a conditional, so reacting to them only re-scanned the SDFG for no new work.
        return bool(modified & ppl.Modifies.States)

    def depends_on(self):
        return []

    @staticmethod
    def _repair_moved_nested_sdfg_refs(block) -> None:
        """Repair the nested-SDFG parent pointers left dangling when a branch body is deep-copied up
        into its parent CFG. ``ControlFlowRegion.add_node`` already fixed every moved control-flow
        block's ``parent_graph``/``sdfg``; only the ``NestedSDFG`` dataflow nodes are left over --
        deep-copy could not resolve the enclosing SDFG because it sits outside the copied subtree.
        Scoped to the moved ``block``, never the whole SDFG.
        """
        if isinstance(block, dace.SDFGState):
            states = [block]
        elif isinstance(block, (ReturnBlock, ContinueBlock, BreakBlock)):
            states = []
        else:
            states = block.states()
        for state in states:
            for node in state.nodes():
                if isinstance(node, dace.nodes.NestedSDFG) and node.sdfg is not None:
                    node.sdfg.parent = state
                    node.sdfg.parent_sdfg = state.sdfg
                    node.sdfg.parent_nsdfg_node = node

    def _trivially_true(self, code: CodeBlock, cfb: ConditionalBlock) -> bool:
        if constant_truth(code, cfb.sdfg) is True:
            return True
        return self._range_verdict(code, cfb) == "true" or self.facts_verdict(code, cfb) is symbolic.Truth.TRUE

    def _trivially_false(self, code: CodeBlock, cfb: ConditionalBlock) -> bool:
        if constant_truth(code, cfb.sdfg) is False:
            return True
        return self._range_verdict(code, cfb) == "false" or self.facts_verdict(code, cfb) is symbolic.Truth.FALSE

    def decided(self, code: CodeBlock, cfb: ConditionalBlock) -> bool | None:
        """``True`` when :meth:`_trivially_true` holds, else ``False`` when :meth:`_trivially_false` does, else
        ``None``: their checks run once each."""
        constant = constant_truth(code, cfb.sdfg)
        if constant is True:
            return True
        ranged = self._range_verdict(code, cfb)
        if ranged == "true":
            return True
        truth = self.facts_verdict(code, cfb)
        if truth is symbolic.Truth.TRUE:
            return True
        if constant is False or ranged == "false" or truth is symbolic.Truth.FALSE:
            return False
        return None

    def facts_verdict(self, code: CodeBlock, cfb: ConditionalBlock) -> symbolic.Truth:
        """Whether a comparison guard (or its negation) holds under the facts at ``cfb``."""
        if code is None or code.language != dace.dtypes.Language.Python:
            return symbolic.Truth.UNKNOWN
        try:
            condition = symbolic.pystr_to_symbolic(truncated_code(code.as_string, cfb.sdfg))
        except Exception:
            return symbolic.Truth.UNKNOWN
        negated = isinstance(condition, sympy.Not)
        relation = symbolic.comparison_relation(condition.args[0] if negated else condition)
        if relation is None:
            return symbolic.Truth.UNKNOWN
        truth = symbolic.ask(relation, self.facts_at(cfb))
        if negated and truth is not symbolic.Truth.UNKNOWN:
            return symbolic.Truth.FALSE if truth is symbolic.Truth.TRUE else symbolic.Truth.TRUE
        return truth

    def _loop_iter_ranges(self, cfb: ConditionalBlock, names: set[str]) -> dict[str, tuple | None]:
        """The inclusive ``(low, high)`` range of every ``LoopRegion`` iterator in ``names`` at ``cfb``, ``None`` for one
        whose range says nothing there. The innermost loop binding a name decides, and a nested SDFG binds its own."""
        from dace.sdfg.state import LoopRegion
        from dace.transformation.passes.analysis import loop_analysis

        ranges: dict[str, tuple | None] = {}
        graph = cfb.parent_graph
        while graph is not None and graph is not cfb.sdfg:
            if isinstance(graph, LoopRegion) and graph.loop_variable in names and graph.loop_variable not in ranges:
                ranges[graph.loop_variable] = None
                start = loop_analysis.get_init_assignment(graph)
                end = loop_analysis.get_loop_end(graph)
                step = loop_analysis.get_loop_stride(graph)
                # The body of an inverted loop runs once before its condition holds.
                if None not in (start, end, step) and not graph.inverted:
                    if loop_analysis.range_holds(graph, (start, end, step), graph.sdfg):
                        ranges[graph.loop_variable] = (start, end) if step.is_positive else (end, start)
            graph = graph.parent_graph
        return ranges

    @staticmethod
    def _cmp_verdict(opname: str, c, start, end, facts: symbolic.Facts) -> str:
        """Whether ``i <opname> c`` is ``'true'`` / ``'false'`` for every ``i`` in
        ``[start, end]``, or ``'unknown'`` when the bounds are too symbolic to
        decide. ``c``, ``start`` and ``end`` are symbolic; a verdict is only
        returned when the deciding difference reduces to a concrete number."""

        def num(x):
            s = symbolic.simplify(x, facts)
            return s if s.is_number else None

        def pos(x):  # provably x > 0
            n = num(x)
            return n is not None and n > 0

        def nonneg(x):  # provably x >= 0
            n = num(x)
            return n is not None and n >= 0

        def single_point(x_lo, x_hi, target):  # provably start == end == target
            return nonneg(x_hi - x_lo) and not pos(x_hi - x_lo) and num(x_lo - target) == 0

        if opname == "Eq":  # i == c
            if pos(start - c) or pos(c - end):
                return "false"
            if single_point(start, end, c):
                return "true"
        elif opname == "NotEq":  # i != c
            if pos(start - c) or pos(c - end):
                return "true"
            if single_point(start, end, c):
                return "false"
        elif opname == "Lt":  # i < c
            if pos(c - end):
                return "true"
            if nonneg(start - c):
                return "false"
        elif opname == "LtE":  # i <= c
            if nonneg(c - end):
                return "true"
            if pos(start - c):
                return "false"
        elif opname == "Gt":  # i > c
            if pos(start - c):
                return "true"
            if nonneg(c - end):
                return "false"
        elif opname == "GtE":  # i >= c
            if nonneg(start - c):
                return "true"
            if pos(c - end):
                return "false"
        return "unknown"

    def _range_verdict(self, code: CodeBlock, cfb: ConditionalBlock) -> str:
        """Whether guard ``code`` is a tautology (``'true'``) or contradiction
        (``'false'``) over an enclosing loop's iteration range, else ``'unknown'``.
        Recognizes ``ivar <cmp> C`` / ``C <cmp> ivar`` (with a loop-invariant ``C``)
        and ``not(<compare>)``, matching the compared variable to the enclosing
        ``LoopRegion`` whose iterator it is."""
        if code is None or code.language != dace.dtypes.Language.Python:
            return "unknown"
        try:
            node = ast.parse(truncated_code(code.as_string, cfb.sdfg)).body[0]
        except (SyntaxError, IndexError, TypeError):
            return "unknown"
        names = {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}
        ivar_to_range = {iv: bounds for iv, bounds in self._loop_iter_ranges(cfb, names).items() if bounds is not None}
        if not ivar_to_range:
            return "unknown"
        if isinstance(node, ast.Expr):
            node = node.value
        negate = isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
        if negate:
            node = node.operand
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            return "unknown"
        left, op, right = node.left, node.ops[0], node.comparators[0]
        opname = type(op).__name__

        def name_of(n):
            return n.id if isinstance(n, ast.Name) else None

        def ivar_in(n):
            names = {sub.id for sub in ast.walk(n) if isinstance(sub, ast.Name)} & ivar_to_range.keys()
            return next(iter(names)) if len(names) == 1 else None

        lvar, rvar = ivar_in(left), ivar_in(right)
        if lvar and not rvar:
            ivar, varying, other = lvar, left, right
        elif rvar and not lvar:
            ivar, varying, other = rvar, right, left
            opname = {"Lt": "Gt", "LtE": "GtE", "Gt": "Lt", "GtE": "LtE"}.get(opname, opname)
        else:
            return "unknown"
        try:
            c = symbolic.pystr_to_symbolic(ast.unparse(other))
            if name_of(varying) != ivar:
                # An increasing guard ``g(i) < c`` is ``i < x`` at its crossing ``x`` (``i * 8192 < N``, ``i * i < N``
                # over ``i >= 0``): the bare comparison the split that put ``x`` into the loop bounds decides.
                if opname not in ("Lt", "LtE", "Gt", "GtE") or not symbolic.provably_nonnegative(
                    ivar_to_range[ivar][0], cfb.sdfg.facts()
                ):
                    return "unknown"
                c = guard_crossing(
                    ast.unparse(varying), ivar, c, strict=opname in ("Lt", "GtE"), facts=self.facts_at(cfb)
                )
                if c is None:
                    return "unknown"
                opname = {"Lt": "Lt", "LtE": "Lt", "Gt": "GtE", "GtE": "GtE"}[opname]
        except Exception:
            return "unknown"
        if symbolic.pystr_to_symbolic(ivar) in c.free_symbols:
            return "unknown"  # C must be loop-invariant
        start, end = ivar_to_range[ivar]
        facts = cfb.sdfg.facts()
        # A wider range answers for the iterations inside it, so each argument of a clamp may stand in for the clamp.
        verdict = "unknown"
        for low, high in itertools.product(relaxed_bounds(start, sympy.Max), relaxed_bounds(end, sympy.Min)):
            verdict = self._cmp_verdict(opname, c, low, high, facts)
            if verdict != "unknown":
                break
        if negate and verdict != "unknown":
            verdict = "false" if verdict == "true" else "true"
        return verdict

    def dead_branch(self, cond: CodeBlock | None, cfb: ConditionalBlock) -> bool:
        """Whether a branch of ``cfb`` guarded by ``cond`` can never run: a condition that is false (statically or over
        the enclosing loop ranges) or a contradiction such as ``c and not c``. An else branch (``None``) always can."""
        return cond is not None and self._trivially_false(cond, cfb)

    def taken_branch(self, cfb: ConditionalBlock) -> tuple[bool, ControlFlowRegion | None]:
        """Whether the conditions of an ``if`` or ``if/else`` decide which of its branches runs.

        :param cfb: A conditional with one branch, two of which at most one has a condition, or a chain whose first
                    arm always holds.
        :returns: ``(True, branch)`` when ``branch`` always runs and the other never does, ``(True, None)`` when no
                  branch ever runs, and ``(False, None)`` when the conditions are not decided (or ``cfb`` has another
                  shape).
        """
        branches = cfb.branches
        # The first arm of a chain that always holds runs, and no later arm ever does
        first_cond, first_cfg = branches[0]
        if len(branches) > 1 and first_cond is not None and self._trivially_true(first_cond, cfb):
            return True, first_cfg
        if len(branches) == 1:
            cond, cfg = branches[0]
            decided = self.decided(cond, cfb)
            if decided is not None:
                return True, cfg if decided else None
        elif len(branches) == 2:
            (cond1, cfg1), (cond2, cfg2) = branches
            # Either one of them must be none
            if cond1 is not None and cond2 is not None:
                return False, None
            (not_none_cond, not_none_cfg), none_cfg = (
                ((cond1, cfg1), cfg2) if cond1 is not None else ((cond2, cfg2), cfg1)
            )
            decided = self.decided(not_none_cond, cfb)
            if decided is not None:
                return True, not_none_cfg if decided else none_cfg
        return False, None

    def _detect_and_remove_top_level_trivial_ifs(self, graph: ControlFlowRegion | SDFG) -> int:
        """Process the conditionals directly in ``graph`` (one level, no recursion).

        :param graph: Region or SDFG whose top-level conditionals are simplified.
        :returns: Number of branches/conditionals removed.
        """
        # Ordered, not a set: a set of blocks iterates by address, so the splice order -- and the labels the moved
        # blocks are made unique with -- changed from run to run.
        cfb_to_rm_cfg_to_keep: dict[tuple[ConditionalBlock, ControlFlowRegion], None] = {}
        rmed_count = 0
        for cfb in graph.nodes():
            if isinstance(cfb, ConditionalBlock):
                # Longer if/elif/.../else chains (beyond the simple if and
                # if-else the cases below handle): drop branches that can
                # never hold -- a literal-false condition or a contradiction
                # such as ``c and not c``. A branch that never executes is
                # value-preserving to remove, and this collapses the
                # cartesian product a conditional-fusion emits for identical
                # guards back to the minimal chain. A chain with an else stops at
                # if-else, which the cases below handle; one without an else (an
                # ``if/elif`` ``NormalizeGuards`` flattened) stops at one arm.
                floor = 2 if any(cnd is None for cnd, _ in cfb.branches) else 1
                if len(cfb.branches) > floor:
                    for cnd, cfg in list(cfb.branches):
                        if len(cfb.branches) <= floor:
                            break
                        if self.dead_branch(cnd, cfb):
                            cfb.remove_branch(cfg)
                            self.forget(graph)
                            rmed_count += 1

                # Supported variants:
                # 1. if (cond) where cond is always true (its body is lifted) or always false (nothing is)
                # 2. if (cond) else (), where cond is always true or always false (the taken side is lifted)
                decided, taken = self.taken_branch(cfb)
                if not decided:
                    continue
                if taken is None:
                    taken = ControlFlowRegion(label=f"empty_cfg_of_{cfb.label}", sdfg=cfb.sdfg, parent=cfb)
                    taken.add_state(label="empty_placholder", is_start_block=True)
                    cfb.add_branch(condition=None, branch=taken)
                    self.forget(graph)
                cfb_to_rm_cfg_to_keep[(cfb, taken)] = None

        for cfb, cfg in cfb_to_rm_cfg_to_keep:
            existing = {n.label for n in graph.nodes()}
            before = {id(n) for n in graph.nodes()}
            move_branch_cfg_up_discard_conditions(cfb, cfg)
            self.forget(graph)
            assert cfb not in graph.nodes()
            # Bookkeep only the spliced-in subtree, not the whole SDFG -- the old whole-SDFG walk here
            # ran once per control-flow block and was quadratic (on CLOUDSC ~10s of a 15s run).
            # ``add_node`` already set parent_graph/sdfg on every moved control-flow block; the branch
            # body is deep-copied, so relabel just the new top-level blocks against ``graph`` (their
            # internal labels are region-scoped and already unique) and repair the dangling
            # nested-SDFG parent pointers.
            for moved in [n for n in graph.nodes() if id(n) not in before]:
                if moved.label in existing:
                    moved.label = dace.utils.find_new_name(moved.label, existing)
                existing.add(moved.label)
                self._repair_moved_nested_sdfg_refs(moved)
            rmed_count += 1

        return rmed_count

    def _detect_trivial_ifs_and_rm_cfg(self, graph: ControlFlowRegion | SDFG) -> int:
        """Simplify trivial conditionals in ``graph`` and all blocks nested below it.

        :param graph: Region or SDFG to simplify recursively.
        :returns: Total number of branches/conditionals removed.
        """
        # Removing a conditional can expose a new trivial one at top level, so iterate to a fixed point.
        rmed_count = self._detect_and_remove_top_level_trivial_ifs(graph)
        local_rmed_count = rmed_count
        while local_rmed_count > 0:
            local_rmed_count = self._detect_and_remove_top_level_trivial_ifs(graph)
            rmed_count += local_rmed_count

        # Descend one more level into the nested control flow blocks.
        for node in graph.all_control_flow_blocks():
            local_rmed_count = self._detect_and_remove_top_level_trivial_ifs(node)
            rmed_count += local_rmed_count

        # Recurse in to nSDFGs
        for state in graph.states():
            for node in state.nodes():
                if isinstance(node, dace.nodes.NestedSDFG):
                    rmed_count += self._detect_trivial_ifs_and_rm_cfg(node.sdfg)

        return rmed_count

    def lift_in_region(self, region, recursive: bool = True) -> int:
        """Scoped entry point: collapse decidable conditionals inside ``region`` -- recursively by
        default, one level only with ``recursive=False`` -- without walking the whole SDFG. For a
        caller that just made a guard constant (TrivialLoopElimination substituting the iterator
        into a spliced single-trip body) and wants the cleanup local to what it touched.

        :param region: The control flow region to simplify in place.
        :param recursive: Also descend into nested regions and SDFGs.
        :returns: Number of branches/conditionals removed.
        """
        if recursive:
            return self._detect_trivial_ifs_and_rm_cfg(region)
        return self._detect_and_remove_top_level_trivial_ifs(region)

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, int] | None:
        """Collapse every statically-decidable conditional in ``sdfg`` into its taken branch.

        :param sdfg: The SDFG to simplify in place.
        :param pipeline_results: Results of prior passes in the pipeline (unused).
        :returns: ``{'lifted_conditionals': <removed>}``, or ``None`` if nothing was removed. Labeling and
                  nested-SDFG parent bookkeeping are done incrementally per splice, scoped to the moved
                  subtree, so a no-op invocation touches nothing and a ``FixedPointPipeline`` converges.
        """
        # Every decided guard resolves the facts at its conditional, whose SDFG-wide part (``SDFG.facts()``) only a
        # removal changes: share it between guards, drop it at every removal.
        self.keeps_resolver = True
        try:
            with memoize_facts(sdfg):
                rmed_count = self._detect_trivial_ifs_and_rm_cfg(sdfg)
        finally:
            self.keeps_resolver, self.resolver = False, None
        if not rmed_count:
            return None
        # ``add_node`` / ``remove_node`` / ``remove_branch`` keep the CFG list exact per splice, and the
        # parent references were repaired per splice too: nothing left to rebuild.
        return {"lifted_conditionals": rmed_count}
