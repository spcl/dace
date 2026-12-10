# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fold what a sign premise decides in tasklet code.

A value ``x`` known to be nonnegative makes ``abs(x)`` and ``max(c, x)`` (``c <= 0``) equal to ``x``, ``min(c, x)``
equal to ``c``, and decides ``x >= 0`` and ``x < 0``; a positive ``x`` also decides ``x > 0``, ``x <= 0``, ``x == 0``
and ``x != 0``. The domain test that guards a ``sqrt``, ``log`` or division is such a test, and a select on a decided
test keeps one side.

A value is known nonnegative or positive when a recorded ``NONNEGATIVE``, ``POSITIVE`` or ``BOUNDED`` premise says
so at the tasklet's state: declared on entry for inputs the program never writes before it, or inferred by
:func:`~dace.transformation.passes.analysis.infer_premises.infer_sign_facts` for transients the program computes
(a clip at zero, a square). The lookup is the CPF transfer: entry facts killed by a write, joined by intersection,
dropped at loop headers, translated into nested SDFGs.
"""

import ast
from typing import Any, NamedTuple

from dace import SDFG, dtypes, symbolic
from dace.frontend.python import astutils
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.symbolic_facts import PremiseKind, PremiseSource
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.analysis import array_facts
from dace.transformation.passes.analysis.infer_premises import SIGN_ORIGIN, infer_sign_facts

ABS = frozenset({"abs", "fabs", "np.abs", "numpy.abs", "np.absolute", "math.fabs"})
MAX = frozenset({"max", "fmax", "np.maximum", "numpy.maximum"})
MIN = frozenset({"min", "fmin", "np.minimum", "numpy.minimum"})

#: What a folded tasklet's enclosing map states, for a CPF reader: the premise and where it comes from.
SIGN_HINT = "sign premise: {names} {relation} 0 ({provenance}) folds {count} abs/clip/sign test(s) in {label}"


class Signs(NamedTuple):
    """The names a piece of code reads that are nonnegative (positive ones included) and positive."""

    nonneg: frozenset[str]
    pos: frozenset[str]


def constant(expr: ast.AST) -> float | None:
    """The value of a numeric literal, a negated one included."""
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.USub, ast.UAdd)):
        value = constant(expr.operand)
        return None if value is None else (-value if isinstance(expr.op, ast.USub) else value)
    if isinstance(expr, ast.Constant) and isinstance(expr.value, (int, float)) and not isinstance(expr.value, bool):
        return float(expr.value)
    return None


def named(expr: ast.AST, names: frozenset[str]) -> bool:
    if isinstance(expr, ast.Subscript):
        expr = expr.value
    return isinstance(expr, ast.Name) and expr.id in names


def positive(expr: ast.AST, signs: Signs) -> bool:
    """Whether ``expr`` is a positive literal or name, the sum of a positive and a nonnegative value, or a ``max`` of
    a positive one; products and quotients are left out, as they underflow to zero."""
    value = constant(expr)
    if value is not None:
        return value > 0
    if named(expr, signs.pos):
        return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return (positive(expr.left, signs) and nonnegative(expr.right, signs)) or (
            positive(expr.right, signs) and nonnegative(expr.left, signs)
        )
    if isinstance(expr, ast.IfExp):
        return positive(expr.body, signs) and positive(expr.orelse, signs)
    if isinstance(expr, ast.Call) and expr.args:
        name = astutils.unparse(expr.func)
        verdicts = [positive(a, signs) for a in expr.args]
        return (name in MAX and any(verdicts)) or (name in MIN and all(verdicts))
    return False


def nonnegative(expr: ast.AST, signs: Signs) -> bool:
    if array_facts.nonnegative_expr(expr, set(signs.nonneg)) or positive(expr, signs):
        return True
    return isinstance(expr, ast.Call) and astutils.unparse(expr.func) in ABS


#: ``x <op> 0`` decided by ``x >= 0`` (first) and by ``x > 0`` (second); None leaves it.
DECIDED = {
    ast.GtE: (True, True),
    ast.Lt: (False, False),
    ast.Gt: (None, True),
    ast.LtE: (None, False),
    ast.NotEq: (None, True),
    ast.Eq: (None, False),
}

#: ``0 <op> x`` as ``x <mirror> 0``.
MIRROR = {ast.GtE: ast.LtE, ast.LtE: ast.GtE, ast.Gt: ast.Lt, ast.Lt: ast.Gt, ast.Eq: ast.Eq, ast.NotEq: ast.NotEq}


class SignFold(ast.NodeTransformer):
    """Fold the calls and tests ``signs`` decide (module docstring); ``count`` is the number folded."""

    def __init__(self, signs: Signs):
        self.signs = signs
        self.count = 0

    def folded(self, node: ast.AST) -> ast.AST:
        self.count += 1
        return node

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        name = astutils.unparse(node.func)
        if name in ABS and len(node.args) == 1 and nonnegative(node.args[0], self.signs):
            return self.folded(node.args[0])
        if (name in MAX or name in MIN) and len(node.args) == 2:
            for bound, value in (node.args, node.args[::-1]):
                limit = constant(bound)
                if limit is not None and limit <= 0 and nonnegative(value, self.signs):
                    return self.folded(value if name in MAX else bound)
        return node

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if len(node.ops) != 1 or type(node.ops[0]) not in MIRROR:
            return node
        op, left, right = type(node.ops[0]), node.left, node.comparators[0]
        if constant(left) == 0:
            op, left, right = MIRROR[op], right, left
        if constant(right) != 0:
            return node
        when_nonneg, when_pos = DECIDED[op]
        if when_pos is not None and positive(left, self.signs):
            return self.folded(ast.Constant(when_pos))
        if when_nonneg is not None and nonnegative(left, self.signs):
            return self.folded(ast.Constant(when_nonneg))
        return node

    def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
            return node.body if node.test.value else node.orelse
        return node

    def visit_If(self, node: ast.If) -> Any:
        self.generic_visit(node)
        if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
            return (node.body if node.test.value else node.orelse) or ast.Pass()
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Not) and isinstance(node.operand, ast.Constant):
            return ast.Constant(not node.operand.value)
        return node

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        self.generic_visit(node)
        neutral = isinstance(node.op, ast.And)
        if any(isinstance(v, ast.Constant) and v.value is (not neutral) for v in node.values):
            return ast.Constant(not neutral)
        values = [v for v in node.values if not (isinstance(v, ast.Constant) and v.value is neutral)]
        if not values:
            return ast.Constant(neutral)
        return values[0] if len(values) == 1 else ast.BoolOp(node.op, values)


def recorded_signs(resolver: SymbolResolver, state: SDFGState) -> Signs:
    """The containers with a recorded nonnegative or positive premise at ``state``: declared on entry for inputs no
    earlier block writes, or inferred for transients the program computes, translated into nested SDFGs. Any source
    answers; the transfer decides."""
    nonneg: set[str] = set()
    pos: set[str] = set()
    for name in state.sdfg.arrays:
        for fact in resolver.data_facts_at(state, name):
            low = fact.lo if fact.kind is PremiseKind.BOUNDED and fact.lo is not None and fact.lo.is_number else None
            if fact.kind is PremiseKind.POSITIVE or (low is not None and low > 0):
                pos.add(name)
            if fact.kind in (PremiseKind.NONNEGATIVE, PremiseKind.POSITIVE) or (low is not None and low >= 0):
                nonneg.add(name)
    return Signs(frozenset(nonneg), frozenset(pos))


def provenance_of(facts: tuple[symbolic.Premise, ...]) -> str:
    """``"proven"`` when every sign premise in ``facts`` is inferred from the program alone, else ``"declared"``."""
    alone = facts and all(fact.source is PremiseSource.INFERRED and fact.origin == SIGN_ORIGIN for fact in facts)
    return "proven" if alone else "declared"


def positive_symbols(sdfg: SDFG, signs: Signs) -> frozenset[str]:
    """``signs.pos`` and the interstate symbols every assignment of which is positive under it (``s = p[i]``)."""
    assignments: dict[str, list[str]] = {}
    for edge in sdfg.all_interstate_edges():
        for name, value in edge.data.assignments.items():
            assignments.setdefault(name, []).append(value)
    pos = set(signs.pos)
    changed = True
    while changed:
        changed = False
        for name, values in assignments.items():
            known = Signs(signs.nonneg, frozenset(pos))
            if name not in pos and all(positive(ast.parse(v, mode="eval").body, known) for v in values):
                pos.add(name)
                changed = True
    return frozenset(pos)


def nonnegative_symbols(sdfg: SDFG, signs: Signs) -> frozenset[str]:
    """``signs.nonneg`` and the interstate symbols every assignment of which is nonnegative under it (``s = t[i]``):
    the symbol layer of the recorded premises, like :func:`positive_symbols` for the positive ones."""
    assignments: dict[str, list[str]] = {}
    for edge in sdfg.all_interstate_edges():
        for name, value in edge.data.assignments.items():
            assignments.setdefault(name, []).append(value)
    nonneg = set(signs.nonneg)
    changed = True
    while changed:
        changed = False
        for name, values in assignments.items():
            known = Signs(frozenset(nonneg), signs.pos)
            if name not in nonneg and all(nonnegative(ast.parse(v, mode="eval").body, known) for v in values):
                nonneg.add(name)
                changed = True
    return frozenset(nonneg)


def fold_sdfg(
    sdfg: SDFG, resolver: SymbolResolver, results: dict[str, int], outer: nodes.MapEntry | None = None
) -> None:
    """Fold every tasklet of ``sdfg`` under the premises recorded at its state, then recurse; ``outer`` is the map
    around ``sdfg`` in its parent."""
    per_state = {state: recorded_signs(resolver, state) for state in sdfg.states()}
    united = Signs(
        frozenset(name for signs in per_state.values() for name in signs.nonneg),
        frozenset(name for signs in per_state.values() for name in signs.pos),
    )
    symbols_nonneg = nonnegative_symbols(sdfg, united)
    symbols_pos = positive_symbols(sdfg, Signs(symbols_nonneg, united.pos))
    symbols_nonneg |= symbols_pos
    for state in sdfg.states():
        known = Signs(per_state[state].nonneg | symbols_nonneg, per_state[state].pos | symbols_pos)
        scopes = state.scope_dict()
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                around = scopes[node]
                fold_sdfg(node.sdfg, resolver, results, around if isinstance(around, nodes.MapEntry) else outer)
                continue
            if not isinstance(node, nodes.Tasklet) or node.language != dtypes.Language.Python:
                continue
            conns = {e.dst_conn: e.data.data for e in state.in_edges(node) if e.dst_conn and not e.data.is_empty()}
            free = known.nonneg - set(conns)
            signs = Signs(
                frozenset({c for c, d in conns.items() if d in known.nonneg} | free),
                frozenset({c for c, d in conns.items() if d in known.pos} | (known.pos - set(conns))),
            )
            if not signs.nonneg:
                continue
            folder = SignFold(signs)
            code = [folder.visit(stmt) for stmt in node.code.code]
            if not folder.count:
                continue
            node.code = CodeBlock("\n".join(astutils.unparse(stmt) for stmt in code), dtypes.Language.Python)
            results[node.label] = results.get(node.label, 0) + folder.count
            entry = scopes[node] if isinstance(scopes[node], nodes.MapEntry) else outer
            if entry is not None:
                used = sorted({d for d in conns.values() if d in known.nonneg})
                provenance = sorted({provenance_of(resolver.data_facts_at(state, d)) for d in used}) or ["proven"]
                hint = SIGN_HINT.format(
                    names=", ".join(used) or "the loop's symbols",
                    relation=">" if used and all(d in known.pos for d in used) else ">=",
                    provenance=" and ".join(provenance),
                    count=folder.count,
                    label=node.label,
                )
                entry.specialization_hint = "\n".join(h for h in (entry.specialization_hint, hint) if h)


class SignPremises(ppl.Pass):
    """Fold ``abs``, clips at zero and sign tests of values a sign premise decides (module docstring)."""

    CATEGORY: str = "Canonicalization"

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Tasklets | ppl.Modifies.Symbols

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg: SDFG, pipeline_results: dict[str, Any]) -> dict[str, int] | None:
        """Record the signs the program computes, then fold the tasklets of ``sdfg`` and its nested SDFGs under the
        recorded premises.

        :returns: The number of folds per tasklet label, or ``None`` if nothing folded.
        """
        infer_sign_facts(sdfg)
        results: dict[str, int] = {}
        fold_sdfg(sdfg, SymbolResolver(), results)
        return results or None
