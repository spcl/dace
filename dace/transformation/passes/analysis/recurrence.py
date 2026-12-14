# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The carried-update model: the value a loop body stores to a carried array, as one symbolic expression.

:func:`value_walk` composes the straight-line chain behind a carrier write into ``new = F(carry, inputs)``: tasklets
contribute their code, transient wires are walked through, every other read becomes a leaf connector, and the
carrier read at a positive distance behind the write becomes the CARRY leaf. A lift then classifies ``F``:
:func:`split_linear_in_carry` proves ``F = c * carry + d`` (the affine scan), :func:`split_recurrence` the
second-order and linear-fractional forms. :func:`classify_subset` reads the ``out[i + k]`` shape of an access.
"""

import ast
from typing import Any, NamedTuple

import numpy
import sympy

from dace import SDFG, dtypes, subsets, symbolic
from dace.frontend.python import astutils
from dace.libraries.standard.nodes.scan import ScanOp
from dace.sdfg import nodes
from dace.sdfg.narrowing import as_basic, as_expr, free_symbols
from dace.sdfg.state import SDFGState, SymbolResolver
from dace.sdfg.utils import data_in_edges, data_out_edges


def classify_subset(subset: subsets.Subset | None, loop_var: str):
    """Split a subset into scan axis, constant offset and coefficient plus loop-invariant axes."""
    if not isinstance(subset, subsets.Range):
        return None, None, None, 0
    loop_var_sym = symbolic.pystr_to_symbolic(loop_var)
    scan_axis = None
    offset = None
    coef = 0
    others: list[Any] = []
    for axis_idx, (lo, hi, st) in enumerate(subset.ranges):
        if lo != hi or st != 1:
            return None, None, None, 0
        lo_sym = symbolic.pystr_to_symbolic(str(lo))
        if loop_var_sym in lo_sym.free_symbols:
            if scan_axis is not None:
                return None, None, None, 0
            # Try forward (coef +1): off = lo - loop_var.
            try:
                off_pos = symbolic.simplify(as_expr(lo_sym) - as_expr(loop_var_sym))
            except Exception:
                off_pos = None
            if off_pos is not None and loop_var_sym not in as_basic(off_pos).free_symbols:
                scan_axis = axis_idx
                offset = off_pos
                coef = 1
                continue
            # Reverse (coef -1): off = lo + loop_var (so lo = const - loop_var).
            try:
                off_neg = symbolic.simplify(lo_sym + loop_var_sym)
            except Exception:
                off_neg = None
            if off_neg is not None and loop_var_sym not in as_basic(off_neg).free_symbols:
                scan_axis = axis_idx
                offset = off_neg
                coef = -1
                continue
            return None, None, None, 0
        else:
            others.append((axis_idx, lo_sym))
    return scan_axis, offset, others, coef


#: Prefix for the synthetic connector names the value walk gives to leaf reads.
LEAF_PREFIX = "__aff_in"


class Leaf(NamedTuple):
    """One array read a recurrence value is built from."""

    node: nodes.AccessNode
    conn: str | None
    memlet: Any


class Refused(Exception):
    """Raised inside the value walk when the body is not a straight-line linear recurrence."""


def tasklet_symbolic_output(tasklet: nodes.Tasklet, out_conn: str) -> Any | None:
    """Symbolic value a tasklet writes, as an expression over its inputs."""
    if tasklet.language != dtypes.Language.Python:
        return None
    try:
        tree = ast.parse(tasklet.code.as_string)
    except SyntaxError:
        return None
    env: dict[Any, Any] = {}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return None
        target = stmt.targets[0]
        if not isinstance(target, ast.Name):
            return None
        try:
            value = symbolic.pystr_to_symbolic(astutils.unparse(stmt.value))
        except Exception:
            return None
        env[symbolic.pystr_to_symbolic(target.id)] = value.xreplace(env) if env else value
    result = env.get(symbolic.pystr_to_symbolic(out_conn))
    if result is None:
        return None
    # Every free symbol must be an input connector. A stray name is a symbol read from the SDFG
    # scope, which is fine for the value but fatal for the tasklets rebuilt from it -- those get
    # the leaf connectors and nothing else.
    if not {str(s) for s in result.free_symbols} <= set(tasklet.in_connectors.keys()):
        return None
    return result


def carry_distance_kind(distance: Any, facts: symbolic.Facts) -> str | None:
    """Carry distance class: scan, guard, or unusable."""
    simplified = symbolic.simplify(distance)
    if isinstance(simplified, sympy.Basic) and simplified.is_Integer or isinstance(simplified, int):
        return "scan" if int(simplified) >= 1 else None
    query, facts = sign_query(simplified, facts)
    positive = symbolic.ask(symbolic.predicate_relation(symbolic.Predicate.POSITIVE, query), facts)
    if positive is symbolic.Truth.TRUE:
        return "scan"
    if positive is symbolic.Truth.FALSE:
        return None
    return "guard"


def sign_query(expr, facts: symbolic.Facts) -> tuple[Any, symbolic.Facts]:
    """Sign query over an expression under the loop facts."""
    divisors: set[str] = set()
    for node in sympy.preorder_traversal(expr):
        if isinstance(node, sympy.Pow) and node.exp.is_negative:
            divisors.update(sym.name for sym in free_symbols(as_expr(node.base)))
        elif isinstance(node, (symbolic.py_floor, symbolic.int_floor, symbolic.int_ceil)):
            divisors.update(sym.name for sym in free_symbols(as_expr(node.args[1])))
    positive = symbolic.Predicate.POSITIVE
    return expr, facts.with_relations(
        symbolic.predicate_relation(positive, symbolic.symbol(name)) for name in sorted(divisors)
    )


def value_walk(
    state: SDFGState,
    sdfg: SDFG,
    write_edge,
    out_name: str,
    loop_var: str,
    k_w: Any,
    max_carries: int = 1,
    direction: int = 1,
):
    """Compose the straight-line chain behind a write into one symbolic expression."""
    leaves: dict[str, Leaf] = {}
    chain: list[Any] = []
    carry: dict[Any, str] = {}  # simplified k_r -> leaf name, per distinct carry offset
    reads: list[Any] = []  # every edge the value reads the carrier through

    def leaf_for(edge) -> Any:
        if isinstance(edge.src, nodes.AccessNode) and edge.src.data == out_name:
            reads.append(edge)
            if not reads_the_pre_loop_value(edge, loop_var, k_w, direction):
                return carry_leaf(edge)
        check_leaf_is_one_element(edge)
        name = f"{LEAF_PREFIX}{len(leaves)}"
        leaves[name] = Leaf(edge.src, edge.src_conn, edge.data)
        return symbolic.pystr_to_symbolic(name)

    def carry_leaf(edge) -> Any:
        k_r = carry_offset(edge.data.subset, loop_var, k_w, state, direction)
        if k_r is None:
            raise Refused("carrier read is not a positive-distance predecessor")
        k_r = symbolic.simplify(k_r)
        if k_r in carry:
            return symbolic.pystr_to_symbolic(carry[k_r])
        if len(carry) >= max_carries:
            raise Refused("more distinct carrier offsets than the recurrence order")
        check_leaf_is_one_element(edge)
        name = LEAF_PREFIX + ("_carry", "_carry2")[len(carry)]
        carry[k_r] = name
        leaves[name] = Leaf(edge.src, edge.src_conn, edge.data)
        return symbolic.pystr_to_symbolic(name)

    def value_of(edge) -> Any:
        src = edge.src
        if isinstance(src, nodes.AccessNode):
            wire = wire_through(state, src, out_name)
            if wire is None:
                return leaf_for(edge)
            chain.extend(wire[0])
            return value_of(wire[1])
        if not isinstance(src, nodes.Tasklet):
            raise Refused(f"{type(src).__name__} in the value chain")
        if len(data_out_edges(state, src)) != 1:
            raise Refused("tasklet feeds more than one consumer")
        expr = tasklet_symbolic_output(src, edge.src_conn)
        if expr is None:
            raise Refused("tasklet body is not straight-line arithmetic")
        chain.append(src)
        # Sorted by connector name so the leaf numbering -- and therefore the emitted code -- is
        # the same on every run, whatever order the edges happen to be stored in.
        replacement = {}
        for e in sorted((e for e in state.in_edges(src) if not e.data.is_empty()), key=lambda e: e.dst_conn or ""):
            if e.dst_conn is None:
                raise Refused("tasklet input without a connector")
            replacement[symbolic.pystr_to_symbolic(e.dst_conn)] = value_of(e)
        return expr.xreplace(replacement)

    try:
        expr = value_of(write_edge)
    except Refused:
        return None
    if not carry:
        return None
    return expr, leaves, chain, carry, reads


def check_leaf_is_one_element(edge) -> None:
    """Refuse leaf reads that are not one element on the array side."""
    array_subset = edge.data.subset if edge.data.data == edge.src.data else edge.data.other_subset
    if array_subset is None:
        raise Refused("leaf read names neither side of its memlet")
    count = symbolic.simplify(array_subset.num_elements())
    if not (isinstance(count, (int, sympy.Integer)) and int(count) == 1):
        raise Refused("leaf read is a multi-element copy, not a scalar read")


def wire_through(state: SDFGState, src: nodes.AccessNode, out_name: str) -> tuple[list[Any], Any] | None:
    """Wire nodes a value walk passes through."""
    desc = state.sdfg.arrays.get(src.data)
    in_edges = data_in_edges(state, src)
    # Ordering edges out of it are checked by :func:`affine_wire_is_private` once the chain is known
    if (
        desc is not None
        and desc.transient
        and src.data != out_name
        and len(in_edges) == 1
        and len(data_out_edges(state, src)) == 1
    ):
        return [src], in_edges[0]
    writer = split_access_writer(state, src)
    if writer is None:
        return None
    return [src, writer], next(e for e in state.in_edges(writer) if not e.data.is_empty())


def carry_offset(subset: Any, loop_var: str, k_w: Any, state: SDFGState, direction: int = 1) -> Any | None:
    """Carry offset of a carrier read, or None when it is not a carry."""
    axis, k_r, others, coef = classify_subset(subset, loop_var)
    if axis != 0 or coef != direction or others or k_r is None:
        return None
    if carry_distance_kind(symbolic.simplify(direction * (k_w - k_r)), SymbolResolver().facts_at(state)) is None:
        return None
    return k_r


def split_access_writer(state: SDFGState, node: nodes.AccessNode) -> nodes.AccessNode | None:
    """Twin access a frontend-split transient read takes its value from."""
    if not state.sdfg.arrays[node.data].transient or state.out_degree(node) != 1:
        return None
    if any(not e.data.is_empty() for e in state.in_edges(node)):
        return None
    twins = [e.src for e in state.in_edges(node) if isinstance(e.src, nodes.AccessNode) and e.src.data == node.data]
    if len(twins) != 1:
        return None
    writer = twins[0]
    written = data_in_edges(state, writer)
    if len(written) != 1 or any(not e.data.is_empty() for e in state.out_edges(writer)):
        return None
    return writer


def reads_the_pre_loop_value(edge, loop_var: str, k_w: Any, direction: int = 1) -> bool:
    """Whether a carrier read sits at or ahead of the write."""
    subset = edge.data.subset if edge.data.data == edge.src.data else edge.data.other_subset
    axis, k_r, others, coef = classify_subset(subset, loop_var)
    if axis != 0 or coef != direction or others or k_r is None:
        return False
    ahead = symbolic.simplify(direction * (k_r - k_w))
    return isinstance(ahead, (int, sympy.Integer)) and int(ahead) >= 0


def split_linear_in_carry(expr: Any, carry: str) -> tuple | None:
    """Split an expression into coefficient and offset linear in the carry."""
    sym = symbolic.pystr_to_symbolic(carry)
    if sym not in expr.free_symbols:
        return None
    try:
        coef = sympy.diff(expr, sym)
        offset = expr.subs({sym: 0})
    except (TypeError, ValueError, AttributeError):
        return None
    if sym in coef.free_symbols or sym in offset.free_symbols:
        return None
    if symbolic.simplify(expr - (coef * sym + offset)) != 0:
        return None
    return coef, offset


def python_code_for(expr: Any) -> str | None:
    """Render an expression as Python tasklet code, or None."""
    text = str(expr)
    try:
        if symbolic.simplify(symbolic.pystr_to_symbolic(text) - expr) != 0:
            return None
    except Exception:
        return None
    return text


def split_recurrence(expr: Any, carries: dict[Any, str], k_w: Any, trip: Any) -> tuple | None:
    """Coefficient, second coefficient, delta and carry offset of a linear recurrence."""
    if len(carries) == 1:
        k_r, name = next(iter(carries.items()))
        split = split_linear_in_carry(expr, name)
        if split is None:
            return split_linear_fractional(expr, name, k_r, k_w, trip)
        coef_code, delta_code = python_code_for(split[0]), python_code_for(split[1])
        if coef_code is None or delta_code is None:
            return None
        return coef_code, None, delta_code, k_r, None
    near, far = (carries.get(symbolic.simplify(k_w - distance)) for distance in (1, 2))
    if near is None or far is None:
        return None
    if isinstance(trip, (int, sympy.Integer)) and int(trip) < 2:
        return None
    first = split_linear_in_carry(expr, near)
    second = None if first is None else split_linear_in_carry(first[1], far)
    if second is None or symbolic.pystr_to_symbolic(far) in first[0].free_symbols:
        return None
    codes = python_code_for(first[0]), python_code_for(second[0]), python_code_for(second[1])
    if any(code is None for code in codes):
        return None
    return codes[0], codes[1], codes[2], symbolic.simplify(k_w - 1), None


def split_linear_fractional(expr: Any, carry: str, k_r: Any, k_w: Any, trip: Any) -> tuple | None:
    """Numerator/denominator coefficients of a linear-fractional recurrence."""
    if symbolic.simplify(k_w - k_r) != 1 or isinstance(trip, (int, sympy.Integer)) and int(trip) < 2:
        return None
    sym = symbolic.pystr_to_symbolic(carry)
    numerator, denominator = sympy.fraction(sympy.together(expr))
    den = split_linear_in_carry(denominator, carry)
    num = split_linear_in_carry(numerator, carry) if sym in numerator.free_symbols else (sympy.Integer(0), numerator)
    if den is None or num is None:
        return None
    codes = [python_code_for(part) for part in (num[0], den[0], num[1], den[1])]
    if any(code is None for code in codes):
        return None
    return codes[0], codes[1], codes[2], k_r, codes[3]


#: The associative update heads a plain scan or reduction folds with.
SCAN_HEADS = {sympy.Add: ScanOp.SUM, sympy.Mul: ScanOp.PRODUCT, sympy.Max: ScanOp.MAX, sympy.Min: ScanOp.MIN}


class ScanUpdate(NamedTuple):
    """Tasklet computing one associative update of bare operands."""

    op: ScanOp
    out_conn: str
    operands: tuple[str, ...]
    literal: str | None


def scan_update(tasklet: nodes.Tasklet) -> ScanUpdate | None:
    """Classify a tasklet value as one associative update of bare operands."""
    if len(tasklet.out_connectors) != 1:
        return None
    out_conn = next(iter(tasklet.out_connectors))
    expr = tasklet_symbolic_output(tasklet, out_conn)
    op = next((value for head, value in SCAN_HEADS.items() if isinstance(expr, head)), None)
    if op is None or len(expr.args) != 2:
        return None
    names = tuple(sorted(str(arg) for arg in expr.args if isinstance(arg, sympy.Symbol)))
    numbers = [arg for arg in expr.args if isinstance(arg, (sympy.Integer, sympy.Float))]
    if len(names) == 2:
        return ScanUpdate(op, out_conn, names, None)
    if len(names) != 1 or len(numbers) != 1 or op not in (ScanOp.SUM, ScanOp.PRODUCT):
        return None
    number = numbers[0]
    # A float literal parses at double precision, so float() gives back the exact value written
    return ScanUpdate(op, out_conn, names, str(int(number)) if number.is_Integer else repr(float(number)))


def split_fold(expr: Any, carry: str, heads: dict[type, Any]) -> tuple[Any, Any] | None:
    """``(heads[head], rest)`` with ``expr == carry OP rest``, ``carry`` one bare argument of the head and ``rest``
    free of it, or ``None``."""
    # ``isinstance``: dace's operator heads are subclassed per operand type
    op = next((value for head, value in heads.items() if isinstance(expr, head)), None)
    sym = symbolic.pystr_to_symbolic(carry)
    if op is None or list(expr.args).count(sym) != 1:
        return None
    others = [arg for arg in expr.args if arg != sym]
    rest = others[0] if len(others) == 1 else expr.func(*others)
    if sym in rest.free_symbols:
        return None
    return op, rest


#: The fold operator of each scalar :class:`ScanOp`, as :func:`fold_identity` spells it.
SCAN_FOLD_OPERATOR: dict[ScanOp, str] = {ScanOp.SUM: "+", ScanOp.PRODUCT: "*", ScanOp.MIN: "min", ScanOp.MAX: "max"}


def fold_identity(op: str | ScanOp, dtype: dtypes.typeclass) -> Any:
    """Identity seed of a fold op at a dtype."""
    if isinstance(op, ScanOp):
        op = SCAN_FOLD_OPERATOR.get(op, "")
    nptype = dtype.as_numpy_dtype()
    integral = bool(numpy.issubdtype(nptype, numpy.integer))
    if op in ("+", "-"):
        return 0 if integral else 0.0
    if op == "*":
        return 1 if integral else 1.0
    if op in ("and", "or"):
        return (op == "and") if dtype == dtypes.bool_ else int(op == "and")
    if op in ("min", "max"):
        if integral:
            info = numpy.iinfo(nptype)
            return int(info.max if op == "min" else info.min)
        if numpy.issubdtype(nptype, numpy.floating):
            return float("inf") if op == "min" else float("-inf")
    return None


def carried_fold(expr: Any, carry: str) -> tuple[ScanOp, Any] | None:
    """Fold of a carry expression with the rest free of the carry."""
    fold = split_fold(expr, carry, SCAN_HEADS)
    if fold is None:
        return None
    op, rest = fold
    # ``s / y`` is not ``s * (1 / y)`` on integers, whose division truncates
    if op is ScanOp.PRODUCT and any(
        isinstance(arg, sympy.Pow) and arg.exp.is_negative for arg in sympy.Mul.make_args(rest)
    ):
        return None
    return op, rest


#: The fold heads a reduction takes, beside the scan's, with their WCR: bitwise and logical and/or reduce but do not
#: scan.
REDUCE_WCR: dict[type, str] = {
    sympy.Add: "lambda a, b: a + b",
    sympy.Mul: "lambda a, b: a * b",
    sympy.Max: "lambda a, b: max(a, b)",
    sympy.Min: "lambda a, b: min(a, b)",
    symbolic.OR: "lambda a, b: a | b",
    symbolic.bitwise_or: "lambda a, b: a | b",
    symbolic.AND: "lambda a, b: a & b",
    symbolic.bitwise_and: "lambda a, b: a & b",
}


def reduction_fold(expr: Any, carry: str) -> tuple[str, Any] | None:
    """``(wcr, rest)`` of ``expr == carry OP rest`` for a reduction operator of :data:`REDUCE_WCR`, or ``None``."""
    fold = split_fold(expr, carry, REDUCE_WCR)
    if fold is not None and fold[0] == REDUCE_WCR[sympy.Mul] and carried_fold(expr, carry) is None:
        return None  # a division
    return fold


# The guarded update ``if value OP carry: carry = value``: a Max (``>``) or Min (``<``) fold of ``value``

#: The fold a guard ``value OP carry`` selects.
GUARDED_FOLDS: dict[type[ast.cmpop], dtypes.ReductionType] = {
    ast.Gt: dtypes.ReductionType.Max,
    ast.GtE: dtypes.ReductionType.Max,
    ast.Lt: dtypes.ReductionType.Min,
    ast.LtE: dtypes.ReductionType.Min,
}

#: The comparison that holds with its operands swapped.
MIRRORED_CMP: dict[type[ast.cmpop], type[ast.cmpop]] = {
    ast.Gt: ast.Lt,
    ast.GtE: ast.LtE,
    ast.Lt: ast.Gt,
    ast.LtE: ast.GtE,
}


class GuardedUpdate(NamedTuple):
    """A guard read as ``value OP carry``, whichever side the carry was written on."""

    compare: type[ast.cmpop]
    value: ast.expr
    carry: ast.expr

    @property
    def op(self) -> dtypes.ReductionType:
        return GUARDED_FOLDS[self.compare]

    @property
    def strict(self) -> bool:
        """A strict guard keeps the carry on a tie: the first extreme wins."""
        return self.compare in (ast.Gt, ast.Lt)


def guarded_update(guard: ast.expr, is_value: Any, is_carry: Any) -> GuardedUpdate | None:
    """``guard`` as ``value OP carry`` for the one ordering whose operands ``is_value`` and ``is_carry`` accept, or
    ``None`` when it is no single ordering comparison of the two."""
    if not (isinstance(guard, ast.Compare) and len(guard.ops) == 1 and len(guard.comparators) == 1):
        return None
    compare = type(guard.ops[0])
    if compare not in GUARDED_FOLDS:
        return None
    left, right = guard.left, guard.comparators[0]
    for value, carry, read in ((left, right, compare), (right, left, MIRRORED_CMP[compare])):
        if is_value(value) and is_carry(carry):
            return GuardedUpdate(read, value, carry)
    return None


def extreme_wcr(op: dtypes.ReductionType) -> str:
    """The WCR of a Max or Min fold."""
    return f"lambda a, b: {op.name.lower()}(a, b)"
