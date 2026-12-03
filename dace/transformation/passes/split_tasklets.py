# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import ast
import copy
import dataclasses
import functools
import itertools
import re
from collections.abc import Iterable
from typing import Any

import sympy

import dace
from dace import SDFG, properties, subsets, symbolic
from dace import graphlib as nx
from dace.ordered import OrderedSet
from dace.sdfg.nodes import CodeBlock
from dace.sdfg.state import SymbolResolver
from dace.sdfg.type_inference import infer_types
from dace.transformation import pass_pipeline as ppl
from dace.transformation import transformation


class ASTSplitter:
    """
    Lowers a Python expression AST into a list of single-operation SSA statements.

    Each visited node emits one ``__tN = <op>`` statement and returns the name that
    holds its result, so a nested expression becomes a flat sequence of primitive ops.
    """

    def __init__(self):
        self.n = 0
        self.stmts = []

    def temp(self) -> str:
        """
        Allocate a fresh SSA temporary name.

        :returns: A unique ``__tN`` identifier.
        """
        t = f"__t{self.n}"
        self.n += 1
        return t

    def _chain_logical(self, operands, op: str) -> str:
        """Emit ``operands`` combined by ``op`` as a LEFT-ASSOCIATIVE chain of two-operand
        statements, returning the name holding the result.

        One statement per primitive op is this pass's whole contract, and ``a and b and c`` written
        as a single statement is two ops, not one. Nothing downstream re-splits it: the tile
        converter lowers the n-ary form to ``&&`` lib nodes anyway, while
        ``ResolveMixedDtypeBinops`` matches a TWO-value ``BoolOp`` only -- so an n-ary conjunction
        walked past the bool cast its operands need and arrived as a ``&&`` ``TileBinop`` still
        holding a Fortran ``LOGICAL``'s int operand. That fails the ``logical_binops_are_bool``
        invariant, which aborts the whole SDFG's vectorization rather than that one kernel
        (CloudSC's ``lift_cond_expr``). ``and`` / ``or`` are associative, so chaining left is
        value-preserving.

        :param operands: names of the already-visited operands, in source order.
        :param op: the joining operator, spaced (``' and '`` / ``' or '``).
        :returns: the name holding the combined result.
        """
        acc = operands[0]
        for operand in operands[1:]:
            t = self.temp()
            self.stmts.append(f"{t} = {acc}{op}{operand}")
            acc = t
        return acc

    def visit(self, node: ast.AST) -> str:
        """
        Emit SSA statements for one AST node and return the name holding its value.

        :param node: The expression AST node to lower.
        :returns: The variable name (or literal) that holds the node's result.
        """
        if isinstance(node, ast.BinOp):
            l, r = self.visit(node.left), self.visit(node.right)
            t = self.temp()
            # Floor division has no infix C++ form; emit it as the
            # ``int_floor(num, den)`` call the backend recognises (matches
            # ``dace::math::int_floor`` and the ``vector_int_floor`` intrinsic).
            if isinstance(node.op, ast.FloorDiv):
                self.stmts.append(f"{t} = int_floor({l}, {r})")
                return t
            ops = {
                ast.Add: "+",
                ast.Sub: "-",
                ast.Mult: "*",
                ast.Div: "/",
                ast.Pow: "**",
                ast.Mod: "%",
                ast.MatMult: "@",
                ast.BitAnd: "&",
                ast.BitOr: "|",
                ast.BitXor: "^",
                ast.LShift: "<<",
                ast.RShift: ">>",
                ast.Or: "or",
                ast.And: "and",
                ast.Eq: "==",
            }
            self.stmts.append(f"{t} = {l} {ops[type(node.op)]} {r}")
            return t

        elif isinstance(node, ast.UnaryOp):
            if isinstance(node.operand, ast.Constant) and isinstance(node.op, (ast.USub, ast.UAdd)):
                # A signed literal is one value, not an operation: as a statement it is a tasklet reading nothing
                return ast.unparse(node)
            op = self.visit(node.operand)
            t = self.temp()
            ops = {ast.USub: "-", ast.UAdd: "+", ast.Not: "not ", ast.Invert: "~"}
            self.stmts.append(f"{t} = {ops[type(node.op)]}{op}")
            return t

        elif isinstance(node, ast.Call):
            if is_typed_literal(node):
                return ast.unparse(node)
            func = self.visit(node.func)
            args = [self.visit(arg) for arg in node.args]
            t = self.temp()
            self.stmts.append(f"{t} = {func}({', '.join(args)})")
            return t

        elif isinstance(node, ast.Name):
            return node.id

        elif isinstance(node, ast.Constant):
            return str(node.value)

        elif isinstance(node, ast.Attribute):
            return f"{self.visit(node.value)}.{node.attr}"

        elif isinstance(node, ast.Compare):
            # Handle comparison operators
            left = self.visit(node.left)
            comparisons = []
            current = left

            for op, comparator in zip(node.ops, node.comparators):
                comp = self.visit(comparator)
                t = self.temp()
                ops = {
                    ast.Eq: "==",
                    ast.NotEq: "!=",
                    ast.Lt: "<",
                    ast.LtE: "<=",
                    ast.Gt: ">",
                    ast.GtE: ">=",
                }
                self.stmts.append(f"{t} = {current} {ops[type(op)]} {comp}")
                comparisons.append(t)
                current = comp

            # If multiple comparisons, combine with 'and' -- TWO at a time (see _chain_logical).
            if len(comparisons) > 1:
                return self._chain_logical(comparisons, " and ")
            return comparisons[0] if comparisons else left

        elif isinstance(node, ast.BoolOp):
            # Handle boolean operators (and, or)
            values = [self.visit(v) for v in node.values]
            op = " and " if isinstance(node.op, ast.And) else " or "
            return self._chain_logical(values, op)

        elif isinstance(node, ast.IfExp):
            # Lower ``body if test else orelse`` to a 3-input ``ITE(c,
            # t, e)`` call. ``ITE`` is the unified canonical name for
            # the ternary blend; ``dace/ITE.h`` ships the ``ITE``
            # template, and the canonicalize-stage
            # ``LowerITEToFpFactor`` rewrites it to ``c * t + (1 - c) *
            # e`` so codegen never has to lower a Python ternary to
            # ``c ? t : e``.
            cond = self.visit(node.test)
            body = self.visit(node.body)
            orelse = self.visit(node.orelse)
            t = self.temp()
            self.stmts.append(f"{t} = ITE({cond}, {body}, {orelse})")
            return t

        return ast.unparse(node)


def is_typed_literal(node: ast.Call) -> bool:
    """``dace.float16(0.0)``: a dtype applied to a number literal. It is a typed literal, not an operation, so it
    stays inline -- split out, it becomes a scalar the vectorizer must broadcast instead of an immediate operand."""
    func = node.func
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id == "dace"
        and isinstance(vars(dace.dtypes).get(func.attr), dace.dtypes.typeclass)
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, (int, float))
        and not isinstance(node.args[0].value, bool)
    )


def branch_assignments(branch: list[ast.stmt]) -> dict[str, ast.expr] | None:
    """``{name: value}`` for a branch that only assigns to plain names, else ``None``.

    ``None`` means the branch does something an ``ITE`` blend cannot stand in for -- a nested
    conditional, a call with an effect, a subscript target -- and the caller must decline.
    """
    assignments: dict[str, ast.expr] = {}
    for statement in branch:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            return None
        target = statement.targets[0]
        if not isinstance(target, ast.Name):
            return None
        assignments[target.id] = statement.value
    return assignments


def fold_conditionals(body: list[ast.stmt]) -> list[ast.Assign] | None:
    """Rewrite ``if`` statements whose branches only assign into ``ITE`` assignments.

    ``if c: y = a`` becomes ``y = ITE(c, a, y)`` -- the if-THEN form, where the false case is the
    value ``y`` already held, so the variable must have been assigned earlier in the same body. An
    if-then-ELSE needs no such history and becomes ``y = ITE(c, a, b)``.

    Returns ``None`` rather than a partial result whenever the body is not expressible this way; a
    branch that assigns to a variable with no previous value would read an undefined one, which is
    a wrong answer rather than an error, so it declines too.

    :param body: the statements of a tasklet body.
    :returns: an equivalent list of plain assignments, or ``None`` to decline.
    """
    folded: list[ast.Assign] = []
    assigned: set[str] = set()
    for statement in body:
        if isinstance(statement, ast.Assign):
            names = branch_assignments([statement])
            if names is None:
                return None
            assigned.update(names)
            folded.append(statement)
            continue
        if not isinstance(statement, ast.If):
            return None
        when_true = branch_assignments(statement.body)
        when_false = branch_assignments(statement.orelse)
        if when_true is None or when_false is None:
            return None
        for name in list(when_true) + [n for n in when_false if n not in when_true]:
            true_value = when_true.get(name)
            false_value = when_false.get(name)
            if (true_value is None or false_value is None) and name not in assigned:
                return None
            blend = ast.Call(
                func=ast.Name(id="ITE", ctx=ast.Load()),
                args=[
                    statement.test,
                    true_value or ast.Name(id=name, ctx=ast.Load()),
                    false_value or ast.Name(id=name, ctx=ast.Load()),
                ],
                keywords=[],
            )
            folded.append(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=blend))
            assigned.add(name)
    return folded


def to_static_single_assignment(assignments: list[ast.Assign]) -> list[ast.Assign]:
    """Version every name assigned more than once, so the result is single-assignment.

    ``y = 0.0`` followed by ``y = ITE(c, x, y)`` is two writes to one name, which the chain builder
    downstream reads as one register written twice. The earlier writes become temporaries and the
    reads are repointed at them; the LAST write of each name keeps the name, because that is what
    the tasklet's output connector is called.
    """
    final = {}
    for index, assignment in enumerate(assignments):
        final[assignment.targets[0].id] = index
    versioned: list[ast.Assign] = []
    current: dict[str, str] = {}
    counter = 0
    for index, assignment in enumerate(assignments):
        value = copy.deepcopy(assignment.value)
        for node in ast.walk(value):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in current:
                node.id = current[node.id]
        name = assignment.targets[0].id
        if final[name] != index:
            renamed = "__fold%d" % counter
            counter += 1
            current[name] = renamed
            name = renamed
        else:
            current.pop(assignment.targets[0].id, None)
        versioned.append(ast.Assign(targets=[ast.Name(id=name, ctx=ast.Store())], value=value))
    return versioned


def lower_assignments(assignments: list[ast.Assign], code: str) -> list[str]:
    """Lower a list of plain assignments into single-operation SSA lines.

    One ``ASTSplitter`` is shared across the list so its temporaries stay unique.

    :param assignments: single-assignment statements, in order.
    :param code: the original source, read only to seed the temporary counter past names it uses.
    :returns: the SSA statements, or ``[]`` if nothing was produced.
    """
    ssa = ASTSplitter()
    existing = [int(m) for m in re.findall(r"__t(\d+)\b", code)]
    if existing:
        ssa.n = max(existing) + 1
    for assignment in assignments:
        target = assignment.targets[0].id
        if isinstance(assignment.value, (ast.Name, ast.Constant)):
            ssa.stmts.append(f"{target} = {ssa.visit(assignment.value)}")
            continue
        rhs = ssa.visit(assignment.value)
        if ssa.stmts and ssa.stmts[-1].startswith(rhs + " ="):
            ssa.stmts[-1] = ssa.stmts[-1].replace(rhs, target, 1)
        else:
            ssa.stmts.append(f"{target} = {rhs}")
    return ssa.stmts


def to_ssa(code: str) -> list[str]:
    """
    Convert a single Python assignment (or expression) into single-operation SSA lines.

    Only a ONE-statement body is lowered. A multi-statement body returns ``[]``, meaning "declined":
    the splitter reads a single statement, so lowering only the first would drop the rest of the
    tasklet on the floor. A frontend tasklet whose body is a type annotation followed by the
    assignment (``_out: dace.float64`` / ``_out = a * b * c``) is exactly that shape, and the
    caller must leave such a tasklet intact rather than replace it with a partial rewrite.

    :param code: The tasklet source, e.g. ``out = a * b + c``.
    :returns: A list of SSA statements, each performing at most one primitive operation, or ``[]``
              when the body is not a single lowerable statement.
    """
    body = ast.parse(code).body
    # An ``if`` statement is an ITE in disguise; folding it first is what lets a body that assigns
    # and then conditionally overwrites reach the single-statement lowering below.
    if len(body) != 1 or isinstance(body[0], ast.If):
        folded = fold_conditionals(body)
        if folded is None or not any(isinstance(statement, ast.If) for statement in body):
            return []
        return lower_assignments(to_static_single_assignment(folded), code)
    tree = body[0]
    ssa = ASTSplitter()
    # Start the temp counter past any ``__t<N>`` already present in the input
    # so a re-split (or an input that happens to use these names) does not
    # collide: a fresh ``__t0`` aliasing an existing operand turned
    # ``__t0 < int_floor(LEN_1D, 2)`` into ``__t0 = int_floor(LEN_1D, 2);
    # __t1 = __t0 < __t0``, silently dropping the comparison's left operand.
    existing = [int(m) for m in re.findall(r"__t(\d+)\b", code)]
    if existing:
        ssa.n = max(existing) + 1
    if isinstance(tree, ast.Assign):
        target = tree.targets[0].id if isinstance(tree.targets[0], ast.Name) else ast.unparse(tree.targets[0])
        # Check if RHS is already a simple variable or constant
        if isinstance(tree.value, (ast.Name, ast.Constant)):
            ssa.stmts.append(f"{target} = {ssa.visit(tree.value)}")
        else:
            rhs = ssa.visit(tree.value)
            # Replace the last temp variable with the target
            if ssa.stmts and ssa.stmts[-1].startswith(rhs + " ="):
                ssa.stmts[-1] = ssa.stmts[-1].replace(rhs, target, 1)
            else:
                ssa.stmts.append(f"{target} = {rhs}")
    else:
        ssa.visit(tree.value if isinstance(tree, ast.Expr) else tree)
    return ssa.stmts


def _ast_function_names(rhs: str) -> OrderedSet:
    """AST-walk ``rhs`` and collect every identifier that appears at a ``Call.func``
    position. This includes any function called regardless of whether it's a built-in
    or a user-defined name (``sqrt``, ``mymath.func``, ``foo``...). Falls back to an
    empty set if parsing fails (the caller adds the legacy allowlist on top).
    """
    try:
        tree = ast.parse(rhs, mode="eval")
    except (SyntaxError, ValueError):
        return OrderedSet()
    names: OrderedSet = OrderedSet()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                names.add(f.id)
            elif isinstance(f, ast.Attribute):
                # Walk down to the leaf (rightmost) attribute name. Also drop the
                # base-name (the module / class on the LHS) -- ``math.sqrt`` becomes
                # ``math`` and ``sqrt`` both excluded as function-path identifiers.
                inner = f
                while isinstance(inner, ast.Attribute):
                    names.add(inner.attr)
                    inner = inner.value
                if isinstance(inner, ast.Name):
                    names.add(inner.id)
    return names


def _get_vars(ssa_line: str) -> tuple[list[str], list[str]]:
    """
    Extract the left-hand-side and right-hand-side variable names of an SSA line.

    Function names (anything appearing at a ``Call.func`` AST position) are ignored so
    they are not mistaken for per-lane input connectors. Per user direction 2026-06-09:
    "Ensure that we split all function expressions like this regardless of what function
    it was". Previous versions used a hard-coded allowlist (``log`` / ``exp`` / etc.)
    which made ``sqrt``, ``tanh``, user-defined functions, and any other call show up as
    a stale input connector.

    :param ssa_line: A single ``lhs = rhs`` SSA statement.
    :returns: A tuple ``(lhs_vars, rhs_vars)`` of the assigned name and the read names.
    """
    lhs, rhs = ssa_line.split(" = ")
    lhs = lhs.strip()
    rhs = rhs.strip()
    # AST-detected function-position names (works for ANY function call) +
    # the legacy allowlist (covers ``or`` / ``and`` boolean keywords + ``True`` /
    # ``False`` literals + builtin user functions that might be referenced
    # bare without a Call wrapper).
    function_names = (
        _ast_function_names(rhs)
        .union(dace.symbolic.builtin_userfunctions())
        .union(
            {
                "log",
                "Log",
                "ln",
                "exp",
                "Exp",
                "or",
                "and",
                "Or",
                "And",
                "OR",
                "AND",
                "math",
                "Math",
                "MATH",
            }
        )
        .union({"True", "False"})
    )

    return [lhs], list(dace.symbolic.symbols_in_code(rhs, symbols_to_ignore=function_names))


def _ssa_lhs_is_bool(ssa_line: str) -> bool:
    """True iff the SSA statement's RHS is a comparison / boolean expression, so its
    assigned variable holds a ``bool`` rather than the numeric ``input_type``.

    A split-out condition such as ``__t0 = (_a > 0.0)`` (or ``__t1 = a and b``,
    ``__t2 = not c``) must be typed ``bool``: downstream it feeds a ``TileITE`` /
    mask ``_mask`` connector whose operand contract requires a bool array. Typing
    such an intermediate numerically (the default ``input_type``) trips the
    ``mask_connectors_are_bool`` invariant in ConvertTaskletsToTileOps.
    """
    try:
        rhs = ast.parse(ssa_line.split(" = ", 1)[1].strip(), mode="eval").body
    except (SyntaxError, IndexError):
        return False
    if isinstance(rhs, (ast.Compare, ast.BoolOp)):
        return True
    if isinstance(rhs, ast.UnaryOp) and isinstance(rhs.op, ast.Not):
        return True
    return False


def _infer_ssa_intermediate_types(ssa_statements: list[str], leaf_types: dict[str, Any], fallback) -> dict[str, Any]:
    """Infer the dtype of every SSA intermediate, threading resolved types forward.

    The primary inference is DaCe's ``infer_types`` (operand promotion via
    ``result_type_of``, comparisons -> ``bool``, integer-power special cases). When it
    cannot type a statement -- an unknown function-call return such as ``tanh(a)``
    yields ``None`` -- the result is the promotion of that statement's OWN known operand
    types: a single float operand keeps its float, several operands promote by
    ``result_type_of`` (the same rule the primary path applies). Only a statement with
    no known operand type at all falls back to the coarse whole-tasklet ``fallback``.

    Resolved types are threaded forward, so a later statement that reads an earlier
    (fallback-typed) intermediate sees its resolved type rather than ``None``.

    :param ssa_statements: The single-op ``lhs = rhs`` SSA statements, in order.
    :param leaf_types: Known dtypes of the leaf operands (input connectors + symbols).
    :param fallback: Dtype to use for an intermediate with no known operand type.
    :returns: ``{intermediate name -> dtype}`` for every typed SSA assignment.
    """
    known: dict[str, Any] = dict(leaf_types)
    inferred: dict[str, Any] = {}
    for stmt in ssa_statements:
        try:
            stmt_types = infer_types([stmt], known)
        except Exception:
            stmt_types = {}
        for lhs, t in stmt_types.items():
            if t is None:
                # infer_types could not type this statement (an unknown function-call
                # return such as ``tanh(a)``). Promote the operand types it DOES know --
                # same float in => same float out; multiple operands => result_type_of --
                # and only then the coarse fallback. (A dtype-cast call ``double(N)`` is
                # typed by ``infer_types`` itself now, via ``_infer_dtype``.)
                _, rhs_vars = _get_vars(stmt)
                operand_types = [known[v] for v in rhs_vars if known.get(v) is not None]
                t = functools.reduce(dace.dtypes.result_type_of, operand_types) if operand_types else fallback
            known[lhs] = t
            inferred[lhs] = t
    return inferred


@dataclasses.dataclass(slots=True)
class StraightLineBody:
    """A body of ``name = expr`` statements; ``defining`` maps each output to its final assignment."""

    targets: list[str]
    values: list[ast.expr]
    reads: list[dict[str, None]]
    defining: dict[str, int]


@dataclasses.dataclass(slots=True)
class OutputPlan:
    """One output's statements, the inputs they read, and the other outputs they read through their arrays."""

    out_conn: str
    code: str
    input_reads: OrderedSet
    cross_reads: OrderedSet


def assignment_targets(statements: list[ast.stmt]) -> list[str] | None:
    targets: list[str] = []
    for statement in statements:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1:
            return None
        if not isinstance(statement.targets[0], ast.Name):
            return None
        targets.append(statement.targets[0].id)
    return targets


def names_read(value: ast.expr) -> dict[str, None]:
    return dict.fromkeys(node.id for node in ast.walk(value) if isinstance(node, ast.Name))


def straight_line_body(tasklet: dace.nodes.Tasklet) -> StraightLineBody | None:
    """The body of ``tasklet`` if it is straight-line and assigns every output connector, else ``None``."""
    try:
        statements = ast.parse(tasklet.code.as_string).body
    except (SyntaxError, ValueError):
        return None
    targets = assignment_targets(statements)
    if targets is None:
        return None
    defining = {target: index for index, target in enumerate(targets) if target in tasklet.out_connectors}
    if defining.keys() != tasklet.out_connectors.keys():
        return None
    values = [statement.value for statement in statements]
    return StraightLineBody(targets, values, [names_read(value) for value in values], defining)


def producer_of(targets: list[str], name: str, before: int) -> int | None:
    for index in range(before - 1, -1, -1):
        if targets[index] == name:
            return index
    return None


def backward_slice(body: StraightLineBody, output: str) -> list[int] | None:
    """Body-ordered statements computing ``output``; ``None`` if it reads another output's non-final value."""
    needed: dict[int, None] = {}
    frontier = [body.defining[output]]
    while frontier:
        index = frontier.pop()
        if index in needed:
            continue
        needed[index] = None
        for name in body.reads[index]:
            producer = producer_of(body.targets, name, index)
            if producer is None:
                continue
            if name in body.defining and name != output:
                if producer != body.defining[name]:
                    return None
                continue
            frontier.append(producer)
    return sorted(needed)


def classify_reads(
    tasklet: dace.nodes.Tasklet, body: StraightLineBody, output: str, statements: list[int]
) -> tuple[OrderedSet, OrderedSet]:
    """Connector names the sliced ``statements`` read before any assignment, and other outputs they read."""
    connector_reads: OrderedSet = OrderedSet()
    cross_reads: OrderedSet = OrderedSet()
    for index in statements:
        for name in body.reads[index]:
            if producer_of(body.targets, name, index) is None:
                if name in tasklet.in_connectors or name in tasklet.out_connectors:
                    connector_reads.add(name)
            elif name in body.defining and name != output:
                cross_reads.add(name)
    return connector_reads, cross_reads


def plan_output(
    tasklet: dace.nodes.Tasklet, body: StraightLineBody, output: str, in_edges: dict[str, Any]
) -> OutputPlan | None:
    statements = backward_slice(body, output)
    if statements is None:
        return None
    input_reads, cross_reads = classify_reads(tasklet, body, output, statements)
    # An input connector without an edge, or an output read before anything assigns it, has no value.
    if any(name not in in_edges for name in input_reads):
        return None
    code = "\n".join(f"{body.targets[index]} = {ast.unparse(body.values[index])}" for index in statements)
    return OutputPlan(output, code, input_reads, cross_reads)


def output_edges(tasklet: dace.nodes.Tasklet, state: dace.SDFGState) -> dict[str, Any] | None:
    edges: dict[str, Any] = {}
    for edge in state.out_edges(tasklet):
        if edge.src_conn is None and edge.data.is_empty():
            continue
        if edge.src_conn in edges or edge.data.data is None:
            return None
        edges[edge.src_conn] = edge
    if edges.keys() != tasklet.out_connectors.keys():
        return None
    return edges


def reads_output(by_conn: dict[str, OutputPlan], consumer: str, producer: str) -> bool:
    pending = list(by_conn[consumer].cross_reads)
    seen: OrderedSet = OrderedSet()
    while pending:
        name = pending.pop()
        if name == producer:
            return True
        if name not in seen:
            seen.add(name)
            pending.extend(by_conn[name].cross_reads)
    return False


def same_array_writes_are_ordered(plans: list[OutputPlan], out_edges: dict[str, Any], facts: symbolic.Facts) -> bool:
    """Two writes to overlapping elements of one array keep their order only if the later output reads the earlier."""
    by_conn = {plan.out_conn: plan for plan in plans}
    for first, second in itertools.combinations(plans, 2):
        write = out_edges[first.out_conn]
        if overlaps_a_read(write, [out_edges[second.out_conn]], facts) and not reads_output(
            by_conn, second.out_conn, first.out_conn
        ):
            return False
    return True


def overlaps_a_read(write, reads: Iterable[Any], facts: symbolic.Facts) -> bool:
    for read in reads:
        if read.data.data != write.data.data:
            continue
        if read.data.subset is None or write.data.subset is None:
            return True
        if subsets.intersects(read.data.subset, write.data.subset, facts) is not symbolic.Truth.FALSE:
            return True
    return False


def writes_stay_whole(
    plans: dict[str, OutputPlan], in_edges: dict[str, Any], out_edges: dict[str, Any], facts: symbolic.Facts
) -> bool:
    """True if a split loses an order: another output reads the written element or an in-place write's value."""
    for conn, write in out_edges.items():
        others = [plan for plan in plans.values() if plan.out_conn != conn]
        if overlaps_a_read(write, [in_edges[name] for plan in others for name in plan.input_reads], facts):
            return True
        if any(reads_output(plans, plan.out_conn, conn) for plan in others) and overlaps_a_read(
            write, in_edges.values(), facts
        ):
            return True
    return False


def emission_order(tasklet: dace.nodes.Tasklet, plans: dict[str, OutputPlan]) -> list[OutputPlan]:
    placed: dict[str, OutputPlan] = {}
    while len(placed) < len(plans):
        for conn in tasklet.out_connectors:
            if conn not in placed and all(name in placed for name in plans[conn].cross_reads):
                placed[conn] = plans[conn]
                break
    return list(placed.values())


def plan_output_split(
    tasklet: dace.nodes.Tasklet, state: dace.SDFGState, symbol_lifted_data: OrderedSet
) -> list[OutputPlan] | None:
    """One plan per output in emission order, or ``None`` to keep ``tasklet`` whole."""
    if tasklet.code.language != dace.dtypes.Language.Python:
        return None
    body = straight_line_body(tasklet)
    out_edges = None if body is None else output_edges(tasklet, state)
    if out_edges is None:
        return None
    in_edges = {edge.dst_conn: edge for edge in state.in_edges(tasklet) if edge.dst_conn is not None}
    if any(edge.data.data in symbol_lifted_data for edge in out_edges.values()):
        return None
    plans = {output: plan_output(tasklet, body, output, in_edges) for output in tasklet.out_connectors}
    facts = SymbolResolver().facts_at(state, tasklet)
    if None in plans.values() or writes_stay_whole(plans, in_edges, out_edges, facts):
        return None
    ordered = emission_order(tasklet, plans)
    if not same_array_writes_are_ordered(ordered, out_edges, facts):
        return None
    return ordered


def route_read_output_to_destination(
    state: dace.SDFGState, label: str, produced: dace.nodes.AccessNode, out_edge
) -> None:
    """A same-array copy into an access node; a map exit rejects that copy, so a store tasklet there."""
    if isinstance(out_edge.dst, dace.nodes.AccessNode):
        forward = copy.deepcopy(out_edge.data)
        forward.other_subset = copy.deepcopy(forward.subset)
        state.add_edge(produced, None, out_edge.dst, out_edge.dst_conn, forward)
    else:
        store = state.add_tasklet(
            name=f"{label}_store", inputs={"_store_in"}, outputs={"_store_out"}, code="_store_out = _store_in"
        )
        state.add_edge(produced, None, store, "_store_in", copy.deepcopy(out_edge.data))
        state.add_edge(store, "_store_out", out_edge.dst, out_edge.dst_conn, copy.deepcopy(out_edge.data))


def connect_inputs(
    state: dace.SDFGState,
    split: dace.nodes.Tasklet,
    plan: OutputPlan,
    original_in_edges: list[Any],
    out_edges: dict[str, Any],
    produced: dict[str, dace.nodes.AccessNode],
    scope_entry,
) -> None:
    in_edges = {edge.dst_conn: edge for edge in original_in_edges if edge.dst_conn is not None}
    for edge in original_in_edges:
        if edge.dst_conn is None:
            state.add_edge(edge.src, edge.src_conn, split, None, dace.Memlet())
    for conn in plan.input_reads:
        edge = in_edges[conn]
        state.add_edge(edge.src, edge.src_conn, split, conn, copy.deepcopy(edge.data))
    for conn in plan.cross_reads:
        state.add_edge(produced[conn], None, split, conn, copy.deepcopy(out_edges[conn].data))
    # A tasklet reading nothing would float out of its scope.
    if scope_entry is not None and state.in_degree(split) == 0:
        state.add_edge(scope_entry, None, split, None, dace.Memlet())


def write_output(
    state: dace.SDFGState,
    split: dace.nodes.Tasklet,
    plan: OutputPlan,
    out_edge,
    produced: dict[str, dace.nodes.AccessNode],
    read_outputs: OrderedSet,
) -> None:
    """Connect the output of ``split``; a value a later output reads is kept on an access node of its array."""
    if plan.out_conn not in read_outputs:
        state.add_edge(split, plan.out_conn, out_edge.dst, out_edge.dst_conn, copy.deepcopy(out_edge.data))
        return
    produced[plan.out_conn] = state.add_access(out_edge.data.data)
    state.add_edge(split, plan.out_conn, produced[plan.out_conn], None, copy.deepcopy(out_edge.data))
    route_read_output_to_destination(state, split.label, produced[plan.out_conn], out_edge)


def chain_islands(state: dace.SDFGState, emitted: list[dace.nodes.Tasklet]) -> None:
    for first, second in zip(emitted, emitted[1:]):
        if second not in nx.weakly_connected_component(state.nx, first):
            state.add_edge(first, None, second, None, dace.Memlet())


def emit_output_split(tasklet: dace.nodes.Tasklet, state: dace.SDFGState, plans: list[OutputPlan]) -> None:
    """Replace ``tasklet`` by one tasklet per plan, in plan order, wired to its edges as they are now."""
    out_edges = {edge.src_conn: edge for edge in state.out_edges(tasklet) if edge.src_conn is not None}
    original_in_edges = list(state.in_edges(tasklet))
    ordering_out = [edge for edge in state.out_edges(tasklet) if edge.src_conn is None]
    scope_entry = state.entry_node(tasklet)
    read_outputs = OrderedSet(name for plan in plans for name in plan.cross_reads)
    # The split tasklets take over every edge, so no ordering edge is left to keep
    state.detach_node(tasklet)
    produced: dict[str, dace.nodes.AccessNode] = {}
    emitted: list[dace.nodes.Tasklet] = []
    for plan in plans:
        split = state.add_tasklet(
            f"{tasklet.label}_out_{plan.out_conn}",
            dict.fromkeys(plan.input_reads | plan.cross_reads),
            {plan.out_conn: None},
            plan.code,
        )
        connect_inputs(state, split, plan, original_in_edges, out_edges, produced, scope_entry)
        write_output(state, split, plan, out_edges[plan.out_conn], produced, read_outputs)
        for edge in ordering_out:
            state.add_edge(split, None, edge.dst, edge.dst_conn, dace.Memlet())
        emitted.append(split)
    # Inside a scope every split tasklet hangs off the scope entry; only a state's top level can fall apart.
    if scope_entry is None:
        chain_islands(state, emitted)


@properties.make_properties
@transformation.explicit_cf_compatible
class SplitTasklets(ppl.Pass):
    """
    Splits tasklets into one tasklet per output, then into one tasklet per primitive operation.

    ``split_multi_output`` slices each output of a straight-line Python tasklet; unsound splits stay whole.
    ``split_operations`` splits single-output bodies into single-op tasklets; per-output ones wait for the next run.
    """

    CATEGORY: str = "Optimization Preparation"

    split_multi_output = properties.Property(
        dtype=bool, default=True, desc="Split a multi-output tasklet into one tasklet per output"
    )
    split_operations = properties.Property(
        dtype=bool, default=True, desc="Split each output's expression into one operation per tasklet"
    )
    validate = properties.Property(dtype=bool, default=True, desc="Validate the SDFG after splitting")

    def __init__(self, split_multi_output: bool = True, split_operations: bool = True, validate: bool = True) -> None:
        super().__init__()
        self.split_multi_output = split_multi_output
        self.split_operations = split_operations
        self.validate = validate

    def modifies(self) -> ppl.Modifies:
        return ppl.Modifies.Tasklets | ppl.Modifies.Descriptors | ppl.Modifies.AccessNodes | ppl.Modifies.Edges

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def depends_on(self):
        return []

    tmp_access_identifier = "_split_"

    def next_split_index(self, sdfg: SDFG) -> int:
        """First split-scalar index not already used anywhere in ``sdfg``.

        Split scalars are named ``<ssa_var>_split_<index>``, which is a pure function of the
        per-tasklet index. Restarting the index at 0 on every run therefore re-issues the
        previous run's names for entirely unrelated intermediates -- two independent SSA
        values aliasing one register scalar. The pipeline does run the pass twice (canonicalize
        splits, then the vectorizer splits again), so the index continues past what is there.
        """
        pattern = re.compile(re.escape(self.tmp_access_identifier) + r"(\d+)$")
        highest = -1
        for nested in sdfg.all_sdfgs_recursive():
            for name in nested.arrays:
                match = pattern.search(name)
                if match is not None:
                    highest = max(highest, int(match.group(1)))
        return highest + 1

    def token_split_variable_names(self, string_to_check: str) -> OrderedSet:
        """
        Split a code string into identifier tokens, dropping whitespace and brackets.

        Used as a fallback when SymPy cannot parse the tasklet (e.g. nested comparisons).

        :param string_to_check: The tasklet code to tokenize.
        :returns: The set of identifier-like tokens in the string.
        """
        # Keep the delimiters so adjacent identifiers stay separated.
        tokens = re.split(r"(\s+|[()\[\]])", string_to_check)
        return OrderedSet(
            token.strip() for token in tokens if token not in ["[", "]", "(", ")"] and token.isidentifier()
        )

    def _add_missing_symbols(self, sdfg: SDFG) -> OrderedSet:
        """
        Register interstate-edge assignment targets that are not yet declared symbols.

        The dtype is inferred from the arrays/symbols referenced on the right-hand side,
        preferring the widest float and falling back to ``float64`` when nothing matches --
        UNLESS the whole right-hand side is an explicit dace integer typecast
        (``dace.int64(x)`` etc., parsed to the ``symbolic.int64`` sympy ``Function``), in which
        case the cast's kind wins outright: a ``dace.int64(<float expr>)`` truncates to an
        integer in C++ even though every atom in ``<float expr>`` is float64, so the atom-priority
        heuristic below (which always prefers float64 over int64) would silently drop the cast
        and hand back a float-typed symbol.

        :param sdfg: The SDFG to scan (recursively into nested SDFGs).
        :returns: The names of the symbols that were added (empty if the symbol table was already complete).
        """
        added: OrderedSet = OrderedSet()
        for state in sdfg.states():
            for node in state.nodes():
                if isinstance(node, dace.nodes.NestedSDFG):
                    added |= self._add_missing_symbols(node.sdfg)
        for e in sdfg.all_interstate_edges():
            for k, v in e.data.assignments.items():
                if k not in sdfg.symbols:
                    symexpr = dace.symbolic.SymExpr(v)
                    cast_dtype = (
                        dace.dtypes.TYPECLASS_BY_NAME.get(symexpr.func.__name__)
                        if isinstance(symexpr, sympy.Basic)
                        else None
                    )
                    if cast_dtype is not None:
                        if cast_dtype in dace.dtypes.INTEGER_TYPES:
                            sdfg.add_symbol(k, cast_dtype)
                            added.add(k)
                            continue
                    dtypes = OrderedSet()
                    # Array accesses ``arr[i]`` are ``Subscript`` nodes; their names
                    # come from ``arrays`` (the old ``atoms(Function).name`` form no
                    # longer reports the array head after the subscript rework).
                    funcs = list(dace.symbolic.arrays(symexpr))
                    for token in funcs:
                        if str(token) in sdfg.arrays:
                            dtypes.add(sdfg.arrays[str(token)].dtype)
                        if str(token) in sdfg.symbols:
                            dtypes.add(sdfg.symbols[str(token)])
                    dtype_priority = [
                        dace.float64,
                        dace.float32,
                        dace.int64,
                        dace.uint64,
                        dace.int32,
                        dace.uint32,
                        dace.int16,
                        dace.uint16,
                        dace.int8,
                        dace.uint8,
                        dace.bool_,
                    ]
                    ktype = None
                    if len(dtypes) > 0:
                        for dt in dtype_priority:
                            if dt in dtypes:
                                ktype = dt
                                break
                    if ktype is None:
                        for token in symexpr.free_symbols:
                            if str(token) in sdfg.arrays:
                                dtypes.add(sdfg.arrays[str(token)].dtype)
                            if str(token) in sdfg.symbols:
                                dtypes.add(sdfg.symbols[str(token)])
                    if len(dtypes) > 0:
                        for dt in dtype_priority:
                            if dt in dtypes:
                                ktype = dt
                                break
                    if ktype is None:
                        ktype = dace.float64
                    sdfg.add_symbol(k, ktype)
                    added.add(k)
        return added

    def _symbol_lifted_data(self, sdfg: SDFG) -> OrderedSet:
        """
        Collect the data names read by an interstate-edge assignment right-hand side.

        A scalar promoted to a symbol on an interstate edge (e.g. ``__sym_off = off``,
        an index symbol the frontend lifts out of ``a[off]``) is reconstructed
        symbolically downstream from the *single* tasklet that computes it. Splitting
        that producer across intermediate register transients leaves the downstream
        propagation referencing a transient that is local to another state, so such
        producers must be left intact.

        :param sdfg: The SDFG to scan (recursively into nested SDFGs).
        :returns: The set of data names read by any interstate-edge assignment.
        """
        names: OrderedSet = OrderedSet()
        for e in sdfg.all_interstate_edges():
            for v in e.data.assignments.values():
                try:
                    symexpr = dace.symbolic.pystr_to_symbolic(v)
                except Exception:
                    continue
                names.update(str(s) for s in symexpr.free_symbols)
                names.update(str(s) for s in dace.symbolic.arrays(symexpr))
        return names

    def apply_pass(self, sdfg: SDFG, pipeline_results) -> dict[str, OrderedSet] | None:
        """
        Split every multi-output and every multi-operation Python tasklet, as the knobs select.

        :param sdfg: The SDFG to transform in place.
        :param pipeline_results: Results of prior passes in the pipeline (unused).
        :returns: ``{'added_symbols': <symbol names>, 'split_tasklets': <names of the tasklets that were split>}``,
                  or ``None`` if nothing was declared and no tasklet was split.
        """
        added_symbols = self._add_missing_symbols(sdfg) if self.split_operations else OrderedSet()
        symbol_lifted_data = self._symbol_lifted_data(sdfg) if self.split_operations else None
        planned = self.plan_outputs(sdfg, symbol_lifted_data) if self.split_multi_output else []
        split_names = self.split_into_operations(sdfg, symbol_lifted_data) if self.split_operations else OrderedSet()
        # Emitted after the operation split, so a per-output tasklet keeps its body until the next run.
        for tasklet, state, plans in planned:
            emit_output_split(tasklet, state, plans)
        split_names |= OrderedSet(entry[0].name for entry in planned)
        if self.validate:
            sdfg.validate()
        if not added_symbols and not split_names:
            return None
        return {"added_symbols": added_symbols, "split_tasklets": split_names}

    def plan_outputs(
        self, sdfg: SDFG, symbol_lifted_data: OrderedSet | None
    ) -> list[tuple[Any, dace.SDFGState, list[OutputPlan]]]:
        """Plan the per-output split of every multi-output tasklet that splits soundly."""
        planned = []
        for node, state in sdfg.all_nodes_recursive():
            if not isinstance(node, dace.nodes.Tasklet) or len(node.out_connectors) < 2:
                continue
            if symbol_lifted_data is None:
                symbol_lifted_data = self._symbol_lifted_data(sdfg)
            plans = plan_output_split(node, state, symbol_lifted_data)
            if plans is not None:
                planned.append((node, state, plans))
        return planned

    def split_into_operations(self, sdfg: SDFG, symbol_lifted_data: OrderedSet) -> OrderedSet:
        """Split every single-output multi-operation tasklet into single-op tasklets; returns their names."""
        split_access_counter = self.next_split_index(sdfg)

        tasklets_to_split = list()  # tasklet, parent_graph, ssa_statements
        for n, g in sdfg.all_nodes_recursive():
            if isinstance(n, dace.nodes.Tasklet):
                c: CodeBlock = n.code
                if len(n.out_connectors) > 1:
                    continue

                # Leave a conditional-write tasklet (``if cond: out = e`` -- the frontend's
                # ``A[mask] = value`` form, newast.py:2868) intact. It is not straight-line,
                # so the SSA split below mangles it into a dangling map connector; instead
                # ``ConvertTaskletsToTileOps`` lowers it to a masked ``TileScatter`` (the mask
                # ``cond`` gates the store, no old-value read).
                try:
                    _body = ast.parse(c.as_string).body
                    if len(_body) == 1 and isinstance(_body[0], ast.If) and not _body[0].orelse:
                        continue
                except (SyntaxError, ValueError):
                    pass

                # Leave intact a producer whose scalar output is symbol-lifted on an
                # interstate edge (the value is reconstructed symbolically downstream
                # from this one tasklet; splitting it would expose an intermediate
                # transient that is local to another state).
                if any(oe.data is not None and oe.data.data in symbol_lifted_data for oe in g.out_edges(n)):
                    continue

                input_types = OrderedSet()
                for ie in g.in_edges(n):
                    if ie.data is None:
                        continue
                    if ie.data.data is None:
                        continue
                    if isinstance(g.sdfg.arrays[ie.data.data], dace.data.NonMaterial):
                        continue
                    input_types.add(g.sdfg.arrays[ie.data.data].dtype)

                # Collect symbolic types
                try:
                    tokens = c.as_string.split(" = ")
                    assert len(tokens) == 2
                    lhs = tokens[0].strip()
                    rhs = tokens[1].strip()
                    code_expr_rhs = dace.symbolic.SymExpr(rhs)
                    code_expr_lhs = dace.symbolic.SymExpr(lhs)
                    for free_sym in code_expr_rhs.free_symbols.union(code_expr_lhs.free_symbols):
                        if str(free_sym) in g.sdfg.symbols:
                            input_types.add(g.sdfg.symbols[str(free_sym)])
                except Exception:
                    # Nested comparisons might make symexpr / sympify crash
                    code_tokens = self.token_split_variable_names(c.as_string)
                    for free_sym in code_tokens:
                        if str(free_sym) in g.sdfg.symbols:
                            input_types.add(g.sdfg.symbols[str(free_sym)])

                # Loop-region iterators (e.g. ``_loop_it_0``) are int64 index
                # variables -- the tile path materialises an int64 lane-id tile for
                # them -- but they are not registered in ``sdfg.symbols`` (only
                # interstate-assignment targets are; see ``_add_missing_symbols``).
                # Without counting them the width inference sees only a narrower
                # visible symbol and mis-types an iterator-fed integer intermediate:
                # TSVC s315 ``(7 * _loop_it_0) % LEN_1D`` with ``LEN_1D`` int32 yields
                # an int32 intermediate that then narrows the int64 iterator operand.
                # Count each unregistered free symbol as int64.
                for free_sym in n.free_symbols:
                    if str(free_sym) not in g.sdfg.symbols:
                        input_types.add(dace.int64)

                # Best-effort *fallback* dtype, used only for an intermediate that the
                # rigorous per-statement inference below cannot type (e.g. an
                # unparseable nested compare). Promote ALL input operand types together
                # via the DaCe promotion lattice (``result_type_of``) rather than a
                # hard-coded float/int bucket -- this covers every dtype uniformly
                # (bool, int8..int64, float16/32/64, complex64/128) with the standard
                # widening rules (same-kind widening; int promotes to float; real
                # promotes to complex).
                if input_types:
                    input_type = functools.reduce(dace.dtypes.result_type_of, input_types)
                else:
                    # Default to float when the tasklet consists purely of constants.
                    input_type = dace.float64

                if c.language == dace.dtypes.Language.Python:
                    ssa_statements = to_ssa(c.as_string)
                    # Strictly MORE than one statement: the rewrite below removes the tasklet first
                    # and rebuilds it from ``ssa_statements``, so an empty list -- ``to_ssa``
                    # declining a body it will not lower -- would delete the tasklet and every one
                    # of its edges and put nothing back, orphaning its source access nodes
                    # ("Isolated node"). A single statement is already split.
                    if len(ssa_statements) > 1:
                        # Rigorously infer EACH split intermediate's type from its
                        # operands (DaCe promotion: same-kind widening, fp32->fp64,
                        # int32->int64, complex64->complex128, ...) instead of stamping
                        # the whole chain with one coarse ``input_type``. The leaf types
                        # are the input connectors' array dtypes and the body symbols
                        # (unregistered ones -- e.g. loop iterators -- are int64 index
                        # vars). ``input_type`` stays as the best-effort fallback for any
                        # intermediate the inference cannot type.
                        leaf_types = {}
                        for ie in g.in_edges(n):
                            if ie.data is not None and ie.data.data is not None and ie.dst_conn is not None:
                                leaf_types[ie.dst_conn] = g.sdfg.arrays[ie.data.data].dtype
                        for free_sym in n.free_symbols:
                            nm = str(free_sym)
                            leaf_types[nm] = g.sdfg.symbols[nm] if nm in g.sdfg.symbols else dace.int64
                        inferred = _infer_ssa_intermediate_types(ssa_statements, leaf_types, input_type)
                        tasklets_to_split.append((n, g, ssa_statements, input_type, inferred))

        # Names are collected here, before the rewrites below detach the tasklets from their states.
        split_names = OrderedSet(t.name for t, *_ in tasklets_to_split)

        # Previous tasklet:
        # i1 -> |         |
        # i2 -> | tasklet | -> o1
        # i3 -> |         |
        # Now they need to be split e.g.:
        # i1 -> |         |
        # i2 -> | tasklet | -> tmp1 -> |         |
        #                        i3 -> | tasklet | -> o1

        for tasklet, state, ssa_statements, input_type, inferred in tasklets_to_split:
            assert isinstance(state, dace.SDFGState)
            assert isinstance(tasklet, dace.nodes.Tasklet)
            assert tasklet in state.nodes()
            scope = state.scope_dict()
            tasklet_output_edges = state.out_edges(tasklet)

            tasklet_in_degree = state.in_degree(tasklet)
            tasklet_in_edges = state.in_edges(tasklet)
            # The scope entry (MapEntry) the tasklet lives under, captured before it
            # is removed. A split sub-tasklet whose SSA statement is symbol-only (e.g.
            # ``__t1 = double(N)`` -- N is a symbol inlined into the body, so the
            # sub-tasklet has NO data inputs) would otherwise have zero in-edges and
            # float OUTSIDE this scope, corrupting scope_dict and making the
            # transient-feeding edges cross into the scope illegally ("sink node should
            # be a data node"). Every such sub-tasklet is anchored to ``scope_entry``
            # with an empty dependency memlet so it stays within the map.
            scope_entry = state.entry_node(tasklet)
            # A body name is a symbol (to be inlined) rather than a data input
            # connector iff it is in scope as a symbol. ``symbols_defined_at`` and
            # ``sdfg.symbols`` miss loop-region iterators (e.g. ``_loop_it_0``),
            # so we also add the original tasklet's own ``free_symbols``: those are
            # exactly the names it reads that are not connectors, i.e. its symbols.
            available_symbols = OrderedSet(str(s) for s in state.symbols_defined_at(tasklet))
            available_symbols |= OrderedSet(str(s) for s in sdfg.symbols.keys())
            available_symbols |= OrderedSet(tasklet.free_symbols)
            # The split tasklets take over the edges; the ordering edges move to the first and last of them below
            ordering_in = [e for e in tasklet_in_edges if e.dst_conn is None and e.data.is_empty()]
            ordering_out = [e for e in tasklet_output_edges if e.src_conn is None and e.data.is_empty()]
            # Token edges move to the split tasklets; detaching the tasklet would delete their tokens
            token_edges = [
                edge
                for edge in tasklet_in_edges + tasklet_output_edges
                if edge.data.data is not None and isinstance(state.sdfg.arrays[edge.data.data], dace.data.NonMaterial)
            ]
            for edge in token_edges:
                state.remove_edge(edge)
            state.detach_node(tasklet)
            # Variables assigned by a comparison / boolean SSA statement hold a bool;
            # their split transient must be typed bool (mask / ITE-cond contract), not
            # the numeric ``input_type``.
            bool_vars = OrderedSet(
                lhs for stmt in ssa_statements if _ssa_lhs_is_bool(stmt) for lhs in _get_vars(stmt)[0]
            )
            added_tasklets = list()
            for i, ssa_statement in enumerate(ssa_statements):  # Since SSA we are going to add in a line
                lhs_vars, rhs_vars = _get_vars(ssa_statement)
                assert "True" not in rhs_vars
                assert "False" not in rhs_vars

                # Symbols read in the body become inlined values, not input connectors.
                # ``dict.fromkeys`` and not a set: these names become the tasklet's input
                # connectors and its in-edges, so their order is observable in the emitted SDFG.
                rhs_vars = dict.fromkeys(v for v in rhs_vars if v not in available_symbols)
                assert len(lhs_vars) == 1
                t = state.add_tasklet(
                    name=f"{tasklet.name}_split_{i}",
                    inputs=dict.fromkeys(rhs_vars),
                    outputs=dict.fromkeys(lhs_vars),
                    code=ssa_statement,
                )
                for rhs_var in rhs_vars:
                    t.add_in_connector(rhs_var)
                for lhs_var in lhs_vars:
                    t.add_out_connector(lhs_var)
                added_tasklets.append(t)

            added_accesses = dict()
            for i, t in enumerate(added_tasklets):
                assert isinstance(t, dace.nodes.Tasklet)
                # First do inputs
                if i == 0:  # First new tasklet
                    # The inputs should be available in the input data
                    # This might not be matched if a symbol is used in the tasklet
                    # for example X = dace.float64(symbol)
                    matched_in_conns = OrderedSet()
                    for in_conn in t.in_connectors:
                        matching_in_edges = [ie for ie in tasklet_in_edges if ie.dst_conn == in_conn]
                        assert len(matching_in_edges) <= 1, (
                            f"Required 1 matching in edge always, found: {matching_in_edges}, original tasklet code: {tasklet.code.as_string}, current tasklet code: {t.code.as_string}"
                        )

                        if len(matching_in_edges) > 0:
                            matching_in_edge = matching_in_edges[0]

                            state.add_edge(
                                matching_in_edge.src,
                                matching_in_edge.src_conn,
                                t,
                                in_conn,
                                copy.deepcopy(matching_in_edge.data),
                            )
                            matched_in_conns.add(in_conn)

                    for in_conn in list(t.in_connectors.keys()):
                        if in_conn not in matched_in_conns:
                            t.remove_in_connector(in_conn)

                    # dace.float64(symbol) has no sources after split,
                    # but if we for example inside a map we need to add a dependency edge
                    if len(matched_in_conns) == 0 and tasklet_in_degree > 0:
                        for ie in tasklet_in_edges:
                            if not ie.data.is_empty() and not isinstance(
                                state.sdfg.arrays.get(ie.data.data), dace.data.NonMaterial
                            ):
                                if isinstance(ie.src, dace.nodes.CodeNode) and scope[ie.src] == scope[tasklet]:
                                    state.add_dependency(ie.src, t)
                                else:
                                    state.add_edge(ie.src, None, t, None, dace.memlet.Memlet())
                else:
                    # Input comes from transient accesses (each unique and needs to be added to the SDFG)
                    # or from the unused in edges
                    for in_conn in t.in_connectors.keys():
                        matching_in_edges = [ie for ie in tasklet_in_edges if ie.dst_conn == in_conn]
                        if len(matching_in_edges) == 0:
                            array_name = f"{in_conn}{self.tmp_access_identifier}{split_access_counter}"
                            if array_name not in state.sdfg.arrays:
                                state.sdfg.add_scalar(
                                    name=array_name,
                                    dtype=dace.bool_ if in_conn in bool_vars else inferred.get(in_conn, input_type),
                                    storage=dace.dtypes.StorageType.Register,
                                    transient=True,
                                )
                                # Descriptor and access node are created together, so a new
                                # descriptor means no access node exists yet. ``next_split_index``
                                # keeps the name clear of earlier runs; without it this fires.
                                assert array_name not in added_accesses
                                added_accesses[array_name] = state.add_access(array_name)
                            state.add_edge(
                                added_accesses[array_name],
                                None,
                                t,
                                in_conn,
                                dace.memlet.Memlet.from_array(
                                    dataname=array_name, datadesc=state.sdfg.arrays[array_name]
                                ),
                            )
                        else:
                            assert len(matching_in_edges) == 1
                            matching_in_edge = matching_in_edges[0]
                            state.add_edge(
                                matching_in_edge.src,
                                matching_in_edge.src_conn,
                                t,
                                in_conn,
                                copy.deepcopy(matching_in_edge.data),
                            )

                # Then do the outputs
                if i == len(added_tasklets) - 1:  # last tasklet
                    # The outputs should be available in the output data
                    for out_conn in t.out_connectors:
                        matching_out_edges = [oe for oe in tasklet_output_edges if oe.src_conn == out_conn]
                        assert len(matching_out_edges) == 1
                        matching_out_edge = matching_out_edges[0]
                        state.add_edge(
                            t,
                            out_conn,
                            matching_out_edge.dst,
                            matching_out_edge.dst_conn,
                            copy.deepcopy(matching_out_edge.data),
                        )
                else:
                    # Output should have been added already
                    assert len(t.out_connectors) == 1
                    out_conn = next(iter(t.out_connectors))
                    array_name = f"{out_conn}{self.tmp_access_identifier}{split_access_counter}"
                    if array_name not in state.sdfg.arrays:
                        state.sdfg.add_scalar(
                            name=array_name,
                            dtype=dace.bool_ if out_conn in bool_vars else inferred.get(out_conn, input_type),
                            storage=dace.dtypes.StorageType.Register,
                            transient=True,
                        )
                        assert array_name not in added_accesses
                        added_accesses[array_name] = state.add_access(array_name)
                    state.add_edge(
                        t,
                        out_conn,
                        added_accesses[array_name],
                        None,
                        dace.memlet.Memlet.from_array(dataname=array_name, datadesc=state.sdfg.arrays[array_name]),
                    )

            for edge in ordering_in:
                if isinstance(edge.src, dace.nodes.CodeNode) and scope[edge.src] == scope[tasklet]:
                    state.add_dependency(edge.src, added_tasklets[0])
                elif not any(e.src is edge.src for e in state.in_edges(added_tasklets[0])):
                    state.add_edge(edge.src, edge.src_conn, added_tasklets[0], None, dace.memlet.Memlet(None))
            for edge in ordering_out:
                if isinstance(edge.dst, dace.nodes.CodeNode) and scope[edge.dst] == scope[tasklet]:
                    state.add_dependency(added_tasklets[-1], edge.dst)
                else:
                    state.add_edge(added_tasklets[-1], None, edge.dst, edge.dst_conn, dace.memlet.Memlet(None))
            for edge in token_edges:
                if edge.src is tasklet:
                    state.add_edge(added_tasklets[-1], None, edge.dst, None, edge.data)
                else:
                    state.add_edge(edge.src, None, added_tasklets[0], None, edge.data)

            # Anchor every sub-tasklet that ended up with NO incoming edge into the
            # original scope. A symbol-only SSA statement (``__t1 = double(N)``) has no
            # data inputs, so its sub-tasklet has zero in-edges; without an edge from
            # the scope entry it floats outside the map (the i==0 branch only anchors
            # the FIRST sub-tasklet). The empty dependency memlet from ``scope_entry``
            # keeps it inside the map scope (top-level tasklets, scope_entry=None, are
            # legitimately allowed to be sources and need no anchor).
            if scope_entry is not None:
                for t in added_tasklets:
                    if state.in_degree(t) == 0:
                        state.add_edge(scope_entry, None, t, None, dace.memlet.Memlet(None))

            split_access_counter += 1

        return split_names
