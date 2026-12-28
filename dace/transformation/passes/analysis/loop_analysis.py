# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Various analyses concerning LopoRegions, and utility functions to get information about LoopRegions for other passes.
"""

import ast
from collections.abc import Mapping

import sympy

from dace import dtypes, symbolic
from dace.frontend.python import astutils
from dace.sdfg.state import LoopRegion
from dace.sdfg.symbol_scopes import interstate_bound_names


def get_loop_end(loop: LoopRegion) -> symbolic.SymbolicType | None:
    """
    Parse a loop region to identify the end value of the iteration variable under normal loop termination (no break).
    """
    if loop.loop_variable is None or loop.loop_variable == "":
        return None
    end: symbolic.SymbolicType | None = None
    a = sympy.Wild("a")
    condition = symbolic.pystr_to_symbolic(loop.loop_condition.as_string)
    itersym = symbolic.pystr_to_symbolic(loop.loop_variable)
    match = condition.match(itersym < a)
    if match:
        end = match[a] - 1
    if end is None:
        match = condition.match(itersym <= a)
        if match:
            end = match[a]
    if end is None:
        match = condition.match(itersym > a)
        if match:
            end = match[a] + 1
    if end is None:
        match = condition.match(itersym >= a)
        if match:
            end = match[a]
    return end


def header_has_true_division(loop: LoopRegion) -> bool:
    """Whether a statement or the condition of the loop contains ``/``. See ``symbolic.has_true_division``."""
    header = (loop.init_statement, loop.loop_condition, loop.update_statement)
    return any(code is not None and symbolic.has_true_division(code.as_string) for code in header)


def iterator_range(
    loop: LoopRegion, types: Mapping[str, dtypes.typeclass]
) -> tuple[sympy.Expr, sympy.Expr, sympy.Expr] | None:
    """The first value, inclusive last value and step of the iterator, or None if it may leave this range.

    :param loop: The loop.
    :param types: The types of the names visible around the loop.
    """
    if loop.inverted or header_has_true_division(loop):
        return None
    iterator = loop.loop_variable
    values = (get_init_assignment(loop), get_loop_end(loop), get_loop_stride(loop))
    start, end, step = (None if value is None else symbolic.provable_expression(value) for value in values)
    if start is None or end is None or step is None:
        return None
    reads = {str(free) for bound in (start, end, step) for free in bound.free_symbols}
    known = {**types, **loop.new_symbols(types)}
    if not all(known.get(name) in dtypes.INTEGER_TYPES for name in {iterator} | reads):
        return None
    # The body may change a bound or the iterator
    if iterator in map(str, start.free_symbols) or interstate_bound_names(loop, loop) & (reads | {iterator}):
        return None
    ascends = "<" in symbolic.pystr_to_symbolic(loop.loop_condition.as_string).rel_op
    return (start, end, step) if (step.is_positive if ascends else step.is_negative) else None


def get_assignments(statement) -> dict[str, str]:
    """
    All ``name = expression`` assignments of a loop init or update statement (a code block may hold several
    statements, e.g. the loop variable plus loop-carried cursor symbols), as a name-to-expression dictionary.
    Statements that are not simple assignments are ignored.
    """
    if statement is None:
        return {}
    codes = statement.code if isinstance(statement.code, list) else [statement.code]
    assignments: dict[str, str] = {}
    for code in codes:
        visitor = astutils.FindAssignment()
        visitor.visit(code)
        assignments.update(visitor.assignments)
    return assignments


def assigned_names(statement) -> set[str]:
    """The names a loop init or update statement assigns. Skips the costly expressions of ``get_assignments``."""
    if statement is None:
        return set()
    codes = statement.code if isinstance(statement.code, list) else [statement.code]
    return {
        target.id
        for code in codes
        for node in ast.walk(code)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def get_init_assignment(loop: LoopRegion) -> symbolic.SymbolicType | None:
    """
    Parse a loop region's init statement to identify the exact init assignment expression.
    """
    init_stmt = loop.init_statement
    if init_stmt is None:
        return None

    init_codes_list = init_stmt.code if isinstance(init_stmt.code, list) else [init_stmt.code]
    assignments: dict[str, str] = {}
    for code in init_codes_list:
        visitor = astutils.FindAssignment()
        visitor.visit(code)
        if visitor.multiple:
            return None
        for assign in visitor.assignments:
            if assign in assignments:
                return None
            assignments[assign] = visitor.assignments[assign]

    if loop.loop_variable in assignments:
        return symbolic.pystr_to_symbolic(assignments[loop.loop_variable])

    return None


def get_update_assignment(loop: LoopRegion) -> symbolic.SymbolicType | None:
    """
    Parse a loop region's update statement to identify the exact update assignment expression.
    """
    update_stmt = loop.update_statement
    if update_stmt is None:
        return None

    update_codes_list = update_stmt.code if isinstance(update_stmt.code, list) else [update_stmt.code]
    assignments: dict[str, str] = {}
    for code in update_codes_list:
        visitor = astutils.FindAssignment()
        visitor.visit(code)
        if visitor.multiple:
            return None
        for assign in visitor.assignments:
            if assign in assignments:
                return None
            assignments[assign] = visitor.assignments[assign]

    if loop.loop_variable in assignments:
        return symbolic.pystr_to_symbolic(assignments[loop.loop_variable])

    return None


def get_loop_stride(loop: LoopRegion) -> symbolic.SymbolicType | None:
    update_assignment = get_update_assignment(loop)
    if update_assignment:
        return update_assignment - symbolic.pystr_to_symbolic(loop.loop_variable)
    return None


def loop_provably_at_most_one_iteration(loop: LoopRegion, facts: symbolic.Facts) -> bool:
    """Whether ``loop`` provably runs at most once (zero or one iterations).

    Such a loop carries no cross-iteration dependence by construction, so it is trivially DOALL --
    a ``LoopToMap`` can map it without any dependence analysis. Restricted to the unit ascending
    stride so the inclusive trip count is exactly ``end - start + 1``; the loop runs at most once iff
    ``end <= start``. Conservative: returns ``False`` whenever the bound cannot be proven.
    """
    start = get_init_assignment(loop)
    end = get_loop_end(loop)  # inclusive
    step = get_loop_stride(loop)
    if step != 1 or start is None or end is None or not symbolic.is_integral(start - end):
        return False
    return symbolic.provably_le(end, start, facts)
