# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Analyses of loop regions: bounds, stride, assignments and trip count."""

import ast
from collections.abc import Mapping

import sympy

from dace import dtypes, symbolic
from dace.frontend.python import astutils
from dace.sdfg.scope_owners import interstate_bound_names
from dace.sdfg.state import LoopRegion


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


def range_holds(
    loop: LoopRegion,
    bounds: tuple[symbolic.SymbolicType, symbolic.SymbolicType, symbolic.SymbolicType],
    types: Mapping[str, dtypes.typeclass],
) -> bool:
    """Whether the iterator stays within its bounds in every iteration. False if the body changes a bound or the iterator.

    :param loop: The loop.
    :param bounds: The start, the inclusive end and the step of the loop.
    :param types: The types of the names visible around the loop.
    """
    iterator = loop.loop_variable
    start, end, step = (sympy.sympify(bound) for bound in bounds)
    reads = {name for bound in (start, end, step) for name in symbolic.free_symbols_and_functions(bound)}
    reads |= {name for bound in (start, end, step) for name in symbolic.arrays(bound)}
    if iterator in symbolic.free_symbols_and_functions(start) or reads & loop.sdfg.arrays.keys():
        return False
    if interstate_bound_names(loop, loop) & (reads | {iterator}):
        return False
    if loop.new_symbols(types).get(iterator) not in dtypes.INTEGER_TYPES or end.atoms(sympy.Float):
        return False
    if any(types.get(name, symbolic.DEFAULT_SYMBOL_TYPE) not in dtypes.INTEGER_TYPES for name in reads):
        return False
    return step.is_positive == ("<" in symbolic.pystr_to_symbolic(loop.loop_condition.as_string).rel_op)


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


def loop_provably_at_most_one_iteration(loop: LoopRegion) -> bool:
    """Whether ``loop`` provably runs at most once (zero or one iterations).

    Such a loop carries no cross-iteration dependence by construction, so it is trivially DOALL --
    a ``LoopToMap`` can map it without any dependence analysis. Restricted to the unit ascending
    stride so the inclusive trip count is exactly ``end - start + 1``; the loop runs at most once iff
    ``end <= start``. Conservative: returns ``False`` whenever the bound cannot be proven.
    """
    start = get_init_assignment(loop)
    end = get_loop_end(loop)  # inclusive
    step = get_loop_stride(loop)
    facts = loop.sdfg.facts()
    if start is None or end is None or step is None or symbolic.simplify(step, facts) != 1:
        return False
    return symbolic.provably_le(symbolic.simplify(end, facts), symbolic.simplify(start, facts), facts)
