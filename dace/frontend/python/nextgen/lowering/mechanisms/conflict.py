# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Conflict resolution for accumulations whose target element is only known at runtime (``hist[bin] += 1``).

The dataflow graph does not show whether two iterations write to the same element, so the frontend has to use the fact
that the statement is an accumulation. :mod:`dace.transformation.passes.write_conflict_resolution` handles all other
writes. :class:`~dace.frontend.python.nextgen.canonical.passes.NormalizeMapUpdates` rewrites other forms of updates.
"""

import ast

from dace.config import Config
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering.access import resolve_access
from dace.frontend.python.nextgen.lowering.registry import LoweringState

#: Operators that can be used for conflict resolution, which applies updates in any order. This requires
#: ``f(f(x, a), b) == f(f(x, b), a)``, apart from rounding errors, and thus excludes ``%``.
WCR_OPERATORS = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Pow: "**",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.BitAnd: "&",
}


def accumulation_wcr(statement: ast.stmt, state: LoweringState) -> str | None:
    """
    Returns the conflict resolution function for an accumulation into a data-dependent target, or None if it is not in a
    dataflow scope, the operator is unsupported, or ``frontend.avoid_wcr`` is set and iterations write different
    elements.

    :param statement: A canonical assignment, which is an accumulation if it has an ``augmented_op`` or
                      ``accumulation_function`` attribute.
    """
    if not state.emitter.in_dataflow_scope:
        return None
    function = getattr(statement, "accumulation_function", None)
    symbol = WCR_OPERATORS.get(type(getattr(statement, "augmented_op", None)))
    if function is None and symbol is None:
        return None
    if Config.get_bool("frontend", "avoid_wcr") and not writes_collide(statement.targets[0], state):
        return None
    return f"lambda x, y: {function}(x, y)" if function is not None else f"lambda x, y: x {symbol} y"


def accumulated_value(statement: ast.Assign) -> ast.expr | None:
    """Returns the operand of an accumulation that is not the target, or None if the value has another form."""
    if isinstance(statement.value, ast.BinOp):
        operands = [statement.value.left, statement.value.right]
    elif isinstance(statement.value, ast.Call) and len(statement.value.args) == 2:
        operands = statement.value.args
    else:
        return None
    # Statements that were augmented assignments have no ``accumulator_side`` and read the target on the left
    return operands[0 if getattr(statement, "accumulator_side", "left") == "right" else 1]


def writes_collide(target: ast.expr, state: LoweringState) -> bool:
    """Whether iterations of the surrounding maps may write the same element, as the subset lacks a map parameter."""
    params = state.emitter.enclosing_map_params
    if not params:
        return False
    try:
        access = resolve_access(target, state)
    except UnsupportedFeatureError:
        return True  # For example, an indirect target
    if access is None:
        return True
    free_symbols = {str(symbol) for symbol in access.subset.free_symbols}
    return not all(param in free_symbols for param in params)
