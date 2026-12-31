# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds slices that are not in the dimension they refer to. In Python, such a slice ends with the array, but DaCe programs
would access memory outside of it. This is an error when the program is parsed if it can be proven. Otherwise, the
program checks the bounds each time before it uses the slice if ``frontend.runtime_slice_checks`` is enabled, and does
not check them if it is not.

A check is a branch that leaves the program. Transformations such as ``LoopToMap`` do not apply to a loop that contains
one.
"""

import ast
from typing import Any

import sympy

from dace import data, symbolic
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.memlet_parser import MemletExpr
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: Two expressions, of which the first one is larger than the second one
_Comparison = tuple[sympy.Expr, sympy.Expr]

#: The start, end, axis, and size of a slice, for the message
_Range = tuple[Any, Any, int, Any]


def check_slices(access: MemletExpr, node: ast.Subscript, descriptor: data.Data, state: LoweringState) -> None:
    """
    Checks the bounds of the slices in a subscript: when the program is parsed if the result is known, and otherwise when
    it runs, if ``frontend.runtime_slice_checks`` is enabled.

    :param access: The result of :meth:`.AccessInference.parse_access` for the subscript.
    :param node: The subscript.
    :param descriptor: The array.
    :param state: The lowering state, to which the check is added.
    :raises DaceUsageError: If a slice is always out of range.
    """
    violations: dict[_Comparison, None] = {}
    axes: dict[int, None] = {}
    for axis, bound, in_range in state.inference.accesses.unproven_bounds(access, node, descriptor):
        size = symbolic.pystr_to_symbolic(descriptor.shape[axis])
        violations.update(dict.fromkeys(_violations(_in_repository(bound, state), size, in_range)))
        state.context.assume_in_range(bound, size)
        axes[axis] = None
    if not violations or not Config.get_bool("frontend", "runtime_slice_checks"):
        return
    ranges = []
    for axis in axes:
        start, end, _ = access.subset.ranges[axis]
        bounds = (_in_repository(each, state) for each in (start, end + 1))
        begin, stop = (each.args[0] if isinstance(each, symbolic.pyindex) else each for each in bounds)
        ranges.append((begin, stop, axis, symbolic.pystr_to_symbolic(descriptor.shape[axis])))
    _add_check(state.context.describe_expression(node), list(violations), ranges, state)


def _in_repository(value: Any, state: LoweringState) -> Any:
    """Replaces the names of scalars in the program by their values or containers."""
    replacements = {}
    for name in symbolic.symlist(symbolic.pystr_to_symbolic(value)):
        binding = state.context.resolve(name)
        if binding is not None and binding.kind == "container":
            known = state.context.symbolic_scalar_values.get(binding.container)
            replacements[name] = symbolic.symbol(binding.container) if known is None else known
    return symbolic.replace_symbols(symbolic.pystr_to_symbolic(value), symbolic.symbol_replacements(replacements))


def _violations(bound: Any, size: Any, in_range: tuple[bool | None, bool | None]) -> list[_Comparison]:
    """The comparisons that are true if a bound is before the start or after the end of a dimension."""
    if isinstance(bound, symbolic.pyindex):  # Negative bounds count from the end
        return [(-size, bound.args[0]), (bound.args[0], size)]
    comparisons = (sympy.Integer(0), bound), (bound, size)
    return [each for each, known in zip(comparisons, in_range) if not known]


def _add_check(text: str, violations: list[_Comparison], ranges: list[_Range], state: LoweringState) -> None:
    """
    Emits a branch that raises an ``IndexError`` if a slice is out of range.

    :param text: The subscript in the program.
    :param violations: The slice is out of range if any of these comparisons is true.
    :param ranges: The slices, for the message.
    """
    context = state.context
    described = ", ".join(
        f"{_formatted(start)}:{_formatted(end)} in dimension {axis} of size {_formatted(size)}"
        for start, end, axis, size in ranges
    )
    subscript = text.replace("{", "{{").replace("}", "}}")
    message = f'The slice "{subscript}" is out of range: {described}. DaCe does not shorten slices as Python does.'
    code = CodeBlock(f"raise IndexError(f{message!r})")
    names = {node.id for each in code.code for node in ast.walk(each) if isinstance(node, ast.Name)} - {"IndexError"}
    inputs = sorted(name for name in names if name in context.containers)
    location = state.emitter.location
    node = tn.RaiseNode(
        code=code,
        reason="[runtime-check] slice bounds",
        names={name: name for name in names},
        inputs=inputs,
        symbols=sorted(names.difference(inputs)),
        modifies_arrays=False,
        description=f'File "{context.filename}", line {location.start_line if location else 0}: {text}',
    )
    node.outlined_function_name = context.fresh_callback_name()
    node.program_location = location
    state.emitter.root.callback_mapping[node.outlined_function_name] = node.outlined_function_name
    condition = " or ".join(f"({_code(left)}) > ({_code(right)})" for left, right in violations)
    scope = tn.IfScope(condition=CodeBlock(condition), children=[node])
    state.emitter.emit(scope)
    if not any(isinstance(each, (tn.DataflowScope, tn.FunctionCallScope)) for each in _scopes_around(scope)):
        scope.add_child(tn.ReturnNode())


def _code(value: Any) -> str:
    return astutils.unparse(astutils.symbolic_ast(value)).strip()


def _formatted(value: Any) -> str:
    """The part of a formatted string that contains a value, if Python can compute it."""
    expression = astutils.symbolic_ast(value.replace(symbolic.ipow, sympy.Pow))
    is_computable = not any(isinstance(node, ast.Call) for node in ast.walk(expression))
    return f"{{{astutils.unparse(expression).strip()}}}" if is_computable else "?"


def _scopes_around(node: tn.ScheduleTreeNode) -> list[tn.ScheduleTreeScope]:
    result = []
    while node.parent is not None:
        node = node.parent
        result.append(node)
    return result
