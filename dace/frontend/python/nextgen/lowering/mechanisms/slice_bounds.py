# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds slices that are not in the dimension they refer to. In Python, such a slice ends with the array, but DaCe programs
would access memory outside of it. This is an error when the program is parsed if it can be proven. Otherwise, the
program checks the bounds once before it uses the slice (``frontend.runtime_slice_checks``).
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


def check_slices(access: MemletExpr, node: ast.Subscript, descriptor: data.Data, state: LoweringState) -> None:
    """
    Checks the bounds of the slices in a subscript, when the program is parsed or when it runs.

    :param access: The result of :meth:`.AccessInference.parse_access` for the subscript.
    :param node: The subscript.
    :param descriptor: The array.
    :param state: The lowering state, to which the check is added.
    :raises DaceUsageError: If a slice is always out of range.
    """
    text = state.context.describe_expression(node)
    conditions: list[str] = []
    axes: dict[int, None] = {}
    for axis, bound, in_range in state.inference.accesses.unproven_bounds(access, node, descriptor):
        conditions += _violations(_in_repository(bound, state), descriptor.shape[axis], in_range)
        state.context.assume_in_range(bound, descriptor.shape[axis])
        axes[axis] = None
    ranges = []
    for axis in axes:
        start, end, _ = access.subset.ranges[axis]
        begin, stop = (_formatted(_in_repository(each, state)) for each in (start, end + 1))
        ranges.append(f"{begin}:{stop} in dimension {axis} of size {_formatted(descriptor.shape[axis])}")
    if conditions and Config.get_bool("frontend", "runtime_slice_checks"):
        _emit_check(text, dict.fromkeys(conditions), ranges, state)


def _in_repository(value: Any, state: LoweringState) -> Any:
    """Replaces the names of scalars in the program by their values or containers."""
    replacements = {}
    for name in symbolic.symlist(symbolic.pystr_to_symbolic(value)):
        binding = state.context.resolve(name)
        if binding is not None and binding.kind == "container":
            known = state.context.symbolic_scalar_values.get(binding.container)
            replacements[name] = symbolic.symbol(binding.container) if known is None else known
    return symbolic.replace_symbols(symbolic.pystr_to_symbolic(value), symbolic.symbol_replacements(replacements))


def _code(value: Any) -> str:
    return astutils.unparse(astutils.symbolic_ast(value)).strip()


def _violations(bound: Any, size: Any, in_range: tuple[bool | None, bool | None]) -> list[str]:
    """The conditions in which a bound is before the start or after the end of a dimension."""
    if isinstance(bound, symbolic.pyindex):  # Negative bounds count from the end
        index = bound.args[0]
        return [f"({_code(index)}) < {_code(-size)}", f"({_code(index)}) > ({_code(size)})"]
    before, after = f"({_code(bound)}) < 0", f"({_code(bound)}) > ({_code(size)})"
    return [each for each, known in zip((before, after), in_range) if not known]


def _formatted(value: Any) -> str:
    """The part of a formatted string that contains a value, if Python can compute it."""
    value = symbolic.pystr_to_symbolic(value)
    value = value.args[0] if isinstance(value, symbolic.pyindex) else value
    expression = astutils.symbolic_ast(value.replace(symbolic.ipow, sympy.Pow))
    is_computable = not any(isinstance(node, ast.Call) for node in ast.walk(expression))
    return f"{{{astutils.unparse(expression).strip()}}}" if is_computable else "?"


def _emit_check(text: str, conditions: dict[str, None], ranges: list[str], state: LoweringState) -> None:
    """Raises an ``IndexError`` when the program runs, if one of the conditions is true."""
    from dace.frontend.python.nextgen.lowering.rules.callbacks import _leave_program  # Avoid import loop

    context = state.context
    text = text.replace("{", "{{").replace("}", "}}")
    message = f'The slice "{text}" is out of range: {", ".join(ranges)}. DaCe does not shorten slices as Python does.'
    code = CodeBlock(f"raise IndexError(f{message!r})")
    names = sorted({node.id for node in ast.walk(code.code[0]) if isinstance(node, ast.Name)} - {"IndexError"})
    inputs = [name for name in names if name in context.containers]
    location = state.emitter.location
    with state.emitter.scope(tn.IfScope(condition=CodeBlock(" or ".join(conditions)), children=[])):
        node = tn.RaiseNode(
            code=code,
            reason="[runtime-check] slice bounds",
            names={name: name for name in names},
            inputs=inputs,
            symbols=[name for name in names if name not in inputs],
            modifies_arrays=False,
            description=f'File "{context.filename}", line {location.start_line if location else 0}: {text}',
        )
        node.outlined_function_name = context.fresh_callback_name()
        state.emitter.root.callback_mapping[node.outlined_function_name] = node.outlined_function_name
        state.emitter.emit(node)
        _leave_program(state)
