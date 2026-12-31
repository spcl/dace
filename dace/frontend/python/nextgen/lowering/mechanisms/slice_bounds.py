# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Finds slices that are not in the dimension they refer to. In Python, such a slice ends with the array, but DaCe programs
would access memory outside of it. This is an error when the program is parsed if it can be proven. Otherwise, the
program checks the bounds once before it uses the slice (``frontend.runtime_slice_checks``).

A check is a branch that leaves the program, which prevents transformations such as ``LoopToMap``. Checks are therefore
moved out of loops and maps if the result is the same: the bounds do not depend on the iteration, or are linear in the loop
variable, so that the first and last iterations have the lowest and highest bounds (see :func:`hoist_checks`). No loop
or map contains a check: a slice whose bounds are only known in an iteration, such as ``A[ptr[i]:ptr[i + 1]]``, is
not checked.
"""

import ast
import dataclasses
from collections.abc import Callable, Iterable
from typing import Any

import sympy

from dace import data, symbolic
from dace.config import Config
from dace.frontend.python import astutils
from dace.frontend.python.memlet_parser import MemletExpr
from dace.frontend.python.nextgen.lowering.registry import LoweringState
from dace.properties import CodeBlock
from dace.sdfg import InterstateEdge
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: Two expressions, of which the first one is larger than the second one
_Comparison = tuple[sympy.Expr, sympy.Expr]


@dataclasses.dataclass(frozen=True)
class _Case:
    """
    The values of a slice in one iteration of the loops that a check was moved out of.

    :param conditions: The iteration exists if all of these comparisons are true.
    :param violations: The slice is out of range if any of these comparisons is true.
    :param ranges: The start, end, axis, and size of each slice, for the message.
    """

    conditions: tuple[_Comparison, ...]
    violations: tuple[_Comparison, ...]
    ranges: tuple[tuple[Any, Any, int, Any], ...]

    def replace(self, function: Callable[[Any], Any]) -> "_Case":
        """Applies a function to all expressions."""
        return _Case(
            tuple((function(left), function(right)) for left, right in self.conditions),
            tuple((function(left), function(right)) for left, right in self.violations),
            tuple((function(start), function(end), axis, function(size)) for start, end, axis, size in self.ranges),
        )

    def compared(self) -> list[sympy.Expr]:
        return [left - right for left, right in (*self.conditions, *self.violations)]


@dataclasses.dataclass
class SliceCheck:
    """A check in the schedule tree. The program raises an exception if a case that exists is out of range."""

    scope: tn.IfScope
    text: str  #: The subscript in the program
    cases: list[_Case]


def check_slices(access: MemletExpr, node: ast.Subscript, descriptor: data.Data, state: LoweringState) -> None:
    """
    Checks the bounds of the slices in a subscript, when the program is parsed or when it runs.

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
    text = state.context.describe_expression(node)
    _add_check(text, [_Case((), tuple(violations), tuple(ranges))], state.emitter.emit, state)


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


# Creation of the branch


def _add_check(text: str, cases: list[_Case], add: Callable[[tn.ScheduleTreeNode], Any], state: LoweringState) -> None:
    """
    Creates a branch that raises an ``IndexError`` if a slice is out of range.

    :param text: The subscript in the program.
    :param cases: The cases to check.
    :param add: Adds the branch to the tree.
    """
    context = state.context
    code = CodeBlock("\n".join(_raising_code(text, case, is_last=case is cases[-1]) for case in cases))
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
    scope = tn.IfScope(condition=CodeBlock(" or ".join(map(_condition, cases))), children=[node])
    add(scope)
    if not any(isinstance(each, (tn.DataflowScope, tn.FunctionCallScope)) for each in _scopes_around(scope)):
        scope.add_child(tn.ReturnNode())
    state.slice_checks[id(scope)] = SliceCheck(scope, text, cases)


def _code(value: Any) -> str:
    return astutils.unparse(astutils.symbolic_ast(value)).strip()


def _condition(case: _Case) -> str:
    """The condition of generated code that is true if a case exists and is out of range."""
    exists, violated = (
        [f"({_code(left)}) > ({_code(right)})" for left, right in part] for part in (case.conditions, case.violations)
    )
    return "(" + " and ".join([*exists, "(" + " or ".join(violated) + ")"]) + ")"


def _raising_code(text: str, case: _Case, is_last: bool) -> str:
    """The Python code that raises the exception, if the case is out of range or no other one is."""
    ranges = ", ".join(
        f"{_formatted(start)}:{_formatted(end)} in dimension {axis} of size {_formatted(size)}"
        for start, end, axis, size in case.ranges
    )
    text = text.replace("{", "{{").replace("}", "}}")
    message = f'The slice "{text}" is out of range: {ranges}. DaCe does not shorten slices as Python does.'
    raising = f"raise IndexError(f{message!r})"
    return raising if is_last else f"if {_condition(case)}:\n    {raising}"


def _formatted(value: Any) -> str:
    """The part of a formatted string that contains a value, if Python can compute it."""
    expression = astutils.symbolic_ast(value.replace(symbolic.ipow, sympy.Pow))
    is_computable = not any(isinstance(node, ast.Call) for node in ast.walk(expression))
    return f"{{{astutils.unparse(expression).strip()}}}" if is_computable else "?"


# Moving checks out of loops


def hoist_checks(state: LoweringState) -> None:
    """
    Moves the checks of slices out of the loops and maps around them, if the program raises an exception in the same
    cases. It may do so before earlier iterations, which then do not run. The checks that remain in a loop or map are
    removed.

    :param state: The lowering state after the entire program was lowered.
    """
    scopes = [node for node in state.emitter.root.preorder_traversal() if isinstance(node, tn.ScheduleTreeScope)]
    for scope in reversed(scopes):  # The innermost ones first
        if not isinstance(scope, (tn.ForScope, tn.MapScope, tn.FunctionCallScope)):
            continue
        for node in list(scope.children):
            check = state.slice_checks.get(id(node))
            if check is not None:
                _Hoisting(scope, check, state).run()
    for check in list(state.slice_checks.values()):
        if any(isinstance(scope, (tn.LoopScope, tn.DataflowScope)) for scope in _scopes_around(check.scope)):
            _remove(check, state)


def _remove(check: SliceCheck, state: LoweringState) -> None:
    """Removes a check from the tree."""
    siblings = check.scope.parent.children
    del siblings[next(i for i, child in enumerate(siblings) if child is check.scope)]
    del state.slice_checks[id(check.scope)]
    for node in check.scope.children:
        if isinstance(node, tn.RaiseNode):
            state.emitter.root.callback_mapping.pop(node.outlined_function_name, None)


class _Hoisting:
    """Moves one check out of a scope that contains it directly."""

    def __init__(self, scope: tn.ScheduleTreeScope, check: SliceCheck, state: LoweringState):
        self.scope, self.check, self.state = scope, check, state
        inner = [node for child in scope.children if id(child) not in state.slice_checks for node in _nodes_of(child)]
        self.nodes: list[tn.ScheduleTreeNode] = inner
        self.assigned: list[tuple[str, str]] = [
            (node.name, node.value.as_string) for node in inner if isinstance(node, tn.AssignNode)
        ]
        self.new_symbols: dict[str, tuple[str, str]] = {}  #: Names and values by the symbols that they replace

    def run(self) -> None:
        position = next(i for i, child in enumerate(self.scope.children) if child is self.check.scope)
        before = [node for child in self.scope.children[:position] for node in self._not_checks(child)]
        exits = (tn.BreakNode, tn.ContinueNode, tn.ReturnNode, tn.RaiseNode)
        if any(isinstance(node, exits) for node in before):
            return  # The program may not reach the slice
        parent, siblings = self.scope.parent, self.scope.parent.children
        target = next(i for i, child in enumerate(siblings) if child is self.scope)
        while target > 0 and isinstance(siblings[target - 1], tn.DynScopeCopyNode):
            target -= 1  # The symbols of a map with a range that is read from data only exist in the map
            self.assigned.append((siblings[target].target, _read(siblings[target].memlet, self.state)))
        cases = self._cases_outside()
        if cases is None:
            return
        _remove(self.check, self.state)
        added: list[tn.ScheduleTreeNode] = []
        for old, (name, value) in self.new_symbols.items():
            self.state.context.symbols[name] = symbolic.symbol(name, self.state.context.symbols[old].dtype)
            edge = InterstateEdge(assignments={name: value})
            added.append(tn.AssignNode(name=name, value=CodeBlock(value), edge=edge))

        def add(scope: tn.IfScope) -> None:
            added.append(scope)
            for node in added:
                node.parent = parent
                node.program_location = self.check.scope.program_location
            siblings[target:target] = added

        if cases:
            outer, self.state.emitter.location = self.state.emitter.location, self.check.scope.program_location
            try:
                _add_check(self.check.text, cases, add, self.state)
            finally:
                self.state.emitter.location = outer

    def _not_checks(self, node: tn.ScheduleTreeNode) -> Iterable[tn.ScheduleTreeNode]:
        return () if id(node) in self.state.slice_checks else _nodes_of(node)

    def _cases_outside(self) -> list[_Case] | None:
        """The cases to check before the scope, or None if they are not known there."""
        cases = [case.replace(self._defined) for case in self.check.cases]
        for name, directions in self._iterations():
            depends = any(name in symbolic.symlist(each) for case in cases for each in case.compared())
            if depends:
                # The loop may end before the last iteration
                if any(isinstance(node, (tn.BreakNode, tn.ReturnNode, tn.RaiseNode)) for node in self.nodes):
                    return None
                if not all(_is_linear(left - right, name) for case in cases for left, right in case.violations):
                    return None
                if any(name in symbolic.symlist(left - right) for case in cases for left, right in case.conditions):
                    return None
            result = []
            for case in cases:
                for conditions, first, last in directions:
                    for value in dict.fromkeys((first, last) if depends else (first,)):
                        each = case.replace(lambda expression: symbolic.replace_symbols(expression, {name: value}))
                        result.append(dataclasses.replace(each, conditions=(*conditions, *each.conditions)))
            cases = result
        shown = [each for case in cases for start, end, _, size in case.ranges for each in (start, end, size)]
        used = {name for case in cases for each in (*case.compared(), *shown) for name in symbolic.symlist(each)}
        if not all(map(self._is_constant, used)):
            return None
        return list(dict.fromkeys(case for case in map(self._simplified, cases) if case is not None))

    def _iterations(self) -> list[tuple[str, list[tuple[tuple[_Comparison, ...], Any, Any]]]]:
        """
        For each variable of the loop or map, starting with the innermost one, the possible directions: the conditions in
        which there is an iteration, and the first and the last value.
        """
        if isinstance(self.scope, tn.MapScope):
            map_ = self.scope.node.map
            result = []
            for name, (first, end, step) in zip(map_.params, map_.range.ranges):
                first, end, step = (self._defined(symbolic.pystr_to_symbolic(each)) for each in (first, end, step))
                result.append((name, [(((end + 1, first),), first, _last(first, end, step))]))
            return result[::-1]
        if not isinstance(self.scope, tn.ForScope):
            return []
        loop = self.scope.loop
        condition = loop.loop_condition.code[0].value
        condition = condition.body if isinstance(condition, ast.IfExp) else condition
        sources = loop.init_statement.code[0].value, condition.comparators[0], loop.update_statement.code[0].value.right
        first, stop, step = (symbolic.pystr_to_symbolic(astutils.unparse(each)) for each in sources)
        is_forward = self.state.context.is_nonnegative(step, 1)
        forward = ((stop, first),), first, _last(first, stop - 1, step)
        backward = ((first, stop),), first, _last(first, stop + 1, step)
        if is_forward is None:
            zero = sympy.Integer(0)
            forward = ((step, zero), *forward[0]), *forward[1:]
            backward = ((zero, step), *backward[0]), *backward[1:]
        directions = [each for each, valid in ((forward, True), (backward, False)) if is_forward in (valid, None)]
        return [(loop.loop_variable, directions)]

    def _defined(self, expression: Any) -> Any:
        for _ in range(len(self.assigned) + 1):
            replacements = {}
            for name in symbolic.symlist(expression):
                values = {value for each, value in self.assigned if each == name}
                if len(values) != 1:
                    continue  # Not defined here, or several times, which :meth:`_is_constant` finds
                (value,) = values
                if "[" not in value:
                    replacements[name] = symbolic.pystr_to_symbolic(value)
                elif self._is_constant_read(value):
                    if name not in self.new_symbols:
                        self.new_symbols[name] = self.state.context.fresh_name(f"{name}_"), value
                    replacements[name] = symbolic.symbol(self.new_symbols[name][0])
            if not replacements:
                break
            expression = symbolic.replace_symbols(expression, replacements)
        return expression

    def _is_constant_read(self, value: str) -> bool:
        """Whether the element of an array is the same before the scope and at every point of it."""
        names = {node.id for node in ast.walk(ast.parse(value)) if isinstance(node, ast.Name)}
        return all(map(self._is_constant, names)) and not any(
            isinstance(each, tn.PythonCodeNode) for each in self.nodes
        )

    def _is_constant(self, name: str) -> bool:
        """Whether a symbol or container has the same value before the scope and at every point of it."""
        if name in (each for each, _ in self.assigned) or name in self._variables():
            return False
        may_alias = self.state.context.aliases.may_alias
        return name not in self.state.context.containers or not any(may_alias(each, name) for each in self._written())

    def _variables(self) -> list[str]:
        if isinstance(self.scope, tn.MapScope):
            return self.scope.node.map.params
        return [self.scope.loop.loop_variable] if isinstance(self.scope, tn.ForScope) else []

    def _written(self) -> set[str]:
        result = set()
        for node in self.nodes:
            result.update(memlet.data for memlet in node.own_output_memlets)
            result.update(getattr(node, "written_containers", ()))
            result.add(getattr(node, "target", None))
        return result & self.state.context.containers.keys()

    def _simplified(self, case: _Case) -> _Case | None:
        """Removes comparisons with a known result. Returns None if the case is always in range or does not exist."""

        def known(comparison: _Comparison) -> bool | None:
            left, right = comparison
            return self.state.context.is_nonnegative(left - right - 1, 1)

        conditions, violations = ([(each, known(each)) for each in part] for part in (case.conditions, case.violations))
        remaining = tuple(each for each, result in violations if result is not False)
        if not remaining or any(result is False for _, result in conditions):
            return None
        return _Case(tuple(each for each, result in conditions if result is None), remaining, case.ranges)


def _nodes_of(node: tn.ScheduleTreeNode) -> Iterable[tn.ScheduleTreeNode]:
    return node.preorder_traversal() if isinstance(node, tn.ScheduleTreeScope) else (node,)


def _scopes_around(node: tn.ScheduleTreeNode) -> Iterable[tn.ScheduleTreeScope]:
    while node.parent is not None:
        node = node.parent
        yield node


def _read(memlet: Any, state: LoweringState) -> str:
    """The expression that reads the element of a memlet."""
    if isinstance(state.context.containers[memlet.data], data.Scalar):
        return memlet.data
    return f"{memlet.data}[{', '.join(str(begin) for begin in memlet.subset.min_element())}]"


def _last(first: Any, end: Any, step: Any) -> Any:
    """The last value of a range that includes its end and is not empty."""
    if step in (1, -1):
        return end
    distance = symbolic.pystr_to_symbolic(f"({_code(end - first)}) // ({_code(step)})")
    return first + distance * step


def _is_linear(expression: Any, name: str) -> bool:
    """Whether an expression is linear in a symbol, so that the lowest and highest values are at the ends of a range."""
    variable = next((each for each in expression.free_symbols if each.name == name), None)
    if variable is None:
        return True
    expression = expression.expand()
    slope = expression.coeff(variable)
    return not slope.has(variable) and not (expression - slope * variable).expand().has(variable)
