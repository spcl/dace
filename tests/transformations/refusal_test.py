# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests refusals: the reasons for which transformations do not apply.

The last test reads the source of every transformation and checks that each way in which ``can_be_applied`` says
"no" gives a reason.
"""

import ast
import pathlib

import pytest

import dace
from dace import SDFG, SDFGState
from dace.sdfg import nodes
from dace.transformation import transformation
from dace.transformation.refusal import Refusal

DACE_ROOT = pathlib.Path(dace.__file__).parent
# ``can_be_applied`` functions that do not belong to transformations: two match memlet patterns, and the one of the
# safe package passes on what the change it is given returns
OTHER_CAN_BE_APPLIED = {
    "sdfg/propagation.py",
    "sdfg/analysis/writeset_underapproximation.py",
    "transformation/safe/composition.py",
}


class RefuseEveryTasklet(transformation.SingleStateTransformation):
    """A transformation that matches tasklets and applies to none of them."""

    tasklet = transformation.PatternNode(nodes.Tasklet)

    @classmethod
    def expressions(cls):
        return [dace.sdfg.utils.node_path_graph(cls.tasklet)]

    def can_be_applied(self, graph: SDFGState, expr_index: int, sdfg: SDFG, permissive: bool = False):
        return Refusal("The tasklet is not wanted", self.tasklet)

    def apply(self, graph: SDFGState, sdfg: SDFG):
        raise AssertionError("The transformation never applies")


def make_sdfg_with_tasklet() -> tuple[SDFG, nodes.Tasklet]:
    """
    Creates an SDFG with one tasklet.

    :return: The SDFG and the tasklet.
    """
    sdfg = SDFG("refusal_tester")
    sdfg.add_array("A", [1], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    tasklet = state.add_tasklet("write_one", {}, {"out"}, "out = 1")
    state.add_edge(tasklet, "out", state.add_write("A"), None, dace.Memlet("A[0]"))
    return sdfg, tasklet


def test_refusal_is_false():
    refusal = Refusal("The container is read elsewhere", "tmp")
    assert not refusal
    assert refusal == False
    assert refusal != True
    assert (refusal or "alternative") == "alternative"
    assert (refusal and "unreachable") is refusal


def test_refusal_text():
    inner = Refusal("The maps have different ranges", "0:N", "0:M")
    outer = Refusal("The maps cannot be fused", cause=inner)
    assert str(inner) == "The maps have different ranges: 0:N, 0:M"
    assert str(outer) == "The maps cannot be fused (The maps have different ranges: 0:N, 0:M)"
    assert repr(inner) == "Refusal('The maps have different ranges', '0:N', '0:M')"
    assert str(Refusal("The map is not parallel")) == "The map is not parallel"


def test_refusal_text_of_edges_and_code():
    sdfg = dace.SDFG("refusal_text")
    sdfg.add_array("A", [4], dace.float64)
    first = sdfg.add_state("first")
    second = sdfg.add_state("second")
    interstate_edge = sdfg.add_edge(first, second, dace.InterstateEdge(condition="N > 1", assignments={"k": "0"}))
    tasklet = first.add_tasklet("work", {"value"}, {}, "pass")
    edge = first.add_edge(first.add_read("A"), None, tasklet, "value", dace.Memlet("A[0]"))

    assert str(Refusal("The memlet is not a full range", edge)) == (
        "The memlet is not a full range: A -> work.value (A[0])"
    )
    text = str(Refusal("The edge has a condition", interstate_edge, interstate_edge.data.condition))
    assert text == "The edge has a condition: first -> second ((N > 1); k = 0), (N > 1)"
    assert (
        str(Refusal("The edge has no condition", dace.InterstateEdge())) == "The edge has no condition: unconditional"
    )


def test_refusal_equality():
    assert Refusal("The map is not parallel", "i") == Refusal("The map is not parallel", "i")
    assert Refusal("The map is not parallel", "i") != Refusal("The map is not parallel", "j")
    assert Refusal("The map is not parallel") != Refusal("The map is dynamic")
    assert len({Refusal("The map is not parallel"), Refusal("The map is not parallel")}) == 1


def test_can_be_applied_to_returns_the_refusal():
    sdfg, tasklet = make_sdfg_with_tasklet()
    result = RefuseEveryTasklet.can_be_applied_to(sdfg, tasklet=tasklet)
    assert isinstance(result, Refusal)
    assert result.reason == "The tasklet is not wanted"
    assert result.elements == (tasklet,)


def test_apply_to_reports_the_reason():
    sdfg, tasklet = make_sdfg_with_tasklet()
    with pytest.raises(ValueError, match="The tasklet is not wanted: write_one"):
        RefuseEveryTasklet.apply_to(sdfg, tasklet=tasklet)


def test_refused_matches_are_not_applied():
    sdfg, _ = make_sdfg_with_tasklet()
    assert sdfg.apply_transformations_repeated(RefuseEveryTasklet) == 0


def own_nodes(function: ast.FunctionDef, node_type: type) -> list[ast.AST]:
    """
    Collects the nodes of one type in a function, without those of functions and classes defined inside it.

    :param function: The function to search.
    :param node_type: The type of the nodes to collect.
    :return: The nodes, in source order.
    """
    found = []
    pending = list(reversed(function.body))
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, node_type):
            found.append(node)
        pending.extend(reversed(list(ast.iter_child_nodes(node))))
    return found


def called_name(call: ast.Call) -> str | None:
    """
    Determines the name of the function that a call names, without what it is looked up in.

    :param call: The call.
    :return: The name, or None if the call does not name its function.
    """
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def gives_reason(value: ast.expr | None, reasoned_names: set[str], reasoned_functions: set[str]) -> bool:
    """
    Checks whether an expression is ``True`` or a refusal with a reason, as far as its form tells.

    :param value: The expression that a function returns or assigns.
    :param reasoned_names: The local names that only ever hold such values.
    :param reasoned_functions: The functions that only return such values.
    :return: True if the expression has one of the accepted forms.
    """
    if value is None:
        return False
    if isinstance(value, ast.Constant):
        return value.value is True
    if isinstance(value, ast.Name):
        return value.id in reasoned_names
    if isinstance(value, ast.NamedExpr):
        return gives_reason(value.value, reasoned_names, reasoned_functions)
    if isinstance(value, ast.IfExp):
        return gives_reason(value.body, reasoned_names, reasoned_functions) and gives_reason(
            value.orelse, reasoned_names, reasoned_functions
        )
    if isinstance(value, ast.BoolOp):
        return all(gives_reason(operand, reasoned_names, reasoned_functions) for operand in value.values)
    if isinstance(value, ast.Call):
        name = called_name(value)
        if name == "Refusal":
            reason = value.args[0] if value.args else None
            return isinstance(reason, ast.Constant) and isinstance(reason.value, str) and len(reason.value) > 0
        return name in reasoned_functions
    return False


def returns_without_reason(function: ast.FunctionDef, reasoned_functions: set[str]) -> list[ast.Return]:
    """
    Finds the return statements of a function that may return a false value without a reason.

    :param function: The function to check.
    :param reasoned_functions: The functions that only return ``True`` or refusals.
    :return: The offending return statements.
    """
    assigned: dict[str, list[ast.expr | None]] = {}
    for assignment in own_nodes(function, (ast.Assign, ast.AnnAssign, ast.NamedExpr, ast.AugAssign, ast.For, ast.With)):
        if isinstance(assignment, ast.Assign):
            targets, value = assignment.targets, assignment.value
        elif isinstance(assignment, (ast.AnnAssign, ast.NamedExpr)):
            targets, value = [assignment.target], assignment.value
        elif isinstance(assignment, ast.AugAssign):
            targets, value = [assignment.target], None
        elif isinstance(assignment, ast.For):
            targets, value = [assignment.target], None
        else:
            targets = [item.optional_vars for item in assignment.items if item.optional_vars is not None]
            value = None
        for target in targets:
            if isinstance(target, ast.Name):
                assigned.setdefault(target.id, []).append(value)
            else:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        assigned.setdefault(name.id, []).append(None)
    arguments = function.args
    for argument in arguments.posonlyargs + arguments.args + arguments.kwonlyargs:
        assigned.setdefault(argument.arg, []).append(None)

    reasoned_names = set(assigned)
    changed = True
    while changed:
        changed = False
        for name in sorted(reasoned_names):
            if not all(gives_reason(value, reasoned_names, reasoned_functions) for value in assigned[name]):
                reasoned_names.discard(name)
                changed = True
    return [
        statement
        for statement in own_nodes(function, ast.Return)
        if not gives_reason(statement.value, reasoned_names, reasoned_functions)
    ]


def refusals_without_reason(source: str) -> list[int]:
    """
    Finds the places in a module where a ``can_be_applied`` method may return a false value without a reason.

    A method may return ``True``, a :class:`Refusal` with a fixed text, the result of another ``can_be_applied`` or
    ``can_be_applied_to``, or the result of a function of the same module that follows the same rule.

    :param source: The source code of the module.
    :return: The line numbers of the offending return statements.
    """
    functions: dict[str, list[ast.FunctionDef]] = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef):
            functions.setdefault(node.name, []).append(node)
    always_reasoned = {"can_be_applied", "can_be_applied_to"}
    reasoned_functions = set(functions) | always_reasoned
    changed = True
    while changed:
        changed = False
        for name in sorted(reasoned_functions - always_reasoned):
            definitions = functions[name]
            has_returns = all(own_nodes(definition, ast.Return) for definition in definitions)
            if not has_returns or any(
                returns_without_reason(definition, reasoned_functions) for definition in definitions
            ):
                reasoned_functions.discard(name)
                changed = True
    return sorted(
        statement.lineno
        for definition in functions.get("can_be_applied", [])
        for statement in returns_without_reason(definition, reasoned_functions)
    )


def modules_with_can_be_applied() -> list[str]:
    """
    Lists the modules of DaCe that define ``can_be_applied`` methods of transformations.

    :return: The paths of the modules relative to the ``dace`` package, sorted.
    """
    modules = []
    for path in sorted(DACE_ROOT.rglob("*.py")):
        relative = path.relative_to(DACE_ROOT).as_posix()
        if relative not in OTHER_CAN_BE_APPLIED and "def can_be_applied(" in path.read_text():
            modules.append(relative)
    return modules


def test_checker_accepts_reasons():
    source = """
def helper(node):
    if node is None:
        return Refusal('There is no node')
    return True

class Example:
    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        if graph is None:
            return Refusal('There is no graph')
        result = helper(graph)
        if not result:
            return result
        return super().can_be_applied(graph, expr_index, sdfg, permissive) and helper(sdfg)
"""
    assert refusals_without_reason(source) == []


def test_checker_finds_missing_reasons():
    source = """
def helper(node):
    return node is not None

class Example:
    def can_be_applied(self, graph, expr_index, sdfg, permissive=False):
        if graph is None:
            return False
        if sdfg is None:
            return Refusal('')
        if expr_index > 3:
            return Refusal(f'Index {expr_index} is too large')
        if permissive:
            return
        found = len(graph.nodes()) > 0
        if not found:
            return found
        return helper(graph)
"""
    assert refusals_without_reason(source) == [8, 10, 12, 14, 17, 18]


@pytest.mark.parametrize("module", modules_with_can_be_applied())
def test_can_be_applied_gives_reasons(module: str):
    lines = refusals_without_reason((DACE_ROOT / module).read_text())
    assert not lines, f"{module} refuses without a reason in lines {lines}"


if __name__ == "__main__":
    test_refusal_is_false()
    test_refusal_text()
    test_refusal_text_of_edges_and_code()
    test_refusal_equality()
    test_can_be_applied_to_returns_the_refusal()
    test_apply_to_reports_the_reason()
    test_refused_matches_are_not_applied()
    test_checker_accepts_reasons()
    test_checker_finds_missing_reasons()
    for module_path in modules_with_can_be_applied():
        test_can_be_applied_gives_reasons(module_path)
