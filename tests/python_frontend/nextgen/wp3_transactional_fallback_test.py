# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of the fallback to the interpreter: a statement that cannot be compiled has the same result as in Python, and the
failed attempt to compile it does not leave anything behind.
"""

import ast
import copy
import warnings

import numpy as np
import pytest

import dace
from dace.frontend.common import op_repository as oprepo
from dace.frontend.python import astutils
from dace.frontend.python.nextgen.common import UnsupportedFeatureError
from dace.frontend.python.nextgen.lowering import registry
from dace.frontend.python.nextgen.lowering.mechanisms import elementwise, loop_carried
from dace.frontend.python.nextgen.semantics.context import name_facts
from dace.frontend.python.nextgen.semantics.revisions import observed

SETTINGS = {"n": 3}


def get_n():
    return SETTINGS.get("n")


def _compare(function, *args, strict=True):
    """Runs a function in Python and as a DaCe program, compares the results, and returns the messages of callbacks."""
    expected_args, actual_args = copy.deepcopy(args), copy.deepcopy(args)
    expected = function(*expected_args)
    with dace.config.set_temporary("frontend", "strict_fallback", value=strict):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            actual = dace.program(function)(*actual_args)
    if expected is not None:
        values = (expected, actual) if isinstance(expected, tuple) else ((expected,), (actual,))
        for left, right in zip(*values):
            np.testing.assert_allclose(np.squeeze(right), left)
    for left, right in zip(expected_args, actual_args):
        if left is not None:
            np.testing.assert_allclose(right, left)
    return [str(each.message) for each in caught if "creating callback" in str(each.message)]


# State of a statement


def test_promoted_scalar_after_branches():
    def program(idx: dace.int64[2], c: dace.int64):
        if c > 0:
            n = idx[0]
            first = np.ones((n,))
        else:
            n = idx[1]
            second = np.ones((n,))
        return n + 0

    assert not _compare(program, np.array([2, 7]), 1)
    assert not _compare(program, np.array([2, 7]), 0)


def test_promoted_scalar_is_reassigned():
    def program(idx: dace.int64[2]):
        n = idx[0]
        n = np.sum(np.ones((n,)))
        return n + 0.5

    _compare(program, np.array([3, 4]))


# Transactions


def _state(program, *args):
    """Lowers a program, and returns its lowering state."""
    states = []
    original = registry.LoweringState.__init__

    def record(self, *arguments):
        original(self, *arguments)
        states.append(self)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(registry.LoweringState, "__init__", record)
        dace.program(program).to_schedule_tree(*args)
    state = states[-1]
    # The finished tree has copies of these
    root, context = state.emitter.root, state.context
    root.containers, root.symbols, root.constants = context.containers, context.symbols, context.constants
    root.callback_mapping = observed(context.revision, root.callback_mapping)
    return state


def _hinted(array) -> float:
    return array[0]


def _content(state):
    """The contents of all tables in the lowering state."""
    result = {}
    for owner in (state, state.context, state.emitter, state.context.aliases, state.context.live_names):
        for name, value in vars(owner).items():
            # ``_signs`` holds results of an analysis for one revision of the context, and is no part of the program
            if isinstance(value, (dict, set, list)) and name not in ("globals", "loop_types", "_scope_stack", "_signs"):
                result[type(owner).__name__, name] = copy.copy(value)
    result["callback_mapping"] = dict(state.emitter.root.callback_mapping)
    result["sequences"] = [state.context.sequences]
    result["name_facts"] = [state.context.name_facts]
    form = state.context.return_form
    result["return_form"] = [form.whole, set(form.objects), form.kind, set(form.stored), form.changed]
    result["children"] = list(state.emitter.current_scope.children)
    return result


@pytest.mark.parametrize(
    "code",
    [
        "x = A + 1",
        "B = A[idx]",
        "n = idx[0]; C = np.zeros((n,)); D = C.T",
        "E = A[::-1]",
        "for i in range(3):\n    y = i * 0.5\n    A[i] = y",
        "if A[0] > 1:\n    z = 1\nelse:\n    z = 2.5",
        "q = [1, 2, idx]",
        "print(A)",
        "print(A)\nprint(idx)",
        "A[idx] = 3",
        "s = 0\nfor i in range(2):\n    s = s + 0.5",
        "B = A[2:5]\nC = B if idx[0] > 1 else A[4:7]\nC[0] = 1",
        "B = A + 1\nC = B[2:5]\nfor i in range(3):\n    C[0] = i\n    B = B * 2\n    print(C)",
        "B, C = A + 1, A + 2\nfor i in range(3):\n    B[1:] = C[:-1]\n    B, C = C, B",
        "D = A[::-1]\nE = D[idx]\nx = A is D",
        "B = A + 1\nL = [B, 1]\nM = L\nL.append(idx)\nB = B * 2\nprint(M)",
        "x = A[0]\nT = (x, A[1:3])\nx = x + 1\nB = T[1]\nB[0] = T[0]",
        "k = 2\nn = k * 3\nC = np.zeros((n,))\nk2 = 1\nL = [k2, idx]\nk2 = print(A)\nA[n] = L[0]",
        "B = A + 1\nif A[0] > 1:\n    k = 2\nelse:\n    k = 3\nB = print(B)\nC = B is None\nA[k] = 1",
        "if A[0] > 1:\n    return A, 1\nelif A[1] > 1:\n    return A[1:3], idx[0]\nreturn print(A), (1, A[0])",
        "if A[0] > 1:\n    return A\nif A[1] > 1:\n    return 1, 2",
        "B, C = A + 1, A + 2\nT = (C, B)\nB, C = T\nx, y = idx[:2]\nz, w = print(A)",
        "B = D = A + 1\nB[0] += print(A)\nB[idx[0]] += print(B)",
        "B = A + 1\nx = _hinted(B)\nB = B * x\nfor i in range(3):\n    B = B + 1\n    _hinted(B)",
    ],
)
def test_rollback_restores_everything(code):
    def program(A: dace.float64[10], idx: dace.int64[3]):
        print(A)

    state = _state(program)
    source = "def f(A, idx):\n" + "\n".join("    " + line for line in code.splitlines())
    from dace.frontend.python.nextgen.canonical.passes import default_passes
    from dace.frontend.python.nextgen.pipeline import CanonicalizationPipeline, PipelineContext

    context = PipelineContext("f", "file", state.context.globals, {})
    body = CanonicalizationPipeline(default_passes()).run(ast.parse(source).body[0], context).body
    state.context.name_facts = name_facts(body)
    before = _content(state)
    nodes = [(list(node.inputs), dict(node.names), dict(node.result_hints)) for node in before["children"]]
    with state.transaction() as transaction:
        state.lower_body(astutils.copy_tree(body))
        assert _content(state) != before
        transaction.rollback()
    after = _content(state)
    assert before.keys() == after.keys()
    for name in before:
        assert before[name] == after[name] and list(before[name]) == list(after[name]), name
    # The last callback is extended by the first one of the discarded code
    assert nodes == [(node.inputs, node.names, node.result_hints) for node in after["children"]]


def test_lowering_does_not_change_statements(monkeypatch):
    rules = {}

    def unchanged(rule):
        def check(statement, state):
            before = ast.dump(statement)
            rule(statement, state)
            assert ast.dump(statement) == before

        return check

    rules.update({kind: unchanged(rule) for kind, rule in registry._RULES.items()})
    monkeypatch.setattr(registry, "_RULES", rules)

    def program(A: dace.float64[10], idx: dace.int64[3]):
        n = get_n()
        x = 0
        for i in range(2):
            for j in range(n):
                A[j] += 1.0
            x = x + 0.5
        A[idx] += x
        for value in A:
            x += value
        y = 2 if x > 3 else 5
        return x * y

    _compare(program, np.arange(10.0), np.array([1, 2, 5]))


# Bounds from the interpreter


def test_loop_bound_from_callback_in_repeated_loop():
    def program(A: dace.float64[10]):
        n = get_n()
        x = 0
        for i in range(2):
            for j in range(n, n + 3):
                A[j] += 1.0
            x = x + 0.5
        return x

    _compare(program, np.zeros(10))


# Statements that leave the callback


def test_fallback_with_return():
    def program(A: dace.float64[10], c: dace.int64):
        if c > 0:
            x = np.zeros(3)
            if A[0] > 100.0:
                return 111.0
        else:
            x = np.zeros(5)
        s: dace.float64 = np.sum(x) + 1.0
        return s

    for first, c in ((0.0, 1), (200.0, 1), (200.0, 0)):
        assert _compare(program, np.full(10, first), c)


def test_fallback_with_returned_array():
    def program(A: dace.float64[3], c: dace.int64):
        if c > 0:
            x = np.zeros(3)
            if A[0] > 100.0:
                return A * 2
        else:
            x = np.zeros(5)
        s: dace.float64 = np.sum(x)
        return A + s

    for first, c in ((0.0, 1), (200.0, 1), (200.0, 0)):
        assert _compare(program, np.full(3, first), c)


def test_fallback_with_break_and_continue():
    def program(A: dace.float64[10]):
        s = 0.0
        for i in range(10):
            if A[i] > 5.0:
                y = np.ones(3)
                if i == 6:
                    continue
                if i == 8:
                    break
            else:
                y = np.ones(5)
            s += A[i] + np.sum(y)  # Requires a container for arrays of both shapes
        return s

    assert _compare(program, np.arange(10.0))


def test_fallback_with_return_in_nested_program():
    @dace.program
    def nested(A: dace.float64[4], c: dace.int64):
        if c > 0:
            x = np.zeros(3)
            if A[0] > 100.0:
                return 111.0
        else:
            x = np.zeros(5)
        return np.sum(A)

    @dace.program
    def program(A: dace.float64[4], c: dace.int64):
        return nested(A, c) + 1.0

    for first, c in ((0.0, 1), (200.0, 1), (200.0, 0)):
        expected = 112.0 if first > 100 and c > 0 else 4 * first + 1.0
        assert np.squeeze(program(np.full(4, first), c)) == expected


# Bugs in the frontend


def _broken(*args, **kwargs):
    raise KeyError("a bug")


def test_internal_error_creates_callback(monkeypatch):
    def program(A: dace.float64[4]):
        B = A * 2 + 1
        for i in range(4):
            B[i] = B[i] - 0.5
        return B

    monkeypatch.setattr(elementwise, "emit_computation", _broken)
    callbacks = _compare(program, np.arange(4.0), strict=False)
    assert callbacks and all("[internal-error] KeyError: 'a bug'" in message for message in callbacks)
    with pytest.raises(KeyError, match="a bug"):
        _compare(program, np.arange(4.0), strict=True)


def test_program_errors_are_not_hidden():
    def program(A: dace.float64[4]):
        for i in dace.map[0:4]:
            if A[i] > 2:
                break

    with dace.config.set_temporary("frontend", "strict_fallback", value=False):
        with pytest.raises(dace.frontend.python.common.DaceSyntaxError):
            dace.program(program).to_sdfg()


def test_error_in_opaque_statement_is_not_repeated(monkeypatch):
    """If the callback itself cannot be created, the surrounding statement has to become one."""

    def program(A: dace.float64[4]):
        if A[0] > -1:
            print(end="")
            A[1] = 5

    from dace.frontend.python.nextgen.lowering.rules import callbacks

    original = callbacks._report_callback

    def fails_once(statement, state):
        if isinstance(statement.original, ast.Expr):
            raise UnsupportedFeatureError("not on its own", category="callback-input")
        original(statement, state)

    monkeypatch.setattr(callbacks, "_report_callback", fails_once)
    assert len(_compare(program, np.arange(4.0))) == 1


# Errors after lowering


def fails_late(array):
    return np.add.accumulate(array)


@oprepo.replaces(f"{__name__}.fails_late")
def _invalid_replacement(pv, sdfg, state, array):
    """Creates a map without parameters, which is not valid."""
    result, _ = sdfg.add_temp_transient_like(sdfg.arrays[array])
    entry, exit_node = state.add_map("without_parameters", {})
    tasklet = state.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    state.add_memlet_path(state.add_read(array), entry, tasklet, dst_conn="a", memlet=dace.Memlet(f"{array}[0]"))
    state.add_memlet_path(tasklet, exit_node, state.add_write(result), src_conn="b", memlet=dace.Memlet(f"{result}[0]"))
    return result


def _accumulate(A: dace.float64[10]):
    B = A + 1
    E = fails_late(B)
    return E * 2


def test_late_failure_creates_callback():
    callbacks = _compare(_accumulate, np.arange(10.0), strict=False)
    assert len(callbacks) == 1 and "[code-generation]" in callbacks[0] and "fails_late" in callbacks[0]


def test_late_failure_in_return():
    def program(B: dace.float64[4, 4]):
        return fails_late(B[0])

    assert _compare(program, np.arange(16.0).reshape(4, 4), strict=False)


def test_late_failure_in_strict_mode():
    with pytest.raises(dace.sdfg.InvalidSDFGError):
        _compare(_accumulate, np.arange(10.0), strict=True)


def test_error_of_running_program_does_not_run_it_again():
    calls = []

    def fails(value):
        calls.append(value)
        raise ValueError("while running")

    @dace.program
    def program(A: dace.float64[4]):
        fails(A[0])

    with dace.config.set_temporary("frontend", "strict_fallback", value=False):
        with pytest.raises(ValueError, match="while running"):
            program(np.arange(4.0))
    assert len(calls) == 1


# Errors that are now callbacks


def test_list_that_contains_its_previous_value():
    def program(n: dace.int64):
        x = float(n) + 0.5
        x = [x, x]
        return len(x)

    _compare(program, 3)


def test_comparison_of_shapes():
    def program(B: dace.float64[3, 5]):
        n, m = B.shape
        return B[0].shape == (m,)

    _compare(program, np.ones((3, 5)))


def test_array_identity():
    def program(A: dace.float64[3]):
        B = A
        C = A.copy()
        r = 0
        if B is A:
            r += 1
        if C is A:
            r += 10
        if C is not B:
            r += 100
        return r

    assert not _compare(program, np.ones(3))


def test_none_test_of_optional_array():
    def program(field: dace.float64[4] | None, A: dace.float64[4]):
        if field is None:
            A[:] = 1
        elif field is not None and A[0] > 2:
            A[:] = field

    for field, first in ((None, 0.0), (np.arange(4.0), 3.0), (np.arange(4.0), 0.0)):
        assert not _compare(program, field, np.full(4, first))


def test_size_of_boolean_selection():
    def program(A: dace.float64[10]):
        m = A > 4.5
        return A[~m].shape[0]

    _compare(program, np.arange(10.0))


def test_names_that_are_keywords_in_generated_code():
    def program(A: dace.float64[4]):
        new = A + 1
        double = np.sum(new)
        for i in range(3):
            new = new * 0.5
        return new + double

    assert not _compare(program, np.arange(4.0))


# Loop nests


def _nest(depth: int):
    """A loop nest in which each loop changes the type of a variable, which is assigned before the inner loop."""
    lines = ["def nest(A: dace.float64[4]):", "    s = 0.0"]
    for level in range(depth):
        indent = "    " * (level + 1)
        lines += [f"{indent}x{level} = 0", f"{indent}for i{level} in range(2):"]
    names = " + ".join(f"x{level}" for level in range(depth))
    lines.append("    " * (depth + 1) + f"s += A[0] + {names}")
    lines += ["    " * (level + 2) + f"x{level} = x{level} + 0.5" for level in reversed(range(depth))]
    return "\n".join([*lines, "    return s"])


def _parse_nest(depth: int, module_loader, monkeypatch) -> int:
    """The number of times that the body of a loop is lowered to parse a loop nest."""
    bodies = []
    original = loop_carried.lower_loop_body

    def count(body, state):
        bodies.append(body)
        original(body, state)

    with monkeypatch.context() as patch, module_loader("import dace\n" + _nest(depth)) as module:
        patch.setattr(loop_carried, "lower_loop_body", count)
        dace.program(module.nest).to_sdfg(simplify=False)
    return len(bodies)


def test_loop_nest_is_not_lowered_exponentially_often(temp_python_module, monkeypatch):
    counts = [_parse_nest(depth, temp_python_module, monkeypatch) for depth in (4, 8, 12)]
    assert counts == [depth * (depth + 3) // 2 for depth in (4, 8, 12)]


def test_loop_nest_result(temp_python_module):
    with temp_python_module("import dace\n" + _nest(3)) as module:
        assert not _compare(module.nest, np.ones(4))


if __name__ == "__main__":
    pytest.main([__file__])
