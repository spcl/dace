# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Execution tests for programs that keep statements in the Python interpreter.

A callback is a *call argument* of the compiled program (a function pointer in
the C signature), and the next-generation frontend synthesizes the callable
itself instead of taking it from the caller's closure. The tree therefore
carries its callbacks (``ScheduleTreeRoot.callback_objects``) and hands them to
the SDFG it converts into (``SDFG.callback_objects``), which is what makes a
program with a callback callable without the caller reconstructing anything.
"""

import numpy as np
import pytest

import dace
from dace.frontend.python import nextgen
from dace.frontend.python.common import DaceSyntaxError
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: Side-effect sink for callbacks under test (module-level so the callbacks
#: resolve it as a global, like real user code does).
RECORD = []

SCALE = 2.0


def _callbacks(tree):
    return [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]


def note(value):
    RECORD.append(float(value))


def test_tree_carries_its_callbacks():

    @dace.program
    def program(A: dace.float64[4]):
        print(A)
        A[0] = 1.0

    tree = nextgen.parse_program(program)
    names = [node.outlined_function_name for node in _callbacks(tree)]
    assert names
    assert sorted(tree.callback_objects) == sorted(names)
    assert all(callable(value) for value in tree.callback_objects.values())


def test_converted_sdfg_carries_its_callbacks():

    @dace.program
    def program(A: dace.float64[4]):
        print(A)
        A[0] = 1.0

    tree = nextgen.parse_program(program)
    sdfg = tree.as_sdfg()
    assert sorted(sdfg.callback_objects) == sorted(tree.callback_objects)
    # The callback is a genuine argument of the compiled program, and it is the
    # SDFG's own object that fills it in.
    assert all(name in sdfg.symbols for name in sdfg.callback_objects)


def test_callback_runs_and_program_computes():
    RECORD.clear()

    @dace.program
    def program(A: dace.float64[4]):
        note(A[2])
        A[0] = A[0] + 1.0

    A = np.array([1.0, 2.0, 3.0, 4.0])
    nextgen.parse_program(program).as_sdfg()(A=A)

    assert RECORD == [3.0]
    assert np.allclose(A, [2.0, 2.0, 3.0, 4.0])


def test_program_whose_only_argument_is_a_callback():
    """No arrays, no symbols: the callback is the entire call signature."""
    RECORD.clear()

    @dace.program
    def program():
        note(7.0)

    nextgen.parse_program(program).as_sdfg()()

    assert RECORD == [7.0]


def test_callback_in_a_loop_runs_every_iteration():
    RECORD.clear()

    @dace.program
    def program(A: dace.float64[3]):
        for i in range(3):
            note(A[i])

    nextgen.parse_program(program).as_sdfg()(A=np.array([1.0, 2.0, 3.0]))

    assert RECORD == [1.0, 2.0, 3.0]


def test_callback_in_a_branch_runs_conditionally():
    RECORD.clear()

    @dace.program
    def program(A: dace.float64[2], flag: dace.int32):
        if flag > 0:
            note(A[0])

    sdfg = nextgen.parse_program(program).as_sdfg()
    sdfg(A=np.array([5.0, 6.0]), flag=0)
    assert RECORD == []
    sdfg(A=np.array([5.0, 6.0]), flag=1)
    assert RECORD == [5.0]


def test_callback_reached_through_an_attribute():
    """
    Preprocessing rewrites ``RECORD.append(...)`` to a call of a sanitized name
    that is a global of no scope, so the callable only exists in the closure the
    frontend detected it in. The callback's execution namespace has to carry it.
    """
    RECORD.clear()

    @dace.program
    def program(A: dace.float64[2]):
        RECORD.append(A[1])

    nextgen.parse_program(program).as_sdfg()(A=np.array([1.0, 8.0]))

    assert RECORD == [8.0]


def test_callback_inside_an_inlined_callee():
    """The callee's own detected callbacks come from the callee's closure."""
    RECORD.clear()

    @dace.program
    def callee(A: dace.float64[3]):
        note(A[0])
        A[1] = 5.0

    @dace.program
    def program(A: dace.float64[3]):
        callee(A)
        A[2] = 9.0

    A = np.array([1.0, 2.0, 3.0])
    nextgen.parse_program(program).as_sdfg()(A=A)

    assert RECORD == [1.0]
    assert np.allclose(A, [1.0, 5.0, 9.0])


def test_returning_a_callback_result():
    """The value a callback produces is returned like any other value."""

    @dace.program
    def program(A: dace.float64[5]):
        return sorted(A)

    result = nextgen.parse_program(program).as_sdfg()(A=np.array([3.0, 1.0, 2.0, 5.0, 4.0]))

    assert list(result) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_explicit_callback_argument_wins():
    """A callable passed at call time overrides the SDFG's own object."""
    RECORD.clear()
    replacements = []

    @dace.program
    def program(A: dace.float64[2]):
        note(A[0])

    tree = nextgen.parse_program(program)
    (name,) = tree.callback_objects
    sdfg = tree.as_sdfg()
    sdfg(A=np.array([9.0, 0.0]), **{name: lambda value: replacements.append(float(value))})

    assert RECORD == []
    assert replacements == [9.0]


def test_deep_copied_sdfg_keeps_its_callbacks():
    import copy

    @dace.program
    def program(A: dace.float64[2]):
        print(A)

    sdfg = nextgen.parse_program(program).as_sdfg()
    duplicate = copy.deepcopy(sdfg)

    assert duplicate.callback_objects == sdfg.callback_objects
    # A shared dictionary would leak edits between copies
    duplicate.callback_objects.clear()
    assert sdfg.callback_objects


def test_serialization_drops_callbacks():
    """Live objects do not round-trip through JSON, by construction."""

    @dace.program
    def program(A: dace.float64[2]):
        print(A)

    sdfg = nextgen.parse_program(program).as_sdfg()
    assert sdfg.callback_objects
    assert dace.SDFG.from_json(sdfg.to_json()).callback_objects == {}


def test_missing_callback_is_reported_as_a_callback():
    """
    An SDFG that lost its callbacks, for example by serialization, creates them again from their source code. If this is
    not possible, because the function that they call is missing, the error message explains the missing argument.
    """

    @dace.program
    def program(A: dace.float64[2]):
        RECORD.append(A)

    sdfg = nextgen.parse_program(program).as_sdfg()
    (name,) = sdfg.callback_objects
    sdfg.callback_objects = {}
    with pytest.raises(KeyError, match=f"{name}.*callback"):
        sdfg(A=np.array([1.0, 2.0]))


def test_named_region_in_callback():
    """A labeled group of statements stays complete in a statement that the interpreter runs."""

    @dace.program
    def program(A: dace.float64[20]):
        try:
            with dace.named("first part"):
                A[:] = 3
                A[1] = 4
        except ValueError:
            pass

    A = np.zeros(20)
    program(A)
    assert A[0] == 3 and A[1] == 4 and A[19] == 3


def test_merged_statements_in_callback():
    """All statements that canonicalization merged run, if the loop around them also becomes a callback."""

    @dace.program
    def program(A: dace.float64[20]):
        items = {0: "a", 1: "b"}
        for i in items:
            first = {"value": 1}
            second = {"value": 2}
            A[i] = first["value"] + second["value"]

    A = np.zeros(20)
    program(A)
    assert A[0] == 3 and A[1] == 3 and np.all(A[2:] == 0)


def test_tasklet_in_callback():
    @dace.program
    def program(A: dace.float64[20], indices: dace.int64[20]):
        for i in range(20):
            with dace.tasklet:
                a << A[indices[indices[i]]]
                b >> A[i]
                b = a + 1

    A = np.zeros(20)
    program(A, np.arange(20))
    assert np.all(A == 1)


def test_elements_of_python_objects():
    """Callbacks can read single elements of an object whose type is not known."""

    @dace.program
    def program(A: dace.float64[20]):
        ordered = sorted([3.0, 1.0, 2.0])
        words = "4 5 6".split()
        squares = {i: i * i for i in range(4)}
        A[0] = ordered[0]
        A[1] = float(words[1])
        A[2] = squares[3]

    A = np.zeros(20)
    program(A)
    assert A[0] == 1 and A[1] == 5 and A[2] == 9


def test_nonlocal_assignment():
    """The callback that calls a nested function would not see the variable of the program."""

    @dace.program
    def program(A: dace.float64[20]):
        x = 1.0

        def function():
            nonlocal x
            x = 2.0

        function()
        A[0] = x

    with pytest.raises(DaceSyntaxError, match="nested function"):
        program.to_schedule_tree()


def test_global_variables():
    """A program can read global variables, but it cannot assign them."""

    @dace.program
    def reads(A: dace.float64[20]):
        global SCALE
        A[0] = SCALE

    @dace.program
    def writes(A: dace.float64[20]):
        global SCALE
        SCALE = 3.0
        A[0] = SCALE

    A = np.zeros(20)
    reads(A)
    assert A[0] == SCALE
    assert not _callbacks(reads.to_schedule_tree())
    with pytest.raises(DaceSyntaxError, match="global variables"):
        writes.to_schedule_tree()


@pytest.mark.parametrize("name", ("ab", "aab"))
def test_string_operations(name):
    @dace.program
    def program(A: dace.float64[20], name: dace.compiletime):
        prefix = "a"
        text = prefix + "b"
        repeated = prefix * 2 + "b"
        if text == name:
            A[0] = 1
        if repeated == name:
            A[1] = 1
        if "a%d" % 3 == "a3" and prefix in name:
            A[2] = 1

    A = np.zeros(20)
    program(A, name)
    assert A[0] == (name == "ab") and A[1] == (name == "aab") and A[2] == 1
    assert not _callbacks(program.to_schedule_tree(A, name))


def test_string_in_loop():
    @dace.program
    def program(A: dace.float64[20]):
        text = "a"
        for i in range(3):
            text = text + "b"
        if text == "abbb":
            A[0] = 1

    A = np.zeros(20)
    program(A)
    assert A[0] == 1


def test_symbolic_value_as_argument():
    """An expression of symbols has a value in the callback."""
    N = dace.symbol("N")

    def store(value, target):
        target[0] = value

    @dace.program
    def program(a: dace.float64[N], b: dace.float64[N]):
        for i in range(3):
            value = 4 * N + i
            store(value, a)
            b[i] = a[0]

    result = np.zeros(5)
    program(np.zeros(5), result)
    assert np.array_equal(result, [20, 21, 22, 0, 0])


class Factor:
    def __init__(self):
        self.value = 2.0
        self.calls = 0

    def get(self) -> float:
        self.calls += 1  # Programs cannot modify attributes that are numbers
        return self.value


class Scaling:
    def __init__(self):
        self.factor = Factor()

    @dace.method
    def scale(self, a: dace.float64[4]):
        factor: dace.float64 = self.factor.get()
        a[:] = a * factor


def test_callback_in_schedule_tree_of_sdfg():
    """Programs can be optimized as schedule trees and converted back, which must not remove the callbacks."""
    scaling = Scaling()
    sdfg = scaling.scale.to_sdfg().as_schedule_tree().as_sdfg()
    assert sdfg.callback_objects and sdfg.callback_sources
    sdfg.name += "_from_tree"
    a = np.ones(4)
    sdfg(a=a, **scaling.scale.__sdfg_closure__())
    assert np.all(a == 2)
    assert scaling.factor.calls == 1


def test_callback_in_loaded_sdfg(tmp_path):
    """
    A file cannot contain the Python functions, so the callback is created again from its source code and the function
    that the caller passes.
    """
    scaling = Scaling()
    scaling.scale.to_sdfg().save(tmp_path / "scale.sdfg")
    sdfg = dace.SDFG.from_file(str(tmp_path / "scale.sdfg"))
    assert sdfg.callback_sources and not sdfg.callback_objects
    compiled = sdfg.compile()
    a = np.ones(4)
    compiled(a=a, **scaling.scale.__sdfg_closure__())
    assert np.all(a == 2)
    scaling.factor.value = 5.0
    compiled(a=a, **scaling.scale.__sdfg_closure__())
    assert np.all(a == 10)
    assert scaling.factor.calls == 2
    with pytest.raises(KeyError, match="it is a callback"):
        compiled(a=a)


def first_function(x) -> float:
    RECORD.append("first")
    return float(x) + 1


def second_function(x) -> float:
    RECORD.append("second")
    return float(x) * 10


@dace.program(inline=False)
def separate_program(a):
    value: dace.float64 = second_function(a[0])
    a[1] = value


@dace.program(inline=False)
def middle_program(a):
    separate_program(a)
    value: dace.float64 = first_function(a[1])
    a[2] = value


@pytest.mark.parametrize("convert", [False, True])
@pytest.mark.parametrize("load", [False, True])
def test_callbacks_in_nested_sdfgs(load, convert, tmp_path):
    """The callbacks of each program have the same names, before they are part of one program."""

    @dace.program
    def outer_program(a):
        value: dace.float64 = first_function(a[0])
        a[0] = value
        middle_program(a)

    a = np.ones(3)
    RECORD.clear()
    sdfg = outer_program.to_sdfg(a)
    if load:
        sdfg.save(tmp_path / "nested.sdfg")
        sdfg = dace.SDFG.from_file(str(tmp_path / "nested.sdfg"))
        sdfg.name += "_loaded"
    if convert:
        sdfg = sdfg.as_schedule_tree().as_sdfg()
        sdfg.name += "_from_tree"
    sdfg(a=a, **outer_program.__sdfg_closure__())
    assert np.allclose(a, [2, 20, 21])
    assert RECORD == ["first", "second", "first"]


class ScalingTwice:
    def __init__(self):
        self.first, self.second = Scaling(), Scaling()
        self.second.factor.value = 3.0

    @dace.method
    def run(self, a):
        self.first.scale(a)
        a[:] = a + 1
        self.second.scale(a)


@pytest.mark.parametrize("load", [False, True])
@pytest.mark.parametrize("use_regions", [False, True])
def test_callbacks_of_two_objects(use_regions, load, tmp_path):
    """Both objects have a method with the same name."""
    scaling, a = ScalingTwice(), np.ones(4)
    with dace.config.set_temporary("frontend", "function_call_regions", value=use_regions):
        sdfg = scaling.run.to_sdfg(a)
    if load:
        sdfg.save(tmp_path / "objects.sdfg")
        sdfg = dace.SDFG.from_file(str(tmp_path / "objects.sdfg"))
    sdfg.name += f"_{use_regions}_{load}"
    sdfg(a=a, **scaling.run.__sdfg_closure__())
    assert np.all(a == (1 * 2 + 1) * 3)
    assert scaling.first.factor.calls == scaling.second.factor.calls == 1


if __name__ == "__main__":
    test_tree_carries_its_callbacks()
    test_converted_sdfg_carries_its_callbacks()
    test_callback_runs_and_program_computes()
    test_program_whose_only_argument_is_a_callback()
    test_callback_in_a_loop_runs_every_iteration()
    test_callback_in_a_branch_runs_conditionally()
    test_callback_reached_through_an_attribute()
    test_callback_inside_an_inlined_callee()
    test_returning_a_callback_result()
    test_explicit_callback_argument_wins()
    test_deep_copied_sdfg_keeps_its_callbacks()
    test_serialization_drops_callbacks()
    test_missing_callback_is_reported_as_a_callback()
    test_named_region_in_callback()
    test_merged_statements_in_callback()
    test_tasklet_in_callback()
    test_elements_of_python_objects()
    test_nonlocal_assignment()
    test_global_variables()
    test_string_operations("ab")
    test_string_operations("aab")
    test_string_in_loop()
    test_symbolic_value_as_argument()
