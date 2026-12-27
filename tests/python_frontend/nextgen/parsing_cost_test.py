# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests that the frontend does not repeat analyses. The tests count analyses, as the time depends on the machine.
"""

import copy
from collections import Counter

import numpy as np
import pytest

import dace
from dace.frontend.python import parse_session, parser, preprocessing
from dace.frontend.python.common import SDFGClosure, SDFGConvertible
from dace.frontend.python.nextgen.semantics import accesses, context
from dace.memlet import Memlet
from dace.sdfg import dealias
from dace.sdfg.copying import StoredSDFG, copy_sdfg
from dace.transformation.passes import write_conflict_resolution


def _counted(monkeypatch: pytest.MonkeyPatch, module, name: str) -> Counter:
    """Counts the calls of a function in a module."""
    function = getattr(module, name)
    calls = Counter()

    def counted(*args, **kwargs):
        calls[name] += 1
        return function(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


def test_signs_of_indices_are_analyzed_once():
    @dace.program
    def one_statement(a: dace.float64[20, 20], k: dace.int64):
        for i in range(1, 20):
            for j in range(i, 20):
                if k > 2 and k < i:
                    a[i, j] = a[i - 1, j] + a[i, j]

    @dace.program
    def four_statements(a: dace.float64[20, 20], k: dace.int64):
        for i in range(1, 20):
            for j in range(i, 20):
                if k > 2 and k < i:
                    a[i, j] = a[i - 1, j] + a[i, j]
                    a[i, j] = a[i - 1, j] * a[i, j]
                    a[i, j] = a[i - 1, j] - a[i, j]
                    a[i, j] = a[i - 1, j] / a[i, j]

    analyses = []
    for program in (one_statement, four_statements):
        context.index_sign.cache_clear()
        program.to_schedule_tree()
        analyses.append(context.index_sign.cache_info().misses)
    assert 0 < analyses[1] == analyses[0]


def test_accesses_are_parsed_once_per_statement(monkeypatch):
    @dace.program
    def program(a: dace.float64[20], b: dace.float64[20]):
        for i in range(1, 19):
            a[i] = b[i - 1] + b[i + 1]

    calls = _counted(monkeypatch, accesses, "ParseMemlet")
    program.to_schedule_tree()
    assert 0 < calls["ParseMemlet"] <= 8


def test_changed_names_are_analyzed_again():
    """The same expression has another meaning after the names in it change."""

    @dace.program
    def program(a: dace.float64[20], b: dace.float64[20]):
        k = 2
        a[0] = b[k] + b[k]
        k = 5
        a[1] = b[k] + b[k]
        c = a
        a[2] = c[k] + c[1]
        c = b
        a[3] = c[k] + c[1]
        for k in range(3):
            a[4 + k] = c[k] + c[k]
        a[8] = c[k]

    expected, result = (np.arange(20.0), np.arange(20.0) + 100), (np.arange(20.0), np.arange(20.0) + 100)
    program.f(*expected)
    program(*result)
    assert np.array_equal(expected[0], result[0])


def test_reversed_slice_reads_the_size():
    """The index does not contain the size, but the forward slice that replaces it does."""
    N = dace.symbol("N")

    @dace.program
    def program(a: dace.float64[N], b: dace.float64[N], k: dace.int64):
        b[:] = 0
        b[k:0:-2] = a[k:0:-2]

    a, expected, result = np.arange(9.0), np.zeros(9), np.zeros(9)
    program.f(a, expected, 6)
    program(a, result, 6)
    assert np.array_equal(expected, result)


def test_labels_do_not_depend_on_the_run():
    @dace.program
    def callee(a):
        for i in range(10):
            if a[i] > 5:
                continue
            a[i] += 1

    @dace.program
    def program(a: dace.float64[10]):
        callee(a)
        with dace.named("part"):
            callee(a)
        while a[0] < 3:
            a[0] += 1
            if a[1] > 2:
                break

    def labels():
        sdfg = program.to_schedule_tree().as_sdfg(simplify=False)
        return [block.label for block in sdfg.all_control_flow_blocks()]

    kept = labels()
    assert labels() == kept


def test_repeated_nested_programs_are_parsed_once(monkeypatch):
    @dace.program(inline=False)
    def callee(a, factor: dace.compiletime):
        for i in range(10):
            a[i] = a[i] * factor

    @dace.program
    def program(a: dace.float64[10], b: dace.float64[10]):
        callee(a, 2)
        callee(b, 2)
        callee(a, 3)

    parsed = Counter()
    convert = parser.DaceProgram._schedule_tree_from_closure

    def counted(self, *args, **kwargs):
        parsed[self.name] += 1
        return convert(self, *args, **kwargs)

    monkeypatch.setattr(parser.DaceProgram, "_schedule_tree_from_closure", counted)
    sdfg = program.to_sdfg(simplify=False)
    # Once for each constant
    assert sorted(parsed.values()) == [1, 2]

    # The results are independent of each other
    nested = [node.sdfg for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG)]
    assert len(nested) == 3 and len(set(map(id, nested))) == 3

    # The next conversion parses the programs again
    program.to_sdfg(simplify=False)
    assert sorted(parsed.values()) == [2, 4]

    a, b = np.ones(10), np.ones(10)
    program(a, b)
    assert np.all(a == 6) and np.all(b == 2)


def test_repeated_nested_program_with_a_changed_closure():
    """A value in the closure of a program that changes between two calls."""

    class Scale:
        def __init__(self):
            self.factor = 2

        @dace.method(inline=False)
        def __call__(self, a):
            a[:] = a * self.factor

    scale = Scale()

    class Changes:
        def __sdfg__(self, *args, **kwargs):
            scale.factor = 5

            @dace.program
            def nothing(a: dace.float64[10]):
                a[0] = a[0]

            return nothing.to_sdfg(simplify=False)

        def __sdfg_signature__(self):
            return ["a"], []

    change = Changes()

    @dace.program
    def program(a: dace.float64[10]):
        scale(a)
        change(a)
        scale(a)

    sdfg = program.to_sdfg(simplify=False)
    code = "".join(str(node.code.as_string) for node, _ in sdfg.all_nodes_recursive() if hasattr(node, "code"))
    assert "5" in code or any("5" in str(value) for value in sdfg.constants.values())


def test_called_sdfgs_are_not_processed_again(monkeypatch):
    """The conflicts of a called SDFG are resolved and its memlets are propagated when it is created."""

    @dace.program(inline=False)
    def innermost(a):
        for i in dace.map[0:10]:
            a[i] += 1

    @dace.program(inline=False)
    def inner(a):
        innermost(a)

    @dace.program(inline=False)
    def outer(a):
        inner(a)

    @dace.program
    def program(a: dace.float64[10]):
        outer(a)

    analyzed = Counter()
    conflicting_writes = write_conflict_resolution._conflicting_writes

    def counted(state, sdfg):
        analyzed["maps"] += sum(isinstance(node, dace.nodes.MapEntry) for node in state.nodes())
        return conflicting_writes(state, sdfg)

    monkeypatch.setattr(write_conflict_resolution, "_conflicting_writes", counted)
    sdfg = program.to_sdfg(simplify=False)
    assert analyzed["maps"] == 1
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.NestedSDFG):
            assert all(edge.data.volume == 10 for edge in state.all_edges(node))


def test_called_sdfg_without_propagated_memlets():
    """Memlets in an SDFG that was created by hand are propagated by the program that calls it."""
    called = dace.SDFG("called")
    called.add_array("a", [10], dace.float64)
    state = called.add_state()
    tasklet, entry, exit_node = state.add_mapped_tasklet(
        "write", {"i": "2:5"}, {}, "out = 1", {"out": Memlet("a[i]")}, external_edges=True
    )
    called.arg_names = ["a"]

    @dace.program
    def program(a: dace.float64[10]):
        called(a=a)

    sdfg = program.to_schedule_tree().as_sdfg(simplify=False)
    node, parent = next(each for each in sdfg.all_nodes_recursive() if isinstance(each[0], dace.nodes.NestedSDFG))
    assert str(parent.out_edges(node)[0].data.subset) == "2:5"
    a = np.zeros(10)
    program(a)
    assert np.array_equal(a, [0, 0, 1, 1, 1, 0, 0, 0, 0, 0])


def test_writes_to_constant_positions_need_no_proof(monkeypatch):
    @dace.program
    def program(a: dace.float64[8, 20]):
        for i in dace.map[0:20]:
            a[0, i] = 1
            a[1, i] = 2
            a[2, i] = 3
            a[3, i] = 4

    calls = _counted(monkeypatch, write_conflict_resolution, "proven_nonnegative")
    program.to_schedule_tree().as_sdfg(simplify=False)
    assert calls["proven_nonnegative"] == 0


def test_closures_are_resolved_once(monkeypatch):
    """Without sharing them, each of the programs resolves the closures of all programs that it calls again."""

    def level(called):
        class Level:
            def __init__(self):
                self.values = np.ones(10)

            @dace.method(inline=False)
            def __call__(self, a):
                a[:] = a + self.values
                if called is not None:
                    called(a)

        return Level()

    outermost = None
    for _ in range(5):
        outermost = level(outermost)

    @dace.program
    def program(a: dace.float64[10]):
        outermost(a)

    calls = _counted(monkeypatch, preprocessing, "preprocess_dace_program")
    sdfg = program.to_sdfg(simplify=False)
    assert calls["preprocess_dace_program"] == 1 + 2 * 5  # Each called program is a closure once and parsed once
    assert sum(not array.transient for array in sdfg.arrays.values()) == 1 + 5
    a = np.ones(10)
    program(a)
    assert np.all(a == 6)


def test_shared_closures_depend_on_the_callers():
    """A function that is already among the callers is a recursion, which an existing closure does not show."""

    @dace.program
    def called(a: dace.float64[10]):
        a[0] = 1

    resolved = []

    def resolve():
        closure = SDFGClosure()
        closure.callstack = [1, 2]
        resolved.append(closure)
        return closure

    session = parse_session.ParseSession()
    parent, recursion, deep, stopped = (SDFGClosure() for _ in range(4))
    recursion.callstack = [2, 5]
    deep.callstack = list(range(100, 100 + dace.Config.get("frontend", "implicit_recursion_depth")))
    first = session.resolve_closure(called, {0: 1.0}, {"a"}, parent, resolve)
    assert session.resolve_closure(called, {0: 1.0}, {"a"}, parent, resolve) is first and len(resolved) == 1
    session.resolve_closure(called, {0: 1.0}, {"a"}, recursion, resolve)
    session.resolve_closure(called, {0: 1.0}, {"a"}, deep, resolve)
    session.resolve_closure(called, {0: 2.0}, {"a"}, parent, resolve)
    session.resolve_closure(called, {0: 1}, {"a"}, parent, resolve)
    session.resolve_closure(called, {0: 1.0}, set(), parent, resolve)
    assert len(resolved) == 6

    stopped.depends_on_callers = True
    session.resolve_closure(called, {}, set(), parent, lambda: stopped)
    assert session.resolve_closure(called, {}, set(), parent, resolve) is not stopped


def test_stored_sdfg_shares_callbacks():
    def callback():
        return 1

    sdfg = dace.SDFG("outer")
    inner = dace.SDFG("inner")
    inner.add_state()
    inner.callback_objects = {"callback": callback}
    sdfg.add_state().add_nested_sdfg(inner, {}, {})
    stored = StoredSDFG(sdfg)
    assert inner.callback_objects == {"callback": callback}
    first, second = stored.load(), stored.load()
    assert first is not second and first.hash_sdfg() == sdfg.hash_sdfg()
    assert copy_sdfg(inner).parent_sdfg is None and inner.parent_sdfg is sdfg
    assert [each.callback_objects for each in first.all_sdfgs_recursive()] == [{}, {"callback": callback}]

    # Objects that cannot be pickled
    sdfg.constants_prop["value"] = (dace.data.Scalar(dace.pyobject()), lambda: 1)
    assert StoredSDFG(sdfg).load().constants_prop.keys() == {"value"}


def test_sdfg_of_other_objects_is_not_modified():
    """An object can return the same SDFG for each call, so the conversion must copy it."""

    @dace.program
    def add_one(a: dace.float64[10]):
        a[:] = a + 1

    class SameSDFG:
        def __init__(self):
            self.sdfg = add_one.to_sdfg(simplify=False)

        def __sdfg__(self, *args, **kwargs):
            return self.sdfg

        def __sdfg_signature__(self):
            return ["a"], []

    same = SameSDFG()
    before = same.sdfg.hash_sdfg()

    @dace.program
    def program(a: dace.float64[10], b: dace.float64[10]):
        same(a)
        same(b)

    sdfg = program.to_sdfg(simplify=False)
    nested = [node.sdfg for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG)]
    assert same.sdfg not in nested and len(set(map(id, nested))) == len(nested)
    assert same.sdfg.parent is None and same.sdfg.hash_sdfg() == before


def test_new_sdfgs_are_not_copied():
    """The SDFG becomes a part of the program if the object creates a new one for each call."""

    class Converted(SDFGConvertible):
        creates_new_sdfg = True

        def __init__(self) -> None:
            self.created: list[dace.SDFG] = []

        def __sdfg__(self, *args, **kwargs) -> dace.SDFG:
            sdfg = dace.SDFG("converted")
            sdfg.add_array("a", [4], dace.float64)
            state = sdfg.add_state()
            tasklet = state.add_tasklet("set", {}, {"out"}, "out = 1")
            state.add_edge(tasklet, "out", state.add_write("a"), None, dace.Memlet("a[0]"))
            self.created.append(sdfg)
            return sdfg

        def __sdfg_signature__(self):
            return ["a"], []

        def __sdfg_closure__(self, reevaluate=None):
            return {}

    converted = Converted()

    @dace.program
    def program(a: dace.float64[4]):
        converted(a)
        converted(a)

    sdfg = program.to_sdfg(simplify=False)
    nested = [each for each in sdfg.all_sdfgs_recursive() if each.name == "converted"]
    assert len(nested) == 2 and {id(each) for each in nested} == {id(each) for each in converted.created}


def test_unchanged_descriptions_are_not_passed_down():
    """Nested SDFGs that already describe a container in the same way as the caller are left alone."""
    sdfg = dace.SDFG("outer")
    sdfg.add_array("a", [10], dace.float64)
    inner = dace.SDFG("inner")
    inner.add_array("a", [10], dace.float64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(inner, {"a"}, {})
    state.add_edge(state.add_read("a"), None, node, "a", Memlet("a[0:10]"))
    kept = inner.arrays["a"]
    dealias.rebase_descendants(sdfg, "a", copy.deepcopy(sdfg.arrays["a"]), sdfg.arrays["a"])
    assert inner.arrays["a"] is kept
    old = copy.deepcopy(sdfg.arrays["a"])
    sdfg.arrays["a"].storage = dace.StorageType.CPU_Heap
    dealias.rebase_descendants(sdfg, "a", old, sdfg.arrays["a"])
    assert inner.arrays["a"].storage == dace.StorageType.CPU_Heap


def test_copies_of_immutable_and_mutable_parts():
    assert copy.deepcopy(dace.float64) is dace.float64
    structure = dace.data.Structure({"x": dace.float64}, name="Point").dtype
    assert copy.deepcopy(structure) == structure
    vector = dace.dtypes.vector(dace.float32, 4)
    assert copy.deepcopy(vector) is not vector and copy.deepcopy(vector) == vector

    code = dace.properties.CodeBlock("a = b + 1")
    copied = copy.deepcopy(code)
    copied.code[0].targets[0].id = "c"
    assert code.as_string == "a = (b + 1)" and copied.as_string == "c = (b + 1)"
    text = dace.properties.CodeBlock("a = b;", dace.dtypes.Language.CPP)
    assert copy.deepcopy(text) == text

    sdfg = dace.SDFG("original")
    sdfg.add_array("a", [10], dace.float64)
    duplicate = copy.deepcopy(sdfg)
    duplicate.arrays["a"].dtype = dace.float32
    assert sdfg.arrays["a"].dtype == dace.float64


if __name__ == "__main__":
    test_signs_of_indices_are_analyzed_once()
    test_changed_names_are_analyzed_again()
    test_reversed_slice_reads_the_size()
    test_labels_do_not_depend_on_the_run()
    with pytest.MonkeyPatch.context() as monkeypatch:
        test_accesses_are_parsed_once_per_statement(monkeypatch)
    test_repeated_nested_program_with_a_changed_closure()
    test_called_sdfg_without_propagated_memlets()
    test_copies_of_immutable_and_mutable_parts()
    test_shared_closures_depend_on_the_callers()
    test_stored_sdfg_shares_callbacks()
    test_sdfg_of_other_objects_is_not_modified()
    test_new_sdfgs_are_not_copied()
    test_unchanged_descriptions_are_not_passed_down()
    for test in (
        test_closures_are_resolved_once,
        test_repeated_nested_programs_are_parsed_once,
        test_called_sdfgs_are_not_processed_again,
        test_writes_to_constant_positions_need_no_proof,
        test_accesses_are_parsed_once_per_statement,
    ):
        with pytest.MonkeyPatch.context() as monkeypatch:
            test(monkeypatch)
