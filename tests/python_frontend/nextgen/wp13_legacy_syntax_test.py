# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Memlets between two containers (``tmp << A[i]``, ``A[i] >> stream(-1)``), which are statements of DaCe that Python would
evaluate as shift operators, and slice objects as indices. Both frontends must give them the same meaning.
"""

import numpy as np
import pytest

import dace
from dace.config import set_temporary
from dace.frontend.python.common import DaceUsageError
from dace.sdfg.analysis.schedule_tree import treenodes as tn

OFFSET = 3
ROWS = slice(1, 3)

both_frontends = pytest.mark.parametrize("nextgen", (False, True))


def _run(program, *arguments, nextgen: bool = True):
    """Runs a program without callbacks, and returns its result."""
    with set_temporary("frontend", "use_nextgen", value=nextgen):
        if nextgen:
            tree = program.to_schedule_tree(*arguments)
            assert not [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]
        return program(*arguments)


@both_frontends
def test_copy_between_arrays(nextgen):
    @dace.program
    def copies(A: dace.int64[8], B: dace.int64[8]):
        tmp = np.zeros(8, dtype=np.int64)
        tmp << A
        tmp[0:4] >> B[4:8]
        B[0:2] << A[6:8]

    A, B = np.arange(1, 9), np.zeros(8, np.int64)
    _run(copies, A, B, nextgen=nextgen)
    assert B.tolist() == [7, 8, 0, 0, 1, 2, 3, 4]


@both_frontends
def test_copy_keeps_the_number_of_elements(nextgen):
    @dace.program
    def reshapes(A: dace.float64[2, 4], B: dace.float64[8]):
        A >> B

    A, B = np.random.rand(2, 4), np.zeros(8)
    _run(reshapes, A, B, nextgen=nextgen)
    assert np.array_equal(B, A.reshape(8))


@both_frontends
def test_copy_changes_a_container_in_a_loop(nextgen):
    """The value of ``tmp`` at the start of an iteration is that of the previous one."""

    @dace.program
    def loop(A: dace.float64[8], B: dace.float64[8]):
        tmp = np.zeros(8)
        for i in range(3):
            B += tmp
            tmp << A

    A, B = np.random.rand(8), np.zeros(8)
    _run(loop, A, B, nextgen=nextgen)
    assert np.allclose(B, 2 * A)


@both_frontends
def test_conflict_resolution(nextgen):
    @dace.program
    def gather(A: dace.float64[3, 4], B: dace.float64[4, 3]):
        for i in dace.map[0:4]:
            local = dace.define_local([3], dace.float64)
            for j in dace.map[0:3]:
                local[j] = A[j, i]
            local[:] >> B(3, lambda x, y: x + y)[i, :]

    A, B = np.random.rand(3, 4), np.random.rand(4, 3)
    expected = A.T + B
    _run(gather, A, B, nextgen=nextgen)
    assert np.allclose(B, expected)


def test_conflict_resolution_of_one_element():
    """The generated code of the classic frontend adds the element to ``A`` instead."""

    @dace.program
    def update(A: dace.int64[8], B: dace.int64[8]):
        A[1:4] >> B[0:3]
        A[0] >> B(1, lambda x, y: x + y)[7]

    A, B = np.arange(1, 9), np.full(8, 10)
    _run(update, A, B)
    assert A.tolist() == list(range(1, 9))
    assert B.tolist() == [2, 3, 4, 10, 10, 10, 10, 11]


@both_frontends
def test_stream(nextgen):
    @dace.program
    def select(A: dace.float32[8], B: dace.float32[8]):
        stream = dace.define_stream(dace.float32, 8)
        for i in dace.map[0:8]:
            if A[i] > 4:
                A[i] >> stream(-1)
        stream >> B

    A, B = np.arange(8, dtype=np.float32), np.zeros(8, np.float32)
    _run(select, A, B, nextgen=nextgen)
    assert np.sort(B).tolist() == [0, 0, 0, 0, 0, 5, 6, 7]


def test_push_is_dynamic():
    @dace.program
    def push(A: dace.float32[8], B: dace.float32[8]):
        stream = dace.define_stream(dace.float32, 8)
        for i in dace.map[0:8]:
            if A[i] > 4:
                A[i] >> stream(-1)
        stream >> B

    memlets = [e.data for e, _ in push.to_sdfg(simplify=False).all_edges_recursive() if isinstance(e.data, dace.Memlet)]
    pushes = [memlet for memlet in memlets if memlet.data == "stream" and memlet.other_subset is not None]
    assert any(memlet.dynamic for memlet in pushes)


@both_frontends
def test_stream_of_a_whole_array(nextgen):
    @dace.program
    def through(A: dace.float64[8], B: dace.float64[8]):
        stream = dace.define_stream(dace.float64, 8)
        stream << A
        stream >> B

    A, B = np.random.rand(8), np.zeros(8)
    _run(through, A, B, nextgen=nextgen)
    assert np.array_equal(A, B)


def test_push_of_other_values():
    """The classic frontend only pushes containers."""

    @dace.program
    def push(A: dace.int64[8], B: dace.int64[4]):
        stream = dace.define_stream(dace.int64, 8)
        stream << 5
        stream << OFFSET
        stream << A[A[0]]
        stream << A[2] + 1
        stream >> B

    A, B = np.arange(1, 9), np.zeros(4, np.int64)
    _run(push, A, B)
    assert B.tolist() == [5, 3, 2, 4]


@both_frontends
def test_global_values_in_the_index(nextgen):
    @dace.program
    def offsets(A: dace.int64[8], B: dace.int64[8]):
        A[OFFSET : OFFSET + 2] >> B[0:2]
        B[OFFSET] << A[OFFSET]

    A, B = np.arange(1, 9), np.zeros(8, np.int64)
    _run(offsets, A, B, nextgen=nextgen)
    assert B.tolist() == [4, 5, 0, 4, 0, 0, 0, 0]


def test_index_that_depends_on_data():
    @dace.program
    def indirect(A: dace.int64[8], B: dace.int64[8]):
        A[A[0]] >> B[A[1]]
        A[A[2]] >> B(1, lambda x, y: x + y)[7]

    A, B = np.arange(1, 9), np.ones(8, np.int64)
    _run(indirect, A, B)
    assert B.tolist() == [1, 1, 2, 1, 1, 1, 1, 5]


def test_invalid_memlets_are_errors():
    @dace.program
    def sizes(A: dace.int64[8], B: dace.int64[8]):
        A[0:4] >> B

    @dace.program
    def scatter(A: dace.int64[8], B: dace.int64[8]):
        A[0] >> B(1, lambda x, y: x + y)[A[1]]

    for program in (sizes, scatter):
        with pytest.raises(DaceUsageError):
            program(np.arange(8), np.zeros(8, np.int64))


def test_memlet_in_a_callback():
    """Compiled code cannot catch exceptions, so the interpreter runs the memlet, which still copies the elements."""
    seen = []

    def note(value):
        seen.append(value)

    @dace.program
    def handler(A: dace.int64[8], B: dace.int64[8]):
        try:
            B << A
            note(1)
        except ValueError:
            pass

    A, B = np.arange(1, 9), np.zeros(8, np.int64)
    handler(A, B)
    assert np.array_equal(A, B) and seen == [1]


class Pipe:
    def __init__(self):
        self.received = []

    def __lshift__(self, value):
        self.received.append(np.array(value).tolist())
        return self


pipe = Pipe()


def test_operator_of_a_python_object():
    """Other objects can define the operator, which is not a memlet then."""

    @dace.program
    def send(A: dace.int64[3]):
        pipe << A

    pipe.received.clear()
    send(np.arange(3))
    assert pipe.received == [[0, 1, 2]]


def test_the_interpreter_does_not_replace_the_program():
    """Without compilation, Python would evaluate the memlet as a shift and drop the result."""

    @dace.program
    def copy(A, B):
        A >> B

    @dace.program
    def shift(A, B):
        B[:] = A >> 1

    assert not copy.is_valid_python
    assert shift.is_valid_python


@both_frontends
def test_slice_object_keeps_its_axis(nextgen):
    def select(A: dace.float64[5, 4]):
        return A[ROWS][0] + 0.0

    def single_row(A: dace.float64[5, 4]):
        return A[slice(2, 3)][0] + A[ROWS, 1][1]

    A = np.arange(20.0).reshape(5, 4).copy()
    for function in (select, single_row):
        assert np.array_equal(_run(dace.program(function), A, nextgen=nextgen), function(A))


if __name__ == "__main__":
    pytest.main([__file__])
