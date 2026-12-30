# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Shift operators outside of tasklets, which mean what they mean in Python: ``A >> B`` is only a memlet in a tasklet. Also
tests the methods of streams, which replace such memlets.
"""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.config import set_temporary
from dace.sdfg.analysis.schedule_tree import treenodes as tn

OFFSET = 2
LOG = []


def _value(value):
    return value.tolist() if hasattr(value, "tolist") else value


class Shifts:
    def __rshift__(self, other):
        LOG.append(("rshift", _value(other)))
        return 5

    def __lshift__(self, other):
        LOG.append(("lshift", _value(other)))
        return 6


class Reflected:
    def __rrshift__(self, other):
        LOG.append(("rrshift", _value(other)))
        return 7


class ReflectedArray(Reflected):
    __array_ufunc__ = None  # NumPy leaves the operator to this class


class NotImplementedShift:
    def __rshift__(self, other):
        LOG.append(("not implemented", _value(other)))
        return NotImplemented


class InPlace(Shifts):
    def __irshift__(self, other):
        LOG.append(("irshift", _value(other)))
        return self


class Pipe:
    def __init__(self):
        self.items = []

    def __lshift__(self, other):
        LOG.append(("push", _value(other)))
        self.items.append(other)
        return self


class Modifies:
    def __lshift__(self, other):
        other[0] = 99
        return other


shifts, reflected, reflected_array, in_place = Shifts(), Reflected(), ReflectedArray(), InPlace()
not_implemented, pipe, modifies = NotImplementedShift(), Pipe(), Modifies()


def record(value):
    LOG.append(value)
    return value


def _outcome(function, arguments):
    """The result of a function or the error that it raises, and all of its side effects."""
    LOG.clear()
    pipe.items.clear()
    try:
        result = _value(function(*arguments))
        if isinstance(result, list) and len(result) == 1:
            result = result[0]
    except Exception as error:
        result = type(error), str(error)
    values = [_value(argument) for argument in arguments if isinstance(argument, np.ndarray)]
    return result, values, list(LOG), [_value(item) for item in pipe.items]


def _callbacks(function, arguments):
    tree = dace.program(function).to_schedule_tree(*arguments)
    return [node for node in tree.preorder_traversal() if isinstance(node, tn.PythonCallbackNode)]


# Integers


def unused_shift(A: dace.int64[4]):
    tmp = np.ones(4, dtype=np.int64)
    tmp << A
    A[OFFSET] >> tmp[0]
    A[:] = tmp + 1


def used_shift(A: dace.int64[4]):
    for i in dace.map[0:4]:
        A[i] >> 1
        A[i] = A[i] << OFFSET


@pytest.mark.parametrize("function", (unused_shift, used_shift))
def test_integers(function):
    arguments = [np.arange(1, 5)]
    assert not _callbacks(function, arguments)
    assert _outcome(dace.program(function), [np.arange(1, 5)]) == _outcome(function, arguments)


# Operands without a shift operator


def float_arrays(A: dace.float64[4]):
    B = np.ones(4)
    A >> B


def float_scalars(A: dace.float64[4]):
    x, y = A[0], A[1]
    x << y


def in_branch(A: dace.float64[4]):
    if A[0] > 100:
        A << A
    A[1] = 7


def in_map(A: dace.float64[4]):
    for i in dace.map[0:4]:
        A[i] >> A[i]


def assigned(A: dace.float64[4]):
    B = A >> A
    A[:] = B


def handled(A: dace.float64[4]):
    try:
        A >> A
    except TypeError:
        A[0] = 7


def conflict_resolution(A: dace.float64[4]):
    B = np.ones(4)
    A >> B(4, lambda x, y: x + y)


def push(A: dace.float64[4]):
    stream = dace.define_stream(dace.float64, 4)
    for i in dace.map[0:4]:
        A[i] >> stream(-1)


def push_array(A: dace.float64[4]):
    stream = dace.define_stream(dace.float64, 4)
    stream << A


def pop(A: dace.float64[4]):
    stream = dace.define_stream(dace.float64, 4)
    stream >> A


@pytest.mark.parametrize(
    "function",
    (
        float_arrays,
        float_scalars,
        in_branch,
        in_map,
        assigned,
        handled,
        conflict_resolution,
        push,
        push_array,
        pop,
    ),
)
def test_unsupported_operands(function):
    expected = _outcome(function, [np.arange(4.0)])
    assert _outcome(dace.program(function), [np.arange(4.0)]) == expected
    assert function in (in_branch, handled) or expected[0][0] is TypeError


def test_integer_stream():
    """The elements of a stream are not the operand of a shift."""

    @dace.program
    def program(A: dace.int64[4]):
        stream = dace.define_stream(dace.int64, 4)
        stream >> A

    with pytest.raises(TypeError):
        program(np.arange(4))


def test_other_use_of_stream_in_callback():
    """Python cannot access the elements of a stream. Waiting for one would never end."""

    @dace.program
    def program(A: dace.float64[4]):
        stream = dace.define_stream(dace.float64, 4)
        print(stream)

    with set_temporary("frontend", "strict_fallback", value=True), pytest.raises(Exception, match='stream "stream"'):
        program(np.zeros(4))


# Objects


def method(A: dace.int64[4]):
    return shifts >> A


def unused_methods(A: dace.int64[4]):
    shifts >> A
    shifts << 3
    A[0] = 2


def typed_result(A: dace.int64[4]):
    x: dace.int64 = shifts << 2
    A[1] = x


def reflected_method(A: dace.int64[4]):
    A >> reflected
    3 >> reflected
    return A[1] >> reflected


def reflected_method_of_array(A: dace.int64[4]):
    return A >> reflected_array


def reflected_after_not_implemented(A: dace.int64[4]):
    return not_implemented >> reflected


def no_method(A: dace.int64[4]):
    not_implemented >> 3


def in_place_method(A: dace.int64[4]):
    x = in_place
    x >>= 4


def in_place_method_with_array(A: dace.int64[4]):
    x = in_place
    x >>= A


def no_in_place_method(A: dace.int64[4]):
    x = shifts
    x <<= A
    return x


def in_place_element(A: dace.int64[4]):
    A[1] >>= reflected


def pushes(A: dace.int64[4]):
    pipe << A << 2 << A[1]
    for i in range(3):
        pipe << i


def keeps_array(A: dace.int64[4]):
    tmp = A * 2
    pipe << tmp
    tmp[0] = 77


def modifies_array(A: dace.int64[4]):
    tmp = A * 2
    modifies << tmp
    A[1] = tmp[0]


def order(A: dace.int64[4]):
    record(1) >> reflected
    shifts >> record(2)
    shifts << record(3) + record(4)


OBJECT_PROGRAMS = (
    method,
    unused_methods,
    typed_result,
    reflected_method,
    reflected_method_of_array,
    reflected_after_not_implemented,
    no_method,
    in_place_method,
    in_place_method_with_array,
    no_in_place_method,
    in_place_element,
    pushes,
    keeps_array,
    modifies_array,
    order,
)


@pytest.mark.parametrize("function", OBJECT_PROGRAMS)
def test_objects(function):
    assert _outcome(dace.program(function), [np.arange(1, 5)]) == _outcome(function, [np.arange(1, 5)])


def operator_of_argument(A: dace.int64[4], shifted):
    shifted >> A[2]
    result: dace.int64 = shifted << 1
    shifted >>= A
    A[0] = result


@pytest.mark.parametrize("cls", (Shifts, InPlace))
def test_object_argument(cls):
    arguments = [[np.arange(1, 5), cls()] for _ in range(2)]
    expected = _outcome(operator_of_argument, arguments[0])
    assert _outcome(dace.program(operator_of_argument), arguments[1]) == expected
    assert len(expected[2]) == 3


def test_one_callback_for_each_operation():
    with set_temporary("frontend", "dont_fuse_callbacks", value=True):
        assert len(_callbacks(unused_methods, [np.arange(1, 5)])) == 2
        assert len(_callbacks(in_place_method_with_array, [np.arange(1, 5)])) == 1


# Methods of streams


def append(A: dace.float64[4], B: dace.float64[4]):
    stream = dace.define_stream(dace.float64, 4)
    stream.append(A[1])
    stream.append(3.0)
    stream.append(A[2] * 2)
    B[:] = stream.pop()


def append_in_map(A: dace.float64[4], B: dace.float64[4]):
    stream = dace.define_stream(dace.float64, 4)
    for i in dace.map[0:4]:
        if A[i] > 1:
            stream.append(A[i])
    B[:] = stream.pop()


def push_whole_array(A: dace.float64[4], B: dace.float64[4]):
    stream = dace.define_stream(dace.float64, 4)
    stream.push(A)
    B[:] = stream.pop()


def push_values_in_map(A: dace.float64[4], B: dace.float64[4]):
    stream = dace.define_stream(dace.float64, 8)
    for i in dace.map[0:2]:
        stream.push(A[i] * 2 + 1)
        stream.push(4.0)
    B[:] = stream.pop(4)


@pytest.mark.parametrize("nextgen", (False, True))
@pytest.mark.parametrize(
    "function, expected",
    (
        (append, [0, 1, 3, 4]),
        (append_in_map, [0, 0, 2, 3]),
        (push_whole_array, [0, 1, 2, 3]),
        (push_values_in_map, [1, 3, 4, 4]),
    ),
)
def test_stream_methods(function, expected, nextgen):
    with set_temporary("frontend", "use_nextgen", value=nextgen):
        A, B = np.arange(4.0), np.zeros(4)
        program = dace.program(function)
        assert not any(isinstance(dtype, dtypes.callback) for dtype in program.to_sdfg().symbols.values())
        program(A, B)
    assert sorted(B.tolist()) == expected


# Memlets in tasklets


@pytest.mark.parametrize("nextgen", (False, True))
def test_memlets_in_tasklets(nextgen):
    @dace.program
    def program(A: dace.float64[4], B: dace.float64[4], total: dace.float64[1]):
        stream = dace.define_stream(dace.float64, 4)

        @dace.map
        def double(i: _[0:4]):
            a << A[i]
            b >> B[i]
            b = 2 * a

        for i in dace.map[0:4]:
            with dace.tasklet:
                a << A[i]
                s >> stream(-1)
                t >> total(1, lambda x, y: x + y)[0]
                s = a
                t = a
        A[:] = stream.pop()

    A, B, total = np.arange(4.0), np.zeros(4), np.zeros(1)
    with set_temporary("frontend", "use_nextgen", value=nextgen):
        program(A, B, total)
    assert sorted(A.tolist()) == [0, 1, 2, 3]
    assert B.tolist() == [0, 2, 4, 6] and total[0] == 6


if __name__ == "__main__":
    pytest.main([__file__])
