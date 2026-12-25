# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Python objects as program arguments. An object is a ``pyobject`` handle, and the statements that use it run in callbacks.
"""

import numpy as np
import pytest

import dace
from dace.config import Config
from dace.sdfg.analysis.schedule_tree import treenodes as tn

#: The type of an argument that can be any Python object
PythonObject = dace.data.Scalar(dace.dtypes.pyobject())


class Inner:
    def __init__(self, data: np.ndarray):
        self.data = data


class Holder:
    def __init__(self):
        self.scalar = -1.0
        self.data = np.array([1.0, 2.5, -3.0, 0.25])
        self.inner = Inner(np.array([1.0, 2.5, -3.0, 0.25]))

    def total(self) -> float:
        return float(np.sum(self.data))


@pytest.fixture(autouse=True)
def _next_frontend():
    if not Config.get_bool("frontend", "use_nextgen"):
        pytest.skip("The classic frontend does not support objects as arguments")


def _assert_uses_callbacks(program: dace.frontend.python.parser.DaceProgram, *args) -> None:
    """Checks that the object remains a handle, and that the generated code does not use the C API of Python."""
    tree = program.to_schedule_tree(*args)
    assert isinstance(tree.containers["holder"].dtype, dace.dtypes.pyobject)
    assert any(isinstance(node, tn.PythonCallbackNode) for node in tree.preorder_traversal())
    code = program.to_sdfg(*args).generate_code()[0].clean_code
    assert "PyObject" not in code
    assert "Python.h" not in code


def test_assign_attributes():

    @dace.program
    def program(holder: PythonObject, A: dace.float64[4]):
        holder.scalar = A[0]
        holder.new_field = A[1]

    holder = Holder()
    values = np.array([3.5, 7.25, 0.0, 0.0])
    _assert_uses_callbacks(program, holder, values)
    program(holder, values)
    assert holder.scalar == 3.5
    assert holder.new_field == 7.25


def test_assign_literal():

    @dace.program
    def program(holder: PythonObject):
        holder.new_field = 4.25

    holder = Holder()
    _assert_uses_callbacks(program, holder)
    program(holder)
    assert holder.new_field == 4.25


def test_array_attribute():

    @dace.program
    def program(holder: PythonObject):
        for i in range(4):
            holder.data[i] = holder.data[i] + 1.0

    holder = Holder()
    expected = holder.data + 1.0
    _assert_uses_callbacks(program, holder)
    program(holder)
    assert np.allclose(holder.data, expected)


def test_nested_array_attribute():

    @dace.program
    def program(holder: PythonObject):
        for i in range(4):
            holder.inner.data[i] = holder.inner.data[i] + 1.0

    holder = Holder()
    expected = holder.inner.data + 1.0
    _assert_uses_callbacks(program, holder)
    program(holder)
    assert np.allclose(holder.inner.data, expected)


def test_assign_array_attribute():

    @dace.program
    def program(holder: PythonObject, A: dace.float64[4], out: dace.float64[4]):
        holder.new_data = A
        out[:] = holder.new_data[:]

    holder = Holder()
    values = np.array([1.0, 2.5, -3.0, 0.25])
    out = np.zeros(4)
    _assert_uses_callbacks(program, holder, values, out)
    program(holder, values, out)
    assert isinstance(holder.new_data, np.ndarray)
    assert np.allclose(out, values)
    assert np.allclose(holder.new_data, values)

    # The attribute is the array itself, not a copy
    values[0] = 9.5
    assert holder.new_data[0] == 9.5


def test_read_attribute_and_call_method():

    @dace.program
    def program(holder: PythonObject, out: dace.float64[4]):
        out[:] = holder.total() + holder.scalar

    holder = Holder()
    out = np.zeros(4)
    _assert_uses_callbacks(program, holder, out)
    program(holder, out)
    assert np.allclose(out, 0.75 - 1.0)


def test_dictionary_argument():

    @dace.program
    def program(holder, out: dace.float64[4]):
        out[:] = holder["value"]

    out = np.zeros(4)
    _assert_uses_callbacks(program, {"value": 3.0}, out)
    program({"value": 3.0}, out)
    assert np.allclose(out, 3.0)


if __name__ == "__main__":
    test_assign_attributes()
    test_assign_literal()
    test_array_attribute()
    test_nested_array_attribute()
    test_assign_array_attribute()
    test_read_attribute_and_call_method()
    test_dictionary_argument()
