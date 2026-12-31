# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Tests the types with which generated code declares variables. Whether data is read-only is a property of the variable
that accesses it and never of its data type, as type objects are shared between containers.
"""

import re

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.codegen.dispatcher import DefinedMemlets, DefinedType, VariableType

POINTER = dtypes.pointer(dace.float64)
POINTER_TO_POINTER = dtypes.pointer(POINTER)
CALLBACK = dtypes.callback(dace.float64, dace.float64, dace.int32)


@pytest.mark.parametrize(
    "variable_type, expected",
    [
        (VariableType(dace.float64), "double x"),
        (VariableType(dace.float64, read_only=True), "const double x"),
        (VariableType(dace.float64, reference=True), "double& x"),
        (VariableType(dace.float64, read_only=True, reference=True), "const double& x"),
        (VariableType(POINTER), "double* x"),
        (VariableType(POINTER, read_only=True), "const double* x"),
        (VariableType(POINTER, read_only=True, restrict=True), "const double* __restrict__ x"),
        (VariableType(POINTER, reference=True), "double*& x"),
        (VariableType(POINTER, read_only=True, reference=True), "double* const& x"),
        # C++ converts neither ``double**`` nor ``double* const*`` to ``const double**``
        (VariableType(POINTER_TO_POINTER), "double** x"),
        (VariableType(POINTER_TO_POINTER, read_only=True), "double* const* x"),
        (VariableType(dtypes.opaque("dace::Stream<double>"), reference=True), "dace::Stream<double>& x"),
        # The name of a function pointer is inside its type
        (VariableType(CALLBACK), "double (*x)(double, int)"),
        (VariableType(CALLBACK, read_only=True), "double (* const x)(double, int)"),
        (VariableType(CALLBACK, reference=True), "double (*& x)(double, int)"),
        (VariableType(CALLBACK, read_only=True, reference=True), "double (* const& x)(double, int)"),
        (VariableType(dtypes.pointer(CALLBACK)), "double (** x)(double, int)"),
        (VariableType(dtypes.pointer(CALLBACK), read_only=True), "double (* const* x)(double, int)"),
        (VariableType(dtypes.pointer(CALLBACK), restrict=True), "double (** __restrict__ x)(double, int)"),
    ],
)
def test_declaration(variable_type, expected):
    assert variable_type.declare("x") == expected


def test_argument_types():
    array = dace.data.Array(dace.float64, [20])
    aliasing = dace.data.Array(dace.float64, [20], may_alias=True)
    global_scalar = dace.data.Scalar(dace.float64, storage=dace.StorageType.GPU_Global)
    assert VariableType.of_argument(array) == VariableType(POINTER, restrict=True)
    assert VariableType.of_argument(aliasing) == VariableType(POINTER)
    assert VariableType.of_argument(dace.data.Scalar(dace.float64)) == VariableType(dace.float64)
    assert VariableType.of_argument(global_scalar) == VariableType(POINTER, restrict=True)
    assert VariableType.of_argument(dace.data.Stream(dace.float64, 0)).declare("s") == "dace::Stream<double> s"


def test_read_only_belongs_to_the_variable():
    variables = DefinedMemlets()
    variables.add("a", DefinedType.Pointer, POINTER)
    variables.enter_scope(None)
    variables.add("a", DefinedType.Pointer, POINTER, allow_shadowing=True, read_only=True)

    assert variables.get("a") == (DefinedType.Pointer, POINTER)
    assert variables.is_read_only("a")
    assert not variables.is_read_only("a", ancestor=1)
    variables.exit_scope(None)
    assert not variables.is_read_only("a")
    with pytest.raises(KeyError):
        variables.is_read_only("b")


def test_type_names_are_rejected():
    variables = DefinedMemlets()
    with pytest.raises(TypeError, match="opaque"):
        variables.add("a", DefinedType.Pointer, "double*")
    with pytest.raises(TypeError, match="opaque"):
        variables.add_global("a", DefinedType.Pointer, "double*")


def test_callback_type_name():
    assert CALLBACK.ctype == "double (*)(double, int)"
    assert dtypes.pointer(CALLBACK).ctype == "double (**)(double, int)"
    assert str(VariableType(CALLBACK, read_only=True)) == "double (* const)(double, int)"
    assert CALLBACK == dtypes.callback(dace.float64, dace.float64, dace.int32)
    assert CALLBACK != dtypes.callback(dace.float64, dace.float64)
    assert CALLBACK != dace.float64 and dace.float64 != CALLBACK


def test_callback_in_descriptors():
    array = dace.data.Array(CALLBACK, [20])
    assert dace.data.Scalar(CALLBACK).as_arg(name="x") == "double (*x)(double, int)"
    assert array.as_arg(name="x") == "double (* * __restrict__ x)(double, int)"
    assert VariableType.of_argument(array).declare("x") == "double (** __restrict__ x)(double, int)"
    definition = dtypes.struct("WithCallback", function=CALLBACK, value=dace.float64).emit_definition()
    assert "double (*function)(double, int);" in definition
    assert "double value;" in definition


def test_callback_as_data_and_symbol():
    """Passes one function pointer as data and another as a symbol to a nested SDFG that calls both."""
    function = dtypes.callback(dace.float64, dace.float64)
    nested = dace.SDFG("call_functions")
    nested.add_scalar("from_data", function)
    nested.add_symbol("from_symbol", function)
    nested.add_array("out", [1], dace.float64)
    state = nested.add_state()
    tasklet = state.add_tasklet("call", {"f"}, {"o"}, "o = f(2.0) + from_symbol(3.0);", dace.Language.CPP)
    state.add_edge(state.add_read("from_data"), None, tasklet, "f", dace.Memlet("from_data[0]"))
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))

    sdfg = dace.SDFG("callback_as_data_and_symbol")
    sdfg.add_scalar("square", function)
    sdfg.add_symbol("negate", function)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(nested, {"from_data"}, {"out"}, {"from_symbol": "negate"})
    node.no_inline = True
    state.add_edge(state.add_read("square"), None, node, "from_data", dace.Memlet("square[0]"))
    state.add_edge(node, "out", state.add_write("out"), None, dace.Memlet("out[0]"))

    out = np.zeros(1)
    sdfg(square=lambda x: x * x, negate=lambda x: -x, out=out)
    assert out[0] == 1.0


def _nested_read_of_pointers() -> dace.SDFG:
    """A nested SDFG that reads the first element behind every pointer of an array of pointers."""
    nested = dace.SDFG("read_pointers")
    nested.add_array("pointers", [2], POINTER)
    nested.add_array("out", [2], dace.float64)
    state = nested.add_state()
    tasklet = state.add_tasklet(
        "read", {"p": POINTER_TO_POINTER}, {"o"}, "o[0] = p[0][0]; o[1] = p[1][0];", language=dace.Language.CPP
    )
    state.add_edge(state.add_read("pointers"), None, tasklet, "p", dace.Memlet("pointers[0:2]"))
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0:2]"))

    sdfg = dace.SDFG("nested_read_of_pointers")
    sdfg.add_array("a", [3], dace.float64)
    sdfg.add_array("b", [3], dace.float64)
    sdfg.add_array("out", [2], dace.float64)
    sdfg.add_transient("pointers", [2], POINTER)
    state = sdfg.add_state()
    collect = state.add_tasklet(
        "collect", {"x", "y"}, {"p"}, "p[0] = const_cast<double*>(x); p[1] = const_cast<double*>(y);", dace.Language.CPP
    )
    state.add_edge(state.add_read("a"), None, collect, "x", dace.Memlet("a[0:3]"))
    state.add_edge(state.add_read("b"), None, collect, "y", dace.Memlet("b[0:3]"))
    pointers = state.add_access("pointers")
    state.add_edge(collect, "p", pointers, None, dace.Memlet("pointers[0:2]"))
    node = state.add_nested_sdfg(nested, {"pointers"}, {"out"})
    node.no_inline = True
    state.add_edge(pointers, None, node, "pointers", dace.Memlet("pointers[0:2]"))
    state.add_edge(node, "out", state.add_write("out"), None, dace.Memlet("out[0:2]"))
    return sdfg


def test_read_only_array_of_pointers():
    sdfg = _nested_read_of_pointers()
    out = np.zeros(2)
    sdfg(a=np.array([1.0, 2.0, 3.0]), b=np.array([4.0, 5.0, 6.0]), out=out)
    assert np.array_equal(out, [1.0, 4.0])


def test_code_generation_does_not_change_types():
    sdfg = _nested_read_of_pointers()
    shared_types = [desc.dtype for nsdfg in sdfg.all_sdfgs_recursive() for desc in nsdfg.arrays.values()]
    names = [dtype.ctype for dtype in shared_types]
    sdfg.generate_code()
    assert [dtype.ctype for dtype in shared_types] == names
    assert dace.float64.ctype == "double"


def test_qualifiers_are_not_repeated_in_kernels():
    """A read-only argument of a nested SDFG stays read-only (once) in a kernel, and in a nested SDFG in the kernel."""
    nested = dace.SDFG("nested_read")
    nested.add_array("x", [10], dace.float64, storage=dace.StorageType.GPU_Global)
    nested.add_array("y", [1], dace.float64, storage=dace.StorageType.GPU_Global)
    state = nested.add_state()
    tasklet = state.add_tasklet("sum", {"values": POINTER}, {"o"}, "o = values[0] + values[9];", dace.Language.CPP)
    state.add_edge(state.add_read("x"), None, tasklet, "values", dace.Memlet("x[0:10]"))
    state.add_edge(tasklet, "o", state.add_write("y"), None, dace.Memlet("y[0]"))

    sdfg = dace.SDFG("nested_read_in_kernel")
    sdfg.add_array("A", [10], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("B", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": "0:20"}, schedule=dace.ScheduleType.GPU_Device)
    node = state.add_nested_sdfg(nested, {"x"}, {"y"})
    node.no_inline = True
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="x", memlet=dace.Memlet("A[0:10]"))
    state.add_memlet_path(node, exit_node, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))
    node.integrate_into_parent()

    outer = dace.SDFG("kernel_in_nested_sdfg")
    outer.add_array("A", [10], dace.float64, storage=dace.StorageType.GPU_Global)
    outer.add_array("B", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    state = outer.add_state()
    node = state.add_nested_sdfg(sdfg, {"A"}, {"B"})
    node.no_inline = True
    state.add_edge(state.add_read("A"), None, node, "A", dace.Memlet("A[0:10]"))
    state.add_edge(node, "B", state.add_write("B"), None, dace.Memlet("B[0:20]"))

    code = "\n".join(obj.clean_code for obj in outer.generate_code())
    assert re.search(r"void nested_read\w*\(const double\s*\*", code)
    assert not re.search(r"const\s+const", code)


if __name__ == "__main__":
    test_argument_types()
    test_read_only_belongs_to_the_variable()
    test_type_names_are_rejected()
    test_callback_type_name()
    test_callback_in_descriptors()
    test_callback_as_data_and_symbol()
    test_read_only_array_of_pointers()
    test_code_generation_does_not_change_types()
    test_qualifiers_are_not_repeated_in_kernels()
