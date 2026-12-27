# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests the definitions of struct types in generated code.
"""

import ctypes
import json
import re

import numpy as np
import pytest

import dace
from dace import dtypes


def _sdfg_with_types(name: str, *types: dtypes.typeclass) -> dace.SDFG:
    """Creates an SDFG that defines types and writes the value 1."""
    sdfg = dace.SDFG(name)
    sdfg.extra_dtypes = list(types)
    sdfg.add_array("out", [1], dace.int32)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("write", {}, {"o"}, "o = 1")
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


def _definitions(sdfg: dace.SDFG) -> list[str]:
    """Returns the names of the structs that the generated code defines, in order."""
    return re.findall(r"^struct (\w+) \{", sdfg.generate_code()[0].clean_code, re.MULTILINE)


def _run(sdfg: dace.SDFG):
    out = np.zeros(1, np.int32)
    sdfg(out=out)
    assert out[0] == 1


def _roundtrip(dtype: dtypes.typeclass) -> dtypes.typeclass:
    return dtypes.json_to_typeclass(json.loads(json.dumps(dtype.to_json())))


def test_contained_struct_is_defined_first():
    inner = dace.struct("ContainedInner", a=dace.int32)
    outer = dace.struct("ContainedOuter", inner=inner, many=dtypes.fixedlenarray(inner, 3))
    sdfg = _sdfg_with_types("contained_structs", outer, inner)
    names = _definitions(sdfg)
    assert names[:2] == ["ContainedInner", "ContainedOuter"]
    assert names.count("ContainedInner") == 1
    _run(sdfg)


def test_struct_with_pointer_to_itself():
    node = dace.struct("ListNode", value=dace.float64, next=(dace.pointer(dtypes.opaque_struct("ListNode")), 1))
    sdfg = _sdfg_with_types("linked_list", dace.pointer(node))
    assert _definitions(sdfg)[0] == "ListNode"
    _run(sdfg)


@pytest.mark.parametrize("first", [0, 1])
def test_structs_that_refer_to_each_other(first):
    """One struct contains the other, which has a pointer back to it."""
    child = dace.struct("Child", parent=(dace.pointer(dtypes.opaque_struct("Parent")), 1))
    parent = dace.struct("Parent", child=child, sibling=(dace.pointer(child), 1))
    types = [child, parent]
    sdfg = _sdfg_with_types(f"mutual_structs_{first}", types[first], types[1 - first])
    assert _definitions(sdfg)[:2] == ["Child", "Parent"]
    _run(sdfg)


def test_pointer_to_struct_that_contains_the_current_one():
    contained = dace.struct("Contained", container=(dace.pointer(dtypes.opaque_struct("Container")), 1))
    container = dace.struct("Container", contained=contained)
    first = dace.struct("Contained", container=(dace.pointer(container), 1))
    sdfg = _sdfg_with_types("contained_pointer", first)
    code = sdfg.generate_code()[0].clean_code
    assert code.index("struct Container;") < code.index("struct Contained {") < code.index("struct Container {")
    _run(sdfg)


def test_opaque_struct():
    sdfg = _sdfg_with_types("opaque_struct", dace.pointer(dtypes.opaque_struct("Hidden")))
    code = sdfg.generate_code()[0].clean_code
    assert "struct Hidden;" in code
    assert "Hidden" not in _definitions(sdfg)
    _run(sdfg)

    container = dace.struct("ContainsHidden", hidden=dtypes.opaque_struct("Hidden"))
    with pytest.raises(ValueError, match="size is unknown"):
        _sdfg_with_types("contains_opaque_struct", container).generate_code()


def test_structs_in_callbacks():
    argument = dace.struct("CallbackArgument", a=dace.int32)
    sdfg = _sdfg_with_types("struct_in_callback")
    sdfg.add_symbol("function", dace.callback(None, argument))
    assert "CallbackArgument" in _definitions(sdfg)


def test_skipped_definition():
    known = dace.struct("KnownStruct", a=dace.int32)
    user = dace.struct("UserOfKnownStruct", known=known)
    sdfg = _sdfg_with_types("skipped_definition", user)
    sdfg.defs_to_skip = ["KnownStruct"]
    sdfg.append_global_code("struct KnownStruct { int a; };")
    sdfg = dace.SDFG.from_json(json.loads(json.dumps(sdfg.to_json())))
    assert sdfg.defs_to_skip == ["KnownStruct"]
    assert sdfg.extra_dtypes == [user]
    assert "UserOfKnownStruct" in _definitions(sdfg)
    assert sdfg.generate_code()[0].clean_code.count("struct KnownStruct {") == 1


@pytest.mark.parametrize("multistate", [False, True])
def test_inlining_keeps_types(multistate):
    dtype = dace.struct("InlinedStruct", a=dace.int32)
    nested = _sdfg_with_types(f"inlined_{multistate}", dtype)
    nested.defs_to_skip = ["SkippedStruct"]
    if multistate:
        nested.add_state_after(nested.start_block, "second")
    sdfg = dace.SDFG(f"inline_types_{multistate}")
    sdfg.add_array("out", [1], dace.int32)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(nested, {}, {"out"})
    state.add_edge(node, "out", state.add_write("out"), None, dace.Memlet("out[0]"))
    assert sdfg.as_schedule_tree().as_sdfg().extra_dtypes == [dtype]
    sdfg.simplify()
    assert not any(isinstance(n, dace.nodes.NestedSDFG) for n, _ in sdfg.all_nodes_recursive())
    assert sdfg.extra_dtypes == [dtype]
    assert sdfg.defs_to_skip == ["SkippedStruct"]


def test_serialization():
    N = dace.symbol("N")
    assert str(_roundtrip(dace.struct("SymbolicLength", a=(dace.pointer(dace.float64), N)))._length["a"]) == "N"

    packed = dace.struct("PackedStruct", a=dace.int8, b=dtypes.fixedlenarray(dace.float64, 2))
    packed.packed = True
    result = _roundtrip(packed)
    assert result.packed and not result.opaque
    assert result.fields["b"].ctype == "double[2]"
    assert ctypes.sizeof(result.as_ctypes()) == 17

    opaque = _roundtrip(dtypes.opaque_struct("OpaqueStruct"))
    assert opaque.opaque and not opaque.packed

    function = _roundtrip(dace.callback(dace.int32, dace.float64, variadic=True))
    assert function.variadic
    assert function.ctype == "int (*)(double, ...)"
    assert function != dace.callback(dace.int32, dace.float64)


def test_declarations():
    array = dtypes.fixedlenarray(dace.float32, 4)
    assert array.ctype == "float[4]"
    assert array.as_arg("a") == "float a[4]"
    assert dace.pointer(array).as_arg("a") == "float (* a)[4]"
    assert dace.pointer(array).ctype == "float (*)[4]"
    assert dtypes.fixedlenarray(array, 3).as_arg("a") == "float a[3][4]"
    function = dace.callback(None, dace.float64)
    assert dace.pointer(function).as_arg("f") == "void (** f)(double)"
    assert dtypes.fixedlenarray(function, 2).as_arg("f") == "void (*f[2])(double)"
    assert dace.pointer(dtypes.fixedlenarray(function, 2)).as_arg("f") == "void (*(* f)[2])(double)"
    assert dtypes.fixedlenarray(dace.pointer(dace.float32), 4).as_arg("a") == "float* a[4]"
    assert dtypes.fixedlenarray(array, 3).ctype == "float[3][4]"
    assert dtypes.fixedlenarray(function, 2).ctype == "void (*[2])(double)"
    with pytest.raises(ValueError, match="positive integer"):
        dtypes.fixedlenarray(dace.float32, dace.symbol("N"))


if __name__ == "__main__":
    pytest.main([__file__])
