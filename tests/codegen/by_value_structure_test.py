# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests structures and arrays that are stored by value in other structures.
"""

import ctypes
import re

import numpy as np
import pytest

import dace
from dace import data
from dace.codegen.targets import cpp


def _add_tasklet(state: dace.SDFGState, reads: dict[str, str], write: str, code: str):
    """Adds a tasklet that reads elements into connectors and writes the element ``write``."""
    tasklet = state.add_tasklet("compute", set(reads.keys()), {"o"}, f"o = {code}")
    for connector, element in reads.items():
        memlet = dace.Memlet(element)
        state.add_edge(state.add_read(memlet.data), None, tasklet, connector, memlet)
    memlet = dace.Memlet(write)
    state.add_edge(tasklet, "o", state.add_write(memlet.data), None, memlet)


def test_descriptors():
    N = dace.symbol("N")
    with pytest.raises(ValueError, match="symbolic"):
        data.Structure(dict(a=data.Array(dace.float64, [N], byval=True)))
    with pytest.raises(ValueError, match="opaque"):
        data.Structure(dict(a=dace.float64), opaque=True)
    with pytest.raises(ValueError, match="more dimensions"):
        data.ContainerArray(data.Array(dace.float64, [5], byval=True), [3])
    assert data.ContainerArray(data.Scalar(dace.float64), [4]).dtype == dace.float64
    # References and views to data that is stored by value are pointers
    structure = data.Structure(dict(a=dace.float64), name="ByValue", byval=True, packed=True)
    for desc in (data.View.view(structure), data.Reference.view(structure)):
        assert not desc.byval
        assert desc.dtype == dace.pointer(structure.dtype)
        assert desc.dtype.base_type.packed
    assert not data.Reference.view(data.Array(dace.float64, [5], byval=True)).byval
    assert isinstance(data.Reference.view(data.Scalar(dace.float64)), data.ArrayReference)
    assert structure.clone().byval


def _mixed_structure(outer_byval: bool, inner_byval: bool, array_byval: bool, **kwargs) -> data.Structure:
    inner = data.Structure(
        dict(tag=dace.int8, values=data.Array(dace.float64, [2, 5], byval=array_byval)),
        name=f"Inner{inner_byval:d}{array_byval:d}",
        byval=inner_byval,
        packed=True,
        **kwargs,
    )
    return data.Structure(
        dict(factor=dace.float64, inner=inner, values=data.Array(dace.float64, [10], byval=array_byval)),
        name=f"Outer{outer_byval:d}{inner_byval:d}{array_byval:d}",
        byval=outer_byval,
        **kwargs,
    )


_BY_VALUE = [(o, i, a) for o in (False, True) for i in (False, True) for a in (False, True)]


@pytest.mark.parametrize("byval", _BY_VALUE)
def test_expression_of_members_by_value(byval):
    outer, inner, _ = byval
    sdfg = dace.SDFG("expressions_by_value")
    sdfg.add_datadesc("s", _mixed_structure(*byval))
    expected = "s" + (".inner" if outer else "->inner") + (".values" if inner else "->values")
    assert cpp.ptr("s.inner.values", sdfg.arrays["s.inner.values"], sdfg) == expected


@pytest.mark.parametrize("byval", _BY_VALUE)
@pytest.mark.parametrize("lifetime", ["Scope", "Persistent"])
def test_transient_structure_by_value(byval, lifetime):
    sdfg = dace.SDFG(f"transient_by_value_{lifetime}_" + "".join(str(int(b)) for b in byval))
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    sdfg.add_datadesc("s", _mixed_structure(*byval, transient=True, lifetime=dace.AllocationLifetime[lifetime]))
    write = sdfg.add_state("write", is_start_block=True)
    read = sdfg.add_state_after(write, "read")
    _add_tasklet(write, {"a": "A[1]"}, "s.values[2]", "a + 1")
    _add_tasklet(write, {"a": "A[1]"}, "s.factor[0]", "a + 2")
    _add_tasklet(write, {"a": "A[1]"}, "s.inner.values[1, 3]", "a + 3")
    _add_tasklet(
        read, {"x": "s.values[2]", "y": "s.factor[0]", "z": "s.inner.values[1, 3]"}, "B[0]", "x + 10 * y + 100 * z"
    )

    # Only data that is not stored by value is allocated
    code = sdfg.generate_code()[0].clean_code
    outer, inner, array = byval
    allocations = len(re.findall(r" = (?:new|dace::aligned_new_array)\b", code)) - 1  # Without the program state
    assert allocations == (not outer) + (not inner) + 2 * (not array)
    assert len(re.findall(r"delete (?!__state;)|aligned_delete_array\(", code)) == allocations

    b = np.zeros(10)
    sdfg(A=np.arange(10, dtype=np.float64), B=b)
    assert b[0] == 2 + 10 * 3 + 100 * 4


@pytest.mark.parametrize("byval", _BY_VALUE)
@pytest.mark.parametrize("use_view", [False, True])
def test_argument_by_value(byval, use_view):
    """Members of a program argument are viewed, passed to a nested SDFG, and written there."""
    structure = _mixed_structure(*byval)
    inner_desc = structure.members["inner"]
    suffix = f"{int(use_view)}_" + "".join(str(int(b)) for b in byval)

    nested = dace.SDFG(f"nested_by_value_{suffix}")
    nested.add_datadesc("p", data.View.view(inner_desc).as_structure() if use_view else inner_desc.clone())
    nested.arrays["p"].transient = False
    nested.add_array("z", [1], dace.float64)
    _add_tasklet(nested.add_state(), {"a": "p.values[1, 2]", "t": "p.tag[0]"}, "z[0]", "a + 100 * t")

    sdfg = dace.SDFG(f"argument_by_value_{suffix}")
    sdfg.add_datadesc("s", structure)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_array("product", [1], dace.float64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(nested, {"p"}, {"z"})
    node.no_inline = True
    memlet = dace.Memlet("s.inner[0]")
    if use_view:
        sdfg.add_datadesc("v", data.View.view(inner_desc))
        view = state.add_access("v")
        state.add_edge(state.add_read("s.inner"), None, view, "views", memlet)
        state.add_edge(view, None, node, "p", dace.Memlet("v[0]"))
    else:
        state.add_edge(state.add_read("s.inner"), None, node, "p", memlet)
    state.add_edge(node, "z", state.add_write("out"), None, dace.Memlet("out[0]"))
    _add_tasklet(state, {"a": "s.values[3]", "f": "s.factor[0]"}, "product[0]", "a * f")
    sdfg.validate()

    class Values:
        def __init__(self, **members):
            self.__dict__.update(members)

    inner_values = np.arange(10, dtype=np.float64).reshape(2, 5).copy()
    values = np.arange(20, 30, dtype=np.float64)
    argument = structure.make_argument_from_object(
        Values(factor=2.0, inner=Values(tag=3, values=inner_values), values=values)
    )
    out, product = np.zeros(1), np.zeros(1)
    sdfg(s=argument, out=out, product=product)
    assert out[0] == 7 + 300
    assert product[0] == 23 * 2


@pytest.mark.parametrize("byval", [False, True])
def test_container_array_of_structures(byval):
    """Elements of a container array are structures or pointers to structures."""
    point = data.Structure(
        dict(x=dace.float64, y=data.Array(dace.float64, [3], byval=byval)), name=f"Point{byval:d}", byval=byval
    )
    sdfg = dace.SDFG(f"container_array_by_value_{byval}")
    sdfg.add_datadesc("points", data.ContainerArray(point, [4]))
    sdfg.add_datadesc("p", data.View.view(point))
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("p")
    state.add_edge(state.add_read("points"), None, view, "views", dace.Memlet("points[2]"))
    members = {"a": "p.x[0]", "b": "p.y[1]"}
    tasklet = state.add_tasklet("compute", set(members), {"o"}, "o = a + 10 * b")
    for connector, element in members.items():
        member = state.add_access(element.split("[")[0])
        state.add_edge(view, None, member, None, dace.Memlet())
        state.add_edge(member, None, tasklet, connector, dace.Memlet(element))
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0]"))

    struct = point.dtype if byval else point.dtype.base_type
    ctype = struct.as_ctypes()
    y = [np.full(3, i, np.float64) for i in range(4)]
    elements = [
        ctype(x=i + 1, y=(ctypes.c_double * 3)(*y[i]) if byval else y[i].__array_interface__["data"][0])
        for i in range(4)
    ]
    if byval:
        array = (ctype * 4)(*elements)
    else:
        array = (ctypes.POINTER(ctype) * 4)(*(ctypes.pointer(e) for e in elements))
    out = np.zeros(1)
    sdfg(points=ctypes.cast(array, ctypes.POINTER(ctypes.c_void_p)), out=out)
    assert out[0] == 3 + 10 * 2


if __name__ == "__main__":
    pytest.main([__file__])
