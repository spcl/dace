# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""
Tests expressions that access members of structures in generated code.
"""

import re

import numpy as np
import pytest

import dace
from dace import data
from dace.codegen.targets import cpp


def _structure(**kwargs) -> data.Structure:
    inner = data.Structure(dict(values=dace.float64[10]), name="InnerValues", **kwargs)
    return data.Structure(dict(values=dace.float64[10], factor=dace.float64, inner=inner), name="OuterValues", **kwargs)


def _add_tasklet(state: dace.SDFGState, reads: dict[str, str], write: str, code: str):
    """Adds a tasklet that reads elements into connectors and writes the element ``write``."""
    tasklet = state.add_tasklet("compute", set(reads.keys()), {"o"}, f"o = {code}")
    for connector, element in reads.items():
        memlet = dace.Memlet(element)
        state.add_edge(state.add_read(memlet.data), None, tasklet, connector, memlet)
    memlet = dace.Memlet(write)
    state.add_edge(tasklet, "o", state.add_write(memlet.data), None, memlet)


def test_expression():
    sdfg = dace.SDFG("expressions")
    sdfg.add_datadesc("s", _structure())
    assert cpp.ptr("s", sdfg.arrays["s"], sdfg) == "s"
    assert cpp.ptr("s.values", sdfg.arrays["s.values"], sdfg) == "s->values"
    assert cpp.ptr("s.inner.values", sdfg.arrays["s.inner.values"], sdfg) == "s->inner->values"


def test_member_of_renamed_structure():
    """The generated code refers to persistent data with another name."""
    sdfg = dace.SDFG("renamed")
    sdfg.add_datadesc("s", _structure(transient=True, lifetime=dace.AllocationLifetime.Persistent))
    root = cpp.ptr("s", sdfg.arrays["s"], sdfg)
    assert root != "s"
    assert cpp.ptr("s.inner.values", sdfg.arrays["s.inner.values"], sdfg) == f"{root}->inner->values"


@pytest.mark.parametrize("lifetime", ["Scope", "SDFG", "Persistent"])
@pytest.mark.parametrize("nested", [False, True])
def test_transient_structure(lifetime, nested):
    """Members of transient structures are accessed through the name with which the structure is allocated."""
    sdfg = dace.SDFG(f"transient_structure_{lifetime}_{nested}")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    sdfg.add_datadesc("s", _structure(transient=True, lifetime=dace.AllocationLifetime[lifetime]))
    write = sdfg.add_state("write", is_start_block=True)
    read = sdfg.add_state_after(write, "read")
    _add_tasklet(write, {"a": "A[1]"}, "s.values[2]", "a + 1")
    _add_tasklet(write, {"a": "A[1]"}, "s.factor[0]", "a + 2")
    _add_tasklet(write, {"a": "A[1]"}, "s.inner.values[3]", "a + 3")
    _add_tasklet(
        read, {"x": "s.values[2]", "y": "s.factor[0]", "z": "s.inner.values[3]"}, "B[0]", "x + 10 * y + 100 * z"
    )
    if nested:
        outer = dace.SDFG(f"nested_{sdfg.name}")
        outer.add_array("A", [10], dace.float64)
        outer.add_array("B", [10], dace.float64)
        state = outer.add_state()
        node = state.add_nested_sdfg(sdfg, {"A"}, {"B"})
        node.no_inline = True
        state.add_edge(state.add_read("A"), None, node, "A", dace.Memlet("A[0:10]"))
        state.add_edge(node, "B", state.add_write("B"), None, dace.Memlet("B[0:10]"))
        sdfg = outer

    # Every allocation is freed once, and members are freed while their structure still exists
    code = sdfg.generate_code()[0].clean_code
    allocated = re.findall(r"([\w>-]+) = (?:new|dace::aligned_new_array)\b", code)
    freed = re.findall(r"(?:delete |aligned_delete_array\()([\w>-]+)", code)
    allocated.remove("__state")
    freed = [name for name in freed if name != "__state"]
    assert len(allocated) == 4
    assert sorted(allocated) == sorted(freed)
    for structure in freed:
        members = [i for i, name in enumerate(freed) if name.startswith(f"{structure}->")]
        assert all(i < freed.index(structure) for i in members)

    a = np.arange(10, dtype=np.float64)
    b = np.zeros(10)
    sdfg(A=a, B=b)
    assert b[0] == 2 + 10 * 3 + 100 * 4


def test_members_as_nested_arguments():
    """Members are passed to nested SDFGs, with decimal literals in the index of the passed element."""
    nested = dace.SDFG("nested_members")
    nested.add_array("x", [1], dace.float64)
    nested.add_array("y", [10], dace.float64)
    nested.add_array("z", [1], dace.float64)
    _add_tasklet(nested.add_state(), {"a": "x[0]", "b": "y[4]"}, "z[0]", "a + 10 * b")

    sdfg = dace.SDFG("members_as_arguments")
    structure = _structure()
    sdfg.add_datadesc("s", structure)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_symbol("n", dace.int32)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(nested, {"x", "y"}, {"z"})
    node.no_inline = True
    state.add_edge(state.add_read("s.values"), None, node, "x", dace.Memlet("s.values[int(0.5 * n)]"))
    state.add_edge(state.add_read("s.inner.values"), None, node, "y", dace.Memlet("s.inner.values[0:10]"))
    state.add_edge(node, "z", state.add_write("out"), None, dace.Memlet("out[0]"))
    node.integrate_into_parent()

    values = np.arange(10, dtype=np.float64)
    inner_values = np.arange(20, 30, dtype=np.float64)
    inner_type = structure.members["inner"].dtype.base_type.as_ctypes()
    inner = inner_type(values=inner_values.__array_interface__["data"][0])
    outer_type = structure.dtype.base_type.as_ctypes()
    argument = outer_type(
        values=values.__array_interface__["data"][0], factor=1.0, inner=dace.dtypes.ctypes.pointer(inner)
    )
    out = np.zeros(1)
    sdfg(s=argument, out=out, n=6)
    assert out[0] == 3 + 10 * 24


def test_nested_sdfg_writes_to_structure():
    """A structure has the same type as an input and as an output of a nested SDFG."""
    structure = _structure()
    nested = dace.SDFG("nested_write")
    nested.add_datadesc("p", structure.clone())
    _add_tasklet(nested.add_state(), {"a": "p.values[1]"}, "p.values[2]", "a + 1")

    sdfg = dace.SDFG("write_to_structure")
    sdfg.add_datadesc("s", structure)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(nested, {"p"}, {"p"})
    node.no_inline = True
    state.add_edge(state.add_read("s"), None, node, "p", dace.Memlet("s[0]"))
    state.add_edge(node, "p", state.add_write("s"), None, dace.Memlet("s[0]"))
    dace.sdfg.infer_types.infer_connector_types(sdfg)
    assert node.in_connectors["p"] == node.out_connectors["p"] == structure.dtype

    values = np.arange(10, dtype=np.float64)
    argument = structure.dtype.base_type.as_ctypes()(values=values.__array_interface__["data"][0], factor=1.0)
    sdfg(s=argument)
    assert values[2] == 2


if __name__ == "__main__":
    test_expression()
    test_member_of_renamed_structure()
    for lifetime in ("Scope", "SDFG", "Persistent"):
        test_transient_structure(lifetime, False)
        test_transient_structure(lifetime, True)
    test_members_as_nested_arguments()
    test_nested_sdfg_writes_to_structure()
