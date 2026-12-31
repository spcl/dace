# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A scalar connector bound to a length-one array keeps its bare meta-code reads valid once integrated.

Integration adopts the parent's descriptor, which turns the connector into an array: a bare ``span`` in an interstate
assignment (cp2k_grid_integrate's loop bound ``2 * span``) then named the pointer and nvcc rejected the kernel.
"""

import dace
from dace.sdfg import dealias


def nested_with_scalar_read() -> tuple[dace.SDFG, dace.SDFG]:
    inner = dace.SDFG("inner")
    inner.add_scalar("span", dace.int64)
    inner.add_array("out", [1], dace.int64)
    first = inner.add_state("first")
    last = inner.add_state("last")
    inner.add_edge(first, last, dace.InterstateEdge(assignments={"bound": "2 * span"}))
    task = last.add_tasklet("store", {}, {"o"}, "o = bound")
    last.add_edge(task, "o", last.add_write("out"), None, dace.Memlet("out[0]"))

    outer = dace.SDFG("outer")
    outer.add_array("span", [1], dace.int64)
    outer.add_array("out", [1], dace.int64)
    state = outer.add_state()
    node = state.add_nested_sdfg(inner, {"span"}, {"out"})
    state.add_edge(state.add_read("span"), None, node, "span", dace.Memlet("span[0]"))
    state.add_edge(node, "out", state.add_write("out"), None, dace.Memlet("out[0]"))
    return outer, inner


def nested_twice() -> tuple[dace.SDFG, dace.SDFG]:
    inner = nested_with_scalar_read()[1]
    middle = dace.SDFG("middle")
    middle.add_scalar("span", dace.int64)
    middle.add_array("out", [1], dace.int64)
    state = middle.add_state()
    node = state.add_nested_sdfg(inner, {"span"}, {"out"})
    state.add_edge(state.add_read("span"), None, node, "span", dace.Memlet("span[0]"))
    state.add_edge(node, "out", state.add_write("out"), None, dace.Memlet("out[0]"))

    outer = dace.SDFG("outer_twice")
    outer.add_array("span", [1], dace.int64)
    outer.add_array("out", [1], dace.int64)
    top = outer.add_state()
    wrapper = top.add_nested_sdfg(middle, {"span"}, {"out"})
    top.add_edge(top.add_read("span"), None, wrapper, "span", dace.Memlet("span[0]"))
    top.add_edge(wrapper, "out", top.add_write("out"), None, dace.Memlet("out[0]"))
    return outer, inner


def test_scalar_connector_adopting_a_length_one_array_reads_its_element() -> None:
    outer, inner = nested_with_scalar_read()
    dealias.convert_legacy_nested_sdfgs(outer)
    assert isinstance(inner.arrays["span"], dace.data.Array)
    assignments = [edge.data.assignments["bound"] for edge in inner.all_interstate_edges() if edge.data.assignments]
    assert assignments == ["2 * span[0]"], assignments


def test_grandchild_scalar_connector_reads_its_element() -> None:
    outer, inner = nested_twice()
    dealias.convert_legacy_nested_sdfgs(outer)
    assignments = [edge.data.assignments["bound"] for edge in inner.all_interstate_edges() if edge.data.assignments]
    assert assignments == ["2 * span[0]"], assignments


if __name__ == "__main__":
    test_scalar_connector_adopting_a_length_one_array_reads_its_element()
    test_grandchild_scalar_connector_reads_its_element()
