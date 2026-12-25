# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests that expressions keep their meaning when they move into a scope whose parameter has the name of one of their
symbols.
"""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow import RedundantArray, RedundantSecondArray


def _parameters(sdfg: dace.SDFG) -> list[str]:
    return [p for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry) for p in node.map.params]


@pytest.mark.parametrize("in_range", (False, True))
def test_replace(in_range):
    sdfg = dace.SDFG(f"replace_symbol_{in_range}")
    sdfg.add_array("values", [4, 4], dace.float64)
    sdfg.add_symbol("n", dace.int64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "assign",
        dict(i="0:n" if in_range else "0:4"),
        {},
        "out = 10 * n + i",
        dict(out=dace.Memlet("values[n, i]")),
        external_edges=True,
    )
    sdfg.add_symbol("i", dace.int64)
    sdfg.replace_dict({"n": "i"})
    assert _parameters(sdfg) != ["i"]

    values, expected = np.zeros((4, 4)), np.zeros((4, 4))
    size = 2 if in_range else 4
    expected[2, :size] = 20 + np.arange(size)
    sdfg(values=values, i=2)
    assert np.array_equal(values, expected)


def test_unused_symbol_keeps_parameter():
    sdfg = dace.SDFG("replace_unused_symbol")
    sdfg.add_array("values", [4], dace.float64)
    sdfg.add_symbol("n", dace.int64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "assign", dict(i="0:4"), {}, "out = i", dict(out=dace.Memlet("values[i]")), external_edges=True
    )
    sdfg.replace_dict({"n": "i"})
    assert _parameters(sdfg) == ["i"]


def test_replace_parameter():
    """The name of a parameter is replaced as well, without another name for it."""
    sdfg = dace.SDFG("replace_parameter")
    sdfg.add_array("values", [4], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "assign", dict(i="0:4"), {}, "out = i", dict(out=dace.Memlet("values[i]")), external_edges=True
    )
    state.replace("i", "j")
    assert _parameters(sdfg) == ["j"]


def _loop_with_copy(name: str, copy_out: bool) -> dace.SDFG:
    """A loop over ``i`` with a copy from or to a row of a matrix, and a map that is also over ``i``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [4, 4], dace.float64)
    sdfg.add_array("B", [4, 4], dace.float64)
    sdfg.add_transient("row", [4], dace.float64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    row = state.add_access("row")
    state.add_mapped_tasklet(
        "double",
        dict(i="0:4"),
        dict(a=dace.Memlet("A[0, i]" if copy_out else "row[i]")),
        "b = 2 * a",
        dict(b=dace.Memlet("row[i]" if copy_out else "B[0, i]")),
        input_nodes=None if copy_out else {"row": row},
        output_nodes={"row": row} if copy_out else None,
        external_edges=True,
    )
    if copy_out:
        state.add_nedge(row, state.add_write("B"), dace.Memlet("B[i, 0:4]"))
    else:
        state.add_nedge(state.add_read("A"), row, dace.Memlet("A[i, 0:4]"))
    return sdfg


@pytest.mark.parametrize("copy_out", (False, True))
def test_redundant_array(copy_out):
    sdfg = _loop_with_copy(f"redundant_copy_{copy_out}", copy_out)
    transformation = RedundantArray if copy_out else RedundantSecondArray
    assert sdfg.apply_transformations(transformation, validate_all=True) == 1

    A, B = np.random.rand(4, 4), np.zeros((4, 4))
    expected = np.zeros((4, 4))
    if copy_out:
        expected[:] = 2 * A[0]
    else:
        expected[0] = 2 * A[3]  # The last iteration
    sdfg(A=A, B=B)
    assert np.allclose(B, expected)


def test_inline_nested_sdfg():
    nested = dace.SDFG("nested")
    nested.add_array("a", [4, 4], dace.float64)
    nested.add_array("b", [4, 4], dace.float64)
    nested.add_symbol("n", dace.int64)
    nested.add_state().add_mapped_tasklet(
        "scale",
        dict(i="0:4"),
        dict(inp=dace.Memlet("a[n, i]")),
        "out = n * inp",
        dict(out=dace.Memlet("b[n, i]")),
        external_edges=True,
    )

    sdfg = dace.SDFG("inline_with_same_symbol")
    sdfg.add_array("A", [4, 4], dace.float64)
    sdfg.add_array("B", [4, 4], dace.float64)
    sdfg.add_symbol("i", dace.int64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(nested, {"a"}, {"b"}, {"n": "i"})
    state.add_edge(state.add_read("A"), None, node, "a", dace.Memlet("A[0:4, 0:4]"))
    state.add_edge(node, "b", state.add_write("B"), None, dace.Memlet("B[0:4, 0:4]"))
    sdfg.simplify(validate_all=True)
    assert len(list(sdfg.all_sdfgs_recursive())) == 1

    A, B = np.random.rand(4, 4), np.zeros((4, 4))
    expected = np.zeros((4, 4))
    expected[3] = 3 * A[3]
    sdfg(A=A, B=B, i=3)
    assert np.allclose(B, expected)


@dace.program
def _scale(a: dace.float64[4], b: dace.float64[4], n: dace.int64):
    for i in dace.map[0:4]:
        b[i] = a[i] * n


def test_program_in_loop():

    @dace.program
    def scale_rows(A: dace.float64[4, 4], B: dace.float64[4, 4]):
        for i in range(4):
            _scale(A[i], B[i], i)

    A, B = np.random.rand(4, 4), np.zeros((4, 4))
    scale_rows(A, B)
    assert np.allclose(B, A * np.arange(4)[:, None])


def test_view_in_loop():

    @dace.program
    def scale_view(A: dace.float64[4, 4], B: dace.float64[4, 4]):
        for i in range(4):
            row = A[i]
            factor = i + 1
            for i in dace.map[0:4]:
                B[factor - 1, i] = row[i] * factor

    A, B = np.random.rand(4, 4), np.zeros((4, 4))
    scale_view(A, B)
    assert np.allclose(B, A * np.arange(1, 5)[:, None])


if __name__ == "__main__":
    test_replace(False)
    test_replace(True)
    test_unused_symbol_keeps_parameter()
    test_replace_parameter()
    test_redundant_array(False)
    test_redundant_array(True)
    test_inline_nested_sdfg()
    test_program_in_loop()
    test_view_in_loop()
