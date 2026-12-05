# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A border memlet widened to the whole container of a nested SDFG reads the container's extent through the symbol
mapping: the nest's own shape symbol means nothing outside it."""

import numpy as np

import dace
from dace.sdfg.propagation import propagate_memlets_sdfg


def nest_writing_at_an_inner_symbol() -> dace.SDFG:
    inner = dace.SDFG("inner_shape_symbol")
    inner.add_symbol("M", dace.int64)
    inner.add_symbol("k", dace.int64)
    inner.add_array("A", ["M"], dace.float64)
    first = inner.add_state("first", is_start_block=True)
    body = inner.add_state_after(first, "write", assignments={"k": "M - 1"})
    tasklet = body.add_tasklet("one", {}, {"o"}, "o = 7.0")
    body.add_edge(tasklet, "o", body.add_write("A"), None, dace.Memlet("A[k]"))

    outer = dace.SDFG("outer_shape_mapping")
    outer.add_symbol("N", dace.int64)
    outer.add_array("A", ["N + 1"], dace.float64)
    state = outer.add_state("call")
    node = state.add_nested_sdfg(inner, {}, {"A"}, symbol_mapping={"M": "N + 1"})
    state.add_edge(node, "A", state.add_write("A"), None, dace.Memlet("A[0:N + 1]"))
    return outer


def test_a_widened_border_memlet_names_outer_symbols_only():
    sdfg = nest_writing_at_an_inner_symbol()
    propagate_memlets_sdfg(sdfg)
    (edge,) = sdfg.start_state.edges()
    assert {str(s) for s in edge.data.subset.free_symbols} == {"N"}, edge.data
    assert sdfg.free_symbols == {"N"}
    n = 5
    a = np.zeros(n + 1)
    sdfg(A=a, N=n)
    want = np.zeros(n + 1)
    want[n] = 7.0
    np.testing.assert_array_equal(a, want)


if __name__ == "__main__":
    test_a_widened_border_memlet_names_outer_symbols_only()
