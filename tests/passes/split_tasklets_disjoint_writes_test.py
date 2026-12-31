# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``SplitTasklets`` on the shapes ``ComplexToRealPairs`` leaves: the two components of a pair written by one tasklet,
a signed literal, and the edges a split takes over."""

import numpy as np

import dace
from dace.transformation.passes.split_tasklets import SplitTasklets, to_ssa


def pair_writer() -> dace.SDFG:
    """``out[i, 0] = x * y; out[i, 1] = x - y`` in one tasklet of a map."""
    sdfg = dace.SDFG("pair_writer")
    sdfg.add_array("x", [8], dace.float64)
    sdfg.add_array("y", [8], dace.float64)
    sdfg.add_array("out", [8, 2], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "pair",
        {"i": "0:8"},
        {"a": dace.Memlet("x[i]"), "b": dace.Memlet("y[i]")},
        "re = a * b\nim = a - b",
        {"re": dace.Memlet("out[i, 0]"), "im": dace.Memlet("out[i, 1]")},
        external_edges=True,
    )
    return sdfg


def tasklets(sdfg: dace.SDFG) -> list[dace.nodes.Tasklet]:
    return [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.Tasklet)]


def test_writes_to_disjoint_elements_of_one_array_are_split():
    sdfg = pair_writer()

    SplitTasklets(split_operations=False).apply_pass(sdfg, {})

    assert sorted(len(t.out_connectors) for t in tasklets(sdfg)) == [1, 1]
    x, y, out = np.arange(8.0), np.arange(8.0) + 2, np.zeros((8, 2))
    sdfg(x=x, y=y, out=out)
    assert np.array_equal(out, np.stack([x * y, x - y], axis=1))


def test_a_split_adds_no_ordering_edge():
    """``tmp -> t -> p, q -> sum -> out``: the split tasklets of ``t`` take over its edges, so removing ``t`` must not
    also order ``tmp`` before ``p`` and ``q`` by empty edges, which a later buffer split refuses."""
    sdfg = dace.SDFG("chain")
    sdfg.add_array("out", [1], dace.float64)
    for name in ("tmp", "p", "q"):
        sdfg.add_transient(name, [1], dace.float64)
    state = sdfg.add_state()
    tmp, p, q = state.add_access("tmp"), state.add_access("p"), state.add_access("q")
    seed = state.add_tasklet("seed", {}, {"v": None}, "v = 3.0")
    state.add_edge(seed, "v", tmp, None, dace.Memlet("tmp[0]"))
    tasklet = state.add_tasklet("t", {"a": None}, {"x": None, "y": None}, "x = a * 2.0\ny = a + 1.0")
    state.add_edge(tmp, None, tasklet, "a", dace.Memlet("tmp[0]"))
    state.add_edge(tasklet, "x", p, None, dace.Memlet("p[0]"))
    state.add_edge(tasklet, "y", q, None, dace.Memlet("q[0]"))
    total = state.add_tasklet("sum", {"m": None, "n": None}, {"s": None}, "s = m + n")
    state.add_edge(p, None, total, "m", dace.Memlet("p[0]"))
    state.add_edge(q, None, total, "n", dace.Memlet("q[0]"))
    state.add_edge(total, "s", state.add_write("out"), None, dace.Memlet("out[0]"))

    SplitTasklets(split_operations=False).apply_pass(sdfg, {})

    assert not any(edge.data.is_empty() for edge in state.edges())
    out = np.zeros(1)
    sdfg(out=out)
    assert np.array_equal(out, [10.0])


def test_an_operation_split_adds_no_ordering_edge():
    """``tmp -> t -> p -> copy -> out`` with ``t`` two operations: its operation tasklets take over its edges."""
    sdfg = dace.SDFG("op_chain")
    sdfg.add_array("out", [1], dace.float64)
    for name in ("tmp", "p"):
        sdfg.add_transient(name, [1], dace.float64)
    state = sdfg.add_state()
    tmp, p = state.add_access("tmp"), state.add_access("p")
    seed = state.add_tasklet("seed", {}, {"v": None}, "v = 3.0")
    state.add_edge(seed, "v", tmp, None, dace.Memlet("tmp[0]"))
    tasklet = state.add_tasklet("t", {"a": None}, {"x": None}, "x = a * 2.0 + a")
    state.add_edge(tmp, None, tasklet, "a", dace.Memlet("tmp[0]"))
    state.add_edge(tasklet, "x", p, None, dace.Memlet("p[0]"))
    copy = state.add_tasklet("copy", {"m": None}, {"s": None}, "s = m")
    state.add_edge(p, None, copy, "m", dace.Memlet("p[0]"))
    state.add_edge(copy, "s", state.add_write("out"), None, dace.Memlet("out[0]"))

    SplitTasklets(split_multi_output=False).apply_pass(sdfg, {})

    assert len(tasklets(sdfg)) == 4
    assert not any(edge.data.is_empty() for edge in state.edges())
    out = np.zeros(1)
    sdfg(out=out)
    assert np.array_equal(out, [9.0])


def test_a_signed_literal_is_an_operand_not_an_operation():
    assert to_ssa("o = a * -2.0") == ["o = a * -2.0"]


if __name__ == "__main__":
    test_writes_to_disjoint_elements_of_one_array_are_split()
    test_a_split_adds_no_ordering_edge()
    test_an_operation_split_adds_no_ordering_edge()
    test_a_signed_literal_is_an_operand_not_an_operation()
