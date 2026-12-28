# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Only iteration domains and data accesses keep their symbols. The pass demotes a symbol a loop updates from itself;
the demotion mechanism (``demote_symbols``) is tested on any assigned symbol, which is what other callers hand it."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.dataflow import AugAssignToWCR
from dace.transformation.interstate import LoopToMap
from dace.transformation.passes.canonicalize.normalization.demote_non_structural_symbols import (
    DemoteNonStructuralSymbols,
    assigned_symbols,
    demote_symbols,
)
from dace.transformation.passes.vectorization.demote_data_reading_interstate_symbols import (
    DemoteDataReadingInterstateSymbols,
)


def counting_sdfg() -> dace.SDFG:
    """ICON's ``clip_count``: ``n = N; k = 0; for i < n: if A[i] > 0.5: k = k + 1``, then ``C[0] = k``."""
    sdfg = dace.SDFG("count_above_half")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("C", [1], dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    loop = LoopRegion("loop", "i < n", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"n": "N", "k": "0"}))
    cond = ConditionalBlock("above")
    branch = ControlFlowRegion("count")
    first = branch.add_state(is_start_block=True)
    branch.add_state_after(first, assignments={"k": "k + 1"})
    cond.add_branch(dace.properties.CodeBlock("A[i] > 0.5"), branch)
    loop.add_node(cond, is_start_block=True)
    end = sdfg.add_state("end")
    sdfg.add_edge(loop, end, dace.InterstateEdge())
    write = end.add_tasklet("store", {}, {"o"}, "o = k")
    end.add_edge(write, "o", end.add_write("C"), None, dace.Memlet("C[0]"))
    return sdfg


def test_a_counter_becomes_a_scalar_and_its_loop_maps():
    """``k`` shapes nothing, so it becomes a scalar; ``n`` bounds the loop and stays a symbol."""
    sdfg = counting_sdfg()
    sdfg.validate()
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "k" in sdfg.arrays and "k" not in sdfg.symbols
    assert "n" in sdfg.symbols and "n" not in sdfg.arrays

    assert sdfg.apply_transformations_repeated(AugAssignToWCR) == 1
    assert sdfg.apply_transformations_repeated(LoopToMap) == 1

    A = np.arange(32, dtype=np.float64) / 31.0
    C = np.zeros(1, dtype=np.int64)
    sdfg(A=A, C=C, N=32)
    assert C[0] == np.count_nonzero(A > 0.5)


def test_a_demoted_value_keeps_its_arithmetic_as_written():
    """CloudSC's ``zrhc = ramid + (1 - ramid) * ((s - 0.8) / 0.2) ** 2`` must round exactly as the interstate edge
    did: a sympy round-trip distributes the divisor (``5.0 * s - 4.0``) and changes the last bits."""
    sdfg = dace.SDFG("demoted_value_as_written")
    sdfg.add_symbol("z", dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    use = sdfg.add_state_after(start, "use", assignments={"z": "0.3 + (1.0 - 0.3) * ((S[0] - 0.8) / 0.2) ** 2"})
    write = use.add_tasklet("store", {}, {"o"}, "o = z")
    use.add_edge(write, "o", use.add_write("R"), None, dace.Memlet("R[0]"))
    sdfg.validate()
    assert demote_symbols(sdfg, assigned_symbols) == 1
    sdfg.validate()

    assign = next(
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet) and n.label == "assign_z"
    )
    assert "/ 0.2" in assign.code.as_string, assign.code.as_string

    S = np.array([0.9137], dtype=np.float64)
    R = np.zeros(1)
    sdfg(S=S, R=R)
    assert R[0] == 0.3 + (1.0 - 0.3) * ((S[0] - 0.8) / 0.2) ** 2


@pytest.mark.parametrize(
    "code, renamed, expected",
    [
        ("o = x - z + y", "(x - _in_z) + y", lambda s, x, y: x - s + y),
        ("o = z / hypot(z, x)", "_in_z / hypot(_in_z, x)", lambda s, x, y: s / np.hypot(s, x)),
    ],
)
def test_a_tasklet_reading_a_demoted_symbol_keeps_its_expression(code, renamed, expected):
    """The read of a demoted symbol becomes a connector without reordering the tasklet: ``x - z + y`` stays in that
    order (sympy writes ``x + y - z``, which rounds differently). Every read is renamed, a call argument included."""
    sdfg = dace.SDFG("tasklet_keeps_expression")
    sdfg.add_symbol("z", dace.float64)
    for name in ("S", "X", "Y", "R"):
        sdfg.add_array(name, [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    use = sdfg.add_state_after(start, "use", assignments={"z": "S[0]"})
    tasklet = use.add_tasklet("combine", {"x", "y"}, {"o"}, code)
    use.add_edge(use.add_read("X"), None, tasklet, "x", dace.Memlet("X[0]"))
    use.add_edge(use.add_read("Y"), None, tasklet, "y", dace.Memlet("Y[0]"))
    use.add_edge(tasklet, "o", use.add_write("R"), None, dace.Memlet("R[0]"))
    sdfg.validate()
    assert demote_symbols(sdfg, assigned_symbols) == 1
    sdfg.validate()
    assert renamed in tasklet.code.as_string, tasklet.code.as_string

    S, X, Y, R = np.array([1e16]), np.array([1.0]), np.array([-1e16]), np.zeros(1)
    sdfg(S=S, X=X, Y=Y, R=R)
    assert R[0] == expected(S[0], X[0], Y[0])


def test_an_index_read_inside_a_branch_condition_stays_a_symbol():
    """``j = I[0]`` then ``if A[j] > 0.5``: ``j`` selects the element the condition reads, so it is a data-access
    symbol, while ``w = A[j]`` (a value only compared) becomes a scalar."""
    sdfg = dace.SDFG("index_in_condition")
    sdfg.add_symbol("j", dace.int64)
    sdfg.add_symbol("w", dace.float64)
    sdfg.add_array("I", [1], dace.int64)
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    read = sdfg.add_state_after(start, "read", assignments={"j": "I[0]"})
    cond = ConditionalBlock("above")
    branch = ControlFlowRegion("store")
    body = branch.add_state(is_start_block=True)
    write = body.add_tasklet("store", {}, {"o"}, "o = w")
    body.add_edge(write, "o", body.add_write("R"), None, dace.Memlet("R[0]"))
    cond.add_branch(dace.properties.CodeBlock("A[j] > 0.5"), branch)
    sdfg.add_node(cond)
    sdfg.add_edge(read, cond, dace.InterstateEdge(assignments={"w": "A[j]"}))
    sdfg.validate()
    assert demote_symbols(sdfg, assigned_symbols) == 1
    sdfg.validate()
    assert "j" in sdfg.symbols and "w" in sdfg.arrays

    I, A, R = np.array([2], dtype=np.int64), np.array([0.0, 0.1, 0.9, 0.2]), np.zeros(1)
    sdfg(I=I, A=A, R=R)
    assert R[0] == 0.9


def boolean_guard_sdfg() -> dace.SDFG:
    """``g = B[0]`` (a ``bool`` array element the frontend declares as an integer symbol), ``h = A[0] > 0.5``, then a
    branch on ``g and h`` stores into ``R``."""
    sdfg = dace.SDFG("boolean_guard")
    sdfg.add_symbol("g", dace.int32)
    sdfg.add_symbol("h", dace.bool)
    sdfg.add_array("B", [1], dace.bool)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    cond = ConditionalBlock("guarded")
    branch = ControlFlowRegion("store")
    body = branch.add_state(is_start_block=True)
    write = body.add_tasklet("store", {}, {"o"}, "o = 1.0")
    body.add_edge(write, "o", body.add_write("R"), None, dace.Memlet("R[0]"))
    cond.add_branch(dace.properties.CodeBlock("g and h"), branch)
    sdfg.add_node(cond)
    sdfg.add_edge(start, cond, dace.InterstateEdge(assignments={"g": "B[0]", "h": "A[0] > 0.5"}))
    sdfg.validate()
    return sdfg


def test_a_boolean_guard_stays_a_symbol():
    """A guard that only tests a branch is control flow, so canonicalization keeps both symbols."""
    sdfg = boolean_guard_sdfg()
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) is None
    assert "g" in sdfg.symbols and "h" in sdfg.symbols

    B, A, R = np.array([True]), np.array([0.9]), np.zeros(1)
    sdfg(B=B, A=A, R=R)
    assert R[0] == 1.0


def test_the_vectorizer_demotes_a_boolean_guard_reading_data():
    """A lane holds its own guard, so a guard read from data becomes a scalar branch lowering can turn into dataflow."""
    sdfg = boolean_guard_sdfg()
    assert DemoteDataReadingInterstateSymbols().apply_pass(sdfg, {}) == 2
    sdfg.validate()
    assert "g" in sdfg.arrays and "h" in sdfg.arrays

    B, A, R = np.array([True]), np.array([0.9]), np.zeros(1)
    sdfg(B=B, A=A, R=R)
    assert R[0] == 1.0


def float_guard_sdfg() -> dace.SDFG:
    """``g = A[0]; if g > 0.5: A[0] = 1`` (s275's ``if aa[0, i] > 0`` over the ``aa`` it writes)."""
    sdfg = dace.SDFG("float_guard")
    sdfg.add_symbol("g", dace.float64)
    sdfg.add_array("A", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    cond = ConditionalBlock("guarded")
    branch = ControlFlowRegion("store")
    body = branch.add_state(is_start_block=True)
    write = body.add_tasklet("store", {}, {"o"}, "o = 1.0")
    body.add_edge(write, "o", body.add_write("A"), None, dace.Memlet("A[0]"))
    cond.add_branch(dace.properties.CodeBlock("g > 0.5"), branch)
    sdfg.add_node(cond)
    sdfg.add_edge(start, cond, dace.InterstateEdge(assignments={"g": "A[0]"}))
    return sdfg


def test_a_float_guard_becomes_a_scalar_read_before_the_guarded_write():
    """A non-boolean guard is data: demoted, its read sits in its own state ahead of the branch that writes the same
    container, so the branch still tests the value read before its write."""
    sdfg = float_guard_sdfg()
    sdfg.validate()
    assert demote_symbols(sdfg, assigned_symbols) == 1
    assert "g" in sdfg.arrays and "g" not in sdfg.symbols

    A = np.array([0.9])
    sdfg(A=A)
    assert A[0] == 1.0
    A = np.array([0.2])
    sdfg(A=A)
    assert A[0] == 0.2


def test_a_value_assigned_once_from_data_becomes_a_scalar():
    """``z`` is computed from data and read only as data: it neither accesses data nor shapes it, so it is a scalar."""
    sdfg = dace.SDFG("assigned_once")
    sdfg.add_symbol("z", dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    use = sdfg.add_state_after(start, "use", assignments={"z": "S[0] * 2.0"})
    write = use.add_tasklet("store", {}, {"o"}, "o = z")
    use.add_edge(write, "o", use.add_write("R"), None, dace.Memlet("R[0]"))
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "z" in sdfg.arrays and "z" not in sdfg.symbols
    S, R = np.array([1.5]), np.zeros(1)
    sdfg(S=S, R=R)
    assert R[0] == 3.0


def test_a_sum_a_later_branch_reads_folds_into_its_compute_state():
    """A float accumulator a stop test reads is a symbol; demoted, its store must rejoin the sum for a reduction."""
    sdfg = dace.SDFG("sum_then_stop")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("s", dace.float64)
    sdfg.add_array("r", ["N"], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    sdfg.add_array("out", [1], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"s": "0.0"}))
    body = loop.add_state("body", is_start_block=True)
    tail = loop.add_state_after(body, "tail")
    task = body.add_tasklet("square", {"x"}, {"y"}, "y = x * x + s")
    body.add_edge(body.add_read("r"), None, task, "x", dace.Memlet("r[i]"))
    body.add_edge(task, "y", body.add_write("t"), None, dace.Memlet("t[0]"))
    loop.edges_between(body, tail)[0].data.assignments["s"] = "t"
    after = sdfg.add_state_after(loop, "after")
    done = after.add_tasklet("store", {}, {"y"}, "y = s")
    after.add_edge(done, "y", after.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()

    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) == 1
    states = [b for b in loop.nodes() if isinstance(b, dace.SDFGState)]
    assert len(states) == 1, "the load, the sum and the store of the accumulator sit in one state"


def value_on_an_edge(name: str, value: str) -> tuple[dace.SDFG, dace.SDFGState]:
    """``z = value`` on the edge into the returned state; ``A`` is data, ``I`` holds indices."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("I", [4], dace.int64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_symbol("z", dace.float64)
    state = sdfg.add_state_after(sdfg.add_state(is_start_block=True), assignments={"z": value})
    return sdfg, state


def result_of(sdfg: dace.SDFG) -> float:
    b = np.zeros(1)
    sdfg(A=np.arange(1.0, 5.0), I=np.array([2, 0, 0, 0]), B=b)
    return b[0]


# Reproducer (never remove): no memlet holds ``A[I[0]]``, and the demotion stopped with a ValueError
def test_a_value_read_through_an_index_array_stays_on_its_edge():
    sdfg, state = value_on_an_edge("read_through_an_index_array", "A[I[0]]")
    use = state.add_tasklet("use", {}, {"o"}, "o = z * 2")
    state.add_edge(use, "o", state.add_write("B"), None, dace.Memlet("B[0]"))
    assert DemoteNonStructuralSymbols().apply_pass(sdfg, {}) is None
    sdfg.validate()
    assert result_of(sdfg) == 6.0


# Reproducer (never remove): the demotion declared the scalar of such a symbol twice
def test_a_symbol_the_nested_sdfg_assigns_anew_stays_a_symbol():
    inner = dace.SDFG("inner")
    inner.add_array("B", [1], dace.float64)
    inner.add_symbol("z", dace.float64)
    first = inner.add_state(is_start_block=True)
    store = first.add_tasklet("store", {}, {"o"}, "o = z")
    first.add_edge(store, "o", first.add_write("B"), None, dace.Memlet("B[0]"))
    second = inner.add_state_after(first, assignments={"z": "z + 1"})
    scale = second.add_tasklet("scale", {"x"}, {"o"}, "o = x * z")
    second.add_edge(second.add_read("B"), None, scale, "x", dace.Memlet("B[0]"))
    second.add_edge(scale, "o", second.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg, state = value_on_an_edge("assigned_anew_inside", "A[2]")
    nest = state.add_nested_sdfg(inner, {}, {"B": None}, {"z": "z"})
    state.add_edge(nest, "B", state.add_write("B"), None, dace.Memlet("B[0]"))
    DemoteNonStructuralSymbols().apply_pass(sdfg, {})
    sdfg.validate()
    assert result_of(sdfg) == 12.0


if __name__ == "__main__":
    test_a_counter_becomes_a_scalar_and_its_loop_maps()
    test_a_demoted_value_keeps_its_arithmetic_as_written()
    test_a_tasklet_reading_a_demoted_symbol_keeps_its_expression(
        "o = x - z + y", "(x - _in_z) + y", lambda s, x, y: x - s + y
    )
    test_a_tasklet_reading_a_demoted_symbol_keeps_its_expression(
        "o = z / hypot(z, x)", "_in_z / hypot(_in_z, x)", lambda s, x, y: s / np.hypot(s, x)
    )
    test_an_index_read_inside_a_branch_condition_stays_a_symbol()
    test_a_boolean_guard_stays_a_symbol()
    test_the_vectorizer_demotes_a_boolean_guard_reading_data()
    test_a_float_guard_becomes_a_scalar_read_before_the_guarded_write()
    test_a_sum_a_later_branch_reads_folds_into_its_compute_state()
    test_a_value_read_through_an_index_array_stays_on_its_edge()
    test_a_symbol_the_nested_sdfg_assigns_anew_stays_a_symbol()
