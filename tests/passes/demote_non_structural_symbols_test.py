# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the demotion of symbols that hold data to scalars."""

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.demote_non_structural_symbols import DemoteNonStructuralSymbols


def demote(sdfg: dace.SDFG) -> int | None:
    sdfg.validate()
    demoted = DemoteNonStructuralSymbols().apply_pass(sdfg, {})
    sdfg.validate()
    return demoted


def interstate_assignments(sdfg: dace.SDFG) -> dict[str, str]:
    return {k: v for edge in sdfg.all_interstate_edges() for k, v in edge.data.assignments.items()}


def store(state: dace.SDFGState, code: str, memlet: str) -> None:
    """Writes ``code``, an expression of symbols, to ``memlet``."""
    tasklet = state.add_tasklet("store", {}, {"o"}, f"o = {code}")
    state.add_edge(tasklet, "o", state.add_write(dace.Memlet(memlet).data), None, dace.Memlet(memlet))


def test_float_computed_on_an_edge_becomes_dataflow():
    sdfg = dace.SDFG("demote_float")
    sdfg.add_symbol("z", dace.float64)
    sdfg.add_array("S", [2], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    start = sdfg.add_state(is_start_block=True)
    use = sdfg.add_state_after(start, assignments={"z": "0.3 + (1.0 - 0.3) * ((S[0] - 0.8) / 0.2) ** 2 - S[1]"})
    store(use, "3.0 - z + 1e-3", "R[0]")

    assert demote(sdfg) == 1
    assert "z" in sdfg.arrays and "z" not in sdfg.symbols
    assert not interstate_assignments(sdfg)

    S, R = np.array([0.9137, 0.1]), np.zeros(1)
    sdfg(S=S, R=R)
    # Exact: the expression keeps the order it was written in
    assert R[0] == 3.0 - (0.3 + (1.0 - 0.3) * ((S[0] - 0.8) / 0.2) ** 2 - S[1]) + 1e-3


def test_index_and_its_computation_stay_on_the_edge():
    """``j`` indexes ``A``. ``k`` is only read to compute ``j``, so it becomes a scalar the edge reads."""
    sdfg = dace.SDFG("demote_index")
    for name in ("k", "j"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("I", [1], dace.int64)
    sdfg.add_array("A", [5], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    start = sdfg.add_state(is_start_block=True)
    middle = sdfg.add_state_after(start, assignments={"k": "I[0]"})
    use = sdfg.add_state_after(middle, assignments={"j": "k + 1"})
    use.add_nedge(use.add_read("A"), use.add_write("R"), dace.Memlet("A[j] -> [0]"))

    assert demote(sdfg) == 1
    assert "j" in sdfg.symbols and "k" in sdfg.arrays
    assert interstate_assignments(sdfg) == {"j": "k + 1"}

    A, R = np.random.default_rng(0).random(5), np.zeros(1)
    sdfg(I=np.array([2], dtype=np.int64), A=A, R=R)
    assert R[0] == A[3]


def test_boolean_condition_stays_and_float_guard_does_not():
    """``g`` reads a boolean array the frontend may declare as an integer symbol."""
    sdfg = dace.SDFG("demote_guards")
    sdfg.add_symbol("g", dace.int32)
    sdfg.add_symbol("h", dace.bool)
    sdfg.add_symbol("w", dace.float64)
    sdfg.add_array("B", [1], dace.bool)
    sdfg.add_array("A", [1], dace.float64)
    start = sdfg.add_state(is_start_block=True)
    block = ConditionalBlock("guarded")
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    store(branch.add_state(is_start_block=True), "1.0", "A[0]")
    block.add_branch(CodeBlock("g and h and w < 2.0"), branch)
    sdfg.add_node(block)
    sdfg.add_edge(start, block, dace.InterstateEdge(assignments={"g": "B[0]", "h": "A[0] > 0.5", "w": "A[0]"}))

    assert demote(sdfg) == 1
    assert "g" in sdfg.symbols and "h" in sdfg.symbols and "w" in sdfg.arrays

    for guard, value in ((True, 0.9), (False, 0.9), (True, 0.2), (True, 3.0)):
        A = np.array([value])
        sdfg(B=np.array([guard]), A=A)
        assert A[0] == (1.0 if guard and 0.5 < value < 2.0 else value)


def test_loop_carried_counter_becomes_a_scalar():
    """``n`` bounds the loop and stays, ``k`` only counts."""
    sdfg = dace.SDFG("demote_counter")
    for name in ("N", "n", "k"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("C", [1], dace.int64)
    start = sdfg.add_state(is_start_block=True)
    loop = LoopRegion("loop", "i < n", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"n": "N", "k": "0"}))
    block = ConditionalBlock("above")
    loop.add_node(block, is_start_block=True)
    branch = ControlFlowRegion("count", sdfg=sdfg)
    branch.add_state_after(branch.add_state(is_start_block=True), assignments={"k": "k + 1"})
    block.add_branch(CodeBlock("A[i] > 0.5"), branch)
    store(sdfg.add_state_after(loop), "k", "C[0]")

    assert demote(sdfg) == 1
    assert "n" in sdfg.symbols and "k" in sdfg.arrays

    A, C = np.random.default_rng(1).random(32), np.zeros(1, dtype=np.int64)
    sdfg(A=A, C=C, N=32)
    assert C[0] == np.count_nonzero(A > 0.5)


def test_nested_sdfg_receives_data_through_connectors():
    """The nested SDFG reads ``z`` and ``z + p`` as data, indexes with ``j``, and reassigns ``m``."""
    inner = dace.SDFG("inner")
    for name in ("a", "b", "m", "own"):
        inner.add_symbol(name, dace.float64)
    for name in ("j", "p"):
        inner.add_symbol(name, dace.int64)
    inner.add_array("A", [4], dace.float64)
    inner.add_array("r", [3], dace.float64)
    first = inner.add_state(is_start_block=True)
    last = inner.add_state_after(first, assignments={"m": "m * 2.0", "own": "a - 1.0"})
    tasklet = last.add_tasklet("combine", {"x"}, {"o"}, "o = x * a + b * m + own")
    last.add_edge(last.add_read("A"), None, tasklet, "x", dace.Memlet("A[j]"))
    last.add_edge(tasklet, "o", last.add_write("r"), None, dace.Memlet("r[p]"))

    sdfg = dace.SDFG("demote_nested")
    for name, dtype in (("z", dace.float64), ("j", dace.int64), ("m", dace.float64)):
        sdfg.add_symbol(name, dtype)
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("R", [3], dace.float64)
    start = sdfg.add_state(is_start_block=True)
    state = sdfg.add_state_after(start, assignments={"z": "A[0] * 3.0", "j": "2", "m": "A[1]"})
    entry, exit = state.add_map("rows", {"p": "0:3"})
    node = state.add_nested_sdfg(inner, {"A"}, {"r"}, {"a": "z", "b": "z + p", "j": "j", "m": "m", "p": "p"})
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="A", memlet=dace.Memlet("A[0:4]"))
    state.add_memlet_path(node, exit, state.add_write("R"), src_conn="r", memlet=dace.Memlet("R[0:3]"))

    assert demote(sdfg) == 2
    assert "z" in sdfg.arrays and "own" in inner.arrays
    assert node.symbol_mapping.keys() == {"j", "m", "p"}
    assert node.in_connectors.keys() == {"A", "a", "b"}

    A, R = np.random.default_rng(2).random(4), np.zeros(3)
    sdfg(A=A, R=R)
    z = A[0] * 3.0
    assert np.allclose(R, A[2] * z + (z + np.arange(3)) * 2.0 * A[1] + z - 1.0, rtol=1e-14, atol=0)


@pytest.mark.parametrize("language", [dace.Language.Python, dace.Language.CPP])
def test_tasklet_in_a_map_reads_the_scalar(language):
    """``p`` is assigned on the edge too, but the map defines the ``p`` its tasklet reads."""
    sdfg = dace.SDFG(f"demote_in_map_{language.name}")
    sdfg.add_symbol("z", dace.float64)
    sdfg.add_symbol("p", dace.int64)
    sdfg.add_array("A", [4], dace.float64)
    start = sdfg.add_state(is_start_block=True)
    state = sdfg.add_state_after(start, assignments={"z": "A[1]", "p": "7"})
    code = "o = z * p" if language is dace.Language.Python else "o = z * p;"
    state.add_mapped_tasklet(
        "scale", {"p": "0:4"}, {}, code, {"o": dace.Memlet("A[p]")}, external_edges=True, language=language
    )

    assert demote(sdfg) == 1
    assert "z" in sdfg.arrays and "p" in sdfg.symbols

    A = np.array([1.0, 2.5, 3.0, 4.0])
    sdfg(A=A)
    assert np.array_equal(A, 2.5 * np.arange(4))


def test_assignment_runs_only_on_its_own_path():
    """Two edges into one state assign different values."""
    sdfg = dace.SDFG("demote_join")
    sdfg.add_symbol("z", dace.float64)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    start = sdfg.add_state(is_start_block=True)
    other = sdfg.add_state()
    join = sdfg.add_state()
    sdfg.add_edge(start, join, dace.InterstateEdge("A[0] > 0", assignments={"z": "A[0]"}))
    sdfg.add_edge(start, other, dace.InterstateEdge("not (A[0] > 0)"))
    sdfg.add_edge(other, join, dace.InterstateEdge(assignments={"z": "-2.0 * A[0]"}))
    store(join, "z", "R[0]")

    assert demote(sdfg) == 1
    for value, expected in ((3.0, 3.0), (-3.0, 6.0)):
        R = np.zeros(1)
        sdfg(A=np.array([value]), R=R)
        assert R[0] == expected


def test_value_no_memlet_can_express_stays_a_symbol():
    sdfg = dace.SDFG("demote_indirect")
    sdfg.add_symbol("z", dace.float64)
    sdfg.add_symbol("w", dace.float64)
    sdfg.add_array("I", [1], dace.int64)
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("R", [1], dace.float64)
    start = sdfg.add_state(is_start_block=True)
    use = sdfg.add_state_after(start, assignments={"z": "A[I[0]]", "w": "A[0]"})
    store(use, "z + w", "R[0]")

    assert demote(sdfg) == 1
    assert "z" in sdfg.symbols and "w" in sdfg.arrays

    A, R = np.random.default_rng(3).random(4), np.zeros(1)
    sdfg(I=np.array([2], dtype=np.int64), A=A, R=R)
    assert R[0] == A[2] + A[0]


if __name__ == "__main__":
    test_float_computed_on_an_edge_becomes_dataflow()
    test_index_and_its_computation_stay_on_the_edge()
    test_boolean_condition_stays_and_float_guard_does_not()
    test_loop_carried_counter_becomes_a_scalar()
    test_nested_sdfg_receives_data_through_connectors()
    test_tasklet_in_a_map_reads_the_scalar(dace.Language.Python)
    test_tasklet_in_a_map_reads_the_scalar(dace.Language.CPP)
    test_assignment_runs_only_on_its_own_path()
    test_value_no_memlet_can_express_stays_a_symbol()
