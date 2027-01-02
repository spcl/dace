# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests what the passes of the simplification pipeline declare to modify and to depend on. The pipeline skips passes and
analyses based on these declarations.
"""

import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes import analysis as ap
from dace.transformation.passes.array_elimination import ArrayElimination
from dace.transformation.passes.constant_propagation import ConstantPropagation
from dace.transformation.passes.simplification.continue_to_condition import ContinueToCondition
from dace.transformation.passes.simplify import SimplifyPass
from dace.transformation.testing import PassDeclarationError, check_pass_declarations

N = dace.symbol("N")


@dace.program
def _nested(a: dace.float64[N], b: dace.float64[N]):
    for i in range(1, N - 1):
        k = i - 1
        if a[i] > 0:
            b[i] = a[k] * 2
        else:
            b[i] = a[i + 1]


@dace.program
def calls(A: dace.float64[N], B: dace.float64[N]):
    _nested(A, B)
    A[:] = B + 1
    for _ in range(3):
        _nested(B, A)


@dace.program
def reductions(A: dace.float64[N, N]):
    tmp_max = np.max(A, axis=0)
    tmp_out = np.exp(A - tmp_max)
    return tmp_out / np.sum(tmp_out, axis=0)


@dace.program
def bit_operations(data: dace.uint8[N]):
    crc: dace.uint16 = 0xFFFF
    for i in range(N):
        b: dace.uint8 = data[i]
        cur_byte = 0xFF & b
        for _ in range(8):
            if (crc & 0x0001) ^ (cur_byte & 0x0001):
                crc = (crc >> 1) ^ 0x8408
            else:
                crc >>= 1
            cur_byte >>= 1
    crc = ~crc & 0xFFFF
    crc = (crc << 8) | ((crc >> 8) & 0xFF)
    return crc & 0xFFFF


@dace.program
def slices(A: dace.float64[N, N], B: dace.float64[N, N]):
    for i in range(N):
        A[i, i:] -= A[i, i]
        for j in range(i, N):
            if i == j:
                continue
            B[j, i] = A[i, j] / (N - 1)


@dace.program
def dead_code_in_loop(A: dace.float64[N], B: dace.float64[N]):
    for i in range(N):
        unused = A[i] * 2
        also_unused = unused + 1
        if also_unused > 5:
            unused2 = also_unused * A[0]
        B[i] = A[i]


@pytest.mark.parametrize("program", [calls, reductions, bit_operations, slices, dead_code_in_loop])
def test_simplify_declarations(program):
    sdfg = program.to_sdfg(simplify=False)
    assert check_pass_declarations(SimplifyPass(), sdfg)
    sdfg.validate()


class _RenameState(ppl.Pass):
    """Adds a state, but declares something else."""

    declared = ppl.Modifies.Memlets
    result = 1

    def modifies(self) -> ppl.Modifies:
        return self.declared

    def should_reapply(self, modified: ppl.Modifies) -> bool:
        return False

    def apply_pass(self, sdfg, _):
        sdfg.add_state_before(sdfg.start_block, is_start_block=True)
        return self.result


class _ReturnsNone(_RenameState):
    declared = ppl.Modifies.CFG
    result = None


@pytest.mark.parametrize("wrong", [_RenameState, _ReturnsNone])
def test_undeclared_modification(wrong):
    with pytest.raises(PassDeclarationError, match="also modified"):
        check_pass_declarations(ppl.Pipeline([wrong()]), calls.to_sdfg())


def test_reported_without_modification():
    class ReportsTooMuch(_RenameState):
        def apply_pass(self, sdfg, _):
            return 1

    with pytest.raises(PassDeclarationError, match="did not modify"):
        check_pass_declarations(ppl.FixedPointPipeline([ReportsTooMuch()]), calls.to_sdfg())


def test_constants_shadowed_in_region_converge():
    """A constant that is only used within a loop, but is redefined there, is not propagated."""
    sdfg = dace.SDFG("shadowed")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    loop = LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    init = sdfg.add_state("init", is_start_block=True)
    sdfg.add_edge(init, loop, dace.InterstateEdge(assignments={"c": "5"}))
    start, body = loop.add_state("start", is_start_block=True), loop.add_state("body")
    loop.add_edge(start, body, dace.InterstateEdge(assignments={"c": "A[i]"}))
    tasklet = body.add_tasklet("set", {}, {"o"}, "o = 1")
    body.add_edge(tasklet, "o", body.add_write("A"), None, dace.Memlet("A[c]"))

    assert ConstantPropagation().apply_pass(sdfg, {}) is None


def test_stale_analysis():
    class StaleAccessStates(ap.FindAccessStates):
        def should_reapply(self, modified: ppl.Modifies) -> bool:
            return False

    class AddAccess(_RenameState):
        declared = ppl.Modifies.Everything

        def apply_pass(self, sdfg, _):
            sdfg.add_state_before(sdfg.start_block, is_start_block=True).add_access("A")
            return 1

    class User(_RenameState):
        def depends_on(self):
            return [StaleAccessStates, AddAccess]

        def apply_pass(self, sdfg, _):
            return None

    with pytest.raises(PassDeclarationError, match="its result has changed"):
        check_pass_declarations(ppl.Pipeline([StaleAccessStates(), AddAccess(), User()]), calls.to_sdfg())


def test_partial_constant_propagation_is_reported():
    """A symbol that is only propagated to some of its uses remains, but the SDFG was modified."""
    sdfg = dace.SDFG("partial")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    first, second, last = sdfg.add_state("first"), sdfg.add_state("second"), sdfg.add_state("last")
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"c": "5"}))
    sdfg.add_edge(first, last, dace.InterstateEdge(condition="A[0] > 1", assignments={"c": "6"}))
    sdfg.add_edge(second, last, dace.InterstateEdge())
    for state in (second, last):
        tasklet = state.add_tasklet("set", {}, {"o"}, "o = 1")
        state.add_edge(tasklet, "o", state.add_write("A"), None, dace.Memlet("A[c]"))

    assert ConstantPropagation().apply_pass(sdfg, {}) == set()
    assert [str(e.data.subset) for e in second.edges()] == ["5"]
    assert ConstantPropagation().apply_pass(sdfg, {}) is None


def test_continue_to_condition_reports():
    @dace.program
    def with_continue(A: dace.float64[N]):
        for i in range(N):
            if A[i] > 5:
                continue
            A[i] = 1

    sdfg = with_continue.to_sdfg(simplify=False)
    sdfg.simplify(skip=["ContinueToCondition"])
    assert ContinueToCondition().apply_pass(sdfg, {}) == 1
    assert ContinueToCondition().apply_pass(sdfg, {}) is None


def test_new_views_are_reported():
    """Array elimination may change an array to a view, without removing a node."""
    sdfg = dace.SDFG("new_view")
    sdfg.add_array("A", [20, 20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_transient("tmp", [20], dace.float64)
    state = sdfg.add_state()
    reduction = state.add_reduce("lambda a, b: a + b", [0], 0)
    tmp = state.add_access("tmp")
    state.add_nedge(state.add_read("A"), reduction, dace.Memlet("A[0:20, 0:20]"))
    state.add_nedge(reduction, tmp, dace.Memlet("tmp[0:20]"))
    state.add_nedge(tmp, state.add_write("B"), dace.Memlet("tmp[0:20]"))

    results = ppl.Pipeline([ArrayElimination()]).apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["tmp"], dace.data.View)
    assert results["ArrayElimination"] == {"tmp"}

    # As the change was reported, the pipeline continues, and removes the view
    ppl.FixedPointPipeline([ArrayElimination()]).apply_pass(sdfg, {})
    assert "tmp" not in sdfg.arrays


if __name__ == "__main__":
    for prog in (calls, reductions, bit_operations, slices, dead_code_in_loop):
        test_simplify_declarations(prog)
    test_undeclared_modification(_RenameState)
    test_undeclared_modification(_ReturnsNone)
    test_reported_without_modification()
    test_constants_shadowed_in_region_converge()
    test_stale_analysis()
    test_partial_constant_propagation_is_reported()
    test_continue_to_condition_reports()
    test_new_views_are_reported()
