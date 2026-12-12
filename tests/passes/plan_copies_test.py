# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the copy-plan and comm-token passes."""

import dace
from dace import Memlet
from dace.libraries.comm.nodes import Alltoall, Bcast
from dace.libraries.standard.nodes import CopyLibraryNode
from dace.sdfg.analysis.comm_ordering import has_path
from dace.sdfg.analysis.copy_planner import plan_copy
from dace.transformation.passes.plan_copies import PlanCopies, copy_pattern
from dace.transformation.passes.tokenize_comm_order import TokenizeCommOrder


def global_to_shared_sdfg() -> tuple[dace.SDFG, dace.SDFGState, CopyLibraryNode]:
    sdfg = dace.SDFG("copy_plan")
    state = sdfg.add_state("s")
    sdfg.add_array("A", (90, 4096), dace.float64)
    sdfg.add_array("S", (90, 4096), dace.float64, storage=dace.StorageType.GPU_Shared, transient=True)
    source = state.add_read("A")
    sink = state.add_write("S")
    copy = CopyLibraryNode("copy_A_to_S")
    state.add_node(copy)
    state.add_edge(source, None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, Memlet(data="A", subset="0:90, 0:4096"))
    state.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, sink, None, Memlet(data="S", subset="0:90, 0:4096"))
    return sdfg, state, copy


def test_global_to_shared_copy_gets_a_line_plan():
    sdfg, state, copy = global_to_shared_sdfg()
    plans = PlanCopies().apply_pass(sdfg, {})
    plan = plans["copy_A_to_S"]
    assert not isinstance(plan, str)
    assert plan.axis == 1
    assert plan.vector_elements == 2
    assert plan.kind == "line"
    assert not plan.staged
    assert plan == plan_copy(copy_pattern(sdfg, state, copy))


def test_symbolic_subset_is_reported_not_guessed():
    sdfg = dace.SDFG("copy_symbolic")
    state = sdfg.add_state("s")
    n = dace.symbol("n")
    sdfg.add_symbol("n", dace.int32)
    sdfg.add_array("A", (n, 4096), dace.float64)
    sdfg.add_array("S", (n, 4096), dace.float64, storage=dace.StorageType.GPU_Shared, transient=True)
    copy = CopyLibraryNode("copy")
    state.add_node(copy)
    state.add_edge(
        state.add_read("A"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, Memlet(data="A", subset="0:n, 0:4096")
    )
    state.add_edge(
        copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("S"), None, Memlet(data="S", subset="0:n, 0:4096")
    )
    plans = PlanCopies().apply_pass(sdfg, {})
    assert isinstance(plans["copy"], str)


def comm_sdfg(*, ordered: bool) -> tuple[dace.SDFG, dace.SDFGState, Alltoall, Bcast]:
    sdfg = dace.SDFG("comm_tokens")
    state = sdfg.add_state("s")
    first = Alltoall("first")
    second = Bcast("second")
    state.add_node(first)
    state.add_node(second)
    if ordered:
        state.add_edge(first, None, second, None, Memlet())
    return sdfg, state, first, second


def test_token_pass_links_unordered_communications():
    sdfg, state, first, second = comm_sdfg(ordered=False)
    added = TokenizeCommOrder().apply_pass(sdfg, {})
    assert added == {"s": 1}
    assert has_path(state, first, second)
    assert "_token_in" in second.in_connectors
    assert "_token_out" in first.out_connectors
    assert any(name.startswith("__dace_comm_token_") for name in sdfg.arrays)
    # The pass is idempotent on the ordered graph: no new links.
    assert TokenizeCommOrder().apply_pass(sdfg, {}) == {}


def test_token_pass_leaves_an_ordered_state_alone():
    sdfg, state, first, second = comm_sdfg(ordered=True)
    assert TokenizeCommOrder().apply_pass(sdfg, {}) == {}
    assert has_path(state, first, second)
