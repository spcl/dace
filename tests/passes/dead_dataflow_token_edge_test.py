# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Token edges in dead dataflow elimination: a dead token leaves connectors alone, and an order keeps no dead code."""

import numpy as np

import dace
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination


# Reproducer (never remove): graupel_substep_sedimentation raised KeyError: None pruning the token edge's connector
def test_a_dead_token_after_a_nested_sdfg_leaves_its_connectors_alone():
    inner = dace.SDFG("token_edge_inner")
    inner.add_array("out", [4], dace.float64)
    inner_state = inner.add_state()
    inner_state.add_mapped_tasklet(
        "fill", {"i": "0:4"}, {}, "o = 1.0", {"o": dace.Memlet("out[i]")}, external_edges=True
    )

    sdfg = dace.SDFG("token_edge")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state()
    nested = state.add_nested_sdfg(inner, {}, {"out": None})
    state.add_edge(nested, "out", state.add_write("A"), None, dace.Memlet("A[0:4]"))
    dead = state.add_tasklet("dead", {}, {"o"}, "o = 2.0")
    state.add_edge(dead, "o", state.add_write("t"), None, dace.Memlet("t[0]"))
    state.add_dependency(nested, dead)

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert dead not in state.nodes()
    assert list(nested.out_connectors) == ["out"]
    sdfg.validate()


# Reproducer (never remove): CloudSC's dead ``zrat = max(zsinksum, zmax)`` stayed, ordered before the ``zsinksum`` reset
# by a token, as ``__out: dace.float64`` beside a widened operand, and the GPU vectorizer refused the whole SDFG
def test_a_dead_reader_ordered_before_a_live_writer_goes_with_its_order():
    sdfg = dace.SDFG("token_edge_dead_reader")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_scalar("zrat", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:8"})
    dead = state.add_tasklet("dead_max", {"__in_a", "__in_b"}, {"__out"}, "__out = max(__in_a, __in_b)")
    reset = state.add_tasklet("reset", {}, {"__out"}, "__out = 0.0")
    state.add_memlet_path(state.add_read("A"), entry, dead, dst_conn="__in_a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(state.add_read("B"), entry, dead, dst_conn="__in_b", memlet=dace.Memlet("B[i]"))
    state.add_edge(dead, "__out", state.add_access("zrat"), None, dace.Memlet("zrat[0]"))
    # The reset hangs off the map entry by the token alone, as in CloudSC
    exit_.add_in_connector("IN_A")
    exit_.add_out_connector("OUT_A")
    state.add_edge(reset, "__out", exit_, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(exit_, "OUT_A", state.add_write("A"), None, dace.Memlet("A[0:8]"))
    # Wired by hand: ``add_dependency`` reads the scopes, which the reset joins through this very token
    sdfg.add_datadesc("__dep_0", dace.data.Token())
    token = state.add_access("__dep_0")
    state.add_edge(dead, None, token, None, dace.Memlet("__dep_0[0]"))
    state.add_edge(token, None, reset, None, dace.Memlet("__dep_0[0]"))
    sdfg.validate()

    Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    assert dead not in state.nodes()
    assert [n.data for n in state.data_nodes() if n.data.startswith("__dep_")] == []
    assert reset in state.nodes()
    sdfg.validate()
    a = np.arange(8, dtype=np.float64)
    sdfg(A=a, B=np.ones(8))
    assert np.array_equal(a, np.zeros(8))


if __name__ == "__main__":
    test_a_dead_token_after_a_nested_sdfg_leaves_its_connectors_alone()
    test_a_dead_reader_ordered_before_a_live_writer_goes_with_its_order()
