# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A dead token written by a nested SDFG goes without a connector to prune."""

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


if __name__ == "__main__":
    test_a_dead_token_after_a_nested_sdfg_leaves_its_connectors_alone()
