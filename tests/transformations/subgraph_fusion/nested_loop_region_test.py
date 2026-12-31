# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

import dace
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import LoopRegion
from dace.transformation.subgraph import SubgraphFusion

M = dace.symbol("M")
N = dace.symbol("N")


def column_sdfg(name: str, inputs: list[str], outputs: list[str]) -> dace.SDFG:
    """An SDFG that works on column ``i`` of ``[M, N]`` arrays."""
    sdfg = dace.SDFG(name)
    for arr in inputs + outputs:
        sdfg.add_array(arr, [M, N], dace.float64)
    sdfg.add_symbol("i", dace.int64)
    return sdfg


def build() -> tuple[dace.SDFG, dace.SDFGState, dace.SDFG]:
    """Two maps over columns: the second calls a nested SDFG whose loop region calls another nested SDFG."""
    # Innermost: bb[k, i] = tt[k, i] + 1
    body = column_sdfg("body", ["tt"], ["bb"])
    body.add_symbol("k", dace.int64)
    bstate = body.add_state("body")
    tasklet = bstate.add_tasklet("increment", {"x"}, {"y"}, "y = x + 1")
    bstate.add_edge(bstate.add_read("tt"), None, tasklet, "x", dace.Memlet("tt[k, i]"))
    bstate.add_edge(tasklet, "y", bstate.add_write("bb"), None, dace.Memlet("bb[k, i]"))

    # Middle: a loop region over k that calls the innermost SDFG
    middle = column_sdfg("loop_over_column", ["t"], ["b"])
    loop = LoopRegion("column_loop", "k < M", "k", "k = 0", "k = k + 1")
    middle.add_node(loop, is_start_block=True)
    lstate = loop.add_state("call", is_start_block=True)
    nbody = lstate.add_nested_sdfg(body, {"tt"}, {"bb"}, symbol_mapping={"k": "k", "i": "i", "M": "M", "N": "N"})
    lstate.add_edge(lstate.add_read("t"), None, nbody, "tt", dace.Memlet("t[0:M, i]"))
    lstate.add_edge(nbody, "bb", lstate.add_write("b"), None, dace.Memlet("b[0:M, i]"))

    # Producer: c[j, i] = 2 * a[j, i]
    producer = column_sdfg("double_column", ["a"], ["c"])
    pstate = producer.add_state("double")
    pstate.add_mapped_tasklet(
        "double",
        dict(j="0:M"),
        dict(x=dace.Memlet("a[j, i]")),
        "y = 2 * x",
        dict(y=dace.Memlet("c[j, i]")),
        external_edges=True,
    )

    sdfg = dace.SDFG("fuse_into_loop_region")
    sdfg.add_array("A", [M, N], dace.float64)
    sdfg.add_array("B", [M, N], dace.float64)
    sdfg.add_transient("tmp", [M, N], dace.float64)
    state = sdfg.add_state("main")
    a_node, tmp_node, b_node = state.add_read("A"), state.add_access("tmp"), state.add_write("B")

    entry1, exit1 = state.add_map("produce", dict(i="0:N"))
    nprod = state.add_nested_sdfg(producer, {"a"}, {"c"}, symbol_mapping={"i": "i", "M": "M", "N": "N"})
    state.add_memlet_path(a_node, entry1, nprod, dst_conn="a", memlet=dace.Memlet("A[0:M, i]"))
    state.add_memlet_path(nprod, exit1, tmp_node, src_conn="c", memlet=dace.Memlet("tmp[0:M, i]"))

    entry2, exit2 = state.add_map("consume", dict(i="0:N"))
    nmid = state.add_nested_sdfg(middle, {"t"}, {"b"}, symbol_mapping={"i": "i", "M": "M", "N": "N"})
    state.add_memlet_path(tmp_node, entry2, nmid, dst_conn="t", memlet=dace.Memlet("tmp[0:M, i]"))
    state.add_memlet_path(nmid, exit2, b_node, src_conn="b", memlet=dace.Memlet("B[0:M, i]"))
    return sdfg, state, body


def test_fusion_into_nested_loop_region():
    """The compressed intermediate is restated in the nested SDFG called from inside a loop region."""
    sdfg, state, innermost = build()
    sdfg.validate()

    subgraph = SubgraphView(state, state.nodes())
    fusion = SubgraphFusion()
    fusion.setup_match(subgraph)
    assert fusion.can_be_applied(sdfg, subgraph)
    fusion.apply(sdfg)
    sdfg.validate()

    # The intermediate is compressed to one column, and so is the connector inside the loop region
    assert sdfg.arrays["tmp"].shape == (M, 1)
    assert innermost.arrays["tt"].shape == sdfg.arrays["tmp"].shape
    assert innermost.arrays["tt"].strides == sdfg.arrays["tmp"].strides

    A = np.random.rand(7, 5)
    B = np.zeros_like(A)
    sdfg(A=A, B=B, M=7, N=5)
    assert np.allclose(B, 2 * A + 1)


# Reproducer (never remove): SubgraphFusion renamed one side of a nested SDFG's in/out connector (blasst, dace_gpu_autoopt)
def test_in_out_connector_keeps_its_container():
    """An intermediate that a nested SDFG updates in place is not replaced by a fused-map transient."""
    update = dace.SDFG("update")
    update.add_array("A", [N], dace.float64)
    update.add_symbol("i", dace.int64)
    ustate = update.add_state("increment")
    tasklet = ustate.add_tasklet("increment", {"x"}, {"y"}, "y = x + 1")
    ustate.add_edge(ustate.add_read("A"), None, tasklet, "x", dace.Memlet("A[i]"))
    ustate.add_edge(tasklet, "y", ustate.add_write("A"), None, dace.Memlet("A[i]"))

    sdfg = dace.SDFG("fuse_in_place_update")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state("main")
    mid = state.add_access("A")

    entry, exit = state.add_map("produce", dict(i="0:N"))
    node = state.add_nested_sdfg(update, {"A"}, {"A"}, symbol_mapping={"i": "i", "N": "N"})
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="A", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(node, exit, mid, src_conn="A", memlet=dace.Memlet("A[i]"))
    state.add_mapped_tasklet(
        "consume",
        dict(i="0:N"),
        dict(x=dace.Memlet("A[i]")),
        "y = 2 * x",
        dict(y=dace.Memlet("B[i]")),
        external_edges=True,
        input_nodes={"A": mid},
    )
    sdfg.validate()

    subgraph = SubgraphView(state, state.nodes())
    fusion = SubgraphFusion()
    fusion.setup_match(subgraph)
    assert fusion.can_be_applied(sdfg, subgraph)
    fusion.apply(sdfg)
    sdfg.validate()
    assert sum(isinstance(n, nodes.MapEntry) for n in state.nodes()) == 1

    A = np.random.rand(7)
    expected = A + 1
    B = np.zeros_like(A)
    sdfg(A=A, B=B, N=7)
    assert np.allclose(A, expected)
    assert np.allclose(B, 2 * expected)


if __name__ == "__main__":
    test_fusion_into_nested_loop_region()
    test_in_out_connector_keeps_its_container()
