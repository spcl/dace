# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
from copy import deepcopy

import numpy as np
from util import fusion

import dace
from dace.sdfg.graph import SubgraphView
from dace.transformation.dataflow import MapFission
from dace.transformation.subgraph import SubgraphFusion


def test_inputs_outputs():
    """
    Test subgraphs where the computation modules that are in the middle
    connect to the outside.
    """

    sdfg = dace.SDFG("inputs_outputs_fission")
    sdfg.add_array("in1", [2], dace.float64)
    sdfg.add_array("in2", [2], dace.float64)
    sdfg.add_scalar("tmp", dace.float64, transient=True)
    sdfg.add_array("out1", [2], dace.float64)
    sdfg.add_array("out2", [2], dace.float64)
    state = sdfg.add_state()
    in1 = state.add_read("in1")
    in2 = state.add_read("in2")
    out1 = state.add_write("out1")
    out2 = state.add_write("out2")
    me, mx = state.add_map("outer", dict(i="0:2"))
    t1 = state.add_tasklet("t1", {"i1"}, {"o1", "o2"}, "o1 = i1 * 2; o2 = i1 * 5")
    t2 = state.add_tasklet("t2", {"i1", "i2"}, {"o1"}, "o1 = i1 * i2")
    state.add_memlet_path(in1, me, t1, dst_conn="i1", memlet=dace.Memlet.simple("in1", "i"))
    state.add_memlet_path(in2, me, t2, dst_conn="i2", memlet=dace.Memlet.simple("in2", "i"))
    state.add_edge(t1, "o1", t2, "i1", dace.Memlet.simple("tmp", "0"))
    state.add_memlet_path(t2, mx, out1, src_conn="o1", memlet=dace.Memlet.simple("out1", "i"))
    state.add_memlet_path(t1, mx, out2, src_conn="o2", memlet=dace.Memlet.simple("out2", "i"))
    sdfg.apply_transformations(MapFission)
    dace.sdfg.propagation.propagate_memlets_sdfg(sdfg)
    # Test
    A, B, C, D = tuple(np.random.rand(2) for _ in range(4))
    expected_C = (A * 2) * B
    expected_D = A * 5
    csdfg = sdfg.compile()
    C_cpy = deepcopy(C)
    D_cpy = deepcopy(D)
    csdfg(in1=A, in2=B, out1=C_cpy, out2=D_cpy)
    del csdfg
    assert np.allclose(C_cpy, expected_C)
    assert np.allclose(D_cpy, expected_D)

    subgraph = SubgraphView(sdfg.nodes()[0], sdfg.nodes()[0].nodes())
    sf = SubgraphFusion()
    sf.setup_match(subgraph)
    assert sf.can_be_applied(sdfg, subgraph)
    fusion(sdfg, sdfg.nodes()[0], None)

    C_cpy = deepcopy(C)
    D_cpy = deepcopy(D)
    csdfg = sdfg.compile()
    csdfg(in1=A, in2=B, out1=C_cpy, out2=D_cpy)
    del csdfg
    assert np.allclose(C_cpy, expected_C)
    assert np.allclose(D_cpy, expected_D)


if __name__ == "__main__":
    test_inputs_outputs()
