# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""RedundantSecondArray removing the copy a nested SDFG reads restates the connector as the source container."""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow import RedundantSecondArray


def element_copy_into_nested() -> tuple[dace.SDFG, nodes.AccessNode, nodes.AccessNode]:
    inner = dace.SDFG("scale_by_alpha")
    inner.add_scalar("alpha", dace.float64)
    inner.add_array("x", [10], dace.float64)
    inner.add_array("y", [10], dace.float64)
    inner.add_symbol("i", dace.int64)
    body = inner.add_state()
    tasklet = body.add_tasklet("scale", {"s": None, "v": None}, {"o": None}, "o = s * v")
    body.add_edge(body.add_read("alpha"), None, tasklet, "s", dace.Memlet("alpha[0]"))
    body.add_edge(body.add_read("x"), None, tasklet, "v", dace.Memlet("x[i]"))
    body.add_edge(tasklet, "o", body.add_write("y"), None, dace.Memlet("y[i]"))

    sdfg = dace.SDFG("element_copy_into_nested")
    sdfg.add_array("c", [10], dace.float64)
    sdfg.add_array("x", [10], dace.float64)
    sdfg.add_array("y", [10], dace.float64)
    # The GPU offload turns the copied scalar into a length-1 array, which the elimination then matches
    sdfg.add_array("alpha", [1], dace.float64, transient=True)
    state = sdfg.add_state()
    c, alpha = state.add_read("c"), state.add_access("alpha")
    state.add_nedge(c, alpha, dace.Memlet("c[3] -> [0]"))
    entry, exit_ = state.add_map("over_i", {"i": "0:10"})
    nested = state.add_nested_sdfg(inner, {"alpha": None, "x": None}, {"y": None}, {"i": "i"})
    state.add_memlet_path(alpha, entry, nested, dst_conn="alpha", memlet=dace.Memlet("alpha[0]"))
    state.add_memlet_path(state.add_read("x"), entry, nested, dst_conn="x", memlet=dace.Memlet("x[i]"))
    state.add_memlet_path(nested, exit_, state.add_write("y"), src_conn="y", memlet=dace.Memlet("y[i]"))
    return sdfg, c, alpha


def test_removing_an_element_copy_restates_the_nested_scalar_connector():
    # Reproducer (E1 GPU canon: contour_integral ``z``, tsvc_2_s353 ``alpha``, bdf_newton_krylov ``c0``): the
    # connector stayed a Scalar while its edge moved onto the whole source array, failing validation
    sdfg, c, alpha = element_copy_into_nested()
    sdfg.validate()
    state = sdfg.start_state
    xform = RedundantSecondArray()
    match = {RedundantSecondArray.in_array: state.node_id(c), RedundantSecondArray.out_array: state.node_id(alpha)}
    xform.setup_match(sdfg, sdfg.cfg_id, state.block_id, match, 0)
    assert xform.can_be_applied(state, 0, sdfg)
    xform.apply(state, sdfg)
    assert "alpha" not in sdfg.arrays
    sdfg.validate()
    rng = np.random.default_rng(0)
    cv, x = rng.random(10), rng.random(10)
    y = np.zeros(10)
    sdfg(c=cv, x=x, y=y)
    assert np.allclose(y, cv[3] * x)


if __name__ == "__main__":
    test_removing_an_element_copy_restates_the_nested_scalar_connector()
