# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Mixed-type TileBinop operands must promote to their common type rather than truncating to the first operand."""

import numpy as np

import dace
from dace.libraries.tileops.nodes.tile_binop import TileBinop
from dace.libraries.tileops.operands import Operand, connected_edges, operands_share_output_type, shared_ctype


def _mixed_int64_times_double_sdfg() -> tuple[dace.SDFG, dace.SDFGState, TileBinop]:
    sdfg = dace.SDFG("mixed_int64_double_binop")
    sdfg.add_array("idx", [4], dace.int64)
    sdfg.add_scalar("step", dace.float64)
    sdfg.add_array("out", [4], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    node = TileBinop(
        name="scale_idx",
        widths=(4,),
        op="*",
        kind_a="Tile",
        kind_b="Scalar",
        has_mask=False,
    )
    node.implementation = "pure"
    state.add_node(node)
    state.add_edge(state.add_read("idx"), None, node, "_a", dace.Memlet("idx[0:4]"))
    state.add_edge(state.add_read("step"), None, node, "_b", dace.Memlet("step[0]"))
    state.add_edge(node, "_c", state.add_write("out"), None, dace.Memlet("out[0:4]"))
    return sdfg, state, node


def test_mixed_int64_tile_times_float64_scalar_does_not_truncate():
    """Reproducer for mandelbrot linspace: ``int64[W] * float64 -> float64[W]`` must cast to double, not int64."""
    sdfg, state, node = _mixed_int64_times_double_sdfg()
    operands = node.operands()
    assert shared_ctype(operands, connected_edges(state, node), sdfg, dace.float64.ctype) == "double"
    assert not operands_share_output_type(node, state, sdfg, operands, "_c")

    tasklet = node.pure_tasklet(state, sdfg)
    code = tasklet.code.as_string
    assert "(int64_t)(_b)" not in code
    assert "(double)(_b)" in code

    idx = np.array([0, 1, 2, 3], dtype=np.int64)
    out = np.zeros(4, dtype=np.float64)
    sdfg(idx=idx, step=0.25, out=out)
    np.testing.assert_allclose(out, idx * 0.25)


def test_operands_share_output_type_checks_all_operands():
    """``double[W] * int64 -> double[W]`` does not share the output type even though the first operand is double."""
    sdfg = dace.SDFG("mixed_double_int64_binop")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("b", [4], dace.int64)
    sdfg.add_array("out", [4], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    node = TileBinop(name="mul", widths=(4,), op="*", kind_a="Tile", kind_b="Tile", has_mask=False)
    node.implementation = "pure"
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_a", dace.Memlet("a[0:4]"))
    state.add_edge(state.add_read("b"), None, node, "_b", dace.Memlet("b[0:4]"))
    state.add_edge(node, "_c", state.add_write("out"), None, dace.Memlet("out[0:4]"))

    assert not operands_share_output_type(node, state, sdfg, node.operands(), "_c")
    assert not node.can_lower_to_isa(state, sdfg)
