# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""No map or C++ loop of a pure ONNX expansion has the name of a symbol in the strides or extents of its operands.

A map around the node may define the symbol, and the expansion would then read its own index there.
"""

import pytest

pytest.importorskip("onnx", reason="ONNX not installed. Please install with: pip install dace[ml]")

import dace
import dace.libraries.onnx as donnx
from tests.library.expansion_own_names_test import binders

F32, INT = dace.float32, dace.int64
IMAGE = (2, 3, 6, 6, F32)
#: The node, the names of its maps or loops, and the shape of each operand with its element type. ``P`` is the symbol
CASES = {
    "concat": (
        lambda: donnx.ONNXConcat("n", axis=0),
        ["i0", "i1"],
        {"inputs__0": (2, 3, F32), "inputs__1": (4, 3, F32)},
        {"concat_result": (6, 3, F32)},
    ),
    "gather": (
        lambda: donnx.ONNXGather("n", axis=0),
        ["i0", "i1"],
        {"data": (5, 3, F32), "indices": (4, INT)},
        {"output": (4, 3, F32)},
    ),
    "cast": (
        lambda: donnx.ONNXCast("n", to=11),
        ["i0", "i1"],
        {"input": (2, 3, F32)},
        {"output": (2, 3, dace.float64)},
    ),
    "sum": (
        lambda: donnx.ONNXSum("n"),
        ["i0", "i1"],
        {"data_0__0": (2, 3, F32), "data_0__1": (2, 3, F32)},
        {"sum": (2, 3, F32)},
    ),
    "gemm": (
        lambda: donnx.ONNXGemm("n", alpha=2.0, beta=3.0, transA=0, transB=0),
        ["i", "j"],
        {"A": (2, 3, F32), "B": (3, 4, F32), "C": (2, 4, F32)},
        {"Y": (2, 4, F32)},
    ),
    "maxpool": (
        lambda: donnx.ONNXMaxPool("n", kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, 0, 0]),
        ["b", "c", "out_x", "hx", "sx"],
        {"X": IMAGE},
        {"Y": (2, 3, 3, 3, F32)},
    ),
    "conv": (
        lambda: donnx.ONNXConv("n", kernel_shape=[3, 3], strides=[1, 1], pads=[0, 0, 0, 0], dilations=[1, 1], group=1),
        ["b", "m", "g", "c", "hy", "sy"],
        {"X": IMAGE, "W": (4, 3, 3, 3, F32)},
        {"Y": (2, 4, 4, 4, F32)},
    ),
    "dropout": (lambda: donnx.ONNXDropout("n"), ["i"], {"data": (2, "P", F32)}, {"output": (2, "P", F32)}),
    "resize": (
        lambda: donnx.ONNXResize("n", mode="nearest"),
        ["i0", "i3"],
        {"X": IMAGE, "scales": (4, F32)},
        {"Y": (2, 3, 12, 12, F32)},
    ),
}


@pytest.mark.onnx
@pytest.mark.parametrize("case, param", [(case, param) for case, spec in CASES.items() for param in spec[1]])
def test_a_pure_expansion_does_not_bind_the_name_in_its_operands(case, param):
    """Every operand but a packed one lies ``param + 1`` elements apart."""
    make, params, inputs, outputs = CASES[case]
    assert param in params
    sdfg = dace.SDFG(f"{case}_{param}")
    sdfg.add_symbol(param, dace.int64)
    state, node = sdfg.add_state(), make()
    state.add_node(node)
    for conn, (*extents, dtype) in {**inputs, **outputs}.items():
        shape = [dace.symbolic.pystr_to_symbolic(str(extent).replace("P", param)) for extent in extents]
        strides = [dace.symbolic.pystr_to_symbolic("1" if case == "dropout" else f"{param} + 1")] * len(shape)
        for dim in range(len(shape)):
            for extent in shape[dim + 1 :]:
                strides[dim] = strides[dim] * extent
        sdfg.add_array(f"{conn}_data", shape, dtype, strides=strides)
        memlet = sdfg.make_array_memlet(f"{conn}_data")
        if conn in inputs:
            # The optional and the variadic operands are not connectors yet
            node.add_in_connector(conn)
            state.add_edge(state.add_read(f"{conn}_data"), None, node, conn, memlet)
        else:
            state.add_edge(node, conn, state.add_write(f"{conn}_data"), None, memlet)
    expansion = node.implementations["pure"].expansion(node, state, sdfg)
    assert binders(expansion, param) == []


if __name__ == "__main__":
    for case, spec in CASES.items():
        for param in spec[1]:
            test_a_pure_expansion_does_not_bind_the_name_in_its_operands(case, param)
