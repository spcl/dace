# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Gradients of states whose accesses to one array are ordered by empty memlets alone."""

import numpy as np
import pytest

import dace
from dace import graphlib as nx
from dace.autodiff import add_backward_pass


def scale_then_clear() -> dace.SDFG:
    """``A[0] = 2 * A[1]; A[1] = 0`` in one state, where only an empty memlet orders the two writes. Then
    ``loss = sum(A * w)``."""
    sdfg = dace.SDFG("autodiff_scale_then_clear")
    sdfg.add_array("A", [2], dace.float64)
    sdfg.add_array("w", [2], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    scale = state.add_tasklet("scale", {"a": None}, {"b": None}, "b = 2 * a")
    state.add_edge(state.add_read("A"), None, scale, "a", dace.Memlet("A[1]"))
    scaled = state.add_access("A")
    state.add_edge(scale, "b", scaled, None, dace.Memlet("A[0]"))
    clear = state.add_tasklet("clear", {}, {"b": None}, "b = 0")
    state.add_nedge(scaled, clear, dace.Memlet())
    state.add_edge(clear, "b", state.add_write("A"), None, dace.Memlet("A[1]"))
    sdfg.add_state_after(state).add_mapped_tasklet(
        "weighted_sum",
        dict(i="0:2"),
        dict(a=dace.Memlet("A[i]"), b=dace.Memlet("w[i]")),
        "out = a * b",
        dict(out=dace.Memlet("loss[0]", wcr="lambda x, y: x + y")),
        external_edges=True,
    )
    return sdfg


# Reproducer (never remove): the backward pass dropped the order of two writes of one state (cavity_flow)
@pytest.mark.autodiff
@pytest.mark.parametrize("simplify", (False, True))
def test_writes_ordered_by_an_empty_memlet(simplify):
    sdfg = scale_then_clear()
    add_backward_pass(sdfg=sdfg, inputs=["A"], outputs=["loss"], simplify=simplify)
    if not simplify:
        # The gradient of A[1] is cleared before the gradient of A[0] is added to it. The value can be right by luck
        clears = [
            (state, node)
            for node, state in sdfg.all_nodes_recursive()
            if isinstance(node, dace.nodes.MapExit) and "_clear_" in node.map.label
        ]
        assert len(clears) == 2
        for state, clear in clears:
            (add,) = (n for n in state.nodes() if isinstance(n, dace.nodes.CodeNode) and "scale" in n.label)
            assert nx.has_path(state.nx, clear, add)
    gradient = np.zeros(2)
    sdfg(A=np.ones(2), w=np.array([3.0, 5.0]), loss=np.zeros(1), gradient_A=gradient, gradient_loss=np.ones(1))
    assert np.array_equal(gradient, [0.0, 6.0])


if __name__ == "__main__":
    test_writes_ordered_by_an_empty_memlet(False)
    test_writes_ordered_by_an_empty_memlet(True)
