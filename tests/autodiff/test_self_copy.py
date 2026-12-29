# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests the gradient of a copy within one array."""

import numpy as np
import pytest

import dace
from dace.autodiff import add_backward_pass


# Reproducer (never remove): self-copies whose memlet names the source got a wrong gradient (cavity_flow)
@pytest.mark.autodiff
@pytest.mark.parametrize("names_source", [True, False])
def test_copy_within_one_array(names_source):
    """``A[5:8] = A[0:3]; loss = sum(A * w)``"""
    sdfg = dace.SDFG(f"autodiff_self_copy_{'source' if names_source else 'destination'}")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("w", [10], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    memlet = dace.Memlet("A[0:3] -> [5:8]" if names_source else "A[5:8] -> [0:3]")
    memlet._is_data_src = names_source
    state.add_nedge(state.add_read("A"), state.add_write("A"), memlet)
    sdfg.add_state_after(state).add_mapped_tasklet(
        "weighted_sum",
        dict(i="0:10"),
        dict(a=dace.Memlet("A[i]"), b=dace.Memlet("w[i]")),
        "out = a * b",
        dict(out=dace.Memlet("loss[0]", wcr="lambda x, y: x + y")),
        external_edges=True,
    )
    add_backward_pass(sdfg=sdfg, inputs=["A"], outputs=["loss"], simplify=False)

    w, gradient = np.arange(1.0, 11.0), np.zeros(10)
    sdfg(A=np.ones(10), w=w, loss=np.zeros(1), gradient_A=gradient, gradient_loss=np.ones(1))
    expected = w.copy()
    expected[0:3] += w[5:8]
    expected[5:8] = 0
    assert np.allclose(gradient, expected)


if __name__ == "__main__":
    test_copy_within_one_array(True)
    test_copy_within_one_array(False)
