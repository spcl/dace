# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests automatic differentiation of tasklets with conditional-looking names."""

import numpy as np
import pytest

import dace
from dace.autodiff import add_backward_pass


@pytest.mark.autodiff
def test_if_substring_in_tasklet_connector():
    sdfg = dace.SDFG("tasklet_if_substring")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("square", {"difcoef"}, {"out"}, "out = difcoef * difcoef")
    state.add_edge(state.add_read("A"), None, tasklet, "difcoef", dace.Memlet("A[0]"))
    state.add_edge(tasklet, "out", state.add_write("B"), None, dace.Memlet("B[0]"))

    add_backward_pass(sdfg, inputs=["A"], outputs=["B"], simplify=False)
    sdfg.validate()

    B = np.zeros(1)
    gradient_A = np.zeros(1)
    sdfg(A=np.array([3.0]), B=B, gradient_A=gradient_A, gradient_B=np.ones(1))
    np.testing.assert_allclose(B, [9.0])
    np.testing.assert_allclose(gradient_A, [6.0])


if __name__ == "__main__":
    test_if_substring_in_tasklet_connector()
