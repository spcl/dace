# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests automatic differentiation of absolute-value tasklets."""

import numpy as np
import pytest

import dace
from dace.autodiff import add_backward_pass


@pytest.mark.autodiff
def test_absolute_value_gradient():
    sdfg = dace.SDFG("absolute_value_gradient")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("absolute_value", {"value"}, {"out"}, "out = abs(value)")
    state.add_edge(state.add_read("A"), None, tasklet, "value", dace.Memlet("A[0]"))
    state.add_edge(tasklet, "out", state.add_write("B"), None, dace.Memlet("B[0]"))

    add_backward_pass(sdfg, inputs=["A"], outputs=["B"], simplify=False)
    sdfg.validate()
    compiled = sdfg.compile()

    for value, expected_gradient in [(-2.0, -1.0), (0.0, 0.0), (3.0, 1.0)]:
        result = np.zeros(1)
        gradient = np.zeros(1)
        compiled(A=np.array([value]), B=result, gradient_A=gradient, gradient_B=np.ones(1))
        np.testing.assert_allclose(result, [abs(value)])
        np.testing.assert_allclose(gradient, [expected_gradient])


if __name__ == "__main__":
    test_absolute_value_gradient()
