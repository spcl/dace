# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``min``, ``max`` and ``abs`` of 16-bit floats in a tasklet that runs on the CPU."""

import numpy as np
import pytest

import dace


# Reproducer (never remove): ``max(m, abs(v))`` and ``max(m, f)`` of float16 did not compile on the CPU, only the GPU
# had the overloads (ICON solve_nh in half precision, Relayout)
@pytest.mark.parametrize("half", (dace.float16, dace.bfloat16), ids=("float16", "bfloat16"))
def test_min_max_and_abs_of_a_16_bit_float_compile_and_keep_the_wider_type(half: dace.typeclass):
    sdfg = dace.SDFG(f"half_minmax_{half.to_string()}")
    sdfg.add_array("v", [1], half)
    sdfg.add_array("f", [1], dace.float32)
    sdfg.add_array("out", [4], dace.float32)
    state = sdfg.add_state()
    tasklet = state.add_tasklet(
        "compare",
        {"a", "b"},
        {"o"},
        "o[0] = max(a, abs(a))\no[1] = max(abs(a), b)\no[2] = min(a, b)\no[3] = min(b, a)",
    )
    state.add_edge(state.add_read("v"), None, tasklet, "a", dace.Memlet("v[0]"))
    state.add_edge(state.add_read("f"), None, tasklet, "b", dace.Memlet("f[0]"))
    state.add_edge(tasklet, "o", state.add_write("out"), None, dace.Memlet("out[0:4]"))
    v = np.array([-2.0], dtype=half.as_numpy_dtype())
    out = np.zeros(4, np.float32)
    sdfg(v=v, f=np.array([0.5], np.float32), out=out)
    np.testing.assert_array_equal(out, [2.0, 2.0, -2.0, -2.0])


if __name__ == "__main__":
    test_min_max_and_abs_of_a_16_bit_float_compile_and_keep_the_wider_type(dace.float16)
    test_min_max_and_abs_of_a_16_bit_float_compile_and_keep_the_wider_type(dace.bfloat16)
