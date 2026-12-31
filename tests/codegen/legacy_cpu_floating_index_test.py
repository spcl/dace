# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Indices and constants that the legacy CPU generator must spell with their C++ types."""

import numpy as np
import pytest

import dace
from dace.config import set_temporary


# Reproducer (never remove): the legacy CPU generator subscripted an array with the double of ``ipow(2.0, i)``
@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
def test_a_power_index_compiles(implementation: str) -> None:
    @dace.program
    def power_index(A: dace.float64[64], B: dace.float64[6]):
        for i in dace.map[0:6]:
            B[i] = A[2**i]

    values, out = np.arange(64.0), np.zeros(6)
    with set_temporary("compiler", "cpu", "implementation", value=implementation):
        sdfg = power_index.to_sdfg()
        sdfg.name = f"power_index_{implementation}"
        sdfg(A=values, B=out)

    np.testing.assert_array_equal(out, 2.0 ** np.arange(6))


# Reproducer (never remove): the legacy CPU generator initialized a pointer connector with a constant's value
@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
def test_a_constant_scalar_into_a_pointer_connector_compiles(implementation: str) -> None:
    sdfg = dace.SDFG(f"constant_into_pointer_{implementation}")
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_constant("C", 2.5)
    sdfg.add_scalar("C", dace.float64, transient=True)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("read", {"p"}, {"o"}, "o = *p;", language=dace.Language.CPP)
    tasklet.in_connectors["p"] = dace.pointer(dace.float64)
    state.add_edge(state.add_read("C"), None, tasklet, "p", dace.Memlet("C[0]"))
    state.add_edge(tasklet, "o", state.add_write("B"), None, dace.Memlet("B[0]"))
    out = np.zeros(1)
    with set_temporary("compiler", "cpu", "implementation", value=implementation):
        sdfg(B=out)

    assert out[0] == 2.5


if __name__ == "__main__":
    for implementation in ("legacy", "experimental_readable"):
        test_a_power_index_compiles(implementation)
        test_a_constant_scalar_into_a_pointer_connector_compiles(implementation)
