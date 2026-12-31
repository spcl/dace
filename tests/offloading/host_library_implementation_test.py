# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A library node on the device never calls a host library: that call cannot read device memory."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.auto.library_nodes import calls_host_library


@dace.program
def solve(A: dace.float64[100, 100], b: dace.float64[100], x: dace.float64[100]):
    for i in dace.map[0:100]:
        A[i, i] = A[i, i] + 1
    x[:] = np.linalg.solve(A, b)


@dace.program
def total(A: dace.float64[100], x: dace.float64[1]):
    for i in dace.map[0:100]:
        A[i] = i
    x[0] = np.sum(A)


def offloaded(program: dace.frontend.python.parser.DaceProgram, implementation: str | None) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    if implementation is not None:
        for node, _ in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.LibraryNode) and implementation in node.implementations:
                node.implementation = implementation
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        sdfg.apply_gpu_transformations(simplify=False)
    return sdfg


# Reproducer (never remove): LAPACKE_dgetrf got device pointers from np.linalg.solve (offloading review, in 1.2.1 too)
@pytest.mark.parametrize("program, implementation", [(solve, None), (solve, "OpenBLAS"), (total, "CPU")])
def test_a_library_node_on_the_device_calls_a_device_library(
    program: dace.frontend.python.parser.DaceProgram, implementation: str | None
):
    sdfg = offloaded(program, implementation)
    on_device = [
        node
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.LibraryNode) and node.schedule in dace.dtypes.GPU_SCHEDULES
    ]
    assert on_device and not [(node.label, node.implementation) for node in on_device if calls_host_library(node)]


if __name__ == "__main__":
    test_a_library_node_on_the_device_calls_a_device_library(solve, None)
    test_a_library_node_on_the_device_calls_a_device_library(solve, "OpenBLAS")
    test_a_library_node_on_the_device_calls_a_device_library(total, "CPU")
