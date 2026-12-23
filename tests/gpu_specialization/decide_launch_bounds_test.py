# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""DecideLaunchBounds: a kernel that reduces rows whose length is read from data asks for one block per processor."""

import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.gpu_specialization.decide_launch_bounds import DecideLaunchBounds

N, NNZ = dace.symbol("N"), dace.symbol("NNZ")


@dace.program
def csr_rows(
    ptr: dace.int64[N + 1], idx: dace.int64[NNZ], val: dace.float64[NNZ], x: dace.float64[N], y: dace.float64[N]
):
    for i in range(N):
        total = 0.0
        for k in range(ptr[i], ptr[i + 1]):
            total += val[k] * x[idx[k]]
        y[i] = total


@dace.program
def fixed_rows(a: dace.float64[N, 50], y: dace.float64[N]):
    for i in range(N):
        value = a[i, 0]
        for k in range(1, 50):
            value = 0.5 * value * value + a[i, k]
        y[i] = value


@dace.program
def ordered_rows(ptr: dace.int64[N + 1], val: dace.float64[NNZ], y: dace.float64[N]):
    for i in range(N):
        value = 0.0
        for k in range(ptr[i], ptr[i + 1]):
            value = 0.5 * value * value + val[k]
        y[i] = value


def offloaded(program) -> tuple[dace.SDFG, nodes.Map]:
    """The program on the GPU, and the map of its one kernel."""
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg)
    offload_to_gpu(sdfg)
    (kernel,) = [
        node.map
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]
    return sdfg, kernel


def test_a_csr_row_kernel_asks_for_one_block() -> None:
    sdfg = offloaded(csr_rows)[0]

    code = "".join(unit.clean_code for unit in sdfg.generate_code() if unit.language == "cu")

    assert code.count("__launch_bounds__(") == code.count(",1) ") == 1


@pytest.mark.parametrize("program", [fixed_rows, ordered_rows], ids=["fixed length", "ordered row"])
def test_a_kernel_without_an_independent_data_dependent_row_keeps_the_default(program) -> None:
    sdfg, kernel = offloaded(program)

    code = "".join(unit.clean_code for unit in sdfg.generate_code() if unit.language == "cu")

    assert "for (" in code  # In the function the kernel calls
    assert kernel.gpu_min_warps_per_eu == 0


@pytest.mark.parametrize(
    "name, value",
    [("gpu_launch_bounds", "-1"), ("gpu_launch_bounds", "512, 2"), ("gpu_maxnreg", 64), ("gpu_min_warps_per_eu", 3)],
)
def test_a_value_the_user_set_is_kept(name: str, value: str | int) -> None:
    sdfg, kernel = offloaded(csr_rows)
    kernel.gpu_min_warps_per_eu = 0
    setattr(kernel, name, value)

    assert DecideLaunchBounds().apply_pass(sdfg, {}) is None

    assert getattr(kernel, name) == value


if __name__ == "__main__":
    test_a_csr_row_kernel_asks_for_one_block()
