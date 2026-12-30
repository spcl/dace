# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A constant of the SDFG that a kernel reads: both sides declare it, no copy ships it and no kernel takes it as an
argument."""

import sys

import numpy as np
import pytest

import dace

N = 16
TABLE = np.array([1.0, 2.0, 0.5, -3.0])


def offloaded() -> dace.SDFG:
    """``y[i] = x[i] * table[i % 4]`` in a kernel, then ``first[0] = table[2]`` on the host."""
    sdfg = dace.SDFG("constant_table")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("first", [1], dace.float64)
    _, table = sdfg.add_array("table", [len(TABLE)], dace.float64, transient=True)
    sdfg.add_constant("table", TABLE, table)

    use = sdfg.add_state("use")
    use.add_mapped_tasklet(
        "scale",
        {"i": f"0:{N}"},
        {"x_in": dace.Memlet("x[i]"), "t_in": dace.Memlet(f"table[i % {len(TABLE)}]")},
        "o = x_in * t_in",
        {"o": dace.Memlet("y[i]")},
        external_edges=True,
    )
    after = sdfg.add_state_after(use, "after")
    tasklet = after.add_tasklet("peek", {"inp"}, {"out"}, "out = inp")
    after.add_edge(after.add_read("table"), None, tasklet, "inp", dace.Memlet("table[2]"))
    after.add_edge(tasklet, "out", after.add_write("first"), None, dace.Memlet("first[0]"))
    sdfg.apply_gpu_transformations(simplify=False)
    return sdfg


def test_a_constant_is_never_copied():
    sdfg = offloaded()
    copies = [
        (edge.src.data, edge.dst.data)
        for state in sdfg.states()
        for edge in state.edges()
        if isinstance(edge.src, dace.nodes.AccessNode) and isinstance(edge.dst, dace.nodes.AccessNode)
    ]
    assert copies and not any("table" in source + target for source, target in copies), copies


def test_a_constant_is_declared_on_both_sides_and_never_passed_to_a_kernel():
    objects = offloaded().generate_code()
    # The device translation unit is titled 'CUDA' on both GPU backends; HIP emits it as C++, not .cu
    host = next(obj.clean_code for obj in objects if obj.language == "cpp" and obj.name == "constant_table")
    device = next(obj.clean_code for obj in objects if obj.title == "CUDA")
    declaration = "double table[4] = {"
    assert host.count(declaration) == 1, host
    assert declaration in device, device
    kernel = device[device.index("__global__") :]
    signature = kernel[: kernel.index("{")]
    assert "table" not in signature, signature


@pytest.mark.gpu
def test_a_constant_read_in_a_kernel_computes_what_numpy_computes():
    x = np.random.default_rng(3).random(N)
    y = np.zeros(N)
    first = np.zeros(1)
    offloaded()(x=x, y=y, first=first)
    np.testing.assert_array_equal(y, x * TABLE[np.arange(N) % len(TABLE)])
    np.testing.assert_array_equal(first, [TABLE[2]])


if __name__ == "__main__":
    test_a_constant_is_never_copied()
    test_a_constant_is_declared_on_both_sides_and_never_passed_to_a_kernel()
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        test_a_constant_read_in_a_kernel_computes_what_numpy_computes()
