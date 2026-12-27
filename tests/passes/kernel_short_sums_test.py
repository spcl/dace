# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A sum of a few values inside a GPU kernel is one thread's work: no thread block and no thread axis for it."""

import dace
from dace.libraries.blas.nodes.dot import Dot
from dace.transformation.passes.finalize.finalize import canonicalize_set_fast_implementations


def dots_per_row(length: int):
    """``map b (GPU_Device) { r[b] = dot(x[b, :], x[b, :]) }``."""
    sdfg = dace.SDFG(f"dots_per_row_{length}")
    sdfg.add_array("x", [1000, length], dace.float64, dace.StorageType.GPU_Global)
    sdfg.add_array("r", [1000], dace.float64, dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, leave = state.add_map("rows", {"b": "0:1000"}, schedule=dace.ScheduleType.GPU_Device)
    node = Dot("dot")
    read = state.add_read("x")
    for conn in ("_x", "_y"):
        state.add_memlet_path(read, entry, node, dst_conn=conn, memlet=dace.Memlet(f"x[b, 0:{length}]"))
    state.add_memlet_path(node, leave, state.add_write("r"), src_conn="_result", memlet=dace.Memlet("r[b]"))
    return sdfg, state, node


# Reproducer (never remove): a 3-value dot per kernel iteration took one block of 256 threads each (cfd)
def test_a_dot_of_a_few_elements_in_a_kernel_runs_in_one_thread():
    sdfg, _, node = dots_per_row(3)

    canonicalize_set_fast_implementations(sdfg, dace.DeviceType.GPU)
    assert node.implementation == "pure_accumulate"


def test_a_long_dot_in_a_kernel_keeps_its_block_reduction():
    sdfg, _, node = dots_per_row(4096)

    canonicalize_set_fast_implementations(sdfg, dace.DeviceType.GPU)
    assert node.implementation == "CUDA (block strided)"


if __name__ == "__main__":
    test_a_dot_of_a_few_elements_in_a_kernel_runs_in_one_thread()
    test_a_long_dot_in_a_kernel_keeps_its_block_reduction()
