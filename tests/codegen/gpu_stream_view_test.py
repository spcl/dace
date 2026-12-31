# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A GPU stream that is a view of an array lies in that array, wherever the program uses the stream first."""

import numpy as np
import pytest

import dace

N = 16


def push_from_a_kernel(state: dace.SDFGState, value: int) -> dace.nodes.AccessNode:
    entry, exit_ = state.add_map("producers", dict(i=f"0:{N // 2}"), schedule=dace.ScheduleType.GPU_Device)
    tasklet = state.add_tasklet("push_one", {}, {"o"}, f"o = {value}")
    state.add_nedge(entry, tasklet, dace.Memlet())
    queue = state.add_write("queue")
    state.add_memlet_path(tasklet, exit_, queue, src_conn="o", memlet=dace.Memlet("queue[0]"))
    return queue


def push_twice() -> dace.SDFG:
    """Two kernels push into one stream. Only the state of the second says that its sink is an array."""
    sdfg = dace.SDFG("push_twice")
    sdfg.add_array("A", [N], dace.int32, storage=dace.StorageType.GPU_Global, transient=True)
    sdfg.add_array("B", [N], dace.int32)
    sdfg.add_stream("queue", dace.int32, buffer_size=N, storage=dace.StorageType.GPU_Global, transient=True)

    first = sdfg.add_state("first")
    push_from_a_kernel(first, 7)
    second = sdfg.add_state_after(first, "second")
    array = second.add_access("A")
    second.add_nedge(push_from_a_kernel(second, 7), array, dace.Memlet(f"A[0:{N}]"))
    second.add_nedge(array, second.add_write("B"), dace.Memlet(f"A[0:{N}]"))
    return sdfg


# Reproducer (never remove): a stream that was used before the state that makes it a view of an array got memory of its
# own, so the array stayed empty
def test_a_stream_used_before_its_view_lies_in_the_array():
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        code = "".join(obj.clean_code for obj in push_twice().generate_code())
    assert "AllocGPUArrayStreamView<" in code
    assert "FreeGPUArrayStreamView(" in code
    assert "AllocGPUStream<" not in code
    assert "FreeGPUStream(" not in code


@pytest.mark.gpu
def test_the_pushed_elements_arrive_in_the_array():
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        B = np.zeros(N, np.int32)
        push_twice()(B=B)
    assert np.all(B == 7)


if __name__ == "__main__":
    test_a_stream_used_before_its_view_lies_in_the_array()
    test_the_pushed_elements_arrive_in_the_array()
