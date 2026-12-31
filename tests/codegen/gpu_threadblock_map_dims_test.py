# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Thread-block maps with fewer dimensions than the thread block run on the first threads of the others."""

import numpy as np
import pytest

import dace


@dace.program
def single_thread_after_block(counter: dace.int32[1], rows: dace.int32[4, 32]):
    for _ in dace.map[0:1]:
        for w, lane in dace.map[0:4, 0:32]:  # A 32 x 4 thread block
            with dace.tasklet:
                r >> rows[w, lane]
                r = 1
        for _one in dace.map[0:1]:  # One thread: x == 0, and y == 0 too
            with dace.tasklet:
                c >> counter(1, lambda a, b: a + b)[0]
                c = 1


def two_dimensional_block_sdfg() -> dace.SDFG:
    sdfg = single_thread_after_block.to_sdfg(simplify=True)
    for desc in sdfg.arrays.values():
        desc.storage = dace.StorageType.GPU_Global
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.schedule = (
                dace.ScheduleType.GPU_Device if node.map.params == ["_"] else dace.ScheduleType.GPU_ThreadBlock
            )
    return sdfg


@pytest.mark.parametrize("implementation", ["legacy", "experimental"])
def test_a_one_dimensional_map_is_guarded_in_the_other_block_dimension(implementation: str):
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = "\n".join(c.clean_code for c in two_dimensional_block_sdfg().generate_code())
    body = code[code.index("int _one = threadIdx.x") : code.index("c = 1;")]
    assert "if (threadIdx.y == 0) {" in body, body


@pytest.mark.gpu
def test_one_thread_map_in_two_dimensional_block():
    sdfg = two_dimensional_block_sdfg()

    import cupy as cp  # Only GPU tests use CuPy

    counter = cp.zeros(1, dtype=np.int32)
    rows = cp.zeros((4, 32), dtype=np.int32)
    sdfg(counter=counter, rows=rows)
    assert int(counter[0]) == 1
    assert int(rows.sum()) == 128


if __name__ == "__main__":
    for implementation in ("legacy", "experimental"):
        test_a_one_dimensional_map_is_guarded_in_the_other_block_dimension(implementation)
    test_one_thread_map_in_two_dimensional_block()
