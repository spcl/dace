# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``Symmetrize`` inside a GPU kernel mirrors one triangle with the threads of a block.

A ``GPU_Device`` map holds the node, which works on one 2-D matrix (every block mirrors the same one, writing the
values it would have written); the in-kernel pick is ``'CUDA (block)'``, the bounding-box copy strided across the
block's lanes.
"""

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.libraries.standard.block_reduce import in_kernel_block_implementation, release_kernel_block_size
from dace.libraries.standard.nodes.symmetrize import Symmetrize
from dace.sdfg import nodes

BATCH = 4
N = 13
BLOCK = "CUDA (block)"


def batched_symmetrize(source_upper: bool = True, col_offset: int = 1, shape: int = N):
    sdfg = dace.SDFG(f"symmetrize_block_{int(source_upper)}_{col_offset}_{shape}")
    sdfg.add_array("X", [shape, shape], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("batch", {"b": f"0:{BATCH}"}, schedule=dtypes.ScheduleType.GPU_Device)
    node = Symmetrize(
        "sym", row_lo="0", row_hi=str(shape), col_offset=col_offset, col_hi=str(shape), source_upper=source_upper
    )
    window = f"X[0:{shape}, 0:{shape}]"
    state.add_memlet_path(state.add_read("X"), entry, node, dst_conn="_in", memlet=dace.Memlet(window))
    state.add_memlet_path(node, exit_node, state.add_write("X"), src_conn="_out", memlet=dace.Memlet(window))
    return sdfg, state, node


def lowered_in_kernel(source_upper: bool = True, col_offset: int = 1):
    sdfg, state, node = batched_symmetrize(source_upper, col_offset)
    assert in_kernel_block_implementation(node, state) == BLOCK
    node.implementation = BLOCK
    release_kernel_block_size(node, state)
    sdfg.expand_library_nodes()
    return sdfg


@pytest.mark.parametrize("source_upper", [True, False])
def test_an_in_kernel_symmetrize_lowers_to_one_thread_block(source_upper: bool):
    sdfg = lowered_in_kernel(source_upper)
    sdfg.validate()
    lanes = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock
    ]
    assert len(lanes) == 1


def test_symmetrize_in_a_thread_level_map_stays_per_thread():
    sdfg, state, node = batched_symmetrize()
    outer = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    outer.map.schedule = dtypes.ScheduleType.GPU_ThreadBlock
    assert in_kernel_block_implementation(node, state) is None


@pytest.mark.gpu
@pytest.mark.parametrize("source_upper", [True, False])
@pytest.mark.parametrize("col_offset", [1, 0])
def test_symmetrize_in_a_kernel_mirrors_the_triangle(source_upper: bool, col_offset: int):
    import cupy

    sdfg = lowered_in_kernel(source_upper, col_offset)
    x = np.random.default_rng(3).standard_normal((N, N))
    want = x.copy()
    for i in range(N):
        for j in range(i + col_offset, N):
            if source_upper:
                want[j, i] = want[i, j]
            else:
                want[i, j] = want[j, i]
    device = cupy.asarray(x)
    sdfg(X=device)
    np.testing.assert_array_equal(cupy.asnumpy(device), want)


if __name__ == "__main__":
    for upper in (True, False):
        test_an_in_kernel_symmetrize_lowers_to_one_thread_block(upper)
    test_symmetrize_in_a_thread_level_map_stays_per_thread()
