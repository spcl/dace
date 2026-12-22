# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The block tiles of a kernel stay within the shared memory of a thread-block, decided for each kernel alone."""

import warnings

import numpy as np
import pytest

import dace
from dace.libraries.tileops.dispatch import TileGroup
from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.transformation.gpu_helpers import gpu_kernels
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.tile_synchronization import kernel_nodes
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim, block_tile_bytes

N = dace.symbol("N")
KIB = 1024


@dace.program
def short_and_long(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
    for i in dace.map[0:N]:
        c[i] = a[i] + b[i]
    for i in dace.map[0:N]:
        p = a[i] * b[i]
        q = p - a[i]
        r = q * q
        s = r + p
        t = s * b[i]
        u = t - q
        v = u * s
        d[i] = v + r * t


def vectorized(limit: int, name: str) -> dace.SDFG:
    """The two kernels at eight lanes per thread, in ``limit`` bytes of shared memory for each block."""
    sdfg = short_and_long.to_sdfg(simplify=True)
    sdfg.name = name
    offload_to_gpu(sdfg)
    with dace.config.set_temporary("compiler", "cuda", "max_shared_memory", value=limit), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        VectorizeGPUMultiDim(VectorizeConfig(widths=(8,))).apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


def tiles_of_kernels(sdfg: dace.SDFG) -> list[tuple[int, set[tuple[TileGroup, int]]]]:
    """The bytes of block tiles and the ``(group, lanes per thread)`` of each kernel, the smallest kernel first."""
    found = []
    for owner, state, kernel in gpu_kernels(sdfg):
        tiles = [node for node, parent in kernel_nodes(state, kernel) if isinstance(node, TileOp)]
        shapes = {(node.group, node.lanes_per_thread if node.group is TileGroup.BLOCK else 1) for node in tiles}
        found.append((len(tiles), shapes, block_tile_bytes(state, kernel)))
    return [(size, shapes) for count, shapes, size in sorted(found, key=lambda entry: entry[0])]


# Reproducer: TSVC s253 at eight lanes, 'it requests 319488 bytes of dynamic shared memory'
def test_only_the_kernel_whose_tiles_do_not_fit_takes_fewer_lanes():
    (short_bytes, short_tiles), (long_bytes, long_tiles) = tiles_of_kernels(vectorized(512 * KIB, "tiles_fit"))
    assert short_tiles == long_tiles == {(TileGroup.BLOCK, 8)} and short_bytes < long_bytes / 2
    limit = long_bytes // 2
    (short_bytes, short_tiles), (long_bytes, long_tiles) = tiles_of_kernels(vectorized(limit, "tiles_halved"))
    assert short_tiles == {(TileGroup.BLOCK, 8)} and long_tiles == {(TileGroup.BLOCK, 4)}
    assert short_bytes <= limit and long_bytes == limit


def test_a_kernel_with_no_room_for_two_lanes_takes_one_thread_tiles():
    long_bytes = tiles_of_kernels(vectorized(512 * KIB, "tiles_fit_first"))[1][0]
    limit = long_bytes // 4 - 1
    (short_bytes, short_tiles), (long_bytes, long_tiles) = tiles_of_kernels(vectorized(limit, "tiles_thread"))
    assert long_tiles == {(TileGroup.THREAD, 1)} and long_bytes == 0
    assert {group for group, lanes in short_tiles} == {TileGroup.BLOCK} and short_bytes <= limit


@pytest.mark.gpu
@pytest.mark.parametrize("limit", [99 * KIB, 40 * KIB, 12 * KIB])
def test_kernels_with_lanes_of_their_own_match_numpy(limit: int):
    import cupy

    sdfg = vectorized(limit, f"tiles_on_a_device_{limit}")
    assert all(size <= limit for size, shapes in tiles_of_kernels(sdfg))
    size = 5003
    rng = np.random.default_rng(0)
    host = {name: rng.random(size) for name in "abcd"}
    device = {name: cupy.asarray(array) for name, array in host.items()}
    sdfg(**device, N=size)
    a, b = host["a"], host["b"]
    p = a * b
    q = p - a
    r = q * q
    s = r + p
    t = s * b
    host["c"], host["d"] = a + b, (t - q) * s + r * t
    for name, array in host.items():
        np.testing.assert_allclose(device[name].get(), array, rtol=1e-12)


if __name__ == "__main__":
    test_only_the_kernel_whose_tiles_do_not_fit_takes_fewer_lanes()
    test_a_kernel_with_no_room_for_two_lanes_takes_one_thread_tiles()
    for memory in (99 * KIB, 40 * KIB, 12 * KIB):
        test_kernels_with_lanes_of_their_own_match_numpy(memory)
