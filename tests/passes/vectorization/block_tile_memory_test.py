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
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.tile_synchronization import kernel_nodes
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim, block_tile_bytes
from tests.corpus.polybench import polybench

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


def chain(state: dace.SDFGState, label: str, output: str, steps: int, first: str) -> None:
    """``output[i] = a[i] + steps``, one tasklet and one scalar for each step, the first scalar called ``first``."""
    entry, exit_node = state.add_map(label, {"i": "0:N"})
    before: tuple = ()
    for step in range(steps):
        tasklet = state.add_tasklet(f"{label}_{step}", {"v"}, {"o"}, "o = v + 1.0")
        if step == 0:
            state.add_memlet_path(state.add_read("a"), entry, tasklet, dst_conn="v", memlet=dace.Memlet("a[i]"))
        else:
            state.add_edge(before[0], None, tasklet, "v", dace.Memlet(f"{before[1]}[0]"))
        if step == steps - 1:
            write = state.add_write(output)
            state.add_memlet_path(tasklet, exit_node, write, src_conn="o", memlet=dace.Memlet(f"{output}[i]"))
            break
        name = first if step == 0 else f"{label}_value_{step}"
        if name not in state.sdfg.arrays:
            state.sdfg.add_scalar(name, dace.float64, transient=True)
        value = state.add_access(name)
        state.add_edge(tasklet, "o", value, None, dace.Memlet(f"{name}[0]"))
        before = (value, name)


def test_a_kernel_that_cannot_be_nested_alone_stays_scalar_and_the_rest_is_tiled():
    """The long kernel and the host both use the scalar ``shared``, and the host reads it in a state that does not write
    it, so nothing proves that the value does not come from the kernel."""
    sdfg = dace.SDFG("tiles_of_a_shared_temporary")
    for array in "acd":
        sdfg.add_array(array, [N], dace.float64)
    first = sdfg.add_state()
    chain(first, "short", "c", 2, "own")
    chain(sdfg.add_state_after(first), "long", "d", 9, "shared")
    offload_to_gpu(sdfg)
    sdfg.add_array("e", [1], dace.float64, storage=dace.StorageType.CPU_Heap)
    use = sdfg.add_state_before(first)
    double = use.add_tasklet("double", {"v"}, {"o"}, "o = v * 2.0")
    use.add_edge(use.add_read("shared"), None, double, "v", dace.Memlet("shared[0]"))
    use.add_edge(double, "o", use.add_write("e"), None, dace.Memlet("e[0]"))
    fill = sdfg.add_state_before(use)
    five = fill.add_tasklet("five", {}, {"o"}, "o = 5.0")
    fill.add_edge(five, "o", fill.add_write("shared"), None, dace.Memlet("shared[0]"))
    with (
        dace.config.set_temporary("compiler", "cuda", "max_shared_memory", value=40 * KIB),
        pytest.warns(UserWarning, match="leaving kernel.*long.*un-tiled"),
    ):
        VectorizeGPUMultiDim(VectorizeConfig(widths=(8,))).apply_pass(sdfg, {})
    sdfg.validate()
    (long_bytes, long_tiles), (short_bytes, short_tiles) = tiles_of_kernels(sdfg)
    assert not long_tiles and {group for group, lanes in short_tiles} == {TileGroup.BLOCK}
    assert short_bytes <= 40 * KIB


def adi_in_block_tiles(name: str) -> dace.SDFG:
    """Polybench ``adi``: some of its kernels exceed the shared memory at two lanes, and all of them access arrays in
    global memory inside the map that other kernels use too."""
    (kernel,) = polybench.collect(name="adi")
    sdfg = polybench.fresh_sdfg(kernel)
    sdfg.name = name
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(2,))).apply_pass(sdfg, {})
    return sdfg


def test_an_array_in_global_memory_that_kernels_share_does_not_keep_a_kernel_scalar():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        sdfg = adi_in_block_tiles("adi_tiles")
    assert any("exceed" in str(entry.message) for entry in seen)
    assert not [str(entry.message) for entry in seen if "un-tiled" in str(entry.message)]
    assert all(shapes for size, shapes in tiles_of_kernels(sdfg))


@pytest.mark.gpu
def test_adi_with_lanes_of_its_own_for_each_kernel_matches_its_reference():
    import cupy

    (kernel,) = polybench.collect(name="adi")
    arrays, sizes = polybench.make_inputs(kernel)
    device = {name: cupy.asarray(array) for name, array in arrays.items()}
    adi_in_block_tiles("adi_tiles_on_a_device")(**device, **sizes)
    got = {name: array.get() for name, array in device.items()}
    assert polybench.outputs_match(polybench.reference(kernel, arrays, sizes), got)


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
    test_a_kernel_that_cannot_be_nested_alone_stays_scalar_and_the_rest_is_tiled()
    test_an_array_in_global_memory_that_kernels_share_does_not_keep_a_kernel_scalar()
    test_adi_with_lanes_of_its_own_for_each_kernel_matches_its_reference()
    for memory in (99 * KIB, 40 * KIB, 12 * KIB):
        test_kernels_with_lanes_of_their_own_match_numpy(memory)
