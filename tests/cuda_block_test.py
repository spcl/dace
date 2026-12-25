# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

import dace
from dace import dtypes, nodes
from dace.config import Config
from dace.transformation.dataflow import GPUTransformMap

N = dace.symbol("N")


@dace.program
def cudahello(V: dace.float64[N], Vout: dace.float64[N]):

    @dace.mapscope(_[0:N:32])
    def multiplication(i):

        @dace.map(_[0:32])
        def mult_block(bi):
            in_V << V[i + bi]
            out >> Vout[i + bi]
            out = in_V * 2

        @dace.map(_[0:32])
        def mult_block_2(bi):
            in_V << V[i + bi]
            out >> Vout[i + bi]
            out = in_V * 2


def _test(sdfg):
    N = 128

    print("Vector double CUDA (block) %d" % (N))

    V = dace.ndarray([N], dace.float64)
    Vout = dace.ndarray([N], dace.float64)
    V[:] = np.random.rand(N).astype(dace.float64.type)
    Vout[:] = dace.float64(0)

    cudahello(V=V, Vout=Vout, N=N)

    diff = np.linalg.norm(2 * V - Vout) / N
    print("Difference:", diff)
    assert diff <= 1e-5


def test_cpu():
    _test(cudahello.to_sdfg())


@pytest.mark.gpu
def test_gpu():
    sdfg = cudahello.to_sdfg()
    assert sdfg.apply_transformations(GPUTransformMap) == 1
    _test(sdfg)


def inner_maps_scheduled_by_the_kernel(sdfg: dace.SDFG) -> None:
    """The offload makes every map inside a kernel Sequential; these tests want the code generator to pick
    the thread-block level, so the inner maps, nested SDFGs included, go back to ``Default``."""
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.Sequential:
            node.map.schedule = dace.ScheduleType.Default


@pytest.mark.gpu
def test_different_block_sizes_nesting():

    @dace.program
    def nested(V: dace.float64[34], v1: dace.float64[1]):
        with dace.tasklet:
            o >> v1(-1)
            # Tasklet that does nothing
            pass

        for i in dace.map[0:34]:
            with dace.tasklet:
                inp << V[i]
                out >> v1(1, lambda a, b: a + b)[0]
                out = inp + inp

    @dace.program
    def nested2(V: dace.float64[34], v1: dace.float64[1]):
        with dace.tasklet:
            o >> v1(-1)
            # Tasklet that does nothing
            pass

        nested(V, v1)

    @dace.program
    def diffblocks(V: dace.float64[130], v1: dace.float64[4], v2: dace.float64[128]):
        for bi in dace.map[1:129:32]:
            for i in dace.map[0:32]:
                with dace.tasklet:
                    in_V << V[i + bi]
                    out >> v2[i + bi - 1]
                    out = in_V * 3

            nested2(V[bi - 1 : bi + 33], v1[bi // 32 : bi // 32 + 1])

    sdfg = diffblocks.to_sdfg()
    # The offloader reports what it placed on the device; an empty result means the graph
    # came back running on the host, which every assertion below would then be testing.
    assert sdfg.apply_gpu_transformations()
    # Library nodes as well as maps: a graph whose only work is a Reduce carries its device
    # schedule on the library node and has no map at all until the node is expanded.
    assert any(
        node.schedule in dtypes.GPU_SCHEDULES
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for node in state.nodes()
        if isinstance(node, (nodes.EntryNode, nodes.LibraryNode))
    )
    V = np.random.rand(130)
    v1 = np.zeros([4], np.float64)
    v2 = np.random.rand(128)
    expected_v2 = V[1:129] * 3
    expected_v1 = np.zeros([4], np.float64)
    for i in range(4):
        expected_v1[i] = np.sum(V[i * 32 : (i + 1) * 32 + 2]) * 2

    sdfg(V, v1, v2)
    assert np.linalg.norm(v1 - expected_v1) <= 1e-6
    assert np.allclose(v2, expected_v2)


@pytest.mark.gpu
def test_custom_block_size_onemap():

    @dace.program
    def tester(A: dace.float64[400, 300]):
        for i, j in dace.map[0:400, 0:300]:
            with dace.tasklet:
                a >> A[i, j]
                a = 1

    sdfg = tester.to_sdfg()
    sdfg.apply_gpu_transformations()
    mapentry: dace.nodes.MapEntry = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry))

    # Test 1: too many dimensions
    mapentry.map.gpu_block_size = (13, 5, 3, 4)
    code = sdfg.generate_code()[1].clean_code  # Get GPU code (second file)
    assert "dim3(13, 5, 12)" in code

    # Test 2: too few dimensions
    mapentry.map.gpu_block_size = (127, 5)
    code = sdfg.generate_code()[1].clean_code  # Get GPU code (second file)
    assert "dim3(127, 5, 1)" in code

    # Test 3: compilation
    sdfg.compile()


@pytest.mark.gpu
def test_custom_block_size_twomaps():

    @dace.program
    def tester(A: dace.float64[400, 300, 2, 32]):
        for i, j in dace.map[0:400, 0:300]:
            for bi, bj in dace.map[0:2, 0:32]:
                with dace.tasklet:
                    a >> A[i, j, bi, bj]
                    a = 1

    sdfg = tester.to_sdfg()
    sdfg.apply_gpu_transformations()
    mapentry: dace.nodes.MapEntry = next(
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.ScheduleType.GPU_Device
    )

    mapentry.map.gpu_block_size = (127, 5)
    code = sdfg.generate_code()[1].clean_code  # Get GPU code (second file)
    assert "dim3(127, 5, 1)" in code

    # Test 3: compilation
    sdfg.compile()


@pytest.mark.gpu
@pytest.mark.skip(reason="Fails in GPU CI with 'named symbol not found', depending on the tests that ran before")
def test_block_thread_specialization():
    # One flat map, sized so the kernel really has more than one block. Under the current
    # offloading rule -- GPU_Device at a host level, Sequential below one -- the thread-block
    # split comes from the kernel map's own range, not from a second map nested inside it, so a
    # graph whose parallelism sits in an inner map lands in a single block and can say nothing
    # about ``gpu_block``.
    block_size = int(Config.get("compiler", "cuda", "default_block_size").split(",")[0])
    n = 2 * block_size
    lanes = list(range(2, 9, 3))

    @dace.program
    def tester(A: dace.float64[n]):
        for i in dace.map[0:n]:
            with dace.tasklet:
                a >> A[i]
                a = 1
            with dace.tasklet:  # Tasklet to be specialized
                a >> A[i]
                a = 2

    sdfg = tester.to_sdfg()
    sdfg.apply_gpu_transformations()
    inner_maps_scheduled_by_the_kernel(sdfg)
    tasklet = next(
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet) and "2" in n.code.as_string
    )
    tasklet.location["gpu_thread"] = dace.subsets.Range.from_string("2:9:3")
    tasklet.location["gpu_block"] = 1

    code = sdfg.generate_code()[1].clean_code  # Get GPU code (second file)
    sdfg.compile()
    assert ">= 2" in code and "<= 8" in code
    assert " == 1" in code

    a = np.random.rand(n)
    ref = np.ones_like(a)
    # The second block's lanes 2, 5 and 8, and nothing else: both halves of the location matter,
    # so a guard that dropped either would leave the wrong elements at 1.
    ref[[block_size + lane for lane in lanes]] = 2
    sdfg(a)
    assert np.allclose(a, ref)


if __name__ == "__main__":
    test_cpu()
    test_gpu()
    test_different_block_sizes_nesting()
    test_custom_block_size_onemap()
    test_custom_block_size_twomaps()
    test_block_thread_specialization()
