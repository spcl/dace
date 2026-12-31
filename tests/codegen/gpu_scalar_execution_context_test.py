# Copyright 2019-2023 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests how code is generated for free tasklets inside a GPU kernel nested SDFG.
"""

import numpy as np
import pytest

import dace
from dace.sdfg.graph import SubgraphView
from dace.transformation.subgraph import GPUPersistentKernel


def _tester(A: dace.float64[64]):
    t = 12.3
    for _ in range(5):
        A += t
        t += 1.01


def _modify_array(sdfg: dace.SDFG, storage: dace.StorageType):
    for nsdfg, aname, aval in sdfg.arrays_recursive():
        if aname == "t":
            if storage == dace.StorageType.GPU_Shared:
                aval = dace.data.Array(aval.dtype, [1], transient=aval.transient)
                nsdfg.arrays[aname] = aval
            aval.storage = storage
            break
    else:
        raise ValueError("Array not found")


def _make_program(storage: dace.StorageType, persistent=False):
    sdfg = dace.program(_tester).to_sdfg()
    sdfg.apply_gpu_transformations(simplify=False)
    _modify_array(sdfg, storage)

    if persistent:
        # GPU copies land right before the first use, behind ``t``'s assignment, which belongs in the kernel
        assign, copy_in = sdfg.start_block, sdfg.out_edges(sdfg.start_block)[0].dst
        loop = sdfg.out_edges(copy_in)[0].dst
        sdfg.remove_edge(sdfg.out_edges(assign)[0])
        sdfg.remove_edge(sdfg.out_edges(copy_in)[0])
        sdfg.add_edge(copy_in, assign, dace.InterstateEdge())
        sdfg.add_edge(assign, loop, dace.InterstateEdge())
        sdfg.start_block = sdfg.node_id(copy_in)
        content_nodes = set(sdfg.nodes()) - {sdfg.start_state, sdfg.sink_nodes()[0]}
        subgraph = SubgraphView(sdfg, content_nodes)
        transform = GPUPersistentKernel()
        transform.setup_match(subgraph)
        transform.apply(sdfg)

    return sdfg


@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only  # exercises GPUPersistentKernel (GPU_Persistent schedule) -- not supported by experimental codegen
def test_global_scalar_update():
    sdfg = _make_program(dace.StorageType.GPU_Global, True)
    a = np.random.rand(64)
    aref = np.copy(a)
    _tester(aref)
    sdfg(a)
    assert np.allclose(a, aref)


@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only  # exercises GPUPersistentKernel (GPU_Persistent schedule) -- not supported by experimental codegen
def test_shared_scalar_update():
    sdfg = _make_program(dace.StorageType.GPU_Shared, persistent=True)

    a = np.random.rand(64)
    aref = np.copy(a)
    _tester(aref)

    # Ensure block size will create at least two thread-blocks: one multiprocessor, with two blocks
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Persistent:
            node.map.schedule = dace.ScheduleType.GPU_Persistent(sm_fraction=0.0001, blocks_per_sm=2)
    with dace.config.set_temporary("compiler", "cuda", "default_block_size", value="32,1,1"):
        sdfg(a)

    assert np.allclose(a, aref)


@pytest.mark.gpu
@pytest.mark.old_gpu_codegen_only  # parametrized with persistent=True which uses GPU_Persistent schedule
@pytest.mark.parametrize("persistent", (False, True))
def test_register_scalar_update(persistent):
    sdfg = _make_program(dace.StorageType.Register, persistent)

    a = np.random.rand(64)
    aref = np.copy(a)
    _tester(aref)
    sdfg(a)

    assert np.allclose(a, aref)


if __name__ == "__main__":
    test_global_scalar_update()
    test_shared_scalar_update()
    for persistent in [False, True]:
        test_register_scalar_update(persistent)
