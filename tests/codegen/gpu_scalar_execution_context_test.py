# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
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
        content_nodes = set(sdfg.nodes()) - {sdfg.start_state, sdfg.sink_nodes()[0]}
        subgraph = SubgraphView(sdfg, content_nodes)
        transform = GPUPersistentKernel()
        transform.setup_match(subgraph)
        transform.apply(sdfg)

    return sdfg


@pytest.mark.gpu
def test_global_scalar_update():
    sdfg = _make_program(dace.StorageType.GPU_Global, True)
    a = np.random.rand(64)
    aref = np.copy(a)
    _tester(aref)
    sdfg(a)
    assert np.allclose(a, aref)


@pytest.mark.gpu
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
@pytest.mark.parametrize("persistent", (False, True))
def test_register_scalar_update(persistent):
    sdfg = _make_program(dace.StorageType.Register, persistent)

    a = np.random.rand(64)
    aref = np.copy(a)
    _tester(aref)
    sdfg(a)

    assert np.allclose(a, aref)


def _persistent_code(implementation: str) -> str:
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = next(c for c in _make_program(dace.StorageType.GPU_Global, True).generate_code() if c.language == "cu")
    return code.clean_code


# Reproducer (never remove): the grid waited in a branch that one block takes, so the kernel never ended (GPU job 968467)
def test_no_grid_barrier_in_the_branch_of_one_block():
    functions = [f for f in _persistent_code("new").split("DACE_DFI") if "__dace_blk == 0" in f]
    waiting = [f for f in functions if "this_grid().sync()" in f]
    assert waiting  # The update of ``t`` waits for the blocks that read it...
    for function in waiting:
        assert function.index("this_grid().sync()") < function.index("__dace_blk == 0")  # ...before the branch


# Reproducer (never remove): undeclared block index in the body of a persistent kernel (GPU jobs 968469 and 968470)
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_a_persistent_kernel_declares_its_block_index(implementation):
    assert "ignore = blockIdx.x;" in _persistent_code(implementation)


if __name__ == "__main__":
    test_no_grid_barrier_in_the_branch_of_one_block()
    for implementation in ("old", "new"):
        test_a_persistent_kernel_declares_its_block_index(implementation)
    test_global_scalar_update()
    test_shared_scalar_update()
    for persistent in [False, True]:
        test_register_scalar_update(persistent)
