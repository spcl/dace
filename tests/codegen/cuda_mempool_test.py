# Copyright 2019-2022 ETH Zurich and the DaCe authors. All rights reserved.
import re

import pytest

import dace
from dace.codegen import common
from dace.sdfg.state import LoopRegion


def count_frees_on_stream_zero(code: str, name: str) -> int:
    """``<backend>FreeAsync`` calls of ``name`` on stream 0, spelled either way the two codegens name it."""
    return len(
        re.findall(
            rf"{common.get_gpu_backend()}FreeAsync\({name}, (?:__state->gpu_context->streams\[0\]|gpu_stream0)", code
        )
    )


CudaArray = dace.data.Array(dace.float64, [20], storage=dace.StorageType.GPU_Global)


@pytest.mark.gpu
def test_memory_pool():

    @dace.program
    def tester(A: CudaArray, B: CudaArray):
        # Things that can be in the same state
        tmp = A + 1
        tmp += B
        # Things that must be in a different state
        B[:] = tmp
        tmp2 = tmp + 2
        B[:] = tmp2 + 5

    sdfg = tester.to_sdfg()
    for arr in sdfg.arrays.values():
        arr.storage = dace.StorageType.GPU_Global
        arr.pool = True
    for me, _ in sdfg.all_nodes_recursive():
        if isinstance(me, dace.nodes.MapEntry):
            me.schedule = dace.ScheduleType.GPU_Device

    assert sdfg.number_of_nodes() >= 2

    code = sdfg.generate_code()[0].clean_code
    assert code.count(f"{common.get_gpu_backend()}MallocAsync") == 2
    assert code.count(f"{common.get_gpu_backend()}FreeAsync") == 2

    # Test code
    import cupy as cp

    a = cp.random.rand(20)
    b = cp.random.rand(20)
    a_expected = cp.copy(a)
    b_expected = cp.copy(b)
    tester.f(a_expected, b_expected)

    sdfg(a, b)
    assert cp.allclose(a, a_expected)
    assert cp.allclose(b, b_expected)


@pytest.mark.gpu
def test_memory_pool_state():

    @dace.program
    def tester(A: CudaArray, B: CudaArray, C: CudaArray):
        # Things that can be in the same state
        tmp = A + 1
        B[:] = tmp
        C[:] = tmp + 1

    sdfg = tester.to_sdfg()
    for arr in sdfg.arrays.values():
        arr.storage = dace.StorageType.GPU_Global
        arr.pool = True
    for me, _ in sdfg.all_nodes_recursive():
        if isinstance(me, dace.nodes.MapEntry):
            me.schedule = dace.ScheduleType.GPU_Device

    code = sdfg.generate_code()[0].clean_code
    assert code.count(f"{common.get_gpu_backend()}MallocAsync") == 1
    assert code.count(f"{common.get_gpu_backend()}Free") == 1

    # Test code
    import cupy as cp

    a = cp.random.rand(20)
    b = cp.random.rand(20)
    c = cp.random.rand(20)

    sdfg(a, b, c)
    assert cp.allclose(b, a + 1)
    assert cp.allclose(c, a + 2)


@pytest.mark.gpu
def test_memory_pool_tasklet():

    @dace.program
    def tester(A: CudaArray, B: CudaArray):
        # Things that can be in the same state
        tmp = A + 1
        with dace.tasklet(dace.Language.CPP):
            t << tmp
            b >> B
            """
            // Do nothing
            """
        A[:] = B

    sdfg = tester.to_sdfg()
    for arr in sdfg.arrays.values():
        arr.storage = dace.StorageType.GPU_Global
        arr.pool = True
    for me, _ in sdfg.all_nodes_recursive():
        if isinstance(me, dace.nodes.MapEntry):
            me.schedule = dace.ScheduleType.GPU_Device

    code = sdfg.generate_code()[0].clean_code
    assert code.count(f"{common.get_gpu_backend()}MallocAsync") == 1
    assert code.count(f"{common.get_gpu_backend()}FreeAsync") == 1

    # Test code
    import cupy as cp

    a = cp.random.rand(20)
    b = cp.random.rand(20)
    b_expected = cp.copy(b)
    sdfg(a, b)
    assert cp.allclose(a, b_expected)
    assert cp.allclose(b, b_expected)


@pytest.mark.gpu
def test_memory_pool_multistate():

    @dace.program
    def tester(A: CudaArray, B: CudaArray):
        # Things that can be in the same state
        pooled = dace.define_local(A.shape, A.dtype)

        for i in range(5):
            pooled << A

            if i == 1:
                B += 1

            B[:] = pooled

        return B

    sdfg = tester.to_sdfg(simplify=False)
    for aname, arr in sdfg.arrays.items():
        if aname == "pooled":
            arr.storage = dace.StorageType.GPU_Global
            arr.pool = True
    for me, _ in sdfg.all_nodes_recursive():
        if isinstance(me, dace.nodes.MapEntry):
            me.schedule = dace.ScheduleType.GPU_Device

    code = sdfg.generate_code()[0].clean_code
    assert code.count(f"{common.get_gpu_backend()}MallocAsync") == 1
    assert count_frees_on_stream_zero(code, "pooled") == 1

    # Test code
    import cupy as cp

    a = cp.random.rand(20)
    b = cp.random.rand(20)
    b_expected = cp.copy(a)
    sdfg(a, b)
    assert cp.allclose(a, b_expected)
    assert cp.allclose(b, b_expected)


@pytest.mark.gpu
@pytest.mark.parametrize("cnd", (0, 1))
def test_memory_pool_if_states(cnd):
    N = 20
    sdfg = dace.SDFG("test_memory_pool_if_states")
    sdfg.add_symbol("cnd", stype=dace.int32)

    A, A_desc = sdfg.add_array("A", shape=[N], dtype=dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    tmp, tmp_desc = sdfg.add_temp_transient_like(A_desc)
    tmp_desc.pool = True

    entry_state = sdfg.add_state("entry", is_start_block=True)
    exit_state = sdfg.add_state("exit")

    tstate = sdfg.add_state("true_branch")
    sdfg.add_edge(entry_state, tstate, dace.InterstateEdge(condition="Eq(cnd, 0)"))
    sdfg.add_edge(tstate, exit_state, dace.InterstateEdge())

    fstate = sdfg.add_state("false_branch")
    sdfg.add_edge(entry_state, fstate, dace.InterstateEdge(condition="Ne(cnd, 0)"))
    sdfg.add_edge(fstate, exit_state, dace.InterstateEdge())

    tmp_node = tstate.add_access(tmp)
    tstate.add_mapped_tasklet(
        "write_zero",
        map_ranges=dict(i=f"0:{N}"),
        inputs={},
        outputs={"_val": dace.Memlet(data=tmp, subset="i")},
        output_nodes={tmp: tmp_node},
        code="_val = 0.0",
        external_edges=True,
    )
    tstate.add_nedge(tmp_node, tstate.add_access(A), sdfg.make_array_memlet(A))

    fstate.add_mapped_tasklet(
        "write_cond",
        map_ranges=dict(i=f"0:{N}"),
        inputs={},
        outputs={"_val": dace.Memlet(data=A, subset="i")},
        code="_val = dace.float64(cnd)",
        external_edges=True,
    )

    sdfg.validate()
    code = sdfg.generate_code()[0].clean_code
    assert code.count(f"{common.get_gpu_backend()}MallocAsync") == 1
    assert count_frees_on_stream_zero(code, tmp) == 1

    # Test code
    import cupy as cp

    a = cp.random.rand(N)
    a_expected = cp.full(N, cnd, dtype=cp.float64)
    sdfg(A=a, cnd=cnd)
    assert cp.allclose(a, a_expected)


def pooled_through_two_states(lifetime: dace.AllocationLifetime) -> dace.SDFG:
    """``A`` is copied to a pooled ``tmp`` and back in two states; a third state (map ``triple``) does not use it."""
    N = 20
    sdfg = dace.SDFG(f"pool_release_{lifetime.name.lower()}")
    sdfg.add_array("A", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    _, tmp_desc = sdfg.add_transient("tmp", [N], dace.float64, storage=dace.StorageType.GPU_Global, lifetime=lifetime)
    tmp_desc.pool = True
    stages = (
        ("fill", "A[i]", "tmp[i]", "_o = _i"),
        ("drain", "tmp[i]", "A[i]", "_o = _i + 1.0"),
        ("triple", "A[i]", "A[i]", "_o = _i * 3.0"),
    )
    previous = None
    for label, src, dst, code in stages:
        state = sdfg.add_state(label, is_start_block=previous is None)
        if previous is not None:
            sdfg.add_edge(previous, state, dace.InterstateEdge())
        state.add_mapped_tasklet(
            label,
            {"i": f"0:{N}"},
            {"_i": dace.Memlet(src)},
            code,
            {"_o": dace.Memlet(dst)},
            schedule=dace.ScheduleType.GPU_Device,
            external_edges=True,
        )
        previous = state
    return sdfg


# Reproducer (never remove): pooled global arrays had no release point, as a consumed iterator hid them, or were freed twice
# (#2259 review)
@pytest.mark.parametrize("lifetime", (dace.AllocationLifetime.Global, dace.AllocationLifetime.Persistent))
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_pooled_array_is_freed_once(implementation, lifetime):
    """A global pooled array is released right after its last use, and every pooled array exactly once: a
    persistent one outlives the call, so it is only freed on exit."""
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = "".join(obj.clean_code for obj in pooled_through_two_states(lifetime).generate_code())

    frees = [m.start() for m in re.finditer(r"(cuda|hip)Free(Async)?\((__state->__\d+_)?tmp\b", code)]
    assert len(frees) == 1, code
    launch = re.search(r"__dace_runkernel_triple\w*\(__state, A[,)]", code).start()
    if lifetime == dace.AllocationLifetime.Global:
        assert frees[0] < launch, "the global pooled array is released only after a state that no longer uses it"
    else:
        assert frees[0] > code.index("__dace_exit_"), "a persistent pooled array is released before exit"


# Reproducer (never remove): a pooled array used by a single state in a loop was freed in every iteration (#2259 review)
@pytest.mark.parametrize("state_after_loop", (False, True))
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_memory_pool_single_state_loop(implementation, state_after_loop):
    """The array is allocated once before the loop, so the release belongs behind the loop."""
    N = 20
    sdfg = dace.SDFG(f"memory_pool_single_state_loop_{state_after_loop}")
    sdfg.add_array("A", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    _, pooled_desc = sdfg.add_transient(
        "pooled", [N], dace.float64, storage=dace.StorageType.GPU_Global, lifetime=dace.AllocationLifetime.Global
    )
    pooled_desc.pool = True
    loop = LoopRegion("loop", "i < 5", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    pooled = state.add_access("pooled")
    state.add_mapped_tasklet(
        "write",
        dict(j=f"0:{N}"),
        {},
        "o = i",
        {"o": dace.Memlet("pooled[j]")},
        schedule=dace.ScheduleType.GPU_Device,
        output_nodes={"pooled": pooled},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "read",
        dict(j=f"0:{N}"),
        {"v": dace.Memlet("pooled[j]")},
        "o = v",
        {"o": dace.Memlet("A[j]")},
        schedule=dace.ScheduleType.GPU_Device,
        input_nodes={"pooled": pooled},
        external_edges=True,
    )
    if state_after_loop:
        sdfg.add_state_after(loop, "after")

    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = sdfg.generate_code()[0].clean_code
    assert code.count("MallocAsync") == 1
    frees = [m.start() for m in re.finditer(r"Free(Async)?\(pooled\b", code)]
    assert len(frees) == 1, code
    loop_start = code.index("for (i = 0")
    depth = 0
    for loop_end in range(code.index("{", loop_start), len(code)):
        depth += {"{": 1, "}": -1}.get(code[loop_end], 0)
        if depth == 0:
            break
    assert code.index("MallocAsync") < loop_start < loop_end < frees[0]


# Reproducer (never remove): pooled memory was released with a free that does not wait for running kernels (#2259 review, F2)
def test_early_release_is_queued_on_the_stream():
    """The kernels that use the array may still run when the host releases it. Only a release on their stream waits."""
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="new"):
        sdfg = pooled_through_two_states(dace.AllocationLifetime.Global)
        code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert not re.search(rf"{common.get_gpu_backend()}Free\(tmp\)", code), code
    assert count_frees_on_stream_zero(code, "tmp") == 1, code


if __name__ == "__main__":
    test_memory_pool()
    test_memory_pool_state()
    test_memory_pool_tasklet()
    test_memory_pool_multistate()
    for cnd in [0, 1]:
        test_memory_pool_if_states(cnd)
    for generator in ["old", "new"]:
        for allocation_lifetime in [dace.AllocationLifetime.Global, dace.AllocationLifetime.Persistent]:
            test_pooled_array_is_freed_once(generator, allocation_lifetime)
        for state_after in [False, True]:
            test_memory_pool_single_state_loop(generator, state_after)
    test_early_release_is_queued_on_the_stream()
