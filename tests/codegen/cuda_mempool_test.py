# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import re

import pytest

import dace
from dace.codegen import common
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion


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
        arr.storage = dace.StorageType.GPU_Global(pool=True)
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
        arr.storage = dace.StorageType.GPU_Global(pool=True)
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
        arr.storage = dace.StorageType.GPU_Global(pool=True)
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
            arr.storage = dace.StorageType.GPU_Global(pool=True)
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
    tmp_desc.storage = dace.StorageType.GPU_Global(pool=True)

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
    tmp_desc.storage = dace.StorageType.GPU_Global(pool=True)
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


# Reproducer (never remove): pooled global arrays had no release point or were freed twice (#2259 review)
# Reproducer (never remove): pooled memory was released with a free that does not wait for running kernels (#2259 review, F2)
@pytest.mark.parametrize("lifetime", (dace.AllocationLifetime.Global, dace.AllocationLifetime.Persistent))
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_pooled_array_is_freed_once(implementation, lifetime):
    """A global pooled array is released right after its last use, and every pooled array exactly once: a
    persistent one outlives the call, so it is only freed on exit. The kernels that use a global array may still run
    when the host releases it, and only a release on their stream waits."""
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = "".join(obj.clean_code for obj in pooled_through_two_states(lifetime).generate_code())

    frees = [m.start() for m in re.finditer(r"(cuda|hip)Free(Async)?\((__state->__\d+_)?tmp\b", code)]
    assert len(frees) == 1, code
    launch = re.search(r"__dace_runkernel_triple\w*\(__state, A[,)]", code).start()
    if lifetime == dace.AllocationLifetime.Global:
        assert frees[0] < launch, "the global pooled array is released only after a state that no longer uses it"
        assert count_frees_on_stream_zero(code, "tmp") == 1, code
    else:
        assert frees[0] > code.index("__dace_exit_"), "a persistent pooled array is released before exit"


# Reproducer (never remove): the host waited for the kernels of each state that uses a pooled global array (#2259 review 8, D1)
def test_a_pooled_global_array_needs_no_wait_between_its_kernels():
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="old"):
        code = pooled_through_two_states(dace.AllocationLifetime.Global).generate_code()[0].clean_code
    calls = [code.index(f"__dace_runkernel_{kernel}", code.index("__program_")) for kernel in ("fill", "drain")]
    assert "StreamSynchronize" not in code[calls[0] : calls[1]]


# Reproducer (never remove): the instrumentation of a state that releases a pooled array ended twice (#2259 review 4, 1)
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_a_timed_state_that_releases_a_pooled_array_ends_once(implementation):
    sdfg = pooled_through_two_states(dace.AllocationLifetime.Global)
    for state in sdfg.states():
        state.instrument = dace.InstrumentationType.Timer
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = next(obj.clean_code for obj in sdfg.generate_code() if obj.title == "Frame")
    begins, ends = (re.findall(rf"auto (__dace_{when}\w*)", code) for when in ("tbegin", "tend"))
    assert begins and len(ends) == len(set(ends)) == len(begins)


def add_pooled_kernels(state: dace.SDFGState) -> None:
    """``pooled[j] = j`` and ``A[j] = pooled[j]``, in one kernel each."""
    pooled = state.add_access("pooled")
    for name, inputs, code, output, nodes in (
        ("write", {}, "o = j", "pooled[j]", {"output_nodes": {"pooled": pooled}}),
        ("read", {"v": dace.Memlet("pooled[j]")}, "o = v", "A[j]", {"input_nodes": {"pooled": pooled}}),
    ):
        state.add_mapped_tasklet(
            name,
            dict(j="0:20"),
            inputs,
            code,
            {"o": dace.Memlet(output)},
            schedule=dace.ScheduleType.GPU_Device,
            external_edges=True,
            **nodes,
        )


def block_end(code: str, header: str) -> int:
    """The position of the brace that closes the block after the first match of ``header``."""
    match = re.search(header, code)
    assert match, f"{header!r} was not emitted, so this test is anchored on nothing"
    depth = 0
    for position in range(code.index("{", match.start()), len(code)):
        depth += {"{": 1, "}": -1}.get(code[position], 0)
        if depth == 0:
            return position
    raise ValueError(f"the block after {header!r} is not closed")


def add_program_long_pooled_array(sdfg: dace.SDFG) -> None:
    _, desc = sdfg.add_transient(
        "pooled", [20], dace.float64, storage=dace.StorageType.GPU_Global, lifetime=dace.AllocationLifetime.Global
    )
    desc.storage = dace.StorageType.GPU_Global(pool=True)


def assert_allocated_and_released_around(sdfg: dace.SDFG, header: str, implementation: str) -> None:
    """``pooled`` is allocated once before the block after ``header``, and released once after it."""
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = sdfg.generate_code()[0].clean_code
    allocations = [m.start() for m in re.finditer(r"MallocAsync\(", code)]
    releases = [m.start() for m in re.finditer(r"Free(Async)?\((__state->)?\w*pooled\b", code)]
    assert len(allocations) == 1 and len(releases) == 1, code
    assert allocations[0] < re.search(header, code).start() and releases[0] > block_end(code, header), code


# Reproducer (never remove): a pooled array used by a single state in a loop was freed in every iteration (#2259 review)
@pytest.mark.parametrize("state_after_loop", (False, True))
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_pooled_array_of_a_single_state_in_a_loop(implementation, state_after_loop):
    """The program allocates the array once, before the loop, also if the loop is the last block."""
    sdfg = dace.SDFG(f"pooled_in_a_loop_{state_after_loop}")
    sdfg.add_array("A", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    add_program_long_pooled_array(sdfg)
    loop = LoopRegion("loop", "k < 3", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    add_pooled_kernels(loop.add_state("use", is_start_block=True))
    if state_after_loop:
        sdfg.add_state_after(loop, "after")

    assert_allocated_and_released_around(sdfg, r"for \(k = 0", implementation)


# Reproducer (never remove): a pooled array of a nested SDFG was freed in every iteration of the host loop that calls it (#2259 review)
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_pooled_array_of_a_nested_sdfg_in_a_host_loop(implementation):
    """The program allocates the array once, before the loop. A release in the nested SDFG leaves freed memory to the
    second iteration."""
    sdfg = dace.SDFG("pooled_in_a_looped_nested_sdfg")
    inner = dace.SDFG("inner")
    for owner in (sdfg, inner):
        owner.add_array("A", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    add_program_long_pooled_array(inner)
    add_pooled_kernels(inner.add_state("use"))
    loop = LoopRegion("loop", "k < 3", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=True)
    call = loop.add_state("call", is_start_block=True)
    node = call.add_nested_sdfg(inner, {}, {"A"})
    call.add_edge(node, "A", call.add_write("A"), None, dace.Memlet("A[0:20]"))

    assert_allocated_and_released_around(sdfg, r"for \(k = 0", implementation)


# Reproducer (never remove): a pooled array used only in a branch was never freed if a call skips the branch (#2259 review)
@pytest.mark.parametrize("implementation", ("old", "new"))
def test_pooled_array_of_a_skipped_branch(implementation):
    """The program allocates the array in every call, so a release in the branch leaks it when the branch is skipped."""
    sdfg = dace.SDFG("pooled_in_a_branch")
    sdfg.add_symbol("flag", dace.int32)
    sdfg.add_array("A", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    add_program_long_pooled_array(sdfg)
    choice = ConditionalBlock("choice")
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    choice.add_branch(dace.properties.CodeBlock("flag > 0"), branch)
    sdfg.add_node(choice, is_start_block=True)
    add_pooled_kernels(branch.add_state("use", is_start_block=True))

    assert_allocated_and_released_around(sdfg, r"if \(+flag > 0", implementation)


if __name__ == "__main__":
    # These need no GPU
    for codegen in ("old", "new"):
        for allocation_lifetime in (dace.AllocationLifetime.Global, dace.AllocationLifetime.Persistent):
            test_pooled_array_is_freed_once(codegen, allocation_lifetime)
        for state_after in (False, True):
            test_pooled_array_of_a_single_state_in_a_loop(codegen, state_after)
        test_pooled_array_of_a_nested_sdfg_in_a_host_loop(codegen)
        test_pooled_array_of_a_skipped_branch(codegen)
    test_a_pooled_global_array_needs_no_wait_between_its_kernels()
    test_memory_pool()
    test_memory_pool_state()
    test_memory_pool_tasklet()
    test_memory_pool_multistate()
    for branch_condition in (0, 1):
        test_memory_pool_if_states(branch_condition)
    for generator in ("old", "new"):
        test_a_timed_state_that_releases_a_pooled_array_ends_once(generator)
