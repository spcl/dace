# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import re

import pytest

import dace
from dace.codegen import common
from dace.codegen.targets.cuda import CUDACodeGen, compute_pool_release
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion


def count_frees_on_stream_zero(code: str, name: str) -> int:
    """``<backend>FreeAsync`` calls of ``name``, plain or as a Persistent state field, on stream 0, spelled any way the
    two codegens name it: their stream 0, or ``nullptr`` -- the default stream every stream is under
    ``max_concurrent_streams = -1``."""
    return len(
        re.findall(
            rf"{common.get_gpu_backend()}FreeAsync\((?:__state->__\d+_)?{name}, (?:__state->gpu_context->streams\[0\]|gpu_stream0|nullptr)",
            code,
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
    tmp_desc.storage = tmp_desc.storage.replace(pool=True)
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


@pytest.mark.parametrize("lifetime", (dace.AllocationLifetime.Global, dace.AllocationLifetime.Persistent))
@pytest.mark.parametrize("implementation", ("legacy", "experimental"))
def test_pooled_array_is_freed_once(lifetime, implementation):
    """A global pooled array is released right after its last use, and every pooled array exactly once: a
    persistent one outlives the call, so it is only freed on exit."""
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = "".join(obj.clean_code for obj in pooled_through_two_states(lifetime).generate_code())

    frees = [m.start() for m in re.finditer(r"(cuda|hip)Free(Async)?\((__state->__\d+_)?tmp\b", code)]
    assert len(frees) == 1, code
    launch = re.search(r"__dace_runkernel_\w*triple\w*\(__state, A[,)]", code).start()
    if lifetime == dace.AllocationLifetime.Global:
        assert frees[0] < launch, "the global pooled array is released only after a state that no longer uses it"
    else:
        assert frees[0] > code.index("__dace_exit_"), "a persistent pooled array is released before exit"


# Reproducer (never remove): a pooled array was released by gpuFree while its kernels could still run (gpu-codegen review F2, cf795bd247)
@pytest.mark.parametrize("implementation", ("legacy", "experimental"))
def test_early_release_is_queued_on_the_stream(implementation):
    """A pooled array is released while the kernels that use it may still run, which only a release on their stream
    waits for."""
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        sdfg = pooled_through_two_states(dace.AllocationLifetime.Global)
        code = "".join(obj.clean_code for obj in sdfg.generate_code())
    backend = common.get_gpu_backend()
    assert not re.search(rf"{backend}Free\(tmp\)", code), code
    assert count_frees_on_stream_zero(code, "tmp") == 1, code


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", ("legacy", "experimental"))
def test_memory_pool_setup_leaves_the_program_names_free(implementation):
    """The pool setup in the GPU init function shares its scope with the program's symbols: a parameter named
    ``threshold`` or ``mempool`` must not be redeclared there (cp2k_density_matrix_trs4's ``threshold``)."""
    sdfg = dace.SDFG("mempool_names")
    sdfg.add_array("A", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("tmp", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.arrays["tmp"].storage = sdfg.arrays["tmp"].storage.replace(pool=True)
    sdfg.add_symbol("threshold", dace.int64)
    sdfg.add_symbol("mempool", dace.int64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "fill",
        {"i": "0:20"},
        {},
        "t = threshold + mempool",
        {"t": dace.Memlet("tmp[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    tmp = next(n for n in state.data_nodes() if n.data == "tmp")
    state.add_nedge(tmp, state.add_write("A"), dace.Memlet("A[0:20]"))

    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        gpu_code = "\n".join(c.clean_code for c in sdfg.generate_code())
    assert "MemPoolSetAttribute" in gpu_code
    assert not re.search(r"\b(?:uint64_t|\w+MemPool_t)\s+(?:threshold|mempool)\b", gpu_code)


@pytest.mark.parametrize("implementation", ("legacy", "experimental"))
def test_a_pooled_array_used_in_a_loop_is_not_released_inside_it(implementation):
    """A program-long pooled array allocated once and used in every iteration of a loop must outlive the loop:
    released at the end of the body, the next iteration writes into freed memory the pool hands out again
    (cloudsc on the GPU at M, wrong from level 68 down)."""
    sdfg = dace.SDFG("pool_in_loop")
    sdfg.add_array("A", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient(
        "tmp", [20], dace.float64, storage=dace.StorageType.GPU_Global, lifetime=dace.AllocationLifetime.Global
    )
    sdfg.arrays["tmp"].storage = sdfg.arrays["tmp"].storage.replace(pool=True)
    start = sdfg.add_state("start", is_start_block=True)
    loop = LoopRegion("sweep", "k < 5", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    body.add_mapped_tasklet(
        "inc",
        {"i": "0:20"},
        {"a": dace.Memlet("A[i]")},
        "t = a + 1",
        {"t": dace.Memlet("tmp[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    tmp = next(n for n in body.data_nodes() if n.data == "tmp")
    body.add_nedge(tmp, body.add_write("A"), dace.Memlet("A[0:20]"))
    sdfg.add_state_after(loop, "done")

    if implementation == "legacy":
        codegen = CUDACodeGen.__new__(CUDACodeGen)
        codegen.pool_release = {}
        codegen.pool_released_early = set()
        codegen.has_pool = False
        codegen._compute_pool_release(sdfg)
        release = codegen.pool_release
        assert codegen.pool_released_early == set(release)
    else:
        release = {}
        compute_pool_release(sdfg, release)
    state, _ = release.get((sdfg, "tmp"), (None, None))  # without an entry it is freed at the end of its lifetime
    assert state is not body, "released at the end of the loop body, so every later iteration uses freed memory"


# Reproducer (never remove): a pooled array in pinned host memory was released by gpuFree and by gpuFreeHost (#2259 review)
@pytest.mark.parametrize("implementation", ("legacy", "experimental"))
def test_a_pinned_array_is_not_released_to_the_pool(implementation):
    sdfg = pooled_through_two_states(dace.AllocationLifetime.Global)
    sdfg.arrays["tmp"].storage = dace.StorageType.CPU_Pinned
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert re.findall(r"(?:cuda|hip)Free(\w*)\(tmp\b", code) == ["Host"], code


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
    desc.storage = desc.storage.replace(pool=True)


def allocation_and_release(code: str) -> tuple[int, int]:
    """The positions of the only allocation and the only release of ``pooled``."""
    allocations = [m.start() for m in re.finditer(r"MallocAsync\(", code)]
    releases = [m.start() for m in re.finditer(r"Free(Async)?\(\(?(__state->)?\w*pooled\b", code)]
    assert len(allocations) == 1 and len(releases) == 1, code
    return allocations[0], releases[0]


# Reproducer (never remove): a pooled array used in a loop that ends the SDFG was never freed by the legacy generator (#2259 review)
@pytest.mark.parametrize("state_after_loop", (False, True))
@pytest.mark.parametrize("implementation", ("legacy", "experimental"))
def test_memory_pool_single_state_loop(state_after_loop, implementation):
    """The array is allocated once before the loop, so the release belongs behind the loop."""
    sdfg = dace.SDFG(f"memory_pool_single_state_loop_{state_after_loop}")
    sdfg.add_array("A", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    add_program_long_pooled_array(sdfg)
    loop = LoopRegion("loop", "i < 5", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    add_pooled_kernels(loop.add_state("body", is_start_block=True))
    if state_after_loop:
        sdfg.add_state_after(loop, "after")

    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = sdfg.generate_code()[0].clean_code
    allocation, release = allocation_and_release(code)
    header = r"for \((?:int )?i = 0"
    assert allocation < re.search(header, code).start() and release > block_end(code, header), code


# Reproducer (never remove): the legacy generator released a pooled array that no node reads by gpuFree, while the kernel
# that fills it could still run (#2259 review)
@pytest.mark.parametrize("implementation", ("legacy", "experimental"))
def test_an_array_without_readers_is_released_on_the_stream(implementation):
    sdfg = dace.SDFG("pooled_without_readers")
    add_program_long_pooled_array(sdfg)
    sdfg.add_state().add_mapped_tasklet(
        "write",
        dict(j="0:20"),
        {},
        "o = j",
        {"o": dace.Memlet("pooled[j]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = sdfg.generate_code()[0].clean_code
    assert count_frees_on_stream_zero(code, "pooled") == 1, code


# Reproducer (never remove): a pooled array of a nested SDFG was freed in every iteration of the host loop that calls it (#2259 review)
@pytest.mark.parametrize("implementation", ("legacy", "experimental"))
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

    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = sdfg.generate_code()[0].clean_code
    allocation, release = allocation_and_release(code)
    header = r"for \((?:int )?k = 0"
    assert allocation < re.search(header, code).start() and release > block_end(code, header), code


# Reproducer (never remove): a pooled array used only in a branch was never freed if a call skips the branch (#2259 review)
@pytest.mark.parametrize("implementation", ("legacy", "experimental"))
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

    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = sdfg.generate_code()[0].clean_code
    allocation, release = allocation_and_release(code)
    header = r"if \(+flag > 0"
    assert allocation < re.search(header, code).start() and release > block_end(code, header), code


if __name__ == "__main__":
    for implementation in ("legacy", "experimental"):
        test_a_pooled_array_used_in_a_loop_is_not_released_inside_it(implementation)
        test_memory_pool_setup_leaves_the_program_names_free(implementation)
        test_early_release_is_queued_on_the_stream(implementation)
        test_a_pinned_array_is_not_released_to_the_pool(implementation)
        test_an_array_without_readers_is_released_on_the_stream(implementation)
        test_pooled_array_of_a_nested_sdfg_in_a_host_loop(implementation)
        test_pooled_array_of_a_skipped_branch(implementation)
        for state_after in [False, True]:
            test_memory_pool_single_state_loop(state_after, implementation)
        for lifetime in [dace.AllocationLifetime.Global, dace.AllocationLifetime.Persistent]:
            test_pooled_array_is_freed_once(lifetime, implementation)
    test_memory_pool()
    test_memory_pool_state()
    test_memory_pool_tasklet()
    test_memory_pool_multistate()
    for cnd in [0, 1]:
        test_memory_pool_if_states(cnd)
