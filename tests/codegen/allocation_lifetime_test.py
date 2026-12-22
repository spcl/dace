# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests different allocation lifetimes."""

import re

import numpy as np
import pytest

import dace
from dace.codegen.targets import framecode
from dace.codegen.targets.cpu import _use_aligned_operator_new
from dace.sdfg import infer_types
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, FunctionCallRegion, LoopRegion


def _count_heap_allocs(code: str, ctype: str) -> int:
    # The transients in these tests use the default alignment; consult the active
    # cpp_standard: C++ >= 17 emits the aligned form
    # ``dace::aligned_new_array<type>(...)``, earlier standards the plain form.
    # (Match whitespace loosely: the generator emits ``new  <type> [n]``.)
    probe = dace.data.Array(dace.float64, [1])
    if _use_aligned_operator_new(probe):
        return code.count(f"dace::aligned_new_array<{ctype}>(")
    return len(re.findall(rf"new\s+{ctype}\b", code))


N = dace.symbol("N")


def _test_determine_alloc(lifetime: dace.AllocationLifetime, unused: bool = False) -> dace.SDFG:
    """Creates an SDFG playground for determining allocation."""
    sdfg = dace.SDFG("lifetimetest")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("unused", [N], dace.float64, lifetime=lifetime)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i="0:N"))

    #########################################################################
    nsdfg = dace.SDFG("nested")
    nsdfg.add_array("A", [N], dace.float64)
    nsdfg.add_array("B", [N], dace.float64)
    nsdfg.add_transient("tmp", [N], dace.float64, dace.StorageType.GPU_Global, lifetime=lifetime)
    nsdfg.add_transient("tmp2", [1], dace.float64, dace.StorageType.Register, lifetime=lifetime)
    nstate = nsdfg.add_state()
    ime, imx = nstate.add_map("m2", dict(i="0:20"), schedule=dace.ScheduleType.GPU_Device)
    t1 = nstate.add_access("tmp")
    t2 = nstate.add_access("tmp2")
    nstate.add_nedge(t1, t2, dace.Memlet("tmp[0]"))
    nstate.add_memlet_path(nstate.add_read("A"), ime, t1, memlet=dace.Memlet("A[i]"))
    nstate.add_memlet_path(t2, imx, nstate.add_write("B"), memlet=dace.Memlet("B[0]", wcr="lambda a,b: a+b"))
    #########################################################################
    nsdfg_node = state.add_nested_sdfg(nsdfg, {"A"}, {"B"})
    state.add_memlet_path(state.add_read("A"), me, nsdfg_node, dst_conn="A", memlet=dace.Memlet("A[0:N]"))
    state.add_memlet_path(nsdfg_node, mx, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:N]"))

    # Set default storage/schedule types in SDFG
    infer_types.set_default_schedule_and_storage_types(sdfg, None)

    return sdfg, (sdfg, state, me, nsdfg, nstate, ime)


def _check_alloc(id, name, codegen, scope):
    # for cfg_id, _, node in codegen.to_allocate[scope]:
    #     if id == cfg_id and name == node.data:
    #         return True
    for sdfg, _, node, _, _, _ in codegen.to_allocate[scope]:
        if sdfg.cfg_id == id and name == node.data:
            return True
    return False


def test_determine_alloc_scope():
    sdfg, scopes = _test_determine_alloc(dace.AllocationLifetime.Scope)
    codegen = framecode.DaCeCodeGenerator(sdfg)
    codegen.determine_allocation_lifetime(sdfg)

    # tmp cannot be allocated within the inner scope because it is GPU_Global
    assert _check_alloc(1, "tmp", codegen, scopes[-2])
    assert _check_alloc(1, "tmp2", codegen, scopes[-1])


def test_determine_alloc_state():
    sdfg, scopes = _test_determine_alloc(dace.AllocationLifetime.State, unused=True)
    codegen = framecode.DaCeCodeGenerator(sdfg)
    codegen.determine_allocation_lifetime(sdfg)

    # Ensure that unused transients are not allocated
    assert not any("__0_unused" in field for field in codegen.statestruct)

    assert _check_alloc(1, "tmp", codegen, scopes[-2])
    assert _check_alloc(1, "tmp2", codegen, scopes[-2])


def test_determine_alloc_sdfg():
    sdfg, scopes = _test_determine_alloc(dace.AllocationLifetime.SDFG)
    codegen = framecode.DaCeCodeGenerator(sdfg)
    codegen.determine_allocation_lifetime(sdfg)

    assert _check_alloc(1, "tmp", codegen, scopes[-3])
    assert _check_alloc(1, "tmp2", codegen, scopes[-3])


def test_determine_alloc_global():
    sdfg, scopes = _test_determine_alloc(dace.AllocationLifetime.Global)
    codegen = framecode.DaCeCodeGenerator(sdfg)
    codegen.determine_allocation_lifetime(sdfg)
    assert any("__1_tmp" in field for field in codegen.statestruct)
    assert any("__1_tmp2" in field for field in codegen.statestruct)
    assert _check_alloc(1, "tmp", codegen, sdfg)
    assert _check_alloc(1, "tmp2", codegen, sdfg)


@pytest.mark.gpu
def test_persistent_gpu_copy_regression():

    sdfg = dace.SDFG("copynd")
    state = sdfg.add_state()

    nsdfg = dace.SDFG("copynd_nsdfg")
    nstate = nsdfg.add_state()

    sdfg.add_array("input", [2, 2], dace.float64)
    sdfg.add_array(
        "input_gpu",
        [2, 2],
        dace.float64,
        transient=True,
        storage=dace.StorageType.GPU_Global,
        lifetime=dace.AllocationLifetime.Persistent,
    )
    sdfg.add_array("__return", [2, 2], dace.float64)

    nsdfg.add_array(
        "ninput", [2, 2], dace.float64, storage=dace.StorageType.GPU_Global, lifetime=dace.AllocationLifetime.Persistent
    )
    nsdfg.add_array(
        "transient_heap",
        [2, 2],
        dace.float64,
        transient=True,
        storage=dace.StorageType.CPU_Heap,
        lifetime=dace.AllocationLifetime.Persistent,
    )
    nsdfg.add_array(
        "noutput",
        [2, 2],
        dace.float64,
        storage=dace.dtypes.StorageType.CPU_Heap,
        lifetime=dace.AllocationLifetime.Persistent,
    )

    a_trans = nstate.add_access("transient_heap")
    nstate.add_edge(nstate.add_read("ninput"), None, a_trans, None, nsdfg.make_array_memlet("transient_heap"))
    nstate.add_edge(a_trans, None, nstate.add_write("noutput"), None, nsdfg.make_array_memlet("transient_heap"))

    a_gpu = state.add_read("input_gpu")
    nsdfg_node = state.add_nested_sdfg(nsdfg, {"ninput"}, {"noutput"})
    wR = state.add_write("__return")

    state.add_edge(state.add_read("input"), None, a_gpu, None, sdfg.make_array_memlet("input"))
    state.add_edge(a_gpu, None, nsdfg_node, "ninput", sdfg.make_array_memlet("input_gpu"))
    state.add_edge(nsdfg_node, "noutput", wR, None, sdfg.make_array_memlet("__return"))
    result = sdfg(input=np.ones((2, 2), dtype=np.float64))
    assert np.all(result == np.ones((2, 2)))


@pytest.mark.gpu
def test_persistent_gpu_transpose_regression():

    @dace.program
    def test_persistent_transpose(A: dace.float64[5, 3]):
        return np.transpose(A)

    sdfg = test_persistent_transpose.to_sdfg()

    sdfg.expand_library_nodes()
    sdfg.simplify()
    sdfg.apply_gpu_transformations()

    for _, _, arr in sdfg.arrays_recursive():
        if arr.transient and arr.storage == dace.StorageType.GPU_Global:
            arr.lifetime = dace.AllocationLifetime.Persistent
    A = np.random.rand(5, 3)
    result = sdfg(A=A)
    assert np.allclose(np.transpose(A), result)


@pytest.mark.gpu
@pytest.mark.parametrize("lifetime", ("SDFG", "Persistent", "Global"))
def test_pinned_host_memory(lifetime: dace.AllocationLifetime) -> None:
    """A kernel reads pinned host memory, which the state struct declares as ``__restrict__`` if it outlives a call."""
    sdfg = dace.SDFG(f"pinned_host_memory_{lifetime.lower()}")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_transient(
        "pinned",
        [20],
        dace.float64,
        storage=dace.StorageType.CPU_Pinned,
        lifetime=dace.AllocationLifetime[lifetime],
    )
    sdfg.add_transient("device", [20], dace.float64, storage=dace.StorageType.GPU_Global)
    copy_in = sdfg.add_state("copy_in", is_start_block=True)
    copy_in.add_nedge(copy_in.add_read("A"), copy_in.add_write("pinned"), dace.Memlet("A[0:20]"))
    compute = sdfg.add_state_after(copy_in, "compute")
    compute.add_mapped_tasklet(
        "add_one",
        {"i": "0:20"},
        {"a": dace.Memlet("pinned[i]")},
        "b = a + 1",
        {"b": dace.Memlet("device[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    copy_out = sdfg.add_state_after(compute, "copy_out")
    copy_out.add_nedge(copy_out.add_read("device"), copy_out.add_write("B"), dace.Memlet("device[0:20]"))

    csdfg = sdfg.compile()
    for _ in range(2):
        A = np.random.rand(20)
        B = np.zeros(20)
        csdfg(A=A, B=B)
        assert np.allclose(B, A + 1)


def test_alloc_persistent_register():
    """Tries to allocate persistent register array. Should fail."""

    @dace.program
    def lifetimetest(input: dace.float64[N]):
        tmp = dace.ndarray([1], input.dtype)
        return tmp + 1

    sdfg: dace.SDFG = lifetimetest.to_sdfg()
    sdfg.arrays["tmp"].storage = dace.StorageType.Register
    sdfg.arrays["tmp"].lifetime = dace.AllocationLifetime.Persistent

    try:
        sdfg.validate()
        raise AssertionError("SDFG should not be valid")
    except dace.sdfg.InvalidSDFGError:
        print("Exception caught, test passed")


def test_alloc_persistent():

    @dace.program
    def persistentmem(output: dace.int32[1]):
        tmp = dace.ndarray([1], output.dtype, lifetime=dace.AllocationLifetime.Persistent)
        if output[0] == 1:
            tmp[0] = 0
        else:
            tmp[0] += 3
            output[0] = tmp[0]

    # Repeatedly invoke program. Since memory is persistent, output is expected
    # to increase with each call
    csdfg = persistentmem.compile()
    value = np.ones([1], dtype=np.int32)
    csdfg(output=value)
    assert value[0] == 1
    value[0] = 2
    csdfg(output=value)
    assert value[0] == 3
    csdfg(output=value)
    assert value[0] == 6

    del csdfg


def test_alloc_persistent_threadlocal():

    @dace.program
    def persistentmem(output: dace.int32[2]):
        tmp = dace.ndarray(
            [2], output.dtype, storage=dace.StorageType.CPU_ThreadLocal, lifetime=dace.AllocationLifetime.Persistent
        )
        if output[0] == 1:
            for i in dace.map[0:2]:
                tmp[i] = i
        else:
            for i in dace.map[0:2]:
                tmp[i] += 3
                output[i] = tmp[i]

    # Repeatedly invoke program. Since memory is persistent, output is expected
    # to increase with each call
    csdfg = persistentmem.compile()
    value = np.ones([2], dtype=np.int32)
    csdfg(output=value)
    assert value[0] == 1
    assert value[1] == 1
    value[0] = 4
    value[1] = 2
    csdfg(output=value)
    assert value[0] == 3
    assert value[1] == 4
    csdfg(output=value)
    assert value[0] == 6
    assert value[1] == 7

    del csdfg


def test_alloc_persistent_threadlocal_naming():

    @dace.program
    def nested1(A: dace.float64[2, 2], output: dace.float64[2, 2]):
        B = dace.ndarray(
            [2, 2], A.dtype, storage=dace.StorageType.CPU_ThreadLocal, lifetime=dace.AllocationLifetime.Persistent
        )
        B[:] = A
        output[:] = B

    def nested2(A: dace.float64[2, 2], output: dace.float64[2, 2]):
        B = dace.ndarray(
            [2, 2], A.dtype, storage=dace.StorageType.CPU_ThreadLocal, lifetime=dace.AllocationLifetime.Persistent
        )
        B[:] = A + 1
        output[:] = B

    @dace.program
    def persistent_names(A: dace.float64[2, 2], output: dace.float64[4, 2]):
        nested2(A, output[2:])
        nested1(A, output[:2])

    # Repeatedly invoke program. Since memory is persistent, output is expected
    # to increase with each call
    sdfg = persistent_names.to_sdfg(simplify=False)

    a = np.random.rand(2, 2)
    output = np.zeros((4, 2))
    sdfg(a, output)

    assert np.allclose(output[:2], a)
    assert np.allclose(output[2:], a + 1)


def test_alloc_multistate():
    i = dace.symbol("i")
    sdfg = dace.SDFG("multistate")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_transient("tmp", [i + 1], dace.float64)

    init = sdfg.add_state()
    end = sdfg.add_state()
    s2 = sdfg.add_state()
    sdfg.add_loop_state_machine(init, s2, end, "i", "0", "i < 5", "i + 1")

    s1 = sdfg.add_state_before(s2)

    ar = s1.add_read("A")
    tw = s1.add_write("tmp")
    s1.add_nedge(ar, tw, dace.Memlet("A[0:i+1]"))

    tr = s2.add_read("tmp")
    bw = s2.add_write("B")
    s2.add_nedge(tr, bw, dace.Memlet("tmp"))

    A = np.random.rand(20)
    B = np.random.rand(20)
    sdfg(A=A, B=B)
    assert np.allclose(A[:5], B[:5])


def test_nested_view_samename():

    @dace.program
    def incall(a, b):
        tmp = a.reshape([10, 2])
        tmp[:] += 1
        return tmp

    @dace.program
    def top(a: dace.float64[20]):
        tmp = dace.ndarray([20], dace.float64, lifetime=dace.AllocationLifetime.Persistent)
        return incall(a, tmp)

    sdfg = top.to_sdfg(simplify=False)

    a = np.random.rand(20)
    ref = a.copy()
    b = sdfg(a)
    assert np.allclose(b, ref.reshape(10, 2) + 1)


def test_nested_persistent():

    @dace.program
    def nestpers(a):
        tmp = np.ndarray([20], np.float64)
        tmp[:] = a + 1
        return tmp

    @dace.program
    def toppers(a: dace.float64[20]):
        return nestpers(a)

    sdfg = toppers.to_sdfg(simplify=False)
    for _, _, arr in sdfg.arrays_recursive():
        if arr.transient:
            arr.lifetime = dace.AllocationLifetime.Persistent

    a = np.random.rand(20)
    b = sdfg(a)
    assert np.allclose(b, a + 1)


def test_persistent_scalar():

    @dace.program
    def perscal(a: dace.float64[20]):
        tmp = dace.define_local_scalar(dace.float64, lifetime=dace.AllocationLifetime.Persistent)
        tmp[:] = a[1] + 1
        return tmp

    a = np.random.rand(20)
    b = perscal(a)
    assert np.allclose(b, a[1] + 1)


def test_persistent_scalar_in_map():

    @dace.program
    def perscal(a: dace.float64[20, 20]):
        tmp = dace.define_local_scalar(dace.int32, lifetime=dace.AllocationLifetime.Persistent)
        tmp2 = dace.define_local_scalar(dace.int32, lifetime=dace.AllocationLifetime.Persistent)
        tmp[:] = 1
        tmp2[:] = 2

        for i, j in dace.map[tmp : tmp + 1, tmp2 : tmp2 + 1]:
            with dace.tasklet:
                aa >> a[i, j]
                aa = 5

    a = np.random.rand(20, 20)
    perscal(a)
    assert np.allclose(a[1, 2], 5)


def test_persistent_array_access():

    @dace.program
    def perscal(a: dace.float64[20]):
        tmp = dace.define_local_scalar(dace.int32, lifetime=dace.AllocationLifetime.Persistent)
        tmp2 = dace.define_local_scalar(dace.int32, lifetime=dace.AllocationLifetime.Persistent)
        tmp[:] = 1
        tmp2[:] = 2

        with dace.tasklet:
            aa >> a[tmp + tmp2]
            aa = 5

    a = np.random.rand(20)
    perscal(a)
    assert np.allclose(a[3], 5)


def test_persistent_loop_bound():
    """
    Code originates from Issue #1550.
    Tests both ``for`` and OpenMP parallel ``for`` loop bounds with persistent storage.
    """
    N = dace.symbol("N", dace.int64)

    @dace.program(auto_optimize=True)
    def tester(L: dace.float64[N, N], index: dace.uint64, active_size: dace.uint64):
        for i in range(index, active_size - 1):
            L[i + 1][i] = 1.0

            for j in range(i, dace.int64(active_size - 1)):
                L[j + 1][i] = 2.0

    l = np.random.rand(10, 10)
    index = 2
    active_size = 7
    l_ref = np.copy(l)
    tester.f(l_ref, np.uint64(index), np.uint64(active_size))
    tester(l, np.uint64(index), np.uint64(active_size))

    assert np.allclose(l, l_ref)


def test_double_nested_persistent_write():
    sdfg = dace.SDFG("npw_inner")
    sdfg.add_array("pers", [20], dace.float64)
    state = sdfg.add_state()
    t = state.add_tasklet("doit", {}, {"o"}, "o = 1")
    state.add_edge(t, "o", state.add_write("pers"), None, dace.Memlet("pers[0]"))

    osdfg = dace.SDFG("npw")
    osdfg.add_transient("pers", [20], dace.float64, lifetime=dace.AllocationLifetime.Persistent)
    state = osdfg.add_state()
    me, mx = state.add_map("mapit", dict(i="0:20"))
    nsdfg = state.add_nested_sdfg(sdfg, {}, {"pers"})
    state.add_nedge(me, nsdfg, dace.Memlet())
    state.add_memlet_path(nsdfg, mx, state.add_write("pers"), src_conn="pers", memlet=dace.Memlet("pers[0:20]"))

    oosdfg = dace.SDFG("npw_outer")
    state = oosdfg.add_state()
    nsdfg = state.add_nested_sdfg(osdfg, {}, {})

    oosdfg.compile()


@pytest.mark.parametrize("mode", ("global", "singlevalue"))  # , 'multivalue'
def test_branched_allocation(mode):
    sdfg = dace.SDFG("test")
    sdfg.add_symbol("N", stype=dace.int32)
    sdfg.add_symbol("cnd", stype=dace.int32)
    sdfg.add_array("A", shape="N", dtype=dace.float32, transient=True)

    state_start = sdfg.add_state()
    state_condition = sdfg.add_state()
    state_br1 = sdfg.add_state()
    state_br1_1 = sdfg.add_state_after(state_br1)
    state_br2 = sdfg.add_state()
    state_br2_1 = sdfg.add_state_after(state_br2)
    state_merge = sdfg.add_state()

    if mode == "global":
        sdfg.add_edge(state_start, state_condition, dace.InterstateEdge())
        sdfg.add_edge(state_condition, state_br1, dace.InterstateEdge("cnd != 0"))
        sdfg.add_edge(state_condition, state_br2, dace.InterstateEdge("cnd == 0"))
    elif mode == "singlevalue":
        sdfg.add_edge(state_start, state_condition, dace.InterstateEdge(assignments=dict(N=2)))
        sdfg.add_edge(state_condition, state_br1, dace.InterstateEdge("cnd != 0"))
        sdfg.add_edge(state_condition, state_br2, dace.InterstateEdge("cnd == 0"))
    elif mode == "multivalue":
        sdfg.add_edge(state_start, state_condition, dace.InterstateEdge())
        sdfg.add_edge(state_condition, state_br1, dace.InterstateEdge("cnd != 0", dict(N=2)))
        sdfg.add_edge(state_condition, state_br2, dace.InterstateEdge("cnd == 0", dict(N=3)))

    sdfg.add_edge(state_br1_1, state_merge, dace.InterstateEdge())
    sdfg.add_edge(state_br2_1, state_merge, dace.InterstateEdge())

    tasklet1 = state_br1.add_tasklet(
        name="br1", inputs=[], outputs=["out"], code="out = 1;", language=dace.Language.CPP
    )
    tasklet2 = state_br2.add_tasklet(
        name="br2", inputs=[], outputs=["out"], code="out = 1;", language=dace.Language.CPP
    )

    arr_A = state_br1.add_write("A")
    memlet = dace.Memlet(expr="A[1]")
    state_br1.add_memlet_path(tasklet1, arr_A, src_conn="out", memlet=memlet)

    arr_A = state_br2.add_write("A")
    memlet = dace.Memlet(expr="A[1]")
    state_br2.add_memlet_path(tasklet2, arr_A, src_conn="out", memlet=memlet)

    state_br1_1.add_edge(
        state_br1_1.add_read("A"),
        None,
        state_br1_1.add_tasklet("nothing", {"inp"}, {}, "", side_effects=True),
        "inp",
        dace.Memlet("A[1]"),
    )
    state_br2_1.add_edge(
        state_br2_1.add_read("A"),
        None,
        state_br2_1.add_tasklet("nothing", {"inp"}, {}, "", side_effects=True),
        "inp",
        dace.Memlet("A[1]"),
    )

    # Make sure array is allocated once or twice, depending on the test
    code = sdfg.generate_code()[0].clean_code
    num_allocs = 2 if mode == "multivalue" else 1
    assert _count_heap_allocs(code, "float") == num_allocs
    assert len(re.findall(r"aligned_delete_array\(|delete\[\]", code)) == num_allocs

    sdfg.compile()


@pytest.mark.skip("Dynamic array resize is not yet supported")
def test_scope_multisize():
    """An array that needs to be allocated multiple times with different sizes."""
    sdfg = dace.SDFG("test")
    N = dace.symbol("N")
    sdfg.add_transient("A", [N], dace.float64)

    init = sdfg.add_state()
    state1 = sdfg.add_state()
    state2 = sdfg.add_state()
    sdfg.add_edge(init, state1, dace.InterstateEdge(assignments=dict(N=1)))
    sdfg.add_edge(state1, state2, dace.InterstateEdge(assignments=dict(N=2)))

    t = state1.add_tasklet("firstset", {}, {"o"}, "o = 5")
    w = state1.add_write("A")
    state1.add_edge(t, "o", w, None, dace.Memlet("A[0]"))

    t = state2.add_tasklet("secondset", {}, {"o"}, "o = 6")
    w = state2.add_access("A")
    state2.add_edge(t, "o", w, None, dace.Memlet("A[1]"))

    # Make sure array is allocated twice
    code = sdfg.generate_code()[0].clean_code
    assert _count_heap_allocs(code, "double") == 2
    assert len(re.findall(r"aligned_delete_array\(|delete\[\]", code)) == 2

    sdfg()


def test_multisize():
    """An array that needs to be allocated once, with runtime-dependent sizes."""
    sdfg = dace.SDFG("test")
    N = dace.symbol("N")
    sdfg.add_transient("A", [N], dace.float64)
    sdfg.add_array("__return", [1], dace.float64)
    sdfg.add_symbol("cond", dace.uint64)

    init = sdfg.add_state()
    state1 = sdfg.add_state()
    state2 = sdfg.add_state()
    cnvrg = sdfg.add_state()
    state21 = sdfg.add_state()
    state22 = sdfg.add_state()
    final = sdfg.add_state()
    sdfg.add_edge(init, state1, dace.InterstateEdge("cond == 1", assignments=dict(N=1)))
    sdfg.add_edge(init, state2, dace.InterstateEdge("cond != 1", assignments=dict(N=2)))
    sdfg.add_edge(state1, cnvrg, dace.InterstateEdge())
    sdfg.add_edge(state2, cnvrg, dace.InterstateEdge())
    sdfg.add_edge(cnvrg, state21, dace.InterstateEdge("cond == 0"))
    sdfg.add_edge(cnvrg, state22, dace.InterstateEdge("cond != 0"))
    sdfg.add_edge(state21, final, dace.InterstateEdge())
    sdfg.add_edge(state22, final, dace.InterstateEdge())

    t = state21.add_tasklet("firstset", {}, {"o"}, "o = 5")
    w = state21.add_write("A")
    state21.add_edge(t, "o", w, None, dace.Memlet("A[0]"))

    t = state22.add_tasklet("secondset", {}, {"o"}, "o = 6")
    w = state22.add_access("A")
    state22.add_edge(t, "o", w, None, dace.Memlet("A[0]"))

    r = final.add_read("A")
    t = final.add_tasklet("writeout", {"a"}, {"b"}, "b = a")
    w = final.add_write("__return")
    final.add_edge(r, None, t, "a", dace.Memlet("A[0]"))
    final.add_edge(t, "b", w, None, dace.Memlet("__return[0]"))

    # Make sure array is allocated once
    code = sdfg.generate_code()[0].clean_code
    assert _count_heap_allocs(code, "double") == 1
    assert len(re.findall(r"aligned_delete_array\(|delete\[\]", code)) == 1

    res1 = sdfg(cond=np.uint64(0))
    res2 = sdfg(cond=np.uint64(1))

    assert np.allclose(res1, 5)
    assert np.allclose(res2, 6)


def test_a_view_does_not_reallocate_the_array_it_views():
    """A view in a later state reads the transient the frame allocated in an earlier state, not a fresh buffer.

    A transient sized by a loop variable is allocated in the state that first uses it. ``defined_vars`` is scoped,
    so it no longer knows that allocation when a later state views the transient; the frame's declaration does.
    """
    N = dace.symbol("N", dtype=dace.int64)
    i = dace.symbol("i", dtype=dace.int64)

    sdfg = dace.SDFG("view_realloc")
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_transient("t", [i + 1], dace.float64)
    sdfg.add_view("tv", [i + 1], dace.float64)

    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)

    fill = loop.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet(
        "fill",
        {"j": "0:i + 1"},
        {"x": dace.Memlet("a[i, j]")},
        "o = x",
        {"o": dace.Memlet("t[j]")},
        external_edges=True,
    )

    use = loop.add_state_after(fill)
    tnode, vnode = use.add_access("t"), use.add_access("tv")
    use.add_edge(tnode, None, vnode, "views", dace.Memlet("t[0:i + 1]"))
    use.add_edge(vnode, None, use.add_access("out"), None, dace.Memlet("tv[0] -> [i]"))

    code = sdfg.generate_code()[0].clean_code
    allocations = _count_heap_allocs(code, "double")  # ``t`` is the only heap-allocated array
    assert allocations == 1, (
        f"'t' is allocated {allocations} times; the second one is the view's, "
        "and it throws away what the fill state wrote"
    )


def test_branch_local_transient_is_freed_in_its_branch():
    """``t``, sized by a symbol set in the SDFG, is used only in a branch, in a state and in a loop after it: it is
    allocated and freed inside that branch, never freed when the branch is skipped."""
    sdfg = dace.SDFG("branch_local_transient")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("N", [1], dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("t", ["n"], dace.float64, transient=True)
    first = sdfg.add_state("first", is_start_block=True)
    branches = ConditionalBlock("branches")
    sdfg.add_node(branches)
    sdfg.add_edge(first, branches, dace.InterstateEdge(assignments={"n": "N[0]"}))
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    branches.add_branch(dace.properties.CodeBlock("A[1] > 0"), arm)
    write = arm.add_state("write", is_start_block=True)
    write.add_mapped_tasklet("fill", {"i": "0:n"}, {}, "o = i", {"o": dace.Memlet("t[i]")}, external_edges=True)
    loop = LoopRegion("loop", "k < 2", "k", "k = 0", "k = k + 1")
    arm.add_node(loop)
    arm.add_edge(write, loop, dace.InterstateEdge())
    read = loop.add_state("read", is_start_block=True)
    tasklet = read.add_tasklet("acc", {"a", "b"}, {"o"}, "o = a + b")
    read.add_edge(read.add_read("t"), None, tasklet, "a", dace.Memlet("t[n - 1]"))
    read.add_edge(read.add_read("A"), None, tasklet, "b", dace.Memlet("A[3]"))
    read.add_edge(tasklet, "o", read.add_write("A"), None, dace.Memlet("A[3]"))
    sdfg.add_state_after(branches, "last")

    assert framecode.paired_allocation_blocks([write, read]) == (write, loop)
    for taken in (True, False):
        A = np.array([0.0, 1.0 if taken else -1.0, 0.0, 0.0])
        sdfg(A=A, N=np.array([3], dtype=np.int64))
        assert A[3] == (4.0 if taken else 0.0)


def test_a_transient_first_used_in_a_call_region_is_allocated_after_its_assignments():
    """``t`` is sized by ``n``, which a call region assigns before its first use there, and is read after the region:
    the allocation sits at that use, after the assignment, not at the entry of the region."""
    sdfg = dace.SDFG("call_region_allocation")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("N", [1], dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("t", ["n"], dace.float64, transient=True)
    call = FunctionCallRegion("call", sdfg=sdfg)
    sdfg.add_node(call, is_start_block=True)
    enter = call.add_state("enter", is_start_block=True)
    write = call.add_state("write")
    call.add_edge(enter, write, dace.InterstateEdge(assignments={"n": "N[0]"}))
    write.add_mapped_tasklet("fill", {"i": "0:n"}, {}, "o = i", {"o": dace.Memlet("t[i]")}, external_edges=True)
    read = sdfg.add_state_after(call, "read")
    read.add_nedge(read.add_read("t"), read.add_write("A"), dace.Memlet("t[n - 1]", other_subset="3"))

    assert framecode.paired_allocation_blocks([write, read]) == (write, read)
    A = np.zeros(4)
    sdfg(A=A, N=np.array([3], dtype=np.int64))
    assert A[3] == 2.0


def test_container_read_only_from_tasklet_code():
    """``t`` is read by the code of a tasklet in a later state, with no access node there."""
    sdfg = dace.SDFG("container_read_only_from_code")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    write = sdfg.add_state("write", is_start_block=True)
    tasklet = write.add_tasklet("w", {"a"}, {"o"}, "o = 2 * a")
    write.add_edge(write.add_read("A"), None, tasklet, "a", dace.Memlet("A[0]"))
    write.add_edge(tasklet, "o", write.add_write("t"), None, dace.Memlet("t[0]"))
    read = sdfg.add_state_after(write, "read")
    tasklet = read.add_tasklet("r", {}, {"o"}, "o = t + 1")
    read.add_edge(tasklet, "o", read.add_write("B"), None, dace.Memlet("B[0]"))
    B = np.zeros(1)
    sdfg(A=np.ones(1), B=B)
    assert B[0] == 3


def test_view_first_read_by_an_interstate_edge():
    """A view whose first use is an interstate edge is declared with the data it views."""
    sdfg = dace.SDFG("view_first_read_by_an_edge")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("buf", [8], dace.float64, transient=True)
    sdfg.add_view("v", [8], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_nedge(first.add_read("A"), first.add_write("buf"), dace.Memlet("A[0:8]"))
    second = sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"k": "v[0]"}))
    view = second.add_access("v")
    second.add_edge(second.add_read("buf"), None, view, "views", dace.Memlet("buf[0:8]"))
    second.add_nedge(view, second.add_write("A"), dace.Memlet("v[0:8]"))
    sdfg.generate_code()


def test_python_loop_varying_transient():
    """Loop-local dynamic transient sized by the loop variable allocates and frees inside the loop."""
    N = dace.symbol("N", positive=True)

    @dace.program
    def loop_varying(x: dace.float64[N], out: dace.float64[N]):
        for k in range(1, 4):
            tmp = np.empty((N + k,), dtype=np.float64)
            for i in range(N):
                tmp[i] = x[i] + float(k)
            for i in range(N):
                out[i] += tmp[N - 1 - i]

    x = np.arange(4, dtype=np.float64)
    out = np.zeros(4, dtype=np.float64)
    loop_varying(x, out)
    expected = sum(x[::-1] + k for k in range(1, 4))
    assert np.allclose(out, expected)


def test_python_branch_in_loop_transient():
    """Branch-local dynamic transient inside a loop allocates and frees inside the taken branch."""
    N = dace.symbol("N", positive=True)

    @dace.program
    def branch_in_loop(x: dace.float64[N], flags: dace.int32[4], out: dace.float64[N]):
        for k in range(4):
            if flags[k] > 0:
                n_k = flags[k]
                tmp = np.empty((n_k,), dtype=np.float64)
                for i in range(n_k):
                    tmp[i] = x[i] + float(k)
                for i in range(n_k):
                    out[i] += tmp[n_k - 1 - i]

    sdfg = branch_in_loop.to_sdfg(simplify=True)
    code = sdfg.generate_code()[0].clean_code
    if_pos = code.index("if ((flags")
    alloc_pos = code.index("tmp = dace::aligned_new_array")
    free_pos = code.index("aligned_delete_array(tmp")
    assert if_pos < alloc_pos < free_pos, code

    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    flags = np.array([0, 2, 0, 3], dtype=np.int32)
    out = np.zeros(4, dtype=np.float64)
    sdfg(x=x, flags=flags, out=out, N=4)
    expected = np.zeros(4, dtype=np.float64)
    for k, n_k in enumerate(flags):
        if n_k > 0:
            expected[:n_k] += (x[:n_k] + k)[::-1]
    assert np.allclose(out, expected)


def test_python_branch_sized_transient_after_if_else():
    """Dynamic transient sized by a variable set in both arms of an if/else allocates after the if/else."""
    N = dace.symbol("N", positive=True)

    @dace.program
    def branch_sized(flag: dace.int32, out: dace.float64[1]):
        if flag > 0:
            m = N
        else:
            m = N + 2
        buf = np.empty((m,), dtype=np.float64)
        for i in range(m):
            buf[i] = float(i)
        out[0] = buf[m - 1]

    sdfg = branch_sized.to_sdfg(simplify=True)
    for flag, expected in ((1, 3.0), (0, 5.0)):
        out = np.zeros(1, dtype=np.float64)
        sdfg(flag=np.int32(flag), out=out, N=4)
        assert out[0] == expected


def test_python_loop_counted_branch_transient():
    """Dynamic transient sized by a loop counter and used only in a branch allocates inside the branch."""
    N = dace.symbol("N", positive=True)

    @dace.program
    def counted_branch(x: dace.float64[N], out: dace.float64[1]):
        cnt = 0
        for i in range(N):
            if x[i] > 0.0:
                cnt = cnt + 1
        if cnt > 0:
            buf = np.empty((cnt,), dtype=np.float64)
            for i in range(cnt):
                buf[i] = float(i + 1)
            out[0] = buf[cnt - 1]
        else:
            out[0] = 0.0

    sdfg = counted_branch.to_sdfg(simplify=True)
    code = sdfg.generate_code()[0].clean_code
    assert code.index("if ((cnt > 0))") < code.index("buf = dace::aligned_new_array"), code

    for x, expected in ((np.array([-1.0, 2.0, -3.0, 4.0]), 2.0), (np.array([-1.0, -2.0, -3.0, -4.0]), 0.0)):
        out = np.zeros(1, dtype=np.float64)
        sdfg(x=x, out=out, N=4)
        assert out[0] == expected


def test_dynamic_write_to_separately_declared_array():
    """
    A transient sized by a symbol the program itself assigns has its
    declaration separated from its allocation: declared at SDFG scope,
    allocated in the state that first uses it. A DYNAMIC output memlet in a
    LATER state therefore finds only the declaration, and looking the array up
    among the allocated variables alone used to fail outright.
    """
    sdfg = dace.SDFG("dynamic_write_to_separately_declared_array")
    sdfg.add_array("counts", [2], dace.int64)
    sdfg.add_array("__return", [1], dace.float64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_transient("A", ["n"], dace.float64)

    init = sdfg.add_state("init", is_start_block=True)
    first = sdfg.add_state("first")
    later = sdfg.add_state("later")
    sdfg.add_edge(init, first, dace.InterstateEdge(assignments=dict(n="counts[0]")))
    sdfg.add_edge(first, later, dace.InterstateEdge())

    # First use of ``A``, so this is where it gets allocated.
    t = first.add_tasklet("zero", {}, {"o"}, "o = 0.0")
    first.add_edge(t, "o", first.add_write("A"), None, dace.Memlet("A[0]"))

    # A later state writing an element chosen at runtime: the whole array is
    # the destination, with the position coming from data.
    indirect = dace.Memlet("A[0:n]")
    indirect.dynamic = True
    scattered = later.add_access("A")
    t = later.add_tasklet("scatter", {"idx"}, {"o"}, "o[idx] = 7.0")
    later.add_edge(later.add_read("counts"), None, t, "idx", dace.Memlet("counts[1]"))
    later.add_edge(t, "o", scattered, None, indirect)

    out = later.add_tasklet("writeout", {"a"}, {"b"}, "b = a")
    later.add_edge(scattered, None, out, "a", dace.Memlet("A[1]"))
    later.add_edge(out, "b", later.add_write("__return"), None, dace.Memlet("__return[0]"))

    sdfg.validate()
    assert np.allclose(sdfg(counts=np.array([4, 1], dtype=np.int64)), 7.0)


def _add_reference_branch_body(sdfg: dace.SDFG, state: dace.SDFGState, source: str, value: float) -> None:
    """Fill ``source`` with ``value`` and point the reference ``ref`` at it."""
    tasklet = state.add_tasklet(f"write_{source}", {}, {"out"}, f"out = {value}")
    written = state.add_write(source)
    state.add_edge(tasklet, "out", written, None, dace.Memlet(f"{source}[0]"))
    reference = state.add_access("ref")
    reference.add_in_connector("set")
    state.add_edge(written, None, reference, "set", dace.Memlet(f"{source}[0]"))


def _assert_reference_sources_outlive_their_branch(sdfg: dace.SDFG) -> None:
    """
    Both branch-local transients must be allocated and freed exactly once, and
    not inside the branch that writes them.

    A reference keeps pointing at whichever one the taken branch set it to, and
    that memory is read after the branches rejoin. Freeing it at the end of the
    branch leaves the read dangling -- which shows up as garbage rather than as
    a crash, so the generated code is checked directly as well as the result.
    """
    code = sdfg.generate_code()[0].clean_code
    assert _count_heap_allocs(code, "double") == 2
    assert code.count("aligned_delete_array(") == 2

    # Restrict the position checks to the program body, so the state struct's
    # own new/delete in the init and exit functions cannot match.
    body = code[code.index("void __program_") : code.index("DACE_EXPORTED void __program_")]

    allocations = [match.start() for match in re.finditer(r"aligned_new_array", body)]
    deallocations = [match.start() for match in re.finditer(r"aligned_delete_array", body)]
    assert len(allocations) == 2 and len(deallocations) == 2

    # Both transients are allocated before the branch is entered: neither
    # branch may own the allocation, because the reference outlives both.
    assert max(allocations) < body.index("if (")
    # ...and both are freed only after the reference has been read, which
    # happens at the join. The buggy form frees each transient at the end of
    # the branch that writes it, i.e. before this copy.
    assert min(deallocations) > body.index("= ref[0]")


def test_reference_source_outlives_branch_state_machine():
    """A reference set from a different transient on each side of a branching
    state machine, and read after the two paths rejoin."""
    sdfg = dace.SDFG("reference_branch_state_machine")
    sdfg.add_symbol("cnd", dace.int32)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_array("first", [1], dace.float64, transient=True)
    sdfg.add_array("second", [1], dace.float64, transient=True)
    sdfg.add_reference("ref", [1], dace.float64)

    start = sdfg.add_state("start", is_start_block=True)
    branch1 = sdfg.add_state("branch1")
    branch2 = sdfg.add_state("branch2")
    merge = sdfg.add_state("merge")

    sdfg.add_edge(start, branch1, dace.InterstateEdge("cnd != 0"))
    sdfg.add_edge(start, branch2, dace.InterstateEdge("cnd == 0"))
    sdfg.add_edge(branch1, merge, dace.InterstateEdge())
    sdfg.add_edge(branch2, merge, dace.InterstateEdge())

    _add_reference_branch_body(sdfg, branch1, "first", 1.0)
    _add_reference_branch_body(sdfg, branch2, "second", 2.0)
    merge.add_edge(merge.add_read("ref"), None, merge.add_write("B"), None, dace.Memlet("ref[0]"))

    sdfg.validate()
    _assert_reference_sources_outlive_their_branch(sdfg)

    compiled = sdfg.compile()
    B = np.zeros(1, dtype=np.float64)
    compiled(B=B, cnd=1)
    assert np.allclose(B, 1.0)
    compiled(B=B, cnd=0)
    assert np.allclose(B, 2.0)


def test_reference_source_outlives_conditional_block():
    """The same program expressed with a conditional block rather than a
    branching state machine, so the transients are nested in control-flow
    regions instead of sitting directly in the SDFG."""
    sdfg = dace.SDFG("reference_conditional_block")
    sdfg.add_symbol("cnd", dace.int32)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_array("first", [1], dace.float64, transient=True)
    sdfg.add_array("second", [1], dace.float64, transient=True)
    sdfg.add_reference("ref", [1], dace.float64)

    conditional = dace.sdfg.state.ConditionalBlock("branches", sdfg=sdfg, parent=sdfg)
    sdfg.add_node(conditional, is_start_block=True)

    if_body = dace.sdfg.state.ControlFlowRegion("if_body", sdfg=sdfg)
    _add_reference_branch_body(sdfg, if_body.add_state("write_first", is_start_block=True), "first", 1.0)
    conditional.add_branch(dace.properties.CodeBlock("cnd != 0"), if_body)

    else_body = dace.sdfg.state.ControlFlowRegion("else_body", sdfg=sdfg)
    _add_reference_branch_body(sdfg, else_body.add_state("write_second", is_start_block=True), "second", 2.0)
    conditional.add_branch(None, else_body)

    merge = sdfg.add_state("merge")
    sdfg.add_edge(conditional, merge, dace.InterstateEdge())
    merge.add_edge(merge.add_read("ref"), None, merge.add_write("B"), None, dace.Memlet("ref[0]"))

    sdfg.validate()
    _assert_reference_sources_outlive_their_branch(sdfg)

    compiled = sdfg.compile()
    B = np.zeros(1, dtype=np.float64)
    compiled(B=B, cnd=1)
    assert np.allclose(B, 1.0)
    compiled(B=B, cnd=0)
    assert np.allclose(B, 2.0)


if __name__ == "__main__":
    test_determine_alloc_scope()
    test_determine_alloc_state()
    test_determine_alloc_sdfg()
    test_determine_alloc_global()
    test_persistent_gpu_copy_regression()
    test_persistent_gpu_transpose_regression()
    test_pinned_host_memory("SDFG")
    test_pinned_host_memory("Persistent")
    test_pinned_host_memory("Global")
    test_alloc_persistent_register()
    test_alloc_persistent()
    test_alloc_persistent_threadlocal()
    test_alloc_persistent_threadlocal_naming()
    test_alloc_multistate()
    test_nested_view_samename()
    test_nested_persistent()
    test_persistent_scalar()
    test_persistent_scalar_in_map()
    test_persistent_array_access()
    test_persistent_loop_bound()
    test_double_nested_persistent_write()
    test_branched_allocation("global")
    test_branched_allocation("singlevalue")
    # test_branched_allocation('multivalue')
    # test_scope_multisize()
    test_multisize()
    test_a_view_does_not_reallocate_the_array_it_views()
    test_branch_local_transient_is_freed_in_its_branch()
    test_a_transient_first_used_in_a_call_region_is_allocated_after_its_assignments()
    test_container_read_only_from_tasklet_code()
    test_view_first_read_by_an_interstate_edge()
    test_python_loop_varying_transient()
    test_python_branch_in_loop_transient()
    test_python_branch_sized_transient_after_if_else()
    test_python_loop_counted_branch_transient()
    test_dynamic_write_to_separately_declared_array()
    test_reference_source_outlives_branch_state_machine()
    test_reference_source_outlives_conditional_block()
