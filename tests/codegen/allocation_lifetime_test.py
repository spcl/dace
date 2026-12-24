# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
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
    def persistent_scalar(a: dace.float64[20]):
        tmp = dace.define_local_scalar(dace.float64, lifetime=dace.AllocationLifetime.Persistent)
        tmp[:] = a[1] + 1
        return tmp

    a = np.random.rand(20)
    b = persistent_scalar(a)
    assert np.allclose(b, a[1] + 1)


def test_persistent_scalar_in_map():

    @dace.program
    def persistent_scalar_in_map(a: dace.float64[20, 20]):
        tmp = dace.define_local_scalar(dace.int32, lifetime=dace.AllocationLifetime.Persistent)
        tmp2 = dace.define_local_scalar(dace.int32, lifetime=dace.AllocationLifetime.Persistent)
        tmp[:] = 1
        tmp2[:] = 2

        for i, j in dace.map[tmp : tmp + 1, tmp2 : tmp2 + 1]:
            with dace.tasklet:
                aa >> a[i, j]
                aa = 5

    a = np.random.rand(20, 20)
    persistent_scalar_in_map(a)
    assert np.allclose(a[1, 2], 5)


def test_persistent_array_access():

    @dace.program
    def persistent_array_access(a: dace.float64[20]):
        tmp = dace.define_local_scalar(dace.int32, lifetime=dace.AllocationLifetime.Persistent)
        tmp2 = dace.define_local_scalar(dace.int32, lifetime=dace.AllocationLifetime.Persistent)
        tmp[:] = 1
        tmp2[:] = 2

        with dace.tasklet:
            aa >> a[tmp + tmp2]
            aa = 5

    a = np.random.rand(20)
    persistent_array_access(a)
    assert np.allclose(a[3], 5)


def test_persistent_loop_bound():
    """
    Code originates from Issue #1550.
    Tests both ``for`` and OpenMP parallel ``for`` loop bounds with persistent storage.
    """
    N = dace.symbol("N")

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

    tasklet1 = state_br1.add_tasklet(name="br1", inputs=[], outputs=["out"], code="out = 1")
    tasklet2 = state_br2.add_tasklet(name="br2", inputs=[], outputs=["out"], code="out = 1")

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


@pytest.mark.parametrize("schedule", [dace.ScheduleType.Sequential, dace.ScheduleType.CPU_Multicore])
def test_code_only_container_read_scope(schedule):
    """A transient Scalar written via an AccessNode in one nested-SDFG state and read
    ONLY from a sibling state's tasklet CODE (free name -- no connector/memlet/AccessNode).
    The allocation-scope analysis must count the code-only use, or the declaration lands
    inside the writing state's brace scope and the read does not compile (the cloudsc
    ``zqe_5`` shape, produced by SymbolPropagation folding ``zqe = zqe_5`` into tasklet
    code). Regression test for determine_allocation_lifetime's code-instance collection.
    """
    sdfg = dace.SDFG(f"code_only_read_{schedule.name}")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_array("B", [16], dace.float64)
    state = sdfg.add_state("main")

    nest = dace.SDFG("nest")
    nest.add_symbol("i", dace.int64)
    nest.add_array("a_in", [16], dace.float64)
    nest.add_array("b_out", [16], dace.float64)
    nest.add_scalar("zqe", dace.float64, transient=True)

    # State A: write zqe through a proper AccessNode.
    st_a = nest.add_state("stA")
    ra = st_a.add_read("a_in")
    tw = st_a.add_tasklet("writer", {"a"}, {"o"}, "o = a * 2.0")
    wz = st_a.add_write("zqe")
    st_a.add_edge(ra, None, tw, "a", dace.Memlet("a_in[i]"))
    st_a.add_edge(tw, "o", wz, None, dace.Memlet("zqe[0]"))

    # State B: read zqe ONLY from tasklet code (no AccessNode / memlet).
    st_b = nest.add_state_after(st_a, "stB")
    rb = st_b.add_read("a_in")
    tr = st_b.add_tasklet("reader", {"__in_b"}, {"__out"}, "__out = min(zqe, __in_b)")
    wb = st_b.add_write("b_out")
    st_b.add_edge(rb, None, tr, "__in_b", dace.Memlet("a_in[i]"))
    st_b.add_edge(tr, "__out", wb, None, dace.Memlet("b_out[i]"))

    me, mx = state.add_map("m", dict(i="0:16"), schedule=schedule)
    nsdfg = state.add_nested_sdfg(nest, inputs={"a_in"}, outputs={"b_out"})
    an_a = state.add_read("A")
    an_b = state.add_write("B")
    state.add_memlet_path(an_a, me, nsdfg, dst_conn="a_in", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(nsdfg, mx, an_b, src_conn="b_out", memlet=dace.Memlet("B[i]"))

    a = np.random.rand(16)
    b = np.zeros(16)
    sdfg(A=a, B=b)
    # b = min(2a, a) = a for a >= 0.
    assert np.allclose(b, a)


def view_read_without_an_access_node(name: str, from_code: bool) -> dace.SDFG:
    """A View whose EARLIEST use names it with no AccessNode -- from tasklet code, or from an
    interstate edge. The allocation analysis fabricates an access node for such a use, and that node
    is not in the state graph, so every graph query on it raises."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("inp", [8], dace.float64)
    sdfg.add_array("out", [8], dace.float64)
    sdfg.add_array("buf", [8], dace.float64, transient=True)
    sdfg.add_view("v", [8], dace.float64)

    s0 = sdfg.add_state("s0", is_start_block=True)
    code = "y = x + v" if from_code else "y = x"
    t0 = s0.add_tasklet("first", {"x"}, {"y"}, code)
    s0.add_edge(s0.add_read("inp"), None, t0, "x", dace.Memlet("inp[0]"))
    s0.add_edge(t0, "y", s0.add_write("buf"), None, dace.Memlet("buf[0]"))

    s1 = sdfg.add_state("s1")
    sdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={} if from_code else {"k": "v"}))
    vn = s1.add_access("v")
    s1.add_edge(s1.add_read("buf"), None, vn, "views", dace.Memlet("buf[0:8]"))
    t1 = s1.add_tasklet("use", {"x"}, {"y"}, "y = x * 2.0")
    s1.add_edge(vn, None, t1, "x", dace.Memlet("v[0]"))
    s1.add_edge(t1, "y", s1.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


@pytest.mark.parametrize("from_code", [True, False])
def test_view_read_without_an_access_node(from_code):
    """Both fabricated-node sources reach is_nonfree_sym_dependent, whose View branch queries the
    node's edges, so a view is never stood in for."""
    sdfg = view_read_without_an_access_node(f"view_no_access_node_{int(from_code)}", from_code)
    sdfg.generate_code()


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


def add_map_scoped_mutable_scalar(sdfg: dace.SDFG, state: dace.SDFGState) -> None:
    """``B[i] = ((A[i] * 2) + 1) * 3`` computed through a transient scalar ``zqe`` that is written
    TWICE inside the map, so it stays a mutable scalar."""
    me, mx = state.add_map("m", dict(i="0:16"))
    ra = state.add_read("A")
    tw = state.add_tasklet("w", {"a"}, {"o"}, "o = a * 2.0")
    az1 = state.add_access("zqe")
    tr = state.add_tasklet("r", {"z"}, {"o"}, "o = z + 1.0")
    az2 = state.add_access("zqe")
    tf = state.add_tasklet("f", {"z"}, {"o"}, "o = z * 3.0")
    wb = state.add_write("B")
    state.add_memlet_path(ra, me, tw, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(tw, "o", az1, None, dace.Memlet("zqe[0]"))
    state.add_edge(az1, None, tr, "z", dace.Memlet("zqe[0]"))
    state.add_edge(tr, "o", az2, None, dace.Memlet("zqe[0]"))
    state.add_edge(az2, None, tf, "z", dace.Memlet("zqe[0]"))
    state.add_memlet_path(tf, mx, wb, src_conn="o", memlet=dace.Memlet("B[i]"))


def run_deferred_scalar_case(sdfg: dace.SDFG, **extra) -> None:
    """Compile and run ``sdfg`` with scalar declaration deferral always on, and check the map result.

    Every caller's SDFG has a use of ``zqe`` that the deferred
    declaration would not be in scope of; the test is that the generated C++ still compiles."""
    a = np.random.rand(16)
    b = np.zeros(16)
    sdfg(A=a, B=b, **extra)
    assert np.allclose(b, (a * 2.0 + 1.0) * 3.0)


def add_scalar_reading_nest(state: dace.SDFGState) -> dace.nodes.NestedSDFG:
    """A NestedSDFG node computing ``cout = cin + k``, with ``k`` bound to the scalar ``zqe`` through
    ``symbol_mapping`` -- a use of ``zqe`` with no AccessNode, no memlet and no tasklet code."""
    nest = dace.SDFG("nest")
    nest.add_symbol("k", dace.float64)
    nest.add_symbol("i", dace.int64)
    nest.add_array("cin", [16], dace.float64)
    nest.add_array("cout", [16], dace.float64)
    nest_state = nest.add_state("n")
    nr = nest_state.add_read("cin")
    nt = nest_state.add_tasklet("nt", {"x"}, {"y"}, "y = x + k")
    nw = nest_state.add_write("cout")
    nest_state.add_edge(nr, None, nt, "x", dace.Memlet("cin[i]"))
    nest_state.add_edge(nt, "y", nw, None, dace.Memlet("cout[i]"))
    return state.add_nested_sdfg(nest, inputs={"cin"}, outputs={"cout"}, symbol_mapping={"k": "zqe", "i": "i"})


def test_deferred_scalar_nested_sdfg_same_scope():
    """Same NestedSDFG binding, but inside the map and ordered BEFORE the writer. The eager declaration
    at the top of the map's brace covers it; one deferred to the writer does not -- so the whole-SDFG
    allocation scope agrees here and only the in-scope check can refuse."""
    sdfg = dace.SDFG("deferred_scalar_nested_sdfg_same_scope")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_array("B", [16], dace.float64)
    sdfg.add_array("C", [16], dace.float64)
    sdfg.add_scalar("zqe", dace.float64, transient=True)
    state = sdfg.add_state("main")
    add_map_scoped_mutable_scalar(sdfg, state)

    me = next(n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry))
    mx = state.exit_node(me)
    writer = next(n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet) and n.label == "w")
    ra = state.add_read("A")
    nsdfg = add_scalar_reading_nest(state)
    wc = state.add_write("C")
    state.add_memlet_path(ra, me, nsdfg, dst_conn="cin", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(nsdfg, mx, wc, src_conn="cout", memlet=dace.Memlet("C[i]"))
    # Empty memlet: an ordering edge only, forcing the nest ahead of the writer.
    state.add_edge(nsdfg, None, writer, None, dace.Memlet())

    run_deferred_scalar_case(sdfg, C=np.zeros(16))


def test_deferred_scalar_cpp_tasklet_same_scope():
    """A C++ (non-Python) tasklet in the SAME map scope names the scalar in its body and is emitted
    BEFORE the writer. The eager declaration at the top of the map's brace covers it; a declaration
    deferred to the writer does not. ``CodeBlock.get_free_symbols`` returns nothing for a non-Python
    body, so a free-symbol-based scan cannot see this use at all -- only the raw tokens can."""
    sdfg = dace.SDFG("deferred_scalar_cpp_tasklet_same_scope")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_array("B", [16], dace.float64)
    sdfg.add_array("C", [16], dace.float64)
    sdfg.add_scalar("zqe", dace.float64, transient=True)
    state = sdfg.add_state("main")

    me, mx = state.add_map("m", dict(i="0:16"))
    ra = state.add_read("A")
    cpp = state.add_tasklet("cppread", {"a"}, {"o"}, "o = zqe + a;", language=dace.Language.CPP)
    tw = state.add_tasklet("w", {"a"}, {"o"}, "o = a * 2.0")
    az1 = state.add_access("zqe")
    tr = state.add_tasklet("r", {"z"}, {"o"}, "o = z + 1.0")
    az2 = state.add_access("zqe")
    tf = state.add_tasklet("f", {"z"}, {"o"}, "o = z * 3.0")
    wb = state.add_write("B")
    wc = state.add_write("C")
    state.add_memlet_path(ra, me, cpp, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(cpp, mx, wc, src_conn="o", memlet=dace.Memlet("C[i]"))
    state.add_memlet_path(ra, me, tw, dst_conn="a", memlet=dace.Memlet("A[i]"))
    # Empty memlet: an ordering edge only, forcing the C++ tasklet ahead of the writer.
    state.add_edge(cpp, None, tw, None, dace.Memlet())
    state.add_edge(tw, "o", az1, None, dace.Memlet("zqe[0]"))
    state.add_edge(az1, None, tr, "z", dace.Memlet("zqe[0]"))
    state.add_edge(tr, "o", az2, None, dace.Memlet("zqe[0]"))
    state.add_edge(az2, None, tf, "z", dace.Memlet("zqe[0]"))
    state.add_memlet_path(tf, mx, wb, src_conn="o", memlet=dace.Memlet("B[i]"))

    run_deferred_scalar_case(sdfg, C=np.zeros(16))


def test_deferred_scalar_still_applies():
    """The counterpart of the refusal tests: a scalar with NO use outside its map scope must
    still get the fused ``T zqe = expr;`` declaration, or the refusals above have simply turned the
    feature off instead of making it sound."""
    sdfg = dace.SDFG("deferred_scalar_still_applies")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_array("B", [16], dace.float64)
    sdfg.add_scalar("zqe", dace.float64, transient=True)
    state = sdfg.add_state("main")
    add_map_scoped_mutable_scalar(sdfg, state)

    # Only the readable generator defers a scalar declaration to its first write.
    with dace.config.set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        code = sdfg.generate_code()[0].clean_code
        assert "double zqe = " in code
        assert "double zqe;" not in code
        run_deferred_scalar_case(sdfg)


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
    # Allocated once ahead of the fill's parallel loop: inside it every thread allocated a buffer of its own
    code = sdfg.generate_code()[0].clean_code
    assert code.count("aligned_new_array") == 1
    assert code.index("aligned_new_array") < code.index("for (int64_t i = 0;")
    A = np.zeros(4)
    sdfg(A=A, N=np.array([3], dtype=np.int64))
    assert A[3] == 2.0


def two_branches_sdfg(name: str, resize: bool = False) -> dace.SDFG:
    """``t`` is sized by ``n``, 0 on entry (Fortran's unallocated extent), which the first conditional resets and then
    assigns before it fills ``t``; a later conditional reads ``t`` (and, with ``resize``, first assigns ``n`` anew)."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("N", [1], dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("t", ["n"], dace.float64, transient=True)
    previous = sdfg.add_state("first", is_start_block=True)
    arms = []
    for label in ("fill", "read"):
        branches = ConditionalBlock(label)
        sdfg.add_node(branches)
        sdfg.add_edge(previous, branches, dace.InterstateEdge(assignments={"n": "0"} if label == "fill" else None))
        arm = ControlFlowRegion(f"{label}_arm", sdfg=sdfg)
        branches.add_branch(dace.properties.CodeBlock("A[0] > 0"), arm)
        arms.append(arm)
        previous = sdfg.add_state_after(branches, f"after_{label}")
    size = arms[0].add_state("size", is_start_block=True)
    zero = arms[0].add_state_after(size, "zero", assignments={"n": "0"})
    count = arms[0].add_state_after(zero, "count")
    write = arms[0].add_state_after(count, "write", assignments={"n": "N[0]"})
    write.add_mapped_tasklet("fill", {"i": "0:n"}, {}, "o = i", {"o": dace.Memlet("t[i]")}, external_edges=True)
    read = arms[1].add_state("read", is_start_block=True)
    if resize:
        read = arms[1].add_state_after(read, "read_resized", assignments={"n": "N[0] + 1"})
    read.add_nedge(read.add_read("t"), read.add_write("A"), dace.Memlet("t[n - 1]", other_subset="3"))
    return sdfg


# Reproducer: Allocate a transient after the branch that assigns its size (b35befeca8)
def test_a_transient_sized_in_one_branch_and_read_in_a_later_one_is_allocated_after_its_size():
    """The allocation of ``t`` follows the assignment of ``n`` in the first branch, not the state ahead of it."""
    sdfg = two_branches_sdfg("late_size_allocation")
    code = sdfg.generate_code()[0].clean_code
    allocation = re.search(r"\bt = (new|dace::aligned_new_array)", code)
    assert allocation and code.index("n = N[0]") < allocation.start(), code

    for taken in (True, False):
        A = np.array([1.0 if taken else -1.0, 0.0, 0.0, 0.0])
        sdfg(A=A, N=np.array([1 << 20], dtype=np.int64))
        assert A[3] == ((1 << 20) - 1 if taken else 0.0)


# Reproducer: Allocate a transient after the branch that assigns its size (b35befeca8)
def test_a_transient_resized_after_its_first_use_is_refused():
    """``n`` changes between the fill and the read of ``t``: that needs a reallocation, which codegen refuses."""
    with pytest.raises(NotImplementedError, match="would need a reallocation"):
        two_branches_sdfg("resized_allocation", resize=True).generate_code()


# Reproducer: framecode must not shrink a transient's allocation past a WCR first-write (38ac0c1b93)
def test_a_wcr_first_write_after_a_resize_refuses_to_shrink_the_allocation_lifetime():
    """``t`` is first written by a WCR after its size changes and then read: reallocating would lose the old value."""
    sdfg = dace.SDFG("wcr_resize_allocation")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("t", ["n"], dace.float64, transient=True)

    init = sdfg.add_state("init", is_start_block=True)
    seed = sdfg.add_state_after(init, "seed", assignments={"n": "0"})
    seed_write = seed.add_tasklet("seed", {}, {"o"}, "o = 5.0")
    seed.add_edge(seed_write, "o", seed.add_write("t"), None, dace.Memlet("t[0]"))

    acc = sdfg.add_state_after(seed, "acc", assignments={"n": "2"})
    add = acc.add_tasklet("acc", {"a"}, {"o"}, "o = a")
    t_acc = acc.add_access("t")
    acc.add_edge(acc.add_read("A"), None, add, "a", dace.Memlet("A[0]"))
    acc.add_edge(add, "o", t_acc, None, dace.Memlet("t[0]", wcr="lambda a, b: a + b"))

    read = sdfg.add_state_after(acc, "read")
    reader = read.add_tasklet("read", {"a"}, {"o"}, "o = a")
    read.add_edge(read.add_read("t"), None, reader, "a", dace.Memlet("t[0]"))
    read.add_edge(reader, "o", read.add_write("B"), None, dace.Memlet("B[0]"))

    # The WCR is not a sure write, so no plain write covers the read after the resize: framecode must refuse the split
    # instead of ending the allocation before the read consumes the accumulated value.
    with pytest.raises(NotImplementedError, match="would need a reallocation"):
        sdfg.generate_code()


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
    if_pos = code.index("if ((flags_index > 0))")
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


def test_a_register_of_literal_size_shared_by_states_is_declared_once():
    """``span = spans[0]; tmp[0:2 * span + 1] = a; b = tmp``, ``tmp`` five elements in registers: declared again in the
    block of the first state, it left the second one a null pointer (cp2k_grid_integrate's ``rel`` on the GPU)."""
    sdfg = dace.SDFG("literal_register_two_states")
    sdfg.add_symbol("span", dace.int64)
    sdfg.add_array("spans", [1], dace.int64)
    for name in ("a", "b"):
        sdfg.add_array(name, [5], dace.float64)
    sdfg.add_transient("tmp", ["2 * span + 1"], dace.float64, storage=dace.StorageType.Register)
    sdfg.arrays["tmp"].total_size = 5
    entry = sdfg.add_state("entry", is_start_block=True)
    fill = sdfg.add_state_after(entry, "fill", assignments={"span": "spans[0]"})
    drain = sdfg.add_state_after(fill, "drain")
    for state, source, target in ((fill, "a", "tmp"), (drain, "tmp", "b")):
        state.add_mapped_tasklet(
            f"copy_to_{target}",
            {"i": "0:2 * span + 1"},
            {"x": dace.Memlet(f"{source}[i]")},
            "y = x + 1",
            {"y": dace.Memlet(f"{target}[i]")},
            schedule=dace.ScheduleType.Sequential,
            external_edges=True,
        )

    code = sdfg.generate_code()[0].clean_code
    assert len(re.findall(r"\bdouble\s*\*?\s*tmp\b", code)) == 1, code
    a, b = np.arange(5.0), np.zeros(5)
    sdfg(spans=np.array([1], dtype=np.int64), a=a, b=b)
    assert np.array_equal(b, [2.0, 3.0, 4.0, 0.0, 0.0])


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
    test_code_only_container_read_scope(dace.ScheduleType.Sequential)
    test_code_only_container_read_scope(dace.ScheduleType.CPU_Multicore)
    test_view_read_without_an_access_node(True)
    test_view_read_without_an_access_node(False)
    test_multisize()
    test_deferred_scalar_nested_sdfg_same_scope()
    test_deferred_scalar_cpp_tasklet_same_scope()
    test_deferred_scalar_still_applies()
    test_a_view_does_not_reallocate_the_array_it_views()
    test_branch_local_transient_is_freed_in_its_branch()
    test_a_transient_first_used_in_a_call_region_is_allocated_after_its_assignments()
    test_a_transient_sized_in_one_branch_and_read_in_a_later_one_is_allocated_after_its_size()
    test_a_transient_resized_after_its_first_use_is_refused()
    test_a_wcr_first_write_after_a_resize_refuses_to_shrink_the_allocation_lifetime()
    test_container_read_only_from_tasklet_code()
    test_view_first_read_by_an_interstate_edge()
    test_python_loop_varying_transient()
    test_python_branch_in_loop_transient()
    test_python_branch_sized_transient_after_if_else()
    test_python_loop_counted_branch_transient()
    test_a_register_of_literal_size_shared_by_states_is_declared_once()
