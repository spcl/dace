# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests different allocation lifetimes."""

import json
import os
import re
import warnings

import numpy as np
import pytest

import dace
from dace.codegen.targets import framecode
from dace.codegen.targets.cpu import _use_aligned_operator_new
from dace.dtypes import AllocationLifetime
from dace.properties import CodeBlock
from dace.sdfg import infer_types
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowRegion,
    FunctionCallRegion,
    LoopRegion,
    NamedRegion,
    ReturnBlock,
)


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
    # tmp2 cannot be allocated outside of the kernel because it is a register
    assert _check_alloc(1, "tmp2", codegen, scopes[-1])


def test_determine_alloc_sdfg():
    sdfg, scopes = _test_determine_alloc(dace.AllocationLifetime.SDFG)
    codegen = framecode.DaCeCodeGenerator(sdfg)
    codegen.determine_allocation_lifetime(sdfg)

    assert _check_alloc(1, "tmp", codegen, scopes[-3])
    # tmp2 cannot be allocated outside of the kernel because it is a register
    assert _check_alloc(1, "tmp2", codegen, scopes[-1])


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


def _loop_sdfg(
    name: str, structured: bool, carried: bool, num_states: int = 1, size: str = "4", **descriptor
) -> dace.SDFG:
    """
    Creates ``for t in range(3): A[t] = t + 1``, whose body uses the transient ``tmp``.

    :param structured: If True, uses a loop region. Otherwise, uses a cycle of states.
    :param carried: Whether the loop computes the result from the value of the previous iteration.
    :param num_states: The number of states that use ``tmp`` (1 or 2).
    :param size: The size of ``tmp``, which may use the symbol ``n`` that is set to zero before the loop.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_symbol("t", dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("zero", [1], dace.int64)
    sdfg.add_transient("tmp", [dace.symbolic.pystr_to_symbolic(size)], dace.float64, **descriptor)
    init = sdfg.add_state("init", is_start_block=True)
    enter = {"n": "zero[0]"} if "n" in size else {}

    if structured:
        loop = LoopRegion("loop", "t < 3", "t", "t = 0", "t = t + 1")
        sdfg.add_node(loop)
        sdfg.add_edge(init, loop, dace.InterstateEdge(assignments=enter))
        first = loop.add_state("first", is_start_block=True)
        last = loop.add_state_after(first) if num_states == 2 else first
    else:
        guard, first, end = sdfg.add_state("guard"), sdfg.add_state("first"), sdfg.add_state("end")
        last = sdfg.add_state_after(first) if num_states == 2 else first
        sdfg.add_edge(init, guard, dace.InterstateEdge(assignments={"t": "0", **enter}))
        sdfg.add_edge(guard, first, dace.InterstateEdge("t < 3"))
        sdfg.add_edge(guard, end, dace.InterstateEdge("t >= 3"))
        sdfg.add_edge(last, guard, dace.InterstateEdge(assignments={"t": "t + 1"}))

    if carried:
        increment = first.add_tasklet("increment", {"inp"}, {"out"}, "out = (0 if t == 0 else inp) + 1")
        first.add_edge(first.add_access("tmp"), None, increment, "inp", dace.Memlet("tmp[0]"))
    else:
        increment = first.add_tasklet("set", {}, {"out"}, "out = t + 1")
    write = first.add_access("tmp")
    first.add_edge(increment, "out", write, None, dace.Memlet("tmp[0]"))
    use = last.add_tasklet("use", {"inp"}, {"out"}, "out = inp")
    last.add_edge(write if last is first else last.add_access("tmp"), None, use, "inp", dace.Memlet("tmp[0]"))
    last.add_edge(use, "out", last.add_access("A"), None, dace.Memlet("A[t]"))
    return sdfg


def _allocates_in_loop(sdfg: dace.SDFG) -> bool:
    code = sdfg.generate_code()[0].clean_code
    allocation = re.search(r"tmp\s*=\s*(dace::aligned_new_array|new)", code)
    return allocation.start() > re.search(r"for \(t = 0", code).start()


@pytest.mark.parametrize("size", ("4", "n + 4"))
@pytest.mark.parametrize("num_states", (1, 2))
@pytest.mark.parametrize("structured", (False, True))
def test_loop_carries_transient(structured, num_states, size):
    """The next iteration reads the contents, so the container must be allocated once, after its size is known."""
    name = f"loop_carries_{structured:d}_{num_states}_{len(size)}"
    sdfg = _loop_sdfg(name, structured, carried=True, num_states=num_states, size=size)
    assert not _allocates_in_loop(sdfg)
    result = np.zeros(4)
    sdfg(A=result, zero=np.zeros(1, np.int64))
    assert result.tolist() == [1, 2, 3, 0]


@pytest.mark.parametrize("size", ("4", "n + 4"))
@pytest.mark.parametrize("num_states", (1, 2))
@pytest.mark.parametrize("structured", (False, True))
def test_region_lifetime_allocates_in_loop(structured, num_states, size):
    name = f"loop_region_lifetime_{structured:d}_{num_states}_{len(size)}"
    lifetime = AllocationLifetime.Region(levels_up=0)
    sdfg = _loop_sdfg(name, structured, carried=False, num_states=num_states, size=size, lifetime=lifetime)
    assert _allocates_in_loop(sdfg)
    result = np.zeros(4)
    sdfg(A=result, zero=np.zeros(1, np.int64))
    assert result.tolist() == [1, 2, 3, 0]


def test_state_lifetime_allocates_in_loop():
    sdfg = _loop_sdfg("loop_state_lifetime", True, carried=False, lifetime=AllocationLifetime.State)
    assert _allocates_in_loop(sdfg)


def test_zeroed_transient_is_allocated_in_loop():
    """Zeroing happens on allocation, so moving the allocation would change the contents."""
    sdfg = _loop_sdfg("loop_zeroed", True, carried=False)
    for state in sdfg.states():
        for node in state.data_nodes():
            node.setzero = node.data == "tmp"
    assert _allocates_in_loop(sdfg)


def test_loop_changes_size_of_transient():
    """An array of an inner loop is allocated in every iteration of the outer loop that defines its size."""

    @dace.program
    def program(A: dace.float64[8]):
        for size in range(1, 9):
            tmp = np.empty((size,), dtype=np.float64)
            for t in range(3):
                for i in range(size):
                    if t == 0:
                        tmp[i] = i
                    tmp[i] = tmp[i] + 1
                    A[i] = tmp[i]

    result = np.zeros(8)
    program(result)
    assert np.allclose(result, np.arange(8) + 3)


@pytest.mark.parametrize("size, loops", (("4", 0), ("n", 1), ("n + j", 2), ("n + j + k", 3)))
def test_nested_loops(size, loops):
    """
    A container is allocated just before the outermost loop in which its size stays the same.

    :param loops: The number of loops around the allocation.
    """
    sdfg = dace.SDFG(f"nested_loops_transient_{loops}")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("sizes", [3], dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_transient("tmp", [dace.symbolic.pystr_to_symbolic(size)], dace.float64)
    parent = sdfg
    for variable in ("i", "j", "k"):
        if variable not in sdfg.symbols:  # Symbols in the size already exist
            sdfg.add_symbol(variable, dace.int64)
        loop = LoopRegion(
            f"loop_{variable}", f"{variable} < 3", variable, f"{variable} = 0", f"{variable} = {variable} + 1"
        )
        if variable == "j":
            before = parent.add_state("compute_size", is_start_block=True)
            parent.add_node(loop)
            parent.add_edge(before, loop, dace.InterstateEdge(assignments={"n": "sizes[i]"}))
        else:
            parent.add_node(loop, is_start_block=True)
        parent = loop
    state = parent.add_state("body", is_start_block=True)
    write = state.add_tasklet("write", {}, {"out"}, "out = i + j + k")
    access = state.add_access("tmp")
    state.add_edge(write, "out", access, None, dace.Memlet("tmp[0]"))
    read = state.add_tasklet("read", {"inp"}, {"out"}, "out = inp")
    state.add_edge(access, None, read, "inp", dace.Memlet("tmp[0]"))
    state.add_edge(read, "out", state.add_access("A"), None, dace.Memlet("A[0]"))

    code = sdfg.generate_code()[0].clean_code
    allocation = re.search(r"tmp\s*=\s*(dace::aligned_new_array|new)", code)
    assert len(re.findall(r"for \([ijk] = 0", code[: allocation.start()])) == loops
    result = np.zeros(1)
    sdfg(A=result, sizes=np.array([4, 6, 5], np.int64))
    assert result[0] == 6


def _loops_around_allocation(sdfg: dace.SDFG) -> int:
    """The number of sequential or parallel loops around the allocation of ``tmp``, if all loops are nested."""
    code = sdfg.generate_code()[0].clean_code
    allocation = re.search(r"tmp\s*=\s*(dace::aligned_new_array|new)", code)
    return len(re.findall(r"for \((int |auto )?[ijk] = 0", code[: allocation.start()]))


def _add_uses(state: dace.SDFGState, value: str) -> None:
    """Writes a value to ``tmp``, and from there to ``A``."""
    write = state.add_tasklet("write", {}, {"out"}, f"out = {value}")
    access = state.add_access("tmp")
    state.add_edge(write, "out", access, None, dace.Memlet("tmp[0]"))
    read = state.add_tasklet("read", {"inp"}, {"out"}, "out = inp")
    state.add_edge(access, None, read, "inp", dace.Memlet("tmp[0]"))
    state.add_edge(read, "out", state.add_access("A"), None, dace.Memlet("A[0]"))


def _nested_loops(levels_up: int, size: int | str = 4) -> dace.SDFG:
    """Three nested loops, where the innermost one uses ``tmp``. The symbol ``n`` is assigned in the outermost loop."""
    sdfg = dace.SDFG(f"region_level_{levels_up}".replace("-", "m"))
    sdfg.add_array("A", [1], dace.float64)
    for symbol in ("i", "j", "k", "n"):
        sdfg.add_symbol(symbol, dace.int64)
    shape = [dace.symbolic.pystr_to_symbolic(size)]
    sdfg.add_transient("tmp", shape, dace.float64, lifetime=AllocationLifetime.Region(levels_up=levels_up))
    parent = sdfg
    for variable in ("i", "j", "k"):
        loop = LoopRegion(
            f"loop_{variable}", f"{variable} < 3", variable, f"{variable} = 0", f"{variable} = {variable} + 1"
        )
        before = parent.add_state(f"before_{variable}", is_start_block=True)
        parent.add_node(loop)
        parent.add_edge(before, loop, dace.InterstateEdge(assignments={"n": "i + 4"} if variable == "j" else {}))
        parent = loop
    _add_uses(parent.add_state("body", is_start_block=True), "i + j + k")
    return sdfg


@pytest.mark.parametrize("levels_up, loops", ((0, 3), (1, 2), (2, 1), (3, 0), (-1, 0), (-2, 1), (-3, 2), (-4, 3)))
def test_region_levels(levels_up, loops):
    sdfg = _nested_loops(levels_up)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*cannot have the lifetime.*")
        assert _loops_around_allocation(sdfg) == loops
    result = np.zeros(1)
    sdfg(A=result)
    assert result[0] == 6


@pytest.mark.parametrize("levels_up, loops", ((7, 0), (-7, 3)))
def test_region_level_does_not_exist(levels_up, loops):
    with pytest.warns(UserWarning, match="there are 4 levels"):
        assert _loops_around_allocation(_nested_loops(levels_up)) == loops


@pytest.mark.parametrize("levels_up, loops, warns", ((-1, 1, True), (-2, 1, False), (-3, 2, False), (0, 3, False)))
def test_region_changes_size(levels_up, loops, warns):
    """The outermost loop assigns the size, so the container can only be allocated within it."""
    sdfg = _nested_loops(levels_up, size="n")
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        assert _loops_around_allocation(sdfg) == loops
    assert any("its size changes in the region (symbols: n)" in str(message.message) for message in messages) == warns


@pytest.mark.parametrize("kind", ("branch", "named region", "function call"))
def test_region_kinds(kind):
    """All control flow regions are levels: the region in the loop, the loop, and the SDFG."""
    for levels_up, loops, in_region in ((0, 1, True), (1, 1, False), (2, 0, False), (-1, 0, False), (-2, 1, False)):
        sdfg = dace.SDFG(f"region_kind_{kind.replace(' ', '_')}_{levels_up}".replace("-", "m"))
        sdfg.add_array("A", [1], dace.float64)
        sdfg.add_symbol("i", dace.int64)
        sdfg.add_transient("tmp", [4], dace.float64, lifetime=AllocationLifetime.Region(levels_up=levels_up))
        loop = LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1")
        sdfg.add_node(loop, is_start_block=True)
        first = loop.add_state("first", is_start_block=True)
        first.add_edge(
            first.add_tasklet("marker", {}, {"out"}, "out = 12345"),
            "out",
            first.add_access("A"),
            None,
            dace.Memlet("A[0]"),
        )
        if kind == "branch":
            region = ControlFlowRegion("inner", sdfg=sdfg)
            block = ConditionalBlock("conditional")
            block.add_branch(CodeBlock("i >= 0"), region)
        else:
            region = block = NamedRegion("inner") if kind == "named region" else FunctionCallRegion("inner")
        loop.add_node(block)
        loop.add_edge(first, block, dace.InterstateEdge())
        _add_uses(region.add_state("body", is_start_block=True), "i")

        assert _loops_around_allocation(sdfg) == loops
        code = sdfg.generate_code()[0].clean_code
        allocation = re.search(r"tmp\s*=\s*(dace::aligned_new_array|new)", code).start()
        if kind == "branch":
            assert (allocation > code.index("i >= 0")) == in_region
        result = np.zeros(1)
        sdfg(A=result)
        assert result[0] == 2


JUMPS = {"break": BreakBlock, "continue": ContinueBlock, "return": ReturnBlock}
JUMP_ARRAY_SIZE = 1 << 17  # Elements, i.e., one megabyte


def _sdfg_with_jump(name: str, kind: str, size: str, lifetime: AllocationLifetime) -> dace.SDFG:
    """
    A loop that adds ``3 * (i + 1)`` to ``A[0]``, or jumps after adding the first third if ``i >= stop``. Of its
    arrays, ``before`` is only used before the jump, ``around`` before and after it, and ``after`` only after it. The
    last state adds 100.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_symbol("stop", dace.int64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)

    def add_state(writes: str = "", reads: str = "") -> dace.SDFGState:
        state = loop.add_state(f"write_{writes}_read_{reads}", is_start_block=loop.number_of_nodes() == 0)
        if reads:
            add = state.add_tasklet("add", {"value", "total"}, {"out"}, "out = total + value")
            state.add_edge(state.add_access(reads), None, add, "value", dace.Memlet(f"{reads}[{size} - 1]"))
            state.add_edge(state.add_access("A"), None, add, "total", dace.Memlet("A[0]"))
            state.add_edge(add, "out", state.add_access("A"), None, dace.Memlet("A[0]"))
        if writes:  # All elements, as memory that is not used does not count towards the memory of the process
            state.add_mapped_tasklet(
                "fill", {"j": f"0:{size}"}, {}, "out = i + 1", {"out": dace.Memlet(f"{writes}[j]")}, external_edges=True
            )
        return state

    for array in ("before", "around", "after"):
        sdfg.add_transient(array, [dace.symbolic.pystr_to_symbolic(size)], dace.float64, lifetime=lifetime)
    conditional = ConditionalBlock("conditional")
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    conditional.add_branch(CodeBlock("i >= stop"), branch)
    branch.add_node(JUMPS[kind]("jump"), is_start_block=True)
    blocks = [add_state(writes="before"), add_state(reads="before", writes="around")]
    loop.add_node(conditional)
    blocks += [conditional, add_state(reads="around", writes="after"), add_state(reads="after")]
    for source, destination in zip(blocks[:-1], blocks[1:]):
        loop.add_edge(source, destination, dace.InterstateEdge())

    last = sdfg.add_state_after(loop, "last")
    add = last.add_tasklet("add", {"total"}, {"out"}, "out = total + 100")
    last.add_edge(last.add_access("A"), None, add, "total", dace.Memlet("A[0]"))
    last.add_edge(add, "out", last.add_access("A"), None, dace.Memlet("A[0]"))
    return sdfg


def _python_with_jump(kind: str, stop: int) -> float:
    """The result of the program that :func:`_sdfg_with_jump` creates."""
    total = 0
    for i in range(4):
        total += i + 1
        if i >= stop:
            if kind == "return":
                return total
            if kind == "break":
                break
            continue
        total += 2 * (i + 1)
    return total + 100


def _memory_of_process() -> int:
    """The number of bytes of physical memory that this process uses."""
    with open("/proc/self/statm") as statistics:
        return int(statistics.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def _check_jumps(sdfg: dace.SDFG, kind: str, offset: int = 0) -> None:
    """Checks the results of an SDFG with a jump, and that it frees its arrays."""
    program = sdfg.compile()
    for stop in (0, 1, 4):
        for run in range(12):
            if run == 2:
                memory = _memory_of_process()
            result = np.zeros(1)
            program(A=result, stop=stop)
            assert result[0] == _python_with_jump(kind, stop) + offset
        leaked_arrays = (_memory_of_process() - memory) / (JUMP_ARRAY_SIZE * 8)
        assert leaked_arrays < 5, f"Leaks memory if stop is {stop}"  # At least one in each of ten runs


@pytest.mark.parametrize("kind", ("break", "continue", "return"))
@pytest.mark.parametrize(
    "size, lifetime",
    (
        (f"{JUMP_ARRAY_SIZE}", AllocationLifetime.Automatic),
        (f"(i + {JUMP_ARRAY_SIZE})", AllocationLifetime.Automatic),
        (f"{JUMP_ARRAY_SIZE}", AllocationLifetime.Region(levels_up=0)),
    ),
    ids=("before_loop", "size_changes_in_loop", "in_region"),
)
def test_jump_frees_arrays(kind, size, lifetime):
    """A jump out of a region frees the arrays that are allocated at that point, and no others."""
    name = f"jump_{kind}_{'changes' if 'i' in size else 'fixed'}_{'automatic' if lifetime.is_automatic else 'region'}"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*cannot have the lifetime.*")
        _check_jumps(_sdfg_with_jump(name, kind, size, lifetime), kind)


@pytest.mark.parametrize("inline", (False, True))
def test_return_in_nested_sdfg(inline):
    """A return only leaves the nested SDFG, also if its code is inlined, and frees the arrays of both SDFGs."""
    nested = _sdfg_with_jump("nested", "return", f"(i + {JUMP_ARRAY_SIZE})", AllocationLifetime.Automatic)
    nested.replace("A", "B")
    sdfg = dace.SDFG(f"return_in_nested_sdfg_{inline}")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_transient("tmp", [JUMP_ARRAY_SIZE], dace.float64)
    sdfg.add_symbol("stop", dace.int64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(nested, {"B"}, {"B"}, symbol_mapping={"stop": "stop"})
    access = state.add_access("A")
    state.add_edge(state.add_access("A"), None, node, "B", dace.Memlet("A[0]"))
    state.add_edge(node, "B", access, None, dace.Memlet("A[0]"))
    fill, fill_exit = state.add_map("fill", {"j": f"0:{JUMP_ARRAY_SIZE}"})
    add = state.add_tasklet("add", {"total"}, {"out"}, "out = total + 1000")
    state.add_memlet_path(access, fill, add, dst_conn="total", memlet=dace.Memlet("A[0]"))
    tmp = state.add_access("tmp")
    state.add_memlet_path(add, fill_exit, tmp, src_conn="out", memlet=dace.Memlet("tmp[j]"))
    state.add_nedge(tmp, state.add_access("A"), dace.Memlet("tmp[3] -> [0]"))
    with dace.config.set_temporary("compiler", "inline_sdfgs", value=inline):
        _check_jumps(sdfg, "return", offset=1000)


def test_return_saves_instrumentation_report():
    """A return leads to the end of the SDFG, where, e.g., the instrumentation report is saved."""
    sdfg = _sdfg_with_jump("return_with_report", "return", "4", AllocationLifetime.Automatic)
    sdfg.instrument = dace.InstrumentationType.Timer
    for state in sdfg.states():
        state.instrument = dace.InstrumentationType.Timer
    sdfg.clear_instrumentation_reports()
    result = np.zeros(1)
    sdfg(A=result, stop=1)
    assert result[0] == _python_with_jump("return", 1)
    assert sdfg.get_latest_report() is not None


def test_region_with_continue():
    """An array can be allocated before a branch that may end the iteration, as the branch frees the array."""
    sdfg = dace.SDFG("region_with_continue")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_transient("tmp", [4], dace.float64, lifetime=AllocationLifetime.Region(levels_up=1))
    loop = LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    block = ConditionalBlock("conditional")
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    block.add_branch(CodeBlock("i >= 0"), branch)
    loop.add_node(block, is_start_block=True)
    body = branch.add_state("body", is_start_block=True)
    _add_uses(body, "i")
    skip = ContinueBlock("skip")
    branch.add_node(skip)
    branch.add_edge(body, skip, dace.InterstateEdge())
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*cannot have the lifetime.*")
        assert _loops_around_allocation(sdfg) == 1
    code = sdfg.generate_code()[0].clean_code
    assert re.search(r"(delete\[\] tmp|aligned_delete_array\(tmp, \d+\));\s*continue;", re.sub(r"////.*", "", code))
    result = np.zeros(1)
    sdfg(A=result)
    assert result[0] == 2


@pytest.mark.parametrize("consume", (False, True))
def test_scope_levels(consume):
    """The levels of scopes are the dataflow scopes around all uses, and the state."""
    for levels_up, expected in ((0, "inner"), (1, "outer"), (2, "state"), (-1, "state"), (-2, "outer"), (-3, "inner")):
        sdfg = dace.SDFG("scope_levels")
        sdfg.add_array("A", [1], dace.float64)
        lifetime = AllocationLifetime.Scope(levels_up=levels_up)
        sdfg.add_transient("tmp", [4], dace.float64, lifetime=lifetime)
        state = sdfg.add_state("state")
        if consume:
            sdfg.add_stream("S", dace.int64, transient=True)
            outer, outer_exit = state.add_consume("outer", ("p", "4"))
            state.add_edge(state.add_read("S"), None, outer, "IN_stream", dace.Memlet("S[0]"))
        else:
            outer, outer_exit = state.add_map("outer", {"i": "0:3"})
        inner, inner_exit = state.add_map("inner", {"j": "0:3"})
        state.add_nedge(outer, inner, dace.Memlet())
        write, read = state.add_tasklet("write", {}, {"out"}, "out = j"), state.add_tasklet("read", {"inp"}, {}, "pass")
        access = state.add_access("tmp")
        state.add_nedge(inner, write, dace.Memlet())
        state.add_edge(write, "out", access, None, dace.Memlet("tmp[0]"))
        state.add_edge(access, None, read, "inp", dace.Memlet("tmp[0]"))
        state.add_nedge(read, inner_exit, dace.Memlet())
        state.add_nedge(inner_exit, outer_exit, dace.Memlet())

        infer_types.set_default_schedule_and_storage_types(sdfg, None)
        codegen = framecode.DaCeCodeGenerator(sdfg)
        codegen.determine_allocation_lifetime(sdfg)
        (location,) = [scope for scope, entries in codegen.to_allocate.items() for e in entries if e[2].data == "tmp"]
        assert location is {"inner": inner, "outer": outer, "state": state}[expected]


def test_scope_lifetime_in_several_states():
    lifetime = AllocationLifetime.Scope(levels_up=-1)
    sdfg = _loop_sdfg("scope_in_several_states", True, carried=False, num_states=2, lifetime=lifetime)
    with pytest.warns(UserWarning, match="it is used in several states"):
        assert not _allocates_in_loop(sdfg)


def test_region_lifetime_of_scalar():
    sdfg = _loop_sdfg("region_lifetime_scalar", True, carried=False)
    sdfg.remove_data("tmp", validate=False)
    sdfg.add_scalar("tmp", dace.float64, transient=True, lifetime=AllocationLifetime.Region(levels_up=0))
    with pytest.warns(UserWarning, match="only arrays"):
        sdfg.generate_code()


@pytest.mark.parametrize("levels_up", (None, 0, 1, -1, -2))
def test_levels_do_not_cross_sdfgs(levels_up):
    """The loops around a nested SDFG are not levels for its containers, which are allocated in every call."""
    nested = dace.SDFG("nested")
    nested.add_array("A", [1], dace.float64)
    nested.add_symbol("i", dace.int64)
    nested.add_symbol("k", dace.int64)
    lifetime = AllocationLifetime.Automatic if levels_up is None else AllocationLifetime.Region(levels_up=levels_up)
    nested.add_transient("tmp", [4], dace.float64, lifetime=lifetime)
    inner = LoopRegion("inner", "k < 3", "k", "k = 0", "k = k + 1")
    nested.add_node(inner, is_start_block=True)
    _add_uses(inner.add_state("body", is_start_block=True), "i + k")

    sdfg = dace.SDFG(f"levels_do_not_cross_sdfgs_{levels_up}".replace("-", "m"))
    sdfg.add_array("A", [1], dace.float64)
    outer = LoopRegion("outer", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)
    state = outer.add_state("call", is_start_block=True)
    node = state.add_nested_sdfg(nested, {}, {"A"}, symbol_mapping={"i": "i"})
    state.add_edge(node, "A", state.add_access("A"), None, dace.Memlet("A[0]"))

    infer_types.set_default_schedule_and_storage_types(sdfg, None)
    codegen = framecode.DaCeCodeGenerator(sdfg)
    codegen.determine_allocation_lifetime(sdfg)
    (location,) = [
        scope for scope, entries in codegen.to_allocate.items() for e in entries if e[2].data == "tmp" and e[4]
    ]
    if levels_up in (0, -2):
        assert location is not nested and location.sdfg is nested  # In the inner loop
    else:
        assert location is nested
    result = np.zeros(1)
    sdfg(A=result)
    assert result[0] == 4


def test_array_passed_to_nested_sdfg_in_loop():
    """A loop carries an array that only nested SDFGs access. It must be allocated in the outer SDFG, once."""
    nested = dace.SDFG("nested")
    nested.add_array("tmp", [4], dace.float64)
    nested.add_symbol("i", dace.int64)
    state = nested.add_state()
    tasklet = state.add_tasklet("add", {"inp"}, {"out"}, "out = (0 if i == 0 else inp) + 1")
    state.add_edge(state.add_access("tmp"), None, tasklet, "inp", dace.Memlet("tmp[0]"))
    state.add_edge(tasklet, "out", state.add_access("tmp"), None, dace.Memlet("tmp[0]"))

    sdfg = dace.SDFG("array_passed_to_nested_sdfg_in_loop")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_transient("tmp", [4], dace.float64)
    loop = LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    node = state.add_nested_sdfg(nested, {"tmp"}, {"tmp"}, symbol_mapping={"i": "i"})
    state.add_edge(state.add_access("tmp"), None, node, "tmp", dace.Memlet("tmp[0:4]"))
    access = state.add_access("tmp")
    state.add_edge(node, "tmp", access, None, dace.Memlet("tmp[0:4]"))
    state.add_nedge(access, state.add_access("A"), dace.Memlet("tmp[0] -> [0]"))
    assert _loops_around_allocation(sdfg) == 0
    result = np.zeros(1)
    sdfg(A=result)
    assert result[0] == 3


@pytest.mark.parametrize(
    "lifetime, expected, levels_up",
    (
        (AllocationLifetime.Automatic, ("is_automatic",), None),
        (AllocationLifetime.Scope, ("is_automatic",), None),  # The former name of Automatic
        (AllocationLifetime.Scope(levels_up=0), ("is_scope",), 0),
        (AllocationLifetime.Scope(levels_up=-1), ("is_scope",), -1),
        (AllocationLifetime.Region, (), None),  # Not a lifetime without a level
        (AllocationLifetime.Region(levels_up=2), ("is_region",), 2),
        (AllocationLifetime.Region(levels_up=-1), ("is_region",), -1),
        (AllocationLifetime.Global, ("outlives_sdfg",), None),
        (AllocationLifetime.Persistent, ("outlives_sdfg", "outlives_call"), None),
        (AllocationLifetime.External, ("outlives_sdfg", "outlives_call"), None),
    ),
    ids=repr,
)
def test_lifetime_properties(lifetime, expected, levels_up):
    properties = {
        "is_automatic": lifetime.is_automatic,
        "is_scope": lifetime.is_scope,
        "is_region": lifetime.is_region,
        "outlives_sdfg": lifetime.outlives_sdfg,
        "outlives_call": lifetime.outlives_call,
    }
    assert tuple(name for name, value in properties.items() if value) == expected
    if levels_up is None:
        with pytest.raises(AttributeError):
            _ = lifetime.levels_up
    else:
        assert lifetime.levels_up == levels_up


def test_lifetime_aliases():
    """``State`` and ``SDFG`` are other names of the outermost scope and region, also in SDFGs saved before."""
    for name, lifetime in (
        ("State", AllocationLifetime.Scope(levels_up=-1)),
        ("SDFG", AllocationLifetime.Region(levels_up=-1)),
    ):
        assert AllocationLifetime[name] is lifetime
        assert name not in [member.name for member in AllocationLifetime]
        sdfg = dace.SDFG("lifetime_aliases")
        sdfg.add_transient("tmp", [4], dace.float64, lifetime=AllocationLifetime[name])
        saved = json.loads(json.dumps(sdfg.to_json()))
        assert dace.SDFG.from_json(saved).arrays["tmp"].lifetime is lifetime
        saved["attributes"]["_arrays"]["tmp"]["attributes"]["lifetime"] = name
        assert dace.SDFG.from_json(saved).arrays["tmp"].lifetime is lifetime
    assert AllocationLifetime.State is AllocationLifetime.Scope(levels_up=-1)
    assert AllocationLifetime.SDFG is AllocationLifetime.Region(levels_up=-1)


def test_lifetime_names():
    """The default was called ``Scope`` before, which must keep working, also in saved SDFGs."""
    descriptor = dace.data.Array(dace.float64, [4], transient=True)
    assert descriptor.lifetime is AllocationLifetime.Automatic
    assert not descriptor.toplevel
    descriptor.lifetime = AllocationLifetime.Region(levels_up=1)
    assert descriptor.toplevel
    descriptor.lifetime = AllocationLifetime.Scope
    assert descriptor.lifetime is AllocationLifetime.Automatic
    with pytest.raises(TypeError, match="needs a level"):
        descriptor.lifetime = AllocationLifetime.Region

    for lifetime in (
        AllocationLifetime.Automatic,
        AllocationLifetime.Scope(levels_up=0),
        AllocationLifetime.Region(levels_up=-2),
        AllocationLifetime.Persistent,
    ):
        sdfg = dace.SDFG("saved_lifetimes")
        sdfg.add_transient("tmp", [4], dace.float64, lifetime=lifetime)
        saved = json.loads(json.dumps(sdfg.to_json()))
        loaded = dace.SDFG.from_json(saved).arrays["tmp"].lifetime
        assert loaded == lifetime
        assert not loaded.is_template
    saved["attributes"]["_arrays"]["tmp"]["attributes"]["lifetime"] = "Scope"
    assert dace.SDFG.from_json(saved).arrays["tmp"].lifetime is AllocationLifetime.Automatic


def test_unstructured_loop_warns():
    """An array whose size is computed cannot be allocated before a loop that is not converted to a loop region."""
    sdfg = dace.SDFG("unstructured_loop_transient")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("size", [1], dace.int64)
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_symbol("t", dace.int64)
    sdfg.add_transient("tmp", [dace.symbolic.symbol("n")], dace.float64)
    sdfg.add_symbol("other", dace.int64)
    init = sdfg.add_state("init", is_start_block=True)
    guard, first, end = sdfg.add_state("guard"), sdfg.add_state("first"), sdfg.add_state("end")
    sdfg.add_edge(init, guard, dace.InterstateEdge(assignments={"t": "0", "other": "0", "n": "size[0]"}))
    sdfg.add_edge(guard, first, dace.InterstateEdge("t < 3"))
    sdfg.add_edge(guard, end, dace.InterstateEdge("t >= 3"))
    sdfg.add_edge(first, guard, dace.InterstateEdge(assignments={"t": "t + 1", "other": "other + 1"}))
    write = first.add_tasklet("write", {}, {"out"}, "out = t")
    access = first.add_access("tmp")
    first.add_edge(write, "out", access, None, dace.Memlet("tmp[0]"))
    read = first.add_tasklet("read", {"inp"}, {"out"}, "out = inp")
    first.add_edge(access, None, read, "inp", dace.Memlet("tmp[0]"))
    first.add_edge(read, "out", first.add_access("A"), None, dace.Memlet("A[0]"))
    with pytest.warns(UserWarning, match="allocated in every iteration"):
        sdfg.generate_code()


if __name__ == "__main__":
    for is_structured in (False, True):
        for states in (1, 2):
            for array_size in ("4", "n + 4"):
                test_loop_carries_transient(is_structured, states, array_size)
                test_region_lifetime_allocates_in_loop(is_structured, states, array_size)
    test_state_lifetime_allocates_in_loop()
    for level, num_loops in ((0, 3), (1, 2), (2, 1), (3, 0), (-1, 0), (-2, 1), (-3, 2), (-4, 3)):
        test_region_levels(level, num_loops)
    test_region_level_does_not_exist(7, 0)
    test_region_level_does_not_exist(-7, 3)
    for level, num_loops, has_warning in ((-1, 1, True), (-2, 1, False), (-3, 2, False), (0, 3, False)):
        test_region_changes_size(level, num_loops, has_warning)
    for region_kind in ("branch", "named region", "function call"):
        test_region_kinds(region_kind)
    test_region_with_continue()
    for jump_kind in ("break", "continue", "return"):
        test_jump_frees_arrays(jump_kind, f"{JUMP_ARRAY_SIZE}", AllocationLifetime.Automatic)
        test_jump_frees_arrays(jump_kind, f"(i + {JUMP_ARRAY_SIZE})", AllocationLifetime.Automatic)
        test_jump_frees_arrays(jump_kind, f"{JUMP_ARRAY_SIZE}", AllocationLifetime.Region(levels_up=0))
    test_return_in_nested_sdfg(False)
    test_return_in_nested_sdfg(True)
    test_return_saves_instrumentation_report()
    test_scope_levels(False)
    test_scope_levels(True)
    test_scope_lifetime_in_several_states()
    test_region_lifetime_of_scalar()
    for level in (None, 0, 1, -1, -2):
        test_levels_do_not_cross_sdfgs(level)
    test_array_passed_to_nested_sdfg_in_loop()
    test_lifetime_aliases()
    test_lifetime_names()
    test_lifetime_properties(AllocationLifetime.Scope(levels_up=-1), ("is_scope",), -1)
    test_lifetime_properties(AllocationLifetime.Region(levels_up=-1), ("is_region",), -1)
    test_lifetime_properties(AllocationLifetime.Persistent, ("outlives_sdfg", "outlives_call"), None)
    test_zeroed_transient_is_allocated_in_loop()
    test_loop_changes_size_of_transient()
    for array_size, num_loops in (("4", 0), ("n", 1), ("n + j", 2), ("n + j + k", 3)):
        test_nested_loops(array_size, num_loops)
    test_unstructured_loop_warns()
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
