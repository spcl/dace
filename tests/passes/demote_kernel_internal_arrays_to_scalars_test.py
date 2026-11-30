# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Unit tests for :class:`DemoteKernelInternalArraysToScalars`.

The pass is the inverse of ``PromoteScalarOutputsToArrays(gpu)``: a length-1 ``Array``
that lives entirely inside a ``GPU_Device`` kernel (and is not a kernel output)
is demoted back to a ``Scalar``. Genuine kernel outputs (``GPU_Global`` storage
or written across a ``GPU_Device`` ``MapExit``) and ``GPU_Shared`` arrays are
kept.
"""

import re

import dace
from dace import data, dtypes
from dace.transformation.passes.demote_kernel_internal_arrays_to_scalars import DemoteKernelInternalArraysToScalars
from dace.transformation.passes.gpu_specialization.codegen_preprocess_passes import InferDefaultSchedulesAndStorages
from dace.transformation.passes.scalar_promotion import written_by_gpu_map_exit

GPU_GLOBAL = dtypes.StorageType.GPU_Global
GPU_SHARED = dtypes.StorageType.GPU_Shared
REGISTER = dtypes.StorageType.Register
GPU_DEVICE = dtypes.ScheduleType.GPU_Device


def _kernel_with_inner(inner: dace.SDFG, in_conns, out_conns) -> dace.SDFG:
    """Wrap ``inner`` in a ``GPU_Device`` map: ``A[i] -> inner -> B[i]``."""
    sdfg = dace.SDFG("outer_" + inner.name)
    sdfg.add_array("A", (16,), dace.float64, storage=GPU_GLOBAL)
    sdfg.add_array("B", (16,), dace.float64, storage=GPU_GLOBAL)
    st = sdfg.add_state("main")
    entry, exit_ = st.add_map("kmap", dict(i="0:16"), schedule=GPU_DEVICE)
    n = st.add_nested_sdfg(inner, dict.fromkeys(in_conns), dict.fromkeys(out_conns))
    st.add_memlet_path(st.add_access("A"), entry, n, dst_conn="a", memlet=dace.Memlet("A[i]"))
    st.add_memlet_path(n, exit_, st.add_access("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    return sdfg


def _run(sdfg: dace.SDFG):
    InferDefaultSchedulesAndStorages().apply_pass(sdfg, {})
    return DemoteKernelInternalArraysToScalars().apply_pass(sdfg, {})


def test_kernel_internal_transient_demoted():
    """A length-1 Register transient inside a device function becomes a Scalar."""
    inner = dace.SDFG("roundtrip")
    inner.add_array("a", (1,), dace.float64)
    inner.add_array("b", (1,), dace.float64)
    inner.add_array("tmp", (1,), dace.float64, transient=True, storage=REGISTER)
    s = inner.add_state("s")
    t1 = s.add_tasklet("t1", {"x": None}, {"y": None}, "y = x + 1.0")
    t2 = s.add_tasklet("t2", {"x": None}, {"y": None}, "y = x * 2.0")
    tmp = s.add_access("tmp")
    s.add_edge(s.add_access("a"), None, t1, "x", dace.Memlet("a[0]"))
    s.add_edge(t1, "y", tmp, None, dace.Memlet("tmp[0]"))
    s.add_edge(tmp, None, t2, "x", dace.Memlet("tmp[0]"))
    s.add_edge(t2, "y", s.add_access("b"), None, dace.Memlet("b[0]"))

    sdfg = _kernel_with_inner(inner, {"a"}, {"b"})
    assert _run(sdfg) is not None
    assert isinstance(inner.arrays["tmp"], data.Scalar), inner.arrays["tmp"]


def test_gpu_global_len1_array_not_demoted():
    """A ``GPU_Global`` length-1 array (a promoted kernel output) is kept as an Array."""
    inner = dace.SDFG("keepglobal")
    inner.add_array("a", (1,), dace.float64)
    inner.add_array("b", (1,), dace.float64)
    inner.add_array("acc", (1,), dace.float64, transient=True, storage=GPU_GLOBAL)
    s = inner.add_state("s")
    t = s.add_tasklet("t", {"x": None}, {"y": None}, "y = x")
    acc = s.add_access("acc")
    s.add_edge(s.add_access("a"), None, t, "x", dace.Memlet("a[0]"))
    s.add_edge(t, "y", acc, None, dace.Memlet("acc[0]"))
    t2 = s.add_tasklet("t2", {"x": None}, {"y": None}, "y = x")
    s.add_edge(acc, None, t2, "x", dace.Memlet("acc[0]"))
    s.add_edge(t2, "y", s.add_access("b"), None, dace.Memlet("b[0]"))

    sdfg = _kernel_with_inner(inner, {"a"}, {"b"})
    _run(sdfg)
    assert isinstance(inner.arrays["acc"], data.Array), inner.arrays["acc"]


def test_gpu_shared_len1_array_not_demoted():
    """A ``GPU_Shared`` length-1 array (cross-thread) is kept as an Array."""
    inner = dace.SDFG("keepshared")
    inner.add_array("a", (1,), dace.float64)
    inner.add_array("b", (1,), dace.float64)
    inner.add_array("sh", (1,), dace.float64, transient=True, storage=GPU_SHARED)
    s = inner.add_state("s")
    t = s.add_tasklet("t", {"x": None}, {"y": None}, "y = x")
    sh = s.add_access("sh")
    s.add_edge(s.add_access("a"), None, t, "x", dace.Memlet("a[0]"))
    s.add_edge(t, "y", sh, None, dace.Memlet("sh[0]"))
    t2 = s.add_tasklet("t2", {"x": None}, {"y": None}, "y = x")
    s.add_edge(sh, None, t2, "x", dace.Memlet("sh[0]"))
    s.add_edge(t2, "y", s.add_access("b"), None, dace.Memlet("b[0]"))

    sdfg = _kernel_with_inner(inner, {"a"}, {"b"})
    _run(sdfg)
    assert isinstance(inner.arrays["sh"], data.Array), inner.arrays["sh"]


def test_kernel_output_written_across_gpu_exit_not_demoted():
    """A length-1 array written across a ``GPU_Device`` ``MapExit`` is a kernel output -> kept."""
    sdfg = dace.SDFG("kout")
    sdfg.add_array("A", (16,), dace.float64, storage=GPU_GLOBAL)
    sdfg.add_array("out", (1,), dace.float64, transient=True, storage=REGISTER)
    st = sdfg.add_state("main")
    entry, exit_ = st.add_map("kmap", dict(i="0:1"), schedule=GPU_DEVICE)
    t = st.add_tasklet("t", {"x": None}, {"y": None}, "y = x")
    st.add_memlet_path(st.add_access("A"), entry, t, dst_conn="x", memlet=dace.Memlet("A[i]"))
    st.add_memlet_path(t, exit_, st.add_access("out"), src_conn="y", memlet=dace.Memlet("out[0]"))

    InferDefaultSchedulesAndStorages().apply_pass(sdfg, {})
    assert written_by_gpu_map_exit(sdfg, "out") is True
    DemoteKernelInternalArraysToScalars().apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["out"], data.Array), sdfg.arrays["out"]


def test_non_gpu_len1_array_untouched():
    """Outside any GPU kernel, length-1 arrays are left alone (this is a GPU-codegen pass)."""
    sdfg = dace.SDFG("host_non_gpu_len1_array_untouched")
    sdfg.add_array("a", (1,), dace.float64, transient=True)
    sdfg.add_array("b", (1,), dace.float64)
    st = sdfg.add_state("s")
    t = st.add_tasklet("t", {"x": None}, {"y": None}, "y = x")
    st.add_edge(st.add_access("a"), None, t, "x", dace.Memlet("a[0]"))
    st.add_edge(t, "y", st.add_access("b"), None, dace.Memlet("b[0]"))

    InferDefaultSchedulesAndStorages().apply_pass(sdfg, {})
    assert DemoteKernelInternalArraysToScalars().apply_pass(sdfg, {}) is None
    assert isinstance(sdfg.arrays["a"], data.Array)


def _build_block_reduction() -> dace.SDFG:
    """A kernel whose length-1 ``tB`` is the output of a cub block ``Reduce``.

    The schedules and storages are DECLARED rather than derived: ``Reduce`` with the ``CUDA
    (block)`` implementation rejects anything but GPU register operands, and this fixture is about
    what the demotion pass does to ``tB``, not about which placement an offloader arrives at.
    """
    from dace.memlet import Memlet

    sdfg = dace.SDFG("block_reduction")
    sdfg.add_array("A", (128,), dace.float32, storage=GPU_GLOBAL)
    sdfg.add_array("B", (2,), dace.float32, storage=GPU_GLOBAL)
    sdfg.add_transient("tA", (2,), dace.float32, storage=REGISTER)
    sdfg.add_transient("tB", (1,), dace.float32, storage=REGISTER)  # length-1 reduce output
    state = sdfg.add_state("a")
    A, B = state.add_access("A"), state.add_access("B")
    me, mx = state.add_map("mymap", dict(bi="0:2"), schedule=GPU_DEVICE)
    mei, mxi = state.add_map("mymap2", dict(i="0:32"), schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    red = state.add_reduce("lambda a, b: a + b", None, 0)
    red.implementation = "CUDA (block)"
    tA, tB = state.add_access("tA"), state.add_access("tB")
    wt = state.add_tasklet("writeout", {"inp": None}, {"out": None}, "if i == 0: out = inp")
    state.add_edge(A, None, me, None, Memlet.simple(A, "0:128"))
    state.add_edge(me, None, mei, None, Memlet.simple(A, "(64*bi):(64*bi+64)"))
    state.add_edge(mei, None, tA, None, Memlet.simple("A", "(64*bi+2*i):(64*bi+2*i+2)"))
    state.add_edge(tA, None, red, "_in", Memlet.simple(tA, "0:2"))
    state.add_edge(red, "_out", tB, None, Memlet.simple(tB, "0"))
    state.add_edge(tB, None, wt, "inp", Memlet.simple(tB, "0"))
    state.add_edge(wt, "out", mxi, None, Memlet.simple("B", "bi", num_accesses=-1))
    state.add_edge(mxi, None, mx, None, Memlet.simple(B, "bi"))
    state.add_edge(mx, None, B, None, Memlet.simple(B, "0:2"))
    sdfg.fill_scope_connectors()
    return sdfg


def test_library_node_output_not_demoted():
    """Run directly on the *un-expanded* SDFG: the reduce is still a ``LibraryNode``, so its length-1
    output ``tB`` must be kept (library nodes emit their own ``buf[0]`` indexing)."""
    sdfg = _build_block_reduction()
    InferDefaultSchedulesAndStorages().apply_pass(sdfg, {})
    DemoteKernelInternalArraysToScalars().apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["tB"], data.Array), sdfg.arrays["tB"]


# Reproducer: [GPU codegen] Fix demotion pass: NestedSDFG crash + post-expansion cub reduce (f3121cb81b)
def test_block_reduce_output_not_scalarized_end_to_end():
    """End-to-end through the experimental GPU codegen pipeline (text-gen only, no GPU needed).

    ``ExpandLibraryNodes`` runs *before* this pass, turning the cub block ``Reduce`` into a C++
    tasklet that writes ``tB[0]`` as raw text -- so by pass time there is no ``LibraryNode`` to key
    on, only the non-Python tasklet. ``tB`` must still be kept; otherwise codegen emits
    ``float tB; ... tB[0] = gpucub::BlockReduce...`` (the CI compile failure). This is the regression a
    direct (un-expanded) pass invocation does not catch.
    """
    sdfg = _build_block_reduction()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        code = "\n".join(o.code for o in sdfg.generate_code())
    assert not re.search(r"\bfloat\s+tB\s*;", code), "reduce output tB was wrongly scalarized"


# Reproducer: [GPU codegen] Fix demotion pass: NestedSDFG crash + post-expansion cub reduce (f3121cb81b)
def test_cpp_tasklet_neighbor_not_demoted():
    """A length-1 array written by a non-Python (C++) tasklet inside a GPU kernel is kept: raw C++
    ``buf[0]`` indexing is opaque to the scalar-conversion rewrite (the post-expansion cub case)."""
    sdfg = dace.SDFG("cpptask")
    sdfg.add_array("A", (16,), dace.float64, storage=GPU_GLOBAL)
    sdfg.add_array("B", (16,), dace.float64, storage=GPU_GLOBAL)
    sdfg.add_transient("buf", (1,), dace.float64, storage=REGISTER)
    st = sdfg.add_state("m")
    e, x = st.add_map("k", dict(i="0:16"), schedule=GPU_DEVICE)
    tc = st.add_tasklet("cpp", {"inp": None}, {"outp": None}, "outp = inp;", language=dtypes.Language.CPP)
    tp = st.add_tasklet("py", {"inp": None}, {"outp": None}, "outp = inp")
    buf = st.add_access("buf")
    st.add_memlet_path(st.add_access("A"), e, tc, dst_conn="inp", memlet=dace.Memlet("A[i]"))
    st.add_edge(tc, "outp", buf, None, dace.Memlet("buf[0]"))
    st.add_edge(buf, None, tp, "inp", dace.Memlet("buf[0]"))
    st.add_memlet_path(tp, x, st.add_access("B"), src_conn="outp", memlet=dace.Memlet("B[i]"))

    InferDefaultSchedulesAndStorages().apply_pass(sdfg, {})
    DemoteKernelInternalArraysToScalars().apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["buf"], data.Array), sdfg.arrays["buf"]


# Reproducer: [GPU codegen] Fix demotion pass: NestedSDFG crash + post-expansion cub reduce (f3121cb81b)
def test_nested_sdfg_neighbor_does_not_crash():
    """A length-1 array adjacent to a ``NestedSDFG`` inside a GPU kernel must not crash the pass.

    ``NestedSDFG`` carries no ``schedule`` (neither the node nor its inner SDFG), so probing it for
    one raised ``AttributeError`` -- the cause of the bulk CI failures. A nested SDFG is a sequential
    device function, so the buffer feeding it stays demotable here.
    """
    inner = dace.SDFG("inner_nested_sdfg_neighbor_does_not_crash")
    inner.add_array("a", (1,), dace.float64)
    inner.add_array("b", (1,), dace.float64)
    s = inner.add_state("s")
    t = s.add_tasklet("t", {"x": None}, {"y": None}, "y = x")
    s.add_edge(s.add_access("a"), None, t, "x", dace.Memlet("a[0]"))
    s.add_edge(t, "y", s.add_access("b"), None, dace.Memlet("b[0]"))

    sdfg = dace.SDFG("outer_nested_sdfg_neighbor_does_not_crash")
    sdfg.add_array("A", (16,), dace.float64, storage=GPU_GLOBAL)
    sdfg.add_array("B", (16,), dace.float64, storage=GPU_GLOBAL)
    sdfg.add_transient("buf", (1,), dace.float64, storage=REGISTER)
    st = sdfg.add_state("m")
    e, x = st.add_map("k", dict(i="0:16"), schedule=GPU_DEVICE)
    t0 = st.add_tasklet("seed", {"x": None}, {"y": None}, "y = x")
    n = st.add_nested_sdfg(inner, {"a": None}, {"b": None})
    buf = st.add_access("buf")
    st.add_memlet_path(st.add_access("A"), e, t0, dst_conn="x", memlet=dace.Memlet("A[i]"))
    st.add_edge(t0, "y", buf, None, dace.Memlet("buf[0]"))
    st.add_edge(buf, None, n, "a", dace.Memlet("buf[0]"))
    st.add_memlet_path(n, x, st.add_access("B"), src_conn="b", memlet=dace.Memlet("B[i]"))

    InferDefaultSchedulesAndStorages().apply_pass(sdfg, {})
    # Must not raise AttributeError; buf (fed to a sequential device function) is demotable.
    DemoteKernelInternalArraysToScalars().apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["buf"], data.Scalar), sdfg.arrays["buf"]


def test_a_kernel_scalar_passed_to_a_nested_sdfg_is_a_scalar_there():
    """A value already a ``Scalar`` inside the kernel, passed to a nested SDFG (a device function) whose connector is a
    length-1 array, becomes a ``Scalar`` in the callee too: the callee takes ``T``, not a ``T*`` indexed at ``[0]``.
    The callee's connector to the kernel output ``B[i]`` stays an array."""
    inner = dace.SDFG("inner_kernel_scalar_follows")
    inner.add_array("a", (1,), dace.float64)
    inner.add_array("b", (1,), dace.float64)
    s = inner.add_state("s")
    t = s.add_tasklet("t", {"x": None}, {"y": None}, "y = x + 1.0")
    s.add_edge(s.add_access("a"), None, t, "x", dace.Memlet("a[0]"))
    s.add_edge(t, "y", s.add_access("b"), None, dace.Memlet("b[0]"))

    sdfg = dace.SDFG("outer_kernel_scalar_follows")
    sdfg.add_array("A", (16,), dace.float64, storage=GPU_GLOBAL)
    sdfg.add_array("B", (16,), dace.float64, storage=GPU_GLOBAL)
    sdfg.add_scalar("val", dace.float64, transient=True, storage=REGISTER)
    st = sdfg.add_state("m")
    e, x = st.add_map("k", dict(i="0:16"), schedule=GPU_DEVICE)
    seed = st.add_tasklet("seed", {"x": None}, {"y": None}, "y = 2.0 * x")
    n = st.add_nested_sdfg(inner, {"a": None}, {"b": None})
    val = st.add_access("val")
    st.add_memlet_path(st.add_access("A"), e, seed, dst_conn="x", memlet=dace.Memlet("A[i]"))
    st.add_edge(seed, "y", val, None, dace.Memlet("val"))
    st.add_edge(val, None, n, "a", dace.Memlet("val"))
    st.add_memlet_path(n, x, st.add_access("B"), src_conn="b", memlet=dace.Memlet("B[i]"))

    InferDefaultSchedulesAndStorages().apply_pass(sdfg, {})
    assert DemoteKernelInternalArraysToScalars().apply_pass(sdfg, {}) is not None
    assert type(inner.arrays["a"]) is data.Scalar, inner.arrays["a"]
    assert type(inner.arrays["b"]) is data.Array, inner.arrays["b"]
    # The caller passes the value: its connector is the scalar type, not a pointer to one.
    assert n.in_connectors["a"] == dace.float64, n.in_connectors


def test_gpu_scheduled_nested_map_boundary_not_demoted():
    """A length-1 array on the boundary of a GPU-scheduled *nested* map (a thread-block sub-kernel)
    is kept -- it is a multi-thread buffer, not a single per-thread value."""
    sdfg = dace.SDFG("nestedgpu")
    sdfg.add_array("A", (16,), dace.float64, storage=GPU_GLOBAL)
    sdfg.add_array("B", (16,), dace.float64, storage=GPU_GLOBAL)
    sdfg.add_transient("buf", (1,), dace.float64, storage=REGISTER)
    st = sdfg.add_state("main")
    dev_e, dev_x = st.add_map("dev", dict(i="0:16"), schedule=GPU_DEVICE)
    # A nested GPU thread-block map writes the length-1 buffer.
    tb_e, tb_x = st.add_map("tb", dict(j="0:1"), schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    t = st.add_tasklet("t", {"x": None}, {"y": None}, "y = x")
    buf = st.add_access("buf")
    st.add_memlet_path(st.add_access("A"), dev_e, tb_e, t, dst_conn="x", memlet=dace.Memlet("A[i]"))
    st.add_memlet_path(t, tb_x, buf, src_conn="y", memlet=dace.Memlet("buf[0]"))
    st.add_memlet_path(buf, dev_x, st.add_access("B"), memlet=dace.Memlet("B[i]"))

    InferDefaultSchedulesAndStorages().apply_pass(sdfg, {})
    DemoteKernelInternalArraysToScalars().apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["buf"], data.Array), sdfg.arrays["buf"]


if __name__ == "__main__":
    test_kernel_internal_transient_demoted()
    test_gpu_global_len1_array_not_demoted()
    test_gpu_shared_len1_array_not_demoted()
    test_kernel_output_written_across_gpu_exit_not_demoted()
    test_non_gpu_len1_array_untouched()
    test_library_node_output_not_demoted()
    test_block_reduce_output_not_scalarized_end_to_end()
    test_cpp_tasklet_neighbor_not_demoted()
    test_nested_sdfg_neighbor_does_not_crash()
    test_a_kernel_scalar_passed_to_a_nested_sdfg_is_a_scalar_there()
    test_gpu_scheduled_nested_map_boundary_not_demoted()
