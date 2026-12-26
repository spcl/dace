# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow.trivial_tasklet_elimination import TrivialTaskletElimination
from dace.transformation.passes.canonicalize.eliminate_trivial_tasklets import EliminateTrivialTasklets

N = 10


def test_trivial_tasklet():
    ty_ = dace.int32
    sdfg = dace.SDFG("trivial_tasklet")
    sdfg.add_symbol("s", ty_)
    sdfg.add_array("v", (N,), ty_)
    st = sdfg.add_state()

    tmp1_name, _ = sdfg.add_scalar(sdfg.temp_data_name(), ty_, transient=True)
    tmp1_node = st.add_access(tmp1_name)
    init_tasklet = st.add_tasklet("init", {}, {"out"}, "out = s")
    st.add_edge(init_tasklet, "out", tmp1_node, None, dace.Memlet(tmp1_node.data))

    tmp2_name, _ = sdfg.add_scalar(sdfg.temp_data_name(), ty_, transient=True)
    tmp2_node = st.add_access(tmp2_name)
    copy_tasklet = st.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    st.add_edge(tmp1_node, None, copy_tasklet, "inp", dace.Memlet(tmp1_node.data))
    st.add_edge(copy_tasklet, "out", tmp2_node, None, dace.Memlet(tmp2_node.data))

    bcast_tasklet, _, _ = st.add_mapped_tasklet(
        "bcast",
        dict(i=f"0:{N}"),
        inputs={"inp": dace.Memlet(f"{tmp2_node.data}[0]")},
        input_nodes={tmp2_node.data: tmp2_node},
        code="out = inp",
        outputs={"out": dace.Memlet("v[i]")},
        external_edges=True,
    )

    sdfg.validate()
    tasklet_nodes = {x for x in st.nodes() if isinstance(x, dace.nodes.Tasklet)}
    assert tasklet_nodes == {init_tasklet, copy_tasklet, bcast_tasklet}

    count = sdfg.apply_transformations_repeated(TrivialTaskletElimination)
    assert count == 1

    assert len(st.out_edges(tmp1_node)) == 1
    assert st.out_edges(tmp1_node)[0].dst == tmp2_node

    tasklet_nodes = {x for x in st.nodes() if isinstance(x, dace.nodes.Tasklet)}
    assert tasklet_nodes == {init_tasklet, bcast_tasklet}


def test_trivial_tasklet_with_map():
    ty_ = dace.int32
    sdfg = dace.SDFG("trivial_tasklet_with_map")
    sdfg.add_symbol("s", ty_)
    sdfg.add_array("v", (N,), ty_)
    st = sdfg.add_state()

    tmp1_name, _ = sdfg.add_scalar(sdfg.temp_data_name(), ty_, transient=True)
    tmp1_node = st.add_access(tmp1_name)
    init_tasklet = st.add_tasklet("init", {}, {"out"}, "out = s")
    st.add_edge(init_tasklet, "out", tmp1_node, None, dace.Memlet(tmp1_node.data))

    me, mx = st.add_map("bcast", dict(i=f"0:{N}"))

    copy_tasklet = st.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    st.add_memlet_path(tmp1_node, me, copy_tasklet, dst_conn="inp", memlet=dace.Memlet(f"{tmp1_node.data}[0]"))
    tmp2_name, _ = sdfg.add_scalar(sdfg.temp_data_name(), ty_, transient=True)
    tmp2_node = st.add_access(tmp2_name)
    st.add_edge(copy_tasklet, "out", tmp2_node, None, dace.Memlet(tmp2_node.data))

    bcast_tasklet = st.add_tasklet("bcast", {"inp"}, {"out"}, "out = inp")
    st.add_edge(tmp2_node, None, bcast_tasklet, "inp", dace.Memlet(tmp2_node.data))
    st.add_memlet_path(bcast_tasklet, mx, st.add_access("v"), src_conn="out", memlet=dace.Memlet("v[i]"))

    sdfg.validate()
    tasklet_nodes = {x for x in st.nodes() if isinstance(x, dace.nodes.Tasklet)}
    assert tasklet_nodes == {init_tasklet, copy_tasklet, bcast_tasklet}

    # Only the MapEntry-sourced copy is eliminated. The stage-out tasklet (AccessNode -> tasklet
    # -> MapExit) is deliberately kept: splicing it away would leave a <scalar> -> MapExit edge
    # whose memlet names the outer array `v`, which the validator rejects. See the expr_index == 2
    # guard in TrivialTaskletElimination.can_be_applied.
    count = sdfg.apply_transformations_repeated(TrivialTaskletElimination)
    assert count == 1

    tasklet_nodes = {x for x in st.nodes() if isinstance(x, dace.nodes.Tasklet)}
    assert tasklet_nodes == {init_tasklet, bcast_tasklet}

    assert len(st.in_edges(tmp2_node)) == 1
    assert st.in_edges(tmp2_node)[0].src == me

    assert len(st.out_edges(tmp2_node)) == 1
    assert st.out_edges(tmp2_node)[0].dst == bcast_tasklet


def test_trivial_tasklet_with_implicit_cast():
    ty32_ = dace.int32
    ty64_ = dace.int64
    sdfg = dace.SDFG("trivial_tasklet_with_implicit_cast")
    sdfg.add_symbol("s", ty32_)
    sdfg.add_array("v", (N,), ty32_)
    st = sdfg.add_state()

    tmp1_name, _ = sdfg.add_scalar(sdfg.temp_data_name(), ty32_, transient=True)
    tmp1_node = st.add_access(tmp1_name)
    init_tasklet = st.add_tasklet("init", {}, {"out"}, "out = s")
    st.add_edge(init_tasklet, "out", tmp1_node, None, dace.Memlet(tmp1_node.data))

    me, mx = st.add_map("bcast", dict(i=f"0:{N}"))

    copy_tasklet = st.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    st.add_memlet_path(tmp1_node, me, copy_tasklet, dst_conn="inp", memlet=dace.Memlet(f"{tmp1_node.data}[0]"))
    tmp2_name, _ = sdfg.add_scalar(sdfg.temp_data_name(), ty64_, transient=True)
    tmp2_node = st.add_access(tmp2_name)
    st.add_edge(copy_tasklet, "out", tmp2_node, None, dace.Memlet(tmp2_node.data))

    bcast_tasklet = st.add_tasklet("bcast", {"inp"}, {"out"}, "out = inp")
    st.add_edge(tmp2_node, None, bcast_tasklet, "inp", dace.Memlet(tmp2_node.data))
    st.add_memlet_path(bcast_tasklet, mx, st.add_access("v"), src_conn="out", memlet=dace.Memlet("v[i]"))

    sdfg.validate()
    tasklet_nodes = {x for x in st.nodes() if isinstance(x, dace.nodes.Tasklet)}
    assert tasklet_nodes == {init_tasklet, copy_tasklet, bcast_tasklet}

    # not applied because of data types mismatch on read/write nodes
    count = sdfg.apply_transformations_repeated(TrivialTaskletElimination)
    assert count == 0


def _direct_copy_sdfg(name: str, in_ty, out_ty):
    """AccessNode -> copy tasklet -> AccessNode, with no enclosing map (expr_index 0)."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("s", in_ty)
    sdfg.add_array("v", (N,), out_ty)
    st = sdfg.add_state()

    tmp1_name, _ = sdfg.add_scalar(sdfg.temp_data_name(), in_ty, transient=True)
    tmp1_node = st.add_access(tmp1_name)
    init_tasklet = st.add_tasklet("init", {}, {"out"}, "out = s")
    st.add_edge(init_tasklet, "out", tmp1_node, None, dace.Memlet(tmp1_node.data))

    tmp2_name, _ = sdfg.add_scalar(sdfg.temp_data_name(), out_ty, transient=True)
    tmp2_node = st.add_access(tmp2_name)
    copy_tasklet = st.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    st.add_edge(tmp1_node, None, copy_tasklet, "inp", dace.Memlet(tmp1_node.data))
    st.add_edge(copy_tasklet, "out", tmp2_node, None, dace.Memlet(tmp2_node.data))

    st.add_mapped_tasklet(
        "bcast",
        dict(i=f"0:{N}"),
        inputs={"inp": dace.Memlet(f"{tmp2_node.data}[0]")},
        input_nodes={tmp2_node.data: tmp2_node},
        code="out = inp",
        outputs={"out": dace.Memlet("v[i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def test_trivial_tasklet_direct_cast_not_eliminated():
    """A direct AccessNode -> tasklet -> AccessNode copy across differing dtypes performs an
    implicit cast, so eliminating it into a plain memlet copy would silently drop the conversion.
    The dtype guard must therefore apply to expr_index 0 too, not only to the map-scoped forms."""
    sdfg = _direct_copy_sdfg("direct_cast", dace.int32, dace.int64)
    assert sdfg.apply_transformations_repeated(TrivialTaskletElimination) == 0


def test_trivial_tasklet_direct_same_dtype_eliminated():
    """The same shape with matching dtypes carries no cast, so it must still be eliminated --
    the guard must not refuse every direct copy."""
    sdfg = _direct_copy_sdfg("direct_same_dtype", dace.int32, dace.int32)
    assert sdfg.apply_transformations_repeated(TrivialTaskletElimination) > 0


def test_trivial_tasklet_map_source_preserves_offset_subset():
    """When the eliminated copy tasklet's source is a ``MapEntry``, the
    surviving edge must describe the read data and keep its offset subset.

    The edge leaves the map's ``OUT_a`` connector, so its memlet must have
    ``data == 'a'`` and the offset subset ``a[i + 1]``. Reusing the write
    memlet left ``data == 'a_idx'`` with the read offset stranded in
    ``other_subset`` -- an orientation inconsistent with the connector. It
    still validates and runs at this point, but a later re-lowering that reads
    ``.subset`` (e.g. ``MapToForLoop``) then drops the offset (``[0]``).
    """
    sym_n = dace.symbol("N")
    sdfg = dace.SDFG("tte_map_offset")
    sdfg.add_array("a", (sym_n,), dace.float64)
    sdfg.add_array("b", (sym_n,), dace.float64)
    sdfg.add_scalar("a_idx", dace.float64, transient=True)
    st = sdfg.add_state()
    a, b, aidx = st.add_access("a"), st.add_access("b"), st.add_access("a_idx")
    me, mx = st.add_map("m", dict(i="0:N-1"))
    copy_tasklet = st.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    mult = st.add_tasklet("mult", {"inp"}, {"out"}, "out = inp * 2.0")
    st.add_memlet_path(a, me, copy_tasklet, dst_conn="inp", memlet=dace.Memlet("a[i + 1]"))
    st.add_edge(copy_tasklet, "out", aidx, None, dace.Memlet("a_idx[0]"))
    st.add_edge(aidx, None, mult, "inp", dace.Memlet("a_idx[0]"))
    st.add_memlet_path(mult, mx, b, src_conn="out", memlet=dace.Memlet("b[i]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(TrivialTaskletElimination) == 1

    surviving = [
        e
        for st in sdfg.states()
        for e in st.edges()
        if isinstance(e.src, nodes.MapEntry) and isinstance(e.dst, nodes.AccessNode) and e.dst.data == "a_idx"
    ]
    assert len(surviving) == 1
    memlet = surviving[0].data
    # The edge leaves OUT_a, so it must describe ``a`` and keep the offset.
    assert memlet.data == "a", f"surviving edge must describe the read data 'a', got {memlet.data!r}"
    assert "i" in {str(s) for s in memlet.subset.free_symbols}, (
        f"per-iteration offset lost from the subset: {memlet.subset}"
    )


def test_trivial_tasklet_copy_at_map_exit_keeps_its_direction():
    """``a[6 + k, i] = a[5, i]`` through ``a -> copy -> MapExit`` (conv_2d's bottom padding rows): the spliced memlet
    names ``a`` at both ends, so the ``omp simd`` split of the map, which rebuilds it, reads ``subset`` as the source."""
    sdfg = dace.SDFG("trivial_tasklet_copy_at_map_exit_keeps_its_direction")
    sdfg.add_array("a", [8, 64], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(k="0:2", i="0:64"), schedule=dace.ScheduleType.CPU_Multicore)
    inner = state.add_access("a")
    top = state.add_tasklet("top", {"inp"}, {"out"}, "out = inp")
    bottom = state.add_tasklet("bottom", {"inp"}, {"out"}, "out = inp")
    state.add_memlet_path(state.add_read("a"), me, top, dst_conn="inp", memlet=dace.Memlet("a[2, i]"))
    state.add_edge(top, "out", inner, None, dace.Memlet("a[k, i]"))
    state.add_edge(inner, None, bottom, "inp", dace.Memlet("a[5, i]"))
    mx.add_in_connector("IN_a")
    mx.add_out_connector("OUT_a")
    state.add_edge(inner, None, mx, "IN_a", dace.Memlet("a[k, i]"))
    state.add_edge(bottom, "out", mx, "IN_a", dace.Memlet("a[6 + k, i]"))
    state.add_edge(mx, "OUT_a", state.add_write("a"), None, dace.Memlet("a[0:8, 0:64]"))
    sdfg.validate()
    assert EliminateTrivialTasklets().apply_pass(sdfg, {}) == 2
    a = np.arange(512.0).reshape(8, 64)
    ref = a.copy()
    ref[0:2] = ref[2]
    ref[6:8] = ref[5]
    sdfg(a=a)
    assert np.array_equal(a, ref), a


if __name__ == "__main__":
    test_trivial_tasklet()
    test_trivial_tasklet_with_map()
    test_trivial_tasklet_with_implicit_cast()
    test_trivial_tasklet_direct_cast_not_eliminated()
    test_trivial_tasklet_direct_same_dtype_eliminated()
    test_trivial_tasklet_map_source_preserves_offset_subset()
    test_trivial_tasklet_copy_at_map_exit_keeps_its_direction()
