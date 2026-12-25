# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression tests for GPU ML kernel build failures."""

import ast
import re

import numpy as np
import pytest

import dace
from dace import Config, dtypes
from dace.config import set_temporary
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.libraries.tileops import TileBinop, TileGather, TileITE
from dace.sdfg.validation import validate_sdfg
from dace.symbolic import symbols_in_ast
from dace.transformation.dataflow.add_threadblock_map import spill_block_threads, validate_block_size_limits
from dace.transformation.dataflow.map_fission import MapFission
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.gpu_specialization.tile_kernels_coalesced import TileKernelsCoalesced
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator
from dace.transformation.passes.vectorization.convert_tasklets_to_tile_ops import ConvertTaskletsToTileOps
from dace.transformation.passes.vectorization.utils.map_predicates import STRIDED_MAPS_KEY, TILE_WIDTHS_KEY
from dace.transformation.passes.vectorization.utils.pass_invariants import no_widened_scalar_tasklets


def test_copy_and_fill_connector_collision_with_parent_in_out():
    """A copy or fill of a part of ``_in`` and ``_out``, as in an expanded ``Reduce``: its nested SDFG holds the whole
    arrays under their names, which its tasklet used for its connectors (softmax)."""
    sdfg = dace.SDFG("copy_fill_in_out_collision")
    sdfg.add_array("_in", [4, 8], dace.float64)
    sdfg.add_array("_out", [4, 8], dace.float64)

    fill_state = sdfg.add_state("fill_state", is_start_block=True)
    fill = FillLibraryNode("fill_out", value=2.5)
    fill.implementation = "pure"
    fill_state.add_node(fill)
    fill_state.add_edge(
        fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, fill_state.add_write("_out"), None, dace.Memlet("_out[1, 0:8]")
    )

    copy_state = sdfg.add_state_after(fill_state, "copy_state")
    copy = CopyLibraryNode("copy__in_to__out")
    copy.implementation = "MappedTasklet"
    copy_state.add_node(copy)
    copy_state.add_edge(
        copy_state.add_read("_in"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("_in[1, 0:8]")
    )
    copy_state.add_edge(
        copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, copy_state.add_write("_out"), None, dace.Memlet("_out[2, 0:8]")
    )

    sdfg.expand_library_nodes()
    sdfg.validate()

    inp, out = np.random.default_rng(0).random((4, 8)), np.zeros((4, 8))
    expected = out.copy()
    expected[1], expected[2] = 2.5, inp[1]
    sdfg(_in=inp, _out=out)
    np.testing.assert_allclose(out, expected)


def test_tile_kernels_coalesced_and_spill_clamp_z_block_size():
    """Permuting or spilling threads into ``blockDim.z`` must respect ``block_size_lastdim_limit``."""
    sdfg = dace.SDFG("tile_coalesced_z_clamp")
    sdfg.add_array("A", [16, 256, 64], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [16, 256, 64], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("s0", is_start_block=True)
    me, mx = state.add_map(
        "kmap",
        {"k": "0:64", "j": "0:16", "i": "0:256"},
        schedule=dtypes.ScheduleType.GPU_Device,
    )
    # CUDA order is reversed map params: x=i (128), y=j (2), z=k (1).
    # Access A[j, i, k] makes k the coalesced axis, moving i (128) into z.
    me.map.gpu_block_size = [128, 2, 1]
    t = state.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    state.add_memlet_path(state.add_read("A"), me, t, dst_conn="inp", memlet=dace.Memlet("A[j, i, k]"))
    state.add_memlet_path(t, mx, state.add_write("B"), src_conn="out", memlet=dace.Memlet("B[j, i, k]"))

    TileKernelsCoalesced().apply_pass(sdfg, {})
    lastdim_limit = int(Config.get("compiler", "cuda", "block_size_lastdim_limit"))
    gpu_maps = [
        node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    assert len(gpu_maps) == 1
    assert gpu_maps[0].map.gpu_block_size[2] <= lastdim_limit
    validate_block_size_limits(gpu_maps[0], gpu_maps[0].map.gpu_block_size)

    spilled = spill_block_threads([1, 256, 1], [1, 1, 512])
    assert spilled[2] <= lastdim_limit


def test_map_fission_refuses_widening_transient_read_outside_map():
    """MapFission must not widen a border transient that is also accessed outside the fissioned map."""
    sdfg = dace.SDFG("fission_escaping_transient")
    sdfg.add_array("x", [4, 8], dace.float64)
    sdfg.add_array("out", [8], dace.float64)
    sdfg.add_transient("t", [1, 8], dace.float64)

    s0 = sdfg.add_state("compute", is_start_block=True)
    me, mx = s0.add_map("outer", {"k": "0:8"})
    t_inner = s0.add_access("t")
    # Direct copy from map_entry into transient t (not from a component_out).
    s0.add_memlet_path(s0.add_read("x"), me, t_inner, memlet=dace.Memlet(data="x", subset="0, k", other_subset="0, k"))

    # Two components inside outer map: one reads t as a whole slice (so t is not iteration-disjoint),
    # another writes out[k].
    t1 = s0.add_tasklet("c1", {"a"}, {"b"}, "b = a[k] + 1.0")
    t2 = s0.add_tasklet("c2", {"a"}, {"b"}, "b = a * 2.0")
    s0.add_edge(t_inner, None, t1, "a", dace.Memlet("t[0:1, 0:8]"))
    tmp_name, unused = sdfg.add_scalar("tmp", dace.float64, transient=True)
    tmp_an = s0.add_access(tmp_name)
    s0.add_edge(t1, "b", tmp_an, None, dace.Memlet(f"{tmp_name}[0]"))
    s0.add_edge(tmp_an, None, t2, "a", dace.Memlet(f"{tmp_name}[0]"))
    s0.add_memlet_path(t2, mx, s0.add_write("out"), src_conn="b", memlet=dace.Memlet("out[k]"))

    # Second state reads t outside the fissioned map.
    s1 = sdfg.add_state("use_outside")
    s1.add_nedge(s1.add_read("t"), s1.add_write("out"), dace.Memlet("t[0, 0:8]"))
    sdfg.add_edge(s0, s1, dace.InterstateEdge())

    sdfg.validate()
    assert not MapFission.can_be_applied_to(sdfg, map_entry=me)


def test_map_fission_widens_a_transient_wherever_a_nested_body_reads_it():
    """One state of the body fills ``t`` between maps, another reads it inside of one. The second state has no border
    array itself, and its memlet kept the old rank: "expected 3, got 2" (gemm_max_subtract_gelu)."""
    inner = dace.SDFG("body")
    inner.add_array("x", [4, 8], dace.float64)
    inner.add_array("out", [4], dace.float64)
    inner.add_transient("t", [8], dace.float64)
    inner.add_symbol("k", dace.int64)
    fill = inner.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet(
        "double",
        {"i": "0:8"},
        {"v": dace.Memlet("x[k, i]")},
        "o = 2 * v",
        {"o": dace.Memlet("t[i]")},
        external_edges=True,
    )
    total = inner.add_state_after(fill, "total")
    one, one_exit = total.add_map("one", {"u": "0:1"})
    reduction = total.add_reduce("lambda p, q: p + q", None, 0)
    read = total.add_access("t")
    total.add_nedge(one, read, dace.Memlet())
    total.add_edge(read, None, reduction, "_in", dace.Memlet("t[0:8]"))
    total.add_memlet_path(reduction, one_exit, total.add_write("out"), src_conn="_out", memlet=dace.Memlet("out[k]"))

    sdfg = dace.SDFG("fission_two_state_body")
    sdfg.add_array("x", [4, 8], dace.float64)
    sdfg.add_array("out", [4], dace.float64)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", {"k": "0:4"})
    nested = state.add_nested_sdfg(inner, {"x"}, {"out"}, symbol_mapping={"k": "k"})
    state.add_memlet_path(state.add_read("x"), rows, nested, dst_conn="x", memlet=dace.Memlet("x[0:4, 0:8]"))
    state.add_memlet_path(nested, rows_exit, state.add_write("out"), src_conn="out", memlet=dace.Memlet("out[0:4]"))

    MapFission.apply_to(sdfg, expr_index=1, map_entry=rows, nested_sdfg=nested)
    sdfg.validate()
    x, out = np.random.default_rng(0).random((4, 8)), np.zeros(4)
    sdfg(x=x, out=out)
    np.testing.assert_allclose(out, 2 * x.sum(axis=1))


def kernel_with_a_buffer(read_after: bool) -> dace.SDFG:
    """``for k: t[k, :] = x[k, :] ** 2; u[k] = 2 * (t[k, 0] + 1)``, with ``w = t`` after it if ``read_after``."""
    sdfg = dace.SDFG(f"kernel_with_a_buffer_{read_after}")
    sdfg.add_symbol("N", dace.int64)
    for name, shape in (("x", ["N", 512]), ("u", ["N"]), ("w", ["N", 512])):
        sdfg.add_array(name, shape, dace.float64)
    sdfg.add_transient("t", ["N", 512], dace.float64)
    sdfg.add_scalar("c", dace.float64, transient=True)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", {"k": "0:N"})
    fill, fill_exit = state.add_map("fill", {"i": "0:512"})
    square = state.add_tasklet("square", {"p"}, {"q"}, "q = p * p")
    first = state.add_tasklet("first", {"p"}, {"q"}, "q = p[0] + 1")
    second = state.add_tasklet("second", {"p"}, {"q"}, "q = 2 * p")
    buffer, scalar = state.add_access("t"), state.add_access("c")
    state.add_memlet_path(state.add_read("x"), rows, fill, square, dst_conn="p", memlet=dace.Memlet("x[k, i]"))
    state.add_memlet_path(square, fill_exit, buffer, src_conn="q", memlet=dace.Memlet("t[k, i]"))
    state.add_edge(buffer, None, first, "p", dace.Memlet("t[k, 0:512]"))
    state.add_edge(first, "q", scalar, None, dace.Memlet("c[0]"))
    state.add_edge(scalar, None, second, "p", dace.Memlet("c[0]"))
    state.add_memlet_path(second, rows_exit, state.add_write("u"), src_conn="q", memlet=dace.Memlet("u[k]"))
    if read_after:
        after = sdfg.add_state_after(state)
        after.add_nedge(after.add_read("t"), after.add_write("w"), dace.Memlet("t[0:N, 0:512]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("read_after", [False, True])
def test_a_kernel_splits_around_a_buffer_that_is_read_after_it(read_after: bool):
    """The offload nested the readers of ``t`` first. The nest takes all of ``t``, fission then has to widen it, which
    the read after the kernel forbids, and the offload failed. The fill is a kernel over both axes in either case."""
    sdfg = kernel_with_a_buffer(read_after)
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    kernels = [
        node.map.params
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    assert ["k", "i"] in kernels, kernels


COLS = dace.symbol("COLS", dtype=dace.int64, positive=True)
ROWS = dace.symbol("ROWS", dtype=dace.int64, positive=True)


@dace.program
def largest_from_here_on(x: dace.float64[ROWS, COLS], out: dace.float64[ROWS, COLS]):
    back = np.arange(COLS - 1, -1, -1)
    turned = x[:, back]
    scanned = np.maximum.accumulate(turned, axis=-1)
    out[:] = scanned[:, back]


def test_a_scan_beside_the_fill_of_its_input_stays_one_kernel():
    """Reproducer (max_filter): the kernel that turns the rows and scans them splits around ``turned``. A later kernel
    reads ``scanned``, and for that the first element of the scan became a kernel of its own, in front of the rest."""
    sdfg = largest_from_here_on.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    sdfg.validate()
    writers = [
        node
        for state in sdfg.states()
        for node in state.nodes()
        if isinstance(node, dace.nodes.MapExit)
        and node.map.schedule == dtypes.ScheduleType.GPU_Device
        and any(edge.data.data == "scanned" for edge in state.out_edges(node))
    ]
    assert len(writers) == 1, writers


def test_symbols_in_ast_and_loop_to_map_ignore_inf_nan():
    """Reserved float literals ``inf`` and ``nan`` must not be treated as free SDFG symbols."""
    assert symbols_in_ast(ast.parse("x == inf or y != -nan")) == ["x", "y"]

    @dace.program
    def clamp_inf(inp: dace.float64[8], out: dace.float64[8]):
        for i in range(8):
            val = inp[i]
            if val == np.inf:
                val = -np.inf
            out[i] = val

    sdfg = clamp_inf.to_sdfg()
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.validate()

    inp = np.array([1.0, np.inf, -2.0, np.inf, 0.0, 3.0, -np.inf, 4.0], dtype=np.float64)
    out = np.zeros_like(inp)
    sdfg(inp=inp, out=out)
    expected = np.where(inp == np.inf, -np.inf, inp)
    np.testing.assert_array_equal(out, expected)


def test_const_assign_to_leading_unit_dim_tile_converts_to_tile_gather():
    """A zero-input constant assignment writing a ``(1, ..., 1, W)`` tile must convert to ``TileGather``."""
    outer = dace.SDFG("const_unit_dim_tile")
    outer.add_array("src", [8], dace.float64)
    outer.add_array("dst", [8], dace.float64)
    ostate = outer.add_state("s0", is_start_block=True)
    me, mx = ostate.add_map("tile_map", {"i": "0:8:2"})

    inner = dace.SDFG("tile_body")
    inner.add_array("src", [8], dace.float64)
    inner.add_array("dst", [8], dace.float64)
    inner.add_array("acc", [1, 1, 2], dace.float64, transient=True, storage=dtypes.StorageType.Register)
    inner.add_array("src_tile", [2], dace.float64, transient=True, storage=dtypes.StorageType.Register)
    inner.add_array("dst_tile", [2], dace.float64, transient=True, storage=dtypes.StorageType.Register)
    inner.add_symbol("i", dace.int64)

    istate = inner.add_state("body", is_start_block=True)
    full_t = istate.add_tasklet("_numpy_full_", set(), {"__out"}, "__out = 0.0")
    acc_an = istate.add_access("acc")
    src_tile_an = istate.add_access("src_tile")
    dst_tile_an = istate.add_access("dst_tile")
    add_t = istate.add_tasklet("_Add_", {"__in1", "__in2"}, {"__out"}, "__out = __in1 + __in2")
    istate.add_edge(full_t, "__out", acc_an, None, dace.Memlet("acc[0, 0, 0:2]"))
    istate.add_edge(istate.add_read("src"), None, src_tile_an, None, dace.Memlet("src[i:i+2]"))
    istate.add_edge(acc_an, None, add_t, "__in1", dace.Memlet("acc[0, 0, 0:2]"))
    istate.add_edge(src_tile_an, None, add_t, "__in2", dace.Memlet("src_tile[0:2]"))
    istate.add_edge(add_t, "__out", dst_tile_an, None, dace.Memlet("dst_tile[0:2]"))
    istate.add_edge(dst_tile_an, None, istate.add_write("dst"), None, dace.Memlet("dst[i:i+2]"))

    nsdfg = ostate.add_nested_sdfg(inner, {"src"}, {"dst"}, symbol_mapping={"i": "i"})
    ostate.add_memlet_path(ostate.add_read("src"), me, nsdfg, dst_conn="src", memlet=dace.Memlet("src[0:8]"))
    ostate.add_memlet_path(nsdfg, mx, ostate.add_write("dst"), src_conn="dst", memlet=dace.Memlet("dst[0:8]"))

    results = {TILE_WIDTHS_KEY: {me: (2,)}, STRIDED_MAPS_KEY: {me}}
    ConvertTaskletsToTileOps(widths=(2,)).apply_pass(outer, results)

    assert any(isinstance(n, TileGather) and n.src_kind == "Symbol" for n in istate.nodes())
    assert no_widened_scalar_tasklets(outer, (2,), results[TILE_WIDTHS_KEY]) is None
    outer.expand_library_nodes()
    validate_sdfg(outer)

    src = np.arange(8, dtype=np.float64) + 1.0
    dst = np.zeros(8, dtype=np.float64)
    outer(src=src, dst=dst)
    np.testing.assert_allclose(dst, src)


def test_widened_tile_ite_propagates_to_downstream_tile_binop():
    """Widening a transient in Phase 2 (TileITE) must upgrade already-converted downstream TileOps."""
    outer = dace.SDFG("tile_ite_widening_prop")
    outer.add_array("x", [8], dace.float64)
    outer.add_array("s_in", [1], dace.float64)
    outer.add_array("out", [8], dace.float64)
    ostate = outer.add_state("s0", is_start_block=True)
    me, mx = ostate.add_map("tile_map", {"i": "0:8:2"})

    inner = dace.SDFG("tile_body")
    inner.add_array("x", [8], dace.float64)
    inner.add_array("s_in", [1], dace.float64)
    inner.add_array("out", [8], dace.float64)
    inner.add_scalar("cond", dace.bool_, transient=True, storage=dtypes.StorageType.Register)
    inner.add_scalar("scale", dace.float64, transient=True, storage=dtypes.StorageType.Register)
    inner.add_scalar("sign_val", dace.float64, transient=True, storage=dtypes.StorageType.Register)
    inner.add_scalar("prod_val", dace.float64, transient=True, storage=dtypes.StorageType.Register)
    inner.add_array("x_tile", [2], dace.float64, transient=True, storage=dtypes.StorageType.Register)
    inner.add_array("out_tile", [2], dace.float64, transient=True, storage=dtypes.StorageType.Register)
    inner.add_symbol("i", dace.int64)

    istate = inner.add_state("body", is_start_block=True)
    # Add downstream binop BEFORE the ITE tasklet so Phase 1 converts binop while sign_val is still Scalar.
    sign_an = istate.add_access("sign_val")
    scale_an = istate.add_access("scale")
    prod_an = istate.add_access("prod_val")
    cond_an = istate.add_access("cond")
    x_tile_an = istate.add_access("x_tile")
    out_tile_an = istate.add_access("out_tile")

    mult_t = istate.add_tasklet("mult", {"a", "b"}, {"c"}, "c = a * b")
    add_t = istate.add_tasklet("add", {"a", "b"}, {"c"}, "c = a + b")
    cond_t = istate.add_tasklet("cmp_cond", {"a"}, {"c"}, "c = a < 0.0")
    scale_t = istate.add_tasklet("mk_scale", set(), {"c"}, "c = 3.0")
    ite_t = istate.add_tasklet("where_sign", {"cond"}, {"o"}, "o = -1.0 if cond else 1.0")

    istate.add_edge(istate.add_read("s_in"), None, cond_t, "a", dace.Memlet("s_in[0]"))
    istate.add_edge(cond_t, "c", cond_an, None, dace.Memlet("cond[0]"))
    istate.add_edge(scale_t, "c", scale_an, None, dace.Memlet("scale[0]"))
    istate.add_edge(cond_an, None, ite_t, "cond", dace.Memlet("cond[0]"))
    istate.add_edge(ite_t, "o", sign_an, None, dace.Memlet("sign_val[0]"))
    istate.add_edge(sign_an, None, mult_t, "a", dace.Memlet("sign_val[0]"))
    istate.add_edge(scale_an, None, mult_t, "b", dace.Memlet("scale[0]"))
    istate.add_edge(mult_t, "c", prod_an, None, dace.Memlet("prod_val[0]"))
    istate.add_edge(istate.add_read("x"), None, x_tile_an, None, dace.Memlet("x[i:i+2]"))
    istate.add_edge(prod_an, None, add_t, "a", dace.Memlet("prod_val[0]"))
    istate.add_edge(x_tile_an, None, add_t, "b", dace.Memlet("x_tile[0:2]"))
    istate.add_edge(add_t, "c", out_tile_an, None, dace.Memlet("out_tile[0:2]"))
    istate.add_edge(out_tile_an, None, istate.add_write("out"), None, dace.Memlet("out[i:i+2]"))

    nsdfg = ostate.add_nested_sdfg(inner, {"x", "s_in"}, {"out"}, symbol_mapping={"i": "i"})
    ostate.add_memlet_path(ostate.add_read("x"), me, nsdfg, dst_conn="x", memlet=dace.Memlet("x[0:8]"))
    ostate.add_memlet_path(ostate.add_read("s_in"), me, nsdfg, dst_conn="s_in", memlet=dace.Memlet("s_in[0:1]"))
    ostate.add_memlet_path(nsdfg, mx, ostate.add_write("out"), src_conn="out", memlet=dace.Memlet("out[0:8]"))

    results = {TILE_WIDTHS_KEY: {me: (2,)}, STRIDED_MAPS_KEY: {me}}
    ConvertTaskletsToTileOps(widths=(2,)).apply_pass(outer, results)

    mult_nodes = [n for n in istate.nodes() if isinstance(n, TileBinop) and n.label.startswith("mult")]
    assert len(mult_nodes) == 1
    assert mult_nodes[0].kind_a == "Tile"
    assert isinstance(inner.arrays["prod_val"], dace.data.Array) and tuple(inner.arrays["prod_val"].shape) == (2,)
    assert any(isinstance(n, TileITE) for n in istate.nodes())

    outer.expand_library_nodes()
    outer.validate()
    x = np.arange(8, dtype=np.float64)
    s_in = np.array([-1.0], dtype=np.float64)
    out = np.zeros(8, dtype=np.float64)
    outer(x=x, s_in=s_in, out=out)
    np.testing.assert_allclose(out, x - 3.0)


def test_ceiling_int64_cpu_compiles_and_runs():
    """``ceiling`` in ``dace/math.h`` must resolve unambiguously for ``int64`` as well as ``int32``/floats."""
    sdfg = dace.SDFG("ceiling_int64_cpu")
    sdfg.add_array("inp", [4], dace.int64)
    sdfg.add_array("out", [4], dace.int64)
    state = sdfg.add_state("s0", is_start_block=True)
    state.add_mapped_tasklet(
        "ceil_i64",
        {"i": "0:4"},
        {"a": dace.Memlet("inp[i]")},
        "b = ceiling(a);",
        {"b": dace.Memlet("out[i]")},
        language=dtypes.Language.CPP,
        external_edges=True,
    )
    inp = np.array([-3, 0, 5, 10**12], dtype=np.int64)
    out = np.zeros(4, dtype=np.int64)
    sdfg(inp=inp, out=out)
    np.testing.assert_array_equal(out, inp)


@pytest.mark.parametrize("implementation", ["legacy", "experimental"])
def test_a_launch_does_not_name_the_type_dim3(implementation: str):
    """A size symbol named ``dim3`` is a parameter of the launching function and hid the type (max_pooling_3d). The
    front end of nvcc 12.9 prints ``::dim3(16, 8, 4)`` back as ``struct dim3(16, 8, 4)``, which does not compile."""
    sdfg = dace.SDFG(f"launch_dim3_{implementation}")
    sdfg.add_symbol("dim3", dace.int64)
    sdfg.add_array("a", ["dim3"], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_state().add_mapped_tasklet(
        "scale",
        {"i": "0:dim3"},
        {"x": dace.Memlet("a[i]")},
        "y = 2 * x",
        {"y": dace.Memlet("a[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    with set_temporary("compiler", "cuda", "implementation", value=implementation):
        code = "".join(obj.clean_code for obj in sdfg.generate_code())
    launches = re.findall(r"(\w*)dim3\(", code)
    assert len(launches) >= 2 and set(launches) == {"gpu_launch_"}, launches


@pytest.mark.gpu
def test_cuda_launch_with_dim3_symbol_parameter():
    """A symbol parameter named ``dim3`` must not hide CUDA's type ``dim3`` in kernel launches."""
    dim3 = dace.symbol("dim3", dtype=dace.int64)

    @dace.program
    def scale_dim3(a: dace.float64[dim3], b: dace.float64[dim3]):
        b[:] = a * 2.0

    sdfg = scale_dim3.to_sdfg()
    sdfg.apply_gpu_transformations()

    a = np.arange(16, dtype=np.float64)
    b = np.zeros(16, dtype=np.float64)
    sdfg(a=a, b=b, dim3=16)
    np.testing.assert_allclose(b, a * 2.0)


@pytest.mark.gpu
def test_cuda_ceiling_int64_compiles_and_runs():
    """``ceiling(int64_t)`` must compile and execute cleanly under nvcc."""
    sdfg = dace.SDFG("ceiling_int64_gpu")
    sdfg.add_array("inp", [4], dace.int64)
    sdfg.add_array("out", [4], dace.int64)
    state = sdfg.add_state("s0", is_start_block=True)
    state.add_mapped_tasklet(
        "ceil_i64",
        {"i": "0:4"},
        {"a": dace.Memlet("inp[i]")},
        "b = ceiling(a);",
        {"b": dace.Memlet("out[i]")},
        language=dtypes.Language.CPP,
        external_edges=True,
    )
    sdfg.apply_gpu_transformations()
    inp = np.array([-7, 0, 9, 10**11], dtype=np.int64)
    out = np.zeros(4, dtype=np.int64)
    sdfg(inp=inp, out=out)
    np.testing.assert_array_equal(out, inp)
