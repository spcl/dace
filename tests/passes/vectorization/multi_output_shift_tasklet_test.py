# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-output shift tasklets: the deriche shift recurrence lowers with explicit order.

A tile body holding one multi-output shift tasklet (composite plus input copies
plus an output-to-output copy reading an earlier-assigned output, e.g.
``out_ym1 = out_y1``) is decomposed into single-op tasklets chained in statement
order, sharing identical subexpressions through one tile temp. Shapes the tile
ops cannot express (output read before its assignment, side-effecting calls,
duplicate same-array stores) still decline intact.
"""

import warnings

import numpy as np

import dace
from dace.libraries.tileops import TileBinop
from dace.memlet import Memlet
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.convert_tasklets_to_tile_ops import ConvertTaskletsToTileOps
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def build_shift_body():
    """Body NSDFG with one 4-output shift tasklet (deriche ``comp_y1`` shape)."""
    sdfg = dace.SDFG("shift_body")
    for name in ("IMG", "Y1"):
        sdfg.add_array(name, (8,), dace.float64, transient=False)
    state = sdfg.add_state("s")
    me, mx = state.add_map("k", {"ii": "0:8"})
    inner = dace.SDFG("body_shift")
    inner.add_array("img", (8,), dace.float64, transient=False)
    for name in ("xm1", "ym1", "ym2"):
        inner.add_array(name, (8,), dace.float64, transient=True)
    inner.add_array("y1", (8,), dace.float64, transient=False)
    init_state = inner.add_state("init")
    reset = init_state.add_tasklet(
        "reset", {}, {"r_xm1": None, "r_ym1": None, "r_ym2": None}, "r_xm1 = 0\nr_ym1 = 0\nr_ym2 = 0"
    )
    seed_xm1 = init_state.add_access("xm1")
    seed_ym1 = init_state.add_access("ym1")
    seed_ym2 = init_state.add_access("ym2")
    init_state.add_edge(reset, "r_xm1", seed_xm1, None, Memlet("xm1[0:8]"))
    init_state.add_edge(reset, "r_ym1", seed_ym1, None, Memlet("ym1[0:8]"))
    init_state.add_edge(reset, "r_ym2", seed_ym2, None, Memlet("ym2[0:8]"))
    instate = inner.add_state("body")
    inner.add_edge(init_state, instate, dace.InterstateEdge())
    read_an = {name: instate.add_access(name) for name in ("img", "xm1", "ym1", "ym2")}
    write_an = {name: instate.add_access(name) for name in ("y1", "xm1", "ym1", "ym2")}
    tasklet = instate.add_tasklet(
        "comp",
        {"in_img": None, "in_xm1": None, "in_ym1": None, "in_ym2": None},
        {"out_y1": None, "out_xm1": None, "out_ym1": None, "out_ym2": None},
        "out_y1 = 0.5 * in_img + 0.25 * in_xm1 + 0.1 * in_ym1 + 0.2 * in_ym2\n"
        "out_xm1 = in_img\n"
        "out_ym2 = in_ym1\n"
        "out_ym1 = out_y1",
    )
    instate.add_edge(read_an["img"], None, tasklet, "in_img", Memlet("img[0:8]"))
    instate.add_edge(read_an["xm1"], None, tasklet, "in_xm1", Memlet("xm1[0:8]"))
    instate.add_edge(read_an["ym1"], None, tasklet, "in_ym1", Memlet("ym1[0:8]"))
    instate.add_edge(read_an["ym2"], None, tasklet, "in_ym2", Memlet("ym2[0:8]"))
    instate.add_edge(tasklet, "out_y1", write_an["y1"], None, Memlet("y1[0:8]"))
    instate.add_edge(tasklet, "out_xm1", write_an["xm1"], None, Memlet("xm1[0:8]"))
    instate.add_edge(tasklet, "out_ym1", write_an["ym1"], None, Memlet("ym1[0:8]"))
    instate.add_edge(tasklet, "out_ym2", write_an["ym2"], None, Memlet("ym2[0:8]"))
    nsdfg = state.add_nested_sdfg(inner, {"img": None}, {"y1": None}, symbol_mapping={})
    state.add_memlet_path(state.add_access("IMG"), me, nsdfg, dst_conn="img", memlet=Memlet("IMG[0:8]"))
    state.add_memlet_path(nsdfg, mx, state.add_access("Y1"), src_conn="y1", memlet=Memlet("Y1[0:8]"))
    state.add_nedge(nsdfg, mx, dace.Memlet())
    return sdfg, inner


def tile_op_counts(sdfg):
    """``{op: count}`` over every ``TileBinop`` in the SDFG."""
    counts = {}
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, TileBinop):
            counts[node.op] = counts.get(node.op, 0) + 1
    return counts


def remaining_python_tasklets(inner):
    """Python tasklets left anywhere in the inner SDFG."""
    return [
        n
        for st in inner.states()
        for n in st.nodes()
        if isinstance(n, dace.nodes.Tasklet) and n.language is dace.dtypes.Language.Python
    ]


def test_shift_recurrence_tiles_with_explicit_order():
    """The 4-output shift lowers to tile ops; the alias copy reads the produced temp."""
    sdfg, inner = build_shift_body()
    result = ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {})
    assert result is not None and result > 0
    counts = tile_op_counts(sdfg)
    assert counts.get("*", 0) == 4, f"four products expected, got {counts}"
    assert counts.get("+", 0) == 3, f"three sums expected, got {counts}"
    remaining = remaining_python_tasklets(inner)
    assert [t.label for t in remaining] == ["reset"], "only the const reset stays for SplitTasklets"
    sdfg.validate()


def test_shift_decomposition_is_idempotent():
    """A second pass over the lowered body changes nothing."""
    sdfg, inner = build_shift_body()
    assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is not None
    assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is None
    sdfg.validate()


def build_read_before_write_body():
    """Output-to-output copy reading an output assigned only later (undefined value)."""
    sdfg, inner = build_shift_body()
    body_state = next(s for s in inner.states() if s.label == "body")
    tasklet = next(n for n in body_state.nodes() if isinstance(n, dace.nodes.Tasklet) and n.label == "comp")
    tasklet.code = dace.properties.CodeBlock(
        "out_ym1 = out_y1\nout_y1 = 0.5 * in_img + 0.25 * in_xm1 + 0.1 * in_ym1 + 0.2 * in_ym2\n"
        "out_xm1 = in_img\nout_ym2 = in_ym1"
    )
    return sdfg, inner


def test_sibling_read_before_write_still_refuses():
    """An output read before its assignment observes an undefined value: decline intact."""
    sdfg, inner = build_read_before_write_body()
    assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is None
    body_state = next(s for s in inner.states() if s.label == "body")
    assert any(isinstance(n, dace.nodes.Tasklet) and n.label == "comp" for n in body_state.nodes())
    sdfg.validate()


def build_call_shift_body():
    """Multi-output tasklet with a call the detectors cannot classify."""
    sdfg, inner = build_shift_body()
    body_state = next(s for s in inner.states() if s.label == "body")
    tasklet = next(n for n in body_state.nodes() if isinstance(n, dace.nodes.Tasklet) and n.label == "comp")
    tasklet.code = dace.properties.CodeBlock(
        "out_y1 = my_split(in_img * in_xm1) + 0.1\nout_xm1 = in_img\nout_ym2 = in_ym1\nout_ym1 = out_y1"
    )
    return sdfg, inner


def test_side_effecting_call_still_refuses():
    """A call no detector classifies keeps the whole multi-output tasklet intact."""
    sdfg, inner = build_call_shift_body()
    assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is None
    body_state = next(s for s in inner.states() if s.label == "body")
    assert any(isinstance(n, dace.nodes.Tasklet) and n.label == "comp" for n in body_state.nodes())
    sdfg.validate()


@dace.program
def deriche_shift(img: dace.float64[16, 16], y1: dace.float64[16, 16]):
    xm1 = dace.define_local([1], dace.float64)
    ym1 = dace.define_local([1], dace.float64)
    ym2 = dace.define_local([1], dace.float64)
    for i in range(16):

        @dace.tasklet
        def reset():
            in_x >> xm1
            in_y1 >> ym1
            in_y2 >> ym2
            in_x = 0
            in_y1 = 0
            in_y2 = 0

        for j in range(16):

            @dace.tasklet
            def comp():
                in_img << img[i, j]
                in_xm1 << xm1
                in_ym1 << ym1
                in_ym2 << ym2
                out_y1 >> y1[i, j]
                out_xm1 >> xm1
                out_ym1 >> ym1
                out_ym2 >> ym2
                out_y1 = 0.5 * in_img + 0.25 * in_xm1 + 0.1 * in_ym1 + 0.2 * in_ym2
                out_xm1 = in_img
                out_ym2 = in_ym1
                out_ym1 = out_y1


def sequential_reference(img):
    """Plain-python reference for the shift sweep above."""
    expected = np.zeros_like(img)
    for i in range(16):
        xm1 = ym1 = ym2 = 0.0
        for j in range(16):
            value = 0.5 * img[i, j] + 0.25 * xm1 + 0.1 * ym1 + 0.2 * ym2
            xm1 = img[i, j]
            ym2 = ym1
            ym1 = value
            expected[i, j] = value
    return expected


def test_shift_end_to_end_matches_sequential():
    """Full canonicalize+vectorize tiles the shift recurrence warning-free and faithful."""
    sdfg = deriche_shift.to_sdfg(simplify=True)
    sdfg.name = "shift_e2e"
    canonicalize(sdfg, validate=True)
    config = VectorizeConfig(
        widths=(8,),
        target_isa=ISA.SCALAR,
        remainder_strategy=RemainderStrategy.MASKED_TAIL,
        branch_mode=BranchMode.MERGE,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        VectorizeCPUMultiDim(config).apply_pass(sdfg, {})
    sdfg.validate()
    assert tile_op_counts(sdfg).get("+", 0) >= 3
    img = np.arange(256, dtype=np.float64).reshape(16, 16) / 256.0
    ref = sequential_reference(img)
    got = {"img": img.copy(), "y1": np.zeros_like(img)}
    sdfg.compile()(**got)
    assert np.allclose(got["y1"], ref, rtol=1e-9, atol=1e-11)


if __name__ == "__main__":
    test_shift_recurrence_tiles_with_explicit_order()
    test_shift_decomposition_is_idempotent()
    test_sibling_read_before_write_still_refuses()
    test_side_effecting_call_still_refuses()
    test_shift_end_to_end_matches_sequential()
