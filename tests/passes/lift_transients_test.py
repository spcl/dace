# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``LiftTransients`` / ``lift_transients``.

Each test:
 1. builds an SDFG with a transient array inside a nested SDFG;
 2. declares the expected result as a pure numpy computation;
 3. runs a fresh copy of the *baseline* SDFG (before the pass) and
    asserts it matches the numpy reference -- this validates the
    input SDFG and the reference simultaneously;
 4. applies :class:`LiftTransients` to the original SDFG;
 5. checks structural post-conditions (shape, layout, transient
    flags, connector plumbing);
 6. runs the transformed SDFG and asserts it still matches the
    numpy reference.

Both packed-Fortran (column-major, default) and packed-C (row-major)
layouts are exercised. Not every test contains a *computation* in
numpy -- many of the simpler cases fill with constants and check
uniformity; the richer cases (``2*A``, row reduction) exercise real
numpy reference computations.
"""

import copy

import numpy as np
import pytest

import dace
from dace import dtypes, nodes
from dace import memlet as mm
from dace.sdfg import SDFG
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.transformation.passes.lift_transients import (
    LiftRefused,
    LiftTransients,
    lift_transients,
    verify_postconditions,
)


def force_sequential_maps(sdfg: dace.SDFG):
    for n, parent in sdfg.all_nodes_recursive():
        if isinstance(n, nodes.MapEntry):
            n.map.schedule = dtypes.ScheduleType.Sequential


def fortran_strides(shape):
    s = [1]
    for d in shape[:-1]:
        s.append(s[-1] * d)
    return s


def c_strides(shape):
    s = [1]
    for d in reversed(shape[1:]):
        s.insert(0, s[0] * d)
    return s


def run_check(sdfg: dace.SDFG, expected: np.ndarray, *, out_kw: str = "B", order: str = "F", call_kwargs=None):
    force_sequential_maps(sdfg)
    out = np.zeros(expected.shape, dtype=expected.dtype, order=order)
    kwargs = dict(call_kwargs or {})
    kwargs[out_kw] = out
    sdfg(**kwargs)
    assert np.allclose(out, expected), f"SDFG output disagreed with numpy reference: got {out} vs {expected}"


def inner_1d(size: int, name: str = "t") -> SDFG:
    inner = SDFG(f"inner_1d_{name}")
    inner.add_array(name, [size], dace.float64, transient=True)
    inner.add_array("B", [size], dace.float64, transient=False)
    st = inner.add_state()
    me, mx = st.add_map("fill", {"k": f"0:{size}"})
    task = st.add_tasklet("set", {}, {"o"}, "o = 1.0")
    t_acc = st.add_access(name)
    b_acc = st.add_write("B")
    st.add_edge(me, None, task, None, mm.Memlet())
    mx.add_in_connector("IN_" + name)
    mx.add_out_connector("OUT_" + name)
    st.add_edge(task, "o", mx, "IN_" + name, mm.Memlet(data=name, subset="k"))
    st.add_edge(mx, "OUT_" + name, t_acc, None, mm.Memlet.from_array(name, inner.arrays[name]))
    st.add_edge(t_acc, None, b_acc, None, mm.Memlet.from_array("B", inner.arrays["B"]))
    return inner


def inner_2d(M: int, N: int, layout: str) -> SDFG:
    strides = fortran_strides((M, N)) if layout == "fortran" else c_strides((M, N))
    inner = SDFG(f"inner_2d_{layout}")
    inner.add_array("t", [M, N], dace.float64, transient=True, strides=strides)
    inner.add_array("B", [M, N], dace.float64, transient=False, strides=strides)
    st = inner.add_state()
    me, mx = st.add_map("fill", {"i": f"0:{M}", "j": f"0:{N}"})
    task = st.add_tasklet("set", {}, {"o"}, "o = 100 * i + j")
    t_acc = st.add_access("t")
    b_acc = st.add_write("B")
    st.add_edge(me, None, task, None, mm.Memlet())
    mx.add_in_connector("IN_t")
    mx.add_out_connector("OUT_t")
    st.add_edge(task, "o", mx, "IN_t", mm.Memlet(data="t", subset="i, j"))
    st.add_edge(mx, "OUT_t", t_acc, None, mm.Memlet.from_array("t", inner.arrays["t"]))
    st.add_edge(t_acc, None, b_acc, None, mm.Memlet.from_array("B", inner.arrays["B"]))
    return inner


def inner_2d_with_input(M: int, N: int, layout: str) -> SDFG:
    strides = fortran_strides((M, N)) if layout == "fortran" else c_strides((M, N))
    inner = SDFG(f"inner_2d_input_{layout}")
    inner.add_array("A", [M, N], dace.float64, transient=False, strides=strides)
    inner.add_array("t", [M, N], dace.float64, transient=True, strides=strides)
    inner.add_array("B", [M, N], dace.float64, transient=False, strides=strides)
    st = inner.add_state()
    a_r = st.add_read("A")
    t_w = st.add_access("t")
    b_w = st.add_write("B")
    me, mx = st.add_map("scale", {"i": f"0:{M}", "j": f"0:{N}"})
    task = st.add_tasklet("mul2", {"inp"}, {"o"}, "o = 2.0 * inp")
    me.add_in_connector("IN_A")
    me.add_out_connector("OUT_A")
    mx.add_in_connector("IN_t")
    mx.add_out_connector("OUT_t")
    st.add_edge(a_r, None, me, "IN_A", mm.Memlet.from_array("A", inner.arrays["A"]))
    st.add_edge(me, "OUT_A", task, "inp", mm.Memlet(data="A", subset="i, j"))
    st.add_edge(task, "o", mx, "IN_t", mm.Memlet(data="t", subset="i, j"))
    st.add_edge(mx, "OUT_t", t_w, None, mm.Memlet.from_array("t", inner.arrays["t"]))
    st.add_edge(t_w, None, b_w, None, mm.Memlet.from_array("B", inner.arrays["B"]))
    return inner


def inner_row_reduce(M: int, N: int, layout: str) -> SDFG:
    strides = fortran_strides((M, N)) if layout == "fortran" else c_strides((M, N))
    inner = SDFG(f"inner_row_reduce_{layout}")
    inner.add_array("A", [M, N], dace.float64, transient=False, strides=strides)
    inner.add_array("t", [M, N], dace.float64, transient=True, strides=strides)
    inner.add_array("S", [M], dace.float64, transient=False)

    # State 1: t[i, j] = A[i, j].
    st1 = inner.add_state()
    a_r = st1.add_read("A")
    t_w = st1.add_access("t")
    me, mx = st1.add_map("copy", {"i": f"0:{M}", "j": f"0:{N}"})
    task = st1.add_tasklet("id", {"inp"}, {"o"}, "o = inp")
    me.add_in_connector("IN_A")
    me.add_out_connector("OUT_A")
    mx.add_in_connector("IN_t")
    mx.add_out_connector("OUT_t")
    st1.add_edge(a_r, None, me, "IN_A", mm.Memlet.from_array("A", inner.arrays["A"]))
    st1.add_edge(me, "OUT_A", task, "inp", mm.Memlet(data="A", subset="i, j"))
    st1.add_edge(task, "o", mx, "IN_t", mm.Memlet(data="t", subset="i, j"))
    st1.add_edge(mx, "OUT_t", t_w, None, mm.Memlet.from_array("t", inner.arrays["t"]))

    # State 2: zero S[:] so the WCR accumulator starts from 0.
    st_init = inner.add_state_after(st1, label="init_S")
    s_init = st_init.add_write("S")
    me_z, mx_z = st_init.add_map("zero_S", {"i": f"0:{M}"})
    z_task = st_init.add_tasklet("zero", {}, {"o"}, "o = 0.0")
    mx_z.add_in_connector("IN_S")
    mx_z.add_out_connector("OUT_S")
    st_init.add_edge(me_z, None, z_task, None, mm.Memlet())
    st_init.add_edge(z_task, "o", mx_z, "IN_S", mm.Memlet(data="S", subset="i"))
    st_init.add_edge(mx_z, "OUT_S", s_init, None, mm.Memlet.from_array("S", inner.arrays["S"]))

    # State 3: row reduction via map + WCR on S. DaCe handles the
    # strided access correctly for both Fortran and C layouts.
    st2 = inner.add_state_after(st_init, label="reduce_rows")
    t_r = st2.add_read("t")
    s_w = st2.add_write("S")
    me2, mx2 = st2.add_map("reduce", {"i": f"0:{M}", "j": f"0:{N}"})
    rtask = st2.add_tasklet("sum", {"inp"}, {"out"}, "out = inp")
    me2.add_in_connector("IN_t")
    me2.add_out_connector("OUT_t")
    mx2.add_in_connector("IN_S")
    mx2.add_out_connector("OUT_S")
    st2.add_edge(t_r, None, me2, "IN_t", mm.Memlet.from_array("t", inner.arrays["t"]))
    st2.add_edge(me2, "OUT_t", rtask, "inp", mm.Memlet(data="t", subset="i, j"))
    st2.add_edge(rtask, "out", mx2, "IN_S", mm.Memlet(data="S", subset="i", wcr="lambda a, b: a + b"))
    st2.add_edge(mx2, "OUT_S", s_w, None, mm.Memlet.from_array("S", inner.arrays["S"]))
    return inner


def test_lift_out_of_plain_nested_sdfg():
    inner = inner_1d(8)
    top = SDFG("top_plain")
    top.add_array("B", [8], dace.float64, transient=False)
    st = top.add_state()
    n = st.add_nested_sdfg(inner, {}, {"B"})
    bw = st.add_write("B")
    st.add_edge(n, "B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    expected = np.ones(8, dtype=np.float64)
    run_check(copy.deepcopy(top), expected, order="C")

    lifted = lift_transients(top)
    top.validate()
    assert lifted == 1
    assert "t" in top.arrays
    assert top.arrays["t"].transient is True
    assert tuple(top.arrays["t"].shape) == (8,)
    assert inner.arrays["t"].transient is False
    assert "t" in n.out_connectors

    run_check(top, expected, order="C")


def test_lift_1d_through_map_fortran_default_appends():
    size, K = 8, 4
    inner = inner_1d(size)
    top = SDFG("top_1d_map_fortran")
    top.add_array("B", [size, K], dace.float64, transient=False, strides=fortran_strides((size, K)))
    st = top.add_state()
    me, mx = st.add_map("outer", {"jb": f"0:{K}"})
    n = st.add_nested_sdfg(inner, {}, {"B"})
    bw = st.add_write("B")
    mx.add_in_connector("IN_B")
    mx.add_out_connector("OUT_B")
    st.add_edge(me, None, n, None, mm.Memlet())
    st.add_edge(n, "B", mx, "IN_B", mm.Memlet(data="B", subset=f"0:{size}, jb"))
    st.add_edge(mx, "OUT_B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    expected = np.ones((size, K), dtype=np.float64)
    run_check(copy.deepcopy(top), expected, order="F")

    lifted = lift_transients(top)
    top.validate()
    assert lifted == 1
    assert tuple(top.arrays["t"].shape) == (size, K)
    assert top.arrays["t"].is_packed_fortran_strides()

    run_check(top, expected, order="F")


def test_lift_through_map_with_nonzero_begin_uses_param_minus_begin():
    size, K = 8, 4
    inner = inner_1d(size)
    top = SDFG("top_1d_map_offset")
    top.add_symbol("B_start", dace.int32)
    top.add_array("B", [size, K], dace.float64, transient=False, strides=fortran_strides((size, K)))
    st = top.add_state()
    me, mx = st.add_map("outer", {"jb": f"B_start : B_start + {K}"})
    n = st.add_nested_sdfg(inner, {}, {"B"})
    bw = st.add_write("B")
    mx.add_in_connector("IN_B")
    mx.add_out_connector("OUT_B")
    st.add_edge(me, None, n, None, mm.Memlet())
    st.add_edge(n, "B", mx, "IN_B", mm.Memlet(data="B", subset=f"0:{size}, jb - B_start"))
    st.add_edge(mx, "OUT_B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    expected = np.ones((size, K), dtype=np.float64)
    run_check(copy.deepcopy(top), expected, order="F", call_kwargs={"B_start": 2})

    lifted = lift_transients(top)
    top.validate()
    assert lifted == 1
    st = top.start_state
    nsdfg = next(x for x in st.nodes() if isinstance(x, nodes.NestedSDFG))
    expected_idx = dace.symbolic.pystr_to_symbolic("jb - B_start")
    for e in st.out_edges(nsdfg):
        if e.src_conn != "t":
            continue
        begin, end, step = list(e.data.subset.ndrange())[-1]
        assert dace.symbolic.simplify(begin - expected_idx) == 0
        assert dace.symbolic.simplify(end - expected_idx) == 0
        break
    else:
        raise AssertionError("no outgoing memlet on 't' connector found")

    run_check(top, expected, order="F", call_kwargs={"B_start": 2})


def test_lift_with_suggestion_overrides_shape_and_indexes_from_begin():
    size = 8
    inner = inner_1d(size)
    top = SDFG("top_suggestion")
    top.add_symbol("i_startblk", dace.int32)
    top.add_symbol("i_endblk", dace.int32)
    top.add_symbol("nblks_c", dace.int32)
    top.add_array(
        "B", [size, "nblks_c"], dace.float64, transient=False, strides=fortran_strides((size, dace.symbol("nblks_c")))
    )
    st = top.add_state()
    me, mx = st.add_map("outer", {"jb": "i_startblk : i_endblk"})
    n = st.add_nested_sdfg(inner, {}, {"B"})
    bw = st.add_write("B")
    mx.add_in_connector("IN_B")
    mx.add_out_connector("OUT_B")
    st.add_edge(me, None, n, None, mm.Memlet())
    st.add_edge(n, "B", mx, "IN_B", mm.Memlet(data="B", subset=f"0:{size}, jb - i_startblk"))
    st.add_edge(mx, "OUT_B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    nblks = 6
    expected = np.zeros((size, nblks), dtype=np.float64)
    expected[:, 0:3] = 1.0

    run_check(copy.deepcopy(top), expected, order="F", call_kwargs={"i_startblk": 1, "i_endblk": 4, "nblks_c": nblks})

    lifted = lift_transients(
        top,
        map_range_suggestions={
            ("i_startblk", "i_endblk"): "nblks_c",
        },
    )
    top.validate()
    assert lifted == 1
    assert str(top.arrays["t"].shape[-1]) == "nblks_c"
    assert tuple(top.arrays["t"].shape)[:-1] == (size,)

    st = top.start_state
    nsdfg = next(x for x in st.nodes() if isinstance(x, nodes.NestedSDFG))
    expected_idx = dace.symbolic.pystr_to_symbolic("jb - i_startblk")
    for e in st.out_edges(nsdfg):
        if e.src_conn != "t":
            continue
        begin, end, step = list(e.data.subset.ndrange())[-1]
        assert dace.symbolic.simplify(begin - expected_idx) == 0
        assert dace.symbolic.simplify(end - expected_idx) == 0
        break
    else:
        raise AssertionError("no outgoing memlet on 't' connector found")

    run_check(top, expected, order="F", call_kwargs={"i_startblk": 1, "i_endblk": 4, "nblks_c": nblks})


def test_lift_2d_fortran_through_map():
    M, N, K = 3, 4, 5
    inner = inner_2d(M, N, "fortran")
    top = SDFG("top_2d_fortran")
    top.add_array("B", [M, N, K], dace.float64, transient=False, strides=fortran_strides((M, N, K)))
    st = top.add_state()
    me, mx = st.add_map("outer", {"jb": f"0:{K}"})
    n = st.add_nested_sdfg(inner, {}, {"B"})
    bw = st.add_write("B")
    mx.add_in_connector("IN_B")
    mx.add_out_connector("OUT_B")
    st.add_edge(me, None, n, None, mm.Memlet())
    st.add_edge(n, "B", mx, "IN_B", mm.Memlet(data="B", subset=f"0:{M}, 0:{N}, jb"))
    st.add_edge(mx, "OUT_B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    expected = np.fromfunction(lambda i, j, k: 100 * i + j, (M, N, K), dtype=np.float64)

    run_check(copy.deepcopy(top), expected, order="F")

    lifted = lift_transients(top)
    top.validate()
    assert lifted == 1
    assert tuple(top.arrays["t"].shape) == (M, N, K)
    assert top.arrays["t"].is_packed_fortran_strides()

    run_check(top, expected, order="F")


def test_lift_2d_c_through_map():
    M, N, K = 3, 4, 5
    inner = inner_2d(M, N, "c")
    top = SDFG("top_2d_c")
    top.add_array("B", [K, M, N], dace.float64, transient=False, strides=c_strides((K, M, N)))
    st = top.add_state()
    me, mx = st.add_map("outer", {"jb": f"0:{K}"})
    n = st.add_nested_sdfg(inner, {}, {"B"})
    bw = st.add_write("B")
    mx.add_in_connector("IN_B")
    mx.add_out_connector("OUT_B")
    st.add_edge(me, None, n, None, mm.Memlet())
    st.add_edge(n, "B", mx, "IN_B", mm.Memlet(data="B", subset=f"jb, 0:{M}, 0:{N}"))
    st.add_edge(mx, "OUT_B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    expected = np.fromfunction(lambda k, i, j: 100 * i + j, (K, M, N), dtype=np.float64)

    run_check(copy.deepcopy(top), expected, order="C")

    lifted = lift_transients(top)
    top.validate()
    assert lifted == 1
    assert tuple(top.arrays["t"].shape) == (K, M, N)
    assert top.arrays["t"].is_packed_c_strides()

    run_check(top, expected, order="C")


def test_lift_2d_fortran_with_input_through_map():
    M, N, K = 3, 4, 5
    inner = inner_2d_with_input(M, N, "fortran")
    top = SDFG("top_2d_input_fortran")
    top.add_array("A", [M, N, K], dace.float64, transient=False, strides=fortran_strides((M, N, K)))
    top.add_array("B", [M, N, K], dace.float64, transient=False, strides=fortran_strides((M, N, K)))
    st = top.add_state()
    me, mx = st.add_map("outer", {"jb": f"0:{K}"})
    n = st.add_nested_sdfg(inner, {"A"}, {"B"})
    ar = st.add_read("A")
    bw = st.add_write("B")
    me.add_in_connector("IN_A")
    me.add_out_connector("OUT_A")
    mx.add_in_connector("IN_B")
    mx.add_out_connector("OUT_B")
    st.add_edge(ar, None, me, "IN_A", mm.Memlet.from_array("A", top.arrays["A"]))
    st.add_edge(me, "OUT_A", n, "A", mm.Memlet(data="A", subset=f"0:{M}, 0:{N}, jb"))
    st.add_edge(n, "B", mx, "IN_B", mm.Memlet(data="B", subset=f"0:{M}, 0:{N}, jb"))
    st.add_edge(mx, "OUT_B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    a = np.arange(M * N * K, dtype=np.float64).reshape((M, N, K)).copy(order="F")
    expected = 2.0 * a

    run_check(copy.deepcopy(top), expected, order="F", call_kwargs={"A": a})

    lifted = lift_transients(top)
    top.validate()
    assert lifted == 1
    assert tuple(top.arrays["t"].shape) == (M, N, K)
    assert top.arrays["t"].is_packed_fortran_strides()

    run_check(top, expected, order="F", call_kwargs={"A": a})


def test_lift_2d_c_with_input_through_map():
    M, N, K = 3, 4, 5
    inner = inner_2d_with_input(M, N, "c")
    top = SDFG("top_2d_input_c")
    top.add_array("A", [K, M, N], dace.float64, transient=False, strides=c_strides((K, M, N)))
    top.add_array("B", [K, M, N], dace.float64, transient=False, strides=c_strides((K, M, N)))
    st = top.add_state()
    me, mx = st.add_map("outer", {"jb": f"0:{K}"})
    n = st.add_nested_sdfg(inner, {"A"}, {"B"})
    ar = st.add_read("A")
    bw = st.add_write("B")
    me.add_in_connector("IN_A")
    me.add_out_connector("OUT_A")
    mx.add_in_connector("IN_B")
    mx.add_out_connector("OUT_B")
    st.add_edge(ar, None, me, "IN_A", mm.Memlet.from_array("A", top.arrays["A"]))
    st.add_edge(me, "OUT_A", n, "A", mm.Memlet(data="A", subset=f"jb, 0:{M}, 0:{N}"))
    st.add_edge(n, "B", mx, "IN_B", mm.Memlet(data="B", subset=f"jb, 0:{M}, 0:{N}"))
    st.add_edge(mx, "OUT_B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    a = np.arange(K * M * N, dtype=np.float64).reshape((K, M, N)).copy(order="C")
    expected = 2.0 * a

    run_check(copy.deepcopy(top), expected, order="C", call_kwargs={"A": a})

    lifted = lift_transients(top)
    top.validate()
    assert lifted == 1
    assert tuple(top.arrays["t"].shape) == (K, M, N)
    assert top.arrays["t"].is_packed_c_strides()

    run_check(top, expected, order="C", call_kwargs={"A": a})


def test_lift_2d_with_row_reduction_fortran():
    M, N, K = 3, 4, 5
    inner = inner_row_reduce(M, N, "fortran")
    top = SDFG("top_row_reduce")
    top.add_array("A", [M, N, K], dace.float64, transient=False, strides=fortran_strides((M, N, K)))
    top.add_array("B", [M, K], dace.float64, transient=False, strides=fortran_strides((M, K)))
    st = top.add_state()
    me, mx = st.add_map("outer", {"jb": f"0:{K}"})
    n = st.add_nested_sdfg(inner, {"A"}, {"S"})
    ar = st.add_read("A")
    bw = st.add_write("B")
    me.add_in_connector("IN_A")
    me.add_out_connector("OUT_A")
    mx.add_in_connector("IN_B")
    mx.add_out_connector("OUT_B")
    st.add_edge(ar, None, me, "IN_A", mm.Memlet.from_array("A", top.arrays["A"]))
    st.add_edge(me, "OUT_A", n, "A", mm.Memlet(data="A", subset=f"0:{M}, 0:{N}, jb"))
    st.add_edge(n, "S", mx, "IN_B", mm.Memlet(data="B", subset=f"0:{M}, jb"))
    st.add_edge(mx, "OUT_B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    a = np.arange(M * N * K, dtype=np.float64).reshape((M, N, K)).copy(order="F")
    expected = a.sum(axis=1).copy(order="F")

    run_check(copy.deepcopy(top), expected, order="F", call_kwargs={"A": a})

    lifted = lift_transients(top)
    top.validate()
    assert lifted == 1
    assert tuple(top.arrays["t"].shape) == (M, N, K)
    assert top.arrays["t"].is_packed_fortran_strides()

    run_check(top, expected, order="F", call_kwargs={"A": a})


def test_lift_through_two_levels_of_nested_sdfg_with_map():
    size, K_outer, K_inner = 6, 3, 4
    deep = inner_1d(size)

    mid = SDFG("mid_two_level")
    mid.add_array("B", [size, K_inner], dace.float64, transient=False, strides=fortran_strides((size, K_inner)))
    mst = mid.add_state()
    me_m, mx_m = mst.add_map("mid_map", {"ji": f"0:{K_inner}"})
    dn = mst.add_nested_sdfg(deep, {}, {"B"})
    bm = mst.add_write("B")
    mx_m.add_in_connector("IN_B")
    mx_m.add_out_connector("OUT_B")
    mst.add_edge(me_m, None, dn, None, mm.Memlet())
    mst.add_edge(dn, "B", mx_m, "IN_B", mm.Memlet(data="B", subset=f"0:{size}, ji"))
    mst.add_edge(mx_m, "OUT_B", bm, None, mm.Memlet.from_array("B", mid.arrays["B"]))

    top = SDFG("top_two_level_map")
    top.add_array(
        "B", [size, K_inner, K_outer], dace.float64, transient=False, strides=fortran_strides((size, K_inner, K_outer))
    )
    st = top.add_state()
    me_t, mx_t = st.add_map("top_map", {"jo": f"0:{K_outer}"})
    mn = st.add_nested_sdfg(mid, {}, {"B"})
    bw = st.add_write("B")
    mx_t.add_in_connector("IN_B")
    mx_t.add_out_connector("OUT_B")
    st.add_edge(me_t, None, mn, None, mm.Memlet())
    st.add_edge(mn, "B", mx_t, "IN_B", mm.Memlet(data="B", subset=f"0:{size}, 0:{K_inner}, jo"))
    st.add_edge(mx_t, "OUT_B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    expected = np.ones((size, K_inner, K_outer), dtype=np.float64)

    run_check(copy.deepcopy(top), expected, order="F")

    lifted = lift_transients(top)
    top.validate()
    assert lifted >= 2
    assert "t" in top.arrays
    assert top.arrays["t"].transient is True
    assert tuple(top.arrays["t"].shape) == (size, K_inner, K_outer)
    assert top.arrays["t"].is_packed_fortran_strides()
    assert deep.arrays["t"].transient is False
    assert mid.arrays["t"].transient is False

    run_check(top, expected, order="F")


def test_scalar_transient_left_alone():
    inner = SDFG("inner_scalar")
    inner.add_array("s", [1], dace.float64, transient=True)
    inner.add_array("B", [1], dace.float64, transient=False)
    st = inner.add_state()
    task = st.add_tasklet("w", {}, {"o"}, "o = 3.14")
    s_acc = st.add_access("s")
    b_acc = st.add_write("B")
    st.add_edge(task, "o", s_acc, None, mm.Memlet(data="s", subset="0"))
    st.add_edge(s_acc, None, b_acc, None, mm.Memlet(data="B", subset="0"))

    top = SDFG("top_scalar")
    top.add_array("B", [1], dace.float64, transient=False)
    tst = top.add_state()
    n = tst.add_nested_sdfg(inner, {}, {"B"})
    bw = tst.add_write("B")
    tst.add_edge(n, "B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    expected = np.array([3.14], dtype=np.float64)
    run_check(copy.deepcopy(top), expected, order="C")

    lifted = lift_transients(top)
    top.validate()
    assert lifted == 0
    assert "s" not in top.arrays
    assert inner.arrays["s"].transient is True

    run_check(top, expected, order="C")


def test_non_transient_left_alone():
    inner = SDFG("inner_pass_through")
    inner.add_array("u", [8], dace.float64, transient=False)
    inner.add_array("B", [8], dace.float64, transient=False)
    st = inner.add_state()
    u_acc = st.add_read("u")
    b_acc = st.add_write("B")
    st.add_edge(u_acc, None, b_acc, None, mm.Memlet.from_array("B", inner.arrays["B"]))

    top = SDFG("top_pass_through")
    top.add_array("u", [8], dace.float64, transient=False)
    top.add_array("B", [8], dace.float64, transient=False)
    tst = top.add_state()
    n = tst.add_nested_sdfg(inner, {"u"}, {"B"})
    ur = tst.add_read("u")
    bw = tst.add_write("B")
    tst.add_edge(ur, None, n, "u", mm.Memlet.from_array("u", top.arrays["u"]))
    tst.add_edge(n, "B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    u = np.arange(8, dtype=np.float64)
    convert_legacy_nested_sdfgs(top)
    expected = u.copy()
    run_check(copy.deepcopy(top), expected, order="C", call_kwargs={"u": u})

    lifted = lift_transients(top)
    top.validate()
    assert lifted == 0

    run_check(top, expected, order="C", call_kwargs={"u": u})


def test_idempotent():
    inner = inner_1d(8)
    top = SDFG("top_idempotent")
    top.add_array("B", [8], dace.float64, transient=False)
    st = top.add_state()
    n = st.add_nested_sdfg(inner, {}, {"B"})
    bw = st.add_write("B")
    st.add_edge(n, "B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    expected = np.ones(8, dtype=np.float64)
    run_check(copy.deepcopy(top), expected, order="C")

    first = lift_transients(top)
    second = lift_transients(top)
    top.validate()
    assert first >= 1
    assert second == 0

    run_check(top, expected, order="C")


def test_two_level_nesting_both_lift():
    deep = inner_1d(8)

    mid = SDFG("mid_plain")
    mid.add_array("B", [8], dace.float64, transient=False)
    mst = mid.add_state()
    mn = mst.add_nested_sdfg(deep, {}, {"B"})
    mbw = mst.add_write("B")
    mst.add_edge(mn, "B", mbw, None, mm.Memlet.from_array("B", mid.arrays["B"]))

    top = SDFG("top_two_level_plain")
    top.add_array("B", [8], dace.float64, transient=False)
    tst = top.add_state()
    tn = tst.add_nested_sdfg(mid, {}, {"B"})
    tbw = tst.add_write("B")
    tst.add_edge(tn, "B", tbw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    expected = np.ones(8, dtype=np.float64)
    run_check(copy.deepcopy(top), expected, order="C")

    lifted = lift_transients(top)
    top.validate()
    assert lifted >= 2
    assert "t" in top.arrays
    assert top.arrays["t"].transient is True
    assert deep.arrays["t"].transient is False
    assert mid.arrays["t"].transient is False

    run_check(top, expected, order="C")


def test_pass_class_apply_pass_returns_count():
    """Smoke check for the DaCe-style ``Pass`` entrypoint."""
    inner = inner_1d(8)
    top = SDFG("top_pass_class")
    top.add_array("B", [8], dace.float64, transient=False)
    st = top.add_state()
    n = st.add_nested_sdfg(inner, {}, {"B"})
    bw = st.add_write("B")
    st.add_edge(n, "B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    result = LiftTransients().apply_pass(top, {})
    top.validate()
    assert result == 1


def test_post_conditions_raise_on_wrong_lifetime():
    inner = inner_1d(8)
    top = SDFG("top_bad_lifetime")
    top.add_array("B", [8], dace.float64, transient=False)
    st = top.add_state()
    n = st.add_nested_sdfg(inner, {}, {"B"})
    bw = st.add_write("B")
    st.add_edge(n, "B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    lift_transients(top)
    top.arrays["t"].lifetime = dtypes.AllocationLifetime.Automatic

    with pytest.raises(ValueError, match="lifetime"):
        verify_postconditions(top)


def test_post_conditions_accept_persistent_lifetime():
    inner = inner_1d(8)
    top = SDFG("top_persistent_lifetime")
    top.add_array("B", [8], dace.float64, transient=False)
    st = top.add_state()
    n = st.add_nested_sdfg(inner, {}, {"B"})
    bw = st.add_write("B")
    st.add_edge(n, "B", bw, None, mm.Memlet.from_array("B", top.arrays["B"]))

    convert_legacy_nested_sdfgs(top)
    lift_transients(top)
    top.arrays["t"].lifetime = dtypes.AllocationLifetime.Persistent
    verify_postconditions(top)


def test_post_conditions_raise_on_internally_assigned_shape_symbol():
    top = SDFG("top_internal_sym")
    top.add_symbol("N", dace.int32)
    entry = top.add_state("entry")
    mid = top.add_state("mid")
    top.add_edge(entry, mid, dace.InterstateEdge(assignments={"N": "5"}))
    top.add_array("bad", ["N"], dace.float64, transient=True, lifetime=dtypes.AllocationLifetime.SDFG)

    with pytest.raises(ValueError, match="internally-assigned"):
        verify_postconditions(top)


def block_loop_program(
    a_index: str, b_index: str, b_shape: list[str], through_symbol: bool = False, mixed: bool = False
) -> SDFG:
    """ICON VT shape: a block map over ``i_startblk:i_endblk`` assigned on an interstate edge, ``t = 2 * A``.

    ``through_symbol`` passes whole arrays and the block index as a nested-SDFG symbol, as the Fortran frontend does.
    ``mixed`` (with ``through_symbol``) also reads ``C[k, 0:jb + 1]`` and ``D[k, jb - soa_d + 1]`` of extent ``sa_d``.
    """
    size = 8
    inner = SDFG("inner_block_body")
    if through_symbol:
        inner.add_symbol("jb", dace.int32)
        for sym in ("nblks_c", *b_shape):
            inner.add_symbol(sym, dace.int32)
        inner.add_array("A", [size, "nblks_c"], dace.float64, strides=fortran_strides((size, dace.symbol("nblks_c"))))
        inner.add_array(
            "B", [size, *b_shape], dace.float64, strides=fortran_strides((size, *map(dace.symbol, b_shape)))
        )
        a_read, b_write = f"A[k, {a_index}]", f"B[k, {b_index}]"
        if mixed:
            for sym in ("sa_d", "soa_d"):
                inner.add_symbol(sym, dace.int32)
            inner.add_array(
                "C", [size, "nblks_c"], dace.float64, strides=fortran_strides((size, dace.symbol("nblks_c")))
            )
            inner.add_array("D", [size, "sa_d"], dace.float64, strides=fortran_strides((size, dace.symbol("sa_d"))))
    else:
        inner.add_array("A", [size], dace.float64)
        inner.add_array("B", [size], dace.float64)
        a_read, b_write = "A[k]", "B[k]"
    inner.add_array("t", [size], dace.float64, transient=True)
    ist = inner.add_state()
    reads = {"inp": mm.Memlet(a_read)}
    if mixed:
        reads.update(c=mm.Memlet("C[k, 0:jb + 1]"), d=mm.Memlet("D[k, jb - soa_d + 1]"))
    ist.add_mapped_tasklet(
        "double",
        {"k": f"0:{size}"},
        reads,
        "o = 2.0 * inp + 0.0 * c[0] + 0.0 * d" if mixed else "o = 2.0 * inp",
        {"o": mm.Memlet("t[k]")},
        external_edges=True,
    )
    copy_state = inner.add_state_after(ist)
    copy_state.add_mapped_tasklet(
        "copy",
        {"k": f"0:{size}"},
        {"inp": mm.Memlet("t[k]")},
        "o = inp",
        {"o": mm.Memlet(b_write)},
        external_edges=True,
    )

    top = SDFG("top_block_loop")
    for sym in ("nblks_c", "nblks_e", "i_startblk", "i_endblk") + (("sa_d", "soa_d") if mixed else ()):
        top.add_symbol(sym, dace.int32)
    top.add_array("A", [size, "nblks_c"], dace.float64, strides=fortran_strides((size, dace.symbol("nblks_c"))))
    top.add_array("B", [size, *b_shape], dace.float64, strides=fortran_strides((size, *map(dace.symbol, b_shape))))
    reads = ("A", "C", "D") if mixed else ("A",)
    for name in reads[1:]:
        top.add_datadesc(name, copy.deepcopy(inner.arrays[name]))
    init = top.add_state("init", is_start_block=True)
    body = top.add_state("body")
    top.add_edge(init, body, dace.InterstateEdge(assignments={"i_startblk": "1", "i_endblk": "nblks_c - 1"}))
    me, mx = body.add_map("blocks", {"jb": "i_startblk:i_endblk"})
    symbol_mapping = {s: s for s in inner.symbols} if through_symbol else None
    n = body.add_nested_sdfg(inner, dict.fromkeys(reads), {"B"}, symbol_mapping=symbol_mapping)
    if through_symbol:
        b_outer = mm.Memlet.from_array("B", top.arrays["B"])
        for name in reads:
            outer = mm.Memlet.from_array(name, top.arrays[name])
            body.add_memlet_path(body.add_read(name), me, n, dst_conn=name, memlet=outer)
    else:
        b_outer = mm.Memlet(f"B[0:{size}, {b_index}]")
        a_outer = mm.Memlet(f"A[0:{size}, {a_index}]")
        body.add_memlet_path(body.add_read("A"), me, n, dst_conn="A", memlet=a_outer)
    body.add_memlet_path(n, mx, body.add_write("B"), src_conn="B", memlet=b_outer)
    convert_legacy_nested_sdfgs(top)
    return top


@pytest.mark.parametrize("through_symbol", [False, True])
def test_lift_sizes_block_dim_by_indexed_argument_extent(through_symbol):
    # Reproducer (never remove): the block map's ``i_endblk - i_startblk + 1`` sized the lifted dim with symbols
    # assigned on an interstate edge, so the descriptor was unknown at entry and the postconditions raised.
    top = block_loop_program("jb", "jb", ["nblks_c"], through_symbol)
    nblks = 5
    a = np.arange(8 * nblks, dtype=np.float64).reshape((8, nblks)).copy(order="F")
    expected = np.zeros((8, nblks), dtype=np.float64)
    expected[:, 1 : nblks - 1] = 2.0 * a[:, 1 : nblks - 1]
    run_check(copy.deepcopy(top), expected, order="F", call_kwargs={"A": a, "nblks_c": nblks, "nblks_e": nblks})

    assert lift_transients(top) == 1
    top.validate()
    assert [str(d) for d in top.arrays["t"].shape] == ["8", "nblks_c"]
    run_check(top, expected, order="F", call_kwargs={"A": a, "nblks_c": nblks, "nblks_e": nblks})


@pytest.mark.parametrize("through_symbol", [False, True])
def test_lift_indexes_block_dim_like_the_argument_with_an_offset(through_symbol):
    top = block_loop_program("jb - 1", "jb - 1", ["nblks_c"], through_symbol)
    nblks = 5
    a = np.arange(8 * nblks, dtype=np.float64).reshape((8, nblks)).copy(order="F")
    expected = np.zeros((8, nblks), dtype=np.float64)
    expected[:, 0 : nblks - 2] = 2.0 * a[:, 0 : nblks - 2]
    run_check(copy.deepcopy(top), expected, order="F", call_kwargs={"A": a, "nblks_c": nblks, "nblks_e": nblks})

    assert lift_transients(top) == 1
    top.validate()
    assert [str(d) for d in top.arrays["t"].shape] == ["8", "nblks_c"]
    run_check(top, expected, order="F", call_kwargs={"A": a, "nblks_c": nblks, "nblks_e": nblks})


@pytest.mark.parametrize("through_symbol", [False, True])
@pytest.mark.parametrize(
    "a_index, b_index, b_shape, reason",
    [
        ("0", "0", ["nblks_c"], "indexes no argument array"),
        ("jb", "jb", ["nblks_e"], "extent"),
        ("jb", "jb - 1", ["nblks_c"], "indexed at"),
        ("2 * jb", "jb", ["nblks_c"], "not the parameter plus an offset"),
    ],
)
def test_lift_refuses_block_dim_without_one_indexed_extent_and_changes_nothing(
    a_index, b_index, b_shape, reason, through_symbol
):
    top = block_loop_program(a_index, b_index, b_shape, through_symbol)
    before = top.to_json()
    with pytest.raises(LiftRefused, match=reason):
        lift_transients(top)
    assert top.to_json() == before


def test_lift_refuses_a_shape_that_names_the_map_parameter_and_changes_nothing():
    inner = SDFG("growing")
    inner.add_symbol("i", dace.int64)
    inner.add_array("t", ["i + 1"], dace.float64, transient=True)
    inner.add_array("B", [8], dace.float64)
    state = inner.add_state()
    one = state.add_tasklet("one", {}, {"o"}, "o = i")
    middle = state.add_access("t")
    state.add_edge(one, "o", middle, None, mm.Memlet("t[i]"))
    state.add_nedge(middle, state.add_write("B"), mm.Memlet("t[i] -> [i]"))
    top = SDFG("lift_growing")
    top.add_array("B", [8], dace.float64)
    outer = top.add_state()
    entry, exit_node = outer.add_map("rows", {"i": "0:8"})
    nested = outer.add_nested_sdfg(inner, {}, {"B"}, symbol_mapping={"i": "i"})
    outer.add_nedge(entry, nested, mm.Memlet())
    outer.add_memlet_path(nested, exit_node, outer.add_write("B"), src_conn="B", memlet=mm.Memlet("B[0:8]"))
    top.validate()
    before = top.to_json()
    with pytest.raises(LiftRefused, match="unknown at SDFG entry"):
        lift_transients(top)
    assert top.to_json() == before


def test_lift_refuses_block_dim_whose_only_point_access_is_under_a_condition_and_changes_nothing():
    top = block_loop_program("jb", "jb", ["nblks_c"], through_symbol=True)
    inner = next(n for n, parent in top.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)).sdfg
    body_start = inner.start_block
    guard = inner.add_state("guard", is_start_block=True)
    inner.add_edge(guard, body_start, dace.InterstateEdge(condition="jb >= 0"))
    before = top.to_json()
    with pytest.raises(LiftRefused, match="unconditionally"):
        lift_transients(top)
    assert top.to_json() == before


def test_lift_sizes_block_dim_by_the_plain_point_access_beside_range_and_lower_bound_accesses():
    top = block_loop_program("jb", "jb", ["nblks_c"], through_symbol=True, mixed=True)
    nblks = 5
    a = np.arange(8 * nblks, dtype=np.float64).reshape((8, nblks)).copy(order="F")
    c = np.ones((8, nblks), order="F")
    d = np.ones((8, nblks), order="F")
    expected = np.zeros((8, nblks), dtype=np.float64)
    expected[:, 1 : nblks - 1] = 2.0 * a[:, 1 : nblks - 1]
    kwargs = {"A": a, "C": c, "D": d, "nblks_c": nblks, "nblks_e": nblks, "sa_d": nblks, "soa_d": 1}
    run_check(copy.deepcopy(top), expected, order="F", call_kwargs=kwargs)

    assert lift_transients(top) == 1
    top.validate()
    assert [str(d) for d in top.arrays["t"].shape] == ["8", "nblks_c"]
    run_check(top, expected, order="F", call_kwargs=kwargs)


if __name__ == "__main__":
    test_lift_out_of_plain_nested_sdfg()
    test_lift_1d_through_map_fortran_default_appends()
    test_lift_through_map_with_nonzero_begin_uses_param_minus_begin()
    test_lift_with_suggestion_overrides_shape_and_indexes_from_begin()
    test_lift_2d_fortran_through_map()
    test_lift_2d_c_through_map()
    test_lift_2d_fortran_with_input_through_map()
    test_lift_2d_c_with_input_through_map()
    test_lift_2d_with_row_reduction_fortran()
    test_lift_through_two_levels_of_nested_sdfg_with_map()
    test_scalar_transient_left_alone()
    test_non_transient_left_alone()
    test_idempotent()
    test_two_level_nesting_both_lift()
    test_pass_class_apply_pass_returns_count()
    test_post_conditions_raise_on_wrong_lifetime()
    test_post_conditions_accept_persistent_lifetime()
    test_post_conditions_raise_on_internally_assigned_shape_symbol()
    for through_symbol in (False, True):
        test_lift_sizes_block_dim_by_indexed_argument_extent(through_symbol)
        test_lift_indexes_block_dim_like_the_argument_with_an_offset(through_symbol)
        for case in (
            ("0", "0", ["nblks_c"], "indexes no argument array"),
            ("jb", "jb", ["nblks_e"], "extent"),
            ("jb", "jb - 1", ["nblks_c"], "indexed at"),
            ("2 * jb", "jb", ["nblks_c"], "not the parameter plus an offset"),
        ):
            test_lift_refuses_block_dim_without_one_indexed_extent_and_changes_nothing(*case, through_symbol)
    test_lift_refuses_block_dim_whose_only_point_access_is_under_a_condition_and_changes_nothing()
    test_lift_sizes_block_dim_by_the_plain_point_access_beside_range_and_lower_bound_accesses()
    print("all LiftTransients tests passed")
