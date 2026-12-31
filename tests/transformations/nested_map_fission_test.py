# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``NestedMapFission``.

Each case builds a candidate SDFG (via the Python frontend where
possible) and checks whether the transformation fissions the parent map
into K copies, where K equals the number of top-level children in the
inner state's dataflow. Each positive case is compiled and run against
a NumPy reference to verify the transform is semantically sound.
"""

import numpy as np

import dace
from dace import dtypes, nodes
from dace import memlet as mm
from dace.sdfg import SDFG, SDFGState
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.sdfg.state import LoopRegion
from dace.transformation.dataflow.nested_map_fission import NestedMapFission
from dace.transformation.interstate import LoopToMap, StateFusion


def _force_sequential_maps(sdfg: dace.SDFG):
    """Avoid OpenMP codegen so the test binary loads without ``libgomp``."""
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, nodes.MapEntry):
            n.map.schedule = dtypes.ScheduleType.Sequential


M = dace.symbol("M")
N = dace.symbol("N")


def _outer_state(sdfg: dace.SDFG) -> SDFGState:
    for s in sdfg.states():
        if any(isinstance(n, nodes.MapEntry) and s.entry_node(n) is None for n in s.nodes()):
            return s
    return sdfg.start_state


def _top_level_map_entries(state: SDFGState):
    return [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and state.entry_node(n) is None]


def _prepare_nested_single_state(sdfg: dace.SDFG):
    """Lower to the shape NestedMapFission matches: each inner LoopRegion
    becomes a Map, and all sibling inner states are fused into one."""
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.apply_transformations_repeated(StateFusion)


def test_three_parallel_inner_maps_fission_into_three_parents():
    """
    for j:
        for i: x[i,j] = 1.0
        for i: y[i,j] = 2.0
        for i: z[i,j] = 3.0
    """

    @dace.program
    def kernel_three_parallel_inner_maps_fission_into_three_parents(
        x: dace.float64[N, M], y: dace.float64[N, M], z: dace.float64[N, M]
    ):
        for j in dace.map[0:M]:
            for i in range(N):
                x[i, j] = 1.0
            for i in range(N):
                y[i, j] = 2.0
            for i in range(N):
                z[i, j] = 3.0

    sdfg: dace.SDFG = kernel_three_parallel_inner_maps_fission_into_three_parents.to_sdfg(simplify=False)
    _prepare_nested_single_state(sdfg)

    # The copies keep the types of the symbols, wider than the default here
    for nested in sdfg.all_sdfgs_recursive():
        for name in list(nested.symbols):
            nested.set_symbol_type(name, dtypes.int64)
    sdfg.validate()

    state = _outer_state(sdfg)
    assert len(_top_level_map_entries(state)) == 1

    applied = sdfg.apply_transformations_repeated(NestedMapFission)
    sdfg.validate()

    assert applied == 1
    assert len(_top_level_map_entries(state)) == 3

    # Numerical verification.
    _force_sequential_maps(sdfg)
    m_val, n_val = 7, 5
    x = np.zeros((n_val, m_val), dtype=np.float64)
    y = np.zeros((n_val, m_val), dtype=np.float64)
    z = np.zeros((n_val, m_val), dtype=np.float64)
    sdfg(x=x, y=y, z=z, M=m_val, N=n_val)
    assert np.allclose(x, 1.0)
    assert np.allclose(y, 2.0)
    assert np.allclose(z, 3.0)


def test_mixed_map_and_tasklet_wraps_tasklet_with_trivial_map():
    """
    for j:
        for i: x[i,j] = 1.0
        z[j] = 3.0                  # top-level tasklet in nested state
        for i: y[i,j] = 2.0
    """

    @dace.program
    def kernel_mixed_map_and_tasklet_wraps_tasklet_with_trivial_map(
        x: dace.float64[N, M], y: dace.float64[N, M], z: dace.float64[M]
    ):
        for j in dace.map[0:M]:
            for i in range(N):
                x[i, j] = 1.0
            z[j] = 3.0
            for i in range(N):
                y[i, j] = 2.0

    sdfg: dace.SDFG = kernel_mixed_map_and_tasklet_wraps_tasklet_with_trivial_map.to_sdfg(simplify=False)
    _prepare_nested_single_state(sdfg)

    state = _outer_state(sdfg)
    assert len(_top_level_map_entries(state)) == 1

    applied = sdfg.apply_transformations_repeated(NestedMapFission)
    sdfg.validate()

    assert applied == 1
    # Three duplicated parents: two wrap an inner i-map, one wraps
    # the tasklet-in-trivial-map.
    assert len(_top_level_map_entries(state)) == 3

    _force_sequential_maps(sdfg)
    m_val, n_val = 6, 4
    x = np.zeros((n_val, m_val), dtype=np.float64)
    y = np.zeros((n_val, m_val), dtype=np.float64)
    z = np.zeros(m_val, dtype=np.float64)
    sdfg(x=x, y=y, z=z, M=m_val, N=n_val)
    assert np.allclose(x, 1.0)
    assert np.allclose(y, 2.0)
    assert np.allclose(z, 3.0)


def test_two_state_nested_sdfg_is_rejected():
    """When the NestedSDFG inside the parent map has 2 states, the
    transformation must not apply."""

    inner = SDFG("two_state_inner")
    inner.add_array("a_in", [N], dace.float64)
    inner.add_array("a_out", [N], dace.float64)
    inner.add_array("b_in", [N], dace.float64)
    inner.add_array("b_out", [N], dace.float64)

    s1 = inner.add_state("s1", is_start_block=True)
    s2 = inner.add_state("s2")
    inner.add_edge(s1, s2, dace.InterstateEdge())

    r1 = s1.add_read("a_in")
    w1 = s1.add_write("a_out")
    me1, mx1 = s1.add_map("m1", {"i": "0:N"})
    me1.add_in_connector("IN_a")
    me1.add_out_connector("OUT_a")
    mx1.add_in_connector("IN_a")
    mx1.add_out_connector("OUT_a")
    t1 = s1.add_tasklet("t1", {"x"}, {"y"}, "y = x + 1")
    s1.add_edge(r1, None, me1, "IN_a", mm.Memlet("a_in[0:N]"))
    s1.add_edge(me1, "OUT_a", t1, "x", mm.Memlet("a_in[i]"))
    s1.add_edge(t1, "y", mx1, "IN_a", mm.Memlet("a_out[i]"))
    s1.add_edge(mx1, "OUT_a", w1, None, mm.Memlet("a_out[0:N]"))

    r2 = s2.add_read("b_in")
    w2 = s2.add_write("b_out")
    me2, mx2 = s2.add_map("m2", {"i": "0:N"})
    me2.add_in_connector("IN_b")
    me2.add_out_connector("OUT_b")
    mx2.add_in_connector("IN_b")
    mx2.add_out_connector("OUT_b")
    t2 = s2.add_tasklet("t2", {"x"}, {"y"}, "y = x * 2")
    s2.add_edge(r2, None, me2, "IN_b", mm.Memlet("b_in[0:N]"))
    s2.add_edge(me2, "OUT_b", t2, "x", mm.Memlet("b_in[i]"))
    s2.add_edge(t2, "y", mx2, "IN_b", mm.Memlet("b_out[i]"))
    s2.add_edge(mx2, "OUT_b", w2, None, mm.Memlet("b_out[0:N]"))

    outer = SDFG("outer")
    for name in ("A_in", "A_out", "B_in", "B_out"):
        outer.add_array(name, [M, N], dace.float64)
    ostate = outer.add_state("ostate", is_start_block=True)
    Ar = ostate.add_read("A_in")
    Br = ostate.add_read("B_in")
    Aw = ostate.add_write("A_out")
    Bw = ostate.add_write("B_out")

    pe, px = ostate.add_map("parent", {"j": "0:M"})
    for c in ("a_in", "b_in"):
        pe.add_in_connector("IN_" + c)
        pe.add_out_connector("OUT_" + c)
    for c in ("a_out", "b_out"):
        px.add_in_connector("IN_" + c)
        px.add_out_connector("OUT_" + c)

    ns = ostate.add_nested_sdfg(inner, {"a_in", "b_in"}, {"a_out", "b_out"})
    ostate.add_edge(Ar, None, pe, "IN_a_in", mm.Memlet("A_in[0:M, 0:N]"))
    ostate.add_edge(Br, None, pe, "IN_b_in", mm.Memlet("B_in[0:M, 0:N]"))
    ostate.add_edge(pe, "OUT_a_in", ns, "a_in", mm.Memlet("A_in[j, 0:N]"))
    ostate.add_edge(pe, "OUT_b_in", ns, "b_in", mm.Memlet("B_in[j, 0:N]"))
    ostate.add_edge(ns, "a_out", px, "IN_a_out", mm.Memlet("A_out[j, 0:N]"))
    ostate.add_edge(ns, "b_out", px, "IN_b_out", mm.Memlet("B_out[j, 0:N]"))
    ostate.add_edge(px, "OUT_a_out", Aw, None, mm.Memlet("A_out[0:M, 0:N]"))
    ostate.add_edge(px, "OUT_b_out", Bw, None, mm.Memlet("B_out[0:M, 0:N]"))
    convert_legacy_nested_sdfgs(outer)
    outer.validate()

    applied = outer.apply_transformations_repeated(NestedMapFission)
    assert applied == 0
    # The outer MapEntry must still be there, singular.
    assert len(_top_level_map_entries(ostate)) == 1


def _build_velocity_for_it_35_pattern():
    """Build the CFL-clipping kernel's ``_for_it_35`` shape as a standalone SDFG.

    Outer MapEntry (``_for_it_35``) wraps a NestedSDFG that has a single
    state with two sibling inner maps (``_for_it_36``, ``_for_it_37``)
    flanked by AccessNodes. Three arrays (``cfl_clipping``, ``z_w_con_c``,
    ``maxvcfl``) are both read and written by the NSDFG, so the outer
    parent has 6 in-connectors and 4 out-connectors.

    Returns (outer_sdfg, outer_state).
    """
    NPROMA = dace.symbol("NPROMA")
    KLEV = dace.symbol("KLEV")
    NB = dace.symbol("NB")
    DD0 = dace.symbol("DD0")
    DD2 = dace.symbol("DD2")
    LEV_LO = dace.symbol("LEV_LO")
    LEV_HI = dace.symbol("LEV_HI")
    IST = dace.symbol("IST")
    IEN = dace.symbol("IEN")

    # Inner NSDFG (single state, two sibling inner maps)
    inner = SDFG("loop_body")
    inner.add_array("cfl_clipping", [NPROMA, KLEV], dace.int32)
    inner.add_array("z_w_con_c", [NPROMA, KLEV], dace.float64)
    inner.add_scalar("cfl_w_limit", dace.float64)
    inner.add_scalar("dtime", dace.float64)
    inner.add_array("maxvcfl", [KLEV, NPROMA], dace.float64)
    inner.add_array("levmask", [NB, KLEV - 1], dace.int32)
    inner.add_array(
        "__CG_p_metrics__m_ddqz_z_half", [DD0, KLEV, DD2], dace.float64, storage=dtypes.StorageType.CPU_Heap
    )
    inner.add_scalar("tmp_call_7", dace.float64, transient=True)

    ist = inner.add_state("single_state_body", is_start_block=True)

    r_zwcon = ist.add_read("z_w_con_c")
    r_cfllim = ist.add_read("cfl_w_limit")
    r_ddqz_1 = ist.add_read("__CG_p_metrics__m_ddqz_z_half")
    w_cflclip = ist.add_access("cfl_clipping")
    r_cflclip = w_cflclip  # one AN reused: _for_it_36 writes, _for_it_37 reads.
    r_dtime = ist.add_read("dtime")
    r_maxvcfl = ist.add_read("maxvcfl")
    r_zwcon_2 = ist.add_read("z_w_con_c")
    r_ddqz_2 = ist.add_read("__CG_p_metrics__m_ddqz_z_half")
    w_levmask = ist.add_write("levmask")
    w_maxvcfl = ist.add_write("maxvcfl")
    w_zwcon = ist.add_write("z_w_con_c")

    # Inner map 1: _for_it_36 - computes cfl_clipping.
    me36, mx36 = ist.add_map("single_state_body_map", {"_for_it_36": "IST:IEN + 1"})
    for c in ("z_w_con_c", "cfl_w_limit", "ddqz"):
        me36.add_in_connector("IN_" + c)
        me36.add_out_connector("OUT_" + c)
    mx36.add_in_connector("IN_cfl_clipping")
    mx36.add_out_connector("OUT_cfl_clipping")

    ist.add_edge(r_zwcon, None, me36, "IN_z_w_con_c", mm.Memlet("z_w_con_c[0:NPROMA, 0:KLEV]"))
    ist.add_edge(r_cfllim, None, me36, "IN_cfl_w_limit", mm.Memlet("cfl_w_limit[0]"))
    ist.add_edge(r_ddqz_1, None, me36, "IN_ddqz", mm.Memlet("__CG_p_metrics__m_ddqz_z_half[0:DD0, 0:KLEV, 0:DD2]"))

    t36a = ist.add_tasklet("T_abs", {"z_in"}, {"t_out"}, "t_out = abs(z_in)")
    tmp7 = ist.add_access("tmp_call_7")
    t36b = ist.add_tasklet(
        "T_cmp", {"t_in", "lim_in", "ddqz_in"}, {"c_out"}, "c_out = 1 if (t_in > (lim_in * ddqz_in)) else 0"
    )

    ist.add_edge(me36, "OUT_z_w_con_c", t36a, "z_in", mm.Memlet("z_w_con_c[0, 0]"))
    ist.add_edge(t36a, "t_out", tmp7, None, mm.Memlet("tmp_call_7[0]"))
    ist.add_edge(tmp7, None, t36b, "t_in", mm.Memlet("tmp_call_7[0]"))
    ist.add_edge(me36, "OUT_cfl_w_limit", t36b, "lim_in", mm.Memlet("cfl_w_limit[0]"))
    ist.add_edge(me36, "OUT_ddqz", t36b, "ddqz_in", mm.Memlet("__CG_p_metrics__m_ddqz_z_half[0, 0, 0]"))
    ist.add_edge(t36b, "c_out", mx36, "IN_cfl_clipping", mm.Memlet("cfl_clipping[0, 0]"))
    ist.add_edge(mx36, "OUT_cfl_clipping", w_cflclip, None, mm.Memlet("cfl_clipping[0:NPROMA, 0:KLEV]"))

    # Inner map 2: _for_it_37 - consumes cfl_clipping + others, writes levmask/maxvcfl/z_w_con_c.
    me37, mx37 = ist.add_map("single_state_body_0_map", {"_for_it_37": "IST:IEN + 1"})
    for c in ("cfl_clipping", "dtime", "z_w_con_c", "maxvcfl", "ddqz"):
        me37.add_in_connector("IN_" + c)
        me37.add_out_connector("OUT_" + c)
    for c in ("levmask", "maxvcfl", "z_w_con_c"):
        mx37.add_in_connector("IN_" + c)
        mx37.add_out_connector("OUT_" + c)

    ist.add_edge(r_cflclip, None, me37, "IN_cfl_clipping", mm.Memlet("cfl_clipping[0:NPROMA, 0:KLEV]"))
    ist.add_edge(r_dtime, None, me37, "IN_dtime", mm.Memlet("dtime[0]"))
    ist.add_edge(r_zwcon_2, None, me37, "IN_z_w_con_c", mm.Memlet("z_w_con_c[0:NPROMA, 0:KLEV]"))
    ist.add_edge(r_maxvcfl, None, me37, "IN_maxvcfl", mm.Memlet("maxvcfl[0:KLEV, 0:NPROMA]"))
    ist.add_edge(r_ddqz_2, None, me37, "IN_ddqz", mm.Memlet("__CG_p_metrics__m_ddqz_z_half[0:DD0, 0:KLEV, 0:DD2]"))

    t37 = ist.add_tasklet(
        "T_update",
        {"c_in", "zw_in", "mv_in", "dt_in", "ddqz_in"},
        {"lv_out", "mv_out", "zw_out"},
        "lv_out = c_in\nmv_out = mv_in + dt_in\nzw_out = zw_in * ddqz_in",
    )
    ist.add_edge(me37, "OUT_cfl_clipping", t37, "c_in", mm.Memlet("cfl_clipping[0, 0]"))
    ist.add_edge(me37, "OUT_z_w_con_c", t37, "zw_in", mm.Memlet("z_w_con_c[0, 0]"))
    ist.add_edge(me37, "OUT_maxvcfl", t37, "mv_in", mm.Memlet("maxvcfl[0, 0]"))
    ist.add_edge(me37, "OUT_dtime", t37, "dt_in", mm.Memlet("dtime[0]"))
    ist.add_edge(me37, "OUT_ddqz", t37, "ddqz_in", mm.Memlet("__CG_p_metrics__m_ddqz_z_half[0, 0, 0]"))

    ist.add_edge(t37, "lv_out", mx37, "IN_levmask", mm.Memlet("levmask[0, 0]"))
    ist.add_edge(t37, "mv_out", mx37, "IN_maxvcfl", mm.Memlet("maxvcfl[0, 0]"))
    ist.add_edge(t37, "zw_out", mx37, "IN_z_w_con_c", mm.Memlet("z_w_con_c[0, 0]"))
    ist.add_edge(mx37, "OUT_levmask", w_levmask, None, mm.Memlet("levmask[0:NB, 0:KLEV - 1]"))
    ist.add_edge(mx37, "OUT_maxvcfl", w_maxvcfl, None, mm.Memlet("maxvcfl[0:KLEV, 0:NPROMA]"))
    ist.add_edge(mx37, "OUT_z_w_con_c", w_zwcon, None, mm.Memlet("z_w_con_c[0:NPROMA, 0:KLEV]"))

    # Outer SDFG: parent _for_it_35 around the NSDFG
    outer = SDFG("velocity_for_it_35")
    outer.add_symbol("LEV_LO", dace.int32)  # the map bounds read them
    outer.add_symbol("LEV_HI", dace.int32)
    outer.add_array("cfl_clipping", [NPROMA, KLEV], dace.int32)
    outer.add_array("z_w_con_c", [NPROMA, KLEV], dace.float64)
    outer.add_scalar("cfl_w_limit", dace.float64)
    outer.add_scalar("dtime", dace.float64)
    outer.add_array("maxvcfl", [KLEV, NPROMA], dace.float64)
    outer.add_array("levmask", [NB, KLEV - 1], dace.int32)
    outer.add_array(
        "__CG_p_metrics__m_ddqz_z_half", [DD0, KLEV, DD2], dace.float64, storage=dtypes.StorageType.CPU_Heap
    )

    ostate = outer.add_state("outer_state", is_start_block=True)

    pe, px = ostate.add_map("single_state_body_4_map", {"_for_it_35": "LEV_LO:LEV_HI"})
    for c in ("cfl_clipping", "z_w_con_c", "cfl_w_limit", "dtime", "maxvcfl", "ddqz"):
        pe.add_in_connector("IN_" + c)
        pe.add_out_connector("OUT_" + c)
    for c in ("levmask", "maxvcfl", "z_w_con_c", "cfl_clipping"):
        px.add_in_connector("IN_" + c)
        px.add_out_connector("OUT_" + c)

    nsdfg = ostate.add_nested_sdfg(
        inner,
        inputs={"cfl_clipping", "z_w_con_c", "cfl_w_limit", "dtime", "maxvcfl", "__CG_p_metrics__m_ddqz_z_half"},
        outputs={"levmask", "maxvcfl", "z_w_con_c", "cfl_clipping"},
        symbol_mapping={
            "NPROMA": NPROMA,
            "KLEV": KLEV,
            "NB": NB,
            "DD0": DD0,
            "DD2": DD2,
            "IST": 0,
            "IEN": NPROMA - 1,
            "_for_it_35": "_for_it_35",
        },
    )

    r_cflclip_o = ostate.add_read("cfl_clipping")
    r_zwcon_o = ostate.add_read("z_w_con_c")
    r_cfllim_o = ostate.add_read("cfl_w_limit")
    r_dtime_o = ostate.add_read("dtime")
    r_maxvcfl_o = ostate.add_read("maxvcfl")
    r_ddqz_o = ostate.add_read("__CG_p_metrics__m_ddqz_z_half")
    w_levmask_o = ostate.add_write("levmask")
    w_maxvcfl_o = ostate.add_write("maxvcfl")
    w_zwcon_o = ostate.add_write("z_w_con_c")
    w_cflclip_o = ostate.add_write("cfl_clipping")

    ostate.add_edge(r_cflclip_o, None, pe, "IN_cfl_clipping", mm.Memlet("cfl_clipping[0:NPROMA, 0:KLEV]"))
    ostate.add_edge(r_zwcon_o, None, pe, "IN_z_w_con_c", mm.Memlet("z_w_con_c[0:NPROMA, 0:KLEV]"))
    ostate.add_edge(r_cfllim_o, None, pe, "IN_cfl_w_limit", mm.Memlet("cfl_w_limit[0]"))
    ostate.add_edge(r_dtime_o, None, pe, "IN_dtime", mm.Memlet("dtime[0]"))
    ostate.add_edge(r_maxvcfl_o, None, pe, "IN_maxvcfl", mm.Memlet("maxvcfl[0:KLEV, 0:NPROMA]"))
    ostate.add_edge(r_ddqz_o, None, pe, "IN_ddqz", mm.Memlet("__CG_p_metrics__m_ddqz_z_half[0:DD0, 0:KLEV, 0:DD2]"))

    ostate.add_edge(pe, "OUT_cfl_clipping", nsdfg, "cfl_clipping", mm.Memlet("cfl_clipping[0:NPROMA, 0:KLEV]"))
    ostate.add_edge(pe, "OUT_z_w_con_c", nsdfg, "z_w_con_c", mm.Memlet("z_w_con_c[0:NPROMA, 0:KLEV]"))
    ostate.add_edge(pe, "OUT_cfl_w_limit", nsdfg, "cfl_w_limit", mm.Memlet("cfl_w_limit[0]"))
    ostate.add_edge(pe, "OUT_dtime", nsdfg, "dtime", mm.Memlet("dtime[0]"))
    ostate.add_edge(pe, "OUT_maxvcfl", nsdfg, "maxvcfl", mm.Memlet("maxvcfl[0:KLEV, 0:NPROMA]"))
    ostate.add_edge(
        pe,
        "OUT_ddqz",
        nsdfg,
        "__CG_p_metrics__m_ddqz_z_half",
        mm.Memlet("__CG_p_metrics__m_ddqz_z_half[0:DD0, 0:KLEV, 0:DD2]"),
    )

    ostate.add_edge(nsdfg, "levmask", px, "IN_levmask", mm.Memlet("levmask[0:NB, 0:KLEV - 1]"))
    ostate.add_edge(nsdfg, "maxvcfl", px, "IN_maxvcfl", mm.Memlet("maxvcfl[0:KLEV, 0:NPROMA]"))
    ostate.add_edge(nsdfg, "z_w_con_c", px, "IN_z_w_con_c", mm.Memlet("z_w_con_c[0:NPROMA, 0:KLEV]"))
    ostate.add_edge(nsdfg, "cfl_clipping", px, "IN_cfl_clipping", mm.Memlet("cfl_clipping[0:NPROMA, 0:KLEV]"))

    ostate.add_edge(px, "OUT_levmask", w_levmask_o, None, mm.Memlet("levmask[0:NB, 0:KLEV - 1]"))
    ostate.add_edge(px, "OUT_maxvcfl", w_maxvcfl_o, None, mm.Memlet("maxvcfl[0:KLEV, 0:NPROMA]"))
    ostate.add_edge(px, "OUT_z_w_con_c", w_zwcon_o, None, mm.Memlet("z_w_con_c[0:NPROMA, 0:KLEV]"))
    ostate.add_edge(px, "OUT_cfl_clipping", w_cflclip_o, None, mm.Memlet("cfl_clipping[0:NPROMA, 0:KLEV]"))

    outer.validate()
    return outer, ostate


def test_velocity_for_it_35_pattern_fissions_into_two_parents():
    """Reconstruction of the CFL-clipping kernel's ``_for_it_35`` shape
    from the ICON velocity-tendencies pipeline. Exercises PLN on a
    realistic match: outer parent with dual read/write on three arrays
    (``cfl_clipping``, ``z_w_con_c``, ``maxvcfl``) and two sibling inner
    maps in the NSDFG's only state.
    """
    outer, ostate = _build_velocity_for_it_35_pattern()

    assert len(_top_level_map_entries(ostate)) == 1
    parent = _top_level_map_entries(ostate)[0]
    assert NestedMapFission().can_be_applied_to(outer, parent_entry=parent)

    applied = outer.apply_transformations_repeated(NestedMapFission)
    outer.validate()

    assert applied == 1, f"expected 1 PLN application, got {applied}"
    # Two top-level parents afterwards -- one per sibling inner map.
    assert len(_top_level_map_entries(ostate)) == 2


def test_pln_on_parent_inside_nested_sdfg_must_use_owning_sdfg():
    """``can_be_applied_to`` / ``apply_to`` look up the containing state
    via ``sdfg.states()`` on the SDFG argument. If the parent MapEntry
    lives inside a NestedSDFG but the caller passes the *top-level*
    SDFG, the lookup fails with ``StopIteration``.

    This test wraps the velocity pattern inside a NestedSDFG and
    verifies:
      1. passing the top-level SDFG raises ``StopIteration``;
      2. passing the *owning* (nested) SDFG matches and applies cleanly,
         yielding two duplicated parents inside the nested state.
    """
    import pytest

    inner_sdfg, inner_state = _build_velocity_for_it_35_pattern()

    wrapper = SDFG("wrapper")
    for name, stype in inner_sdfg.symbols.items():
        wrapper.add_symbol(name, stype)
    for name, desc in inner_sdfg.arrays.items():
        wrapper.add_datadesc(name, desc.clone())
    wstate = wrapper.add_state("wstate", is_start_block=True)
    nested = wstate.add_nested_sdfg(
        inner_sdfg,
        inputs={"cfl_clipping", "z_w_con_c", "cfl_w_limit", "dtime", "maxvcfl", "__CG_p_metrics__m_ddqz_z_half"},
        outputs={"levmask", "maxvcfl", "z_w_con_c", "cfl_clipping"},
    )
    for name in ("cfl_clipping", "z_w_con_c", "cfl_w_limit", "dtime", "maxvcfl", "__CG_p_metrics__m_ddqz_z_half"):
        r = wstate.add_read(name)
        wstate.add_edge(r, None, nested, name, mm.Memlet.from_array(name, wrapper.arrays[name]))
    for name in ("levmask", "maxvcfl", "z_w_con_c", "cfl_clipping"):
        w = wstate.add_write(name)
        wstate.add_edge(nested, name, w, None, mm.Memlet.from_array(name, wrapper.arrays[name]))

    wrapper.validate()

    parent = None
    owning_sdfg = None
    for owner in wrapper.all_sdfgs_recursive():
        for st in owner.states():
            for n in st.nodes():
                if isinstance(n, nodes.MapEntry) and "_for_it_35" in n.map.params:
                    parent, owning_sdfg = n, owner
    assert parent is not None
    assert owning_sdfg is inner_sdfg, "parent must live in the nested SDFG, not the wrapper"

    # 1. Wrong SDFG -> StopIteration.
    with pytest.raises(StopIteration):
        NestedMapFission().can_be_applied_to(wrapper, parent_entry=parent)

    # 2. Owning SDFG -> match + apply.
    assert NestedMapFission().can_be_applied_to(owning_sdfg, parent_entry=parent)
    NestedMapFission().apply_to(owning_sdfg, parent_entry=parent)
    wrapper.validate()

    top_entries = [
        n for n in inner_state.nodes() if isinstance(n, nodes.MapEntry) and inner_state.entry_node(n) is None
    ]
    assert len(top_entries) == 2


# Reproducer: NestedMapFission: refuse a library node or nested SDFG at the top level of the inner state:... (3677c80d99)
def test_library_node_beside_the_children_refuses():
    inner = SDFG("inner")
    inner.add_array("x", [3], dace.float64)
    inner.add_array("y", [3], dace.float64)
    inner.add_array("z", [3], dace.float64)
    inner.add_scalar("w", dace.float64)
    state = inner.add_state("body", is_start_block=True)
    for out in "yz":
        state.add_mapped_tasklet(
            "child",
            {"j": "0:2"},
            {"a": mm.Memlet("x[j]")},
            "b = a",
            {"b": mm.Memlet(f"{out}[j]")},
            external_edges=True,
        )
    reduce = state.add_reduce("lambda p, q: p + q", None, 0)
    state.add_edge(state.add_read("x"), None, reduce, "_in", mm.Memlet("x[0:2]"))
    state.add_edge(reduce, "_out", state.add_write("w"), None, mm.Memlet("w[0]"))

    sdfg = SDFG("library_beside_children")
    sdfg.add_array("x", [3, 3], dace.float64)
    sdfg.add_array("y", [3, 3], dace.float64)
    sdfg.add_array("z", [3, 3], dace.float64)
    sdfg.add_array("w", [3], dace.float64)
    outer = sdfg.add_state("outer", is_start_block=True)
    entry, exit_ = outer.add_map("parent", {"i": "0:2"})
    nested = outer.add_nested_sdfg(inner, {"x"}, {"y", "z", "w"})
    outer.add_memlet_path(outer.add_read("x"), entry, nested, dst_conn="x", memlet=mm.Memlet("x[i, 0:2]"))
    for out, subset in (("y", "i, 0:2"), ("z", "i, 0:2"), ("w", "i")):
        outer.add_memlet_path(nested, exit_, outer.add_write(out), src_conn=out, memlet=mm.Memlet(f"{out}[{subset}]"))
    assert not NestedMapFission.can_be_applied_to(sdfg, parent_entry=entry)


def test_a_map_local_transient_beside_the_nested_sdfg_refuses():
    """A transient the parent map's iterations keep to themselves reaches the NestedSDFG through access nodes
    inside the scope, ordered after the entry and before the exit by empty memlets. Those are no entry or exit
    plumbing: a copy of the parent map could not wire them (CloudSC's ``zdtdp`` left copies with unreachable
    exits)."""
    inner = SDFG("inner")
    inner.add_array("x", [3], dace.float64)
    inner.add_array("y", [3], dace.float64)
    inner.add_array("t", [1], dace.float64)
    state = inner.add_state("body", is_start_block=True)
    for out, subset in (("t", "0"), ("y", "j")):
        state.add_mapped_tasklet(
            "child",
            {"j": "0:1" if out == "t" else "0:3"},
            {"a": mm.Memlet("x[j]")},
            "b = a",
            {"b": mm.Memlet(f"{out}[{subset}]")},
            external_edges=True,
        )

    sdfg = SDFG("map_local_transient")
    sdfg.add_array("x", [3, 3], dace.float64)
    sdfg.add_array("y", [3, 3], dace.float64)
    sdfg.add_array("t", [1], dace.float64, transient=True)
    outer = sdfg.add_state("outer", is_start_block=True)
    entry, exit_ = outer.add_map("parent", {"i": "0:3"})
    nested = outer.add_nested_sdfg(inner, {"x": None, "t": None}, {"y": None, "t": None})
    outer.add_memlet_path(outer.add_read("x"), entry, nested, dst_conn="x", memlet=mm.Memlet("x[i, 0:3]"))
    outer.add_memlet_path(nested, exit_, outer.add_write("y"), src_conn="y", memlet=mm.Memlet("y[i, 0:3]"))
    local_in, local_out = outer.add_access("t"), outer.add_access("t")
    outer.add_nedge(entry, local_in, mm.Memlet())
    outer.add_edge(local_in, None, nested, "t", mm.Memlet("t[0]"))
    outer.add_edge(nested, "t", local_out, None, mm.Memlet("t[0]"))
    outer.add_nedge(local_out, exit_, mm.Memlet())
    assert not NestedMapFission.can_be_applied_to(sdfg, parent_entry=entry)


def _copied_out_children(chained: bool):
    """``for j in map: b[j] = 2 * a[j]; d[j] = 3 * (b if chained else c)[j]``, each statement a bare
    tasklet whose result reaches its container through a transient and a copy -- the frontend shape
    of npbench cegterg's ``hc[i, j] = np.conj(hc[j, i]); sc[i, j] = np.conj(sc[j, i])``.
    """
    second_src = "b" if chained else "c"
    inputs = ["a", second_src]
    outputs = ["b", "d"]
    inner = SDFG("copied_out_body")
    for name in ("a", "b", "c", "d"):
        if name in inputs or name in outputs:
            inner.add_array(name, [N], dace.float64)
    istate = inner.add_state("body", is_start_block=True)
    for src, dst, factor in (("a", "b", 2), (second_src, "d", 3)):
        inner.add_array(f"{src}_index", [1], dace.float64, transient=True)
        inner.add_array(f"{dst}_value", [1], dace.float64, transient=True)
        index = istate.add_access(f"{src}_index")
        value = istate.add_access(f"{dst}_value")
        tasklet = istate.add_tasklet(f"scale_{dst}", {"__in"}, {"__out"}, f"__out = {factor} * __in")
        istate.add_edge(istate.add_read(src), None, index, None, mm.Memlet(f"{src}[j]", other_subset="0"))
        istate.add_edge(index, None, tasklet, "__in", mm.Memlet(f"{src}_index[0]"))
        istate.add_edge(tasklet, "__out", value, None, mm.Memlet(f"{dst}_value[0]"))
        istate.add_edge(value, None, istate.add_write(dst), None, mm.Memlet(f"{dst}_value[0]", other_subset="j"))

    outer = SDFG("copied_out_chained" if chained else "copied_out")
    for name in ("a", "b", "c", "d"):
        outer.add_array(name, [N], dace.float64)
    state = outer.add_state("main", is_start_block=True)
    nsdfg = state.add_nested_sdfg(
        inner, dict.fromkeys(inputs), dict.fromkeys(outputs), symbol_mapping={"j": "j", "N": "N"}
    )
    entry, exit_ = state.add_map("parent", {"j": "0:N"})
    for name in inputs:
        state.add_memlet_path(state.add_read(name), entry, nsdfg, dst_conn=name, memlet=mm.Memlet(f"{name}[0:N]"))
    for name in outputs:
        state.add_memlet_path(nsdfg, exit_, state.add_write(name), src_conn=name, memlet=mm.Memlet(f"{name}[0:N]"))
    outer.validate()
    return outer, state


def test_a_result_written_through_a_copy_survives_the_fission():
    """Each duplicate kept its tasklet and the transient it writes, and dropped the copy on to the
    container: cegterg never Hermitianized ``hc`` and ``sc`` and got every eigenvalue wrong."""
    sdfg, state = _copied_out_children(chained=False)
    assert sdfg.apply_transformations_repeated(NestedMapFission) == 1
    sdfg.validate()
    assert len(_top_level_map_entries(state)) == 2

    _force_sequential_maps(sdfg)
    a, c = np.arange(1.0, 6.0), np.arange(10.0, 15.0)
    b, d = np.zeros(5), np.zeros(5)
    sdfg(a=a, b=b, c=c, d=d, N=5)
    np.testing.assert_array_equal(b, 2 * a)
    np.testing.assert_array_equal(d, 3 * c)


def test_a_container_written_through_a_copy_orders_its_reader_after_it():
    """The second statement reads ``b``, which the first writes only through its copy. The conflict
    is on the container at the end of the copy, not on the transient before it, so the reading
    duplicate must still be ordered after the writing one."""
    sdfg, state = _copied_out_children(chained=True)
    assert sdfg.apply_transformations_repeated(NestedMapFission) == 1
    sdfg.validate()
    entries = _top_level_map_entries(state)
    assert len(entries) == 2
    ordering = [(e.src, e.dst) for e in state.edges() if e.data.is_empty() and isinstance(e.src, nodes.MapExit)]
    assert len(ordering) == 1 and ordering[0][1] in entries, ordering

    _force_sequential_maps(sdfg)
    a = np.arange(1.0, 6.0)
    b, c, d = np.zeros(5), np.zeros(5), np.zeros(5)
    sdfg(a=a, b=b, c=c, d=d, N=5)
    np.testing.assert_array_equal(b, 2 * a)
    np.testing.assert_array_equal(d, 6 * a)


def test_a_copy_beside_the_children_survives():
    """``for j in map: y[j] = 2 * x[j]; z[j] = 3 * x[j]; w[j] = x[j]``, the last a bare copy between
    top-level access nodes. No child's duplicate kept it: ICON velocity_tendencies lost
    ``z_vt_ie(:, 1) = vt(:, 1)``."""
    inner = SDFG("copy_beside_body")
    for name in "xyzw":
        inner.add_array(name, [N], dace.float64)
    istate = inner.add_state("body", is_start_block=True)
    x = istate.add_read("x")
    for out, factor in (("y", 2), ("z", 3)):
        tasklet = istate.add_tasklet(f"scale_{out}", {"a"}, {"b"}, f"b = {factor} * a")
        istate.add_edge(x, None, tasklet, "a", mm.Memlet("x[j]"))
        istate.add_edge(tasklet, "b", istate.add_write(out), None, mm.Memlet(f"{out}[j]"))
    istate.add_edge(x, None, istate.add_write("w"), None, mm.Memlet("x[j]", other_subset="j"))

    sdfg = SDFG("copy_beside_children")
    for name in "xyzw":
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    nsdfg = state.add_nested_sdfg(inner, {"x"}, {"y", "z", "w"}, symbol_mapping={"j": "j", "N": "N"})
    entry, exit_ = state.add_map("parent", {"j": "0:N"})
    state.add_memlet_path(state.add_read("x"), entry, nsdfg, dst_conn="x", memlet=mm.Memlet("x[0:N]"))
    for name in "yzw":
        state.add_memlet_path(nsdfg, exit_, state.add_write(name), src_conn=name, memlet=mm.Memlet(f"{name}[0:N]"))
    sdfg.validate()

    sdfg.apply_transformations_repeated(NestedMapFission)
    sdfg.validate()
    _force_sequential_maps(sdfg)
    x = np.arange(1.0, 6.0)
    y, z, w = np.zeros(5), np.zeros(5), np.zeros(5)
    sdfg(x=x, y=y, z=z, w=w, N=5)
    np.testing.assert_array_equal(y, 2 * x)
    np.testing.assert_array_equal(z, 3 * x)
    np.testing.assert_array_equal(w, x)


def loop_around_two_maps() -> SDFG:
    """A map over a nested body whose loop runs two maps, each reading what the other wrote the trip before."""
    inner = SDFG("loop_body")
    inner.add_array("b", [5], dace.float64)
    inner.add_array("c", [5], dace.float64)
    loop = LoopRegion("step", "step < 3", "step", "step = 0", "step = step + 1")
    inner.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    c_mid = body.add_access("c")
    for label, code, source, target in (
        ("twice", "out = 2.0 * inp", body.add_read("b"), c_mid),
        ("plus", "out = inp + 1.0", c_mid, body.add_write("b")),
    ):
        body.add_mapped_tasklet(
            label,
            {"j": "0:5"},
            {"inp": mm.Memlet(f"{source.data}[j]")},
            code,
            {"out": mm.Memlet(f"{target.data}[j]")},
            input_nodes={source.data: source},
            output_nodes={target.data: target},
            external_edges=True,
        )

    sdfg = SDFG("loop_around_two_maps")
    sdfg.add_array("B", [5], dace.float64)
    sdfg.add_array("C", [5], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", {"i": "0:1"})
    nested = state.add_nested_sdfg(inner, {"b", "c"}, {"b", "c"})
    for outer, conn in (("B", "b"), ("C", "c")):
        whole = f"{outer}[0:5]"
        state.add_memlet_path(state.add_read(outer), entry, nested, dst_conn=conn, memlet=mm.Memlet(whole))
        state.add_memlet_path(nested, exit_node, state.add_write(outer), src_conn=conn, memlet=mm.Memlet(whole))
    sdfg.validate()
    return sdfg


# Reproducer: the offload fissioned a kernel with a time loop inside into two kernels and dropped the loop
def test_a_loop_around_the_body_is_rejected():
    sdfg = loop_around_two_maps()
    assert sdfg.apply_transformations_repeated(NestedMapFission) == 0
    _force_sequential_maps(sdfg)
    b, c = np.ones(5), np.zeros(5)
    sdfg(B=b, C=c)
    np.testing.assert_array_equal(b, np.full(5, 15.0))


if __name__ == "__main__":
    test_a_loop_around_the_body_is_rejected()
    test_three_parallel_inner_maps_fission_into_three_parents()
    test_mixed_map_and_tasklet_wraps_tasklet_with_trivial_map()
    test_two_state_nested_sdfg_is_rejected()
    test_velocity_for_it_35_pattern_fissions_into_two_parents()
    test_pln_on_parent_inside_nested_sdfg_must_use_owning_sdfg()
    test_library_node_beside_the_children_refuses()
    test_a_map_local_transient_beside_the_nested_sdfg_refuses()
    test_a_result_written_through_a_copy_survives_the_fission()
    test_a_container_written_through_a_copy_orders_its_reader_after_it()
    test_a_copy_beside_the_children_survives()
