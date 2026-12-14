# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Shared-denominator composite lowering in tiled bodies.

A tile body holding two single-output composite tasklets over one shared
subexpression (the adi ``pij``/``qij`` shape over ``(a * pjm1) + b``) is
decomposed into single-op tasklets with the denominator computed ONCE into one
tile temp read by both consumers, so the body tiles instead of refusing. Shapes
no tile op expresses (multi-output tasklets, output-to-output aliases, calls)
still refuse loudly.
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


def build_shared_denom_body():
    """Tile body with two composite tasklets sharing ``(aa * pj) + bb``."""
    sdfg = dace.SDFG("shared_denom_body")
    sdfg.add_array("P", (8,), dace.float64, transient=False)
    sdfg.add_array("A", (1,), dace.float64, transient=False)
    sdfg.add_array("B", (1,), dace.float64, transient=False)
    sdfg.add_array("C", (1,), dace.float64, transient=False)
    sdfg.add_array("O1", (8,), dace.float64, transient=False)
    sdfg.add_array("O2", (8,), dace.float64, transient=False)
    state = sdfg.add_state("s")
    me, mx = state.add_map("k", {"ii": "0:8"})
    inner = dace.SDFG("body_shared_denom")
    for name, shape in (("P", (8,)), ("A", (1,)), ("B", (1,)), ("C", (1,)), ("O1", (8,)), ("O2", (8,))):
        inner.add_array(name, shape, dace.float64, transient=False)
    instate = inner.add_state("body")
    p_in = instate.add_access("P")
    a_in = instate.add_access("A")
    b_in = instate.add_access("B")
    c_in = instate.add_access("C")
    o1_out = instate.add_access("O1")
    o2_out = instate.add_access("O2")
    tasklet1 = instate.add_tasklet(
        "comp_p", {"aa": None, "bb": None, "cc": None, "pj": None}, {"o1": None}, "o1 = -cc / ((aa * pj) + bb)"
    )
    instate.add_edge(a_in, None, tasklet1, "aa", Memlet("A[0]"))
    instate.add_edge(b_in, None, tasklet1, "bb", Memlet("B[0]"))
    instate.add_edge(c_in, None, tasklet1, "cc", Memlet("C[0]"))
    instate.add_edge(p_in, None, tasklet1, "pj", Memlet("P[0:8]"))
    instate.add_edge(tasklet1, "o1", o1_out, None, Memlet("O1[0:8]"))
    tasklet2 = instate.add_tasklet(
        "comp_q", {"aa": None, "bb": None, "pj": None}, {"o2": None}, "o2 = aa / ((aa * pj) + bb)"
    )
    instate.add_edge(a_in, None, tasklet2, "aa", Memlet("A[0]"))
    instate.add_edge(b_in, None, tasklet2, "bb", Memlet("B[0]"))
    instate.add_edge(p_in, None, tasklet2, "pj", Memlet("P[0:8]"))
    instate.add_edge(tasklet2, "o2", o2_out, None, Memlet("O2[0:8]"))
    nsdfg = state.add_nested_sdfg(
        inner, {"P": None, "A": None, "B": None, "C": None}, {"O1": None, "O2": None}, symbol_mapping={}
    )
    for name in ("P", "A", "B", "C"):
        state.add_memlet_path(
            state.add_access(name),
            me,
            nsdfg,
            dst_conn=name,
            memlet=Memlet(f"{name}[0:8]" if name == "P" else f"{name}[0]"),
        )
    for name in ("O1", "O2"):
        state.add_memlet_path(nsdfg, mx, state.add_access(name), src_conn=name, memlet=Memlet(f"{name}[0:8]"))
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
    """Python tasklets left in the first body state of the inner SDFG."""
    return [
        n
        for n in next(s for s in inner.states()).nodes()
        if isinstance(n, dace.nodes.Tasklet) and n.language is dace.dtypes.Language.Python
    ]


def test_shared_denominator_composite_tiles_with_single_temp():
    """The shared ``(aa * pj) + bb`` lowers once; both consumers read one temp."""
    from dace.libraries.tileops import TileUnop

    sdfg, inner = build_shared_denom_body()
    result = ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {})
    assert result is not None and result > 0
    counts = tile_op_counts(sdfg)
    assert counts.get("/", 0) == 2, f"two quotients expected, got {counts}"
    assert counts.get("*", 0) == 1, f"shared product computed once, got {counts}"
    assert counts.get("+", 0) == 1, f"shared denominator computed once, got {counts}"
    unops = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TileUnop)]
    assert len(unops) == 1 and unops[0].op == "neg", f"one negation expected, got {unops}"
    assert remaining_python_tasklets(inner) == []
    sdfg.validate()


def build_output_alias_body():
    """Two-output tasklet reading an output before its assignment (undefined value)."""
    sdfg = dace.SDFG("output_alias_body")
    sdfg.add_array("X", (8,), dace.float64, transient=False)
    sdfg.add_array("Y1", (8,), dace.float64, transient=False)
    sdfg.add_array("Y2", (8,), dace.float64, transient=False)
    state = sdfg.add_state("s")
    me, mx = state.add_map("k", {"ii": "0:8"})
    inner = dace.SDFG("body_output_alias")
    inner.add_array("X", (8,), dace.float64, transient=False)
    inner.add_array("Y1", (8,), dace.float64, transient=False)
    inner.add_array("Y2", (8,), dace.float64, transient=False)
    instate = inner.add_state("body")
    x_in = instate.add_access("X")
    y1_out = instate.add_access("Y1")
    y2_out = instate.add_access("Y2")
    tasklet = instate.add_tasklet("shift", {"ix": None}, {"oy1": None, "oy2": None}, "oy1 = oy2\noy2 = 0.5 * ix + 0.25")
    instate.add_edge(x_in, None, tasklet, "ix", Memlet("X[0:8]"))
    instate.add_edge(tasklet, "oy1", y1_out, None, Memlet("Y1[0:8]"))
    instate.add_edge(tasklet, "oy2", y2_out, None, Memlet("Y2[0:8]"))
    nsdfg = state.add_nested_sdfg(inner, {"X": None}, {"Y1": None, "Y2": None}, symbol_mapping={})
    state.add_memlet_path(state.add_access("X"), me, nsdfg, dst_conn="X", memlet=Memlet("X[0:8]"))
    for name in ("Y1", "Y2"):
        state.add_memlet_path(nsdfg, mx, state.add_access(name), src_conn=name, memlet=Memlet(f"{name}[0:8]"))
    state.add_nedge(nsdfg, mx, dace.Memlet())
    return sdfg, inner


def test_output_to_output_alias_still_refuses():
    """An output read before its assignment observes an undefined value: decline intact."""
    sdfg, inner = build_output_alias_body()
    assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is None
    body_state = next(s for s in inner.states())
    assert any(isinstance(n, dace.nodes.Tasklet) for n in body_state.nodes())
    assert not any(isinstance(n, TileBinop) for n in body_state.nodes())
    sdfg.validate()


def build_call_composite_body():
    """Single-output composite calling a function the detectors cannot classify."""
    sdfg = dace.SDFG("call_composite_body")
    sdfg.add_array("P", (8,), dace.float64, transient=False)
    sdfg.add_array("A", (1,), dace.float64, transient=False)
    sdfg.add_array("O1", (8,), dace.float64, transient=False)
    state = sdfg.add_state("s")
    me, mx = state.add_map("k", {"ii": "0:8"})
    inner = dace.SDFG("body_call_composite")
    inner.add_array("P", (8,), dace.float64, transient=False)
    inner.add_array("A", (1,), dace.float64, transient=False)
    inner.add_array("O1", (8,), dace.float64, transient=False)
    instate = inner.add_state("body")
    p_in = instate.add_access("P")
    a_in = instate.add_access("A")
    o1_out = instate.add_access("O1")
    tasklet = instate.add_tasklet("comp_call", {"aa": None, "pj": None}, {"o1": None}, "o1 = my_split(aa * pj) + 1.0")
    instate.add_edge(a_in, None, tasklet, "aa", Memlet("A[0]"))
    instate.add_edge(p_in, None, tasklet, "pj", Memlet("P[0:8]"))
    instate.add_edge(tasklet, "o1", o1_out, None, Memlet("O1[0:8]"))
    nsdfg = state.add_nested_sdfg(inner, {"P": None, "A": None}, {"O1": None}, symbol_mapping={})
    state.add_memlet_path(state.add_access("P"), me, nsdfg, dst_conn="P", memlet=Memlet("P[0:8]"))
    state.add_memlet_path(state.add_access("A"), me, nsdfg, dst_conn="A", memlet=Memlet("A[0]"))
    state.add_memlet_path(nsdfg, mx, state.add_access("O1"), src_conn="O1", memlet=Memlet("O1[0:8]"))
    state.add_nedge(nsdfg, mx, dace.Memlet())
    return sdfg, inner


def test_call_composite_still_refuses():
    """A composite with a call the detectors cannot classify stays refused and intact."""
    sdfg, inner = build_call_composite_body()
    assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is None
    assert any(isinstance(n, dace.nodes.Tasklet) for n in next(s for s in inner.states()).nodes())
    sdfg.validate()


N = dace.symbol("N")


@dace.program
def adi_shared_denom(p: dace.float64[16, 16], q: dace.float64[16, 16]):
    a = dace.define_local([1], dace.float64)
    b = dace.define_local([1], dace.float64)
    c = dace.define_local([1], dace.float64)
    with dace.tasklet:
        oa >> a
        ob >> b
        oc >> c
        oa = 1.0
        ob = 2.0
        oc = 3.0
    for i in range(1, 15):
        for j in range(1, 15):
            with dace.tasklet:
                aa << a
                bb << b
                cc << c
                pjm1 << p[i, j - 1]
                qjm1 << q[i, j - 1]
                pij >> p[i, j]
                qij >> q[i, j]
                pij = -cc / ((aa * pjm1) + bb)
                qij = (pjm1 - qjm1) / ((aa * pjm1) + bb)


def sequential_reference(p, q):
    """Plain-python reference for the mini sweep above."""
    ref_p, ref_q = p.copy(), q.copy()
    for i in range(1, 15):
        for j in range(1, 15):
            ref_p[i, j] = -3.0 / ((1.0 * ref_p[i, j - 1]) + 2.0)
            ref_q[i, j] = (ref_p[i, j - 1] - ref_q[i, j - 1]) / ((1.0 * ref_p[i, j - 1]) + 2.0)
    return ref_p, ref_q


def test_shared_denominator_end_to_end_matches_sequential():
    """Full canonicalize+vectorize tiles the shared-denominator sweep warning-free."""
    sdfg = adi_shared_denom.to_sdfg(simplify=True)
    sdfg.name = "shared_denom_e2e"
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
    counts = tile_op_counts(sdfg)
    assert counts.get("/", 0) >= 2, f"expected tiled quotients, got {counts}"
    p = (np.arange(256, dtype=np.float64).reshape(16, 16) / 256.0) + 1.0
    q = (np.arange(256, dtype=np.float64).reshape(16, 16) / 512.0) + 2.0
    ref_p, ref_q = sequential_reference(p, q)
    got = {"p": p.copy(), "q": q.copy()}
    sdfg.compile()(**got)
    assert np.allclose(got["p"], ref_p, rtol=1e-9, atol=1e-11)
    assert np.allclose(got["q"], ref_q, rtol=1e-9, atol=1e-11)


def build_temp_name_body(first_in, out_names=("o1", "o2"), map_param="ii", label="temp_name"):
    """Two single-output composites sharing ``(X * bb) + cc``, with caller-named connectors.

    Scalar per-lane memlets so a declined (intact) body still executes: declining
    must preserve a working program, not only an unchanged graph. ``first_in`` is
    the first tasklet's first input connector; ordinary names (e.g. ``aa``) share
    one temp, while minted-temp spellings (``sht0``, ``__t0_u0``) must decline.
    """
    sdfg = dace.SDFG(f"temp_name_{label}")
    for name in ("A", "B", "C", "O1", "O2"):
        sdfg.add_array(name, (8,), dace.float64)
    state = sdfg.add_state("s")
    me, mx = state.add_map("k", {map_param: "0:8"})
    inner = dace.SDFG(f"body_temp_name_{label}")
    for name in ("A", "B", "C", "O1", "O2"):
        inner.add_array(name, (8,), dace.float64)
    instate = inner.add_state("body")
    a_in = instate.add_access("A")
    b_in = instate.add_access("B")
    c_in = instate.add_access("C")
    o1_out = instate.add_access("O1")
    o2_out = instate.add_access("O2")
    tasklet1 = instate.add_tasklet(
        "comp1",
        {first_in: None, "bb": None, "cc": None},
        {out_names[0]: None},
        f"{out_names[0]} = ({first_in} * bb) + cc",
    )
    instate.add_edge(a_in, None, tasklet1, first_in, Memlet(f"A[{map_param}]"))
    instate.add_edge(b_in, None, tasklet1, "bb", Memlet(f"B[{map_param}]"))
    instate.add_edge(c_in, None, tasklet1, "cc", Memlet(f"C[{map_param}]"))
    instate.add_edge(tasklet1, out_names[0], o1_out, None, Memlet(f"O1[{map_param}]"))
    tasklet2 = instate.add_tasklet(
        "comp2", {"aa": None, "bb": None, "cc": None}, {out_names[1]: None}, f"{out_names[1]} = (aa * bb) + cc"
    )
    instate.add_edge(a_in, None, tasklet2, "aa", Memlet(f"A[{map_param}]"))
    instate.add_edge(b_in, None, tasklet2, "bb", Memlet(f"B[{map_param}]"))
    instate.add_edge(c_in, None, tasklet2, "cc", Memlet(f"C[{map_param}]"))
    instate.add_edge(tasklet2, out_names[1], o2_out, None, Memlet(f"O2[{map_param}]"))
    nsdfg = state.add_nested_sdfg(inner, {"A": None, "B": None, "C": None}, {"O1": None, "O2": None}, symbol_mapping={})
    for name in ("A", "B", "C"):
        state.add_memlet_path(state.add_access(name), me, nsdfg, dst_conn=name, memlet=Memlet(f"{name}[0:8]"))
    for name in ("O1", "O2"):
        state.add_memlet_path(nsdfg, mx, state.add_access(name), src_conn=name, memlet=Memlet(f"{name}[0:8]"))
    state.add_nedge(nsdfg, mx, dace.Memlet())
    return sdfg, inner


def temp_arrays(inner, known=("A", "B", "C", "O", "O1", "O2")):
    """Shared-temp arrays minted by decomposition (anything beyond the known fixture arrays and ordering tokens)."""
    return sorted(
        name for name, desc in inner.arrays.items() if name not in known and not isinstance(desc, dace.data.Token)
    )


def composite_tasklets(inner):
    """Remaining original composite tasklets (``comp*``) in the body state."""
    return [
        n
        for n in next(s for s in inner.states() if s.label == "body").nodes()
        if isinstance(n, dace.nodes.Tasklet) and n.label.startswith("comp")
    ]


def run_temp_name_body(sdfg, seed=0):
    """Execute the declined (intact) body and return input and output arrays."""
    rng = np.random.default_rng(seed)
    args = {name: rng.uniform(-1.0, 1.0, 8) for name in ("A", "B", "C")}
    out = {"O1": np.zeros(8), "O2": np.zeros(8)}
    sdfg(A=args["A"].copy(), B=args["B"].copy(), C=args["C"].copy(), O1=out["O1"], O2=out["O2"])
    return args, out


def test_shared_temp_name_collision_declines_intact():
    """A connector literally named like a generated temp refuses the whole batch, unchanged."""
    sdfg, inner = build_temp_name_body("sht0", label="in_collision")
    before = sdfg.to_json()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    assert temp_arrays(inner) == []
    assert len(composite_tasklets(inner)) == 2
    sdfg.validate()
    args, out = run_temp_name_body(sdfg)
    expected = args["A"] * args["B"] + args["C"]
    assert np.allclose(out["O1"], expected) and np.allclose(out["O2"], expected)


def test_output_connector_temp_name_collision_declines_intact():
    """An output connector literally named like a generated temp refuses the batch, unchanged."""
    sdfg, inner = build_temp_name_body("aa", out_names=("sht0", "o2"), label="out_collision")
    before = sdfg.to_json()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    assert temp_arrays(inner) == []
    sdfg.validate()
    args, out = run_temp_name_body(sdfg, seed=4)
    expected = args["A"] * args["B"] + args["C"]
    assert np.allclose(out["O1"], expected) and np.allclose(out["O2"], expected)


def test_renamed_temp_name_collision_declines_intact():
    """A connector matching a renamed SSA temp (``__tN_uM``) refuses the batch, unchanged."""
    sdfg, inner = build_temp_name_body("__t0_u0", label="renamed_collision")
    before = sdfg.to_json()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    assert temp_arrays(inner) == []
    sdfg.validate()
    args, out = run_temp_name_body(sdfg, seed=1)
    expected = args["A"] * args["B"] + args["C"]
    assert np.allclose(out["O1"], expected) and np.allclose(out["O2"], expected)


def build_symbol_temp_name_body():
    """Single composite reading the map parameter ``sht0`` as a symbol (scalar memlets)."""
    sdfg = dace.SDFG("temp_name_symbol")
    for name in ("A", "B", "O"):
        sdfg.add_array(name, (8,), dace.float64)
    state = sdfg.add_state("s")
    me, mx = state.add_map("k", {"sht0": "0:8"})
    inner = dace.SDFG("body_temp_name_symbol")
    for name in ("A", "B", "O"):
        inner.add_array(name, (8,), dace.float64)
    instate = inner.add_state("body")
    a_in = instate.add_access("A")
    b_in = instate.add_access("B")
    o_out = instate.add_access("O")
    tasklet = instate.add_tasklet("comp", {"aa": None, "bb": None}, {"o": None}, "o = (aa * bb) + sht0")
    instate.add_edge(a_in, None, tasklet, "aa", dace.Memlet("A[sht0]"))
    instate.add_edge(b_in, None, tasklet, "bb", dace.Memlet("B[sht0]"))
    instate.add_edge(tasklet, "o", o_out, None, dace.Memlet("O[sht0]"))
    nsdfg = state.add_nested_sdfg(inner, {"A": None, "B": None}, {"O": None}, symbol_mapping={})
    state.add_memlet_path(state.add_access("A"), me, nsdfg, dst_conn="A", memlet=dace.Memlet("A[0:8]"))
    state.add_memlet_path(state.add_access("B"), me, nsdfg, dst_conn="B", memlet=dace.Memlet("B[0:8]"))
    state.add_memlet_path(nsdfg, mx, state.add_access("O"), src_conn="O", memlet=dace.Memlet("O[0:8]"))
    state.add_nedge(nsdfg, mx, dace.Memlet())
    return sdfg, inner


def test_symbol_temp_name_collision_declines_intact():
    """A symbol (here the map parameter) matching a generated temp name refuses the batch, unchanged."""
    sdfg, inner = build_symbol_temp_name_body()
    before = sdfg.to_json()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    assert temp_arrays(inner) == []
    sdfg.validate()
    rng = np.random.default_rng(2)
    a, b = rng.uniform(-1.0, 1.0, 8), rng.uniform(-1.0, 1.0, 8)
    out = np.zeros(8)
    sdfg(A=a.copy(), B=b.copy(), O=out)
    assert np.allclose(out, a * b + np.arange(8))


def test_ordinary_names_still_share_single_temp():
    """Ordinary connector names still decompose: one shared temp, originals gone."""
    sdfg, inner = build_temp_name_body("zz", label="ordinary_control")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is not None
    assert len(temp_arrays(inner)) == 1
    assert composite_tasklets(inner) == []
    sdfg.validate()


def build_cross_state_body():
    """Identical composites in two body states: temps must stay per-state (no cross-state sharing)."""
    sdfg = dace.SDFG("temp_name_cross_state")
    for name in ("A", "B", "O1", "O2"):
        sdfg.add_array(name, (8,), dace.float64)
    state = sdfg.add_state("s")
    me, mx = state.add_map("k", {"ii": "0:8"})
    inner = dace.SDFG("body_temp_name_cross_state")
    for name in ("A", "B", "O1", "O2"):
        inner.add_array(name, (8,), dace.float64)
    prev = None
    for idx, out in enumerate(("O1", "O2")):
        instate = inner.add_state(f"body{idx}")
        if prev is not None:
            inner.add_edge(prev, instate, dace.InterstateEdge())
        prev = instate
        a_in = instate.add_access("A")
        b_in = instate.add_access("B")
        o_out = instate.add_access(out)
        tasklet = instate.add_tasklet(f"comp{idx}", {"aa": None, "bb": None}, {"o": None}, "o = (aa * bb) + 0.5")
        instate.add_edge(a_in, None, tasklet, "aa", dace.Memlet("A[0:8]"))
        instate.add_edge(b_in, None, tasklet, "bb", dace.Memlet("B[0:8]"))
        instate.add_edge(tasklet, "o", o_out, None, dace.Memlet(f"{out}[0:8]"))
    nsdfg = state.add_nested_sdfg(inner, {"A": None, "B": None}, {"O1": None, "O2": None}, symbol_mapping={})
    state.add_memlet_path(state.add_access("A"), me, nsdfg, dst_conn="A", memlet=dace.Memlet("A[0:8]"))
    state.add_memlet_path(state.add_access("B"), me, nsdfg, dst_conn="B", memlet=dace.Memlet("B[0:8]"))
    state.add_memlet_path(nsdfg, mx, state.add_access("O1"), src_conn="O1", memlet=dace.Memlet("O1[0:8]"))
    state.add_memlet_path(nsdfg, mx, state.add_access("O2"), src_conn="O2", memlet=dace.Memlet("O2[0:8]"))
    state.add_nedge(nsdfg, mx, dace.Memlet())
    return sdfg, inner


def test_cross_state_composites_keep_separate_temps():
    """Identical composites in different states must not share one temp; numerics hold; second run is a no-op."""
    sdfg, inner = build_cross_state_body()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is not None
    assert len(temp_arrays(inner)) == 2
    sdfg.validate()
    rng = np.random.default_rng(3)
    a, b = rng.uniform(-1.0, 1.0, 8), rng.uniform(-1.0, 1.0, 8)
    o1, o2 = np.zeros(8), np.zeros(8)
    sdfg(A=a.copy(), B=b.copy(), O1=o1, O2=o2)
    assert np.allclose(o1, a * b + 0.5) and np.allclose(o2, a * b + 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert ConvertTaskletsToTileOps(widths=(8,)).apply_pass(sdfg, {}) is None
    sdfg.validate()


if __name__ == "__main__":
    test_shared_denominator_composite_tiles_with_single_temp()
    test_output_to_output_alias_still_refuses()
    test_call_composite_still_refuses()
    test_shared_denominator_end_to_end_matches_sequential()
    test_shared_temp_name_collision_declines_intact()
    test_output_connector_temp_name_collision_declines_intact()
    test_renamed_temp_name_collision_declines_intact()
    test_symbol_temp_name_collision_declines_intact()
    test_ordinary_names_still_share_single_temp()
    test_cross_state_composites_keep_separate_temps()
