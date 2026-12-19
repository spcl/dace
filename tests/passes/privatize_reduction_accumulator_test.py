# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for ``privatize_reduction_accumulator``.

The helper converts WCR-on-array-element reductions (e.g. ``dot[0] WCR-+= val``
inside a parallel map) into WCR-on-scalar + init + writeback. The resulting
SDFG has a transient ``Scalar`` accumulator the OMP codegen can name in a
``reduction(op:scalar)`` clause.
"""

import numpy as np

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow.trivial_tasklet_elimination import TrivialTaskletElimination
from dace.transformation.dataflow.wcr_conversion import AugAssignToWCR
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.interstate.state_fusion import StateFusion
from dace.transformation.passes.canonicalize.privatize_reduction_accumulator import (
    FoldSequentialPrivateAccumulators,
    privatize_reduction_accumulator,
)
from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated

N = dace.symbol("N")


def _build_wcr_map(prog) -> dace.SDFG:
    """Build the simplified SDFG and run the AugAssignToWCR + LoopToMap +
    state-fusion + inline path that produces a parallel WCR-map with the WCR
    target as an array element. This matches the canonicalize order in which
    ``privatize_reduction_accumulator`` is called."""
    sdfg = prog.to_sdfg(simplify=True)
    PatternMatchAndApplyRepeated([TrivialTaskletElimination()]).apply_pass(sdfg, {})
    sdfg.apply_transformations_repeated(AugAssignToWCR, validate=False, validate_all=False, permissive=True)
    sdfg.apply_transformations_repeated(LoopToMap, validate=False, validate_all=False)
    PatternMatchAndApplyRepeated([StateFusion()]).apply_pass(sdfg, {})
    PatternMatchAndApplyRepeated([InlineSDFG()]).apply_pass(sdfg, {})
    return sdfg


def privatize_all(sdfg: dace.SDFG) -> int | None:
    count = 0
    for state in list(sdfg.states()):
        for map_exit in [n for n in state.nodes() if isinstance(n, nodes.MapExit)]:
            for edge in list(state.in_edges(map_exit)):
                count += privatize_reduction_accumulator(state, map_exit, edge)
    return count or None


def _count_wcr_edges(sdfg: dace.SDFG):
    wcr_arr_elem = 0
    wcr_scalar = 0
    for st in sdfg.states():
        for e in st.edges():
            if e.data is None or e.data.wcr is None:
                continue
            desc = sdfg.arrays.get(e.data.data)
            if desc is None:
                continue
            from dace import data

            if isinstance(desc, data.Scalar):
                wcr_scalar += 1
            else:
                wcr_arr_elem += 1
    return wcr_arr_elem, wcr_scalar


# Basic shape: a dot product whose accumulator is an array slot.


@dace.program
def _array_slot_dot(a: dace.float64[N], b: dace.float64[N], dot: dace.float64[N]):
    dot[0] = 0.0
    for i in range(N):
        dot[0] = dot[0] + a[i] * b[i]


def test_array_slot_dot_product_privatized():
    """``dot[0] WCR-+= a[i]*b[i]`` -- WCR target becomes a transient Scalar,
    init state seeds it from ``dot[0]``, writeback state copies back."""
    sdfg = _build_wcr_map(_array_slot_dot)
    arr_wcr_before, scalar_wcr_before = _count_wcr_edges(sdfg)
    # Pre-condition: the AugAssignToWCR + L2M path produced an array-element
    # WCR write.
    assert arr_wcr_before >= 1
    assert scalar_wcr_before == 0

    lifted = privatize_all(sdfg)
    sdfg.validate()
    assert lifted == 1

    # Post-condition: the WCR target is now a Scalar, no array-elem WCR left.
    arr_wcr_after, scalar_wcr_after = _count_wcr_edges(sdfg)
    assert arr_wcr_after == 0
    assert scalar_wcr_after >= 1

    # New ``_priv_*`` transient scalar appears.
    priv_arrays = sorted(k for k in sdfg.arrays if k.startswith("_priv_"))
    assert len(priv_arrays) == 1, priv_arrays
    from dace import data

    assert isinstance(sdfg.arrays[priv_arrays[0]], data.Scalar)

    # Numerical correctness.
    n = 64
    rng = np.random.default_rng(0)
    a = rng.random(n)
    b = rng.random(n)
    dot = np.zeros(n)
    sdfg(a=a, b=b, dot=dot, N=n)
    assert np.isclose(dot[0], float((a * b).sum()))


# Multiple reductions in the same SDFG -- the pass must mint UNIQUE scalar
# names across loop nests (no collisions).


@dace.program
def _two_independent_reductions(a: dace.float64[N], b: dace.float64[N], dot: dace.float64[N], out: dace.float64[N]):
    # First reduction: dot += a*b.
    dot[0] = 0.0
    for i in range(N):
        dot[0] = dot[0] + a[i] * b[i]
    # Second reduction (target lives in a DIFFERENT array): out += a.
    out[0] = 0.0
    for i in range(N):
        out[0] = out[0] + a[i]


def test_two_reductions_get_unique_scalar_names():
    """Two parallel WCR-maps targeting different array elements -- each must
    get its OWN transient scalar; names must not collide."""
    sdfg = _build_wcr_map(_two_independent_reductions)
    arr_wcr_before, _ = _count_wcr_edges(sdfg)
    assert arr_wcr_before >= 2

    lifted = privatize_all(sdfg)
    sdfg.validate()
    assert lifted == 2

    priv_arrays = sorted(k for k in sdfg.arrays if k.startswith("_priv_"))
    # Two distinct privatized scalars, no duplicate names.
    assert len(priv_arrays) == 2
    assert len(set(priv_arrays)) == 2

    n = 64
    rng = np.random.default_rng(1)
    a = rng.random(n)
    b = rng.random(n)
    dot = np.zeros(n)
    out = np.zeros(n)
    sdfg(a=a, b=b, dot=dot, out=out, N=n)
    assert np.isclose(dot[0], float((a * b).sum()))
    assert np.isclose(out[0], float(a.sum()))


# Two reductions targeting the SAME array name (e.g. ``acc[0]`` and ``acc[1]``)
# -- still must mint distinct scalar names, AND the writeback subsets must
# point at the correct slots.


@dace.program
def _two_reductions_same_array(a: dace.float64[N], b: dace.float64[N], acc: dace.float64[N]):
    acc[0] = 0.0
    acc[1] = 0.0
    for i in range(N):
        acc[0] = acc[0] + a[i] * b[i]
    for i in range(N):
        acc[1] = acc[1] + a[i]


def test_two_reductions_same_array_get_unique_names():
    """Both reductions write into different slots of the same array."""
    sdfg = _build_wcr_map(_two_reductions_same_array)
    lifted = privatize_all(sdfg)
    sdfg.validate()
    assert lifted == 2

    priv_arrays = sorted(k for k in sdfg.arrays if k.startswith("_priv_acc"))
    # Both scalars share the prefix '_priv_acc' but each carries a distinct
    # suffix from ``find_new_name=True``.
    assert len(priv_arrays) == 2
    assert len(set(priv_arrays)) == 2

    n = 64
    rng = np.random.default_rng(2)
    a = rng.random(n)
    b = rng.random(n)
    acc = np.zeros(n)
    sdfg(a=a, b=b, acc=acc, N=n)
    assert np.isclose(acc[0], float((a * b).sum()))
    assert np.isclose(acc[1], float(a.sum()))


# Idempotence: a second invocation must NOT re-privatize already-scalar WCRs.


def test_idempotent_no_double_privatize():
    sdfg = _build_wcr_map(_array_slot_dot)
    privatize_all(sdfg)
    arrays_after_first = set(sdfg.arrays.keys())
    # Second invocation: pass must NOT add any new ``_priv_`` arrays nor
    # split any further states (the WCR target is already a Scalar).
    lifted2 = privatize_all(sdfg)
    assert lifted2 is None
    assert set(sdfg.arrays.keys()) == arrays_after_first


def test_targeted_helper_rewrites_single_wcr_edge():
    """The targeted helper ``privatize_reduction_accumulator(state, map_exit,
    wcr_edge)`` rewrites the one edge it is handed, with no SDFG-wide scan.

    Callers that already know which WCR edge they want to privatize (e.g.,
    ``LoopToReduce`` after emitting a Map+WCR in ``prefer='wcr-scalar'``
    mode) should not have to run a whole-SDFG pass to apply the rewrite to
    one specific edge.
    """
    from dace.transformation.passes.canonicalize.privatize_reduction_accumulator import (
        privatize_reduction_accumulator,
    )

    sdfg = _build_wcr_map(_array_slot_dot)

    # Locate THE WCR-bearing MapExit IN-edge by walking the SDFG.
    target_state = None
    target_map_exit = None
    target_edge = None
    for state in sdfg.states():
        for n in state.nodes():
            if not isinstance(n, nodes.MapExit):
                continue
            for e in state.in_edges(n):
                if e.data is not None and e.data.wcr is not None:
                    target_state = state
                    target_map_exit = n
                    target_edge = e
                    break
            if target_edge is not None:
                break
        if target_edge is not None:
            break
    assert target_edge is not None, "test setup must produce a WCR-bearing MapExit IN-edge"

    arrays_before = set(sdfg.arrays.keys())
    ok = privatize_reduction_accumulator(target_state, target_map_exit, target_edge)
    assert ok is True, "the helper must report the rewrite landed"
    sdfg.validate()
    # The rewrite added a transient scalar; the original array's descriptor stays.
    new_arrays = set(sdfg.arrays.keys()) - arrays_before
    assert any(n.startswith("_priv_") for n in new_arrays), (
        f"expected a ``_priv_*`` scalar descriptor to appear; new arrays: {new_arrays}"
    )

    # Numerical sanity: re-run the SDFG and confirm the dot product still matches.
    n = 64
    rng = np.random.default_rng(0)
    a = rng.standard_normal(n)
    b = rng.standard_normal(n)
    dot = np.zeros(n)
    sdfg(a=a.copy(), b=b.copy(), dot=dot, N=n)
    assert np.isclose(dot[0], float((a * b).sum()))


def test_targeted_helper_refuses_non_wcr_edge():
    """When the helper is handed an edge without a WCR annotation, it must
    return ``False`` and leave the SDFG untouched -- the caller may probe
    several candidate edges and the helper must be safe to call on
    non-matches.
    """
    from dace.transformation.passes.canonicalize.privatize_reduction_accumulator import (
        privatize_reduction_accumulator,
    )

    sdfg = _build_wcr_map(_array_slot_dot)
    # Pick a MapExit and an OUT-edge of it -- not a WCR IN-edge, so the
    # helper must reject.
    target_state = None
    target_map_exit = None
    non_wcr_edge = None
    for state in sdfg.states():
        for n in state.nodes():
            if not isinstance(n, nodes.MapExit):
                continue
            outs = list(state.out_edges(n))
            if outs:
                target_state = state
                target_map_exit = n
                non_wcr_edge = outs[0]
                break
        if non_wcr_edge is not None:
            break
    assert non_wcr_edge is not None
    arrays_before = set(sdfg.arrays.keys())
    ok = privatize_reduction_accumulator(target_state, target_map_exit, non_wcr_edge)
    assert ok is False, "the helper must reject a non-WCR edge"
    assert set(sdfg.arrays.keys()) == arrays_before


# Reproducer: Fix ordering-edge, WCR and View handling across the simplify and canonicalize passes (4d46aa8edf)
def test_ordering_memlet_is_not_an_in_state_init():
    """An empty memlet into a second accumulator AccessNode writes nothing, so it must not be
    mistaken for an in-state ``acc = 0``: that drops the incoming seed."""
    n = 16
    sdfg = dace.SDFG("priv_ordering")
    sdfg.add_array("a", [n], dace.float64)
    sdfg.add_array("dot", [1], dace.float64)
    sdfg.add_array("z", [1], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i=f"0:{n}"))
    me.add_in_connector("IN_a")
    me.add_out_connector("OUT_a")
    mx.add_in_connector("IN_dot")
    mx.add_out_connector("OUT_dot")
    tasklet = state.add_tasklet("acc", {"__a"}, {"__o"}, "__o = __a")
    state.add_edge(state.add_read("a"), None, me, "IN_a", dace.Memlet(f"a[0:{n}]"))
    state.add_edge(me, "OUT_a", tasklet, "__a", dace.Memlet("a[i]"))
    wcr = "lambda x, y: x + y"
    state.add_edge(tasklet, "__o", mx, "IN_dot", dace.Memlet(data="dot", subset="0", wcr=wcr))
    state.add_edge(mx, "OUT_dot", state.add_write("dot"), None, dace.Memlet(data="dot", subset="0", wcr=wcr))
    state.add_edge(state.add_read("z"), None, state.add_access("dot"), None, dace.Memlet())
    sdfg.validate()

    assert privatize_all(sdfg) == 1
    sdfg.validate()

    rng = np.random.default_rng(5)
    a = rng.random(n)
    dot = np.array([7.0])
    sdfg(a=a, dot=dot, z=np.zeros(1))
    assert np.allclose(dot[0], 7.0 + a.sum()), f"seed dropped: got {dot[0]}, want {7.0 + a.sum()}"


def test_a_reader_after_the_reduction_in_the_same_state_reads_the_writeback():
    """``out[0] = 2 * s[0]`` follows the reduction in its state: the scalar is written back to ``s`` in that state,
    ahead of the reader."""

    @dace.program
    def reduce_then_read(a: dace.float64[8], s: dace.float64[1], out: dace.float64[1]):
        for i in dace.map[0:8]:
            s[0] += a[i]
        out[0] = 2.0 * s[0]

    sdfg = reduce_then_read.to_sdfg(simplify=True)
    assert privatize_all(sdfg) == 1
    sdfg.validate()
    s, out = np.ones(1), np.zeros(1)
    sdfg(a=np.arange(8.0), s=s, out=out)
    assert out[0] == 58.0


def test_in_state_seed_is_written_before_the_reduction_map():
    """``s[0] = 5; for i in map: s[0] += a[i]; c[0] = 2 * s[0]`` with the seed in the map's state, which the
    frontend no longer fuses into one state."""
    sdfg = dace.SDFG("seed_reduce_read")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    sdfg.add_array("c", [1], dace.float64)
    state = sdfg.add_state()
    seed = state.add_tasklet("seed", {}, {"__o"}, "__o = 5.0")
    s_init = state.add_access("s")
    state.add_edge(seed, "__o", s_init, None, dace.Memlet("s[0]"))
    s_out = state.add_write("s")
    _, me, _ = state.add_mapped_tasklet(
        "acc",
        {"i": "0:8"},
        {"__a": dace.Memlet("a[i]")},
        "__o = __a",
        {"__o": dace.Memlet("s[0]", wcr="lambda x, y: x + y")},
        output_nodes={"s": s_out},
        external_edges=True,
    )
    state.add_nedge(s_init, me, dace.Memlet())
    double = state.add_tasklet("double", {"__s"}, {"__c"}, "__c = __s * 2.0")
    state.add_edge(s_out, None, double, "__s", dace.Memlet("s[0]"))
    state.add_edge(double, "__c", state.add_write("c"), None, dace.Memlet("c[0]"))
    sdfg.validate()

    assert privatize_all(sdfg) == 1
    sdfg.validate()
    s, c = np.ones(1), np.zeros(1)
    sdfg(a=np.arange(8.0), s=s, c=c)
    assert c[0] == 66.0


def test_two_maps_reducing_into_one_slot_in_one_state_keep_both_sums():
    sdfg = dace.SDFG("two_reductions")
    sdfg.add_array("acc", [2], dace.float64)
    sdfg.add_array("x", [10], dace.float64)
    sdfg.add_array("y", [10], dace.float64)
    state = sdfg.add_state()
    for name in ("x", "y"):
        state.add_mapped_tasklet(
            name,
            {"i": "0:10"},
            {"v": dace.Memlet(f"{name}[i]")},
            "o = v",
            {"o": dace.Memlet("acc[0]", wcr="lambda a, b: a + b")},
            external_edges=True,
        )
    acc = np.zeros(2)

    privatize_all(sdfg)
    sdfg(acc=acc, x=np.ones(10), y=np.full(10, 2.0))

    assert acc[0] == 30.0


def test_a_map_nest_reducing_into_one_slot_accumulates_into_the_scalar():
    sdfg = dace.SDFG("nest_reduction")
    sdfg.add_array("acc", [2], dace.float64)
    sdfg.add_array("x", [4, 5], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:4"})
    inner_entry, inner_exit = state.add_map("inner", {"k": "0:5"})
    tasklet = state.add_tasklet("t", {"v"}, {"o"}, "o = v")
    state.add_memlet_path(
        state.add_read("x"), outer_entry, inner_entry, tasklet, dst_conn="v", memlet=dace.Memlet("x[i, k]")
    )
    state.add_memlet_path(
        tasklet,
        inner_exit,
        outer_exit,
        state.add_write("acc"),
        src_conn="o",
        memlet=dace.Memlet("acc[0]", wcr="lambda a, b: a + b"),
    )
    x = np.arange(20, dtype=np.float64).reshape(4, 5)
    acc = np.full(2, 1.0)

    assert privatize_all(sdfg) == 1
    sdfg.validate()
    sdfg(acc=acc, x=x)

    assert acc[0] == 1.0 + x.sum()


def test_a_write_after_the_map_is_no_seed():
    """``s[0] += x[i]`` then ``s[0] = s[0] * 2`` in one state: the later write is not the accumulator's seed, and the
    doubling reads the writeback."""
    sdfg = dace.SDFG("privatize_write_after_map")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    state = sdfg.add_state()
    summed, doubled = state.add_access("s"), state.add_access("s")
    _, _, map_exit = state.add_mapped_tasklet(
        "reduce",
        dict(i="0:N"),
        {"a": dace.Memlet("x[i]")},
        "o = a",
        {"o": dace.Memlet("s[0]", wcr="lambda a, b: a + b")},
        external_edges=True,
        output_nodes={"s": summed},
    )
    tasklet = state.add_tasklet("double", {"a": None}, {"o": None}, "o = a * 2")
    state.add_edge(summed, None, tasklet, "a", dace.Memlet("s[0]"))
    state.add_edge(tasklet, "o", doubled, None, dace.Memlet("s[0]"))
    assert privatize_reduction_accumulator(state, map_exit, state.in_edges(map_exit)[0])
    sdfg.validate()
    s = np.array([1.0])
    sdfg(x=np.arange(4.0), s=s, N=4)
    assert s[0] == 14.0


def test_a_write_after_the_map_through_its_own_node_follows_the_writeback():
    """``s[0] += x[i]`` beside ``t[i] = x[i]``, then ``s[0] = 100 * t[1]`` through another node of ``s``, which
    follows the map through ``t`` alone. The in-state writeback of the scalar is ordered before that write, which
    wins as it did: ``s[0] = 200``, not the sum ``36`` copied back last."""
    sdfg = dace.SDFG("privatize_later_write_through_own_node")
    sdfg.add_array("x", [8], dace.float64)
    sdfg.add_array("s", [2], dace.float64)
    sdfg.add_transient("t", [8], dace.float64)
    state = sdfg.add_state()
    summed, copied = state.add_access("s"), state.add_access("t")
    _, _, map_exit = state.add_mapped_tasklet(
        "reduce_and_copy",
        dict(i="0:8"),
        {"a": dace.Memlet("x[i]")},
        "o = a\nc = a",
        {"o": dace.Memlet("s[0]", wcr="lambda a, b: a + b"), "c": dace.Memlet("t[i]")},
        external_edges=True,
        output_nodes={"s": summed, "t": copied},
    )
    late, overwritten = state.add_tasklet("late", {"v"}, {"o"}, "o = 100 * v"), state.add_access("s")
    state.add_edge(copied, None, late, "v", dace.Memlet("t[1]"))
    state.add_edge(late, "o", overwritten, None, dace.Memlet("s[0]"))
    wcr_edge = next(e for e in state.in_edges(map_exit) if e.data.wcr is not None)
    assert privatize_reduction_accumulator(state, map_exit, wcr_edge)
    sdfg.validate()
    assert late in set(state.bfs_nodes(summed)), "the later write must follow the writeback into s"
    s = np.zeros(2)
    sdfg(x=np.arange(1.0, 9.0), s=s)
    assert s[0] == 200.0


def test_a_reduction_map_inside_another_map_is_left_alone():
    """CloudSC's species sum: an inner map reduces into ``acc[i]``, a slot the OUTER map's parameter picks. A seed
    state before and a writeback state after would sit outside the outer map, where ``i`` names nothing, so the
    helper refuses and the graph stays valid (it had broken the outer map's scope, ``Memlet creates an invalid
    path``)."""
    sdfg = dace.SDFG("nested_slot_reduction")
    sdfg.add_array("acc", [4], dace.float64)
    sdfg.add_array("x", [4, 5], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:4"})
    inner_entry, inner_exit = state.add_map("inner", {"k": "0:5"})
    tasklet = state.add_tasklet("t", {"v"}, {"o"}, "o = v")
    state.add_memlet_path(
        state.add_read("x"), outer_entry, inner_entry, tasklet, dst_conn="v", memlet=dace.Memlet("x[i, k]")
    )
    slot = state.add_access("acc")
    state.add_memlet_path(
        tasklet, inner_exit, slot, src_conn="o", memlet=dace.Memlet("acc[i]", wcr="lambda a, b: a + b")
    )
    state.add_memlet_path(slot, outer_exit, state.add_write("acc"), memlet=dace.Memlet("acc[i]"))
    sdfg.validate()

    wcr_edge = next(e for e in state.in_edges(inner_exit) if e.data.wcr is not None)
    assert not privatize_reduction_accumulator(state, inner_exit, wcr_edge)
    sdfg.validate()
    x = np.arange(20, dtype=np.float64).reshape(4, 5)
    acc = np.ones(4)
    sdfg(acc=acc, x=x)
    assert np.allclose(acc, 1.0 + x.sum(axis=1))


def test_a_nested_reduction_seeded_in_its_state_is_left_alone():
    """The same species sum after a memset of ``acc`` in the state: the in-state seed sits in the top scope, and an
    edge from it to the inner map's entry would bypass the outer map's entry. CloudSC broke this way after map
    fusion put the memset and the column map in one state."""
    sdfg = dace.SDFG("nested_slot_reduction_seeded")
    sdfg.add_array("acc", [4], dace.float64)
    sdfg.add_array("x", [4, 5], dace.float64)
    state = sdfg.add_state()
    init = state.add_access("acc")
    state.add_mapped_tasklet(
        "zero",
        {"j": "0:4"},
        {},
        "o = 0.0",
        {"o": dace.Memlet("acc[j]")},
        output_nodes={"acc": init},
        external_edges=True,
    )
    outer_entry, outer_exit = state.add_map("outer", {"i": "0:4"})
    inner_entry, inner_exit = state.add_map("inner", {"k": "0:5"})
    tasklet = state.add_tasklet("t", {"v"}, {"o"}, "o = v")
    state.add_memlet_path(
        state.add_read("x"), outer_entry, inner_entry, tasklet, dst_conn="v", memlet=dace.Memlet("x[i, k]")
    )
    state.add_nedge(init, outer_entry, dace.Memlet())
    slot = state.add_access("acc")
    state.add_memlet_path(
        tasklet, inner_exit, slot, src_conn="o", memlet=dace.Memlet("acc[i]", wcr="lambda a, b: a + b")
    )
    state.add_memlet_path(slot, outer_exit, state.add_write("acc"), memlet=dace.Memlet("acc[i]"))
    sdfg.validate()

    wcr_edge = next(e for e in state.in_edges(inner_exit) if e.data.wcr is not None)
    assert not privatize_reduction_accumulator(state, inner_exit, wcr_edge)
    sdfg.validate()
    x = np.arange(20, dtype=np.float64).reshape(4, 5)
    acc = np.full(4, 7.0)
    sdfg(acc=acc, x=x)
    assert np.allclose(acc, x.sum(axis=1))


def test_a_sequential_reduction_folds_back_into_its_seed_container():
    """``s[0] = 5; for i, j in sequential maps: s[0] += a[i, j]``: no OpenMP clause takes the private scalar of a
    sequential map that does not vectorize (its body is a loop), so the fold accumulates into ``s`` again, without the
    seed and writeback copies."""
    sdfg = dace.SDFG("sequential_seed_reduce")
    sdfg.add_array("a", [8, 4], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    state = sdfg.add_state()
    s_init = state.add_access("s")
    state.add_edge(state.add_tasklet("seed", {}, {"__o"}, "__o = 5.0"), "__o", s_init, None, dace.Memlet("s[0]"))
    rows, rows_exit = state.add_map("rows", {"i": "0:8"}, schedule=dace.ScheduleType.Sequential)
    cols, cols_exit = state.add_map("cols", {"j": "0:4"}, schedule=dace.ScheduleType.Sequential)
    tasklet = state.add_tasklet("acc", {"__a"}, {"__o"}, "__o = __a")
    state.add_memlet_path(state.add_read("a"), rows, cols, tasklet, dst_conn="__a", memlet=dace.Memlet("a[i, j]"))
    state.add_memlet_path(
        tasklet,
        cols_exit,
        rows_exit,
        state.add_write("s"),
        src_conn="__o",
        memlet=dace.Memlet("s[0]", wcr="lambda x, y: x + y"),
    )
    state.add_nedge(s_init, rows, dace.Memlet())
    assert privatize_all(sdfg) == 1

    assert FoldSequentialPrivateAccumulators().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert not any(desc.transient for desc in sdfg.arrays.values())
    s = np.ones(1)
    sdfg(a=np.arange(32.0).reshape(8, 4), s=s)
    assert s[0] == 501.0


if __name__ == "__main__":
    test_array_slot_dot_product_privatized()
    test_two_reductions_get_unique_scalar_names()
    test_two_reductions_same_array_get_unique_names()
    test_idempotent_no_double_privatize()
    test_targeted_helper_rewrites_single_wcr_edge()
    test_targeted_helper_refuses_non_wcr_edge()
    test_two_maps_reducing_into_one_slot_in_one_state_keep_both_sums()
    test_a_map_nest_reducing_into_one_slot_accumulates_into_the_scalar()
    test_a_write_after_the_map_is_no_seed()
    test_a_write_after_the_map_through_its_own_node_follows_the_writeback()
    test_a_reduction_map_inside_another_map_is_left_alone()
    test_a_nested_reduction_seeded_in_its_state_is_left_alone()
    test_a_sequential_reduction_folds_back_into_its_seed_container()
