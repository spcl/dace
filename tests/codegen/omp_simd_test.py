# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``MarkSIMDMaps`` and the OpenMP ``simd`` clause it drives."""

import re

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.sdfg import infer_types, nodes, propagation
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.mark_simd_maps import MarkSIMDMaps

PRAGMA_RE = re.compile(r"#pragma omp[^\n]*")


def omp_pragmas(sdfg: dace.SDFG) -> list[str]:
    return PRAGMA_RE.findall(sdfg.generate_code()[0].clean_code)


def entries(sdfg: dace.SDFG):
    return [(state, n) for state in sdfg.states() for n in state.nodes() if isinstance(n, nodes.MapEntry)]


def mark(sdfg: dace.SDFG):
    """Runs the pass the way code generation does: after schedules are resolved."""
    infer_types.set_default_schedule_and_storage_types(sdfg, None)
    return MarkSIMDMaps().apply_pass(sdfg, {})


def test_leaf_map_is_marked_and_vectorized():
    """A one-dimensional leaf map takes the clause on its own ``parallel for``."""

    @dace.program
    def axpy(a: dace.float64[256], b: dace.float64[256]):
        for i in dace.map[0:256]:
            b[i] = a[i] * 2.0 + 1.0

    sdfg = axpy.to_sdfg(simplify=True)
    assert mark(sdfg)
    assert all(n.map.omp_simd for state, n in entries(sdfg))
    assert "#pragma omp parallel for simd" in sdfg.generate_code()[0].clean_code

    a = np.random.rand(256)
    b = np.zeros(256)
    sdfg(a=a, b=b)
    assert np.allclose(b, a * 2.0 + 1.0)


def test_sequential_leaf_gets_simd():
    """A one-dimensional Sequential leaf map takes a bare ``#pragma omp simd`` without ``parallel``."""
    sdfg = dace.SDFG("seq_leaf_simd")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "m",
        {"i": "0:10"},
        {"a": dace.Memlet("A[i]")},
        "o = a + 1.0",
        {"o": dace.Memlet("B[i]")},
        schedule=dtypes.ScheduleType.Sequential,
        external_edges=True,
    )
    pragmas = omp_pragmas(sdfg)
    assert any(p == "#pragma omp simd" for p in pragmas), pragmas
    assert not any("parallel" in p for p in pragmas), pragmas


def test_a_collapse_hint_is_honoured_instead_of_vectorized():
    """``collapse(k)`` and ``simd`` on the inner loop are contradictory; ``MarkSIMDMaps`` honours the hint."""
    sdfg = dace.SDFG("mc_2d_collapse")
    sdfg.add_array("A", [4, 4], dace.float64)
    sdfg.add_array("B", [4, 4], dace.float64)
    state = sdfg.add_state()
    _, me, _ = state.add_mapped_tasklet(
        "m",
        {"i": "0:4", "j": "0:4"},
        {"a": dace.Memlet("A[i, j]")},
        "o = a + 1.0",
        {"o": dace.Memlet("B[i, j]")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    me.map.schedule = me.map.schedule.replace(collapse=2)
    pragmas = omp_pragmas(sdfg)
    outer = [p for p in pragmas if "parallel" in p]
    assert len(outer) == 1 and "collapse(2)" in outer[0], pragmas
    assert not any("simd" in p for p in pragmas), pragmas


def test_multidimensional_map_vectorizes_its_innermost_dimension():
    """The clause vectorizes the loop it precedes, so the innermost dimension gets a map of its
    own (``MapExpansion``) and only that one is marked."""

    @dace.program
    def scale(a: dace.float64[64, 64], b: dace.float64[64, 64]):
        for i, j in dace.map[0:64, 0:64]:
            b[i, j] = a[i, j] * 2.0

    sdfg = scale.to_sdfg(simplify=True)
    assert len(entries(sdfg)) == 1
    assert mark(sdfg)

    all_entries = entries(sdfg)
    assert len(all_entries) == 2, "the innermost dimension must become a map of its own"
    marked = [n for state, n in all_entries if n.map.omp_simd]
    assert len(marked) == 1 and marked[0].map.params == ["j"]

    code = sdfg.generate_code()[0].clean_code
    assert "#pragma omp parallel for" in code
    assert "#pragma omp simd" in code

    a = np.random.rand(64, 64)
    b = np.zeros((64, 64))
    sdfg(a=a, b=b)
    assert np.allclose(b, a * 2.0)


@pytest.mark.parametrize("extents", [(8, 12), (4, 6, 10)])
def test_the_marked_multidimensional_map_expands_in_order(extents):
    """The clause needs the innermost dimension in a loop of its own, so the pass runs
    ``MapExpansion`` on the maps it marks. What that leaves behind is asserted here: one
    single-dimension scope per dimension, in the original order and with the original ranges,
    nested and re-joined in mirror order, each scope handing the next its slice, and only the
    innermost one carrying the clause."""
    params = ["i", "j", "k"][: len(extents)]
    point = ", ".join(params)
    sdfg = dace.SDFG(f"expand_{len(extents)}d")
    sdfg.add_array("a", extents, dace.float64)
    sdfg.add_array("b", extents, dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_mapped_tasklet(
        "nd",
        {p: f"0:{ext}" for p, ext in zip(params, extents)},
        {"inp": dace.Memlet(f"a[{point}]")},
        "o = inp * 2.0",
        {"o": dace.Memlet(f"b[{point}]")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    sdfg.validate()
    original = next(n for state, n in entries(sdfg))
    assert original.map.params == params
    original_ranges = list(original.map.range.ranges)

    assert mark(sdfg)
    sdfg.validate()

    # One scope per dimension, and they form a single nest rather than siblings.
    scope = state.scope_dict()
    map_entries = [n for state, n in entries(sdfg)]
    assert len(map_entries) == len(extents)
    chain = [next(n for n in map_entries if scope[n] is None)]
    while True:
        inner = [n for n in map_entries if scope[n] is chain[-1]]
        if not inner:
            break
        assert len(inner) == 1
        chain.append(inner[0])
    assert len(chain) == len(extents)

    # Outermost first, one parameter each, ranges untouched -- a permuted nest computes garbage.
    assert [e.map.params for e in chain] == [[p] for p in params]
    assert [e.map.range.ranges[0] for e in chain] == original_ranges

    # Only the innermost loop is vectorized, and only it was made Sequential to be one.
    assert chain[0].map.schedule == dtypes.ScheduleType.CPU_Multicore
    assert all(e.map.schedule == dtypes.ScheduleType.Sequential for e in chain[1:])
    assert chain[-1].map.omp_simd
    assert not any(e.map.omp_simd for e in chain[:-1])

    # The exits mirror the entries: one per entry, re-joining innermost first.
    exits = [state.exit_node(e) for e in chain]
    assert len({id(x) for x in exits}) == len(chain)
    assert [state.entry_node(x) for x in exits] == chain
    assert all(state.edges_between(exits[i], exits[i - 1]) for i in range(len(chain) - 1, 0, -1))

    # Each entry hands the next its slice, and the tasklet still sees a single point.
    for i in range(len(chain) - 1):
        edge = next(e for e in state.edges_between(chain[i], chain[i + 1]) if e.data.data == "a")
        assert str(edge.data.subset) == ", ".join(params[: i + 1] + [f"0:{ext}" for ext in extents[i + 1 :]])
    tasklet = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet))
    assert str(state.in_edges(tasklet)[0].data.subset) == point
    assert str(state.out_edges(tasklet)[0].data.subset) == point
    written = next(e for e in state.out_edges(exits[0]) if e.data.data == "b")
    assert str(written.data.subset) == ", ".join(f"0:{ext}" for ext in extents)

    # One vectorized loop in the nest, not one per level.
    assert sdfg.generate_code()[0].clean_code.count("#pragma omp simd") == 1

    a = np.random.rand(*extents)
    b = np.zeros(extents)
    sdfg(a=a, b=b)
    assert np.allclose(b, a * 2.0)


def test_outer_map_of_a_nest_is_not_marked():
    """A map whose body holds another map is not the loop the clause belongs on."""

    @dace.program
    def nested(a: dace.float64[32, 32], b: dace.float64[32, 32]):
        for i in dace.map[0:32]:
            for j in dace.map[0:32]:
                b[i, j] = a[i, j] + 1.0

    sdfg = nested.to_sdfg(simplify=True)
    mark(sdfg)
    marked = [n for state, n in entries(sdfg) if n.map.omp_simd]
    assert len(marked) == 1 and marked[0].map.params == ["j"]


def test_outer_sequential_wrapping_inner_map_gets_no_simd():
    """An outer Sequential map wrapping an inner Sequential map emits ``#pragma omp simd`` only on the inner leaf."""
    sdfg = dace.SDFG("seq_outer_inner")
    sdfg.add_array("A", [4, 4], dace.float64)
    sdfg.add_array("B", [4, 4], dace.float64)
    state = sdfg.add_state()
    ome, omx = state.add_map("outer", dict(i="0:4"), schedule=dtypes.ScheduleType.Sequential)
    ime, imx = state.add_map("inner", dict(j="0:4"), schedule=dtypes.ScheduleType.Sequential)
    t = state.add_tasklet("t", {"a"}, {"o"}, "o = a + 1.0")
    state.add_memlet_path(state.add_access("A"), ome, ime, t, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(t, imx, omx, state.add_access("B"), src_conn="o", memlet=dace.Memlet("B[i, j]"))
    assert omp_pragmas(sdfg).count("#pragma omp simd") == 1


def test_a_small_literal_inner_map_into_a_local_vectorizes_the_enclosing_loop():
    """A three-coordinate inner map into a per-outer-iteration transient lets the outer loop take ``#pragma omp simd``."""
    sdfg = dace.SDFG("straight_line_inner")
    sdfg.add_array("A", [10, 3], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    sdfg.add_transient("d", [3], dace.float64)
    state = sdfg.add_state()
    ome, omx = state.add_map("atoms", dict(i="0:10"), schedule=dtypes.ScheduleType.Sequential)
    ime, imx = state.add_map("coords", dict(k="0:3"), schedule=dtypes.ScheduleType.Sequential)
    square = state.add_tasklet("square", {"a"}, {"o"}, "o = a * a")
    total = state.add_tasklet("total", {"v"}, {"o"}, "o = v[0] + v[1] + v[2]")
    d = state.add_access("d")
    state.add_memlet_path(state.add_access("A"), ome, ime, square, dst_conn="a", memlet=dace.Memlet("A[i, k]"))
    state.add_memlet_path(square, imx, d, src_conn="o", memlet=dace.Memlet("d[k]"))
    state.add_edge(d, None, total, "v", dace.Memlet("d[0:3]"))
    state.add_memlet_path(total, omx, state.add_access("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    code = sdfg.generate_code()[0].clean_code
    pragmas = PRAGMA_RE.findall(code)
    assert pragmas.count("#pragma omp simd") == 1, pragmas
    after = code.split("#pragma omp simd", 1)[1].lstrip().splitlines()[0]
    assert "i" in after and "k" not in after, after


# Reproducer: WarpX field gather's shape-factor taps (``0:depos_order + 1``, depos_order SMALL) took a forced
# ``simd reduction`` of masked gathers per particle, 1.25x slower than the compiler's own unrolled loop; a size of
# the default scale keeps the clause
@pytest.mark.parametrize("order_is_small", [True, False])
def test_a_small_symbolic_inner_map_withholds_the_clause(order_is_small):
    order = dace.symbol("order", dace.int64)

    @dace.program
    def taps(a: dace.float64[64, 8], b: dace.float64[64]):
        for i in dace.map[0:64]:
            for j in dace.map[0 : order + 1]:
                b[i] += a[i, j]

    sdfg = taps.to_sdfg(simplify=True)
    if order_is_small:
        sdfg.add_premise("order", dace.PremiseKind.SMALL)
    mark(sdfg)
    inner = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and n.map.params == ["j"]]
    assert inner and all(n.map.omp_simd is not order_is_small for n in inner)


@pytest.mark.parametrize("schedule", [dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.Sequential])
def test_minmax_reduction_withholds_the_clause(schedule):
    """``min``/``max`` combine with a NaN-preserving compare vectorizers do not reliably fold."""
    sdfg = dace.SDFG(f"minmax_wcr_map_{schedule.name}")
    sdfg.add_array("a", (128,), dace.float64)
    sdfg.add_array("out", (1,), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_mapped_tasklet(
        "reduce_max",
        {"i": "0:128"},
        {"inp": dace.Memlet("a[i]")},
        "o = inp",
        {"o": dace.Memlet("out[0]", wcr="lambda x, y: max(x, y)")},
        schedule=schedule,
        external_edges=True,
    )
    sdfg.validate()

    mark(sdfg)
    assert not any(n.map.omp_simd for state, n in entries(sdfg))
    assert " simd" not in sdfg.generate_code()[0].clean_code


def test_an_integer_maximum_vectorizes_as_a_reduction_and_matches_numpy():
    """An integer maximum is order-independent, so its Sequential loop takes ``simd reduction(max:register)``."""

    def build(name):
        sdfg = dace.SDFG(name)
        sdfg.add_array("A", [101], dace.int32)
        sdfg.add_array("best", [1], dace.int32)
        sdfg.add_state().add_mapped_tasklet(
            "m",
            {"i": "0:101"},
            {"a": dace.Memlet("A[i]")},
            "o = a + 1",
            {"o": dace.Memlet("best[0]", wcr="lambda u, v: max(u, v)")},
            schedule=dtypes.ScheduleType.Sequential,
            external_edges=True,
        )
        return sdfg

    assert omp_pragmas(build("seq_int_max")) == ["#pragma omp simd reduction(max:__acc_0_0_best)"]
    A = np.random.default_rng(4).integers(-1000, 1000, 101).astype(np.int32)
    best = np.array([-5000], dtype=np.int32)
    build("seq_int_max_run")(A=A, best=best)
    assert best[0] == A.max() + 1


# Reproducer: A sequential loop that accumulates into a fixed element vectorizes as a reduction (d4dbcf0bed)
def test_a_row_reduction_vectorizes_its_inner_loop_and_matches_numpy():
    """A 2D Sequential row reduction ``out[i] += A[i, j] * x[j]`` splits out its inner loop as a simd reduction."""

    def build(name):
        sdfg = dace.SDFG(name)
        sdfg.add_array("A", [6, 37], dace.float64)
        sdfg.add_array("x", [37], dace.float64)
        sdfg.add_array("out", [6], dace.float64)
        sdfg.add_state().add_mapped_tasklet(
            "rows",
            {"i": "0:6", "j": "0:37"},
            {"a": dace.Memlet("A[i, j]"), "b": dace.Memlet("x[j]")},
            "o = a * b",
            {"o": dace.Memlet("out[i]", wcr="lambda u, v: u + v")},
            schedule=dtypes.ScheduleType.Sequential,
            external_edges=True,
        )
        return sdfg

    pragmas = omp_pragmas(build("seq_row_sums"))
    assert any(p.startswith("#pragma omp simd reduction(+:__acc_") for p in pragmas), pragmas
    rng = np.random.default_rng(3)
    A, x, out = rng.random((6, 37)), rng.random(37), rng.random(6)
    ref = out + A @ x
    build("seq_row_sums_run")(A=A, x=x, out=out)
    assert np.allclose(out, ref, rtol=1e-13, atol=0)


def test_custom_reduction_withholds_the_clause():
    """A custom combine -- ``ArgMaxLift``'s NaN-propagating max -- is a compare/branch the vectorizer does not fold
    either. Over a ``(i, j)`` map reducing ``j`` into ``out[i]`` it would be worse than unfolded: the innermost
    dimension the clause goes on runs as its own Sequential loop, whose combine is a plain read-modify-write of
    ``out[i]`` in every lane."""
    sdfg = dace.SDFG("custom_wcr_map")
    sdfg.add_array("a", (16, 64), dace.float64)
    sdfg.add_array("out", (16,), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_mapped_tasklet(
        "reduce_nanmax",
        {"i": "0:16", "j": "0:64"},
        {"inp": dace.Memlet("a[i, j]")},
        "o = inp",
        {"o": dace.Memlet("out[i]", wcr="lambda x, y: y if (y != y or y > x) else x")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    sdfg.validate()

    mark(sdfg)
    assert not any(n.map.omp_simd for state, n in entries(sdfg))
    assert " simd" not in sdfg.generate_code()[0].clean_code


@pytest.mark.parametrize("target", ("hist[i // 2]", "hist[i]", "hist[0]"))
def test_sequential_wcr_takes_the_clause_only_as_a_reduction_or_per_lane(target):
    """A Sequential map lowers WCR to a non-atomic read-modify-write in the loop body. A scatter that can alias across
    lanes gets no clause; one element per lane needs no reduction; an accumulation into a fixed element is held in a
    register and is the loop's ``reduction``."""
    sdfg = dace.SDFG("seq_wcr_" + "".join(c for c in target if c.isalnum()))
    sdfg.add_array("a", (64,), dace.float64)
    sdfg.add_array("hist", (64,), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_mapped_tasklet(
        "accumulate",
        {"i": "0:64"},
        {"inp": dace.Memlet("a[i]")},
        "o = inp",
        {"o": dace.Memlet(target, wcr="lambda x, y: x + y")},
        schedule=dtypes.ScheduleType.Sequential,
        external_edges=True,
    )
    sdfg.validate()

    mark(sdfg)
    code = sdfg.generate_code()[0].clean_code
    if target == "hist[i // 2]":
        assert not any(n.map.omp_simd for state, n in entries(sdfg))
        assert " simd" not in code
    elif target == "hist[i]":
        assert "#pragma omp simd\n" in code
        a, hist = np.random.default_rng(0).random(64), np.ones(64)
        sdfg(a=a, hist=hist)
        assert np.allclose(hist, 1.0 + a)
    else:
        assert "#pragma omp simd reduction(+:__acc_0_0_hist)" in code


@pytest.mark.parametrize("second", ("y[i]", "y[i + 1]"))
def test_two_folds_in_one_map_take_the_clause_only_into_the_same_element(second):
    """Two updates of one element stay in one lane; the second of ``y[i]`` and ``y[i + 1]`` is another lane's first."""
    sdfg = dace.SDFG("seq_two_folds_" + ("same" if second == "y[i]" else "next"))
    sdfg.add_array("a", (64,), dace.float64)
    sdfg.add_array("y", (65,), dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("lanes", {"i": "0:64"}, schedule=dtypes.ScheduleType.Sequential)
    read, write = state.add_read("a"), state.add_write("y")
    for label, target in (("first", "y[i]"), ("second", second)):
        tasklet = state.add_tasklet(label, {"x"}, {"o"}, "o = x")
        state.add_memlet_path(read, entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[i]"))
        memlet = dace.Memlet(target, wcr="lambda p, q: p + q")
        state.add_memlet_path(tasklet, exit_node, write, src_conn="o", memlet=memlet)
    mark(sdfg)
    assert [n.map.omp_simd for unused, n in entries(sdfg)] == [second == "y[i]"]
    a, y = np.random.default_rng(1).random(64), np.zeros(65)
    sdfg(a=a, y=y)
    expected = np.append(a, 0.0) + (np.append(a, 0.0) if second == "y[i]" else np.append(0.0, a))
    assert np.allclose(y, expected)


def test_multicore_reduction_keeps_the_clause_and_the_value():
    """CPU_Multicore lowers a conflicted WCR through ``reduce_atomic``, which composes with the
    clause, so the sum still lands."""
    sdfg = dace.SDFG("multicore_wcr_map")
    sdfg.add_array("a", (1024,), dace.float64)
    sdfg.add_array("out", (1,), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_mapped_tasklet(
        "reduce_sum",
        {"i": "0:1024"},
        {"inp": dace.Memlet("a[i]")},
        "o = inp",
        {"o": dace.Memlet("out[0]", wcr="lambda x, y: x + y")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    sdfg.validate()

    mark(sdfg)
    assert all(n.map.omp_simd for state, n in entries(sdfg))
    assert "#pragma omp parallel for simd" in sdfg.generate_code()[0].clean_code

    a = np.random.rand(1024)
    out = np.zeros(1)
    sdfg(a=a, out=out)
    assert np.allclose(out[0], a.sum())


def map_with_nested_wcr_sdfg(name: str, schedule, wcr: str):
    """A map whose body is a NestedSDFG holding an indirect WCR write ``hist[idx[i]] (op)= w[i]``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("idx", [10], dace.int64)
    sdfg.add_array("w", [10], dace.float64)
    sdfg.add_array("hist", [10], dace.float64)
    state = sdfg.add_state()

    body = dace.SDFG("body_" + name)
    body.add_scalar("b_in", dace.int64)
    body.add_scalar("w_in", dace.float64)
    body.add_array("oc", [10], dace.float64)
    body.add_symbol("bsym", dace.int64)
    body.add_scalar("b_scal", dace.int64, transient=True)
    read = body.add_state("read", is_start_block=True)
    rd = read.add_tasklet("rd", {"__b"}, {"__o"}, "__o = __b")
    read.add_edge(read.add_read("b_in"), None, rd, "__b", dace.Memlet("b_in[0]"))
    read.add_edge(rd, "__o", read.add_access("b_scal"), None, dace.Memlet("b_scal[0]"))
    accum = body.add_state("accum")
    body.add_edge(read, accum, dace.InterstateEdge(assignments={"bsym": "b_scal"}))
    ac = accum.add_tasklet("acc", {"__w"}, {"__o"}, "__o = __w")
    accum.add_edge(accum.add_read("w_in"), None, ac, "__w", dace.Memlet("w_in[0]"))
    accum.add_edge(ac, "__o", accum.add_write("oc"), None, dace.Memlet(data="oc", subset="bsym", wcr=wcr))

    me, mx = state.add_map("m", dict(i="0:10"), schedule=schedule)
    nsdfg = state.add_nested_sdfg(body, {"b_in": None, "w_in": None}, {"oc": None})
    state.add_memlet_path(state.add_read("idx"), me, nsdfg, dst_conn="b_in", memlet=dace.Memlet("idx[i]"))
    state.add_memlet_path(state.add_read("w"), me, nsdfg, dst_conn="w_in", memlet=dace.Memlet("w[i]"))
    mx.add_in_connector("IN_hist")
    mx.add_out_connector("OUT_hist")
    state.add_edge(nsdfg, "oc", mx, "IN_hist", dace.Memlet("hist[0:10]"))
    state.add_edge(mx, "OUT_hist", state.add_write("hist"), None, dace.Memlet("hist[0:10]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize(
    "schedule,wcr",
    [
        (dtypes.ScheduleType.Sequential, "lambda a, b: a + b"),
        (dtypes.ScheduleType.CPU_Multicore, "lambda a, b: max(a, b)"),
    ],
    ids=["seq_sum", "mc_max"],
)
# Reproducer: Fix the six extended CI reds: three independent bugs (e1ee0d5d52)
def test_wcr_inside_nested_body_gets_no_simd(schedule, wcr):
    """A WCR hazard buried inside an outlined NestedSDFG body must withhold ``simd`` just like an exit-edge one."""
    sdfg = map_with_nested_wcr_sdfg(f"nested_wcr_{schedule.name}", schedule, wcr)
    pragmas = omp_pragmas(sdfg)
    assert not any("simd" in p for p in pragmas), pragmas
    if schedule == dtypes.ScheduleType.CPU_Multicore:
        assert any(p == "#pragma omp parallel for" for p in pragmas), pragmas


# Reproducer: MarkSIMDMaps: refuse a body carrying its own OpenMP construct, and fix what it uncovered (b085446172)
def test_unexpanded_library_node_withholds_the_clause():
    """A library node in the body expands to a Map after this pass has run, and an
    ``omp parallel for`` lexically inside a simd region is not valid OpenMP."""
    sdfg = dace.SDFG("library_node_body")
    sdfg.add_array("a", (8, 16), dace.float64)
    sdfg.add_array("out", (8,), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    entry, exit_node = state.add_map("outer", {"i": "0:8"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    red = state.add_reduce("lambda x, y: x + y", None, 0)
    state.add_memlet_path(state.add_read("a"), entry, red, memlet=dace.Memlet("a[i, 0:16]"), dst_conn="_in")
    state.add_memlet_path(red, exit_node, state.add_write("out"), memlet=dace.Memlet("out[i]"), src_conn="_out")
    sdfg.validate()

    mark(sdfg)
    assert not any(n.map.omp_simd for state, n in entries(sdfg))

    a = np.random.rand(8, 16)
    out = np.zeros(8)
    sdfg(a=a, out=out)
    assert np.allclose(out, a.sum(axis=1))


# Reproducer: MarkSIMDMaps: refuse a body carrying its own OpenMP construct, and fix what it uncovered (b085446172)
def test_tasklet_carrying_a_directive_withholds_the_clause():
    """The OpenMP Reduce expansion writes ``#pragma omp parallel for`` into the tasklet body, and
    that construct is illegal inside a simd region."""
    sdfg = dace.SDFG("directive_in_tasklet")
    sdfg.add_array("a", (8,), dace.float64)
    sdfg.add_array("b", (8,), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_mapped_tasklet(
        "carries_a_pragma",
        {"i": "0:8"},
        {"inp": dace.Memlet("a[i]")},
        "#pragma omp parallel for\nfor (int k = 0; k < 1; ++k) o = inp;",
        {"o": dace.Memlet("b[i]")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        language=dace.Language.CPP,
        external_edges=True,
    )
    sdfg.validate()

    mark(sdfg)
    assert not any(n.map.omp_simd for state, n in entries(sdfg))
    assert " simd" not in sdfg.generate_code()[0].clean_code


def double_tasklet(state) -> None:
    """``b_out[0] = a_in[0] * 2`` as plain dataflow."""
    t = state.add_tasklet("nt", {"a": None}, {"b": None}, "b = a * 2.0")
    state.add_edge(state.add_read("a_in"), None, t, "a", dace.Memlet("a_in[0]"))
    state.add_edge(t, "b", state.add_write("b_out"), None, dace.Memlet("b_out[0]"))


def inner_sdfg(payload: str) -> dace.SDFG:
    nsdfg = dace.SDFG(f"inner_{payload}")
    nsdfg.add_array("a_in", [1], dace.float64)
    nsdfg.add_array("b_out", [1], dace.float64)
    if payload == "loopregion":
        loop = LoopRegion("nloop", "k < 1", "k", "k = 0", "k = k + 1")
        nsdfg.add_node(loop, is_start_block=True)
        double_tasklet(loop.add_state(is_start_block=True))
    elif payload == "backedge":
        s0 = nsdfg.add_state(is_start_block=True)
        s1 = nsdfg.add_state()
        double_tasklet(s1)
        # The cycle is the point; the conditions keep it from ever being taken.
        nsdfg.add_edge(s0, s1, dace.InterstateEdge(condition="1 > 0"))
        nsdfg.add_edge(s1, s0, dace.InterstateEdge(condition="0 > 1"))
    elif payload == "map":
        nsdfg.add_state().add_mapped_tasklet(
            "innermap",
            dict(k="0:1"),
            dict(a=dace.Memlet("a_in[0]")),
            "b = a * 2.0",
            dict(b=dace.Memlet("b_out[0]")),
            external_edges=True,
        )
    elif payload == "nested":
        nstate = nsdfg.add_state()
        deeper = nstate.add_nested_sdfg(inner_sdfg("straight"), {"a_in": None}, {"b_out": None})
        nstate.add_edge(nstate.add_read("a_in"), None, deeper, "a_in", dace.Memlet("a_in[0]"))
        nstate.add_edge(deeper, "b_out", nstate.add_write("b_out"), None, dace.Memlet("b_out[0]"))
    else:
        double_tasklet(nsdfg.add_state())
    return nsdfg


def outlined_body_sdfg(payload: str) -> dace.SDFG:
    sdfg = dace.SDFG(f"simd_outlined_{payload}")
    sdfg.add_array("A", [10], dace.float64)
    sdfg.add_array("B", [10], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outermap", dict(i="0:10"), schedule=dtypes.ScheduleType.CPU_Multicore)
    body = state.add_nested_sdfg(inner_sdfg(payload), {"a_in": None}, {"b_out": None})
    state.add_memlet_path(state.add_read("A"), entry, body, dst_conn="a_in", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(body, exit_node, state.add_write("B"), src_conn="b_out", memlet=dace.Memlet("B[i]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize(
    "payload,leaf", [("straight", True), ("nested", True), ("loopregion", False), ("backedge", False), ("map", False)]
)
def test_outlined_body_is_opened_not_refused(payload, leaf):
    """An outlined body (what the Fortran frontend emits for every map) is opened rather than
    refused on sight; a loop -- ``LoopRegion`` or back edge -- or a map inside withholds the
    clause."""
    sdfg = outlined_body_sdfg(payload)
    mark(sdfg)
    outer = next(n for state, n in entries(sdfg) if n.map.params == ["i"])
    assert outer.map.omp_simd is leaf


# Reproducer: MarkSIMDMaps: refuse a body carrying its own OpenMP construct, and fix what it uncovered (b085446172)
def test_the_mark_survives_a_round_trip():
    """The pass marks Sequential maps too, so the property has to serialize for them -- otherwise
    a save/load between the pass and code generation silently drops the clause."""
    sdfg = dace.SDFG("roundtrip_seq_simd")
    sdfg.add_array("a", (8,), dace.float64)
    sdfg.add_array("b", (8,), dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    state.add_mapped_tasklet(
        "m",
        {"i": "0:8"},
        {"inp": dace.Memlet("a[i]")},
        "o = inp * 2.0",
        {"o": dace.Memlet("b[i]")},
        schedule=dtypes.ScheduleType.Sequential,
        external_edges=True,
    )
    next(n for state, n in entries(sdfg)).map.omp_simd = True

    restored = dace.SDFG.from_json(sdfg.to_json())
    assert all(n.map.omp_simd for state, n in entries(restored))


def test_expansion_does_not_trigger_whole_sdfg_propagation(monkeypatch):
    """Performance regression guard. ``apply_to`` propagates memlets over the whole SDFG once per
    application unless told not to, which is quadratic in the map count and hung code generation on
    a model-sized graph for hours. MapExpansion propagates the scope it rewrote by itself, and that
    scope is all this pass disturbs."""
    sdfg = dace.SDFG("propagation_scope")
    previous = None
    for k in range(4):
        sdfg.add_array(f"a{k}", (64, 64), dace.float64)
        sdfg.add_array(f"b{k}", (64, 64), dace.float64)
        state = sdfg.add_state(f"s{k}", is_start_block=(k == 0))
        if previous is not None:
            sdfg.add_edge(previous, state, dace.InterstateEdge())
        previous = state
        state.add_mapped_tasklet(
            f"m{k}",
            {"i": "0:64", "j": "0:64"},
            {"inp": dace.Memlet(f"a{k}[i, j]")},
            "o = inp * 2.0",
            {"o": dace.Memlet(f"b{k}[i, j]")},
            external_edges=True,
        )
    sdfg.validate()

    whole_sdfg_calls = []
    monkeypatch.setattr(propagation, "propagate_memlets_sdfg", lambda *args, **kwargs: whole_sdfg_calls.append(args))
    marked = mark(sdfg)

    assert len(marked) == 4
    assert not whole_sdfg_calls, "expansion must not drag a whole-SDFG memlet propagation behind it"

    # What the expansion did touch is still propagated: the outer map hands the inner one a row.
    for state in sdfg.states():
        outer = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.params == ["i"])
        inner = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.params == ["j"])
        edge = next(e for e in state.edges_between(outer, inner) if e.data.data is not None)
        assert str(edge.data.subset) == "i, 0:64"


def test_config_switch_suppresses_the_clause():
    """The escape hatch keeps the pass out of code generation entirely."""

    @dace.program
    def axpy2(a: dace.float64[128], b: dace.float64[128]):
        for i in dace.map[0:128]:
            b[i] = a[i] + 1.0

    sdfg = axpy2.to_sdfg(simplify=True)
    with dace.config.set_temporary("compiler", "cpu", "simd_maps", value=False):
        assert " simd" not in sdfg.generate_code()[0].clean_code
    assert " simd" in sdfg.generate_code()[0].clean_code


if __name__ == "__main__":
    test_leaf_map_is_marked_and_vectorized()
    test_sequential_leaf_gets_simd()
    test_a_collapse_hint_is_honoured_instead_of_vectorized()
    test_multidimensional_map_vectorizes_its_innermost_dimension()
    for map_extents in ((8, 12), (4, 6, 10)):
        test_the_marked_multidimensional_map_expands_in_order(map_extents)
    test_outer_map_of_a_nest_is_not_marked()
    test_outer_sequential_wrapping_inner_map_gets_no_simd()
    test_a_small_literal_inner_map_into_a_local_vectorizes_the_enclosing_loop()
    for small in (True, False):
        test_a_small_symbolic_inner_map_withholds_the_clause(small)
    for sched in (dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.Sequential):
        test_minmax_reduction_withholds_the_clause(sched)
    test_an_integer_maximum_vectorizes_as_a_reduction_and_matches_numpy()
    test_a_row_reduction_vectorizes_its_inner_loop_and_matches_numpy()
    test_custom_reduction_withholds_the_clause()
    for wcr_target in ("hist[i // 2]", "hist[i]", "hist[0]"):
        test_sequential_wcr_takes_the_clause_only_as_a_reduction_or_per_lane(wcr_target)
    for second_target in ("y[i]", "y[i + 1]"):
        test_two_folds_in_one_map_take_the_clause_only_into_the_same_element(second_target)
    test_multicore_reduction_keeps_the_clause_and_the_value()
    test_wcr_inside_nested_body_gets_no_simd(dtypes.ScheduleType.Sequential, "lambda a, b: a + b")
    test_wcr_inside_nested_body_gets_no_simd(dtypes.ScheduleType.CPU_Multicore, "lambda a, b: max(a, b)")
    test_unexpanded_library_node_withholds_the_clause()
    test_tasklet_carrying_a_directive_withholds_the_clause()
    for name, is_leaf in (
        ("straight", True),
        ("nested", True),
        ("loopregion", False),
        ("backedge", False),
        ("map", False),
    ):
        test_outlined_body_is_opened_not_refused(name, is_leaf)
    test_the_mark_survives_a_round_trip()
    with pytest.MonkeyPatch.context() as mp:
        test_expansion_does_not_trigger_whole_sdfg_propagation(mp)
    test_config_switch_suppresses_the_clause()
