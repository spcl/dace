# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``NormalizeIterationDomains``: every Map range / ``LoopRegion``
counter is rebased to a 0-based begin while KEEPING its stride (unlike
``NormalizeLoopsAndMaps``, which folds the stride into the index).
"""

import copy

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes import dot as dot_nodes
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.normalization.iteration_domains import NormalizeIterationDomains
from dace.transformation.passes.canonicalize.normalization.normalize_loops_and_maps import NormalizeLoopsAndMaps
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.helpers.premises import nonnegative

N = dace.symbol("N")


@dace.program
def strided_map(A: dace.float64[40], B: dace.float64[40]):
    for i in dace.map[2:10:3]:
        B[i] = A[i] * 2.0 + 1.0


@dace.program
def loop_bounds(A: dace.float64[N]):
    for i in range(1, N - 2):
        A[i] = A[i] * 3.0 + 1.0


@dace.program
def already_zero_based(A: dace.float64[N]):
    for i in range(0, N):
        A[i] = A[i] + 1.0


@dace.program
def triangular_nest(A: dace.float64[20, 20]):
    for i in range(1, N):
        for j in range(i, N):
            A[i, j] = A[i, j] + i * 10.0 + j


def _map_ranges(sdfg: dace.SDFG):
    out = []
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, nodes.MapEntry):
            out.extend(n.map.range.ranges)
    return out


def _loops(sdfg: dace.SDFG):
    return [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable]


def test_map_rebased_keeping_stride():
    """``2:10:3`` (internal inclusive tuple ``(2, 9, 3)``) becomes ``0:8:3``
    (``(0, 7, 3)``): begin 0, SAME stride, subscripts shifted by +2."""
    sdfg = strided_map.to_sdfg(simplify=False)
    changed = NormalizeIterationDomains().apply_pass(sdfg, {})
    assert changed is not None
    sdfg.validate()
    ((b, e, s),) = _map_ranges(sdfg)
    assert str(b) == "0", b
    assert str(e) == "7", e
    assert str(s) == "3", s
    assert str(dace.subsets.Range([(b, e, s)])) == "0:8:3"


def test_map_value_preserving():
    a = np.random.rand(40)
    b_pre = np.full(40, -1.0)
    b_post = b_pre.copy()

    ref = strided_map.to_sdfg(simplify=False)
    ref(A=a.copy(), B=b_pre)

    sdfg = strided_map.to_sdfg(simplify=False)
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    sdfg(A=a.copy(), B=b_post)

    assert np.allclose(b_pre, b_post)


def test_loop_rebased_keeping_stride():
    """``1:N-2`` becomes ``0:N-3`` (begin 0, unit stride kept unit)."""
    sdfg = loop_bounds.to_sdfg(simplify=False)
    changed = NormalizeIterationDomains().apply_pass(sdfg, {})
    assert changed is not None
    sdfg.validate()
    loops = _loops(sdfg)
    assert len(loops) == 1
    loop = loops[0]
    assert str(loop_analysis.get_init_assignment(loop)) == "0"
    assert str(loop_analysis.get_loop_stride(loop)) == "1"
    # Inclusive end of ``range(1, N - 2)`` is ``N - 3``; after the rebase (-1)
    # the inclusive end becomes ``N - 4`` -- i.e. the SAME trip count, shown as
    # the python-slice-style exclusive stop ``N - 3``.
    assert str(loop_analysis.get_loop_end(loop)) == "N - 4"


def test_loop_value_preserving():
    n = 30
    a = np.random.rand(n)

    ref = loop_bounds.to_sdfg(simplify=False)
    a_pre = a.copy()
    ref(A=a_pre, N=n)

    sdfg = loop_bounds.to_sdfg(simplify=False)
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    a_post = a.copy()
    sdfg(A=a_post, N=n)

    assert np.allclose(a_pre, a_post)


def test_already_zero_based_is_untouched_and_returns_none():
    sdfg = already_zero_based.to_sdfg(simplify=False)
    ref_hash = sdfg.hash_sdfg()
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) is None
    # No mutation: content hash (``guid``/name-independent) is unchanged.
    assert sdfg.hash_sdfg() == ref_hash


def test_idempotent():
    """A second application on an already-normalized SDFG is a pure no-op
    (``None``) -- required so a ``FixedPointPipeline`` running this pass
    converges instead of spinning forever."""
    sdfg = loop_bounds.to_sdfg(simplify=False)
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) is not None
    ref_hash = sdfg.hash_sdfg()
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) is None
    assert sdfg.hash_sdfg() == ref_hash


# Reproducer: NormalizeIterationDomains rebased a begin an outer iterator places (j in range(i, N) -> j + i), which
# skewed the triangles of LU and symmetrize past the wavefront and symm analyses (polybench lu, correlation, CI 5b74516f70)
def test_triangular_nest_inner_bound_rewritten_and_value_preserving():
    """``for i in 1:N: for j in i:N`` -- the inner loop's begin is the literal
    token ``i``. The outer loop moves to 0 (a constant shift); the inner keeps its
    begin, the triangle's shape, re-expressed in terms of the rebased outer
    iterator, and the rewrite must be value-preserving (verified by EXECUTION,
    not by inspecting the symbolic form).

    The traversal order has to get this right in ONE pass: the lazy walk rebases
    the outer loop, which rewrites the inner header to ``j = i + 1``, and only
    then reads the inner begin -- so it sees ``i + 1``, not the stale ``i``.
    """
    n = 8
    rng = np.random.default_rng(0)
    a0 = rng.random((20, 20))

    ref = triangular_nest.to_sdfg(simplify=False)
    a_pre = a0.copy()
    ref(A=a_pre, N=n)

    sdfg = triangular_nest.to_sdfg(simplify=False)
    changed = NormalizeIterationDomains().apply_pass(sdfg, {})
    assert changed == 1  # the outer loop, one pass -- no residual, no second round
    sdfg.validate()

    loops = {loop.loop_variable: loop for loop in _loops(sdfg)}
    assert set(loops) == {"i", "j"}
    for loop in loops.values():
        assert str(loop_analysis.get_loop_stride(loop)) == "1", loop.loop_variable

    # ``i`` ran ``1 .. N-1``, so rebased it runs ``0 .. N-2`` (inclusive end).
    assert str(loop_analysis.get_init_assignment(loops["i"])) == "0"
    assert str(loop_analysis.get_loop_end(loops["i"])) == "N - 2"
    # ``j`` ran ``i .. N-1`` with the OLD ``i``; against the rebased ``i`` (old ``i+1``) it runs ``i+1 .. N-1``.
    assert str(loop_analysis.get_init_assignment(loops["j"])) == "i + 1"
    assert str(loop_analysis.get_loop_end(loops["j"])) == "N - 1"

    a_post = a0.copy()
    sdfg(A=a_post, N=n)
    assert np.allclose(a_pre, a_post)


def test_triangular_nest_idempotent():
    """The nested-begin case converges in one pass: re-applying is a pure no-op."""
    sdfg = triangular_nest.to_sdfg(simplify=False)
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) == 1
    ref_hash = sdfg.hash_sdfg()
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) is None
    assert sdfg.hash_sdfg() == ref_hash


@dace.program
def segment_sweep(ptr: dace.int64[N + 1], vals: dace.float64[N * 4], out: dace.float64[N]):
    for c in range(N):
        for k in range(ptr[c], ptr[c + 1]):
            out[c] = out[c] + vals[k]


# Reproducer: NormalizeIterationDomains rebased a CSR segment loop by its data-loaded begin (k in range(ptr[c], ptr[c+1]) -> k + ptr_c), hiding the segment the segment-confined row proves confinement on (segment_confined_loops frontier_walk, CI 5b74516f70)
def test_a_begin_a_symbol_set_on_an_interstate_edge_places_stays():
    sdfg = segment_sweep.to_sdfg(simplify=True)
    begins = {loop.loop_variable: str(loop_analysis.get_init_assignment(loop)) for loop in _loops(sdfg)}
    NormalizeIterationDomains().apply_pass(sdfg, {})
    sdfg.validate()
    after = {loop.loop_variable: str(loop_analysis.get_init_assignment(loop)) for loop in _loops(sdfg)}
    (inner,) = [var for var, begin in begins.items() if begin != "0"]
    assert after[inner] == begins[inner], after
    ptr = np.array([0, 3, 3, 7, 8], dtype=np.int64)
    vals = np.random.default_rng(1).random(16)
    out = np.zeros(4)
    sdfg(ptr=ptr, vals=vals, out=out, N=4)
    assert np.allclose(out, [vals[ptr[c] : ptr[c + 1]].sum() for c in range(4)])


def test_two_sided_copy_memlet_is_rebased_not_crashed():
    """Regression: a two-sided (``other_subset``) copy memlet used to raise
    ``TODO: Other subset not supported``. Both sides are indexed by the loop
    counter, so BOTH have to be shifted."""
    sdfg = dace.SDFG("two_sided_copy")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    loop = LoopRegion("loop", condition_expr="i < 8", loop_var="i", initialize_expr="i = 2", update_expr="i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    body.add_nedge(body.add_read("A"), body.add_write("B"), dace.Memlet(data="A", subset="i", other_subset="i"))
    sdfg.validate()

    assert NormalizeIterationDomains().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert str(loop_analysis.get_init_assignment(loop)) == "0"
    (edge,) = body.edges()
    assert str(edge.data.subset) == "i + 2", edge.data.subset
    assert str(edge.data.other_subset) == "i + 2", edge.data.other_subset


def test_while_shaped_loop_is_refused_not_crashed():
    """Regression: a ``LoopRegion`` with no init/update statement (a ``while``)
    used to crash on ``init_statement.as_string``. It carries no counter to
    rebase, so it is left alone -- and, being the only region, the pass reports
    'nothing changed'."""
    sdfg = dace.SDFG("while_shaped")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_symbol("flag", dace.int64)
    loop = LoopRegion("wloop", condition_expr="flag < 8")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("bump", set(), {"out"}, "out = 1.0")
    body.add_edge(tasklet, "out", body.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.validate()

    ref_hash = sdfg.hash_sdfg()
    assert NormalizeIterationDomains().apply_pass(sdfg, {}) is None
    assert sdfg.hash_sdfg() == ref_hash


def test_nested_sdfg_map_is_rebased_after_its_enclosing_map():
    """``scope_children`` restarts at every NestedSDFG, so the walk recurses into
    one as its own root -- from the scope level it sits at, i.e. after every Map
    enclosing it has already been shifted."""
    inner = dace.SDFG("inner_nested_sdfg_map_is_rebased_after_its_enclosing_map")
    inner.add_array("A", [16, 16], dace.float64)
    istate = inner.add_state("ibody", is_start_block=True)
    ime, imx = istate.add_map("inner_map", {"j": "3:9"})
    tasklet = istate.add_tasklet("set", set(), {"y"}, "y = 1.0")
    istate.add_nedge(ime, tasklet, dace.Memlet())
    istate.add_edge(tasklet, "y", imx, "IN_A", dace.Memlet("A[i, j]"))
    imx.add_in_connector("IN_A")
    imx.add_out_connector("OUT_A")
    istate.add_edge(imx, "OUT_A", istate.add_write("A"), None, dace.Memlet("A[i, 3:9]"))

    sdfg = dace.SDFG("outer_nested_sdfg_map_is_rebased_after_its_enclosing_map")
    sdfg.add_array("A", [16, 16], dace.float64)
    state = sdfg.add_state("body", is_start_block=True)
    ome, omx = state.add_map("outer_map", {"i": "2:10"})
    nsdfg = state.add_nested_sdfg(inner, {}, {"A"}, {"i": "i"})
    state.add_nedge(ome, nsdfg, dace.Memlet())
    state.add_edge(nsdfg, "A", omx, "IN_A", dace.Memlet("A[0:16, 0:16]"))
    omx.add_in_connector("IN_A")
    omx.add_out_connector("OUT_A")
    state.add_edge(omx, "OUT_A", state.add_write("A"), None, dace.Memlet("A[0:16, 0:16]"))
    sdfg.validate()

    assert NormalizeIterationDomains().apply_pass(sdfg, {}) == 2
    sdfg.validate()
    assert str(ome.map.range) == "0:8", ome.map.range
    assert str(ime.map.range) == "0:6", ime.map.range
    # ``A[i, j]`` under both shifts: the outer ``i`` came from the enclosing map (+2), the
    # inner ``j`` from the map in the nested SDFG (+3).
    (write,) = [e for e in istate.edges() if e.dst is imx]
    assert str(write.data.subset) == "i + 2, j + 3", write.data.subset


def mark_cells_under(
    state: dace.SDFGState, outer: tuple[nodes.MapEntry, nodes.MapExit] | None, row_param_range: str
) -> nodes.MapEntry:
    """``for j in <row_param_range>: A[i, j] = 1`` nested under ``outer`` (a map entry, or None)."""
    entry, exit_node = state.add_map("cols", {"j": row_param_range})
    tasklet = state.add_tasklet("mark", set(), {"y"}, "y = 1.0")
    state.add_nedge(entry, tasklet, dace.Memlet())
    if outer is None:
        state.add_memlet_path(tasklet, exit_node, state.add_write("A"), src_conn="y", memlet=dace.Memlet("A[i, j]"))
    else:
        outer_entry, outer_exit = outer
        state.add_nedge(outer_entry, entry, dace.Memlet())
        state.add_memlet_path(
            tasklet, exit_node, outer_exit, state.add_write("A"), src_conn="y", memlet=dace.Memlet("A[i, j]")
        )
    return entry


def written_cells(sdfg: dace.SDFG) -> np.ndarray:
    cells = np.zeros((12, 12))
    copy.deepcopy(sdfg)(A=cells)
    return cells


def test_inner_map_range_reading_the_rebased_param_follows_the_shift():
    """``for i in 2:10: for j in i:10`` (TSVC s212 shape): the inner RANGE reads ``i`` like a memlet does, so
    rebasing ``i`` has to shift it too, or the inner sweep starts two columns early. The inner begin is the outer
    iterator's, so the inner range keeps it."""
    sdfg = dace.SDFG("inner_range_reads_outer_param")
    sdfg.add_array("A", [12, 12], dace.float64)
    state = sdfg.add_state("body", is_start_block=True)
    outer, outer_exit = state.add_map("rows", {"i": "2:10"})
    inner = mark_cells_under(state, (outer, outer_exit), "i:10")
    sdfg.validate()
    oracle = written_cells(sdfg)

    assert NormalizeIterationDomains().apply_pass(sdfg, {}) == 1

    assert str(outer.map.range) == "0:8", outer.map.range
    assert str(inner.map.range) == "i + 2:10", inner.map.range
    assert np.array_equal(written_cells(sdfg), oracle)


def test_map_range_reading_a_rebased_loop_counter_follows_the_shift():
    sdfg = dace.SDFG("map_range_reads_loop_counter")
    sdfg.add_array("A", [12, 12], dace.float64)
    loop = LoopRegion("rows", condition_expr="i < 10", loop_var="i", initialize_expr="i = 2", update_expr="i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("row", is_start_block=True)
    inner = mark_cells_under(state, None, "i:10")
    sdfg.validate()
    oracle = written_cells(sdfg)

    assert NormalizeIterationDomains().apply_pass(sdfg, {}) == 1

    assert str(loop_analysis.get_init_assignment(loop)) == "0"
    assert str(inner.map.range) == "i + 2:10", inner.map.range
    assert np.array_equal(written_cells(sdfg), oracle)


def test_nested_sdfg_map_range_reading_the_rebased_param_follows_the_shift():
    inner_sdfg = dace.SDFG("inner_rows")
    inner_sdfg.add_array("A", [12, 12], dace.float64)
    inner_sdfg.add_symbol("i", dace.int64)
    istate = inner_sdfg.add_state("ibody", is_start_block=True)
    inner = mark_cells_under(istate, None, "i:10")

    sdfg = dace.SDFG("nested_range_reads_outer_param")
    sdfg.add_array("A", [12, 12], dace.float64)
    state = sdfg.add_state("body", is_start_block=True)
    outer, outer_exit = state.add_map("rows", {"i": "2:10"})
    nsdfg = state.add_nested_sdfg(inner_sdfg, {}, {"A": None}, {"i": "i"})
    state.add_nedge(outer, nsdfg, dace.Memlet())
    state.add_memlet_path(nsdfg, outer_exit, state.add_write("A"), src_conn="A", memlet=dace.Memlet("A[0:12, 0:12]"))
    sdfg.validate()
    oracle = written_cells(sdfg)

    assert NormalizeIterationDomains().apply_pass(sdfg, {}) == 1

    assert str(inner.map.range) == "i + 2:10", inner.map.range
    assert np.array_equal(written_cells(sdfg), oracle)


@pytest.mark.parametrize(
    "language, code, rewritten, expected",
    [
        (dace.Language.Python, "t = i * 2\nb = t + i", "t = ((i + 1) * 2)\nb = (t + (i + 1))", [0, 3, 6, 9]),
        (dace.Language.CPP, "b = i;", "b = ((i + 1));", [0, 1, 2, 3]),
    ],
)
def test_rebased_map_shifts_the_parameter_in_every_statement_of_a_tasklet(language, code, rewritten, expected):
    sdfg = dace.SDFG("tasklet_reads_param")
    sdfg.add_array("B", [4], dace.float64)
    tasklet, _, _ = sdfg.add_state().add_mapped_tasklet(
        "m", {"i": "1:4"}, {}, code, {"b": dace.Memlet("B[i]")}, language=language, external_edges=True
    )
    B = np.zeros(4)

    NormalizeIterationDomains().apply_pass(sdfg, {})

    assert tasklet.code.as_string == rewritten
    sdfg(B=B)
    assert np.array_equal(B, expected)


@dace.program
def calls_in_conditions(A: dace.float64[6]):
    for i in range(1, 6):
        for j in range(min(i, 3)):
            A[i] += 1
        if min(i, 3) == 3:
            A[i] += 10


def test_rebased_loop_counter_is_shifted_inside_calls_in_loop_and_branch_conditions():
    sdfg = calls_in_conditions.to_sdfg(simplify=True)
    A = np.zeros(6)

    NormalizeIterationDomains().apply_pass(sdfg, {})

    assert "(j < min((i + 1), 3))" in [r.loop_condition.as_string for r in _loops(sdfg)]
    sdfg(A=A)
    assert np.array_equal(A, [0, 1, 2, 13, 13, 13])


def test_map_whose_tasklet_assigns_the_parameter_is_left_unchanged():
    sdfg = dace.SDFG("tasklet_assigns_param")
    sdfg.add_array("B", [4], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "m", {"i": "1:4"}, {}, "i = i + 1\nb = i", {"b": dace.Memlet("B[i]")}, external_edges=True
    )
    before = sdfg.to_json()

    assert NormalizeLoopsAndMaps().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before


def test_refused_map_rebase_keeps_the_range_object_identical():
    """A tasklet assigning the map parameter refuses the rebase before touching anything:
    the range object is IDENTICAL (``is``), not merely equal, and the body is untouched."""
    sdfg = dace.SDFG("tasklet_assigns_param_origin")
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state()
    tasklet, entry, _ = state.add_mapped_tasklet(
        "m", {"i": "1:4"}, {}, "i = i + 1\nb = i", {"b": dace.Memlet("B[i]")}, external_edges=True
    )
    before_range = entry.map.range
    before_code = tasklet.code.as_string
    before = sdfg.to_json()

    assert NormalizeIterationDomains().apply_pass(sdfg, {}) is None
    assert entry.map.range is before_range, "a refused rebase must not rebuild the range"
    assert tasklet.code.as_string == before_code, "a refused rebase must not touch the body"
    assert sdfg.to_json() == before


@pytest.mark.parametrize("normalizer", [NormalizeIterationDomains, NormalizeLoopsAndMaps])
def test_loop_whose_body_reassigns_its_start_symbol_is_left_unchanged(normalizer):
    """``for i = K; ...`` with ``K = K + 1`` in the body: ``a[i + K]`` would read the moved ``K``."""
    sdfg = dace.SDFG(f"start_reassigned_{normalizer.__name__}")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("a", [16], dace.int64)
    loop = LoopRegion("L", "i < 12", "i", "i = K", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    body.add_edge(body.add_tasklet("t", {}, {"o"}, "o = i"), "o", body.add_write("a"), None, dace.Memlet("a[i]"))
    loop.add_edge(body, loop.add_state("bump"), dace.InterstateEdge(assignments={"K": "K + 1"}))
    before = sdfg.to_json()

    assert normalizer().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before
    a = np.full(16, -1, dtype=np.int64)
    sdfg(a=a, K=2)
    assert np.array_equal(a[2:12], np.arange(2, 12)) and np.all(a[:2] == -1)


@dace.program
def fortran_style_nest(A: dace.float64[N, N], s: dace.float64[N]):
    for j in range(1, N):
        for i in range(1, N):
            A[i, j] = A[i, j - 1] * 0.5 + s[i]


@pytest.mark.parametrize("target", ["cpu", "gpu"])
def test_default_canonicalize_rebases_one_based_loops_to_zero(target):
    """The default recipe rebases every 1-based loop and map (a Fortran ``1:n``) to begin at 0 on both targets,
    so every later phase sees 0-based iteration spaces."""
    n = 12
    rng = np.random.default_rng(0)
    a, s = rng.random((n, n)), rng.random(n)
    expected = a.copy()
    for j in range(1, n):
        expected[1:, j] = expected[1:, j - 1] * 0.5 + s[1:]
    sdfg = canonicalize(fortran_style_nest.to_sdfg(simplify=True), target=target)
    begins = [r[0] for r in _map_ranges(sdfg)] + [loop_analysis.get_init_assignment(l) for l in _loops(sdfg)]
    assert begins and all(b == 0 for b in begins), begins
    if target == "cpu":
        got = a.copy()
        sdfg(A=got, s=s, N=n)
        assert np.allclose(got, expected)


# Reproducer: a rebased loop bound turned C integer division into true division, one trip more (QE vexx, ault 926768)
def test_loop_bound_with_an_integer_division_keeps_its_trip_count():
    """dace-fortran writes a ceiling division as ``i < (n + 255) / 256 + 1`` (C integer division, QE vexx's block
    loop). Rebased, the bound folded to ``py_floor(n, 256) + 255.0 / 256``: one trip too many when 256 divides ``n``."""
    sdfg = dace.SDFG("integer_division_bound")
    sdfg.add_symbol("n", dace.int64)
    sdfg.add_array("A", [8], dace.int64)
    loop = LoopRegion("blocks", "i < (n + 255) / 256 + 1", "i", "i = 1", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("mark", {}, {"out"}, "out = i")
    body.add_edge(tasklet, "out", body.add_write("A"), None, dace.Memlet("A[i]"))
    NormalizeIterationDomains().apply_pass(sdfg, {})
    a = np.zeros(8, dtype=np.int64)
    sdfg(A=a, n=1024)
    assert list(a) == [0, 1, 2, 3, 4, 0, 0, 0]


@dace.program
def durbin_with_stopped_flip_slices(r: dace.float64[N], y: dace.float64[N]):
    flip_r = np.zeros((N,), dtype=np.float64)
    flip_y = np.zeros((N,), dtype=np.float64)
    alpha = -r[0]
    beta = 1.0
    y[0] = -r[0]
    for k in range(1, N):
        beta = beta * (1.0 - alpha * alpha)
        for i in range(k):
            flip_r[i] = r[k - 1 - i]
        alpha = -(r[k] + np.dot(flip_r[0:k], y[:k])) / beta
        for i in range(k):
            flip_y[i] = y[k - 1 - i]
        y[:k] = y[:k] + alpha * flip_y[0:k]
        y[k] = alpha


def test_origin_rebase_updates_stopped_flip_slice_extent():
    sdfg = durbin_with_stopped_flip_slices.to_sdfg(simplify=True)

    assert NormalizeIterationDomains().apply_pass(sdfg, {}) == 1

    view = sdfg.arrays["flip_r_0"]
    dot, state = next((n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, dot_nodes.Dot))
    edge = next(e for e in state.in_edges(dot) if e.data.data == "flip_r_0")
    assert view.shape[0] == edge.data.subset.size()[0]
    sdfg.validate()


def test_stopped_flip_slices_preserve_durbin_during_canonicalization():
    sdfg = durbin_with_stopped_flip_slices.to_sdfg(simplify=True)
    reference = copy.deepcopy(sdfg)

    canonicalize(nonnegative(sdfg, ["N"]), validate=True, validate_all=True, target="cpu")

    n = 6
    r = np.array([0.2, -0.1, 0.05, 0.125, -0.075, 0.025], dtype=np.float64)
    expected = np.zeros(n, dtype=np.float64)
    actual = np.zeros(n, dtype=np.float64)
    reference(r=r, y=expected, N=n)
    sdfg(r=r, y=actual, N=n)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


# Reproducer (never remove): rebasing a counter read after its loop moved its final value (canonicalize review)
@pytest.mark.parametrize("normalization", [NormalizeIterationDomains, NormalizeLoopsAndMaps])
def test_a_counter_read_after_its_loop_is_not_rebased(normalization):
    sdfg = dace.SDFG("counter_read_after_loop")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [1], dace.int64)
    loop = LoopRegion("l", "i < 10", "i", "i = 2", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state(is_start_block=True)
    one = body.add_tasklet("t", {}, {"o"}, "o = 1")
    body.add_edge(one, "o", body.add_write("A"), None, dace.Memlet("A[i]"))
    after = sdfg.add_state_after(loop)
    last = after.add_tasklet("t2", {}, {"o"}, "o = i")
    after.add_edge(last, "o", after.add_write("B"), None, dace.Memlet("B[0]"))
    normalization().apply_pass(sdfg, {})
    b = np.zeros(1, np.int64)
    sdfg(A=np.zeros(20), B=b)
    np.testing.assert_array_equal(b, [10])


if __name__ == "__main__":
    test_map_rebased_keeping_stride()
    test_map_value_preserving()
    test_loop_rebased_keeping_stride()
    test_loop_value_preserving()
    test_already_zero_based_is_untouched_and_returns_none()
    test_idempotent()
    test_triangular_nest_inner_bound_rewritten_and_value_preserving()
    test_triangular_nest_idempotent()
    test_a_begin_a_symbol_set_on_an_interstate_edge_places_stays()
    test_two_sided_copy_memlet_is_rebased_not_crashed()
    test_while_shaped_loop_is_refused_not_crashed()
    test_nested_sdfg_map_is_rebased_after_its_enclosing_map()
    test_inner_map_range_reading_the_rebased_param_follows_the_shift()
    test_map_range_reading_a_rebased_loop_counter_follows_the_shift()
    test_nested_sdfg_map_range_reading_the_rebased_param_follows_the_shift()
    for language, code, rewritten, expected in (
        (dace.Language.Python, "t = i * 2\nb = t + i", "t = ((i + 1) * 2)\nb = (t + (i + 1))", [0, 3, 6, 9]),
        (dace.Language.CPP, "b = i;", "b = ((i + 1));", [0, 1, 2, 3]),
    ):
        test_rebased_map_shifts_the_parameter_in_every_statement_of_a_tasklet(language, code, rewritten, expected)
    test_rebased_loop_counter_is_shifted_inside_calls_in_loop_and_branch_conditions()
    test_map_whose_tasklet_assigns_the_parameter_is_left_unchanged()
    test_refused_map_rebase_keeps_the_range_object_identical()
    test_loop_whose_body_reassigns_its_start_symbol_is_left_unchanged(NormalizeIterationDomains)
    test_loop_whose_body_reassigns_its_start_symbol_is_left_unchanged(NormalizeLoopsAndMaps)
    test_default_canonicalize_rebases_one_based_loops_to_zero("cpu")
    test_default_canonicalize_rebases_one_based_loops_to_zero("gpu")
    test_loop_bound_with_an_integer_division_keeps_its_trip_count()
    test_origin_rebase_updates_stopped_flip_slice_extent()
    test_stopped_flip_slices_preserve_durbin_during_canonicalization()
    test_a_counter_read_after_its_loop_is_not_rebased(NormalizeIterationDomains)
    test_a_counter_read_after_its_loop_is_not_rebased(NormalizeLoopsAndMaps)
