# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ParallelizeLoops`` maps a loop that stores through an index array when the array's producer proves the stores
disjoint: a counting-sort permutation (``INJECTIVE``) and prefix-sum row pointers (``NONDECREASING`` over
nonnegative counts). Each negative breaks one premise of a proof and keeps the loop sequential."""

import numpy as np
import pytest
import sympy

import dace
from dace import PremiseKind as P
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.analysis import array_facts
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops

M = dace.symbol("M")
N = dace.symbol("N")
NNZ = dace.symbol("NNZ")
BINS = 4


def loop_variables(sdfg: dace.SDFG) -> set[str]:
    return {
        r.loop_variable
        for sd in sdfg.all_sdfgs_recursive()
        for r in sd.all_control_flow_regions()
        if isinstance(r, LoopRegion)
    }


def fact_notes(sdfg: dace.SDFG) -> list[str]:
    return [
        n.specialization_hint
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.specialization_hint and "array facts" in n.specialization_hint
    ]


def parallelized(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    return sdfg


@dace.program
def gather_by_bin(key: dace.int64[M], val: dace.float64[M], out: dace.float64[M]):
    perm = np.zeros((M,), dtype=np.int64)
    count = np.zeros((BINS,), dtype=np.int64)
    offset = np.zeros((BINS,), dtype=np.int64)
    for i in range(M):
        b = key[i]
        if b >= 0:
            count[b] = count[b] + 1
    running = 0
    for b in range(BINS):
        offset[b] = running
        running = running + count[b]
        count[b] = 0
    for r in range(M):
        perm[r] = -1
    for i in range(M):
        b = key[i]
        if b >= 0:
            perm[offset[b] + count[b]] = i
            count[b] = count[b] + 1
    for r in range(M):
        row = perm[r]
        if row >= 0:
            out[row] = val[row] * 2.0


def test_a_store_through_a_counting_sort_permutation_maps():
    """``perm`` is filled with -1, then each iteration of the scatter stores its own index once, so its entries
    other than -1 are distinct and ``out[perm[r]]`` under ``perm[r] >= 0`` never collides."""
    sdfg = parallelized(gather_by_bin)
    assert "r" not in loop_variables(sdfg)
    assert any("perm injective apart from -1 with values in [0, M - 1]" in n for n in fact_notes(sdfg))
    rng = np.random.default_rng(0)
    key = rng.integers(-1, BINS, 50)
    val = rng.random(50)
    out = np.zeros(50)
    sdfg(key=key, val=val, out=out, M=50)
    assert np.array_equal(out, np.where(key >= 0, val * 2.0, 0.0))


@dace.program
def segments_by_bin(key: dace.int64[M], ptr: dace.int64[M + 1], seg: dace.int64[NNZ]):
    perm = np.zeros((M,), dtype=np.int64)
    width = np.zeros((M,), dtype=np.int64)
    for i in range(M):
        perm[i] = -1
    for i in range(M):
        width[i] = 0
        if key[i] >= 0:
            width[i] = width[i] + 2
    running = 0
    for i in range(M):
        ptr[i] = running
        running = running + width[i]
    ptr[M] = running
    for i in range(M):
        if key[i] >= 0:
            perm[M - 1 - i] = i
    for r in range(M):
        row = perm[r]
        if row >= 0:
            base = ptr[row]
            for t in range(ptr[row + 1] - base):
                seg[base + t] = row


def test_a_segment_store_through_running_sum_row_pointers_maps():
    """``ptr`` is a running sum of nonnegative widths, so the segments ``[ptr[row], ptr[row + 1])`` of distinct rows
    are disjoint, and ``perm`` gives each row to one iteration."""
    sdfg = parallelized(segments_by_bin)
    assert "r" not in loop_variables(sdfg)
    notes = "\n".join(fact_notes(sdfg))
    assert "ptr nondecreasing on [0, M]" in notes and "perm injective" in notes
    rng = np.random.default_rng(1)
    key = rng.integers(-1, 2, 40)
    nnz = int(2 * np.count_nonzero(key >= 0))
    ptr, seg = np.zeros(41, dtype=np.int64), np.full(nnz, -7, dtype=np.int64)
    sdfg(key=key, ptr=ptr, seg=seg, M=40, NNZ=nnz)
    ref_ptr = np.concatenate([[0], np.cumsum(np.where(key >= 0, 2, 0))])
    ref_seg = np.repeat(np.flatnonzero(key >= 0), 2)
    assert np.array_equal(ptr, ref_ptr) and np.array_equal(seg, ref_seg)


def test_segments_of_scanned_row_pointers_map_after_canonicalize():
    """``canonicalize`` lifts the running sum into an exclusive ``Scan`` copied into ``ptr`` with its total stored
    at ``ptr[M]``; the copy and the total keep ``ptr`` nondecreasing, so the segment loop still maps."""
    # Reproducer: spgemm_hash's numeric phase (C_indices[C_indptr[row] + t]) stayed sequential after the lift.
    from dace.libraries.standard.nodes.scan import Scan
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = segments_by_bin.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert any(isinstance(n, Scan) for n, _ in sdfg.all_nodes_recursive())
    assert not loop_variables(sdfg)
    notes = "\n".join(fact_notes(sdfg))
    assert "ptr nondecreasing on [0, M] (copy" in notes and "and its total in" in notes
    rng = np.random.default_rng(2)
    key = rng.integers(-1, 2, 40)
    nnz = int(2 * np.count_nonzero(key >= 0))
    ptr, seg = np.zeros(41, dtype=np.int64), np.full(nnz, -7, dtype=np.int64)
    sdfg(key=key, ptr=ptr, seg=seg, M=40, NNZ=nnz)
    assert np.array_equal(ptr, np.concatenate([[0], np.cumsum(np.where(key >= 0, 2, 0))]))
    assert np.array_equal(seg, np.repeat(np.flatnonzero(key >= 0), 2))


@dace.program
def two_scatters_after_one_fill(key: dace.int64[M], out: dace.float64[M]):
    perm = np.zeros((M,), dtype=np.int64)
    for r in range(M):
        perm[r] = -1
    for i in range(M):
        if key[i] >= 0:
            perm[key[i]] = i
    for i in range(M):
        if key[i] < 0:
            perm[M - 1 - i] = i
    for r in range(M):
        row = perm[r]
        if row >= 0:
            out[row] = 1.0


@dace.program
def unguarded_sentinel(key: dace.int64[M], out: dace.float64[M]):
    perm = np.zeros((M,), dtype=np.int64)
    for r in range(M):
        perm[r] = -1
    for i in range(M):
        if key[i] >= 0:
            perm[key[i]] = i
    for r in range(M):
        row = perm[r]
        out[row + 1] = 1.0


@dace.program
def index_array_rewritten_in_the_loop(key: dace.int64[M], out: dace.float64[M]):
    perm = np.zeros((M,), dtype=np.int64)
    for r in range(M):
        perm[r] = -1
    for i in range(M):
        if key[i] >= 0:
            perm[key[i]] = i
    for r in range(M):
        row = perm[r]
        if row >= 0:
            out[row] = 1.0
            perm[row] = 0


@dace.program
def caller_supplied_index_array(perm: dace.int64[M], out: dace.float64[M]):
    for r in range(M):
        row = perm[r]
        if row >= 0:
            out[row] = 1.0


@dace.program
def widths_of_unknown_sign(width: dace.int64[M], ptr: dace.int64[M + 1], seg: dace.int64[NNZ]):
    running = 0
    for i in range(M):
        ptr[i] = running
        running = running + width[i]
    ptr[M] = running
    for r in range(M):
        base = ptr[r]
        for t in range(ptr[r + 1] - base):
            seg[base + t] = r


@pytest.mark.parametrize(
    "program",
    [
        # Two scatters each store every index once, so together they can store one index twice.
        two_scatters_after_one_fill,
        # Without ``row >= 0`` two iterations can both read the sentinel and store into ``out[0]``.
        unguarded_sentinel,
        # The loop writes the array its stores are indexed through.
        index_array_rewritten_in_the_loop,
        # No producer: nothing is known about a caller's array.
        caller_supplied_index_array,
    ],
)
def test_a_store_through_an_unproven_permutation_stays_sequential(program):
    sdfg = parallelized(program)
    assert "r" in loop_variables(sdfg)
    assert not fact_notes(sdfg)


def test_segments_of_a_running_sum_over_caller_widths_stay_sequential():
    """A caller's width can be negative, so the running sum need not be nondecreasing and segments can overlap."""
    sdfg = parallelized(widths_of_unknown_sign)
    assert "r" in loop_variables(sdfg)


def test_segments_of_a_scan_over_caller_widths_stay_sequential_after_canonicalize():
    """The lifted scan of a caller's widths proves nothing either: its copy into ``ptr`` stays unordered."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize

    sdfg = widths_of_unknown_sign.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    assert loop_variables(sdfg)
    assert not any("ptr nondecreasing" in n for n in fact_notes(sdfg))


def test_a_declared_permutation_maps_a_store_through_a_caller_array():
    """The caller's ``perm`` is declared ``permutation(0..M-1)``: the store ``out[perm[r]]`` needs no producer."""
    sdfg = caller_supplied_index_array.to_sdfg(simplify=True)
    sdfg.add_premise("perm", P.PERMUTATION)
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "r" not in loop_variables(sdfg)
    assert any("perm injective with values in [0, M - 1] (declared)" in n for n in fact_notes(sdfg))
    perm = np.random.default_rng(2).permutation(30).astype(np.int64)
    out = np.zeros(30)
    sdfg(perm=perm, out=out, M=30)
    assert np.array_equal(out, np.ones(30))


def tasklet_indexed_scatter(injective: bool) -> dace.SDFG:
    """``for r: out[idx[r]] = val[r]`` with the subscript inside the tasklet (``__out[__ind] = __inp``), as the
    frontend lowers ``facb[nl] = fac`` (qe_vexx_k); ``idx`` declared injective when ``injective``."""
    sdfg = dace.SDFG("tasklet_indexed_scatter")
    sdfg.add_array("idx", [M], dace.int32)
    sdfg.add_array("val", [M], dace.float64)
    sdfg.add_array("out", [N], dace.float64)
    loop = LoopRegion("scatter", "r < M", "r", "r = 0", "r = r + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    tasklet = state.add_tasklet("store", {"__ind": None, "__inp": None}, {"__out": None}, "__out[__ind] = __inp")
    state.add_edge(state.add_read("idx"), None, tasklet, "__ind", dace.Memlet("idx[r]"))
    state.add_edge(state.add_read("val"), None, tasklet, "__inp", dace.Memlet("val[r]"))
    state.add_edge(tasklet, "__out", state.add_write("out"), None, dace.Memlet("out[0:N]", dynamic=True))
    if injective:
        sdfg.add_premise("idx", P.INJECTIVE)
    return sdfg


def test_a_declared_injective_index_maps_a_scatter_indexed_inside_the_tasklet():
    """Reproducer (scifix-yamlfacts): the store's element is the tasklet's ``__ind``, read from ``idx[r]``; the
    declared ``idx`` injective proves the stores disjoint."""
    sdfg = tasklet_indexed_scatter(injective=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "r" not in loop_variables(sdfg)
    assert any("idx injective (declared)" in n for n in fact_notes(sdfg))
    idx = np.random.default_rng(3).permutation(40)[:30].astype(np.int32)
    val, out = np.arange(30, dtype=np.float64) + 1, np.zeros(40)
    sdfg(idx=idx, val=val, out=out, M=30, N=40)
    expected = np.zeros(40)
    expected[idx] = val
    assert np.array_equal(out, expected)


def test_a_scatter_indexed_inside_the_tasklet_without_a_fact_stays_sequential():
    sdfg = tasklet_indexed_scatter(injective=False)
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "r" in loop_variables(sdfg)
    assert not fact_notes(sdfg)


@dace.program
def update_through_caller_permutation(perm: dace.int64[M], out: dace.float64[M]):
    for r in range(M):
        row = perm[r]
        out[row] = out[row] * 2.0 + 1.0


@dace.program
def update_reading_another_slot(perm: dace.int64[M], out: dace.float64[M]):
    for r in range(M):
        row = perm[r]
        out[row] = out[r] * 2.0 + 1.0


@dace.program
def guarded_update_through_caller_index(perm: dace.int64[M], out: dace.float64[M]):
    for r in range(M):
        row = perm[r]
        if row >= 0:
            out[row] = out[row] * 2.0 + 1.0


def test_a_guarded_update_of_the_stored_element_maps_under_a_sentinel_fact():
    """``perm`` holds distinct entries apart from the sentinel -1, and the update runs only where ``perm[r] >= 0``: its
    read sees the element its own iteration stores, so the loop maps without the sort-and-count scatter guard."""
    sdfg = guarded_update_through_caller_index.to_sdfg(simplify=True)
    sdfg.add_premise("perm", P.INJECTIVE(low=0, high="M - 1", sentinel=-1))
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "r" not in loop_variables(sdfg)
    rng = np.random.default_rng(5)
    perm = rng.permutation(30).astype(np.int64)
    perm[::4] = -1
    out = rng.random(30)
    ref = out.copy()
    ref[perm[perm >= 0]] = ref[perm[perm >= 0]] * 2.0 + 1.0
    sdfg(perm=perm, out=out, M=30)
    assert np.allclose(out, ref)


def declared_permutation(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    sdfg.add_premise("perm", P.PERMUTATION)
    ParallelizeLoops().apply_pass(sdfg, {})
    return sdfg


def test_a_declared_permutation_maps_an_update_of_the_stored_element():
    """``out[perm[r]] = f(out[perm[r]])`` reads only the element its own iteration stores, which no other iteration
    touches under the permutation: the loop maps without a runtime check."""
    sdfg = declared_permutation(update_through_caller_permutation)
    assert "r" not in loop_variables(sdfg)
    assert fact_notes(sdfg)
    rng = np.random.default_rng(3)
    perm = rng.permutation(30).astype(np.int64)
    out = rng.random(30)
    ref = out * 2.0 + 1.0
    sdfg(perm=perm, out=out, M=30)
    assert np.allclose(out, ref)


def test_an_update_reading_another_element_stays_sequential_under_a_permutation():
    """``out[r]`` may be the element another iteration stores through ``perm``: the permutation says nothing of it."""
    assert "r" in loop_variables(declared_permutation(update_reading_another_slot))


def test_an_update_of_the_stored_element_without_a_fact_stays_sequential():
    sdfg = update_through_caller_permutation.to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "r" in loop_variables(sdfg)


@dace.program
def scatter_rows(
    indptr: dace.int64[M + 1], indices: dace.int64[NNZ], vals: dace.float64[NNZ], dense: dace.float64[M, N]
):
    for i in range(M):
        for k in range(indptr[i], indptr[i + 1]):
            dense[i, indices[k]] = vals[k]


def test_unique_column_indices_per_row_map_the_row_scatter():
    """Canonical CSR (``indices`` injective within each segment of ``indptr``) makes ``dense[i, indices[k]]`` over
    one row collision-free, so the loop over the row's entries maps too; the fact reaches the nested SDFG the row
    loop's lift creates."""
    sdfg = scatter_rows.to_sdfg(simplify=True)
    sdfg.add_premise("indices", P.SEGMENT_INJECTIVE(segments="indptr"))
    ParallelizeLoops().apply_pass(sdfg, {})
    assert not loop_variables(sdfg)
    assert any("indices injective within each segment of indptr" in n for n in fact_notes(sdfg))
    indptr = np.array([0, 2, 2, 5], dtype=np.int64)
    indices = np.array([3, 0, 1, 4, 2], dtype=np.int64)
    vals = np.arange(5, dtype=np.float64) + 1
    dense = np.zeros((3, 5))
    sdfg(indptr=indptr, indices=indices, vals=vals, dense=dense, M=3, N=5, NNZ=5)
    ref = np.zeros((3, 5))
    for i in range(3):
        ref[i, indices[indptr[i] : indptr[i + 1]]] = vals[indptr[i] : indptr[i + 1]]
    assert np.array_equal(dense, ref)


def test_row_scatter_without_the_canonical_csr_fact_stays_sequential():
    """Without the fact two entries of one row may name the same column: the inner loop stays a loop."""
    sdfg = scatter_rows.to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "k" in loop_variables(sdfg)


def test_premises_serialize_rename_and_validate():
    """Data facts survive a JSON round trip, follow a container and a symbol rename, and only name non-transient
    containers."""
    sdfg = caller_supplied_index_array.to_sdfg(simplify=True)
    sdfg.add_premise("perm", P.PERMUTATION)
    loaded = dace.SDFG.from_json(sdfg.to_json())
    assert loaded.premises("perm") == sdfg.premises("perm")
    loaded.replace_dict({"perm": "order", "M": "K"})
    (fact,) = loaded.premises("order")
    assert str(fact.hi) == "K - 1" and not loaded.premises("perm")
    loaded.validate()
    sdfg.add_transient("scratch", [M], dace.int64)
    sdfg.add_premise("scratch", P.NONNEGATIVE)
    with pytest.raises(dace.sdfg.InvalidSDFGError):
        sdfg.validate()


def test_premises_follow_the_symbol_registry_api():
    """Declared at creation (``add_array(..., premises=...)``), replaced by ``set_premises``, re-adding a
    known fact does nothing, and a permutation with fewer values than entries is refused as inconsistent."""
    sdfg = dace.SDFG("premises_api")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("perm", [M], dace.int64, premises=[P.PERMUTATION])
    sdfg.add_premise("perm", P.PERMUTATION)
    assert sdfg.premises("perm") == (dace.symbolic.permutation(0, M - 1),)
    nonneg = dace.symbolic.Premise(dace.symbolic.FactKind.BOUND, sympy.Integer(0))
    sdfg.set_premises("perm", [P.NONNEGATIVE])
    assert sdfg.premises("perm") == (nonneg,)
    with pytest.raises(dace.symbolic.InconsistentPremisesError):
        sdfg.add_premise("perm", P.INJECTIVE(low=0, high="M - 2"))
    with pytest.raises(KeyError):
        sdfg.add_premise("missing", P.NONNEGATIVE)


def test_a_select_of_booleans_is_no_integer_polynomial():
    select = dace.symbolic.pystr_to_symbolic("ITE(x > 0, True, False)")

    assert not array_facts.integer_polynomial(select, clamps=True)


def test_a_difference_is_not_nonnegative():
    """A transient stored as ``a - b`` of two nonnegative transients is not nonnegative; a sum of them is."""
    sdfg = dace.SDFG("nonneg")
    for name in ("a", "b", "s", "d"):
        sdfg.add_scalar(name, dace.int64, transient=True)
    state = sdfg.add_state()
    for name in ("a", "b"):
        t = state.add_tasklet(f"set_{name}", {}, {"o"}, "o = 3")
        state.add_edge(t, "o", state.add_write(name), None, dace.Memlet(f"{name}[0]"))
    for name, op in (("s", "+"), ("d", "-")):
        t = state.add_tasklet(f"set_{name}", {"x", "y"}, {"o"}, f"o = x {op} y")
        state.add_edge(state.add_read("a"), None, t, "x", dace.Memlet("a[0]"))
        state.add_edge(state.add_read("b"), None, t, "y", dace.Memlet("b[0]"))
        state.add_edge(t, "o", state.add_write(name), None, dace.Memlet(f"{name}[0]"))
    known = array_facts.nonnegative_containers(sdfg)
    assert {"a", "b", "s"} <= known and "d" not in known


# Reproducer: array_facts: a fill's value is wired by its edge; only validation drops the unwired connec... (df703d9b74)
def test_a_constant_fill_is_nonnegative_before_validation_drops_its_unwired_value_connector():
    """Only validation removes the unwired value connector of a fill; the fact must not depend on that having run."""
    sdfg = dace.SDFG("nonneg_fill")
    sdfg.add_array("a", [4], dace.int64, transient=True)
    sdfg.add_scalar("v", dace.int64, transient=True)
    sdfg.add_array("b", [4], dace.int64, transient=True)
    state = sdfg.add_state()
    fill = FillLibraryNode("fill_a", value=0)
    state.add_node(fill)
    state.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("a"), None, dace.Memlet("a[0:4]"))
    wired = FillLibraryNode("fill_b", value=0)
    state.add_node(wired)
    t = state.add_tasklet("set_v", {}, {"o"}, "o = -1")
    state.add_edge(t, "o", value := state.add_access("v"), None, dace.Memlet("v[0]"))
    state.add_edge(value, None, wired, FillLibraryNode.VALUE_CONNECTOR_NAME, dace.Memlet("v[0]"))
    state.add_edge(wired, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("b"), None, dace.Memlet("b[0:4]"))
    known = array_facts.nonnegative_containers(sdfg, frozenset({"v"}))
    assert "a" in known and "b" not in known


def prefix_scan(op, fill: int | None) -> tuple[dace.SDFG, LoopRegion]:
    """``w`` (a transient filled with ``fill``, else a caller's array), ``ptr = Scan(op)(w)``, then a loop reading
    ``ptr``; returns the SDFG and that loop."""
    from dace.libraries.standard.nodes.scan import Scan

    sdfg = dace.SDFG(f"prefix_scan_{op.value}_{'caller' if fill is None else 'fill' if fill >= 0 else 'negative'}")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("w", ["M"], dace.int64, transient=fill is not None)
    sdfg.add_array("ptr", ["M"], dace.int64, transient=True)
    sdfg.add_array("out", ["M"], dace.int64)
    first = sdfg.add_state("fill", is_start_block=True)
    if fill is not None:
        node = FillLibraryNode("fill_w", value=fill)
        first.add_node(node)
        first.add_edge(node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, first.add_write("w"), None, dace.Memlet("w[0:M]"))
    scan_state = sdfg.add_state_after(first, "scan")
    scan = Scan("scan", op=op)
    scan_state.add_node(scan)
    scan_state.add_edge(scan_state.add_read("w"), None, scan, Scan.INPUT_CONNECTOR_NAME, dace.Memlet("w[0:M]"))
    scan_state.add_edge(scan, Scan.OUTPUT_CONNECTOR_NAME, scan_state.add_write("ptr"), None, dace.Memlet("ptr[0:M]"))
    loop = LoopRegion("use", "r < M", "r", "r = 0", "r = r + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(scan_state, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    t = body.add_tasklet("t", {"x"}, {"o"}, "o = x")
    body.add_edge(body.add_read("ptr"), None, t, "x", dace.Memlet("ptr[r]"))
    body.add_edge(t, "o", body.add_write("out"), None, dace.Memlet("out[r]"))
    return sdfg, loop


def kinds(sdfg: dace.SDFG, loop: LoopRegion) -> set:
    return {f.kind for f in array_facts.facts_at(sdfg, loop, ["ptr"])}


def test_a_prefix_sum_of_nonnegative_values_is_nondecreasing_and_nonnegative():
    from dace.libraries.standard.nodes.scan import ScanOp

    sdfg, loop = prefix_scan(ScanOp.SUM, 2)
    (fact,) = [f for f in array_facts.facts_at(sdfg, loop, ["ptr"]) if f.kind is array_facts.FactKind.ORDER]
    assert (str(fact.lo), str(fact.hi)) == ("0", "M - 1")
    assert "ptr" in array_facts.nonnegative_containers(sdfg)


def test_a_prefix_sum_of_values_of_unknown_sign_is_neither():
    from dace.libraries.standard.nodes.scan import ScanOp

    sdfg, loop = prefix_scan(ScanOp.SUM, None)
    assert kinds(sdfg, loop) == set()
    assert "ptr" not in array_facts.nonnegative_containers(sdfg)
    sdfg, loop = prefix_scan(ScanOp.SUM, -1)
    assert kinds(sdfg, loop) == set()


def test_a_running_maximum_is_nondecreasing_whatever_it_reads():
    from dace.libraries.standard.nodes.scan import ScanOp

    sdfg, loop = prefix_scan(ScanOp.MAX, None)
    assert kinds(sdfg, loop) == {array_facts.FactKind.ORDER}
    sdfg, loop = prefix_scan(ScanOp.MIN, 2)
    assert array_facts.FactKind.ORDER not in kinds(sdfg, loop)


def stored_index(value: str, assigned: bool = False, span: str = "0:N") -> tuple[dace.SDFG, LoopRegion]:
    """``idx`` (a transient) filled with -1, then ``idx[i] = value`` over a map ``i`` in ``span``, then a loop reading
    ``idx``; ``value`` may read ``s``, which an edge assigns when ``assigned``. Returns the SDFG and the loop."""
    sdfg = dace.SDFG(f"stored_index_{abs(hash((value, assigned, span)))}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("s", dace.int64)
    sdfg.add_array("idx", ["N"], dace.int64, transient=True)
    sdfg.add_array("out", ["N"], dace.int64)
    first = sdfg.add_state("fill", is_start_block=True)
    node = FillLibraryNode("fill_idx", value=-1)
    first.add_node(node)
    first.add_edge(node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, first.add_write("idx"), None, dace.Memlet("idx[0:N]"))
    store = sdfg.add_state("store")
    sdfg.add_edge(first, store, dace.InterstateEdge(assignments={"s": "N"} if assigned else None))
    store.add_mapped_tasklet("st", {"i": span}, {}, f"o = {value}", {"o": dace.Memlet("idx[i]")}, external_edges=True)
    loop = LoopRegion("use", "r < N", "r", "r = 0", "r = r + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(store, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    t = body.add_tasklet("t", {"x"}, {"o"}, "o = x")
    body.add_edge(body.add_read("idx"), None, t, "x", dace.Memlet("idx[r]"))
    body.add_edge(t, "o", body.add_write("out"), None, dace.Memlet("out[r]"))
    return sdfg, loop


def bounded(sdfg: dace.SDFG, loop: LoopRegion) -> list[tuple[str, str]]:
    return [
        (str(f.lo), str(f.hi))
        for f in array_facts.facts_at(sdfg, loop, ["idx"])
        if f.kind is array_facts.FactKind.BOUND
    ]


def test_every_bounded_store_bounds_the_elements():
    """The fill stores -1, the map ``N - 1 - i`` over ``i`` in ``[0, N - 1]``: every element lies in ``[-1, N - 1]``."""
    sdfg, loop = stored_index("N - 1 - i")
    assert bounded(sdfg, loop) == [("-1", "N - 1")]
    assert list(array_facts.bounded_facts(sdfg)) == ["idx"], "one walk derives the facts of every container"


def test_a_map_step_of_unknown_sign_bounds_nothing():
    """``i`` over ``0:N:s`` with ``s`` of unknown sign: the extremes of ``i`` are not known."""
    assert bounded(*stored_index("i", span="0:N:s")) == []


@pytest.mark.parametrize(
    "value, assigned",
    [
        # ``s`` is assigned by an edge: the bound would not hold where ``s`` changes
        ("s + i", True),
        # No slope: the extremes of ``i`` are not those of the value
        ("i // 2", False),
        # Not an integer: the store truncates it
        ("i + 0.5", False),
    ],
)
def test_a_store_without_invariant_affine_bounds_bounds_nothing(value, assigned):
    assert bounded(*stored_index(value, assigned)) == []


@dace.program
def gather_reversed(a: dace.float64[2 * N]):
    idx = np.empty((N,), dtype=np.int64)
    for i in range(N):
        idx[i] = N - 1 - i
    for r in range(N):
        row = idx[r]
        a[N + r] = a[row] + 1.0


@dace.program
def gather_after_a_caller_store(a: dace.float64[2 * N], k: dace.int64[1]):
    idx = np.empty((N,), dtype=np.int64)
    for i in range(N):
        idx[i] = N - 1 - i
    idx[0] = k[0]
    for r in range(N):
        row = idx[r]
        a[N + r] = a[row] + 1.0


@dace.program
def gather_through_caller_index(idx: dace.int64[N], a: dace.float64[2 * N]):
    for r in range(N):
        row = idx[r]
        a[N + r] = a[row] + 1.0


def test_a_gather_from_the_lower_half_maps_under_a_derived_range():
    """``idx`` holds ``N - 1 - i``: the reads stay in ``a[0:N]``, apart from the stores into ``a[N:2N]``."""
    sdfg = parallelized(gather_reversed)
    assert "r" not in loop_variables(sdfg)
    assert any("idx in [0, N - 1]" in n for n in fact_notes(sdfg))
    a = np.arange(20, dtype=np.float64)
    ref = a.copy()
    ref[10:] = a[9::-1] + 1.0
    sdfg(a=a, N=10)
    assert np.array_equal(a, ref)


def test_a_gather_through_a_caller_store_stays_sequential():
    """``idx[0]`` is the caller's: it may name an element of ``a[N:2N]`` another iteration stores."""
    sdfg = parallelized(gather_after_a_caller_store)
    assert "r" in loop_variables(sdfg)


def test_a_declared_range_maps_a_gather_through_a_caller_index():
    sdfg = gather_through_caller_index.to_sdfg(simplify=True)
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "r" in loop_variables(sdfg)
    sdfg = gather_through_caller_index.to_sdfg(simplify=True)
    sdfg.add_premise("idx", P.BOUNDED(low=0, high="N - 1"))
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "r" not in loop_variables(sdfg)
    assert any("idx in [0, N - 1] (declared)" in n for n in fact_notes(sdfg))


def test_a_guard_bound_to_a_parsed_conjunction_substitutes():
    """A store's guard is a sympy ``And``; a name in it the loop assigns a parsed condition (DaCe's ``AND``) is
    replaced by that condition. sympy's ``And`` refused DaCe's function with a ``TypeError`` (CloudSC from
    dace-fortran, a guard over ``zdqs`` and ``za``)."""
    from collections import Counter

    import sympy

    from dace import symbolic

    value = symbolic.pystr_to_symbolic("(z[i] <= -m) and (a[i, j] < 0.9)")
    b, i = symbolic.symbol("b"), symbolic.symbol("i")
    for guard in (sympy.And(b, i > 0), sympy.Not(b)):
        bound = array_facts.bound_expression(guard, {"b": value}, Counter({"b": 1}))
        assert bound is not None and "b" not in {str(s) for s in bound.free_symbols}, bound


# Reproducer: cloudsc_monolith_structure_test, TypeError '<' between str and None in nonnegative_containers (CI 12-12)
def test_an_order_out_of_a_nested_sdfg_is_no_container_to_prove():
    """An ordering edge out of a nested SDFG has no connector; taken as a store it put ``None`` among the names."""
    inner = dace.SDFG("token_inner")
    inner.add_array("o", [1], dace.float64)
    body = inner.add_state()
    body.add_edge(body.add_tasklet("t", {}, {"x"}, "x = 1.0"), "x", body.add_write("o"), None, dace.Memlet("o[0]"))
    sdfg = dace.SDFG("token_outer")
    sdfg.add_array("o", [1], dace.float64, transient=True)
    sdfg.add_array("p", [1], dace.float64)
    state = sdfg.add_state()
    nested = state.add_nested_sdfg(inner, {}, {"o": None})
    state.add_edge(nested, "o", state.add_write("o"), None, dace.Memlet("o[0]"))
    after = state.add_tasklet("after", {}, {"y"}, "y = 2.0")
    state.add_edge(after, "y", state.add_write("p"), None, dace.Memlet("p[0]"))
    state.add_order(nested, after)
    assert array_facts.nonnegative_containers(sdfg) == {"o"}


def stores_under_a_compared_flag(test: str, flag: str) -> tuple[dace.SDFG, LoopRegion]:
    """``for i: on = kind[i] == 1; if <test>: a[i] = 1; if kind[i + 1] == 1: a[i + 1] = 1``: where ``test`` holds for
    kind 1, iterations i and i + 1 both store a[i + 1]. ``on`` is a ``scalar``, a ``symbol`` an edge assigns, or such a
    symbol in a ``nested`` SDFG."""
    sdfg = dace.SDFG("stores_under_a_compared_flag")
    sdfg.add_symbol("N", dace.int64)
    owner = dace.SDFG("iteration") if flag == "nested" else sdfg
    for graph in {sdfg.name: sdfg, owner.name: owner}.values():
        graph.add_array("kind", [N + 1], dace.int64)
        graph.add_array("a", [N + 1], dace.float64)
    for name in (
        "kind_here",
        "kind_next",
        *([] if flag == "scalar" else ["on"]),
        *(["i", "N"] if flag == "nested" else []),
    ):
        if name not in owner.symbols:
            owner.add_symbol(name, dace.int64)
    loop = LoopRegion("rows", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = owner if flag == "nested" else loop
    last = body.add_state("compare", is_start_block=True)
    if flag == "scalar":
        sdfg.add_scalar("on", dace.int64, transient=True)
        compare = last.add_tasklet("compare", {"k"}, {"o"}, "o = k == 1")
        last.add_edge(last.add_read("kind"), None, compare, "k", dace.Memlet("kind[i]"))
        last.add_edge(compare, "o", last.add_write("on"), None, dace.Memlet("on[0]"))
    assignments = {"kind_here": "kind[i]", "kind_next": "kind[i + 1]"}
    if flag != "scalar":
        assignments["on"] = "kind[i] == 1"
    for label, condition, element in (("own", test, "i"), ("ahead", "kind_next == 1", "i + 1")):
        guard = ConditionalBlock(label)
        body.add_edge(last, guard, dace.InterstateEdge(assignments=assignments if label == "own" else {}))
        arm = ControlFlowRegion(f"{label}_arm")
        guard.add_branch(CodeBlock(condition), arm)
        state = arm.add_state(f"{label}_store", is_start_block=True)
        one = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
        state.add_edge(one, "o", state.add_write("a"), None, dace.Memlet(f"a[{element}]"))
        last = guard
    if flag == "nested":
        call = loop.add_state("call", is_start_block=True)
        node = call.add_nested_sdfg(owner, {"kind"}, {"a"}, {"i": "i", "N": "N"})
        call.add_edge(call.add_read("kind"), None, node, "kind", dace.Memlet("kind[0:N + 1]"))
        call.add_edge(node, "a", call.add_write("a"), None, dace.Memlet("a[0:N + 1]"))
    return sdfg, loop


# Reproducer: ``on == 1`` with ``on = kind[i] == 1`` became ``Eq(Eq(kind[i], 1), 1)``, which sympy folds to False. The
# term left the ``or``, and the two stores counted as exclusive
@pytest.mark.parametrize("flag", ["scalar", "symbol", "nested"])
@pytest.mark.parametrize("term", ["on", "on == 1", "on != 0", "on > 0"])
def test_a_store_under_a_flag_compared_with_a_number_still_counts(term: str, flag: str):
    sdfg, loop = stores_under_a_compared_flag(f"{term} or kind_here == 5", flag)
    sdfg.validate()
    assert array_facts.conflict_free_under_facts(sdfg, loop, "a") is None


@pytest.mark.parametrize("flag", ["scalar", "symbol", "nested"])
@pytest.mark.parametrize("term", ["not on", "on == 0", "on != 1"])
def test_a_flag_compared_with_a_number_parts_the_stores_it_excludes(term: str, flag: str):
    sdfg, loop = stores_under_a_compared_flag(term, flag)
    sdfg.validate()
    assert array_facts.conflict_free_under_facts(sdfg, loop, "a") is not None


def store_at_a_computed_scalar(defect: str | None = None) -> tuple[dace.SDFG, LoopRegion]:
    """``for r: s = perm[r] - 1; j = s + 1; out[j] = val[r]``, ``s`` a transient scalar a tasklet writes and ``perm`` a
    declared permutation. ``defect`` breaks one condition for reading ``s`` as ``perm[r] - 1`` at the store."""
    sdfg = dace.SDFG(f"computed_scalar_{(defect or 'none').replace(' ', '_')}")
    sdfg.add_array("perm", [M], dace.int64)
    sdfg.add_array("val", [M], dace.float64)
    sdfg.add_array("out", [M], dace.float64)
    sdfg.add_scalar("s", dace.int32 if defect == "narrowed" else dace.int64, transient=True)
    for name in ("j", "k"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_premise("perm", P.PERMUTATION)
    loop = LoopRegion("scatter", "r < M", "r", "r = 0", "r = r + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop
    if defect == "tested before the write":
        tested = ConditionalBlock("tested")
        loop.add_node(tested, is_start_block=True)
        body = ControlFlowRegion("positive", sdfg=sdfg)
        tested.add_branch(CodeBlock("s > 0"), body)
    first = body.add_state("first", is_start_block=True)
    region = body
    if defect == "written on one path":
        branch = ConditionalBlock("branch")
        body.add_node(branch)
        region = ControlFlowRegion("then", sdfg=sdfg)
        branch.add_branch(CodeBlock("val[r] > 0.0"), region)
    load = region.add_state("load", is_start_block=region is not body)
    index = "k" if defect == "index assigned later" else "r"
    tasklet = load.add_tasklet("rank", {"p"}, {"o"}, "o = p - 1")
    load.add_edge(load.add_read("perm"), None, tasklet, "p", dace.Memlet(f"perm[{index}]"))
    load.add_edge(tasklet, "o", load.add_write("s"), None, dace.Memlet("s[0]"))
    last = body.add_state("last")
    if defect == "written twice":
        again = last.add_tasklet("again", {}, {"o"}, "o = 0")
        last.add_edge(again, "o", last.add_write("s"), None, dace.Memlet("s[0]"))
    if defect == "table rewritten":
        reset = last.add_tasklet("reset", {}, {"o"}, "o = 0")
        last.add_edge(reset, "o", last.add_write("perm"), None, dace.Memlet("perm[r]"))
    store = body.add_state("store")
    copy = store.add_tasklet("copy", {"v"}, {"o"}, "o = v")
    store.add_edge(store.add_read("val"), None, copy, "v", dace.Memlet("val[r]"))
    store.add_edge(copy, "o", store.add_write("out"), None, dace.Memlet("out[j]"))
    read = {"j": "s + 1"}
    early, late = (read, {}) if defect == "read before the write" else ({}, read)
    if defect == "index assigned later":
        late = {**late, "k": "r"}
    written = load if region is body else branch
    body.add_edge(first, written, dace.InterstateEdge(assignments=early))
    body.add_edge(written, last, dace.InterstateEdge())
    body.add_edge(last, store, dace.InterstateEdge(assignments=late))
    return sdfg, loop


# Reproducer: s123_d_single kept its loop, the counter's scan read through a scalar a tasklet writes (LLR tsvc_2_s123)
def test_a_store_at_a_scalar_a_tasklet_computes_from_a_permutation_maps():
    sdfg, loop = store_at_a_computed_scalar()
    sdfg.validate()
    assert array_facts.conflict_free_under_facts(sdfg, loop, "out")
    ParallelizeLoops().apply_pass(sdfg, {})
    assert "r" not in loop_variables(sdfg)
    perm = np.random.default_rng(7).permutation(30).astype(np.int64)
    val, out = np.arange(30, dtype=np.float64) + 1, np.zeros(30)
    sdfg(perm=perm, val=val, out=out, M=30)
    expected = np.zeros(30)
    expected[perm] = val
    assert np.array_equal(out, expected)


@pytest.mark.parametrize(
    "defect",
    [
        "read before the write",
        "tested before the write",
        "written on one path",
        "written twice",
        "index assigned later",
        "table rewritten",
        "narrowed",
    ],
)
def test_a_scalar_that_may_hold_another_value_at_its_use_is_not_read_through(defect: str):
    sdfg, loop = store_at_a_computed_scalar(defect)
    sdfg.validate()
    assert array_facts.conflict_free_under_facts(sdfg, loop, "out") is None


def overlapping_inner_loop_scatter() -> tuple[dace.SDFG, LoopRegion]:
    """``for ky in 0:K: map b in 0:B: for i in 0:H: out[b, i + ky] += val[b, i]`` (convt2d shape).

    Iterations of ``ky`` update overlapping rows of ``out`` as the inner loop ``i`` sweeps ``0:H``.
    """
    b_sym, h_sym, k_sym = dace.symbol("B"), dace.symbol("H"), dace.symbol("K")
    sdfg = dace.SDFG("overlapping_inner_loop_scatter")
    sdfg.add_symbol("B", dace.int64)
    sdfg.add_symbol("H", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("val", [b_sym, h_sym], dace.float64)
    sdfg.add_array("out", [b_sym, h_sym + k_sym - 1], dace.float64)

    loop = LoopRegion("outer_ky", "ky < K", "ky", "ky = 0", "ky = ky + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)

    inner_sdfg = dace.SDFG("inner_body")
    inner_sdfg.add_symbol("B", dace.int64)
    inner_sdfg.add_symbol("H", dace.int64)
    inner_sdfg.add_symbol("K", dace.int64)
    inner_sdfg.add_symbol("b", dace.int64)
    inner_sdfg.add_symbol("ky", dace.int64)
    inner_sdfg.add_array("val", [b_sym, h_sym], dace.float64)
    inner_sdfg.add_array("out", [b_sym, h_sym + k_sym - 1], dace.float64)
    inner_loop = LoopRegion("inner_i", "i < H", "i", "i = 0", "i = i + 1")
    inner_sdfg.add_node(inner_loop, is_start_block=True)
    inner_state = inner_loop.add_state("add", is_start_block=True)
    tasklet = inner_state.add_tasklet("add", {"a", "v"}, {"o"}, "o = a + v")
    inner_state.add_edge(inner_state.add_read("out"), None, tasklet, "a", dace.Memlet("out[b, i + ky]"))
    inner_state.add_edge(inner_state.add_read("val"), None, tasklet, "v", dace.Memlet("val[b, i]"))
    inner_state.add_edge(tasklet, "o", inner_state.add_write("out"), None, dace.Memlet("out[b, i + ky]"))

    entry, exit_node = state.add_map("batches", {"b": "0:B"})
    ns = state.add_nested_sdfg(
        inner_sdfg,
        {"val", "out"},
        {"out"},
        symbol_mapping={"B": "B", "H": "H", "K": "K", "b": "b", "ky": "ky"},
    )
    state.add_memlet_path(state.add_read("val"), entry, ns, dst_conn="val", memlet=dace.Memlet("val[b, 0:H]"))
    state.add_memlet_path(state.add_read("out"), entry, ns, dst_conn="out", memlet=dace.Memlet("out[b, ky:ky + H]"))
    state.add_memlet_path(
        ns, exit_node, state.add_write("out"), src_conn="out", memlet=dace.Memlet("out[b, ky:ky + H]")
    )
    return sdfg, loop


def test_an_inner_loop_index_added_to_the_outer_iterator_is_not_proven_conflict_free():
    # Reproducer (convt2d_maxpool_htanh_mean_tanh): exact_accesses left inner loop variables unresolved,
    # so conflict_free_under_facts treated them as loop-invariant constants and lifted ``ky`` without a WCR.
    sdfg, loop = overlapping_inner_loop_scatter()
    sdfg.validate()
    assert array_facts.conflict_free_under_facts(sdfg, loop, "out") is None

    ParallelizeLoops().apply_pass(sdfg, {})
    sdfg.validate()
    if "ky" not in loop_variables(sdfg):
        # If lifted by reduce_accumulations, every map exit writing ``out`` must carry a WCR.
        wcr_writes = [
            edge.data.wcr
            for sd in sdfg.all_sdfgs_recursive()
            for st in sd.states()
            for edge in st.edges()
            if isinstance(edge.src, dace.nodes.MapExit) and edge.data.data == "out"
        ]
        assert wcr_writes and all(wcr is not None for wcr in wcr_writes)

    rng = np.random.default_rng(11)
    b_val, h_val, k_val = 4, 12, 3
    val = rng.standard_normal((b_val, h_val))
    out = np.zeros((b_val, h_val + k_val - 1))
    sdfg(val=val, out=out, B=b_val, H=h_val, K=k_val)
    expected = np.zeros_like(out)
    for ky in range(k_val):
        expected[:, ky : ky + h_val] += val
    assert np.allclose(out, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))


def test_a_running_sum_a_condition_reads_is_not_conflict_free():
    sdfg = dace.SDFG("running_sum_condition")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("b", [8], dace.float64)
    sdfg.add_scalar("acc", dace.float64, transient=True)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    large = ConditionalBlock("large")
    loop.add_node(large, is_start_block=True)
    branch = ControlFlowRegion("then", sdfg=sdfg)
    large.add_branch(CodeBlock("acc > 3"), branch)
    state = branch.add_state("flag", is_start_block=True)
    flag = state.add_tasklet("flag", set(), {"y"}, "y = 1")
    state.add_edge(flag, "y", state.add_write("b"), None, dace.Memlet("b[i]"))
    state = loop.add_state_after(large, "sum")
    add = state.add_tasklet("add", {"x"}, {"y"}, "y = x")
    state.add_edge(state.add_read("a"), None, add, "x", dace.Memlet("a[i]"))
    state.add_edge(add, "y", state.add_write("acc"), None, dace.Memlet("acc[0]", wcr="lambda p, q: p + q"))
    sdfg.validate()

    assert array_facts.conflict_free_under_facts(sdfg, loop, "acc", True) is None
