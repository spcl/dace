# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the CPU specialization ChunkAntiDependence (snapshot -> per-chunk seam buffer).

The canonical input is what ``BreakAntiDependence`` + ``LoopToMap`` leave behind: a window
snapshot copy plus a fully parallel map reading it at ``[i + 1]``.
"""

import contextlib
import os
import re

import numpy as np
import pytest
import sympy

import dace
from dace import dtypes
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.passes.break_anti_dependence import BreakAntiDependence
from dace.transformation.passes.canonicalize.normalization.normalize_integer_division import NormalizeIntegerDivision
from dace.transformation.passes.canonicalize.premises.assume_symbol_constraints import AssumeSymbolConstraints
from dace.transformation.passes.cpu_specialization.chunk_anti_dependence import ChunkAntiDependence

N = dace.symbol("N")

#: A compile-time-constant extent, short enough that the default chunk size would leave one chunk.
FIXED = 300


@dace.program
def _shift(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N - 1):
        a[i] = a[i + 1] + b[i]


@dace.program
def _shift_two(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N - 2):
        a[i] = a[i + 2] + b[i]


@dace.program
def _shift_three(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N - 3):
        a[i] = a[i + 3] + b[i]


K = dace.symbol("K")


@dace.program
def _shift_sym(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N - K):
        a[i] = a[i + K] + b[i]


@dace.program
def _shift_fixed(a: dace.float64[FIXED], b: dace.float64[FIXED]):
    for i in range(FIXED - 1):
        a[i] = a[i + 1] + b[i]


def _canonical(prog):
    """The device-neutral snapshot form: broken anti-dependence, mapped, states fused."""
    sdfg = prog.to_sdfg(simplify=True)
    BreakAntiDependence().apply_pass(sdfg, {})
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        sdfg.apply_transformations_repeated(LoopToMap)
        sdfg.simplify()
    return sdfg


def _copies_into(sdfg, suffix):
    return [
        e.data
        for st in sdfg.states()
        for e in st.edges()
        if isinstance(e.dst, nodes.AccessNode)
        and e.dst.data.endswith(suffix)
        and e.data is not None
        and not e.data.is_empty()
    ]


def _snapshot_copies(sdfg):
    return _copies_into(sdfg, "_antidep_snap")


def _seam_copies(sdfg):
    return _copies_into(sdfg, "_antidep_seam")


def _seam_buffer(sdfg):
    (name,) = [n for n in sdfg.arrays if n.endswith("_antidep_seam")]
    return sdfg.arrays[name]


def _chunk_maps(sdfg):
    """Every outer chunk map ``_tile`` introduced -- the body's and the seam iterations'."""
    return [
        n.map
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.params[0].startswith("antidep_chunk")
    ]


def _chunk_bodies(sdfg):
    """Per chunk map, what its scope holds: the ``LoopRegion`` labels, and the inner map params."""
    bodies = []
    for state in sdfg.states():
        for node in state.nodes():
            if not (isinstance(node, nodes.MapEntry) and node.map.params[0].startswith("antidep_chunk")):
                continue
            scope = state.scope_subgraph(node, include_entry=False, include_exit=False)
            loops = sorted(
                region.label
                for inner in scope.nodes()
                if isinstance(inner, nodes.NestedSDFG)
                for region in inner.sdfg.all_control_flow_regions(recursive=True)
                if isinstance(region, LoopRegion)
            )
            maps = sorted(n.map.params[0] for n in scope.nodes() if isinstance(n, nodes.MapEntry))
            bodies.append((loops, maps))
    return sorted(bodies)


def _ref_shift(a, b):
    out = a.copy()
    for i in range(len(a) - 1):
        out[i] = out[i + 1] + b[i]
    return out


# Reproducer: Make the in-chunk sweep a loop, since a map claims a parallelism it does not have (1a0b5661f1)
def test_the_in_chunk_sweep_is_a_loop_and_not_a_map():
    """A Map asserts that its iterations carry NO dependence. The in-chunk sweep carries one.

    Iteration ``i`` reads ``a[i + 1]``, which iteration ``i + 1`` overwrites, so reading the LIVE
    array inside a chunk is legal only in order -- which is the whole trade this pass makes. A
    ``Sequential`` schedule does not say that; it is a lowering hint, and consumers are entitled to
    act on the parallelism claim anyway. The tile vectorizer did: it widened the sweep and sank the
    ``a[i + 1]`` load past the ``a[i]`` store, so seven lanes in eight read values the same tile had
    just overwritten. Only the CHUNKS are parallel, so only they are a map.
    """
    sdfg = _canonical(_shift)
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    bodies = _chunk_bodies(sdfg)
    assert len(bodies) == 2, f"the body and the seam iterations each keep their chunk map: {bodies}"
    sweeps = [(loops, maps) for loops, maps in bodies if loops]
    assert len(sweeps) == 1, f"exactly one chunk map holds the in-chunk sweep: {bodies}"
    assert len(sweeps[0][0]) == 1 and not sweeps[0][1], f"the sweep is a loop, not a map: {bodies}"


def test_the_rendered_sweep_says_it_is_sequential_on_purpose():
    """The sweep's order is the pass's own decision, so its rendering is ``sequential``, never ``unknown``: an
    ``unknown`` loop is the one an agent reading the form is told to try to parallelize."""
    from dace.transformation.passes.canonicalize.annotate_loop_kinds import AnnotateLoopKinds

    sdfg = _canonical(_shift)
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    AnnotateLoopKinds().apply_pass(sdfg, {})
    (sweep,) = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert sweep.pinned_sequential
    named = re.match(
        r"sequential -- in order within a chunk: iteration (\w+) reads a\[\1 \+ 1\] before iteration \1 \+ 1 overwrites"
        r" it \(write after read\);.* from (\w+), copied before any chunk starts$",
        sweep.specialization_hint,
    )
    assert named is not None and named.group(1) == sweep.loop_variable, sweep.specialization_hint
    assert named.group(2) in sdfg.arrays, sweep.specialization_hint


def test_chunk_rewrite_is_bit_exact():
    """Sequential order inside a chunk satisfies the read-ahead; only the seam needs the snapshot."""
    sdfg = _canonical(_shift)
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    n = 40
    rng = np.random.default_rng(31)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    got = a.copy()
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        sdfg(a=got, b=b.copy(), N=n)
    assert np.array_equal(got, _ref_shift(a, b))


def test_chunk_rewrite_is_bit_exact_when_the_chunk_size_does_not_divide():
    """The last chunk is short and its seam is the final read, which no boundary lands on."""
    sdfg = _canonical(_shift)
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1

    n = 33
    rng = np.random.default_rng(32)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    got = a.copy()
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        sdfg(a=got, b=b.copy(), N=n)
    assert np.array_equal(got, _ref_shift(a, b))


# Reproducer: Size the anti-dependence seam by the thread count instead of a fixed chunk (e6f2d46d2b)
def test_chunk_rewrite_copies_one_element_per_thread_plus_one():
    """The whole-window copy becomes a strided gather of one element per chunk, plus the trailing
    read. The point of the pass is the SIZE of that copy, so bind both symbols and count it."""
    sdfg = _canonical(_shift)
    before = _snapshot_copies(sdfg)
    assert len(before) == 1 and before[0].subset.num_elements() == dace.symbolic.pystr_to_symbolic("N - 1")

    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    after = _seam_copies(sdfg)
    assert len(after) == 2, "the strided gather and the trailing read"

    threads = 8
    binding = {"N": 1000, dace.symbolic.NUM_THREADS_SYMBOL: threads}
    total = int(dace.symbolic.evaluate(sum(m.subset.num_elements() for m in after), binding))
    assert total == threads + 1, total  # one boundary element per thread, not N - 1


def test_seam_buffer_is_compact():
    """The buffer is indexed by chunk, so it holds one slot per thread, not one per iteration."""
    sdfg = _canonical(_shift)
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1

    threads = 8
    binding = {"N": 1000, dace.symbolic.NUM_THREADS_SYMBOL: threads}
    (shape,) = _seam_buffer(sdfg).shape
    assert int(dace.symbolic.evaluate(shape, binding)) == threads + 1, shape
    assert not any(n.endswith("_antidep_snap") for n in sdfg.arrays), "the whole-window snapshot must be gone"

    # The gather is strided in the array and contiguous in the buffer; that pairing is the
    # whole point, and only ``other_subset`` expresses it.
    (strided,) = [m for m in _seam_copies(sdfg) if str(m.subset[0][2]) != "1"]
    assert str(strided.other_subset[0][2]) == "1"
    assert strided.subset.num_elements() == strided.other_subset.num_elements()


def test_seam_reads_are_chunk_indexed():
    """The prologue reads slot 0; every seam iteration indexes off the outer chunk parameter."""
    sdfg = _canonical(_shift)
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    (buf,) = [n for n in sdfg.arrays if n.endswith("_antidep_seam")]

    reads = {}
    for st in sdfg.states():
        for e in st.edges():
            if e.data is not None and e.data.data == buf and isinstance(e.dst, nodes.AccessNode):
                reads[st.label] = e.data.subset

    (pro,) = [s for lbl, s in reads.items() if lbl.endswith("_prologue")]
    assert pro.num_elements() == 1 and str(pro[0][0]) == "0"

    (tail,) = [s for lbl, s in reads.items() if lbl.endswith("_seam_iters")]
    free = {str(s) for s in tail.free_symbols}
    assert any(s.startswith("antidep_chunk") for s in free), free
    assert "i" not in free, "a seam slot must not be recomputed from the array index"


# Reproducer: Size the anti-dependence seam by the thread count instead of a fixed chunk (e6f2d46d2b)
def test_the_chunk_count_follows_the_thread_count():
    """The chunk stride is an even split of the extent over the threads, not a fixed size.

    Fixing the SIZE makes the seam grow with the array -- at a 4096-element chunk an XL extent of
    5.2e8 still buys 127,000 chunks and a 127,001-element copy. Fixing the COUNT at the thread
    count makes the seam thread-sized however long the array is: one boundary element per thread.
    """
    sdfg = _canonical(_shift_fixed)
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    maps = _chunk_maps(sdfg)
    assert maps, "the pass did not introduce a chunk map"
    for m in maps:
        stride = str(m.range[0][2])
        assert "int_ceil" in stride and dace.symbolic.NUM_THREADS_SYMBOL in stride, stride
        assert "ceil(" not in stride.replace("int_ceil(", ""), f"a raw ceiling truncates in C++: {stride}"


# Reproducer: Size the anti-dependence seam by the thread count instead of a fixed chunk (e6f2d46d2b)
def test_the_seam_holds_exactly_one_slot_per_thread_plus_one():
    """``__dace_num_threads + 1``: one boundary element per thread, plus the trailing read.

    The count is the whole point of the rewrite -- the pass exists to avoid copying the window --
    so the shape is asserted literally. It must also stay a plain sum: a nested rounding here is
    what previously reached C++ as ``ceil()`` around a truncating integer division.
    """
    sdfg = _canonical(_shift)
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    shape = _seam_buffer(sdfg).shape
    assert len(shape) == 1, shape
    expected = dace.symbolic.pystr_to_symbolic(f"{dace.symbolic.NUM_THREADS_SYMBOL} + 1")
    assert dace.symbolic.equal(shape[0], expected) is not False, f"{shape[0]} != {expected}"
    assert not sympy.sympify(shape[0]).find(sympy.ceiling), f"a raw ceiling survived: {shape[0]}"


def test_short_constant_extent_stays_bit_exact():
    """The shrunk chunk still lands its seams where the reads cross, at a size that does not divide."""
    sdfg = _canonical(_shift_fixed)
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    rng = np.random.default_rng(33)
    a, b = rng.standard_normal(FIXED), rng.standard_normal(FIXED)
    got = a.copy()
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        sdfg(a=got, b=b.copy())
    assert np.array_equal(got, _ref_shift(a, b))


def test_chunk_rewrite_never_matches_a_gpu_scheduled_map():
    """Chunking bakes in CPU scheduling; a GPU map keeps the device-neutral snapshot."""
    sdfg = _canonical(_shift)
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, nodes.MapEntry):
            n.map.schedule = dtypes.ScheduleType.GPU_Device
    assert ChunkAntiDependence().apply_pass(sdfg, {}) is None
    assert len(_snapshot_copies(sdfg)) == 1


@pytest.mark.parametrize("prog,offset", [(_shift_two, 2), (_shift_three, 3)])
def test_a_wider_read_ahead_offset_chunks_with_a_row_of_seam_cells(prog, offset):
    """``a[i] = a[i+D]``: the last ``D`` iterations of a chunk read the next chunk's first ``D`` cells, so the seam
    keeps a row of ``D`` per chunk. Sizes include a last chunk shorter than ``D`` and more chunks than threads."""
    sdfg = _canonical(prog)
    assert _snapshot_copies(sdfg), "the canonical snapshot form is the precondition"
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert not _snapshot_copies(sdfg)
    assert tuple(_seam_buffer(sdfg).shape)[1:] == (offset,)

    rng = np.random.default_rng(offset)
    for n in (offset + 1, offset + 2, 7, 40, 1001):
        a, b = rng.standard_normal(n), rng.standard_normal(n)
        want = a.copy()
        for i in range(n - offset):
            want[i] = want[i + offset] + b[i]
        got = a.copy()
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            sdfg(a=got, b=b.copy(), N=n)
        assert np.array_equal(got, want), n


def test_a_symbolic_read_ahead_chunks_with_a_symbolic_row_of_seam_cells():
    """``a[i] = a[i+K]`` with ``K`` a symbol: the seam row is ``K`` cells wide and ``K = 0`` (no dependence) leaves it
    empty. Sizes include ``K`` above the chunk size, a last chunk shorter than ``K``, and ``N <= K``."""
    sdfg = _canonical(_shift_sym)
    assert _snapshot_copies(sdfg), "the canonical snapshot form is the precondition"
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert not _snapshot_copies(sdfg)
    assert [str(s) for s in _seam_buffer(sdfg).shape[1:]] == ["K"]

    rng = np.random.default_rng(5)
    for n, k in ((40, 0), (40, 1), (40, 3), (7, 5), (1001, 2), (1001, 300), (5, 5), (3, 9)):
        a, b = rng.standard_normal(n), rng.standard_normal(n)
        want = a.copy()
        for i in range(n - k):
            want[i] = want[i + k] + b[i]
        got = a.copy()
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            sdfg(a=got, b=b.copy(), N=n, K=k)
        assert np.array_equal(got, want), (n, k)


def test_chunk_rewrite_is_idempotent():
    """After the rewrite no state holds a snapshot copy feeding a map, so nothing matches again."""
    sdfg = _canonical(_shift)
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    before = sdfg.hash_sdfg()
    assert ChunkAntiDependence().apply_pass(sdfg, {}) is None
    assert sdfg.hash_sdfg() == before


INC = dace.symbol("INC")


@dace.program
def strided_shift(a: dace.float64[N], b: dace.float64[N]):
    for i in range(0, N - 1, INC):
        a[i] = a[i + INC] + b[i]


def test_a_symbolic_stride_is_chunked_under_unit_stride_and_snapshotted_otherwise():
    """s175 steps by ``inc``: ``if (INC == 1)`` runs the chunked seam form, ``else`` the snapshot form, bit-exact."""
    sdfg = _canonical(strided_shift)
    assert ChunkAntiDependence().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    (guarded,) = [
        b
        for b in sdfg.all_control_flow_blocks()
        if isinstance(b, ConditionalBlock) and b.label.endswith("_unit_stride")
    ]
    assert [c.as_string.strip("() ") for c, region in guarded.branches if c is not None] == ["INC == 1"]
    assert _seam_buffer(sdfg) is not None, "the unit-stride arm holds the per-chunk seam"
    assert len(_snapshot_copies(sdfg)) == 1, "the strided arm keeps its whole-window snapshot"
    for n, inc in ((40, 1), (1000, 1), (41, 2), (1001, 5)):
        rng = np.random.default_rng(n + inc)
        a, b = rng.standard_normal(n), rng.standard_normal(n)
        want = a.copy()
        for i in range(0, n - 1, inc):
            want[i] = want[i + inc] + b[i]
        got = a.copy()
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            sdfg(a=got, b=b.copy(), N=n, INC=inc)
        assert np.array_equal(got, want), (n, inc)
    before = sdfg.hash_sdfg()
    assert ChunkAntiDependence().apply_pass(sdfg, {}) is None, "the strided arm is never versioned again"
    assert sdfg.hash_sdfg() == before


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_second_map_beside_the_snapshot_map_runs_once():
    """The rewrite runs the snapshot map's state three times; ``c += d`` beside it must still run once."""
    sdfg = _canonical(_shift)
    (state,) = [
        st
        for st in sdfg.states()
        for n in st.data_nodes()
        if n.data.endswith("_antidep_snap") and any(isinstance(e.dst, nodes.MapEntry) for e in st.out_edges(n))
    ]
    sdfg.add_array("c", [N], dace.float64)
    sdfg.add_array("d", [N], dace.float64)
    state.add_mapped_tasklet(
        "accumulate",
        {"j": "0:N"},
        {"x": dace.Memlet("c[j]"), "y": dace.Memlet("d[j]")},
        "z = x + y",
        {"z": dace.Memlet("c[j]")},
        external_edges=True,
    )
    ChunkAntiDependence().apply_pass(sdfg, {})
    sdfg.validate()

    n = 40
    rng = np.random.default_rng(23)
    a, b, c, d = (rng.standard_normal(n) for k in range(4))
    got_a, got_c = a.copy(), c.copy()
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        sdfg(a=got_a, b=b.copy(), c=got_c, d=d.copy(), N=n)
    assert np.array_equal(got_a, _ref_shift(a, b))
    assert np.array_equal(got_c, c + d)


if __name__ == "__main__":
    test_the_in_chunk_sweep_is_a_loop_and_not_a_map()
    test_the_rendered_sweep_says_it_is_sequential_on_purpose()
    test_chunk_rewrite_is_bit_exact()
    test_chunk_rewrite_is_bit_exact_when_the_chunk_size_does_not_divide()
    test_chunk_rewrite_copies_one_element_per_thread_plus_one()
    test_seam_buffer_is_compact()
    test_seam_reads_are_chunk_indexed()
    test_the_chunk_count_follows_the_thread_count()
    test_the_seam_holds_exactly_one_slot_per_thread_plus_one()
    test_short_constant_extent_stays_bit_exact()
    test_chunk_rewrite_never_matches_a_gpu_scheduled_map()
    test_a_wider_read_ahead_offset_chunks_with_a_row_of_seam_cells(_shift_two, 2)
    test_chunk_rewrite_is_idempotent()
    test_a_symbolic_stride_is_chunked_under_unit_stride_and_snapshotted_otherwise()
    test_a_second_map_beside_the_snapshot_map_runs_once()


@pytest.mark.parametrize("prog,offset", [(_shift, 1), (_shift_two, 2), (_shift_sym, 3)])
def test_the_full_pipeline_reaches_the_seam_rewrite(prog, offset):
    """Band placement is the point, so match through the real pipeline, not a hand-built graph.

    The pass used to run right after ``post_l2m`` on the argument that that band is the first to
    inline the map body and fuse the snapshot copy in. It is -- but not into the shape the matcher
    needs, and it matched nothing there. The fuse / collapse / terminal-``LoopToMap`` stages that
    follow are what put the copy and its consumer map in one state with the read spelled as a
    point, so the pass belongs in the CPU specialization stage, which runs after that whole
    pipeline. Asserting on the seam buffer here makes a future move that re-breaks the match fail
    loudly instead of quietly costing the traffic back. A wider and a symbolic read-ahead go through too: the chunk
    count of a ``D >= 2`` chunk is a division over a ``Max``, which the fork/join test after it has to reason about.
    """
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.cpu_specialization.pipeline import cpu_specialize

    sdfg = canonicalize(prog.to_sdfg(simplify=True), validate=True, validate_all=False, target="cpu")
    cpu_specialize(sdfg)
    assert [n for n in sdfg.arrays if n.endswith("_antidep_seam")], "ChunkAntiDependence did not fire"
    assert not _snapshot_copies(sdfg), "the whole-window snapshot copy survived the rewrite"
    # The prologue and seam states need no guard re-anchored, and no index is left a python ``//``: the CPU stage
    # needs no second run of either canonical hygiene pass
    assert AssumeSymbolConstraints().apply_pass(sdfg, {}) is None
    assert NormalizeIntegerDivision().apply_pass(sdfg, {}) is None

    n = 4096
    rng = np.random.default_rng(17)
    a = rng.random(n)
    b = rng.random(n)
    want = a.copy()
    for i in range(n - offset):
        want[i] = want[i + offset] + b[i]
    got = a.copy()
    sdfg(a=got, b=b, N=n, **({"K": offset} if prog is _shift_sym else {}))
    assert np.array_equal(got, want)


def test_chunk_stride_never_zero_and_tiny_n_safe():
    """Chunk stride is at least ``offset`` even for ``offset == 1`` and ``N == 2`` (1-iteration loop) or ``N <= K``."""
    from dace.transformation.passes.canonicalize.pipeline import canonicalize
    from dace.transformation.passes.cpu_specialization.chunk_anti_dependence import ChunkAntiDependence
    from dace.transformation.passes.cpu_specialization.pipeline import cpu_specialize

    stride = ChunkAntiDependence()._chunk_stride(0, 1)
    assert int(stride.subs({"__dace_num_threads": 4})) >= 1

    sdfg = canonicalize(_shift.to_sdfg(simplify=True), validate=True, validate_all=False, target="cpu")
    cpu_specialize(sdfg)
    for n in (0, 1, 2, 3, 7):
        rng = np.random.default_rng(19 + n)
        a = rng.random(max(n, 2))
        b = rng.random(max(n, 2))
        want = a.copy()
        for idx in range(max(0, n - 1)):
            want[idx] = want[idx + 1] + b[idx]
        got = a.copy()
        sdfg(a=got, b=b, N=n)
        assert np.array_equal(got, want)
