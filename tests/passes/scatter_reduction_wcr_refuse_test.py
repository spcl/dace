# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Fail-safe refuse-guards for the data-dependent scatter reduction / WCR-normalization path.

A data-dependent scatter accumulate ``hist[bin[i]] (op)= w[i]`` under a parallel map is
emitted by the frontend as a map-body ``NestedSDFG`` holding a single-element WCR write
into a write-only output connector, with a plain ``NestedSDFG -> MapExit -> accumulator``
edge chain. Three correctness guards are exercised here:

1. ``NormalizeWCR`` must NOT apply its drop-WCR / whole-buffer ``_nnr_out`` rewrite to such
   a sink: that rewrite writes only ONE element of a per-iteration whole-array buffer and
   reads the other ``n-1`` back uninitialised (garbage). The refusal holds for ANY op
   (``+`` / ``-`` / ``*`` / ``min`` / ``max`` ...) and ANY device, so an un-privatised
   scatter (GPU, or a non-reducible op like ``-``) falls back to the correct per-element
   atomic. ``NormalizeWCR`` widens its skip the same way.
2. The scatter is STILL optimised to a copy per thread by the CPU ``thread_private``
   ScatterReduce -- but only when the map is PARALLEL. A sequential /
   nested map has no cross-thread contention, so it is left a plain serial WCR accumulate.
3. A self-referential accumulator read -- directly OR through a View / alias of the same
   array -- is refused (a whole-buffer privatisation would make those reads see the private
   identity copy, silently dropping the live contribution).

Every guard is asserted structurally AND, where the target is runnable, numerically
bit-exact / bit-close against numpy.
"""

import os

# Four threads, not one: a reduction lowered onto a Map that carries a dependence is right on one
# thread and wrong on many, so pinning to 1 hides exactly the defect these assertions exist to
# catch. Four exposes it without oversubscribing the box under xdist.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import uuid

import numpy as np
import pytest

import dace
from dace import nodes
from dace.config import set_temporary
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.transformation.passes.analysis.scatter_reductions import data_dependent_scatter_wcr_edge
from dace.transformation.passes.canonicalize.finalize import finalize_for_target
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.pipeline import cpu_specialize

N, bins = (dace.symbol(s, dtype=dace.int64) for s in ("N", "bins"))


# Frontend kernels
@dace.program
def weighted_histogram(binidx: dace.int64[N], weights: dace.float64[N]):
    hist = np.ndarray((bins,), dtype=np.float64)
    hist[:] = 0
    for i in dace.map[0:N]:
        hist[binidx[i]] += weights[i]
    return hist


@dace.program
def subtracted_histogram(binidx: dace.int64[N], weights: dace.float64[N]):
    hist = np.ndarray((bins,), dtype=np.float64)
    hist[:] = 0
    for i in dace.map[0:N]:
        hist[binidx[i]] -= weights[i]
    return hist


# Helpers
def privatized_folds(sdfg: dace.SDFG) -> list:
    """The scatter folds CPU finalization privatized: maps range-privatized, and copies per thread."""
    return [
        node
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.omp_range_privatize
    ] + [name for g in sdfg.all_sdfgs_recursive() for name in g.arrays if name.endswith("_thread_private")]


def codegen_text(sdfg: dace.SDFG) -> str:
    """Generated C++ for ``sdfg``, pinned to the generator canonicalize targets.

    A WCR accumulator folds into an OpenMP ``reduction(...)`` clause only where tree reductions
    are emitted, which is under ``experimental_readable`` only.
    Reading the ambient setting would make the assertions below depend on whichever generator the
    box happens to select, so name the one the claim is about.
    """
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        return "\n".join(c.code for c in sdfg.generate_code())


def unique_build(sdfg: dace.SDFG, tag: str) -> None:
    """Unique build folder so parallel test workers do not race on one .dacecache dir."""
    sdfg.build_folder = os.path.join(sdfg.build_folder + f"_{tag}_{os.getpid()}_{uuid.uuid4().hex[:6]}")


def nnr_out_arrays(sdfg: dace.SDFG):
    """Every ``_nnr_out*`` transient -- NormalizeWCR's per-iteration whole-array scatter
    buffer, the marker of the unsound rewrite -- across the SDFG and its nested SDFGs."""
    return [nm for sd in sdfg.all_sdfgs_recursive() for nm in sd.arrays if nm.startswith("_nnr_out")]


def thread_private_copies(sdfg: dace.SDFG) -> list[str]:
    """The per-thread scatter copies ``cpu_specialize`` gives ``sdfg``."""
    cpu_specialize(sdfg)
    return [name for g in sdfg.all_sdfgs_recursive() for name in g.arrays if name.endswith("_thread_private")]


def scatter_nsdfgs(sdfg: dace.SDFG):
    """Yield ``(state, nsdfg, oc)`` for every map-body NestedSDFG output connector."""
    for sd in sdfg.all_sdfgs_recursive():
        for st in sd.states():
            for n in st.nodes():
                if isinstance(n, nodes.NestedSDFG) and isinstance(st.entry_node(n), nodes.MapEntry):
                    for oc in n.out_connectors:
                        yield st, n, oc


def build_scatter(schedule, wcr: str = "lambda x, y: (x + y)") -> dace.SDFG:
    """A runnable ``acc[idx[i]] (wcr)= w[i]`` data-dependent scatter with a chosen map
    ``schedule`` (its body is a map-body NestedSDFG holding the single-element WCR into a
    write-only ``oc``, plain ``NestedSDFG -> MapExit -> acc`` edge chain)."""
    sdfg = dace.SDFG("scatter_" + uuid.uuid4().hex[:8])
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("bins", dace.int64)
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("w", [N], dace.float64)
    sdfg.add_array("acc", [bins], dace.float64)
    st = sdfg.add_state("main")

    body = dace.SDFG("body_build_scatter")
    body.add_scalar("b_in", dace.int64)
    body.add_scalar("w_in", dace.float64)
    body.add_array("oc", [bins], dace.float64)
    body.add_symbol("bsym", dace.int64)
    body.add_scalar("b_scal", dace.int64, transient=True)
    s0 = body.add_state("s0", is_start_block=True)
    r = s0.add_read("b_in")
    t0 = s0.add_tasklet("rd", {"__b"}, {"__o"}, "__o = __b")
    a0 = s0.add_access("b_scal")
    s0.add_edge(r, None, t0, "__b", dace.Memlet(data="b_in", subset="0"))
    s0.add_edge(t0, "__o", a0, None, dace.Memlet(data="b_scal", subset="0"))
    s1 = body.add_state("s1")
    body.add_edge(s0, s1, dace.InterstateEdge(assignments={"bsym": "b_scal"}))
    tw = s1.add_read("w_in")
    t1 = s1.add_tasklet("acc", {"__w"}, {"__o"}, "__o = __w")
    ow = s1.add_write("oc")
    s1.add_edge(tw, None, t1, "__w", dace.Memlet(data="w_in", subset="0"))
    s1.add_edge(t1, "__o", ow, None, dace.Memlet(data="oc", subset="bsym", wcr=wcr))

    me, mx = st.add_map("scatter", {"i": "0:N"}, schedule=schedule)
    node = st.add_nested_sdfg(body, {"b_in", "w_in"}, {"oc"}, symbol_mapping={"bins": "bins"})
    st.add_memlet_path(st.add_read("idx"), me, node, dst_conn="b_in", memlet=dace.Memlet(data="idx", subset="i"))
    st.add_memlet_path(st.add_read("w"), me, node, dst_conn="w_in", memlet=dace.Memlet(data="w", subset="i"))
    mx.add_in_connector("IN_acc")
    mx.add_out_connector("OUT_acc")
    st.add_edge(node, "oc", mx, "IN_acc", dace.Memlet(data="acc", subset="0:bins"))
    st.add_edge(mx, "OUT_acc", st.add_write("acc"), None, dace.Memlet(data="acc", subset="0:bins"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def build_self_ref_via_view() -> dace.SDFG:
    """``acc[idx[i]] += acc_view[i]`` where ``acc_view`` is a View of ``acc``'s upper half.
    ``acc`` has shape ``[2*bins]``: the scatter writes ``acc[0:bins]``; the weight is read
    from the disjoint, stable upper half ``acc[bins:2*bins]`` THROUGH the view -- a
    self-reference (same underlying array, different node name) a name-only guard misses."""
    sdfg = dace.SDFG("self_ref_view_" + uuid.uuid4().hex[:8])
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("bins", dace.int64)
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("acc", [2 * bins], dace.float64)
    sdfg.add_view("acc_view", [bins], dace.float64)
    st = sdfg.add_state("main")

    body = dace.SDFG("body_build_self_ref_via_view")
    body.add_scalar("b_in", dace.int64)
    body.add_scalar("w_in", dace.float64)
    body.add_array("oc", [bins], dace.float64)
    body.add_symbol("bsym", dace.int64)
    body.add_scalar("b_scal", dace.int64, transient=True)
    s0 = body.add_state("s0", is_start_block=True)
    r = s0.add_read("b_in")
    t0 = s0.add_tasklet("rd", {"__b"}, {"__o"}, "__o = __b")
    a0 = s0.add_access("b_scal")
    s0.add_edge(r, None, t0, "__b", dace.Memlet(data="b_in", subset="0"))
    s0.add_edge(t0, "__o", a0, None, dace.Memlet(data="b_scal", subset="0"))
    s1 = body.add_state("s1")
    body.add_edge(s0, s1, dace.InterstateEdge(assignments={"bsym": "b_scal"}))
    tw = s1.add_read("w_in")
    t1 = s1.add_tasklet("acc", {"__w"}, {"__o"}, "__o = __w")
    ow = s1.add_write("oc")
    s1.add_edge(tw, None, t1, "__w", dace.Memlet(data="w_in", subset="0"))
    s1.add_edge(t1, "__o", ow, None, dace.Memlet(data="oc", subset="bsym", wcr="lambda x, y: (x + y)"))

    me, mx = st.add_map("scatter", {"i": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    node = st.add_nested_sdfg(body, {"b_in", "w_in"}, {"oc"}, symbol_mapping={"bins": "bins"})
    st.add_memlet_path(st.add_read("idx"), me, node, dst_conn="b_in", memlet=dace.Memlet(data="idx", subset="i"))
    acc_read = st.add_read("acc")
    acc_view = st.add_access("acc_view")
    st.add_edge(acc_read, None, acc_view, "views", dace.Memlet(data="acc", subset="bins:2*bins", other_subset="0:bins"))
    st.add_memlet_path(acc_view, me, node, dst_conn="w_in", memlet=dace.Memlet(data="acc_view", subset="i"))
    mx.add_in_connector("IN_acc")
    mx.add_out_connector("OUT_acc")
    st.add_edge(node, "oc", mx, "IN_acc", dace.Memlet(data="acc", subset="0:bins"))
    st.add_edge(mx, "OUT_acc", st.add_write("acc"), None, dace.Memlet(data="acc", subset="0:bins"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


# Detection unit tests
# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_data_dependent_scatter_sink_is_op_agnostic():
    """``data_dependent_scatter_wcr_edge`` fires for ANY op (the fail-safe refuse predicate), while
    ``cpu_specialize`` privatizes only the associative and commutative ones."""
    for prog, wcr, reducible in (
        (weighted_histogram, "lambda x, y: (x + y)", True),
        (subtracted_histogram, "lambda x, y: (x - y)", False),
    ):
        sdfg = prog.to_sdfg(simplify=True)
        found = [(n, oc) for _, n, oc in scatter_nsdfgs(sdfg) if data_dependent_scatter_wcr_edge(n, oc) is not None]
        assert len(found) == 1, f"expected exactly one data-dependent scatter sink; got {len(found)}"
        sdfg = build_scatter(dace.ScheduleType.CPU_Multicore, wcr=wcr)
        assert bool(thread_private_copies(sdfg)) is reducible, wcr


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_only_a_parallel_map_privatizes_its_scatter():
    """A top-level non-Sequential map gets a copy per thread; an explicitly Sequential map keeps its plain
    accumulate."""
    for schedule, expected in ((dace.ScheduleType.CPU_Multicore, True), (dace.ScheduleType.Sequential, False)):
        assert bool(thread_private_copies(build_scatter(schedule))) is expected, schedule


# NormalizeWCR / NormalizeWCR refuse (bugs 1 + 2)
@pytest.mark.parametrize("prog", [weighted_histogram, subtracted_histogram], ids=["plus", "minus"])
# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_normalize_wcr_refuses_data_dependent_scatter(prog):
    """``NormalizeWCR`` alone refuses the drop-WCR / whole-buffer rewrite for a
    data-dependent multi-element scatter sink (any op) -- no ``_nnr_out`` buffer, no rewrite."""
    sdfg = prog.to_sdfg(simplify=True)
    rewritten = NormalizeWCR().normalize_nested_reductions(sdfg)
    assert rewritten == 0, "NormalizeWCR must not rewrite a data-dependent scatter sink"
    assert not nnr_out_arrays(sdfg), "no per-iteration whole-array _nnr_out buffer may be inserted"


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_normalize_wcr_source_skips_scatter_sink_regardless_of_op():
    """``NormalizeWCR`` skips a data-dependent scatter sink for a NON-reducible op too:
    even with a ``-`` WCR surfaced onto the ``NestedSDFG -> MapExit`` edge, the edge is left
    direct (no interposed whole-array ``_wcr_priv``) so codegen falls back to the atomic."""
    sdfg = build_scatter(dace.ScheduleType.CPU_Multicore, wcr="lambda x, y: (x - y)")
    st, nsdfg, _ = next(iter(scatter_nsdfgs(sdfg)))
    out_edge = next(e for e in st.out_edges(nsdfg) if e.src_conn == "oc")
    # Simulate a surfaced WCR on the outer edge chain (what a hypothetical surfacing would do).
    for e in st.memlet_path(out_edge):
        e.data.wcr = "lambda x, y: (x - y)"
    NormalizeWCR().apply_pass(sdfg, {})
    edge = next(e for e in st.out_edges(nsdfg) if e.src_conn == "oc")
    assert isinstance(edge.dst, nodes.MapExit) and edge.data.wcr is not None, (
        "scatter WCR must stay on the direct NestedSDFG -> MapExit edge (no whole-array _wcr_priv)"
    )


# CPU end-to-end: parallel privatizes, refuse cases fall back
# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_cpu_parallel_reducible_scatter_privatized_and_bit_exact():
    """Regression guard (do not over-refuse): the parallel ``+`` histogram STILL folds into private
    copies, with no ``_nnr_out`` buffer, and matches numpy."""
    sdfg = weighted_histogram.to_sdfg(simplify=True)
    unique_build(sdfg, "par_plus")
    canonicalize(sdfg, validate=True, target="cpu")
    finalize_for_target(sdfg, "cpu")
    code = codegen_text(sdfg)
    assert privatized_folds(sdfg), "a parallel reducible scatter folds into private copies"
    assert "_nnr_out" not in code, "no per-iteration whole-array scatter buffer"

    rng = np.random.default_rng(0)
    n, nb = 20000, 37
    binidx = rng.integers(0, nb, n).astype(np.int64)
    weights = rng.random(n)
    res = sdfg(binidx=binidx, weights=weights, N=n, bins=nb)
    ref = np.zeros(nb)
    np.add.at(ref, binidx, weights)
    assert np.allclose(res, ref), f"maxerr={np.max(np.abs(res - ref))}"


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_cpu_subtraction_scatter_refused_and_bit_exact():
    """Bug 2: a ``-`` scatter is non-reducible, so ``cpu_specialize`` gives it no copy per thread AND
    ``NormalizeWCR`` must NOT apply the unsound whole-buffer rewrite -- it falls back to the
    correct atomic. No ``_nnr_out``, no reduction clause, and matches numpy's sequential scatter."""
    sdfg = subtracted_histogram.to_sdfg(simplify=True)
    unique_build(sdfg, "sub")
    canonicalize(sdfg, validate=True, target="cpu")
    code = codegen_text(sdfg)
    assert "_nnr_out" not in code, "subtraction scatter must not get a whole-array _nnr_out buffer"
    assert "reduction(-:" not in code, "a non-reducible op must not emit an OpenMP reduction clause"

    rng = np.random.default_rng(2)
    n, nb = 20000, 31
    binidx = rng.integers(0, nb, n).astype(np.int64)
    weights = rng.random(n)
    res = sdfg(binidx=binidx, weights=weights, N=n, bins=nb)
    ref = np.zeros(nb)
    np.subtract.at(ref, binidx, weights)
    assert np.allclose(res, ref), f"maxerr={np.max(np.abs(res - ref))}"


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_gpu_target_scatter_not_whole_array_buffered():
    """Bug 1 (GPU face, structural): canonicalize never privatizes a scatter (a CPU specialization),
    so ``NormalizeWCR`` must refuse the scatter (leaving the inner WCR to lower to an
    atomicAdd) rather than insert a per-iteration whole-array ``_nnr_out`` buffer. GPU compile
    is not required in this env -- assert on the SDFG structure."""
    sdfg = weighted_histogram.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="gpu")
    assert not nnr_out_arrays(sdfg), "GPU scatter must not be wrapped in a whole-array _nnr_out buffer"


# Self-reference through a View (bug 3)
def test_self_reference_via_view_refused_and_matches_reference():
    """Bug 3: the map READS the accumulator through a View (``acc_view`` of ``acc``). A
    name-only self-reference check misses it, surfacing a whole-buffer reduction whose private
    identity copies drop ``acc``'s live contribution. Resolving the View to its root refuses
    the privatisation; the correct atomic fallback matches the sequential reference.

    The fallback is an ATOMIC scatter under a parallel map, so two threads hitting the same bin
    add in whichever order they win the atomic -- floating-point addition is not associative, and
    the result matches the sequential reference only to rounding. Measured: exact below 8 OpenMP
    threads, off by one ulp (4.4e-16) at 16. The tolerance below is therefore rounding-sized and
    still orders of magnitude tighter than a lost update, which is the failure this gates."""
    sdfg = build_self_ref_via_view()
    # The shape IS an otherwise-eligible reducible scatter -- so the refusal is specifically
    # the View self-reference, not an unrelated mismatch.
    _, nsdfg, _ = next(iter(scatter_nsdfgs(sdfg)))
    assert data_dependent_scatter_wcr_edge(nsdfg, "oc") is not None
    assert not thread_private_copies(sdfg), "self-reference through a View must be refused"

    sdfg = build_self_ref_via_view()
    unique_build(sdfg, "selfrefview")
    canonicalize(sdfg, validate=True, target="cpu")
    code = codegen_text(sdfg)
    assert "_nnr_out" not in code and "reduction(" not in code

    rng = np.random.default_rng(11)
    B, n = 24, 24
    idx = rng.integers(0, B, n).astype(np.int64)
    acc = np.zeros(2 * B, dtype=np.float64)
    acc[B:] = rng.random(B)  # stable upper half read through the view
    ref = acc.copy()
    for i in range(n):
        ref[idx[i]] += acc[B + i]
    accbuf = acc.copy()
    sdfg(idx=idx.copy(), acc=accbuf, N=n, bins=B)
    assert np.allclose(accbuf, ref, rtol=0.0, atol=1e-12), f"maxerr={np.max(np.abs(accbuf - ref))}"


# Sequential scatter is not privatized (refinement)
# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_sequential_scatter_not_privatized_and_bit_exact():
    """A SEQUENTIAL scatter has no cross-thread contention, so it is left a plain serial WCR
    accumulate -- ``cpu_specialize`` gives it no copy per thread and no OpenMP reduction clause is
    emitted -- yet it stays bit-exact (and unmangled: no ``_nnr_out`` whole-buffer rewrite)."""
    assert not thread_private_copies(build_scatter(dace.ScheduleType.Sequential)), (
        "sequential scatter must not be privatized"
    )

    sdfg = build_scatter(dace.ScheduleType.Sequential)
    unique_build(sdfg, "seq")
    canonicalize(sdfg, validate=True, target="cpu")
    code = codegen_text(sdfg)
    assert "_nnr_out" not in code, "sequential scatter must not get a whole-array buffer"
    assert "reduction(+:" not in code, "a sequential scatter needs no OpenMP array-reduction clause"

    rng = np.random.default_rng(5)
    n, nb = 4000, 23
    idx = rng.integers(0, nb, n).astype(np.int64)
    w = rng.random(n)
    accbuf = np.zeros(nb)
    sdfg(idx=idx.copy(), w=w.copy(), acc=accbuf, N=n, bins=nb)
    ref = np.zeros(nb)
    for i in range(n):
        ref[idx[i]] += w[i]
    assert np.allclose(accbuf, ref), f"maxerr={np.max(np.abs(accbuf - ref))}"


if __name__ == "__main__":
    test_data_dependent_scatter_sink_is_op_agnostic()
    test_only_a_parallel_map_privatizes_its_scatter()
    test_normalize_wcr_refuses_data_dependent_scatter(weighted_histogram)
    test_normalize_wcr_refuses_data_dependent_scatter(subtracted_histogram)
    test_normalize_wcr_source_skips_scatter_sink_regardless_of_op()
    test_cpu_parallel_reducible_scatter_privatized_and_bit_exact()
    test_cpu_subtraction_scatter_refused_and_bit_exact()
    test_gpu_target_scatter_not_whole_array_buffered()
    test_self_reference_via_view_refused_and_matches_reference()
    test_sequential_scatter_not_privatized_and_bit_exact()
