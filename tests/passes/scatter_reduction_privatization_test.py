# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the CPU ``thread_private`` ScatterReduce, the azimint-histogram scatter-reduction
privatization.

A data-dependent scatter accumulate ``hist[bin[i]] (+)= w[i]`` under a parallel map
must fold into private copies (a copy per thread, or the rows its chunk writes; an
uncontended accumulate, then one commit) instead of a contended
per-element atomic on a shared ``hist``, and must NOT lower to the per-iteration
whole-array private buffer that the generic WCR normalization would otherwise insert
(that path is both slow and -- for a straight-line scatter -- numerically wrong).

Covered:

* a float weighted histogram -- CPU finalization privatizes it with no per-iteration
  whole-array buffer / ``Accumulate_atomic``; result is ``np.allclose`` to
  ``np.add.at`` (float reassociation across threads, so not bit-identical);
* an integer count histogram -- bit-exact (integer ``+`` is associative);
* refuse cases (non-reducible operator, self-referential accumulator, per-element
  and scalar reductions) -- ``cpu_specialize`` gives them no copy per thread;
* the azimint_hist kernel end-to-end through ``canonicalize`` and CPU finalization -- bit-close to numpy
  and free of the per-iteration scatter buffer.
"""

import os

import numpy as np

import dace
from dace.config import set_temporary
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.pipeline import cpu_specialize
from dace.transformation.passes.finalize.finalize import finalize_for_target

N, bins, npt = (dace.symbol(s, dtype=dace.int64) for s in ("N", "bins", "npt"))

# Kernels


@dace.program
def weighted_histogram(binidx: dace.int64[N], weights: dace.float64[N]):
    hist = np.ndarray((bins,), dtype=np.float64)
    hist[:] = 0
    for i in dace.map[0:N]:
        hist[binidx[i]] += weights[i]
    return hist


@dace.program
def count_histogram(binidx: dace.int64[N]):
    hist = np.ndarray((bins,), dtype=np.int64)
    hist[:] = 0
    for i in dace.map[0:N]:
        hist[binidx[i]] += 1
    return hist


def store_beside_fold() -> dace.SDFG:
    """``out[i] = 2 * weights[i]; out[N + i % bins] += weights[i]`` in one parallel map, each write with an exit
    connector of its own: on a shared one the WCR would not reach the edge that leaves the map."""
    sdfg = dace.SDFG("store_beside_fold")
    sdfg.add_array("weights", [N], dace.float64)
    sdfg.add_symbol(bins.name, dace.int64)
    sdfg.add_array("out", [N + bins], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("both", {"i": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    read, write = state.add_read("weights"), state.add_write("out")
    for label, code, target, wcr in (
        ("store", "o = 2.0 * w", "i", None),
        ("fold", "o = w", "N + i % bins", "lambda x, y: x + y"),
    ):
        tasklet = state.add_tasklet(label, {"w"}, {"o"}, code)
        state.add_memlet_path(read, entry, tasklet, dst_conn="w", memlet=dace.Memlet("weights[i]"))
        exit_node.add_in_connector(f"IN_{label}")
        exit_node.add_out_connector(f"OUT_{label}")
        state.add_edge(tasklet, "o", exit_node, f"IN_{label}", dace.Memlet(data="out", subset=target, wcr=wcr))
        state.add_edge(
            exit_node, f"OUT_{label}", write, None, dace.Memlet(data="out", subset="0:N + bins", wcr=wcr, volume=N)
        )
    sdfg.validate()
    return sdfg


def privatized_folds(sdfg: dace.SDFG) -> list:
    """The scatter folds CPU finalization privatized: copies per thread, of the whole target or of its rows."""
    return [
        name
        for g in sdfg.all_sdfgs_recursive()
        for name in g.arrays
        if name.endswith("_thread_private") or "_range_private" in name
    ]


def _codegen_text(sdfg: dace.SDFG) -> str:
    """Generated C++ for ``sdfg``, pinned to the generator canonicalize targets.

    A WCR accumulator folds into an OpenMP ``reduction(...)`` clause only where tree reductions
    are emitted, which is under ``experimental_readable`` only.
    Reading the ambient setting would make the assertions below depend on whichever generator the
    box happens to select, so name the one the claim is about.
    """
    with set_temporary("compiler", "cpu", "implementation", value="experimental_readable"):
        return "\n".join(c.code for c in sdfg.generate_code())


def _unique_build(sdfg: dace.SDFG, tag: str) -> None:
    """Give the SDFG a unique build folder so parallel test workers do not race on
    the same ``.dacecache`` directory."""
    sdfg.build_folder = os.path.join(sdfg.build_folder + f"_{tag}_{os.getpid()}")


# Refuse cases


def _build_scatter_nsdfg(wcr: str, read_accumulator: bool = False, size: str = "bins") -> dace.SDFG:
    """A minimal map-body-NestedSDFG scatter ``acc[idx[i]] (wcr)= w[i]`` for refuse
    tests. ``wcr`` is the reducer lambda; ``read_accumulator`` also wires ``acc`` as a
    map input (self-referential); ``size`` is the accumulator's length."""
    sdfg = dace.SDFG("scatter_refuse")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("bins", dace.int64)
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("w", [N], dace.float64)
    sdfg.add_array("acc", [size], dace.float64)
    st = sdfg.add_state("main")

    nsdfg = dace.SDFG("body_build_scatter_nsdfg")
    nsdfg.add_scalar("b_in", dace.int64)
    nsdfg.add_scalar("w_in", dace.float64)
    nsdfg.add_array("oc", [size], dace.float64)
    nsdfg.add_symbol("bsym", dace.int64)
    nsdfg.add_scalar("b_scal", dace.int64, transient=True)
    s0 = nsdfg.add_state("s0", is_start_block=True)
    r = s0.add_read("b_in")
    t0 = s0.add_tasklet("rd", {"__b"}, {"__o"}, "__o = __b")
    a0 = s0.add_access("b_scal")
    s0.add_edge(r, None, t0, "__b", dace.Memlet(data="b_in", subset="0"))
    s0.add_edge(t0, "__o", a0, None, dace.Memlet(data="b_scal", subset="0"))
    s1 = nsdfg.add_state("s1")
    nsdfg.add_edge(s0, s1, dace.InterstateEdge(assignments={"bsym": "b_scal"}))
    tw = s1.add_read("w_in")
    t1 = s1.add_tasklet("acc", {"__w"}, {"__o"}, "__o = __w")
    ow = s1.add_write("oc")
    s1.add_edge(tw, None, t1, "__w", dace.Memlet(data="w_in", subset="0"))
    s1.add_edge(t1, "__o", ow, None, dace.Memlet(data="oc", subset="bsym", wcr=wcr))

    me, mx = st.add_map("scatter", {"i": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    in_conns = {"b_in", "w_in"}
    if read_accumulator:
        in_conns.add("acc_in")
        nsdfg.add_array("acc_in", [size], dace.float64)
    node = st.add_nested_sdfg(nsdfg, in_conns, {"oc"}, symbol_mapping={s: s for s in ("bins", size)})
    st.add_memlet_path(st.add_read("idx"), me, node, dst_conn="b_in", memlet=dace.Memlet(data="idx", subset="i"))
    st.add_memlet_path(st.add_read("w"), me, node, dst_conn="w_in", memlet=dace.Memlet(data="w", subset="i"))
    if read_accumulator:
        st.add_memlet_path(
            st.add_read("acc"), me, node, dst_conn="acc_in", memlet=dace.Memlet(data="acc", subset=f"0:{size}")
        )
    mx.add_in_connector("IN_acc")
    mx.add_out_connector("OUT_acc")
    st.add_edge(node, "oc", mx, "IN_acc", dace.Memlet(data="acc", subset=f"0:{size}"))
    st.add_edge(mx, "OUT_acc", st.add_write("acc"), None, dace.Memlet(data="acc", subset=f"0:{size}"))
    return sdfg


def thread_private_copies(sdfg: dace.SDFG) -> list[str]:
    """The per-thread scatter copies ``cpu_specialize`` gives ``sdfg``."""
    cpu_specialize(sdfg)
    return [name for g in sdfg.all_sdfgs_recursive() for name in g.arrays if name.endswith("_thread_private")]


def test_cpu_specialization_privatizes_the_scatter_per_thread():
    """The privatization is a CPU specialization: ``cpu_specialize`` folds a scatter with an associative and
    commutative reducer into a copy per thread, any other reducer keeps its atomic."""
    for wcr, privatized in (
        ("lambda x, y: (x + y)", True),
        ("lambda x, y: (x * y)", True),
        ("lambda x, y: min(x, y)", True),
        ("lambda x, y: max(x, y)", True),
        ("lambda x, y: (x - y)", False),
        ("lambda x, y: (x / y)", False),
        ("lambda x, y: (2 * x + y)", False),
    ):
        assert bool(thread_private_copies(_build_scatter_nsdfg(wcr))) == privatized, wcr


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_refuse_non_reducible_op():
    """A data-dependent scatter with a non-associative reducer (``-``) is left alone."""
    assert not thread_private_copies(_build_scatter_nsdfg("lambda x, y: (x - y)"))


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_refuse_self_referential_accumulator():
    """A scatter whose map also READS the accumulator array is refused (a whole-buffer
    privatization would make those reads see the private identity copy)."""
    assert not thread_private_copies(_build_scatter_nsdfg("lambda x, y: (x + y)", read_accumulator=True))


def test_refuse_accumulator_sized_by_the_map():
    """``bins[ip[i]] += src[i]`` with ``bins`` as long as the loop: a private copy per thread costs the
    thread count times the iteration space, so the scatter keeps its atomic."""
    assert not thread_private_copies(_build_scatter_nsdfg("lambda x, y: (x + y)", size="N"))


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_refuse_scalar_reduction():
    """A plain scalar accumulator (``s += a[i]``, not a scatter into a bounded array)
    is NormalizeWCR's job, not this pass's."""

    @dace.program
    def dot(a: dace.float64[N], b: dace.float64[N]):
        s = np.float64(0)
        for i in dace.map[0:N]:
            s += a[i] * b[i]
        return s

    assert not thread_private_copies(dot.to_sdfg(simplify=True))


def test_a_map_that_also_stores_into_the_array_keeps_its_atomic():
    """A private copy cannot hold a stored value beside folded ones: the fold stays on the shared array."""
    sdfg = store_beside_fold()
    assert not thread_private_copies(sdfg)
    rng = np.random.default_rng(0)
    n, nb = 20000, 37
    weights, start = rng.random(n), rng.random(n + nb)
    out = start.copy()
    sdfg(weights=weights, out=out, N=n, bins=nb)
    expected = start.copy()
    expected[:n] = 2.0 * weights
    np.add.at(expected, n + np.arange(n) % nb, weights)
    assert np.allclose(out, expected)


# End-to-end: codegen shape + numerical correctness


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_weighted_histogram_codegen_and_values():
    """Float histogram: CPU finalization privatizes it with no per-iteration
    whole-array buffer / ``Accumulate_atomic``; result matches ``np.add.at``."""
    sdfg = weighted_histogram.to_sdfg(simplify=True)
    _unique_build(sdfg, "whist")
    canonicalize(sdfg, validate=True, target="cpu")
    finalize_for_target(sdfg, "cpu")
    code = _codegen_text(sdfg)
    assert privatized_folds(sdfg), "a parallel reducible scatter folds into private copies"
    # No whole-array atomic copy and no per-iteration whole-array reduction buffer
    # (both are the markers of the generic-normalization mangling this pass avoids;
    # the harmless scalar ``_wcr_priv_assign_*`` temp for the inner WCR may remain).
    assert "Accumulate_atomic" not in code, "scatter must not use a whole-array atomic copy"
    assert "_nnr_out" not in code, "scatter must not be wrapped in a per-iteration whole-array buffer"

    rng = np.random.default_rng(0)
    n, nb = 20000, 37
    binidx = rng.integers(0, nb, n).astype(np.int64)
    weights = rng.random(n)
    res = sdfg(binidx=binidx, weights=weights, N=n, bins=nb)
    ref = np.zeros(nb)
    np.add.at(ref, binidx, weights)
    assert np.allclose(res, ref), f"maxerr={np.max(np.abs(res - ref))}"


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_count_histogram_bit_exact():
    """Integer count histogram: integer ``+`` is associative, so the privatized reduction
    is bit-exact vs ``np.add.at``."""
    sdfg = count_histogram.to_sdfg(simplify=True)
    _unique_build(sdfg, "chist")
    canonicalize(sdfg, validate=True, target="cpu")
    finalize_for_target(sdfg, "cpu")
    code = _codegen_text(sdfg)
    assert privatized_folds(sdfg), "a parallel reducible scatter folds into private copies"

    rng = np.random.default_rng(1)
    n, nb = 20000, 29
    binidx = rng.integers(0, nb, n).astype(np.int64)
    res = sdfg(binidx=binidx, N=n, bins=nb)
    ref = np.zeros(nb, dtype=np.int64)
    np.add.at(ref, binidx, 1)
    assert np.array_equal(res, ref)


# azimint_hist end-to-end


@dace.program
def _get_bin_edges(a: dace.float64[N], bin_edges: dace.float64[bins + 1]):
    a_min = np.amin(a)
    a_max = np.amax(a)
    delta = (a_max - a_min) / bins
    for i in dace.map[0:bins]:
        bin_edges[i] = a_min + i * delta
    bin_edges[bins] = a_max


@dace.program
def _compute_bin(x: dace.float64, bin_edges: dace.float64[bins + 1]):
    a_min = bin_edges[0]
    a_max = bin_edges[bins]
    return dace.int64(bins * (x - a_min) / (a_max - a_min))


@dace.program
def _histogram(a: dace.float64[N], bin_edges: dace.float64[bins + 1]):
    hist = np.ndarray((bins,), dtype=np.int64)
    hist[:] = 0
    _get_bin_edges(a, bin_edges)
    for i in dace.map[0:N]:
        b = min(_compute_bin(a[i], bin_edges), bins - 1)
        hist[b] += 1
    return hist


@dace.program
def _histogram_weights(a: dace.float64[N], bin_edges: dace.float64[bins + 1], weights: dace.float64[N]):
    hist = np.ndarray((bins,), dtype=weights.dtype)
    hist[:] = 0
    _get_bin_edges(a, bin_edges)
    for i in dace.map[0:N]:
        b = min(_compute_bin(a[i], bin_edges), bins - 1)
        hist[b] += weights[i]
    return hist


@dace.program
def azimint_hist(data: dace.float64[N], radius: dace.float64[N]):
    bin_edges_u = np.ndarray((npt + 1,), dtype=np.float64)
    histu = _histogram(radius, bin_edges_u)
    bin_edges_w = np.ndarray((npt + 1,), dtype=np.float64)
    histw = _histogram_weights(radius, bin_edges_w, data)
    return histw / histu


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_azimint_hist_end_to_end():
    """azimint_hist through ``canonicalize``: both scatter histograms are
    privatized (array-section reductions, no per-iteration buffers) and the result is
    bit-close to numpy's ``np.histogram``."""
    nv, nptv = 30000, 80
    rng = np.random.default_rng(42)
    data, radius = rng.random((nv,)), rng.random((nv,))

    sdfg = azimint_hist.to_sdfg(simplify=True)
    _unique_build(sdfg, "azimint")
    canonicalize(sdfg, validate=True, target="cpu")
    finalize_for_target(sdfg, "cpu")
    code = _codegen_text(sdfg)
    assert privatized_folds(sdfg), "a parallel reducible scatter folds into private copies"
    assert "Accumulate_atomic" not in code, "no per-iteration whole-array scatter accumulate"

    val = sdfg(data=data, radius=radius, N=nv, npt=nptv)
    histu = np.histogram(radius, nptv)[0]
    histw = np.histogram(radius, nptv, weights=data)[0]
    ref = histw / histu
    assert np.allclose(val, ref), f"maxrelerr={np.max(np.abs(val - ref)) / (np.max(np.abs(ref)) + 1e-30)}"


if __name__ == "__main__":
    test_cpu_specialization_privatizes_the_scatter_per_thread()
    test_refuse_non_reducible_op()
    test_refuse_self_referential_accumulator()
    test_refuse_accumulator_sized_by_the_map()
    test_refuse_scalar_reduction()
    test_a_map_that_also_stores_into_the_array_keeps_its_atomic()
    test_weighted_histogram_codegen_and_values()
    test_count_histogram_bit_exact()
    test_azimint_hist_end_to_end()
