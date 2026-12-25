# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import copy

import networkx as nx
import numpy as np
import pytest

import dace
from dace import SDFG, InterstateEdge, Memlet, dtypes
from dace.sdfg import nodes as dnodes
from dace.transformation.interstate import StateFusionExtended
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.fusion_inline import FuseStates

# Classical data hazards across the two fused states (first state -> second):
#   RAW (read-after-write, true dep)   : first writes X, second reads X
#   WAR (write-after-read, anti dep)   : first reads X, second writes X
#   WAW (write-after-write, output dep): first writes X, second writes X
#   RAR (read-after-read, NO hazard)   : both read X
# Whatever StateFusionExtended decides (add a dependency edge, merge nodes, or
# refuse), the fused SDFG must compute exactly what the un-fused one does. These
# tests pin that contract numerically against the un-transformed reference.

K = 3


def _run(sdfg: SDFG, tag: str, **arrays):
    """Run a private copy of ``sdfg`` on copies of ``arrays``; return the buffers.
    Any declared (non-transient) array not supplied is passed as zeros."""
    s = copy.deepcopy(sdfg)
    s.name = f"{sdfg.name}_{tag}"
    args = {k: v.copy() for k, v in arrays.items()}
    for name, desc in s.arrays.items():
        if not desc.transient and name not in args:
            args[name] = np.zeros([int(d) for d in desc.shape], dtype=np.float64)
    s(**args, k=K)
    return {k: args[k] for k in arrays}


def _assert_fusion_preserves_semantics(sdfg: SDFG, expected_states_after: int, **arrays):
    """Reference (un-fused) vs ``StateFusionExtended`` result must match bit-for-bit."""
    ref = _run(sdfg, "ref", **arrays)
    fused = copy.deepcopy(sdfg)
    fused.apply_transformations_repeated(StateFusionExtended)
    assert fused.number_of_nodes() == expected_states_after, (
        f"expected {expected_states_after} state(s), got {fused.number_of_nodes()}"
    )
    out = _run(fused, "fused", **arrays)
    for name in arrays:
        assert np.allclose(out[name], ref[name], rtol=1e-13, atol=1e-13), (
            f"{name} diverges after fusion: {out[name]} vs ref {ref[name]}"
        )


def _two_state(name: str, arrs=("A", "B", "C")):
    sdfg = SDFG(name)
    for arr in arrs:
        sdfg.add_array(arr, [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())
    return sdfg, s1, s2


def test_raw_read_after_write():
    """first: A[k] = 5;  second: B[k] = A[k].  The read must see the write."""
    sdfg, s1, s2 = _two_state("fuse_raw")
    aw = s1.add_write("A")
    tw = s1.add_tasklet("w", {}, {"o"}, "o = 5.0")
    s1.add_edge(tw, "o", aw, None, Memlet("A[k]"))

    ar = s2.add_read("A")
    bw = s2.add_write("B")
    tr = s2.add_tasklet("r", {"i"}, {"o"}, "o = i")
    s2.add_edge(ar, None, tr, "i", Memlet("A[k]"))
    s2.add_edge(tr, "o", bw, None, Memlet("B[k]"))
    sdfg.validate()

    a = np.arange(8, dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    _assert_fusion_preserves_semantics(sdfg, 1, A=a, B=b)


def test_waw_write_after_write():
    """first: A[k] = 3;  second: A[k] = 7.  Final value must be 7."""
    sdfg, s1, s2 = _two_state("fuse_waw")
    aw1 = s1.add_write("A")
    t1 = s1.add_tasklet("w1", {}, {"o"}, "o = 3.0")
    s1.add_edge(t1, "o", aw1, None, Memlet("A[k]"))

    aw2 = s2.add_write("A")
    t2 = s2.add_tasklet("w2", {}, {"o"}, "o = 7.0")
    s2.add_edge(t2, "o", aw2, None, Memlet("A[k]"))
    sdfg.validate()

    a = np.zeros(8, dtype=np.float64)
    _assert_fusion_preserves_semantics(sdfg, 1, A=a)


def test_waw_after_a_merged_read_from_another_first_state_writer_stays_ordered():
    """first: X[6] = A[6] and X[7] = A[7] through two X nodes;  second: X[0:9] = 0 after an X read.

    The second-state read merges with one first-state X node only, so the overwrite must still follow both writers.
    """
    sdfg = SDFG("fuse_waw_other_first_writer")
    sdfg.add_array("X", [9], dtypes.float64)
    sdfg.add_array("A", [9], dtypes.float64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())
    a = s1.add_read("A")
    wa = s1.add_tasklet("wa", {"i"}, {"o"}, "o = i")
    wb = s1.add_tasklet("wb", {"i"}, {"o"}, "o = i")
    s1.add_edge(a, None, wa, "i", Memlet("A[6]"))
    s1.add_edge(a, None, wb, "i", Memlet("A[7]"))
    s1.add_edge(wa, "o", s1.add_write("X"), None, Memlet("X[6]"))
    s1.add_edge(wb, "o", s1.add_write("X"), None, Memlet("X[7]"))
    _, me, _ = s2.add_mapped_tasklet("w2", {"i": "0:9"}, {}, "o = 0.0", {"o": Memlet("X[i]")}, external_edges=True)
    s2.add_nedge(s2.add_read("X"), me, Memlet())
    sdfg.validate()
    w2 = next(n for n in s2.nodes() if n.label == "w2")

    sdfg.apply_transformations_repeated(StateFusionExtended)
    if sdfg.number_of_nodes() == 1:
        st = sdfg.start_state
        assert nx.has_path(st.nx, wa, w2) and nx.has_path(st.nx, wb, w2), "the overwrite of X is unordered"


def test_waw_beside_a_read_of_the_same_array_stays_ordered():
    """first: X[0:9] = 1;  second: X[0:4] *= 2 and, beside it in the same component, X[4:9] = 0.

    The second-state read orders only the writers downstream of it, so the overwrite of ``X[4:9]`` must still follow
    the first write.
    """
    sdfg = SDFG("fuse_waw_beside_read")
    sdfg.add_array("X", [9], dtypes.float64)
    sdfg.add_array("Y", [9], dtypes.float64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())
    s1.add_mapped_tasklet("w1", {"i": "0:9"}, {}, "o = 1.0", {"o": Memlet("X[i]")}, external_edges=True)
    x_low, x_high, x_all = s2.add_access("X"), s2.add_access("X"), s2.add_access("X")
    s2.add_mapped_tasklet(
        "rw",
        {"i": "0:4"},
        {"a": Memlet("X[i]")},
        "o = 2 * a",
        {"o": Memlet("X[i]")},
        external_edges=True,
        input_nodes={"X": s2.add_read("X")},
        output_nodes={"X": x_low},
    )
    s2.add_mapped_tasklet(
        "w2", {"i": "4:9"}, {}, "o = 0.0", {"o": Memlet("X[i]")}, external_edges=True, output_nodes={"X": x_high}
    )
    s2.add_nedge(x_low, x_all, Memlet())
    s2.add_nedge(x_high, x_all, Memlet())
    s2.add_mapped_tasklet(
        "r",
        {"i": "0:9"},
        {"a": Memlet("X[i]")},
        "o = a",
        {"o": Memlet("Y[i]")},
        external_edges=True,
        input_nodes={"X": x_all},
    )
    sdfg.validate()
    w1 = next(n for n in s1.nodes() if n.label == "w1")
    w2 = next(n for n in s2.nodes() if n.label == "w2")

    sdfg.apply_transformations_repeated(StateFusionExtended)
    if sdfg.number_of_nodes() == 1:
        assert nx.has_path(sdfg.start_state.nx, w1, w2), "the overwrite of X[4:9] is unordered against the first write"


def test_waw_into_the_node_a_read_also_writes_stays_ordered():
    """first: X[0:9] = 1;  second: one X node gets X[0:4] *= 2 behind an X read and X[4:9] = 0 from no read.

    The read orders the first of the two writers into that node only, so the second must still follow the first write.
    """
    sdfg = SDFG("fuse_waw_second_writer_of_a_node")
    sdfg.add_array("X", [9], dtypes.float64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())
    s1.add_mapped_tasklet("w1", {"i": "0:9"}, {}, "o = 1.0", {"o": Memlet("X[i]")}, external_edges=True)
    x_out = s2.add_access("X")
    s2.add_mapped_tasklet(
        "rw",
        {"i": "0:4"},
        {"a": Memlet("X[i]")},
        "o = 2 * a",
        {"o": Memlet("X[i]")},
        external_edges=True,
        input_nodes={"X": s2.add_read("X")},
        output_nodes={"X": x_out},
    )
    s2.add_mapped_tasklet(
        "w2", {"i": "4:9"}, {}, "o = 0.0", {"o": Memlet("X[i]")}, external_edges=True, output_nodes={"X": x_out}
    )
    sdfg.validate()
    w1 = next(n for n in s1.nodes() if n.label == "w1")
    w2 = next(n for n in s2.nodes() if n.label == "w2")

    sdfg.apply_transformations_repeated(StateFusionExtended)
    if sdfg.number_of_nodes() == 1:
        assert nx.has_path(sdfg.start_state.nx, w1, w2), "the overwrite of X[4:9] is unordered against the first write"


def test_waw_ordered_through_a_read_that_also_takes_a_war_edge_stays_ordered():
    """first: Z[0] = U[0], then U[0:8] = IN[0:8], ordered before a later IN node;  second: U[0] = IN[0] + 2.

    The second-state IN read takes the WAR edge from the U reader and still has to merge with the first state's last
    IN node, which is what orders the copy into U before the second write of U[0].
    """
    sdfg = SDFG("fuse_waw_through_a_war_read")
    for name in ("U", "IN", "Z"):
        sdfg.add_array(name, [9], dtypes.float64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())
    reader = s1.add_tasklet("reader", {"a"}, {"o"}, "o = a")
    s1.add_edge(s1.add_read("U"), None, reader, "a", Memlet("U[0]"))
    s1.add_edge(reader, "o", s1.add_write("Z"), None, Memlet("Z[0]"))
    u_copy = s1.add_access("U")
    s1.add_nedge(reader, u_copy, Memlet())
    s1.add_nedge(s1.add_read("IN"), u_copy, Memlet("IN[0:8] -> [0:8]"))
    s1.add_nedge(u_copy, s1.add_access("IN"), Memlet())
    writer = s2.add_tasklet("writer", {"a"}, {"o"}, "o = a + 2")
    s2.add_edge(s2.add_read("IN"), None, writer, "a", Memlet("IN[0]"))
    s2.add_edge(writer, "o", s2.add_write("U"), None, Memlet("U[0]"))
    sdfg.validate()

    sdfg.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    if sdfg.number_of_nodes() == 1:
        assert nx.has_path(sdfg.start_state.nx, u_copy, writer), (
            "the second write of U[0] is unordered against the copy"
        )


def test_raw_through_a_second_reader_of_a_merged_instance_stays_ordered():
    """first: X[2] = 1 and X[3] = 1 into one X node;  second: two X nodes, written at X[6] and X[7], read X[3] and X[2].

    The first X node merges into the first second-state node that reads it; the other reader has no candidate left
    and still has to follow the first-state write of X[2].
    """
    sdfg = SDFG("fuse_raw_second_reader")
    sdfg.add_array("X", [9], dtypes.float64)
    sdfg.add_array("Y", [2], dtypes.float64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())
    x1 = s1.add_write("X")
    writers = []
    for index in (2, 3):
        writer = s1.add_tasklet(f"w{index}", {}, {"o"}, "o = 1.0")
        s1.add_edge(writer, "o", x1, None, Memlet(f"X[{index}]"))
        writers.append(writer)
    readers = []
    for k, (written, read) in enumerate(((6, 3), (7, 2))):
        writer = s2.add_tasklet(f"v{written}", {}, {"o"}, "o = 5.0")
        x = s2.add_access("X")
        s2.add_edge(writer, "o", x, None, Memlet(f"X[{written}]"))
        reader = s2.add_tasklet(f"r{read}", {"a"}, {"o"}, "o = a")
        s2.add_edge(x, None, reader, "a", Memlet(f"X[{read}]"))
        s2.add_edge(reader, "o", s2.add_write("Y"), None, Memlet(f"Y[{k}]"))
        readers.append(reader)
    sdfg.validate()

    sdfg.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    if sdfg.number_of_nodes() == 1:
        st = sdfg.start_state
        assert nx.has_path(st.nx, writers[0], readers[1]), "the read of X[2] is unordered against its write"
        assert nx.has_path(st.nx, writers[1], readers[0]), "the read of X[3] is unordered against its write"


def test_a_read_merging_before_the_last_writer_still_orders_the_overwrite():
    """first: X[0] = 1, then X[1] = X[0] through a second X node;  second: X[1] = X[0] + 2.

    The second-state read of X[0] intersects the first X node only, but the overwrite of X[1] has to follow the first
    state's write of X[1] in the second node.
    """
    sdfg = SDFG("fuse_read_before_last_writer")
    sdfg.add_array("X", [9], dtypes.float64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())
    first = s1.add_tasklet("first", {}, {"o"}, "o = 1.0")
    x0 = s1.add_access("X")
    s1.add_edge(first, "o", x0, None, Memlet("X[0]"))
    copy = s1.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    s1.add_edge(x0, None, copy, "a", Memlet("X[0]"))
    s1.add_edge(copy, "o", s1.add_access("X"), None, Memlet("X[1]"))
    overwrite = s2.add_tasklet("overwrite", {"a"}, {"o"}, "o = a + 2")
    s2.add_edge(s2.add_read("X"), None, overwrite, "a", Memlet("X[0]"))
    s2.add_edge(overwrite, "o", s2.add_write("X"), None, Memlet("X[1]"))
    sdfg.validate()

    sdfg.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    if sdfg.number_of_nodes() == 1:
        assert nx.has_path(sdfg.start_state.nx, copy, overwrite), "the overwrite of X[1] is unordered against its write"


def test_a_read_the_merge_point_does_not_follow_still_precedes_the_overwrite():
    """first: T[8] = 0, then T[0:8] = X[0:8] (an empty edge orders the copy after);  second: Y[0] = T[8] and, after
    the read of T, X[0] = U[0] + 2.

    The second-state T merges with the write of T[8], which the copy follows: the copy's read of X is not ordered
    before the overwrite by that merge.
    """
    sdfg = SDFG("fuse_read_not_before_merge_point")
    for name in "TXUY":
        sdfg.add_array(name, [9], dtypes.float64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())
    last = s1.add_access("T")
    s1.add_edge(s1.add_tasklet("zero", {}, {"o"}, "o = 0.0"), "o", last, None, Memlet("T[8]"))
    copied = s1.add_access("T")
    s1.add_nedge(last, copied, Memlet())
    s1.add_nedge(s1.add_read("X"), copied, Memlet("X[0:8] -> [0:8]"))
    t = s2.add_read("T")
    reader = s2.add_tasklet("reader", {"a"}, {"o"}, "o = a")
    s2.add_edge(t, None, reader, "a", Memlet("T[8]"))
    s2.add_edge(reader, "o", s2.add_write("Y"), None, Memlet("Y[0]"))
    u = s2.add_read("U")
    s2.add_nedge(t, u, Memlet())
    overwrite = s2.add_tasklet("overwrite", {"a"}, {"o"}, "o = a + 2")
    s2.add_edge(u, None, overwrite, "a", Memlet("U[0]"))
    s2.add_edge(overwrite, "o", s2.add_write("X"), None, Memlet("X[0]"))
    sdfg.validate()

    sdfg.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    if sdfg.number_of_nodes() == 1:
        assert nx.has_path(sdfg.start_state.nx, copied, overwrite), (
            "the overwrite of X[0] is unordered against its read"
        )


def test_aggressive_fusion_orders_a_write_write_past_a_shared_value():
    """One first-state component writes ``t`` and ``A[2]``; the second reads ``t`` and writes ``A[k - 1]``, may-overlap."""
    sdfg = SDFG("aggressive_same_component_waw")
    sdfg.add_symbol("k", dtypes.typeclass(int))
    sdfg.add_array("A", [K], dtypes.typeclass(float))
    sdfg.add_scalar("t", dtypes.typeclass(float), transient=True)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")
    source = first.add_tasklet("v", {}, {"a": None, "b": None}, "a = 3.0\nb = 1.0")
    first.add_edge(source, "a", first.add_write("t"), None, Memlet("t"))
    first.add_edge(source, "b", first.add_write("A"), None, Memlet("A[2]"))
    double = second.add_tasklet("w", {"i": None}, {"o": None}, "o = 2.0 * i")
    second.add_edge(second.add_read("t"), None, double, "i", Memlet("t"))
    second.add_edge(double, "o", second.add_write("A"), None, Memlet("A[k - 1]"))
    ref = _run(sdfg, "ref", A=np.zeros(K))
    sdfg.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    assert sdfg.number_of_nodes() == 1
    assert np.array_equal(_run(sdfg, "fused", A=np.zeros(K))["A"], ref["A"])


def test_aggressive_fusion_orders_only_the_first_writer_the_overwrite_overlaps():
    """The first state writes ``A[k]`` and ``A[0]`` through two access nodes; the second writes ``A[k + 1]``.
    Only ``A[0]`` may overlap it, so only that writer is ordered before the overwrite (channel_flow's boundary columns
    beside the interior)."""
    sdfg = SDFG("aggressive_waw_disjoint_writer")
    sdfg.add_symbol("k", dtypes.typeclass(int))
    sdfg.add_array("A", [K + 2], dtypes.typeclass(float))
    sdfg.add_array("X", [K + 2], dtypes.typeclass(float))
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")
    disjoint = first.add_write("A")
    first.add_edge(first.add_tasklet("w1", {}, {"o": None}, "o = 1.0"), "o", disjoint, None, Memlet("A[k]"))
    overlapping = first.add_write("A")
    first.add_edge(first.add_tasklet("w2", {}, {"o": None}, "o = 2.0"), "o", overlapping, None, Memlet("A[0]"))
    overwrite = second.add_tasklet("w3", {"i": None}, {"o": None}, "o = i + 3.0")
    second.add_edge(second.add_read("X"), None, overwrite, "i", Memlet("X[k]"))
    second.add_edge(overwrite, "o", second.add_write("A"), None, Memlet("A[k + 1]"))
    ref = _run(sdfg, "ref", A=np.zeros(K + 2), X=np.arange(K + 2, dtype=np.float64))
    sdfg.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    assert sdfg.number_of_nodes() == 1
    fused = sdfg.nodes()[0]
    assert nx.has_path(fused._nx, overlapping, overwrite)
    assert not nx.has_path(fused._nx, disjoint, overwrite)
    assert np.array_equal(_run(sdfg, "fused", A=np.zeros(K + 2), X=np.arange(K + 2, dtype=np.float64))["A"], ref["A"])


def test_a_read_after_the_overwrite_follows_every_first_writer_it_overlaps():
    """As above, and the second state then reads ``A`` whole: the read follows the disjoint writer ``A[k]`` too, which
    the overwrite's ordering leaves out (distribution_search's ``p /= p.sum()`` after three slice fills)."""
    sdfg = SDFG("aggressive_waw_disjoint_writer_then_read")
    sdfg.add_symbol("k", dtypes.typeclass(int))
    sdfg.add_array("A", [K + 2], dtypes.typeclass(float))
    sdfg.add_array("B", [1], dtypes.typeclass(float))
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")
    disjoint = first.add_write("A")
    first.add_edge(first.add_tasklet("w1", {}, {"o": None}, "o = 1.0"), "o", disjoint, None, Memlet("A[k]"))
    overlapping = first.add_write("A")
    first.add_edge(first.add_tasklet("w2", {}, {"o": None}, "o = 2.0"), "o", overlapping, None, Memlet("A[0]"))
    overwrite = second.add_write("A")
    second.add_edge(second.add_tasklet("w3", {}, {"o": None}, "o = 3.0"), "o", overwrite, None, Memlet("A[k + 1]"))
    total = second.add_tasklet("total", {"a": None}, {"o": None}, "o = a[0] + a[k] + a[k + 1]")
    second.add_edge(overwrite, None, total, "a", Memlet(f"A[0:{K + 2}]"))
    second.add_edge(total, "o", second.add_write("B"), None, Memlet("B[0]"))
    ref = _run(sdfg, "ref", A=np.zeros(K + 2), B=np.zeros(1))
    sdfg.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    assert sdfg.number_of_nodes() == 1
    fused = sdfg.nodes()[0]
    assert nx.has_path(fused._nx, disjoint, total)
    assert nx.has_path(fused._nx, overlapping, total)
    assert np.array_equal(_run(sdfg, "fused", A=np.zeros(K + 2), B=np.zeros(1))["B"], ref["B"])


def test_a_read_a_disjoint_merge_would_order_stays_before_the_overwrite():
    """The first state reads ``T`` into ``X[0]``; the second overwrites ``T`` from ``X[1]``, which never merges."""
    sdfg = SDFG("disjoint_merge_war")
    sdfg.add_array("X", [K], dtypes.typeclass(float))
    sdfg.add_array("T", [K], dtypes.typeclass(float), transient=True)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")
    seed = first.add_tasklet("seed", {}, {"o": None}, "o = 3.0")
    t = first.add_write("T")
    first.add_edge(seed, "o", t, None, Memlet("T[1]"))
    read = first.add_tasklet("read", {"i": None}, {"o": None}, "o = 2.0 * i")
    first.add_edge(t, None, read, "i", Memlet("T[1]"))
    first.add_edge(read, "o", first.add_write("X"), None, Memlet("X[0]"))
    overwrite = second.add_tasklet("overwrite", {"i": None}, {"o": None}, "o = i")
    second.add_edge(second.add_read("X"), None, overwrite, "i", Memlet("X[1]"))
    second.add_edge(overwrite, "o", second.add_write("T"), None, Memlet("T[1]"))
    ref = _run(sdfg, "ref", X=np.zeros(K))
    sdfg.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    assert sdfg.number_of_nodes() == 1
    fused = sdfg.nodes()[0]
    assert nx.has_path(fused._nx, read, overwrite)
    assert np.array_equal(_run(sdfg, "fused", X=np.zeros(K))["X"], ref["X"])


def test_war_write_after_read():
    """first: B[k] = A[k];  second: A[k] = 9.  B must get the OLD A[k].

    Anti-dependency (false dep -- no data flows read->write): StateFusionExtended fuses
    the two states into one and adds a happens-before edge from the first-state reader of
    ``A`` to the second-state writer, so the read stays ordered before the overwrite and
    ``B`` still sees the OLD ``A[k]``.
    """
    sdfg, s1, s2 = _two_state("fuse_war")
    ar = s1.add_read("A")
    bw = s1.add_write("B")
    tr = s1.add_tasklet("r", {"i"}, {"o"}, "o = i")
    s1.add_edge(ar, None, tr, "i", Memlet("A[k]"))
    s1.add_edge(tr, "o", bw, None, Memlet("B[k]"))

    aw = s2.add_write("A")
    tw = s2.add_tasklet("w", {}, {"o"}, "o = 9.0")
    s2.add_edge(tw, "o", aw, None, Memlet("A[k]"))
    sdfg.validate()

    a = np.arange(8, dtype=np.float64) + 1.0  # A[k] == k+1
    b = np.zeros(8, dtype=np.float64)
    ref = _run(sdfg, "ref", A=a, B=b)
    assert ref["B"][K] == K + 1.0 and ref["A"][K] == 9.0  # sanity of the reference
    # Fused into one state; the happens-before edge keeps read-before-write.
    _assert_fusion_preserves_semantics(sdfg, 1, A=a, B=b)


def test_rar_read_after_read_no_hazard():
    """first: B[k] = A[k];  second: C[k] = A[k].  No hazard -> fuse + merge A."""
    sdfg, s1, s2 = _two_state("fuse_rar")
    ar1 = s1.add_read("A")
    bw = s1.add_write("B")
    t1 = s1.add_tasklet("r1", {"i"}, {"o"}, "o = i")
    s1.add_edge(ar1, None, t1, "i", Memlet("A[k]"))
    s1.add_edge(t1, "o", bw, None, Memlet("B[k]"))

    ar2 = s2.add_read("A")
    cw = s2.add_write("C")
    t2 = s2.add_tasklet("r2", {"i"}, {"o"}, "o = i")
    s2.add_edge(ar2, None, t2, "i", Memlet("A[k]"))
    s2.add_edge(t2, "o", cw, None, Memlet("C[k]"))
    sdfg.validate()

    a = np.arange(8, dtype=np.float64) + 0.5
    b = np.zeros(8, dtype=np.float64)
    c = np.zeros(8, dtype=np.float64)
    _assert_fusion_preserves_semantics(sdfg, 1, A=a, B=b, C=c)


def test_extended_fusion():
    """
    Test the extended state fusion transformation.
    It should fuse the two states into one and add a dependency between the two uses of tmp.
    """
    sdfg = SDFG("extended_state_fusion_test")
    sdfg.add_array("A", [20, 20], dtypes.float64)
    sdfg.add_array("B", [20, 20], dtypes.float64)
    sdfg.add_array("C", [20, 20], dtypes.float64)
    sdfg.add_array("D", [20, 20], dtypes.float64)
    sdfg.add_array("E", [20, 20], dtypes.float64)
    sdfg.add_array("F", [20, 20], dtypes.float64)

    sdfg.add_scalar("tmp", dtypes.float64)

    strt = sdfg.add_state("start")
    mid = sdfg.add_state("middle")

    sdfg.add_edge(strt, mid, InterstateEdge())

    acc_a = strt.add_read("A")
    acc_b = strt.add_read("B")
    acc_c = strt.add_write("C")
    acc_tmp = strt.add_access("tmp")

    acc2_d = mid.add_read("D")
    acc2_e = mid.add_read("E")
    acc2_f = mid.add_write("F")
    acc2_tmp = mid.add_access("tmp")

    t1 = strt.add_tasklet(
        "t1",
        {"a", "b"},
        {
            "c",
        },
        "c = a + b",
    )
    t2 = strt.add_tasklet(
        "t2",
        {},
        {
            "tmpa",
        },
        "tmpa=4",
    )

    t3 = mid.add_tasklet(
        "t3",
        {"d", "e"},
        {
            "f",
        },
        "f = e + d",
    )
    t4 = mid.add_tasklet(
        "t4",
        {},
        {
            "tmpa",
        },
        "tmpa=7",
    )

    strt.add_edge(acc_a, None, t1, "a", Memlet.simple("A", "1,1"))
    strt.add_edge(acc_b, None, t1, "b", Memlet.simple("B", "1,1"))
    strt.add_edge(t1, "c", acc_c, None, Memlet.simple("C", "1,1"))
    strt.add_edge(t2, "tmpa", acc_tmp, None, Memlet.simple("tmp", "0"))

    mid.add_edge(acc2_d, None, t3, "d", Memlet.simple("D", "1,1"))
    mid.add_edge(acc2_e, None, t3, "e", Memlet.simple("E", "1,1"))
    mid.add_edge(t3, "f", acc2_f, None, Memlet.simple("F", "1,1"))
    mid.add_edge(t4, "tmpa", acc2_tmp, None, Memlet.simple("tmp", "0"))
    sdfg.simplify()
    sdfg.apply_transformations_repeated(StateFusionExtended)
    assert sdfg.number_of_nodes() == 1


def test_war_fanned_out_reads_then_inplace_write_fuses_with_dep_edges():
    """A read state followed by an in-place write of the same array fuses via
    happens-before edges (write-after-read / anti-dependency).

    ``s1`` reads ``A[k]`` in two tasklets (fanned out to ``B`` and ``C``); the later
    ``s2`` does ``A[k] = A[k] + 1``. StateFusionExtended fuses into one state and adds a
    happens-before edge from EACH first-state ``A`` reader to the second-state ``A``
    write chain, so both pending reads stay ordered before the overwrite. The fan-out is
    finite and every reader is edged, so the fusion is safe and stays correct.
    """
    sdfg = SDFG("state_fusion_war_ordering")
    sdfg.add_array("A", [8], dtypes.float64)
    sdfg.add_array("B", [8], dtypes.float64)
    sdfg.add_array("C", [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)

    s1 = sdfg.add_state("read_A", is_start_block=True)
    s2 = sdfg.add_state("increment_A")
    sdfg.add_edge(s1, s2, InterstateEdge())

    ar_b = s1.add_read("A")
    bw = s1.add_write("B")
    tb = s1.add_tasklet("rb", {"_in"}, {"_out"}, "_out = _in")
    s1.add_edge(ar_b, None, tb, "_in", Memlet("A[k]"))
    s1.add_edge(tb, "_out", bw, None, Memlet("B[k]"))

    ar_c = s1.add_read("A")
    cw = s1.add_write("C")
    tc = s1.add_tasklet("rc", {"_in"}, {"_out"}, "_out = _in")
    s1.add_edge(ar_c, None, tc, "_in", Memlet("A[k]"))
    s1.add_edge(tc, "_out", cw, None, Memlet("C[k]"))

    ar2 = s2.add_read("A")
    aw2 = s2.add_write("A")
    ti = s2.add_tasklet("inc", {"_in"}, {"_out"}, "_out = _in + 1.0")
    s2.add_edge(ar2, None, ti, "_in", Memlet("A[k]"))
    s2.add_edge(ti, "_out", aw2, None, Memlet("A[k]"))
    sdfg.validate()

    a = np.arange(8, dtype=np.float64) + 1.0
    b = np.zeros(8, dtype=np.float64)
    c = np.zeros(8, dtype=np.float64)
    _assert_fusion_preserves_semantics(sdfg, 1, A=a, B=b, C=c)


def test_same_named_writer_transient_does_not_collapse():
    """Two states each have an intermediate scalar transient ``T`` written from
    a *different* source subset and read by a per-state tasklet. After fusion,
    the matcher must not merge the two ``T`` AccessNodes into one node (last-
    writer-wins would alias both readers to the same value); the empty memlet
    inserted via ``connections_to_make`` orders the two chains, and the second
    chain's reader sees the second chain's writer.

    Reproduces the compound-nest sibling-write shape (TSVC-style augassigns
    over a shared per-iteration intermediate buffer)."""
    sdfg = SDFG("fuse_same_named_writer_transient")
    sdfg.add_array("arr", [8], dtypes.float64)
    sdfg.add_array("out1", [1], dtypes.float64)
    sdfg.add_array("out2", [1], dtypes.float64)
    sdfg.add_transient("t", [1], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)

    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())

    # state1: arr[k] -> t -> out1
    ar1 = s1.add_read("arr")
    tw1 = s1.add_access("t")
    ow1 = s1.add_write("out1")
    cp1 = s1.add_tasklet("cp1", {"i"}, {"o"}, "o = i")
    rd1 = s1.add_tasklet("rd1", {"i"}, {"o"}, "o = i")
    s1.add_edge(ar1, None, cp1, "i", Memlet("arr[k]"))
    s1.add_edge(cp1, "o", tw1, None, Memlet("t[0]"))
    s1.add_edge(tw1, None, rd1, "i", Memlet("t[0]"))
    s1.add_edge(rd1, "o", ow1, None, Memlet("out1[0]"))

    # state2: arr[k+1] -> t -> out2
    ar2 = s2.add_read("arr")
    tw2 = s2.add_access("t")
    ow2 = s2.add_write("out2")
    cp2 = s2.add_tasklet("cp2", {"i"}, {"o"}, "o = i")
    rd2 = s2.add_tasklet("rd2", {"i"}, {"o"}, "o = i")
    s2.add_edge(ar2, None, cp2, "i", Memlet("arr[k+1]"))
    s2.add_edge(cp2, "o", tw2, None, Memlet("t[0]"))
    s2.add_edge(tw2, None, rd2, "i", Memlet("t[0]"))
    s2.add_edge(rd2, "o", ow2, None, Memlet("out2[0]"))
    sdfg.validate()

    arr = np.arange(8, dtype=np.float64) * 1.0  # arr[k] = k
    out1 = np.zeros(1, dtype=np.float64)
    out2 = np.zeros(1, dtype=np.float64)
    _assert_fusion_preserves_semantics(sdfg, 1, arr=arr, out1=out1, out2=out2)


def test_peeled_iterations_then_remainder_map_keep_ordering():
    """Two peeled iterations + a remainder Map: the peeled writes alias the Map's write
    range, so the ordering is load-bearing. The first SFE fusion (peeled0 + peeled1) is
    safe (disjoint A subsets). The second fusion (merged + remainder) is a WAR+WAW: the
    remainder writes ``A[0:N]`` which overlaps the merged state's reads/writes of
    ``A[N-1]``/``A[N-2]`` and its write value does not flow from first-state data. Rather
    than refuse, SFE adds happens-before edges from the merged state's ``A`` accesses to
    the remainder write chain, ordering them before the overwrite, and fuses the whole
    chain into one state. The result must match the un-fused reference (the remainder
    overwrite wins either way, so ``A`` ends at ``B*2``)."""
    N_SYM = 8
    sdfg = SDFG("peel_then_remainder")
    sdfg.add_array("A", [N_SYM], dtypes.float64)
    sdfg.add_array("B", [N_SYM], dtypes.float64)
    sdfg.add_transient("acc0", [1], dtypes.float64)
    sdfg.add_transient("acc1", [1], dtypes.float64)

    s_peel0 = sdfg.add_state("peeled_iter_0", is_start_block=True)
    s_peel1 = sdfg.add_state("peeled_iter_1")
    s_rem = sdfg.add_state("remainder_map")
    sdfg.add_edge(s_peel0, s_peel1, InterstateEdge())
    sdfg.add_edge(s_peel1, s_rem, InterstateEdge())

    def add_peel(state, dst_idx: str, acc_name: str):
        ar = state.add_access("A")
        acc_in = state.add_access(acc_name)
        acc_out = state.add_access(acc_name)
        aw = state.add_access("A")
        plus1 = state.add_tasklet(f"plus1_{dst_idx}", {"_in"}, {"_out"}, "_out = _in + 1.0")
        state.add_edge(ar, None, acc_in, None, Memlet(f"A[{dst_idx}] -> [0]"))
        state.add_edge(acc_in, None, plus1, "_in", Memlet(f"{acc_name}[0]"))
        state.add_edge(plus1, "_out", acc_out, None, Memlet(f"{acc_name}[0]"))
        state.add_edge(acc_out, None, aw, None, Memlet(f"{acc_name}[0] -> [{dst_idx}]"))

    add_peel(s_peel0, f"{N_SYM - 1}", "acc0")  # A[N-1] += 1
    add_peel(s_peel1, f"{N_SYM - 2}", "acc1")  # A[N-2] += 1

    # Remainder map: A[i] = B[i] * 2 for i in 0:N (overlaps A[N-1] and A[N-2]).
    br = s_rem.add_access("B")
    aw = s_rem.add_access("A")
    me, mx = s_rem.add_map("rem", {"i": f"0:{N_SYM}"})
    times2 = s_rem.add_tasklet("times2", {"_in"}, {"_out"}, "_out = _in * 2.0")
    s_rem.add_memlet_path(br, me, times2, dst_conn="_in", memlet=Memlet("B[i]"))
    s_rem.add_memlet_path(times2, mx, aw, src_conn="_out", memlet=Memlet("A[i]"))
    sdfg.validate()

    a = np.zeros(N_SYM, dtype=np.float64)
    b = np.arange(N_SYM, dtype=np.float64) + 0.5
    # peeled0+peeled1 fuses; merged+remainder now also fuses via WAR/WAW happens-before
    # edges (accesses ordered before the remainder overwrite) -> 1 state, still correct.
    _assert_fusion_preserves_semantics(sdfg, 1, A=a, B=b)


def test_same_cc_war_exempted_when_value_flows_from_first():
    """A WAR within one connected component is safely fusable when the
    second state's write VALUE flows from data the first state produced.
    Shape (cloudsc/TSVC scan-fission style): first state reads ``B`` and
    writes a transient ``T``; second state reads ``T`` and writes ``B``.
    The second's write to ``B`` is topologically downstream of the second's
    read of ``T``, which is downstream of the first's write of ``T``, so
    the read of ``B`` in first state is naturally ordered before the write
    of ``B`` in second state. Base ``StateFusion`` already accepts this
    shape; ``StateFusionExtended`` previously refused it because its
    extra same-CC WAR check lacked the ``flows_from_first`` exemption."""
    sdfg = SDFG("fuse_same_cc_war_flows_through_transient")
    sdfg.add_array("B", [8], dtypes.float64)
    sdfg.add_transient("T", [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)

    s1 = sdfg.add_state("produce_T_read_B", is_start_block=True)
    s2 = sdfg.add_state("consume_T_write_B")
    sdfg.add_edge(s1, s2, InterstateEdge())

    # state1: T[k] = B[k] * 2
    b_in = s1.add_read("B")
    t_out = s1.add_write("T")
    t1 = s1.add_tasklet("produce", {"_in"}, {"_out"}, "_out = _in * 2.0")
    s1.add_edge(b_in, None, t1, "_in", Memlet("B[k]"))
    s1.add_edge(t1, "_out", t_out, None, Memlet("T[k]"))

    # state2: B[k] = T[k] + 1
    t_in = s2.add_read("T")
    b_out = s2.add_write("B")
    t2 = s2.add_tasklet("consume", {"_in"}, {"_out"}, "_out = _in + 1.0")
    s2.add_edge(t_in, None, t2, "_in", Memlet("T[k]"))
    s2.add_edge(t2, "_out", b_out, None, Memlet("B[k]"))
    sdfg.validate()

    b = np.arange(8, dtype=np.float64)
    _assert_fusion_preserves_semantics(sdfg, 1, B=b)


def test_peeled_maps_then_remainder_map_fuse_or_refuse_correctly():
    """Each peeled iter contains a parallel Map writing a boundary row of
    ``A`` (``A[0,:] = B[0,:]*2`` then ``A[1,:] = B[1,:]*2``), followed by a
    remainder Map over ``A[i,:] = B[i,:]*2`` for ``i in 2:N``. All writes
    are to disjoint rows of ``A``; the only shared data are reads of
    ``B``. ``StateFusionExtended`` must keep this value-preserving --
    either fusing the chain into one state (the disjoint writes are safe)
    or leaving the interstate edges to order them."""
    N_SYM, M_SYM = 6, 4
    sdfg = SDFG("peel_maps_then_rem")
    sdfg.add_array("A", [N_SYM, M_SYM], dtypes.float64)
    sdfg.add_array("B", [N_SYM, M_SYM], dtypes.float64)

    s_peel0 = sdfg.add_state("peeled_iter_0", is_start_block=True)
    s_peel1 = sdfg.add_state("peeled_iter_1")
    s_rem = sdfg.add_state("remainder_map")
    sdfg.add_edge(s_peel0, s_peel1, InterstateEdge())
    sdfg.add_edge(s_peel1, s_rem, InterstateEdge())

    def add_row_map(state, row_idx: str, j_range: str):
        b_in = state.add_access("B")
        a_out = state.add_access("A")
        me, mx = state.add_map(f"m_{row_idx}", {"j": j_range})
        t = state.add_tasklet(f"t_{row_idx}", {"_in"}, {"_out"}, "_out = _in * 2.0")
        state.add_memlet_path(b_in, me, t, dst_conn="_in", memlet=Memlet(f"B[{row_idx}, j]"))
        state.add_memlet_path(t, mx, a_out, src_conn="_out", memlet=Memlet(f"A[{row_idx}, j]"))

    add_row_map(s_peel0, "0", f"0:{M_SYM}")  # peeled iter 0: full row 0
    add_row_map(s_peel1, "1", f"0:{M_SYM}")  # peeled iter 1: full row 1

    b_in = s_rem.add_access("B")
    a_out = s_rem.add_access("A")
    me, mx = s_rem.add_map("rem", {"i": f"2:{N_SYM}", "j": f"0:{M_SYM}"})
    t = s_rem.add_tasklet("t_rem", {"_in"}, {"_out"}, "_out = _in * 2.0")
    s_rem.add_memlet_path(b_in, me, t, dst_conn="_in", memlet=Memlet("B[i, j]"))
    s_rem.add_memlet_path(t, mx, a_out, src_conn="_out", memlet=Memlet("A[i, j]"))
    sdfg.validate()

    A = np.zeros((N_SYM, M_SYM), dtype=np.float64)
    B = np.arange(N_SYM * M_SYM, dtype=np.float64).reshape(N_SYM, M_SYM) + 0.5
    # Disjoint writes -> fusing to 1 state is the cleanest outcome, but
    # refusing (keeping interstate ordering) would also be value-preserving.
    # Pin value preservation regardless of the topology choice.
    ref_sdfg = copy.deepcopy(sdfg)
    refA = A.copy()
    ref_sdfg(A=refA, B=B.copy())

    fused = copy.deepcopy(sdfg)
    fused.apply_transformations_repeated(StateFusionExtended)
    fused.validate()
    gotA = A.copy()
    fused(A=gotA, B=B.copy())
    assert np.allclose(refA, gotA), f"peeled-Map + remainder-Map diverges: ref={refA} got={gotA}"


def test_post_apply_structural_check_raises_on_orphaned_memlet():
    """The post-apply structural check on ``StateFusionExtended`` must
    raise ``InvalidSDFGEdgeError`` if the merger somehow leaves an edge
    whose ``memlet.data`` does not match either endpoint's AccessNode
    data. Construct a valid 2-state SDFG, fuse it (the apply runs
    cleanly), then PROACTIVELY corrupt a post-fusion edge to simulate
    the historical s118-class bug class, and assert the helper raises."""
    from dace.transformation.interstate import StateFusionExtended as _SFE

    sdfg = SDFG("post_apply_check")
    sdfg.add_array("A", [8], dtypes.float64)
    sdfg.add_array("B", [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)

    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())

    aw = s1.add_write("A")
    t1 = s1.add_tasklet("w", {}, {"o"}, "o = 3.0")
    s1.add_edge(t1, "o", aw, None, Memlet("A[k]"))
    bw = s2.add_write("B")
    t2 = s2.add_tasklet("w2", {}, {"o"}, "o = 5.0")
    s2.add_edge(t2, "o", bw, None, Memlet("B[k]"))
    sdfg.validate()

    # Run the fusion -- this is a clean case, no real bug.
    sdfg.apply_transformations_repeated(_SFE)
    fused = next(iter(sdfg.states()))

    # Now PROACTIVELY corrupt: pick an A-write edge and overwrite its
    # ``memlet.data`` with a name that matches neither endpoint. The
    # post-apply check would have raised on this kind of damage if the
    # merger had produced it -- we verify the check helper catches it
    # synthetically.
    target = next((e for e in fused.edges() if e.data and e.data.data == "A"), None)
    assert target is not None
    target.data.data = "B"  # Now memlet says ``B`` but dst is ``A``.

    xform = _SFE()
    xform.first_state = fused
    xform.second_state = fused
    try:
        xform._post_apply_check(fused, sdfg)
    except Exception as ex:
        assert "invalid edge" in str(ex).lower() or "memlet.data" in str(ex).lower(), f"unexpected exception text: {ex}"
        return
    raise AssertionError("post-apply check failed to flag a mismatched memlet.data")


def test_post_apply_strict_validate_runs_full_sdfg_validate():
    """The ``strict_validate`` knob runs ``sdfg.validate()`` after every
    apply. On a clean fusion this is a no-op; this test pins that the
    knob is wired and a clean fusion still passes when strict is on."""
    from dace.transformation.interstate import StateFusionExtended as _SFE

    sdfg = SDFG("strict_validate_clean")
    sdfg.add_array("A", [8], dtypes.float64)
    sdfg.add_array("B", [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)

    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())

    aw = s1.add_write("A")
    t1 = s1.add_tasklet("w", {}, {"o"}, "o = 3.0")
    s1.add_edge(t1, "o", aw, None, Memlet("A[k]"))
    ar = s2.add_read("A")
    bw = s2.add_write("B")
    tr = s2.add_tasklet("r", {"i"}, {"o"}, "o = i")
    s2.add_edge(ar, None, tr, "i", Memlet("A[k]"))
    s2.add_edge(tr, "o", bw, None, Memlet("B[k]"))
    sdfg.validate()

    sdfg.apply_transformations_repeated(_SFE, options={"strict_validate": True})
    sdfg.validate()
    assert sdfg.number_of_nodes() == 1, "clean RAW fusion under strict_validate should still produce 1 state"


def test_reused_transient_multiple_producers_refuses_ambiguous_merge():
    """The SECOND state writes a transient ``t`` that ALREADY has two separate
    top-level producer AccessNodes in the FIRST state (canon's reused mean /
    scratch transient picks up one write per component across successive
    fusions). Merging would collapse the aliased instances and cross-bind a
    reader to the wrong producer -- a wrong-value binding that, unlike a missing
    happens-before edge, no ordering edge can repair. StateFusionExtended must
    refuse, keeping the states ordered by the interstate edge.

    Pins the nbody KE miscompile: the reused ``__rdo0`` collapsed to several
    crossed instances and the energy reduction read the wrong component (KE
    0.507 -> 1.536 after this fusion) until this shape was refused."""
    sdfg = SDFG("fuse_reused_transient_multi_producer")
    sdfg.add_array("arr", [8], dtypes.float64)
    sdfg.add_array("out1", [1], dtypes.float64)
    sdfg.add_array("out2", [1], dtypes.float64)
    sdfg.add_transient("t", [2], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)

    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())

    # state1: TWO separate producers of t (t[0], t[1]); out1 reads both.
    a = s1.add_read("arr")
    ta = s1.add_access("t")
    tb = s1.add_access("t")
    o1 = s1.add_write("out1")
    w0 = s1.add_tasklet("w0", {"i"}, {"o"}, "o = i")
    w1 = s1.add_tasklet("w1", {"i"}, {"o"}, "o = i")
    rd = s1.add_tasklet("rd", {"i0", "i1"}, {"o"}, "o = i0 + i1")
    s1.add_edge(a, None, w0, "i", Memlet("arr[0]"))
    s1.add_edge(w0, "o", ta, None, Memlet("t[0]"))
    s1.add_edge(a, None, w1, "i", Memlet("arr[1]"))
    s1.add_edge(w1, "o", tb, None, Memlet("t[1]"))
    s1.add_edge(ta, None, rd, "i0", Memlet("t[0]"))
    s1.add_edge(tb, None, rd, "i1", Memlet("t[1]"))
    s1.add_edge(rd, "o", o1, None, Memlet("out1[0]"))

    # state2: writes t again and reads it into out2.
    a2 = s2.add_read("arr")
    tc = s2.add_access("t")
    o2 = s2.add_write("out2")
    w2 = s2.add_tasklet("w2", {"i"}, {"o"}, "o = i")
    r2 = s2.add_tasklet("r2", {"i"}, {"o"}, "o = i")
    s2.add_edge(a2, None, w2, "i", Memlet("arr[2]"))
    s2.add_edge(w2, "o", tc, None, Memlet("t[0]"))
    s2.add_edge(tc, None, r2, "i", Memlet("t[0]"))
    s2.add_edge(r2, "o", o2, None, Memlet("out2[0]"))
    sdfg.validate()

    arr = np.arange(8, dtype=np.float64)  # arr[i] = i
    out1 = np.zeros(1, dtype=np.float64)
    out2 = np.zeros(1, dtype=np.float64)
    # Refused (2 states) -> matches the un-fused reference: out1=arr[0]+arr[1]=1, out2=arr[2]=2.
    _assert_fusion_preserves_semantics(sdfg, 2, arr=arr, out1=out1, out2=out2)


def test_war_read_feeds_a_map_then_overwrite():
    """WAR where the first-state read is consumed by a MAP (not a bare tasklet):
    ``B[i] = A[i]*2`` over a map, then ``A[0:8] = 9``. The map's internal reads must all
    happen before the overwrite, so ordering must reach the map, not just the access
    node. ``B`` must hold the OLD ``A``."""
    sdfg = SDFG("war_map_reader")
    sdfg.add_array("A", [8], dtypes.float64)
    sdfg.add_array("B", [8], dtypes.float64)
    s1 = sdfg.add_state("read_map", is_start_block=True)
    s2 = sdfg.add_state("overwrite")
    sdfg.add_edge(s1, s2, InterstateEdge())

    ar = s1.add_access("A")
    bw = s1.add_access("B")
    me, mx = s1.add_map("rd", {"i": "0:8"})
    t = s1.add_tasklet("x2", {"_in"}, {"_out"}, "_out = _in * 2.0")
    s1.add_memlet_path(ar, me, t, dst_conn="_in", memlet=Memlet("A[i]"))
    s1.add_memlet_path(t, mx, bw, src_conn="_out", memlet=Memlet("B[i]"))

    aw = s2.add_access("A")
    me2, mx2 = s2.add_map("wr", {"i": "0:8"})
    t2 = s2.add_tasklet("set9", {}, {"_out"}, "_out = 9.0")
    s2.add_memlet_path(me2, t2, memlet=Memlet())
    s2.add_memlet_path(t2, mx2, aw, src_conn="_out", memlet=Memlet("A[i]"))
    sdfg.validate()

    a = np.arange(8, dtype=np.float64) + 1.0
    b = np.zeros(8, dtype=np.float64)
    _assert_fusion_preserves_semantics(sdfg, 1, A=a, B=b)


def test_war_multi_hop_read_chain_then_overwrite():
    """The A-read is consumed through a CHAIN ``A -> t1 -> mid -> t2 -> B`` before the
    second state overwrites ``A``. The actual read happens at ``t1``; every hop must stay
    ordered before the overwrite so ``B`` reflects the OLD ``A``."""
    sdfg = SDFG("war_multihop")
    sdfg.add_array("A", [8], dtypes.float64)
    sdfg.add_array("B", [8], dtypes.float64)
    sdfg.add_transient("mid", [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)
    s1 = sdfg.add_state("chain", is_start_block=True)
    s2 = sdfg.add_state("overwrite")
    sdfg.add_edge(s1, s2, InterstateEdge())

    ar = s1.add_read("A")
    md = s1.add_access("mid")
    bw = s1.add_write("B")
    t1 = s1.add_tasklet("h1", {"_in"}, {"_out"}, "_out = _in + 1.0")
    t2 = s1.add_tasklet("h2", {"_in"}, {"_out"}, "_out = _in * 2.0")
    s1.add_edge(ar, None, t1, "_in", Memlet("A[k]"))
    s1.add_edge(t1, "_out", md, None, Memlet("mid[k]"))
    s1.add_edge(md, None, t2, "_in", Memlet("mid[k]"))
    s1.add_edge(t2, "_out", bw, None, Memlet("B[k]"))

    aw = s2.add_write("A")
    tw = s2.add_tasklet("set", {}, {"_out"}, "_out = 99.0")
    s2.add_edge(tw, "_out", aw, None, Memlet("A[k]"))
    sdfg.validate()

    a = np.arange(8, dtype=np.float64) + 1.0
    b = np.zeros(8, dtype=np.float64)
    _assert_fusion_preserves_semantics(sdfg, 1, A=a, B=b)


def test_war_and_waw_on_same_array():
    """First state BOTH reads and writes ``A`` (``A[k] = A[k]+1``, and ``B[k]=A[k]``);
    second state overwrites ``A[k]``. That is a WAR (first read) AND a WAW (first write)
    on the same array; both orderings must hold and the second write must win."""
    sdfg, s1, s2 = _two_state("war_and_waw")
    ar = s1.add_read("A")
    bw = s1.add_write("B")
    tb = s1.add_tasklet("cp", {"_in"}, {"_out"}, "_out = _in")
    s1.add_edge(ar, None, tb, "_in", Memlet("A[k]"))
    s1.add_edge(tb, "_out", bw, None, Memlet("B[k]"))
    aw1 = s1.add_write("A")
    ti = s1.add_tasklet("inc", {"_in"}, {"_out"}, "_out = _in + 1.0")
    s1.add_edge(ar, None, ti, "_in", Memlet("A[k]"))
    s1.add_edge(ti, "_out", aw1, None, Memlet("A[k]"))

    aw2 = s2.add_write("A")
    tw = s2.add_tasklet("set", {}, {"_out"}, "_out = 42.0")
    s2.add_edge(tw, "_out", aw2, None, Memlet("A[k]"))
    sdfg.validate()

    a = np.arange(8, dtype=np.float64) + 1.0
    b = np.zeros(8, dtype=np.float64)
    _assert_fusion_preserves_semantics(sdfg, 1, A=a, B=b)


def test_disjoint_subsets_no_hazard_still_fuses():
    """First reads/writes ``A[0]``, second writes ``A[4]`` -- provably disjoint, so no
    ordering edge is required. Must fuse and stay correct."""
    sdfg = SDFG("disjoint_subsets")
    sdfg.add_array("A", [8], dtypes.float64)
    sdfg.add_array("B", [8], dtypes.float64)
    s1 = sdfg.add_state("lo", is_start_block=True)
    s2 = sdfg.add_state("hi")
    sdfg.add_edge(s1, s2, InterstateEdge())

    ar = s1.add_read("A")
    bw = s1.add_write("B")
    t = s1.add_tasklet("cp", {"_in"}, {"_out"}, "_out = _in")
    s1.add_edge(ar, None, t, "_in", Memlet("A[0]"))
    s1.add_edge(t, "_out", bw, None, Memlet("B[0]"))

    aw = s2.add_write("A")
    tw = s2.add_tasklet("set", {}, {"_out"}, "_out = 7.0")
    s2.add_edge(tw, "_out", aw, None, Memlet("A[4]"))
    sdfg.validate()

    a = np.arange(8, dtype=np.float64) + 1.0
    b = np.zeros(8, dtype=np.float64)
    _assert_fusion_preserves_semantics(sdfg, 1, A=a, B=b)


def test_three_state_chain_war_then_raw():
    """Three states fused in sequence: s1 reads ``A`` -> ``B``; s2 overwrites ``A``
    (WAR vs s1); s3 reads ``A`` -> ``C`` (RAW vs s2). Repeated fusion must keep both
    orderings, so ``B`` holds the OLD ``A`` and ``C`` the NEW one."""
    sdfg = SDFG("three_state_chain")
    for arr in ("A", "B", "C"):
        sdfg.add_array(arr, [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)
    s1 = sdfg.add_state("read", is_start_block=True)
    s2 = sdfg.add_state("overwrite")
    s3 = sdfg.add_state("reread")
    sdfg.add_edge(s1, s2, InterstateEdge())
    sdfg.add_edge(s2, s3, InterstateEdge())

    ar = s1.add_read("A")
    bw = s1.add_write("B")
    t1 = s1.add_tasklet("cp1", {"_in"}, {"_out"}, "_out = _in")
    s1.add_edge(ar, None, t1, "_in", Memlet("A[k]"))
    s1.add_edge(t1, "_out", bw, None, Memlet("B[k]"))

    aw = s2.add_write("A")
    t2 = s2.add_tasklet("set", {}, {"_out"}, "_out = 55.0")
    s2.add_edge(t2, "_out", aw, None, Memlet("A[k]"))

    ar3 = s3.add_read("A")
    cw = s3.add_write("C")
    t3 = s3.add_tasklet("cp2", {"_in"}, {"_out"}, "_out = _in")
    s3.add_edge(ar3, None, t3, "_in", Memlet("A[k]"))
    s3.add_edge(t3, "_out", cw, None, Memlet("C[k]"))
    sdfg.validate()

    a = np.arange(8, dtype=np.float64) + 1.0
    ref = _run(sdfg, "ref3", A=a, B=np.zeros(8), C=np.zeros(8))
    assert ref["B"][K] == K + 1.0 and ref["C"][K] == 55.0  # sanity of the reference
    _assert_fusion_preserves_semantics(sdfg, 1, A=a, B=np.zeros(8), C=np.zeros(8))


def test_war_survives_downstream_simplify():
    """The reason the WAR happens-before edge exists: it must keep the ordering through
    LATER passes. Fuse the WAR, then run ``simplify()`` (which reorders / re-fuses), and
    the result must still match the untransformed reference. This is the cloudsc failure
    mode -- an unconstrained WAR that a downstream pass reorders."""
    sdfg, s1, s2 = _two_state("war_then_simplify")
    ar = s1.add_read("A")
    bw = s1.add_write("B")
    tr = s1.add_tasklet("r", {"i"}, {"o"}, "o = i * 3.0")
    s1.add_edge(ar, None, tr, "i", Memlet("A[k]"))
    s1.add_edge(tr, "o", bw, None, Memlet("B[k]"))

    aw = s2.add_write("A")
    tw = s2.add_tasklet("w", {}, {"o"}, "o = 11.0")
    s2.add_edge(tw, "o", aw, None, Memlet("A[k]"))
    sdfg.validate()

    a = np.arange(8, dtype=np.float64) + 1.0
    ref = _run(sdfg, "ref", A=a, B=np.zeros(8))

    fused = copy.deepcopy(sdfg)
    fused.apply_transformations_repeated(StateFusionExtended)
    fused.simplify()
    fused.validate()
    out = _run(fused, "fused_simplified", A=a, B=np.zeros(8))
    for name in ("A", "B"):
        assert np.allclose(out[name], ref[name], rtol=1e-13, atol=1e-13), (
            f"{name} diverges after fusion+simplify: {out[name]} vs ref {ref[name]}"
        )


def test_war_from_dace_program_matches_reference():
    """Frontend-built (``@dace.program``) WAR fixture -- hand-built SDFGs can miss the
    shapes the frontend actually emits. ``B = A + 1`` then ``A[:] = 9``: ``B`` must hold
    the OLD ``A``. Compare an un-transformed run against a StateFusionExtended-fused
    run."""
    import dace

    @dace.program
    def war_prog(A: dace.float64[8], B: dace.float64[8]):
        B[:] = A[:] + 1.0
        A[:] = 9.0

    base = war_prog.to_sdfg(simplify=False)
    base.validate()

    a0 = np.arange(8, dtype=np.float64) + 1.0
    ref_a, ref_b = a0.copy(), np.zeros(8, dtype=np.float64)
    ref_sdfg = copy.deepcopy(base)
    ref_sdfg.name = "war_prog_ref"
    ref_sdfg(A=ref_a, B=ref_b)

    fused = copy.deepcopy(base)
    fused.name = "war_prog_fused"
    fused.apply_transformations_repeated(StateFusionExtended)
    fused.validate()
    got_a, got_b = a0.copy(), np.zeros(8, dtype=np.float64)
    fused(A=got_a, B=got_b)

    assert np.allclose(ref_b, a0 + 1.0), f"reference itself is wrong: {ref_b}"
    assert np.allclose(got_a, ref_a) and np.allclose(got_b, ref_b), (
        f"@dace.program WAR diverges after fusion: A={got_a} vs {ref_a}, B={got_b} vs {ref_b}"
    )


# Structural pins. A numeric-only assertion is NOT sufficient for an ordering
# hazard: a fusion that forgot its happens-before edge still produces the right
# answer whenever codegen happens to emit the first state's components first.
# These tests assert the ordering PATH exists in the fused state (or that the
# fusion was refused), so an unwired dependency fails loudly.


def _fuse(sdfg: SDFG):
    """Fuse a private copy; return (fused_sdfg, single_state_or_None)."""
    fused = copy.deepcopy(sdfg)
    fused.apply_transformations_repeated(StateFusionExtended)
    fused.validate()
    states = list(fused.states())
    return fused, (states[0] if len(states) == 1 else None)


def _node_by(state, cls_or_data, want_write=None):
    """Find nodes by AccessNode data name or by node class."""
    out = []
    for n in state.nodes():
        if isinstance(cls_or_data, str):
            if isinstance(n, dnodes.AccessNode) and n.data == cls_or_data:
                if want_write is None or (state.in_degree(n) > 0) == want_write:
                    out.append(n)
        elif isinstance(n, cls_or_data):
            out.append(n)
    return out


def _assert_ordered_before(state, src, dst, what: str):
    assert nx.has_path(state._nx, src, dst), (
        f"{what}: no happens-before path {src} -> {dst} in the fused state (ordering edge missing)"
    )


def test_war_ordering_edge_wired_when_second_source_fans_out():
    """Pins the ``all_nodes_between`` trap: the second-state source ``X`` feeds BOTH the
    hazardous ``A`` write and an unrelated ``C`` write. A reachability probe that bails on
    the first non-matching sink silently drops the ordering edge. Assert the WAR edge is
    really wired (and numerics hold)."""
    sdfg = SDFG("war_fanout_source")
    for arr in ("A", "B", "C", "X"):
        sdfg.add_array(arr, [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)
    s1 = sdfg.add_state("read_A", is_start_block=True)
    s2 = sdfg.add_state("fanout_write")
    sdfg.add_edge(s1, s2, InterstateEdge())

    ar = s1.add_read("A")
    bw = s1.add_write("B")
    t1 = s1.add_tasklet("rd", {"_in"}, {"_out"}, "_out = _in")
    s1.add_edge(ar, None, t1, "_in", Memlet("A[k]"))
    s1.add_edge(t1, "_out", bw, None, Memlet("B[k]"))

    xr = s2.add_read("X")
    aw = s2.add_write("A")
    cw = s2.add_write("C")
    ta = s2.add_tasklet("wa", {"_in"}, {"_out"}, "_out = _in + 1.0")
    tc = s2.add_tasklet("wc", {"_in"}, {"_out"}, "_out = _in + 2.0")
    s2.add_edge(xr, None, ta, "_in", Memlet("X[k]"))
    s2.add_edge(ta, "_out", aw, None, Memlet("A[k]"))
    s2.add_edge(xr, None, tc, "_in", Memlet("X[k]"))
    s2.add_edge(tc, "_out", cw, None, Memlet("C[k]"))
    sdfg.validate()

    fused, st = _fuse(sdfg)
    if st is not None:  # if it fused, the ordering must be explicit
        reader_consumers = [n for n in st.nodes() if isinstance(n, dnodes.Tasklet) and n.label == "rd"]
        a_writes = _node_by(st, "A", want_write=True)
        assert reader_consumers and a_writes
        _assert_ordered_before(st, reader_consumers[0], a_writes[0], "WAR with fanned-out second source")

    a = np.arange(8, dtype=np.float64) + 1.0
    _assert_fusion_preserves_semantics(
        sdfg, fused.number_of_nodes(), A=a, B=np.zeros(8), C=np.zeros(8), X=np.arange(8, dtype=np.float64)
    )


def test_war_read_in_map_does_not_capture_second_state_into_scope():
    """Pins the scope-capture trap: when the first-state read feeds a Map, the ordering
    endpoint must be the map's EXIT, never its ENTRY. An edge leaving a MapEntry is inside
    that scope and drags the second-state subgraph into the map (``scope_dict`` recurses
    through every successor of an EntryNode) -- a silent miscompile ``validate()`` misses.
    Assert no second-state node ends up inside a map scope."""
    sdfg = SDFG("war_map_scope_capture")
    for arr in ("A", "B", "X"):
        sdfg.add_array(arr, [8], dtypes.float64)
    s1 = sdfg.add_state("map_read", is_start_block=True)
    s2 = sdfg.add_state("overwrite")
    sdfg.add_edge(s1, s2, InterstateEdge())

    ar = s1.add_access("A")
    bw = s1.add_access("B")
    me, mx = s1.add_map("rd", {"i": "0:8"})
    t = s1.add_tasklet("cp", {"_in"}, {"_out"}, "_out = _in")
    s1.add_memlet_path(ar, me, t, dst_conn="_in", memlet=Memlet("A[i]"))
    s1.add_memlet_path(t, mx, bw, src_conn="_out", memlet=Memlet("B[i]"))

    xr = s2.add_read("X")
    aw = s2.add_write("A")
    tw = s2.add_tasklet("wr", {"_in"}, {"_out"}, "_out = _in * 5.0")
    s2.add_edge(xr, None, tw, "_in", Memlet("X[0]"))
    s2.add_edge(tw, "_out", aw, None, Memlet("A[0]"))
    sdfg.validate()

    fused, st = _fuse(sdfg)
    if st is not None:
        scope = st.scope_dict()
        # The second-state nodes must stay at top level.
        for n in st.nodes():
            if isinstance(n, dnodes.Tasklet) and n.label == "wr":
                assert scope[n] is None, "second-state tasklet was captured into the map scope"
            if isinstance(n, dnodes.AccessNode) and n.data == "X":
                assert scope[n] is None, "second-state X was captured into the map scope"
        # No edge may leave a scope entry to a node outside that entry's scope.
        for e in st.edges():
            if isinstance(e.src, dnodes.EntryNode):
                assert scope[e.dst] is e.src, f"edge escapes scope: {e.src} -> {e.dst} (dst scope {scope[e.dst]})"

    a = np.arange(8, dtype=np.float64) + 1.0
    _assert_fusion_preserves_semantics(
        sdfg, fused.number_of_nodes(), A=a, B=np.zeros(8), X=np.arange(8, dtype=np.float64) + 3.0
    )


def test_war_not_exempted_when_read_is_in_a_different_component():
    """The ``value flows from first-produced data`` exemption must be a PATH property. Here
    the first state has TWO components: ``A -> t1 -> B`` (reads A) and ``t0 -> T``. The
    second state writes ``A`` from ``T``. ``T`` does order *itself*, but that path never
    touches the ``A`` reader, so the WAR is real: require either an ordering path or a
    refusal."""
    sdfg = SDFG("war_cross_component_exemption")
    for arr in ("A", "B"):
        sdfg.add_array(arr, [8], dtypes.float64)
    sdfg.add_transient("T", [8], dtypes.float64)
    s1 = sdfg.add_state("two_ccs", is_start_block=True)
    s2 = sdfg.add_state("write_A_from_T")
    sdfg.add_edge(s1, s2, InterstateEdge())

    ar = s1.add_read("A")
    bw = s1.add_write("B")
    t1 = s1.add_tasklet("rd", {"_in"}, {"_out"}, "_out = _in")
    s1.add_edge(ar, None, t1, "_in", Memlet("A[0:8]"))
    s1.add_edge(t1, "_out", bw, None, Memlet("B[0:8]"))
    tw = s1.add_access("T")
    t0 = s1.add_tasklet("mk", {}, {"_out"}, "_out = 4.0")
    s1.add_edge(t0, "_out", tw, None, Memlet("T[0]"))

    tr = s2.add_read("T")
    aw = s2.add_write("A")
    t2 = s2.add_tasklet("wr", {"_in"}, {"_out"}, "_out = _in + 1.0")
    s2.add_edge(tr, None, t2, "_in", Memlet("T[0]"))
    s2.add_edge(t2, "_out", aw, None, Memlet("A[0]"))
    sdfg.validate()

    fused, st = _fuse(sdfg)
    if st is not None:
        rd = [n for n in st.nodes() if isinstance(n, dnodes.Tasklet) and n.label == "rd"]
        a_writes = _node_by(st, "A", want_write=True)
        assert rd and a_writes
        _assert_ordered_before(st, rd[0], a_writes[0], "cross-component WAR must not be exempted")

    a = np.arange(8, dtype=np.float64) + 1.0
    _assert_fusion_preserves_semantics(sdfg, fused.number_of_nodes(), A=a, B=np.zeros(8))


def test_war_not_exempted_when_transient_is_rewritten_by_second_state():
    """Second variant of the exemption trap: the transient ``T`` the write flows from is
    RE-WRITTEN inside the second state (``X -> w1 -> T -> w2 -> A``), so nothing actually
    flows from the first state. A name-only exemption wrongly clears the WAR."""
    sdfg = SDFG("war_second_state_rewrites_transient")
    for arr in ("A", "B", "X"):
        sdfg.add_array(arr, [8], dtypes.float64)
    sdfg.add_transient("T", [8], dtypes.float64)
    s1 = sdfg.add_state("read_A_and_make_T", is_start_block=True)
    s2 = sdfg.add_state("rewrite_T_then_A")
    sdfg.add_edge(s1, s2, InterstateEdge())

    ar = s1.add_read("A")
    bw = s1.add_write("B")
    t1 = s1.add_tasklet("rd", {"_in"}, {"_out"}, "_out = _in")
    s1.add_edge(ar, None, t1, "_in", Memlet("A[0:8]"))
    s1.add_edge(t1, "_out", bw, None, Memlet("B[0:8]"))
    tprod = s1.add_access("T")
    p0 = s1.add_tasklet("mk", {}, {"_out"}, "_out = 2.0")
    s1.add_edge(p0, "_out", tprod, None, Memlet("T[0]"))

    xr = s2.add_read("X")
    tmid = s2.add_access("T")
    aw = s2.add_write("A")
    w1 = s2.add_tasklet("w1", {"_in"}, {"_out"}, "_out = _in")
    w2 = s2.add_tasklet("w2", {"_in"}, {"_out"}, "_out = _in + 1.0")
    s2.add_edge(xr, None, w1, "_in", Memlet("X[0]"))
    s2.add_edge(w1, "_out", tmid, None, Memlet("T[0]"))
    s2.add_edge(tmid, None, w2, "_in", Memlet("T[0]"))
    s2.add_edge(w2, "_out", aw, None, Memlet("A[0]"))
    sdfg.validate()

    fused, st = _fuse(sdfg)
    if st is not None:
        rd = [n for n in st.nodes() if isinstance(n, dnodes.Tasklet) and n.label == "rd"]
        a_writes = _node_by(st, "A", want_write=True)
        assert rd and a_writes
        _assert_ordered_before(st, rd[0], a_writes[0], "WAR exempted by a second-state-rewritten transient")

    a = np.arange(8, dtype=np.float64) + 1.0
    _assert_fusion_preserves_semantics(
        sdfg, fused.number_of_nodes(), A=a, B=np.zeros(8), X=np.arange(8, dtype=np.float64) + 5.0
    )


def test_war_detected_through_single_sided_copy_memlet():
    """An AccessNode->AccessNode copy written single-sided (``Memlet('Tm[0:8]')`` on
    ``A -> Tm``, naming only the destination) leaves ``src_subset`` unset. Without the
    other-side fallback the first-state READ of ``A`` is never recorded and the WAR is
    missed entirely."""
    sdfg = SDFG("war_single_sided_copy")
    sdfg.add_array("A", [8], dtypes.float64)
    sdfg.add_array("X", [8], dtypes.float64)
    sdfg.add_transient("Tm", [8], dtypes.float64)
    sdfg.add_array("B", [8], dtypes.float64)
    s1 = sdfg.add_state("copy_A", is_start_block=True)
    s2 = sdfg.add_state("overwrite_A")
    sdfg.add_edge(s1, s2, InterstateEdge())

    ar = s1.add_read("A")
    tm = s1.add_access("Tm")
    bw = s1.add_write("B")
    s1.add_edge(ar, None, tm, None, Memlet("Tm[0:8]"))  # single-sided: names the DST only
    tt = s1.add_tasklet("use", {"_in"}, {"_out"}, "_out = _in")
    s1.add_edge(tm, None, tt, "_in", Memlet("Tm[0]"))
    s1.add_edge(tt, "_out", bw, None, Memlet("B[0]"))

    xr = s2.add_read("X")
    aw = s2.add_write("A")
    tw = s2.add_tasklet("wr", {"_in"}, {"_out"}, "_out = _in * 2.0")
    s2.add_edge(xr, None, tw, "_in", Memlet("X[0]"))
    s2.add_edge(tw, "_out", aw, None, Memlet("A[0]"))
    sdfg.validate()

    fused, st = _fuse(sdfg)
    if st is not None:
        tms = _node_by(st, "Tm", want_write=True)
        a_writes = _node_by(st, "A", want_write=True)
        assert tms and a_writes
        _assert_ordered_before(st, tms[0], a_writes[0], "WAR through a single-sided copy memlet")

    a = np.arange(8, dtype=np.float64) + 1.0
    _assert_fusion_preserves_semantics(
        sdfg, fused.number_of_nodes(), A=a, B=np.zeros(8), X=np.arange(8, dtype=np.float64) + 7.0
    )


def test_war_read_through_a_view_orders_the_copy_out_of_the_view():
    """CloudSC ``ztold[:] = ztp1[jk, :]`` then ``ztp1[jk, :] = ...``: the read happens at the view's consumer."""
    sdfg = SDFG("war_read_through_view")
    sdfg.add_array("A", [2, 8], dtypes.float64)
    sdfg.add_array("Told", [8], dtypes.float64)
    sdfg.add_array("X", [8], dtypes.float64)
    sdfg.add_view("V", [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)
    s1 = sdfg.add_state("save_old_row", is_start_block=True)
    s2 = sdfg.add_state("overwrite_row")
    sdfg.add_edge(s1, s2, InterstateEdge())

    ar = s1.add_read("A")
    view = s1.add_access("V")
    told = s1.add_write("Told")
    s1.add_edge(ar, None, view, "views", Memlet("A[1, 0:8]"))
    s1.add_edge(view, None, told, None, Memlet("Told[0:8]"))

    xr = s2.add_read("X")
    aw = s2.add_write("A")
    tw = s2.add_tasklet("wr", {"_in"}, {"_out"}, "_out = _in * 2.0")
    s2.add_edge(xr, None, tw, "_in", Memlet("X[k]"))
    s2.add_edge(tw, "_out", aw, None, Memlet("A[1, k]"))
    sdfg.validate()

    fused, st = _fuse(sdfg)
    assert st is not None
    told_writes = _node_by(st, "Told", want_write=True)
    a_writes = _node_by(st, "A", want_write=True)
    assert len(told_writes) == 1 and len(a_writes) == 1
    _assert_ordered_before(st, told_writes[0], a_writes[0], "WAR read through a view")

    a = np.arange(16, dtype=np.float64).reshape(2, 8) + 1.0
    _assert_fusion_preserves_semantics(
        sdfg, fused.number_of_nodes(), A=a, Told=np.zeros(8), X=np.arange(8, dtype=np.float64) + 7.0
    )


def rebound_read_view(write_through_view: bool) -> SDFG:
    """Two statements that each bind their own read view ``V = H[1:9]``, as the frontend emits one view chain per
    statement (ICON velocity's ``h = ddqz_z_half[:, band, :]``): s1 ``T[i] = 2 * V[i]``, s2 ``B[i] = T[i] + V[i]``.

    With ``write_through_view`` s2 instead computes ``B[i] = T[i] + 1`` and overwrites ``H[1:9] = 7`` through a write
    view ``W`` -- a real overwrite of what s1 read, which must stay ordered."""
    sdfg = SDFG(f"rebound_read_view_{'write' if write_through_view else 'read'}")
    sdfg.add_array("H", [10], dtypes.float64)
    sdfg.add_array("B", [8], dtypes.float64)
    sdfg.add_transient("T", [8], dtypes.float64)
    sdfg.add_view("V", [8], dtypes.float64)
    sdfg.add_view("W", [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)
    s1 = sdfg.add_state("produce", is_start_block=True)
    s2 = sdfg.add_state("consume")
    sdfg.add_edge(s1, s2, InterstateEdge())

    view1 = s1.add_access("V")
    s1.add_edge(s1.add_read("H"), None, view1, "views", Memlet("H[1:9]"))
    me, mx = s1.add_map("m_produce", {"i": "0:8"})
    t1 = s1.add_tasklet("x2", {"_v": None}, {"_o": None}, "_o = 2.0 * _v")
    s1.add_memlet_path(view1, me, t1, dst_conn="_v", memlet=Memlet("V[i]"))
    s1.add_memlet_path(t1, mx, s1.add_write("T"), src_conn="_o", memlet=Memlet("T[i]"))

    me2, mx2 = s2.add_map("m_consume", {"i": "0:8"})
    if write_through_view:
        t2 = s2.add_tasklet("add", {"_t": None}, {"_o": None}, "_o = _t + 1.0")
    else:
        t2 = s2.add_tasklet("add", {"_t": None, "_v": None}, {"_o": None}, "_o = _t + _v")
        view2 = s2.add_access("V")
        s2.add_edge(s2.add_read("H"), None, view2, "views", Memlet("H[1:9]"))
        s2.add_memlet_path(view2, me2, t2, dst_conn="_v", memlet=Memlet("V[i]"))
    s2.add_memlet_path(s2.add_read("T"), me2, t2, dst_conn="_t", memlet=Memlet("T[i]"))
    s2.add_memlet_path(t2, mx2, s2.add_write("B"), src_conn="_o", memlet=Memlet("B[i]"))
    if write_through_view:
        wview = s2.add_access("W")
        me3, mx3 = s2.add_map("m_overwrite", {"i": "0:8"})
        t3 = s2.add_tasklet("set", {}, {"_o": None}, "_o = 7.0")
        s2.add_memlet_path(me3, t3, memlet=Memlet())
        s2.add_memlet_path(t3, mx3, wview, src_conn="_o", memlet=Memlet("W[i]"))
        s2.add_edge(wview, "views", s2.add_write("H"), None, Memlet("H[1:9]"))
    sdfg.validate()
    return sdfg


def test_rebinding_a_read_view_is_neither_a_write_nor_a_hazard():
    """Each statement re-binds the read view ``V``. The binding edge ``H -> V`` is a pointer, not a write, so the
    two states share no WAR/WAW hazard: the fusion must add no ordering edge. ICON velocity got two WAR edges
    (first reader -> the second ``H`` source) and two WAW edges per rebound view, which hung the first Map's exit
    on a read-only source of the second Map and kept MapFusion from fusing the pair."""
    sdfg = rebound_read_view(write_through_view=False)
    fused, st = _fuse(sdfg)
    assert st is not None, "the two states should fuse"
    empty = [(e.src, e.dst) for e in st.edges() if e.data.is_empty() and e.src_conn is None and e.dst_conn is None]
    assert not empty, f"rebinding a read view is no hazard, yet ordering edges were added: {empty}"

    h = np.arange(10, dtype=np.float64) + 1.0
    _assert_fusion_preserves_semantics(sdfg, 1, H=h, B=np.zeros(8))


def test_writing_through_a_view_still_orders_the_overwrite_after_the_read():
    """Control for the test above: the second state also overwrites ``H[1:9]`` through a WRITE view. That is a
    real WAR against the first state's read of ``V`` and must stay ordered after it."""
    sdfg = rebound_read_view(write_through_view=True)
    fused, st = _fuse(sdfg)
    if st is not None:
        x2 = next(n for n in st.nodes() if isinstance(n, dnodes.Tasklet) and n.label == "x2")
        h_writes = [n for n in _node_by(st, "H", want_write=True) if st.in_degree(n) > 0]
        assert len(h_writes) == 1
        _assert_ordered_before(st, x2, h_writes[0], "WAR through a write view")

    h = np.arange(10, dtype=np.float64) + 1.0
    _assert_fusion_preserves_semantics(sdfg, fused.number_of_nodes(), H=h, B=np.zeros(8))


# Determinism. The pass reads several decisions out of `set`s -- of AccessNodes, which
# hash by ``id()``, and of data names, whose hash is salted per process. Both iterate in a
# different order on a different run, so the same SDFG used to fuse on one run and not on
# the next (TSVC ``s253``). These tests pin that the answer depends on the SDFG only.


def _structural_fingerprint(sdfg: SDFG) -> str:
    """Node order, edge order and subsets -- everything a set-order flip would perturb."""
    parts = []
    for state in sdfg.states():
        parts.append(f"STATE {state.label}")
        for idx, node in enumerate(state.nodes()):
            parts.append(f"  N{idx} {type(node).__name__} {node}")
        parts.extend(
            f"  E {state.node_id(edge.src)}[{edge.src_conn}] -> "
            f"{state.node_id(edge.dst)}[{edge.dst_conn}] "
            f"{'EMPTY' if edge.data.is_empty() else edge.data}"
            for edge in state.edges()
        )
    return "\n".join(parts)


def _two_ordering_candidates() -> SDFG:
    """First state: ``d = A + 1``; ``t1 = d * 2``; ``t2 = d * 3``. Second: ``d = t1 - 1``;
    ``E = t2 / 2``.

    Both ``t1`` and ``t2`` are match nodes (written by the first state, read by the second),
    and the write-write hazard on ``d`` reaches both of them in the first state. But only
    ``t1`` carries the ordering through in the second state: ``t1 -> d`` exists there,
    ``t2 -> d`` does not. So the two candidates give OPPOSITE verdicts, and picking "the
    first one" means picking whichever the set yielded -- the ``s253`` failure mode.
    ``t1`` proves the two writes of ``d`` are ordered, so the correct answer is to fuse.
    """
    sdfg = SDFG("two_ordering_candidates")
    for arr in ("A", "d", "t1", "t2", "E"):
        sdfg.add_array(arr, [8], dtypes.float64)
    s1 = sdfg.add_state("first", is_start_block=True)
    s2 = sdfg.add_state("second")
    sdfg.add_edge(s1, s2, InterstateEdge())

    def chain(state, label, src_node, dst, expr):
        entry, exit_ = state.add_map(label, {"i": "0:8"})
        tasklet = state.add_tasklet(label, {"_in"}, {"_out"}, expr)
        write = state.add_access(dst)
        state.add_memlet_path(src_node, entry, tasklet, dst_conn="_in", memlet=Memlet(f"{src_node.data}[i]"))
        state.add_memlet_path(tasklet, exit_, write, src_conn="_out", memlet=Memlet(f"{dst}[i]"))
        return write

    dw = chain(s1, "mk_d", s1.add_access("A"), "d", "_out = _in + 1.0")
    chain(s1, "mk_t1", dw, "t1", "_out = _in * 2.0")
    chain(s1, "mk_t2", dw, "t2", "_out = _in * 3.0")
    chain(s2, "use_t1", s2.add_access("t1"), "d", "_out = _in - 1.0")
    chain(s2, "use_t2", s2.add_access("t2"), "E", "_out = _in / 2.0")
    sdfg.validate()
    return sdfg


def test_ordering_is_proven_by_any_candidate_not_just_the_first():
    """One match node proving the ordering is enough, whichever position it sits in.

    Deciding on the first candidate alone made this SDFG fuse or not fuse depending on the
    process' string-hash seed. ``t1`` proves the two writes to ``d`` are ordered, so the
    states must fuse -- on every run."""
    sdfg = _two_ordering_candidates()
    arrays = {"A": np.arange(8, dtype=np.float64) + 1.0}
    _assert_fusion_preserves_semantics(sdfg, 1, **arrays)


def test_fusion_result_is_reproducible_across_heap_layouts():
    """Deep copies put structurally identical nodes at different addresses, which is exactly
    what makes an ``id()``-keyed set iterate differently between two runs. Every copy has to
    fuse into the same graph, down to node and edge order."""
    base = _two_ordering_candidates()
    fingerprints = set()
    for idx in range(8):
        churn = [object() for _ in range(500 * (idx + 1))]  # move the next allocations around
        work = copy.deepcopy(base)
        work.name = f"{base.name}_{idx}"
        work.apply_transformations_repeated(StateFusionExtended)
        work.validate()
        fingerprints.add(_structural_fingerprint(work))
        del churn
    assert len(fingerprints) == 1, f"StateFusionExtended produced {len(fingerprints)} different results"


def test_happens_before_edges_are_recorded_in_a_stable_order():
    """Several WAR/WAW hazards at once: the edges they produce must be inserted in the same
    order every time, since that order ends up in the fused state and downstream passes read
    it."""

    def build():
        sdfg = SDFG("many_hazards")
        for arr in ("a", "b", "c", "d"):
            sdfg.add_array(arr, [8], dtypes.float64)
        s1 = sdfg.add_state("s1", is_start_block=True)
        s2 = sdfg.add_state("s2")
        sdfg.add_edge(s1, s2, InterstateEdge())
        for state, pairs, expr in (
            (s1, (("a", "c"), ("b", "c"), ("a", "d")), "_out = _in + 1.0"),
            (s2, (("c", "a"), ("d", "b"), ("c", "b")), "_out = _in * 2.0"),
        ):
            for idx, (src, dst) in enumerate(pairs):
                read, write = state.add_access(src), state.add_access(dst)
                entry, exit_ = state.add_map(f"m{idx}_{src}{dst}", {"i": "0:8"})
                tasklet = state.add_tasklet(f"t{idx}", {"_in"}, {"_out"}, expr)
                state.add_memlet_path(read, entry, tasklet, dst_conn="_in", memlet=Memlet(f"{src}[i]"))
                state.add_memlet_path(tasklet, exit_, write, src_conn="_out", memlet=Memlet(f"{dst}[i]"))
        sdfg.validate()
        return sdfg

    fingerprints = set()
    for idx in range(6):
        churn = [object() for _ in range(400 * (idx + 1))]
        work = build()
        work.name = f"many_hazards_{idx}"
        work.apply_transformations_repeated(StateFusionExtended)
        work.validate()
        fingerprints.add(_structural_fingerprint(work))
        del churn
    assert len(fingerprints) == 1, f"the happens-before edges landed in {len(fingerprints)} different arrangements"


def test_a_container_written_only_inside_a_scope_keeps_its_reader_after_it():
    """The first state writes ``t`` only inside a map (a size-1 kernel the offload wraps around host code,
    whose ``t`` node is the map's own); the second copies ``t`` out. No node of the first state can take
    the reader's merge or ordering, so the fused copy ran unordered against the map, and on the GPU read
    ``t`` before the kernel wrote it (HB crc16 through CPF hip: 65535 instead of 26875)."""
    sdfg = SDFG("scoped_write_then_copy")
    sdfg.add_array("A", [1], dtypes.float64)
    sdfg.add_array("B", [1], dtypes.float64)
    sdfg.add_array("out", [1], dtypes.float64)
    sdfg.add_array("t", [1], dtypes.float64, transient=True)
    first = sdfg.add_state("kernel")
    entry, exit_node = first.add_map("size1", {"w": "0:1"})
    produce = first.add_tasklet("produce", {"a"}, {"o"}, "o = a + 1.0")
    consume = first.add_tasklet("consume", {"x"}, {"o"}, "o = 2.0 * x")
    inside = first.add_access("t")
    first.add_memlet_path(first.add_read("A"), entry, produce, dst_conn="a", memlet=Memlet("A[0]"))
    first.add_edge(produce, "o", inside, None, Memlet("t[0]"))
    first.add_edge(inside, None, consume, "x", Memlet("t[0]"))
    first.add_memlet_path(consume, exit_node, first.add_write("B"), src_conn="o", memlet=Memlet("B[0]"))
    second = sdfg.add_state_after(first, "copy_out")
    second.add_nedge(second.add_read("t"), second.add_write("out"), Memlet("t[0]"))
    sdfg.validate()

    sdfg.apply_transformations_repeated(StateFusionExtended)
    sdfg.validate()
    for state in sdfg.states():
        readers = [n for n in state.data_nodes() if n.data == "t" and state.in_degree(n) == 0]
        exits = [n for n in state.nodes() if isinstance(n, dnodes.MapExit)]
        for reader in readers if exits else []:
            assert any(nx.has_path(state._nx, x, reader) for x in exits), (
                f"{state.label}: the copy of t is not ordered after the map that writes it"
            )


def test_extended_fusion_orders_a_reused_transient():
    """Both states write then read ``tmp``; the second write must wait for the first state's read."""
    sdfg = SDFG("state_fusion_reused_transient")
    sdfg.add_array("A", [4], dtypes.float64)
    sdfg.add_array("B", [4], dtypes.float64)
    sdfg.add_scalar("tmp", dtypes.float64, transient=True)

    s1 = sdfg.add_state("c0", is_start_block=True)
    s2 = sdfg.add_state_after(s1, "c1")
    for st, idx in ((s1, 0), (s2, 1)):
        tmp = st.add_access("tmp")
        load = st.add_tasklet(f"load{idx}", {"_i"}, {"_o"}, "_o = _i * 2.0")
        store = st.add_tasklet(f"store{idx}", {"_i"}, {"_o"}, "_o = _i")
        st.add_edge(st.add_read("A"), None, load, "_i", Memlet(f"A[{idx}]"))
        st.add_edge(load, "_o", tmp, None, Memlet("tmp[0]"))
        st.add_edge(tmp, None, store, "_i", Memlet("tmp[0]"))
        st.add_edge(store, "_o", st.add_write("B"), None, Memlet(f"B[{idx}]"))

    assert sdfg.apply_transformations_repeated(StateFusionExtended) == 1
    A = np.array([10.0, 20.0, 30.0, 40.0])
    B = np.zeros(4)
    sdfg(A=A, B=B)
    assert B[0] == 20.0 and B[1] == 40.0


def test_extended_fusion_orders_a_transient_with_two_producers():
    """The first state writes ``t[0]`` and ``t[1]`` through two access nodes and reads both; the second state writes
    ``t[0]`` again, which must wait for that read."""
    sdfg = SDFG("state_fusion_two_producers")
    sdfg.add_array("arr", [8], dtypes.float64)
    sdfg.add_array("out1", [1], dtypes.float64)
    sdfg.add_array("out2", [1], dtypes.float64)
    sdfg.add_transient("t", [2], dtypes.float64)

    s1 = sdfg.add_state("s1", is_start_block=True)
    arr = s1.add_read("arr")
    reader = s1.add_tasklet("rd", {"i0", "i1"}, {"o"}, "o = i0 + i1")
    for k in range(2):
        write = s1.add_tasklet(f"w{k}", {"i"}, {"o"}, "o = i")
        t = s1.add_access("t")
        s1.add_edge(arr, None, write, "i", Memlet(f"arr[{k}]"))
        s1.add_edge(write, "o", t, None, Memlet(f"t[{k}]"))
        s1.add_edge(t, None, reader, f"i{k}", Memlet(f"t[{k}]"))
    s1.add_edge(reader, "o", s1.add_write("out1"), None, Memlet("out1[0]"))

    s2 = sdfg.add_state_after(s1, "s2")
    t = s2.add_access("t")
    write = s2.add_tasklet("w2", {"i"}, {"o"}, "o = i")
    copy = s2.add_tasklet("r2", {"i"}, {"o"}, "o = i")
    s2.add_edge(s2.add_read("arr"), None, write, "i", Memlet("arr[2]"))
    s2.add_edge(write, "o", t, None, Memlet("t[0]"))
    s2.add_edge(t, None, copy, "i", Memlet("t[0]"))
    s2.add_edge(copy, "o", s2.add_write("out2"), None, Memlet("out2[0]"))

    sdfg.apply_transformations_repeated(StateFusionExtended)
    out1, out2 = np.zeros(1), np.zeros(1)
    sdfg(arr=np.arange(8, dtype=np.float64), out1=out1, out2=out2)
    assert out1[0] == 1.0 and out2[0] == 2.0


def test_extended_fusion_compares_a_copy_at_its_destination():
    # ``A[5:10] -> B`` writes ``B[0:5]``, which the second state writes again: the writes must be ordered
    sdfg = SDFG("extended_copy_other_subset")
    sdfg.add_array("A", [10], dtypes.float64)
    sdfg.add_array("B", [5], dtypes.float64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s1.add_nedge(s1.add_read("A"), s1.add_write("B"), Memlet("A[5:10]"))
    s2 = sdfg.add_state_after(s1, "s2")
    s2.add_mapped_tasklet("w", {"i": "0:5"}, {}, "b = 1.0", {"b": Memlet("B[i]")}, external_edges=True)
    sdfg.validate()

    sdfg.apply_transformations_repeated(StateFusionExtended)
    for state in sdfg.states():
        writers = [n for n in state.data_nodes() if n.data == "B" and state.in_degree(n) > 0]
        assert all(nx.has_path(state.nx, a, b) or nx.has_path(state.nx, b, a) for a in writers for b in writers)


def test_extended_fusion_orders_a_writer_its_ordered_sibling_does_not_cover():
    # ``B[0]`` reaches the second state through ``C``; its sibling ``B[1]`` writer does not, and the second state
    # writes ``B[1]``
    sdfg = SDFG("extended_fusion_orders_a_writer_its")
    sdfg.add_array("A", [1], dtypes.float64)
    sdfg.add_array("B", [2], dtypes.float64)
    sdfg.add_array("C", [1], dtypes.float64)
    first = sdfg.add_state("first", is_start_block=True)
    a = first.add_read("A")
    t0 = first.add_tasklet("w0", {"i"}, {"o"}, "o = i")
    first.add_edge(a, None, t0, "i", Memlet("A[0]"))
    b0 = first.add_access("B")
    first.add_edge(t0, "o", b0, None, Memlet("B[0]"))
    copy = first.add_tasklet("cp", {"i"}, {"o"}, "o = i")
    first.add_edge(b0, None, copy, "i", Memlet("B[0]"))
    first.add_edge(copy, "o", first.add_write("C"), None, Memlet("C[0]"))
    t1 = first.add_tasklet("w1", {"i"}, {"o"}, "o = i + 1")
    first.add_edge(a, None, t1, "i", Memlet("A[0]"))
    first.add_edge(t1, "o", first.add_write("B"), None, Memlet("B[1]"))
    second = sdfg.add_state_after(first, "second")
    t2 = second.add_tasklet("w2", {"i"}, {"o"}, "o = i")
    second.add_edge(second.add_read("C"), None, t2, "i", Memlet("C[0]"))
    second.add_edge(t2, "o", second.add_write("B"), None, Memlet("B[1]"))
    sdfg.validate()

    sdfg.apply_transformations_repeated(StateFusionExtended)
    for state in sdfg.states():
        writers = [
            n for n in state.data_nodes() if n.data == "B" and any(str(e.data.subset) == "1" for e in state.in_edges(n))
        ]
        assert all(
            nx.has_path(state.nx, a, b) or nx.has_path(state.nx, b, a) for a in writers for b in writers if a is not b
        )


def test_extended_fusion_a_read_behind_an_ordering_edge_is_a_read():
    # ``B`` is only read in the first state; its one in-edge orders, it writes nothing
    sdfg = SDFG("extended_fusion_a_read_behind_an_orderin")
    for name in "ABC":
        sdfg.add_array(name, [1], dtypes.float64)
    first = sdfg.add_state("first", is_start_block=True)
    b = first.add_access("B")
    first.add_nedge(first.add_access("A"), b, Memlet())
    read = first.add_tasklet("rd", {"i"}, {"o"}, "o = i")
    first.add_edge(b, None, read, "i", Memlet("B[0]"))
    first.add_edge(read, "o", first.add_write("C"), None, Memlet("C[0]"))
    second = sdfg.add_state_after(first, "second")
    write = second.add_tasklet("w", {}, {"o"}, "o = 7.0")
    second.add_edge(write, "o", second.add_write("B"), None, Memlet("B[0]"))
    sdfg.validate()

    sdfg.apply_transformations_repeated(StateFusionExtended)
    for state in sdfg.states():
        tasklets = {n.label: n for n in state.nodes() if isinstance(n, dnodes.Tasklet)}
        if tasklets.keys() == {"rd", "w"}:
            assert nx.has_path(state.nx, tasklets["rd"], tasklets["w"])


def test_extended_fusion_orders_a_fanned_out_read_before_an_in_place_write():
    """``s1`` reads ``A[k]`` in two tasklets; ``s2`` does ``A[k] = A[k] + 1``. The fusion orders every first-state
    reader of ``A`` before the overwrite, so both copies still see the old value."""
    sdfg = SDFG("state_fusion_war_ordering")
    sdfg.add_array("A", [8], dtypes.float64)
    sdfg.add_array("B", [8], dtypes.float64)
    sdfg.add_array("C", [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)

    s1 = sdfg.add_state("read_A", is_start_block=True)
    s2 = sdfg.add_state("increment_A")
    sdfg.add_edge(s1, s2, InterstateEdge())

    ar_b = s1.add_read("A")
    bw = s1.add_write("B")
    tb = s1.add_tasklet("rb", {"_in"}, {"_out"}, "_out = _in")
    s1.add_edge(ar_b, None, tb, "_in", Memlet("A[k]"))
    s1.add_edge(tb, "_out", bw, None, Memlet("B[k]"))

    ar_c = s1.add_read("A")
    cw = s1.add_write("C")
    tc = s1.add_tasklet("rc", {"_in"}, {"_out"}, "_out = _in")
    s1.add_edge(ar_c, None, tc, "_in", Memlet("A[k]"))
    s1.add_edge(tc, "_out", cw, None, Memlet("C[k]"))

    ar2 = s2.add_read("A")
    aw2 = s2.add_write("A")
    ti = s2.add_tasklet("inc", {"_in"}, {"_out"}, "_out = _in + 1.0")
    s2.add_edge(ar2, None, ti, "_in", Memlet("A[k]"))
    s2.add_edge(ti, "_out", aw2, None, Memlet("A[k]"))
    sdfg.validate()

    a = np.arange(8, dtype=np.float64) + 1.0
    ref = _run(sdfg, "ref", A=a, B=np.zeros(8), C=np.zeros(8))
    assert ref["B"][K] == ref["C"][K] == K + 1.0 and ref["A"][K] == K + 2.0
    _assert_fusion_preserves_semantics(sdfg, 1, A=a, B=np.zeros(8), C=np.zeros(8))


def test_extended_fusion_orders_a_rewrite_whose_source_feeds_other_outputs():
    """The first state fills ``A``; the second rewrites it from ``X``, which also feeds ``C``. The rewrite's
    source reaches a sink other than ``A``, which must not stop the first write being ordered before it."""
    sdfg = SDFG("extended_fusion_rewrite_with_fan_out")
    for name in ("A", "C", "X"):
        sdfg.add_array(name, [10], dtypes.float64)
    first = sdfg.add_state("first")
    second = sdfg.add_state("second")
    sdfg.add_edge(first, second, InterstateEdge())

    first.add_mapped_tasklet("fill", {"i": "0:10"}, {}, "a = 0", {"a": Memlet("A[i]")}, external_edges=True)
    second.add_mapped_tasklet(
        "rewrite",
        {"i": "0:10"},
        {"x": Memlet("X[i]")},
        "a = x\nc = x",
        {"a": Memlet("A[i]"), "c": Memlet("C[i]")},
        external_edges=True,
    )
    first_a = next(n for n in first.data_nodes() if n.data == "A")
    second_a = next(n for n in second.data_nodes() if n.data == "A")

    assert sdfg.apply_transformations(StateFusionExtended) == 1
    (fused,) = sdfg.states()
    assert nx.has_path(fused.nx, first_a, second_a)

    x = np.arange(10, dtype=np.float64) + 1
    a, c = np.full(10, -1.0), np.zeros(10)
    sdfg(A=a, C=c, X=x)
    assert np.array_equal(a, x) and np.array_equal(c, x)


def _start_state_with_assignment(name: str, rhs: str):
    """``s1: A = B + 1``, then ``m = rhs`` on the edge out of the start state, then ``s2: C = A * m``."""
    sdfg = SDFG(name)
    for arr in ("A", "B", "C"):
        sdfg.add_array(arr, [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)
    sdfg.add_symbol("m", dtypes.int64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge(assignments={"m": rhs}))
    s1.add_mapped_tasklet(
        "inc", {"i": "0:8"}, {"b": Memlet("B[i]")}, "a = b + 1", {"a": Memlet("A[i]")}, external_edges=True
    )
    s2.add_mapped_tasklet(
        "scale", {"i": "0:8"}, {"a": Memlet("A[i]")}, "c = a * m", {"c": Memlet("C[i]")}, external_edges=True
    )
    return sdfg


def test_extended_fusion_moves_a_start_state_edge_assignment_into_a_new_predecessor():
    """The first state has no predecessor to absorb ``m = k + 1``: an empty one is added to carry it."""
    sdfg = _start_state_with_assignment("sfx_start_assignment", "k + 1")
    B = np.arange(8, dtype=np.float64)
    ref = _run(sdfg, "ref", A=np.zeros(8), B=B, C=np.zeros(8))
    plain = copy.deepcopy(sdfg)
    plain.apply_transformations_repeated(StateFusionExtended)
    assert sum(1 for st in plain.states() if not st.is_empty()) == 2  # main's behaviour: refused
    fused = copy.deepcopy(sdfg)
    fused.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    assert sum(1 for st in fused.states() if not st.is_empty()) == 1
    out = _run(fused, "fused", A=np.zeros(8), B=B, C=np.zeros(8))
    for name in ref:
        np.testing.assert_array_equal(out[name], ref[name])


def test_extended_fusion_keeps_a_start_state_edge_assignment_that_reads_its_writes():
    """``m = A[0]`` reads what the first state writes: moving it before the state would read stale data."""
    sdfg = _start_state_with_assignment("sfx_start_assignment_reads", "int(A[0])")
    fused = copy.deepcopy(sdfg)
    fused.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    assert sum(1 for st in fused.states() if not st.is_empty()) == 2


def test_extended_fusion_orders_an_array_accumulation_after_its_seed():
    """``A[:] = 0`` then ``A[i] (+)= B[i, j]``: with ``order_array_seeds`` the states fuse, the accumulation
    ordered after the fill; plain fusion keeps them apart."""
    sdfg = SDFG("sfx_array_seed")
    sdfg.add_array("A", [8], dtypes.float64)
    sdfg.add_array("B", [8, 8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, InterstateEdge())
    s1.add_mapped_tasklet("zero", {"i": "0:8"}, {}, "a = 0.0", {"a": Memlet("A[i]")}, external_edges=True)
    s2.add_mapped_tasklet(
        "acc",
        {"i": "0:8", "j": "0:8"},
        {"b": Memlet("B[i, j]")},
        "a = b",
        {"a": Memlet("A[i]", wcr="lambda x, y: x + y")},
        external_edges=True,
    )
    B = np.random.default_rng(5).random((8, 8))
    ref = _run(sdfg, "ref", A=np.ones(8), B=B)
    plain = copy.deepcopy(sdfg)
    plain.apply_transformations_repeated(StateFusionExtended)
    assert plain.number_of_nodes() == 2
    fused = copy.deepcopy(sdfg)
    fused.apply_transformations_repeated(StateFusionExtended, options={"order_array_seeds": True})
    assert fused.number_of_nodes() == 1
    fused.validate()
    out = _run(fused, "fused", A=np.ones(8), B=B)
    np.testing.assert_allclose(out["A"], ref["A"])
    np.testing.assert_allclose(out["A"], B.sum(axis=1))


def _sliced_build(name: str, second_reads: bool):
    """``s1: T[0] = B[0]; T[1] = B[1]`` (two producers of disjoint slices), ``s2: T[2] = B[2]`` and, if
    ``second_reads``, also ``C[0] = T[0] + T[1]``; ``s3: C[1:4] = T``."""
    sdfg = SDFG(name)
    sdfg.add_array("B", [8], dtypes.float64)
    sdfg.add_array("C", [8], dtypes.float64)
    sdfg.add_array("T", [3], dtypes.float64, transient=True)
    sdfg.add_symbol("k", dtypes.int64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s2 = sdfg.add_state("s2")
    s3 = sdfg.add_state("s3")
    sdfg.add_edge(s1, s2, InterstateEdge())
    sdfg.add_edge(s2, s3, InterstateEdge())
    for st, idx in ((s1, 0), (s1, 1), (s2, 2)):
        st.add_nedge(st.add_read("B"), st.add_write("T"), Memlet(f"B[{idx}] -> [{idx}]"))
    if second_reads:
        t = s2.add_read("T")
        tasklet = s2.add_tasklet("sum", {"a", "b"}, {"c"}, "c = a + b")
        s2.add_edge(t, None, tasklet, "a", Memlet("T[0]"))
        s2.add_edge(t, None, tasklet, "b", Memlet("T[1]"))
        s2.add_edge(tasklet, "c", s2.add_write("C"), None, Memlet("C[0]"))
    s3.add_nedge(s3.add_read("T"), s3.add_write("C"), Memlet("T[0:3] -> [1:4]"))
    return sdfg


def test_extended_fusion_fuses_a_transient_built_from_disjoint_slices():
    sdfg = _sliced_build("sfx_disjoint_slices", second_reads=False)
    B = np.arange(8, dtype=np.float64) + 1.0
    ref = _run(sdfg, "ref", B=B, C=np.zeros(8))
    s1, s2 = (next(st for st in sdfg.states() if st.label == label) for label in ("s1", "s2"))
    assert not StateFusionExtended.can_be_applied_to(sdfg, first_state=s1, second_state=s2)
    options = {"aggressive_merges": True}
    assert StateFusionExtended.can_be_applied_to(sdfg, options=options, first_state=s1, second_state=s2)
    fused = copy.deepcopy(sdfg)
    f1, f2 = (next(st for st in fused.states() if st.label == label) for label in ("s1", "s2"))
    StateFusionExtended.apply_to(fused, options=options, first_state=f1, second_state=f2)
    assert fused.number_of_nodes() == 2
    fused.validate()
    np.testing.assert_array_equal(_run(fused, "fused", B=B, C=np.zeros(8))["C"], ref["C"])


def test_extended_fusion_keeps_a_sliced_transient_the_second_state_reads():
    sdfg = _sliced_build("sfx_disjoint_slices_read", second_reads=True)
    B = np.arange(8, dtype=np.float64) + 1.0
    ref = _run(sdfg, "ref", B=B, C=np.zeros(8))
    fused = copy.deepcopy(sdfg)
    fused.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    fused.validate()
    np.testing.assert_array_equal(_run(fused, "fused", B=B, C=np.zeros(8))["C"], ref["C"])


def _aggressive_fusion_matches(sdfg: SDFG, **arrays):
    """Canon's options fuse ``sdfg`` into one state that computes what the two states compute."""
    ref = _run(sdfg, "ref", **arrays)
    fused = copy.deepcopy(sdfg)
    fused.apply_transformations_repeated(
        StateFusionExtended, options={"aggressive_merges": True, "order_array_seeds": True}
    )
    assert fused.number_of_nodes() == 1
    fused.validate()
    out = _run(fused, "fused", **arrays)
    for name in arrays:
        np.testing.assert_array_equal(out[name], ref[name])


def test_disjoint_producers_a_scatter_reads_back_become_one_access_node():
    """``s1: T[0:8] = A; T[8] = 0`` (two producers), ``s2: T[P[i]] (+)= A[i]; B = T[0:8]``."""
    sdfg = SDFG("sfx_disjoint_producers_scatter")
    sdfg.add_array("A", [8], dtypes.float64)
    sdfg.add_array("B", [8], dtypes.float64)
    sdfg.add_array("P", [8], dtypes.int64)
    sdfg.add_transient("T", [9], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    s1.add_mapped_tasklet(
        "cp", {"i": "0:8"}, {"a": Memlet("A[i]")}, "t = a", {"t": Memlet("T[i]")}, external_edges=True
    )
    zero = s1.add_tasklet("zero", {}, {"o"}, "o = 0.0")
    s1.add_edge(zero, "o", s1.add_write("T"), None, Memlet("T[8]"))
    s2 = sdfg.add_state_after(s1, "s2")
    t = s2.add_access("T")
    entry, exit_ = s2.add_map("scatter", {"i": "0:8"})
    add = s2.add_tasklet("add", {"a", "p"}, {"o"}, "o[p] = a")
    s2.add_memlet_path(s2.add_read("A"), entry, add, dst_conn="a", memlet=Memlet("A[i]"))
    s2.add_memlet_path(s2.add_read("P"), entry, add, dst_conn="p", memlet=Memlet("P[i]"))
    s2.add_memlet_path(add, exit_, t, src_conn="o", memlet=Memlet("T[0:9]", wcr="lambda a, b: a + b", dynamic=True))
    s2.add_nedge(t, s2.add_write("B"), Memlet("T[0:8] -> [0:8]"))

    A = np.random.default_rng(3).random(8)
    _aggressive_fusion_matches(sdfg, A=A, B=np.zeros(8), P=np.array([0, 0, 2, 8, 4, 8, 6, 7], dtype=np.int64))


def test_a_container_written_then_read_is_rewritten_after_its_reads():
    """``s1: C = T; R = 2 * C``, ``s2: C = C + R``: the in-place rewrite is ordered after the read of ``C``."""
    sdfg = SDFG("sfx_written_read_rewritten")
    sdfg.add_array("A", [8], dtypes.float64)
    sdfg.add_array("C", [8], dtypes.float64)
    sdfg.add_transient("T", [8], dtypes.float64)
    sdfg.add_transient("R", [8], dtypes.float64)
    sdfg.add_symbol("k", dtypes.int64)
    s1 = sdfg.add_state("s1", is_start_block=True)
    t = s1.add_access("T")
    s1.add_mapped_tasklet(
        "inc",
        {"i": "0:8"},
        {"a": Memlet("A[i]")},
        "t = a + 1",
        {"t": Memlet("T[i]")},
        external_edges=True,
        output_nodes={"T": t},
    )
    c = s1.add_access("C")
    s1.add_nedge(t, c, Memlet("T[0:8] -> [0:8]"))
    s1.add_mapped_tasklet(
        "dbl",
        {"i": "0:8"},
        {"c": Memlet("C[i]")},
        "r = 2 * c",
        {"r": Memlet("R[i]")},
        external_edges=True,
        input_nodes={"C": c},
    )
    s2 = sdfg.add_state_after(s1, "s2")
    s2.add_mapped_tasklet(
        "acc",
        {"i": "0:8"},
        {"c": Memlet("C[i]"), "r": Memlet("R[i]")},
        "o = c + r",
        {"o": Memlet("C[i]")},
        external_edges=True,
    )

    _aggressive_fusion_matches(sdfg, A=np.random.default_rng(4).random(8), C=np.zeros(8))


def test_a_scope_reading_what_the_first_state_wrote_stays_behind_it():
    """A read only an in-scope access node holds has no top-level node to be ordered through."""
    sdfg = SDFG("scoped_read_after_write")
    sdfg.add_transient("c", [4], dtypes.typeclass(float))
    sdfg.add_array("out", [4], dtypes.typeclass(float))
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")
    entry, exit_node = first.add_map("write", {"i": "0:4"})
    tasklet = first.add_tasklet("produce", {}, {"o"}, "o = i")
    first.add_nedge(entry, tasklet, Memlet())
    first.add_memlet_path(tasklet, exit_node, first.add_write("c"), src_conn="o", memlet=Memlet("c[i]"))
    entry, exit_node = second.add_map("read", {"i": "0:4"})
    tasklet = second.add_tasklet("consume", {"v"}, {"o"}, "o = v * 2")
    inner = second.add_access("c")
    second.add_nedge(entry, inner, Memlet())
    second.add_edge(inner, None, tasklet, "v", Memlet("c[i]"))
    second.add_memlet_path(tasklet, exit_node, second.add_write("out"), src_conn="o", memlet=Memlet("out[i]"))
    assert not StateFusionExtended.can_be_applied_to(sdfg, first_state=first, second_state=second)


def test_permissive_fusion_keeps_the_other_predecessor_of_the_second_state():
    """Permissive relaxes the race checks: an edge into the second state from elsewhere still has to survive."""
    sdfg = SDFG("permissive_second_predecessor")
    sdfg.add_symbol("c", dtypes.typeclass(int))
    sdfg.add_array("x", [1], dtypes.typeclass(float))
    guard = sdfg.add_state("guard", is_start_block=True)
    first, other, second = sdfg.add_state("first"), sdfg.add_state("other"), sdfg.add_state("second")
    sdfg.add_edge(guard, first, InterstateEdge("c > 0"))
    sdfg.add_edge(guard, other, InterstateEdge("c <= 0"))
    sdfg.add_edge(first, second, InterstateEdge())
    sdfg.add_edge(other, second, InterstateEdge())
    for state in (first, second):
        tasklet = state.add_tasklet("t", {}, {"o"}, "o = 1")
        state.add_edge(tasklet, "o", state.add_write("x"), None, Memlet("x[0]"))
    assert not StateFusionExtended.can_be_applied_to(sdfg, permissive=True, first_state=first, second_state=second)


def test_extended_fusion_orders_a_read_held_apart_after_the_leaf_instance():
    """A WAR edge keeps the second state's read of ``t`` apart from the ordering-only leaf of ``t``, the node the WAW
    check orders the overwritten ``x`` through."""
    sdfg = SDFG("sfe_read_held_apart")
    for name in ("x", "y", "u", "t"):
        sdfg.add_array(name, [K], dtypes.float64, transient=name == "t")
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")
    produced, read_x, u, overwritten, leaf = (first.add_access(n) for n in ("t", "x", "u", "x", "t"))
    first.add_edge(u, None, produced, None, Memlet(f"u[0:{K}] -> [0:{K}]"))
    reader = first.add_tasklet("reader", {"a", "b"}, {"c"}, "c = a + b")
    first.add_edge(read_x, None, reader, "a", Memlet("x[0]"))
    first.add_edge(produced, None, reader, "b", Memlet("t[0]"))
    first.add_nedge(produced, read_x, Memlet())
    first.add_edge(reader, "c", y := first.add_write("y"), None, Memlet("y[0]"))
    first.add_edge(y, None, overwritten, None, Memlet())
    first.add_edge(first.add_read("u"), None, overwritten, None, Memlet(f"u[0:{K}] -> [0:{K}]"))
    first.add_nedge(overwritten, leaf, Memlet())
    written = second.add_write("x")
    second.add_edge(second.add_read("t"), None, written, None, Memlet("t[1] -> [0]"))
    sdfg.validate()

    StateFusionExtended.apply_to(sdfg, first_state=first, second_state=second, options={"aggressive_merges": True})

    sdfg.validate()
    assert nx.has_path(first.nx, overwritten, written)


def test_reader_of_a_rewritten_container_stays_ordered_after_its_writer():
    n = dace.symbol("n", dace.int64, positive=True)

    @dace.program
    def rewritten_twice(a: dace.float64[n, n], y: dace.float64[n], z: dace.float64[n]):
        for _ in range(2):
            for i in range(1, n):
                z[i] = 0.5 * z[i - 1] + y[i]
        for i in range(1, n):
            z[i] = 0.5 * z[i - 1] + y[i]
        a[1, :] = a[0, :] + 1.0
        z[:] = a[1, :] * 0.5

    sdfg = rewritten_twice.to_sdfg(simplify=False)
    canonicalize(sdfg, target="cpu")
    z = np.ones(6)
    sdfg(a=np.zeros((6, 6)), y=np.arange(1.0, 7.0), z=z, n=6)
    assert np.array_equal(z, np.full(6, 0.5))


def test_a_read_disjoint_from_the_writer_never_exempts_a_later_rewrite():
    """A[4] in ``second`` does not merge with the writer of A[3], so it orders nothing: the read of D keeps its edge."""

    def step(state, name, reads, write):
        inputs = {f"a{i}": Memlet(read) for i, read in enumerate(reads)}
        code = "b = " + " + ".join(inputs)
        state.add_mapped_tasklet(name, {"i": "0:7"}, inputs, code, {"b": Memlet(write)}, external_edges=True)

    sdfg = SDFG("war_exemption")
    sdfg.add_array("A", (5, 8), dace.float64)
    for name in ("C", "S"):
        sdfg.add_array(name, (8,), dace.float64)
    for name in ("D", "Y"):
        sdfg.add_array(name, (8,), dace.float64, transient=True)
    first = sdfg.add_state("first")
    step(first, "make_d", ["C[i]"], "D[i]")
    middle = sdfg.add_state_after(first, "middle")
    step(middle, "read_d", ["D[i]", "A[3, i]"], "A[3, i]")
    second = sdfg.add_state_after(middle, "second")
    step(second, "make_y", ["A[4, i]", "S[i]"], "Y[i]")
    third = sdfg.add_state_after(second, "third")
    step(third, "rewrite_d", ["Y[i]", "C[i]"], "D[i]")
    fuser = FuseStates(aggressive_merges=True)
    fuser.progress = False
    fuser.apply_pass(sdfg, {})
    state = next(s for s in sdfg.states() if any(isinstance(n, dnodes.MapExit) for n in s.nodes()))
    reader = next(n for n in state.nodes() if isinstance(n, dnodes.MapExit) and n.map.label.startswith("read_d"))
    writer = next(n for n in state.nodes() if isinstance(n, dnodes.MapEntry) and n.map.label.startswith("rewrite_d"))
    assert nx.has_path(state._nx, reader, writer)


def test_a_read_of_a_container_the_next_state_rewrites_fuses_with_the_read_first():
    """``vel = acc * dt``, then ``acc = pos * dt`` and ``out = acc * vel``: one state, the old ``acc`` read first."""

    def step(state, name, reads, write, input_nodes=None):
        inputs = {f"a{i}": Memlet(read) for i, read in enumerate(reads)}
        code = "b = " + " * ".join(inputs)
        state.add_mapped_tasklet(
            name, {"i": "0:8"}, inputs, code, {"b": Memlet(write)}, external_edges=True, input_nodes=input_nodes
        )

    sdfg = SDFG("read_then_rewrite")
    for name in ("acc", "pos", "vel", "dt", "out"):
        sdfg.add_array(name, (8,), dace.float64)
    first = sdfg.add_state("first")
    step(first, "kick", ["acc[i]", "dt[i]"], "vel[i]")
    second = sdfg.add_state_after(first, "second")
    step(second, "force", ["pos[i]", "dt[i]"], "acc[i]")
    new_acc = next(n for n in second.data_nodes() if n.data == "acc")
    step(second, "drift", ["acc[i]", "vel[i]"], "out[i]", {"acc": new_acc})
    fuser = FuseStates(aggressive_merges=True)
    fuser.progress = False
    fuser.apply_pass(sdfg, {})
    (state,) = sdfg.states()
    reader = next(n for n in state.nodes() if isinstance(n, dnodes.MapExit) and n.map.label.startswith("kick"))
    writer = next(n for n in state.nodes() if isinstance(n, dnodes.MapEntry) and n.map.label.startswith("force"))
    assert nx.has_path(state._nx, reader, writer)
    sdfg.validate()

    rng = np.random.default_rng(0)
    acc, pos, dt = (rng.random(8) for _ in range(3))
    vel, out = np.zeros(8), np.zeros(8)
    expected_vel, expected_acc = acc * dt, pos * dt
    sdfg(acc=acc, pos=pos, vel=vel, dt=dt, out=out)
    assert np.array_equal(vel, expected_vel)
    assert np.array_equal(acc, expected_acc)
    assert np.array_equal(out, expected_acc * expected_vel)


def test_a_node_only_an_ordering_edge_enters_is_no_writer():
    """``B = 2 G``, ``C = G + 1``, ``P = 3 F``, then a state where ``G`` follows ``P`` by an empty edge only and feeds
    ``H = G - B`` (nbody's energy states). The ordered ``G`` writes nothing, so no value of ``P`` flows into ``G``."""
    sdfg = SDFG("ordering_only_reader")
    for name in ("G", "B", "C", "F", "P", "H"):
        sdfg.add_array(name, (8,), dace.float64)
    first = sdfg.add_state("first")
    g = first.add_read("G")
    for name, code in (("B", "b = 2 * a"), ("C", "b = a + 1")):
        first.add_mapped_tasklet(
            f"make_{name}",
            {"i": "0:8"},
            {"a": Memlet("G[i]")},
            code,
            {"b": Memlet(f"{name}[i]")},
            external_edges=True,
            input_nodes={"G": g},
        )
    first.add_mapped_tasklet(
        "make_P", {"i": "0:8"}, {"a": Memlet("F[i]")}, "b = 3 * a", {"b": Memlet("P[i]")}, external_edges=True
    )
    second = sdfg.add_state_after(first, "second")
    g2 = second.add_access("G")
    second.add_nedge(second.add_read("P"), g2, Memlet())
    second.add_mapped_tasklet(
        "make_H",
        {"i": "0:8"},
        {"a": Memlet("G[i]"), "c": Memlet("B[i]")},
        "b = a - c",
        {"b": Memlet("H[i]")},
        external_edges=True,
        input_nodes={"G": g2},
    )
    sdfg.validate()
    assert StateFusionExtended.can_be_applied_to(
        sdfg, first_state=first, second_state=second, options={"aggressive_merges": True}
    )


def _ordered_reread(second_producer_writes: bool) -> SDFG:
    """``first``: ``x = inp + 1`` into one ``x`` node, ordered before a second ``x`` node that ``y = x[1]`` reads;
    ``second``: ``x[1] = x[0]; z = x[0]``. The second ``x`` node is entered by an empty ordering edge (as a prior
    fusion leaves it, cloudsc's species solve), or with ``second_producer_writes`` by an overlapping write."""
    sdfg = SDFG("sfx_ordered_reread" + ("_rewritten" if second_producer_writes else ""))
    sdfg.add_array("inp", [2, 8], dtypes.float64)
    sdfg.add_array("y", [8], dtypes.float64)
    sdfg.add_array("z", [8], dtypes.float64)
    sdfg.add_transient("x", [2, 8], dtypes.float64)
    first = sdfg.add_state("first", is_start_block=True)
    written, reread = first.add_access("x"), first.add_access("x")
    first.add_mapped_tasklet(
        "init",
        {"i": "0:2", "j": "0:8"},
        {"a": Memlet("inp[i, j]")},
        "b = a + 1",
        {"b": Memlet("x[i, j]")},
        external_edges=True,
        output_nodes={"x": written},
    )
    if second_producer_writes:
        first.add_mapped_tasklet(
            "rewrite",
            {"j": "0:8"},
            {"a": Memlet("x[0, j]")},
            "b = 2 * a",
            {"b": Memlet("x[1, j]")},
            external_edges=True,
            input_nodes={"x": written},
            output_nodes={"x": reread},
        )
    else:
        first.add_nedge(written, reread, Memlet())
    first.add_mapped_tasklet(
        "use",
        {"j": "0:8"},
        {"a": Memlet("x[1, j]")},
        "b = a",
        {"b": Memlet("y[j]")},
        external_edges=True,
        input_nodes={"x": reread},
    )
    second = sdfg.add_state_after(first, "second")
    second.add_mapped_tasklet(
        "overwrite",
        {"j": "0:8"},
        {"a": Memlet("x[0, j]")},
        "b = a\nc = a",
        {"b": Memlet("x[1, j]"), "c": Memlet("z[j]")},
        external_edges=True,
    )
    return sdfg


def test_a_node_entered_by_an_ordering_edge_is_no_second_producer():
    """The empty-edge ``x`` node writes nothing, so ``x`` has one producer and the states fuse."""
    inp = np.arange(16, dtype=np.float64).reshape(2, 8)
    _aggressive_fusion_matches(_ordered_reread(False), inp=inp, y=np.zeros(8), z=np.zeros(8))


def test_two_overlapping_producers_of_a_reused_transient_still_refuse():
    """A real second producer overlapping the first keeps the reused-transient refusal."""
    sdfg = _ordered_reread(True)
    sdfg.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    assert sdfg.number_of_nodes() == 2


def test_overlapping_producers_of_a_reused_transient_fuse_behind_their_one_sink():
    """``first``: ``x = inp + 1``, then ``x[1] = 2 * x[0]`` into a sink ``x`` node that follows both producers;
    ``second``: ``z = x[1]; x[0] = x[1]``. The producers overlap, but the sink is the last write of ``x``: the
    second state's read binds to it and the states fuse (``z`` is ``2 * (inp[0] + 1)``, not ``inp[1] + 1``)."""
    sdfg = SDFG("sfx_overlapping_producers_one_sink")
    sdfg.add_array("inp", [2, 8], dtypes.float64)
    sdfg.add_array("z", [8], dtypes.float64)
    sdfg.add_transient("x", [2, 8], dtypes.float64)
    first = sdfg.add_state("first", is_start_block=True)
    written, sink = first.add_access("x"), first.add_access("x")
    first.add_mapped_tasklet(
        "init",
        {"i": "0:2", "j": "0:8"},
        {"a": Memlet("inp[i, j]")},
        "b = a + 1",
        {"b": Memlet("x[i, j]")},
        external_edges=True,
        output_nodes={"x": written},
    )
    first.add_mapped_tasklet(
        "rewrite",
        {"j": "0:8"},
        {"a": Memlet("x[0, j]")},
        "b = 2 * a",
        {"b": Memlet("x[1, j]")},
        external_edges=True,
        input_nodes={"x": written},
        output_nodes={"x": sink},
    )
    second = sdfg.add_state_after(first, "second")
    second.add_mapped_tasklet(
        "reread",
        {"j": "0:8"},
        {"a": Memlet("x[1, j]")},
        "b = a\nc = a",
        {"b": Memlet("x[0, j]"), "c": Memlet("z[j]")},
        external_edges=True,
    )
    inp = np.arange(16, dtype=np.float64).reshape(2, 8)
    _aggressive_fusion_matches(sdfg, inp=inp, z=np.zeros(8))


def _writer_reaches_every_reader(state, name: str) -> bool:
    """Whether the node writing ``name`` reaches every scope reading it in ``state``."""
    writers = [n for n in state.data_nodes() if n.data == name and state.in_degree(n) > 0]
    readers = [e.dst for n in state.data_nodes() if n.data == name for e in state.out_edges(n)]
    return all(any(nx.has_path(state._nx, w, r) for w in writers) for r in readers)


def test_a_container_both_states_write_is_ordered_by_its_write_write_edge():
    """``first``: ``A = inp + 1; B = 3 * inp`` in one scope; ``second``: ``A = 2 * B``. The first ``A`` write reaches
    no match, so only a write-write edge orders it before the second's: the states fuse and ``A`` ends as ``6 * inp``.
    """
    sdfg = SDFG("sfx_unmatched_rewrite")
    for name in ("inp", "A", "B"):
        sdfg.add_array(name, [8], dtypes.float64)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet(
        "both",
        {"j": "0:8"},
        {"a": Memlet("inp[j]")},
        "x = a + 1\ny = 3 * a",
        {"x": Memlet("A[j]"), "y": Memlet("B[j]")},
        external_edges=True,
    )
    second = sdfg.add_state_after(first, "second")
    second.add_mapped_tasklet(
        "rewrite", {"j": "0:8"}, {"b": Memlet("B[j]")}, "x = 2 * b", {"x": Memlet("A[j]")}, external_edges=True
    )
    inp = np.arange(8, dtype=np.float64)
    _aggressive_fusion_matches(sdfg, inp=inp, A=np.zeros(8), B=np.zeros(8))
    fused = copy.deepcopy(sdfg)
    fused.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    state = fused.start_state
    exits = {n.map.label: n for n in state.nodes() if isinstance(n, dnodes.MapExit)}
    assert nx.has_path(state._nx, exits["both_map"], exits["rewrite_map"])


def test_two_reads_of_one_container_bind_to_its_one_writer():
    """``first`` writes ``A``; ``second`` reads it through two access nodes. Both bind to the first state's ``A``."""
    sdfg = SDFG("sfx_duplicate_sources")
    for name in ("inp", "A", "y", "z"):
        sdfg.add_array(name, [8], dtypes.float64)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet(
        "write", {"j": "0:8"}, {"a": Memlet("inp[j]")}, "b = a + 1", {"b": Memlet("A[j]")}, external_edges=True
    )
    second = sdfg.add_state_after(first, "second")
    second.add_mapped_tasklet(
        "twice", {"j": "0:8"}, {"a": Memlet("A[j]")}, "b = 2 * a", {"b": Memlet("y[j]")}, external_edges=True
    )
    second.add_mapped_tasklet(
        "plus", {"j": "0:8"}, {"a": Memlet("A[j]")}, "b = a + 3", {"b": Memlet("z[j]")}, external_edges=True
    )
    assert len([n for n in second.source_nodes() if n.data == "A"]) == 2
    inp = np.arange(8, dtype=np.float64)
    _aggressive_fusion_matches(sdfg, inp=inp, A=np.zeros(8), y=np.zeros(8), z=np.zeros(8))
    fused = copy.deepcopy(sdfg)
    fused.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True})
    assert _writer_reaches_every_reader(fused.start_state, "A")


def build_rewritten_container_read_twice_one_read_held() -> SDFG:
    """``first``: ``X = P; X = X + Q``; ``second``: ``Q = 2 * X`` and ``Z = 3 * X`` through two source reads of ``X``.
    The write of ``Q`` holds the first read behind ``first``'s read of ``Q`` with an ordering edge."""
    sdfg = SDFG("sfx_held_duplicate_read")
    for name in ("P", "Q", "X", "Z"):
        sdfg.add_array(name, [4], dtypes.float64)
    first = sdfg.add_state("first", is_start_block=True)
    x1 = first.add_access("X")
    first.add_mapped_tasklet(
        "w1",
        {"i": "0:4"},
        {"a": Memlet("P[i]")},
        "b = a",
        {"b": Memlet("X[i]")},
        output_nodes={"X": x1},
        external_edges=True,
    )
    first.add_mapped_tasklet(
        "w2",
        {"i": "0:4"},
        {"a": Memlet("X[i]"), "c": Memlet("Q[i]")},
        "b = a + c",
        {"b": Memlet("X[i]")},
        input_nodes={"X": x1},
        external_edges=True,
    )
    second = sdfg.add_state_after(first, "second")
    second.add_mapped_tasklet(
        "u1",
        {"i": "0:4"},
        {"a": Memlet("X[i]")},
        "b = 2 * a",
        {"b": Memlet("Q[i]")},
        external_edges=True,
    )
    second.add_mapped_tasklet(
        "u2",
        {"i": "0:4"},
        {"a": Memlet("X[i]")},
        "b = 3 * a",
        {"b": Memlet("Z[i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def test_a_held_read_and_its_duplicate_read_the_same_instance():
    """The read of ``X`` an ordering edge holds back takes ``first``'s last ``X``; its duplicate read must bind to
    that one too, not to the ``X`` before ``X = X + Q``, which made ``Z = 3 * P``."""
    sdfg = build_rewritten_container_read_twice_one_read_held()
    fused = copy.deepcopy(sdfg)
    assert fused.apply_transformations_repeated(StateFusionExtended) == 1
    state = fused.start_state
    last = next(n for n in state.data_nodes() if n.data == "X" and any("w2" in str(e.src) for e in state.in_edges(n)))
    readers = [n for n in state.nodes() if isinstance(n, dnodes.MapEntry) and n.map.label in ("u1_map", "u2_map")]
    assert len(readers) == 2 and all(nx.has_path(state._nx, last, r) for r in readers)
    arrays = dict(P=np.arange(4.0), Q=np.ones(4), X=np.zeros(4), Z=np.zeros(4))
    ref = _run(sdfg, "ref", **arrays)
    out = _run(fused, "fused", **arrays)
    for name in arrays:
        np.testing.assert_array_equal(out[name], ref[name])


def build_container_read_twice_one_read_held_behind_a_reader_of_its_value(held_read_first: bool) -> SDFG:
    """``first``: ``X = P; R = X + Q``; ``second``: ``Q = 2 * X`` and ``Z = 3 * X`` through two source reads of ``X``.
    The write of ``Q`` holds its read of ``X`` behind ``first``'s read of ``Q``, which follows the only ``X``.
    ``held_read_first`` adds the held read's map first, which decides the order fusion meets the two reads in."""
    sdfg = SDFG(f"sfx_held_read_behind_its_instance_{int(held_read_first)}")
    for name in ("P", "Q", "X", "R", "Z"):
        sdfg.add_array(name, [4], dtypes.float64)
    first = sdfg.add_state("first", is_start_block=True)
    x1 = first.add_access("X")
    first.add_mapped_tasklet(
        "w1",
        {"i": "0:4"},
        {"a": Memlet("P[i]")},
        "b = a",
        {"b": Memlet("X[i]")},
        output_nodes={"X": x1},
        external_edges=True,
    )
    first.add_mapped_tasklet(
        "w2",
        {"i": "0:4"},
        {"a": Memlet("X[i]"), "c": Memlet("Q[i]")},
        "b = a + c",
        {"b": Memlet("R[i]")},
        input_nodes={"X": x1},
        external_edges=True,
    )
    second = sdfg.add_state_after(first, "second")
    reads = [("u1", "b = 2 * a", "Q[i]"), ("u2", "b = 3 * a", "Z[i]")]
    for label, code, written in reads if held_read_first else reversed(reads):
        second.add_mapped_tasklet(
            label, {"i": "0:4"}, {"a": Memlet("X[i]")}, code, {"b": Memlet(written)}, external_edges=True
        )
    sdfg.validate()
    return sdfg


def test_a_held_read_whose_holder_follows_the_bound_instance_fuses_without_a_cycle():
    """The read of ``X`` behind ``first``'s read of ``Q`` cannot merge with the only ``X``, which that read follows:
    the merge closed a cycle and fusion raised when the other read of ``X`` bound that instance first. In either
    order the states fuse and compute what they computed."""
    for held_read_first in (True, False):
        sdfg = build_container_read_twice_one_read_held_behind_a_reader_of_its_value(held_read_first)
        fused = copy.deepcopy(sdfg)
        assert fused.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True}) == 1
        fused.validate()
        arrays = dict(P=np.arange(4.0), Q=np.ones(4), X=np.zeros(4), R=np.zeros(4), Z=np.zeros(4))
        ref = _run(sdfg, "ref", **arrays)
        out = _run(fused, "fused", **arrays)
        for name in arrays:
            np.testing.assert_array_equal(out[name], ref[name])


def scoped_memory_read_after_a_write() -> tuple[SDFG, dace.SDFGState]:
    """``beta = sqrt(s)``, then ``q[i] = f[i] / beta`` reading ``beta`` through a node inside the map that only an
    empty edge from the entry enters, then ``g[0] = beta`` at the top level after the map (jfnk_bratu's GMRES start)."""
    sdfg = SDFG("sfe_scoped_memory_read")
    sdfg.add_array("f", [8], dace.float64)
    sdfg.add_array("q", [8], dace.float64)
    sdfg.add_array("g", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64)
    sdfg.add_scalar("beta", dace.float64, transient=True)
    first = sdfg.add_state("first", is_start_block=True)
    root = first.add_tasklet("root", {"x"}, {"y"}, "y = sqrt(x)")
    first.add_edge(first.add_read("s"), None, root, "x", Memlet("s[0]"))
    first.add_edge(root, "y", first.add_write("beta"), None, Memlet("beta[0]"))
    second = sdfg.add_state_after(first, "second")
    entry, exit_ = second.add_map("scale", {"i": "0:8"})
    inner = second.add_access("beta")
    div = second.add_tasklet("div", {"a", "b"}, {"c"}, "c = a / b")
    second.add_nedge(entry, inner, Memlet())
    second.add_edge(inner, None, div, "b", Memlet("beta[0]"))
    second.add_memlet_path(second.add_read("f"), entry, div, dst_conn="a", memlet=Memlet("f[i]"))
    second.add_memlet_path(div, exit_, second.add_write("q"), src_conn="c", memlet=Memlet("q[i]"))
    after = second.add_access("beta")
    second.add_nedge(exit_, after, Memlet())
    copy_ = second.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    second.add_edge(after, None, copy_, "x", Memlet("beta[0]"))
    second.add_edge(copy_, "y", second.add_write("g"), None, Memlet("g[0]"))
    sdfg.validate()
    return sdfg, second


def test_a_read_inside_a_scope_is_ordered_after_the_first_state_write_or_not_fused():
    sdfg, _ = scoped_memory_read_after_a_write()
    sdfg.apply_transformations_repeated(StateFusionExtended)
    for state in sdfg.states():
        writer = next((n for n in state.nodes() if isinstance(n, dnodes.Tasklet) and n.label == "root"), None)
        reader = next((n for n in state.nodes() if isinstance(n, dnodes.Tasklet) and n.label == "div"), None)
        if writer is not None and reader is not None:
            assert nx.has_path(state.nx, writer, reader), "the read of beta inside the map runs before its write"


def build_read_held_by_an_ordering_edge_inside_the_second_state() -> SDFG:
    """``first``: ``X = P; X = X + Q``; ``second``: ``Z = 2 * X``, ``W = 0`` and, behind ``W = 0`` through an
    in-state ordering edge, ``W = 3 * X`` (bicg_solvers' ``p = 0; p = r``)."""
    sdfg = SDFG("sfx_read_held_in_second_state")
    for name in ("P", "Q", "X", "Z", "W"):
        sdfg.add_array(name, [4], dtypes.float64)
    first = sdfg.add_state("first", is_start_block=True)
    x1 = first.add_access("X")
    first.add_mapped_tasklet(
        "w1",
        {"i": "0:4"},
        {"a": Memlet("P[i]")},
        "b = a",
        {"b": Memlet("X[i]")},
        output_nodes={"X": x1},
        external_edges=True,
    )
    first.add_mapped_tasklet(
        "w2",
        {"i": "0:4"},
        {"a": Memlet("X[i]"), "c": Memlet("Q[i]")},
        "b = a + c",
        {"b": Memlet("X[i]")},
        input_nodes={"X": x1},
        external_edges=True,
    )
    second = sdfg.add_state_after(first, "second")
    second.add_mapped_tasklet(
        "u1", {"i": "0:4"}, {"a": Memlet("X[i]")}, "b = 2 * a", {"b": Memlet("Z[i]")}, external_edges=True
    )
    w0 = second.add_access("W")
    second.add_mapped_tasklet(
        "u2", {"i": "0:4"}, {}, "b = 0", {"b": Memlet("W[i]")}, output_nodes={"W": w0}, external_edges=True
    )
    held = second.add_access("X")
    second.add_nedge(w0, held, Memlet())
    second.add_mapped_tasklet(
        "u3",
        {"i": "0:4"},
        {"a": Memlet("X[i]")},
        "b = 3 * a",
        {"b": Memlet("W[i]")},
        input_nodes={"X": held},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def test_a_read_held_by_an_ordering_edge_in_its_own_state_reads_the_last_instance():
    """The read of ``X`` an in-state ordering edge holds behind ``W = 0`` reads ``X`` at the state boundary, the
    instance ``Z = 2 * X`` took, not the ``X`` before ``X = X + Q``, which made ``W = 3 * P``."""
    sdfg = build_read_held_by_an_ordering_edge_inside_the_second_state()
    fused = copy.deepcopy(sdfg)
    assert fused.apply_transformations_repeated(StateFusionExtended) == 1
    arrays = dict(P=np.arange(4.0), Q=np.ones(4), X=np.zeros(4), Z=np.zeros(4), W=np.zeros(4))
    ref = _run(sdfg, "ref", **arrays)
    out = _run(fused, "fused", **arrays)
    for name in arrays:
        np.testing.assert_array_equal(out[name], ref[name])


@pytest.mark.parametrize("first, second", [("4", "0"), ("4", "5"), ("0", "0"), ("0", "4")])
def test_a_reassigned_symbol_keeps_no_fact_of_its_old_value(first: str, second: str):
    """Reproducer: the facts of one state served every state of its region, so after ``k = 0`` the read of ``A[0]``
    and the write of ``A[k]`` were still proven disjoint by ``k == 4`` and left unordered."""
    sdfg = SDFG(f"reassigned_{first}_{second}")
    sdfg.add_symbol("k", dace.int64)
    for name in "ACD":
        sdfg.add_array(name, [8], dace.float64)
    states = [sdfg.add_state(f"s{i}", is_start_block=i == 0) for i in range(5)]
    for copied, written, target, value in ((states[1], states[2], "C", 1.0), (states[3], states[4], "D", 2.0)):
        copied.add_edge(copied.add_read("A"), None, copied.add_write(target), None, Memlet("A[0] -> [0]"))
        tasklet = written.add_tasklet("write", {}, {"out"}, f"out = {value}")
        written.add_edge(tasklet, "out", written.add_write("A"), None, Memlet("A[k]"))
    for index, assignments in enumerate(({"k": first}, {}, {"k": second}, {})):
        sdfg.add_edge(states[index], states[index + 1], InterstateEdge(assignments=assignments))

    FuseStates().apply_pass(sdfg, {})

    for state in sdfg.states():
        reads = [n for n in state.source_nodes() if isinstance(n, dnodes.AccessNode) and n.data == "A"]
        for tasklet in (n for n in state.nodes() if isinstance(n, dnodes.Tasklet)):
            overlapping = second == "0" if "2.0" in tasklet.code.as_string else first == "0"
            if overlapping:
                assert all(nx.has_path(state.nx, read, tasklet) for read in reads)
    A = np.full(8, 7.0)
    C, D = np.zeros(8), np.zeros(8)
    sdfg(A=A, C=C, D=D)
    assert C[0] == 7.0
    assert D[0] == (1.0 if first == "0" else 7.0)


def test_a_copy_that_may_overwrite_the_first_state_runs_after_it():
    """Reproducer (s353_scatter_unroll_17): ``B[p] = A[0] + 1; t = A[1] + 1``, then ``B[q] = t``. The write of ``B[p]``
    was ordered before the node of the second one, but the copy into that node runs with ``t``."""
    sdfg = SDFG("copy_after_an_overlapping_write")
    for name, size in (("A", 2), ("B", 8)):
        sdfg.add_array(name, [size], dtypes.float64)
    sdfg.add_transient("t", [1], dtypes.float64)
    for name in ("p", "q"):
        sdfg.add_symbol(name, dtypes.int64)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")
    read, written = first.add_read("A"), first.add_write("B")
    for index, (target, memlet) in enumerate(((first.add_write("t"), "t[0]"), (written, "B[p]"))):
        tasklet = first.add_tasklet(f"add_{memlet[0]}", {"x"}, {"y"}, "y = x + 1.0")
        first.add_edge(read, None, tasklet, "x", Memlet(f"A[{1 - index}]"))
        first.add_edge(tasklet, "y", target, None, Memlet(memlet))
    copied = Memlet(data="t", subset="0", other_subset="q")
    second.add_edge(second.add_read("t"), None, second.add_write("B"), None, copied)
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(StateFusionExtended, options={"aggressive_merges": True}) == 1
    sdfg.validate()
    (state,) = sdfg.states()
    (copy_edge,) = [
        e for e in state.edges() if e.src in state.data_nodes() and e.dst in state.data_nodes() and e.data.data
    ]
    assert nx.has_path(state.nx, written, copy_edge.src)
    for p, q in ((3, 3), (3, 4)):
        a, b = np.array([1.0, 5.0]), np.zeros(8)
        expected = np.zeros(8)
        expected[p] = 2.0
        expected[q] = 6.0
        sdfg(A=a, B=b, p=p, q=q)
        np.testing.assert_array_equal(b, expected)


@pytest.mark.parametrize("aliased", [True, False])
def test_an_ordered_write_waits_for_the_writer_of_a_container_it_may_alias(aliased):
    """``A`` and ``B`` may be one array: the Map that reads ``B`` stays behind the one that writes ``A``, though the two
    are ordered only because both write ``Y``."""
    sdfg = dace.SDFG("order_the_aliased_reader")
    for name in ("X", "A", "B", "Y"):
        sdfg.add_array(name, (8,), dace.float64, may_alias=aliased and name in ("A", "B"))
    sdfg.add_array("t", (8,), dace.float64, transient=True)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet(
        "write_A_Y",
        {"i": "0:8"},
        {"x": Memlet("X[i]")},
        "a = x + 1.0\ny = x",
        {"a": Memlet("A[i]"), "y": Memlet("Y[i]")},
        external_edges=True,
    )
    second = sdfg.add_state_after(first, "second")
    held = second.add_access("t")
    second.add_mapped_tasklet(
        "read_B", {"j": "0:8"}, {"b": Memlet("B[j]")}, "o = b", {"o": Memlet("t[j]")},
        output_nodes={"t": held}, external_edges=True,
    )  # fmt: skip
    second.add_mapped_tasklet(
        "rewrite_Y", {"k": "0:8"}, {"v": Memlet("t[k]")}, "o = v", {"o": Memlet("Y[k]")},
        input_nodes={"t": held}, external_edges=True,
    )  # fmt: skip
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(StateFusionExtended) == 1

    state = sdfg.start_block
    entries = {n.map.label: n for n in state.nodes() if isinstance(n, dnodes.MapEntry)}
    writer = state.exit_node(entries["write_A_Y_map"])
    assert nx.has_path(state.nx, writer, entries["read_B_map"]) == aliased


if __name__ == "__main__":
    for values in (("4", "0"), ("4", "5"), ("0", "0"), ("0", "4")):
        test_a_reassigned_symbol_keeps_no_fact_of_its_old_value(*values)
    test_aggressive_fusion_orders_only_the_first_writer_the_overwrite_overlaps()
    test_a_read_after_the_overwrite_follows_every_first_writer_it_overlaps()
    test_a_node_only_an_ordering_edge_enters_is_no_writer()
    test_a_read_of_a_container_the_next_state_rewrites_fuses_with_the_read_first()
    test_a_read_disjoint_from_the_writer_never_exempts_a_later_rewrite()
    test_a_read_the_merge_point_does_not_follow_still_precedes_the_overwrite()
    test_extended_fusion()
    test_ordering_is_proven_by_any_candidate_not_just_the_first()
    test_fusion_result_is_reproducible_across_heap_layouts()
    test_happens_before_edges_are_recorded_in_a_stable_order()
    test_war_fanned_out_reads_then_inplace_write_fuses_with_dep_edges()
    test_reused_transient_multiple_producers_refuses_ambiguous_merge()
    test_raw_read_after_write()
    test_waw_write_after_write()
    test_war_write_after_read()
    test_rar_read_after_read_no_hazard()
    test_same_named_writer_transient_does_not_collapse()
    test_peeled_iterations_then_remainder_map_keep_ordering()
    test_same_cc_war_exempted_when_value_flows_from_first()
    test_peeled_maps_then_remainder_map_fuse_or_refuse_correctly()
    test_post_apply_structural_check_raises_on_orphaned_memlet()
    test_post_apply_strict_validate_runs_full_sdfg_validate()
    test_war_read_feeds_a_map_then_overwrite()
    test_war_multi_hop_read_chain_then_overwrite()
    test_war_and_waw_on_same_array()
    test_disjoint_subsets_no_hazard_still_fuses()
    test_three_state_chain_war_then_raw()
    test_war_survives_downstream_simplify()
    test_war_from_dace_program_matches_reference()
    test_war_read_through_a_view_orders_the_copy_out_of_the_view()
    test_rebinding_a_read_view_is_neither_a_write_nor_a_hazard()
    test_writing_through_a_view_still_orders_the_overwrite_after_the_read()
    test_a_container_written_only_inside_a_scope_keeps_its_reader_after_it()
    test_extended_fusion_orders_a_reused_transient()
    test_extended_fusion_orders_a_transient_with_two_producers()
    test_extended_fusion_compares_a_copy_at_its_destination()
    test_extended_fusion_orders_a_writer_its_ordered_sibling_does_not_cover()
    test_extended_fusion_a_read_behind_an_ordering_edge_is_a_read()
    test_extended_fusion_orders_a_fanned_out_read_before_an_in_place_write()
    test_extended_fusion_orders_a_rewrite_whose_source_feeds_other_outputs()
    test_extended_fusion_moves_a_start_state_edge_assignment_into_a_new_predecessor()
    test_extended_fusion_keeps_a_start_state_edge_assignment_that_reads_its_writes()
    test_extended_fusion_orders_an_array_accumulation_after_its_seed()
    test_extended_fusion_fuses_a_transient_built_from_disjoint_slices()
    test_extended_fusion_keeps_a_sliced_transient_the_second_state_reads()
    test_a_scope_reading_what_the_first_state_wrote_stays_behind_it()
    test_permissive_fusion_keeps_the_other_predecessor_of_the_second_state()
    test_aggressive_fusion_orders_a_write_write_past_a_shared_value()
    test_a_read_a_disjoint_merge_would_order_stays_before_the_overwrite()
    test_extended_fusion_orders_a_read_held_apart_after_the_leaf_instance()
    test_reader_of_a_rewritten_container_stays_ordered_after_its_writer()
    test_a_node_entered_by_an_ordering_edge_is_no_second_producer()
    test_two_overlapping_producers_of_a_reused_transient_still_refuse()
    test_overlapping_producers_of_a_reused_transient_fuse_behind_their_one_sink()
    test_a_container_both_states_write_is_ordered_by_its_write_write_edge()
    test_two_reads_of_one_container_bind_to_its_one_writer()
    test_a_held_read_and_its_duplicate_read_the_same_instance()
    test_a_held_read_whose_holder_follows_the_bound_instance_fuses_without_a_cycle()
    test_a_read_inside_a_scope_is_ordered_after_the_first_state_write_or_not_fused()
    test_a_read_held_by_an_ordering_edge_in_its_own_state_reads_the_last_instance()
    test_a_copy_that_may_overwrite_the_first_state_runs_after_it()


def test_an_ordered_write_blocks_only_the_writer_it_may_meet():
    """Both Maps of the second state read ``X``, and one of them rewrites ``B``. Only that one waits for the first write
    of ``B``: ordering the shared source would keep the other from fusing with the first state's Map."""
    sdfg = dace.SDFG("order_the_conflicting_writer")
    for name in ("X", "B", "C"):
        sdfg.add_array(name, (8,), dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet(
        "double", {"i": "0:8"}, {"a": Memlet("X[i]")}, "b = a * 2.0", {"b": Memlet("B[i]")}, external_edges=True
    )
    second = sdfg.add_state_after(first, "second")
    source = second.add_read("X")
    for target, code in (("B", "o = a + 1.0"), ("C", "o = a * 3.0")):
        second.add_mapped_tasklet(
            f"write_{target}",
            {"j": "0:8"},
            {"a": Memlet("X[j]")},
            code,
            {"o": Memlet(f"{target}[j]")},
            input_nodes={"X": source},
            external_edges=True,
        )
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(StateFusionExtended) == 1

    state = sdfg.start_block
    first_write = next(n for n in state.data_nodes() if n.data == "B" and state.out_degree(n) > 0)
    entries = {n.map.label: n for n in state.nodes() if isinstance(n, dnodes.MapEntry)}
    assert nx.has_path(state.nx, first_write, entries["write_B_map"])
    assert not nx.has_path(state.nx, first_write, entries["write_C_map"])

    x = np.arange(8.0)
    b, c = np.zeros(8), np.zeros(8)
    sdfg(X=x, B=b, C=c)
    np.testing.assert_array_equal(b, x + 1.0)
    np.testing.assert_array_equal(c, x * 3.0)
