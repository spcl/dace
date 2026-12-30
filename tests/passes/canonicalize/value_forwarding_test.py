# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared reaching-write analysis for the value-forwarding family (ticket 10-A, template A)."""

from unittest import mock

import numpy as np
from eliminate_copy_back_test import deposit, row_update
from fill_through_copies_test import fill_then_copies_sdfg
from fold_scalar_read_copies_test import (
    broadcast_by_a_map,
    copy_beside_a_writer,
    doubled,
    result_copy_beside_a_reader,
)
from forward_copies_map_test import column_copy_sdfg, halo_sdfg
from forward_copies_offset_test import shifted_copy_sdfg

import dace
from dace import graphlib as nx
from dace import subsets
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize import value_forwarding as vf
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.canonicalize.value_forwarding import Copy, Fill, ForwardValues, Store

N = dace.symbol("N")


@dace.program
def same_iteration_round_trip(
    a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N], e: dace.float64[N]
):
    """TSVC s323: ``a[i]`` is stored and reloaded at the SAME ``i`` (copied from the member test)."""
    for i in range(1, N):
        a[i] = b[i - 1] + c[i] * d[i]
        b[i] = a[i] + c[i] * e[i]


@dace.program
def scalar_store_round_trip(a: dace.float64[N], b: dace.float64[N], out: dace.float64[N]):
    for i in range(1, N):
        scalar = a[i - 1] * 2.0
        b[i] = scalar
        read = b[i]
        out[i] = read + 1.0


def prepared(program: dace.program) -> dace.SDFG:
    """``program`` as an SDFG with the loop bodies fused into one state each (copied from the member test)."""
    from dace.transformation.interstate.state_fusion_with_happens_before import StateFusionExtended
    from dace.transformation.passes.canonicalize.idiom_recognition.lift_preprocess import LiftPreprocess
    from dace.transformation.passes.pattern_matching import PatternMatchAndApplyRepeated

    sdfg = program.to_sdfg(simplify=True)
    PatternMatchAndApplyRepeated([StateFusionExtended()]).apply_pass(sdfg, {})
    LiftPreprocess().apply_pass(sdfg, {})
    return sdfg


def test_offset_copy_finds_shifted_source():
    """A shifted copy read later reads its source at the shifted index."""
    sdfg = shifted_copy_sdfg(write_between=False)
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "q"]
    assert matches
    assert all(isinstance(item.subset, subsets.Range) for item in matches)


def test_copy_map_finds_column_source():
    """A transposed column copy read element by element is read from the column."""
    sdfg = column_copy_sdfg("column_copy")
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "pos"]
    assert matches


def test_copy_map_finds_halo_source():
    """A clamped halo gather is read from its source at the clamped index."""
    sdfg = halo_sdfg("halo_gather")
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "T"]
    assert matches


def test_store_to_load_finds_tasklet_output():
    """A value stored this iteration is read from the storing tasklet."""
    sdfg = prepared(same_iteration_round_trip)
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Store)]
    assert matches
    assert all(isinstance(item.tasklet, nodes.Tasklet) and item.connector for item in matches)


def test_access_node_store_uses_the_scalar_source_subset():
    sdfg = prepared(scalar_store_round_trip)
    matches = [
        value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "scalar"
    ]
    assert matches
    assert all(
        isinstance(item.subset, subsets.Range) and item.subset == subsets.Range.from_string("0") for item in matches
    )
    assert ForwardValues().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    a = np.arange(8.0)
    b = np.zeros(8)
    out = np.zeros(8)
    sdfg(a=a, b=b, out=out, N=8)
    assert np.array_equal(b[1:], 2.0 * a[:-1])
    assert np.array_equal(out[1:], 2.0 * a[:-1] + 1.0)


def test_copy_back_finds_in_place_target():
    """A slice update through a transient is a candidate to write its target in place."""
    sdfg = deposit.to_sdfg(simplify=True)
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "A"]
    assert matches


def test_fill_finds_constant():
    """Copies of a constant-filled array read the constant."""
    sdfg = fill_then_copies_sdfg()
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Fill)]
    assert len(matches) == 2
    assert all("3" in item.value for item in matches)


def test_scalar_read_finds_source_element():
    """The frontend's scalar read copy reads the source element."""
    sdfg = doubled.to_sdfg(simplify=True)
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy)]
    assert matches


def test_wcr_writer_refuses():
    """A WCR edge never forwards: it reads its destination."""
    sdfg = halo_sdfg("halo_wcr", body="o = v")
    wcr_edges = []
    for state in sdfg.states():
        for edge in state.edges():
            if edge.data.data == "padded" and isinstance(edge.src, nodes.Tasklet):
                edge.data.wcr = "lambda a, b: a + b"
                wcr_edges.append(edge)
    assert wcr_edges and all(vf.wcr_writer(edge) for edge in wcr_edges)
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "T"]
    assert not matches


def test_view_source_refuses():
    """A view bound to the scalar alone keeps it: the view would lose its binding."""
    sdfg = dace.SDFG("copy_out_of_a_view_bound_to_the_scalar")
    sdfg.add_view("v", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    produce = state.add_tasklet("produce", {}, {"o"}, "o = 3.0")
    view = state.add_access("v")
    state.add_edge(produce, "o", view, None, dace.Memlet("v[0]"))
    scalar = state.add_access("s")
    state.add_edge(view, "views", scalar, None, dace.Memlet("s[0]"))
    use = state.add_tasklet("use", {"x"}, {"y"}, "y = x")
    state.add_edge(scalar, None, use, "x", dace.Memlet("s[0]"))
    state.add_edge(use, "y", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()
    assert vf.view_source(sdfg, "v")
    assert not vf.reaching_writes(sdfg)


def test_source_written_between_refuses():
    """A write to the source between the copy and the read keeps the copy."""
    sdfg = shifted_copy_sdfg(write_between=True)
    assert vf.source_written_between("q", sdfg.start_block, vf.accesses_of(sdfg))
    matches = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "q"]
    assert not matches


def test_nested_symbol_mapping_differs_refuses():
    """A copy broadcast into a nested SDFG stays: the connector must match the whole container."""
    sdfg = broadcast_by_a_map("broadcast_nested", nested=True)
    state = sdfg.start_state
    scalar = next(node for node in state.data_nodes() if node.data == "s")
    edge = state.out_edges(scalar)[0]
    assert vf.nested_symbol_mapping_differs(state, edge)
    assert not vf.reaching_writes(sdfg)
    assert not vf.reaching_writes(sdfg, scopes=False)
    assert not vf.reaching_writes(sdfg, scopes=True)


def test_scalar_broadcast_folds_with_scopes():
    """A plain broadcast reads the source element with scopes=True (the FINISH stage at :1050)."""
    sdfg = broadcast_by_a_map("broadcast_fold")
    assert not [value for value in vf.reaching_writes(sdfg, scopes=False).values() if isinstance(value, Copy)]
    matches = [value for value in vf.reaching_writes(sdfg, scopes=True).values() if isinstance(value, Copy)]
    assert matches
    assert vf.reaching_writes(sdfg)


def test_scalar_beside_unordered_writer_stays():
    """A copy beside an unordered overwrite stays: covered by the snapshot refusal, not a named predicate."""
    sdfg = copy_beside_a_writer(ordered=False)
    assert vf.reaching_writes(sdfg) == {}


def test_forward_values_copy_map():
    """ForwardValues reads a column copy from the column; the transient and its copy map go."""
    sdfg = column_copy_sdfg("column_copy")
    assert ForwardValues().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert "t" not in sdfg.arrays
    pos = np.random.default_rng(3).random((5, 3))
    out = np.zeros((5, 5))
    sdfg(pos=pos.copy(), out=out, N=5)
    assert np.allclose(out, pos[:, 2][None, :] - pos[:, 2][:, None])


def test_forward_values_fill():
    """ForwardValues turns copies of a constant fill into fills of their destinations."""
    sdfg = fill_then_copies_sdfg()
    assert ForwardValues().apply_pass(sdfg, {}) == 2
    sdfg.validate()
    assert (
        sum(
            isinstance(edge.src, nodes.AccessNode) and isinstance(edge.dst, nodes.AccessNode)
            for edge in sdfg.start_state.edges()
        )
        == 0
    )
    assert sum(isinstance(node, FillLibraryNode) for node in sdfg.start_state.nodes()) == 3
    first, second, out = np.zeros(16), np.zeros(16), np.zeros(16)
    sdfg(a=first, b=second, out=out)
    assert np.all(first == 3.0) and np.all(second == 3.0) and np.all(out == 4.0)


def test_forward_values_scalar_write():
    """ForwardValues lets the producing tasklet write the array element itself; the scalar goes."""
    sdfg = result_copy_beside_a_reader(ordered=True)
    assert ForwardValues().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "r" not in sdfg.arrays
    assert "r" not in {node.data for node in sdfg.start_state.data_nodes()}


def test_forward_scalar_write_preserves_a_second_array_consumer():
    sdfg = dace.SDFG("forward_scalar_with_two_array_consumers")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_scalar("r", dace.float64, transient=True)
    state = sdfg.add_state()
    produce = state.add_tasklet("produce", {}, {"o"}, "o = 3.0")
    scalar = state.add_access("r")
    state.add_edge(produce, "o", scalar, None, dace.Memlet("r[0]"))
    state.add_edge(scalar, None, state.add_write("A"), None, dace.Memlet("r[0] -> [0]"))
    state.add_edge(scalar, None, state.add_write("B"), None, dace.Memlet("r[0] -> [0]"))

    copy_edge = next(edge for edge in state.out_edges(scalar) if edge.dst.data == "A")
    assert vf.forward_scalar_write(state, copy_edge, Store(tasklet=produce, connector="o"))

    sdfg.validate()
    assert set(produce.out_connectors) == {"o"}
    consumers = state.out_edges(produce)
    assert len(consumers) == 1 and consumers[0].dst.data == "A"
    forwarded_read = state.out_edges(consumers[0].dst)
    assert len(forwarded_read) == 1 and forwarded_read[0].dst.data == "B"
    assert not forwarded_read[0].data.is_empty()
    assert scalar not in state.nodes()
    a, b = np.zeros(1), np.zeros(1)
    sdfg(A=a, B=b)
    assert np.array_equal(a, [3.0]) and np.array_equal(b, [3.0])


def test_forward_values_copy_back():
    """ForwardValues writes a slice update through a transient in place; the transient goes."""
    sdfg = row_update("0, 0:4", "1, i", [4], "copy_back_other_row")
    assert ForwardValues().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert "t" not in sdfg.arrays
    target = np.arange(18.0).reshape(3, 6)
    expected = target.copy()
    expected[0, 0:4] = 2.0 * target[1, 0:4]
    sdfg(A=target)
    assert np.allclose(target, expected)


def test_forward_values_scopes_threading():
    """ForwardValues folds a broadcast only with scopes=True (the FINISH stage), never early."""
    early = broadcast_by_a_map("broadcast_fold")
    assert ForwardValues().apply_pass(early, {}) is None
    assert "s" in early.arrays
    late = broadcast_by_a_map("broadcast_fold")
    assert ForwardValues(scopes=True).apply_pass(late, {}) == 1
    late.validate()
    assert "s" not in late.arrays
    first, second = np.random.rand(2), np.zeros(5)
    late(A=first, B=second, N=5)
    assert np.allclose(second, first[1])


def test_fill_only_forwards_fills_never_copies():
    """The recompose contract: ``fill_only`` keeps the Fill row and drops every other row."""
    filled = fill_then_copies_sdfg()
    assert len(vf.reaching_writes(filled, fill_only=True)) == 2
    assert all(isinstance(value, Fill) for value in vf.reaching_writes(filled, fill_only=True).values())
    assert ForwardValues(fill_only=True).apply_pass(filled, {}) == 2
    filled.validate()

    shifted = shifted_copy_sdfg(write_between=False)
    assert [value for value in vf.reaching_writes(shifted).values() if isinstance(value, Copy)]
    assert vf.reaching_writes(shifted, fill_only=True) == {}
    assert ForwardValues(fill_only=True).apply_pass(shifted, {}) is None
    shifted.validate()


def test_reaching_writes_scans_the_container_uses_once_per_sdfg():
    sdfg = dace.SDFG("many_states")
    sdfg.add_array("a", [4], dace.float64)
    previous = None
    for index in range(6):
        state = sdfg.add_state(f"s{index}", is_start_block=previous is None)
        state.add_nedge(state.add_read("a"), state.add_write("a"), dace.Memlet("a[0:4]"))
        if previous is not None:
            sdfg.add_edge(previous, state, dace.InterstateEdge())
        previous = state

    with mock.patch.object(vf, "uses_of", autospec=True, side_effect=vf.uses_of) as uses_of:
        vf.reaching_writes(sdfg, scopes=False)

    assert uses_of.call_count == 1


def nest_with_copy(name: str, read_by_condition: bool) -> dace.SDFG:
    """A nest copying ``x[0]`` into a transient ``t``: a tasklet reads ``t`` into ``y``, or a branch reads it."""
    nest = dace.SDFG(name)
    nest.add_array("x", [1], dace.float64)
    nest.add_array("y", [1], dace.float64)
    nest.add_scalar("t", dace.float64, transient=True)
    copy = nest.add_state("copy", is_start_block=True)
    held = copy.add_access("t")
    copy.add_edge(copy.add_read("x"), None, held, None, dace.Memlet("x[0]"))
    if read_by_condition:
        branch = ConditionalBlock("on_t")
        nest.add_node(branch)
        nest.add_edge(copy, branch, dace.InterstateEdge())
        body = ControlFlowRegion("on_t_body", sdfg=nest)
        write = body.add_state("write", is_start_block=True)
        one = write.add_tasklet("one", {}, {"o"}, "o = 1.0")
        write.add_edge(one, "o", write.add_write("y"), None, dace.Memlet("y[0]"))
        branch.add_branch(CodeBlock("t > 0.0"), body)
    else:
        tasklet = copy.add_tasklet("double", {"i"}, {"o"}, "o = 2.0 * i")
        copy.add_edge(held, None, tasklet, "i", dace.Memlet("t[0]"))
        copy.add_edge(tasklet, "o", copy.add_write("y"), None, dace.Memlet("y[0]"))
    return nest


# Reproducer: canonicalizing TSVC s343 failed validation with "Missing symbols on nested SDFG: ['bb_index']":
# ForwardValues forwarded a copy into bb_index in one nest and then dropped the same-named bb_index of another nest,
# which only a branch condition read.
def store_then_copy_sdfg() -> dace.SDFG:
    """``for i: s = min(b[i], 0.5); a[i] = s; q = a[i]; c[i] = 2 * q; s = 3; d[i] = s``, one state: the store of ``a[i]``
    comes from the scalar ``s`` through an access-node copy (CloudSC's ``zfoeewmt[jk, jl] = zfoeewmt_slice``) and a
    second copy reads it back (``zqsmix_slice = zfoeewmt[jk, jl]``)."""
    from dace.sdfg.state import LoopRegion

    sdfg = dace.SDFG("store_then_copy")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("c", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_scalar("q", dace.float64, transient=True)
    sdfg.add_array("d", [N], dace.float64)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    # ``s`` is written again later in the state (``s = 3; d[i] = s``); its node comes first in the state
    late = body.add_access("s")
    three = body.add_tasklet("three", {}, {"y"}, "y = 3.0")
    body.add_edge(three, "y", late, None, dace.Memlet("s[0]"))
    body.add_edge(late, None, body.add_write("d"), None, dace.Memlet(data="d", subset="i", other_subset="0"))
    clamp = body.add_tasklet("clamp", {"x"}, {"y"}, "y = min(x, 0.5)")
    body.add_edge(body.add_read("b"), None, clamp, "x", dace.Memlet("b[i]"))
    s = body.add_access("s")
    body.add_edge(clamp, "y", s, None, dace.Memlet("s[0]"))
    a = body.add_access("a")
    body.add_edge(s, None, a, None, dace.Memlet(data="a", subset="i", other_subset="0"))
    q = body.add_access("q")
    body.add_edge(a, None, q, None, dace.Memlet(data="a", subset="i", other_subset="0"))
    twice = body.add_tasklet("twice", {"x"}, {"y"}, "y = 2 * x")
    body.add_edge(q, None, twice, "x", dace.Memlet("q[0]"))
    body.add_edge(twice, "y", body.add_write("c"), None, dace.Memlet("c[i]"))
    body.add_nedge(twice, three, dace.Memlet())
    sdfg.validate()
    return sdfg


def test_a_copy_of_an_element_stored_from_a_scalar_reads_the_scalar_and_keeps_its_value():
    """# Reproducer: CloudSC ingest, ``Dangling out-connector __out`` at ``__min2``. The read of ``a[i]`` was recorded
    as a copy of ``s`` at the stored element ``s[i]``, not at ``s[0]``. Forwarding the store into ``a[i]`` then
    dropped ``s`` while the copy into ``q`` still read it: the value was lost and the clamp left dangling. The copy
    reads the ``s`` that stored ``a[i]``, not the later one (CloudSC's ingest values)."""
    sdfg = store_then_copy_sdfg()
    copies = [value for value in vf.reaching_writes(sdfg).values() if isinstance(value, Copy) and value.src == "s"]
    assert copies and all(str(value.subset) == "0" for value in copies)

    ForwardValues().apply_pass(sdfg, {})
    sdfg.validate()
    b = np.array([0.25, 0.75, 0.5, -1.0])
    a, c, d = np.zeros(4), np.zeros(4), np.zeros(4)
    sdfg(a=a, b=b, c=c, d=d, N=4)
    assert np.allclose(a, np.minimum(b, 0.5)) and np.allclose(c, 2 * np.minimum(b, 0.5)) and np.allclose(d, 3.0)


def test_a_fill_stays_ahead_of_a_later_write_that_only_a_forwarded_copy_put_behind_it():
    """``a[:] = 0; b[:] = a[:]; a[0] = b[0] + 7``: the second write of ``a`` followed the fill through the copy alone,
    which becomes a fill of ``b``."""
    sdfg = dace.SDFG("fill_ahead_of_a_later_write")
    for name in ("a", "b"):
        sdfg.add_array(name, [4], dace.float64)
    state = sdfg.add_state()
    late = state.add_access("a")
    seven = state.add_tasklet("seven", {"x"}, {"y"}, "y = x + 7.0")
    state.add_edge(seven, "y", late, None, dace.Memlet("a[0]"))
    fill = FillLibraryNode("zero", value=0)
    state.add_node(fill)
    filled, copied = state.add_access("a"), state.add_access("b")
    state.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, filled, None, dace.Memlet("a[0:4]"))
    read = state.add_edge(filled, None, copied, None, dace.Memlet("a[0:4] -> [0:4]"))
    state.add_edge(copied, None, seven, "x", dace.Memlet("b[0]"))
    sdfg.validate()

    assert isinstance(vf.reaching_writes(sdfg)[read], Fill)
    ForwardValues().apply_pass(sdfg, {})

    sdfg.validate()
    assert nx.has_path(state.nx, filled, seven)
    a, b = np.ones(4), np.ones(4)
    sdfg(a=a, b=b)
    assert np.array_equal(a, [7.0, 0.0, 0.0, 0.0]) and np.array_equal(b, np.zeros(4))


def test_a_forwarded_store_into_a_transient_a_later_state_reads_stays():
    """# Reproducer: CloudSC ingest values. ``for i: t[i] = min(b[i], 0.5); c[i] = 2 * t[i]``, then ``e[:] = t[:]``
    after the loop. Forwarding the read of ``t[i]`` left the transient with no reader in the body, and the cleanup
    dropped its store as a dead copy; the state after the loop then read an unwritten ``t`` (CloudSC's ``zfoeewmt``)."""
    from dace.sdfg.state import LoopRegion

    sdfg = dace.SDFG("store_into_a_read_transient")
    for name in ("b", "c", "e"):
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    sdfg.add_scalar("q", dace.float64, transient=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    clamp = body.add_tasklet("clamp", {"x"}, {"y"}, "y = min(x, 0.5)")
    body.add_edge(body.add_read("b"), None, clamp, "x", dace.Memlet("b[i]"))
    s = body.add_access("s")
    body.add_edge(clamp, "y", s, None, dace.Memlet("s[0]"))
    t = body.add_access("t")
    body.add_edge(s, None, t, None, dace.Memlet(data="t", subset="i", other_subset="0"))
    q = body.add_access("q")
    body.add_edge(t, None, q, None, dace.Memlet(data="t", subset="i", other_subset="0"))
    twice = body.add_tasklet("twice", {"x"}, {"y"}, "y = 2 * x")
    body.add_edge(q, None, twice, "x", dace.Memlet("q[0]"))
    body.add_edge(twice, "y", body.add_write("c"), None, dace.Memlet("c[i]"))
    after = sdfg.add_state_after(loop, "after")
    after.add_edge(after.add_read("t"), None, after.add_write("e"), None, dace.Memlet("t[0:N]"))
    sdfg.validate()

    ForwardValues().apply_pass(sdfg, {})
    sdfg.validate()
    b = np.array([0.25, 0.75, 0.5, -1.0])
    c, e = np.zeros(4), np.zeros(4)
    sdfg(b=b, c=c, e=e, N=4)
    assert np.allclose(c, 2 * np.minimum(b, 0.5)) and np.allclose(e, np.minimum(b, 0.5))


def test_a_map_filling_a_forwarded_transient_keeps_its_write_whole():
    """The buffer is dead once its read is forwarded; the map that filled it first was left writing nowhere."""
    sdfg = dace.SDFG("refilled_row")
    sdfg.add_array("A", [40], dace.float64)
    sdfg.add_array("B", [40], dace.float64)
    sdfg.add_transient("row", [40], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet("ones", {"k": "0:40"}, {}, "o = 1.0", {"o": dace.Memlet("row[k]")}, external_edges=True)
    use = sdfg.add_state_after(fill, "use")
    row = use.add_access("row")
    for source, target, arrays in (
        ("A", "row", {"output_nodes": {"row": row}}),
        ("row", "B", {"input_nodes": {"row": row}}),
    ):
        use.add_mapped_tasklet(
            f"to_{target}",
            {"k": "0:40"},
            {"x": dace.Memlet(f"{source}[k]")},
            "o = x",
            {"o": dace.Memlet(f"{target}[k]")},
            external_edges=True,
            **arrays,
        )
    assert ForwardValues().apply_pass(sdfg, {})
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.MapExit):
                assert state.in_degree(node) == state.out_degree(node)
    a, b = np.arange(40.0), np.zeros(40)
    sdfg(A=a, B=b)
    assert np.array_equal(a, b)


def test_a_read_moves_to_the_source_node_its_copy_reads():
    """The state reads ``x`` again behind the reader of the copy, from a node that comes first in the state."""
    sdfg = dace.SDFG("source_read_again")
    for name in ("x", "y", "z"):
        sdfg.add_array(name, [40], dace.float64)
    sdfg.add_transient("row", [40], dace.float64)
    state = sdfg.add_state()
    again, first, row, y = (state.add_access(name) for name in ("x", "x", "row", "y"))
    for source, target, code in (
        (first, row, "o = i"),
        (row, y, "o = 2.0 * i"),
        (again, state.add_access("z"), "o = i + 1.0"),
    ):
        state.add_mapped_tasklet(
            f"to_{target.data}",
            {"k": "0:40"},
            {"i": dace.Memlet(f"{source.data}[k]")},
            code,
            {"o": dace.Memlet(f"{target.data}[k]")},
            external_edges=True,
            input_nodes={source.data: source},
            output_nodes={target.data: target},
        )
    state.add_nedge(y, again, dace.Memlet())
    sdfg.validate()

    assert ForwardValues().apply_pass(sdfg, {})

    sdfg.validate()
    assert "row" not in sdfg.arrays
    x, y, z = np.arange(40.0), np.zeros(40), np.zeros(40)
    sdfg(x=x, y=y, z=z)
    assert np.array_equal(y, 2.0 * x) and np.array_equal(z, x + 1.0)


def test_forwarding_in_one_nest_keeps_a_same_named_transient_of_another():
    sdfg = dace.SDFG("two_nests_one_name")
    sdfg.add_array("x", [1], dace.float64)
    sdfg.add_array("y", [1], dace.float64)
    sdfg.add_array("z", [1], dace.float64)
    previous = None
    for label, out, by_condition in (("forwarded", "y", False), ("guarded", "z", True)):
        state = sdfg.add_state(label, is_start_block=previous is None)
        if previous is not None:
            sdfg.add_edge(previous, state, dace.InterstateEdge())
        nest = state.add_nested_sdfg(nest_with_copy(label, by_condition), {"x"}, {"y"})
        state.add_edge(state.add_read("x"), None, nest, "x", dace.Memlet("x[0]"))
        state.add_edge(nest, "y", state.add_write(out), None, dace.Memlet(f"{out}[0]"))
        previous = state
    sdfg.validate()

    ForwardValues(scopes=False).apply_pass(sdfg, {})

    sdfg.validate()
    guarded = next(s for s in sdfg.all_sdfgs_recursive() if s.label == "guarded")
    assert "t" in guarded.arrays
    x, y, z = np.full(1, 3.0), np.zeros(1), np.zeros(1)
    sdfg(x=x, y=y, z=z)
    assert y[0] == 6.0 and z[0] == 1.0


# Reproducer (never remove): a forwarded read crossed the write of its source, taken as done through the map exit
# they share (arrays-motion-6)
def test_a_read_beside_a_write_of_the_source_in_one_map_is_not_forwarded():
    @dace.program
    def snapshot(A: dace.float64[4], D: dace.float64[4], E: dace.float64[4]):
        B = np.zeros(4)
        B[:] = A
        C = B + 1.0
        A[:] = C * 2.0
        E[:] = A
        D[:] = B

    sdfg = snapshot.to_sdfg(simplify=False)
    canonicalize(sdfg)
    D, E = np.zeros(4), np.zeros(4)
    sdfg(A=np.arange(4.0), D=D, E=E)
    assert np.array_equal(D, np.arange(4.0)) and np.array_equal(E, (np.arange(4.0) + 1.0) * 2.0)


# Reproducer (never remove): a memlet copy into a narrower transient was forwarded through, dropping the rounding.
def test_a_converting_offset_copy_keeps_its_rounding():
    sdfg = dace.SDFG("converting_offset_copy")
    sdfg.add_array("a", [6], dace.float64)
    sdfg.add_array("c", [6], dace.float64)
    sdfg.add_array("b", [6], dace.float32, transient=True)
    copy_state = sdfg.add_state()
    copy_state.add_edge(
        copy_state.add_read("a"), None, copy_state.add_write("b"), None, dace.Memlet("a[0:6]", other_subset="0:6")
    )
    read = sdfg.add_state_after(copy_state)
    read.add_mapped_tasklet(
        "r", {"i": "0:6"}, {"x": dace.Memlet("b[i]")}, "o = x", {"o": dace.Memlet("c[i]")}, external_edges=True
    )
    ForwardValues().apply_pass(sdfg, {})
    a, c = np.arange(6.0) + 0.1, np.zeros(6)
    sdfg(a=a, c=c)
    np.testing.assert_array_equal(c, a.astype(np.float32))


# Reproducer (never remove): b[i] = a[i]; a[i] = 100; c[i] = b[i] + 1 read a behind its second write.
def test_a_stored_element_is_not_read_from_a_source_overwritten_before_the_read():
    sdfg = dace.SDFG("source_overwritten_before_the_read")
    for name in "abcd":
        sdfg.add_array(name, [6], dace.float64)
    loop = LoopRegion("loop", "i < 6", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    stored, first = state.add_access("b"), state.add_write("d")
    state.add_edge(state.add_read("a"), None, stored, None, dace.Memlet("a[i] -> [i]"))
    state.add_edge(stored, None, first, None, dace.Memlet("b[i] -> [i]"))
    overwrite = state.add_tasklet("overwrite", {}, {"o"}, "o = 100")
    overwritten = state.add_write("a")
    state.add_nedge(first, overwrite, dace.Memlet())
    state.add_edge(overwrite, "o", overwritten, None, dace.Memlet("a[i]"))
    use = state.add_tasklet("use", {"x"}, {"o"}, "o = x + 1")
    state.add_nedge(overwritten, use, dace.Memlet())
    state.add_edge(stored, None, use, "x", dace.Memlet("b[i]"))
    state.add_edge(use, "o", state.add_write("c"), None, dace.Memlet("c[i]"))
    sdfg.validate()

    ForwardValues().apply_pass(sdfg, {})
    a, b, c, d = np.arange(6.0), np.zeros(6), np.zeros(6), np.zeros(6)
    sdfg(a=a, b=b, c=c, d=d)
    assert np.array_equal(c, np.arange(6.0) + 1.0) and np.array_equal(d, np.arange(6.0))


# Reproducer (never remove): a host tasklet wrote a device array through a folded scalar, foldable_scalar_write in
# value_forwarding.py (found with ls3df_scf, 6f3fe5ace1)
def test_a_host_scalar_copied_into_a_device_array_stays() -> None:
    sdfg = dace.SDFG("scalar_to_device")
    sdfg.add_array("A", [8], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("t", dace.float64, transient=True)
    state = sdfg.add_state()
    tasklet = state.add_tasklet("one", {}, {"out": None}, "out = 1.0")
    scalar = state.add_access("t")
    state.add_edge(tasklet, "out", scalar, None, dace.Memlet("t[0]"))
    state.add_nedge(scalar, state.add_access("A"), dace.Memlet("A[3]"))
    sdfg.validate()

    assert ForwardValues().apply_pass(sdfg, {}) is None
    assert "t" in sdfg.arrays
    sdfg.validate()


if __name__ == "__main__":
    test_offset_copy_finds_shifted_source()
    test_copy_map_finds_column_source()
    test_copy_map_finds_halo_source()
    test_store_to_load_finds_tasklet_output()
    test_access_node_store_uses_the_scalar_source_subset()
    test_copy_back_finds_in_place_target()
    test_fill_finds_constant()
    test_scalar_read_finds_source_element()
    test_wcr_writer_refuses()
    test_view_source_refuses()
    test_source_written_between_refuses()
    test_nested_symbol_mapping_differs_refuses()
    test_scalar_broadcast_folds_with_scopes()
    test_scalar_beside_unordered_writer_stays()
    test_forward_values_copy_map()
    test_forward_values_fill()
    test_forward_values_scalar_write()
    test_forward_scalar_write_preserves_a_second_array_consumer()
    test_forward_values_copy_back()
    test_forward_values_scopes_threading()
    test_fill_only_forwards_fills_never_copies()
    test_reaching_writes_scans_the_container_uses_once_per_sdfg()
    test_a_copy_of_an_element_stored_from_a_scalar_reads_the_scalar_and_keeps_its_value()
    test_a_forwarded_store_into_a_transient_a_later_state_reads_stays()
    test_a_map_filling_a_forwarded_transient_keeps_its_write_whole()
    test_a_fill_stays_ahead_of_a_later_write_that_only_a_forwarded_copy_put_behind_it()
    test_a_read_moves_to_the_source_node_its_copy_reads()
    test_forwarding_in_one_nest_keeps_a_same_named_transient_of_another()
    test_a_read_beside_a_write_of_the_source_in_one_map_is_not_forwarded()
    test_a_converting_offset_copy_keeps_its_rounding()
    test_a_stored_element_is_not_read_from_a_source_overwritten_before_the_read()
    test_a_host_scalar_copied_into_a_device_array_stays()
