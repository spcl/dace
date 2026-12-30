# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

import dace
from dace import Memlet, dtypes
from dace import data as dt
from dace.config import Config
from dace.properties import CodeBlock
from dace.sdfg import infer_types
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.transient_reuse import TransientReuse

N_VALUE = 37
K_VALUE = 3


def buffers(sdfg: dace.SDFG) -> list[str]:
    return sorted(name for name, desc in sdfg.arrays.items() if desc.transient and type(desc) is dt.Array)


def elementwise(state, src, dst, expr, extent="N", src_index="i", dst_index="i", wcr=None):
    state.add_mapped_tasklet(
        f"{src.data}_to_{dst.data}",
        {"i": f"0:{extent}"},
        {"x": Memlet(f"{src.data}[{src_index}]")},
        f"y = {expr}",
        {"y": Memlet(f"{dst.data}[{dst_index}]", wcr=wcr)},
        input_nodes={src.data: src},
        output_nodes={dst.data: dst},
        external_edges=True,
    )


def new_sdfg(name, arrays, transients, sizes=None):
    sdfg = dace.SDFG(name)
    sizes = sizes or {}
    for array in arrays:
        sdfg.add_array(array, [sizes.get(array, "N")], dace.float64)
    for array in transients:
        sdfg.add_array(array, [sizes.get(array, "N")], dace.float64, transient=True)
    return sdfg


def chain(state, *steps):
    """``steps`` alternate data names and expressions; each expression maps the previous data to the next."""
    node = state.add_access(steps[0])
    for expr, name in zip(steps[1::2], steps[2::2]):
        nxt = state.add_access(name)
        elementwise(state, node, nxt, expr)
        node = nxt


def reuse(sdfg):
    infer_types.set_default_schedule_and_storage_types(sdfg, None)
    return TransientReuse().apply_pass(sdfg, {})


def run(sdfg, **arrays):
    sdfg.validate()
    sdfg(N=N_VALUE, **arrays)


def test_sequential_states_share_one_buffer():
    sdfg = new_sdfg("reuse_sequential_states", ["A", "B", "C"], ["T1", "T2"])
    chain(sdfg.add_state("s0", is_start_block=True), "A", "2 * x", "T1", "x + 1", "B")
    chain(sdfg.add_state_after(sdfg.start_block, "s1"), "B", "3 * x", "T2", "x - 1", "C")

    renamed = reuse(sdfg)

    assert renamed == {sdfg.cfg_id: {"T2": "T1"}}
    assert buffers(sdfg) == ["T1"]
    connectors = [c for state in sdfg.states() for n in state.nodes() for c in (*n.in_connectors, *n.out_connectors)]
    assert "IN_T1" in connectors and not any("T2" in c for c in connectors)
    A = np.random.rand(N_VALUE)
    B, C = np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, B=B, C=C)
    assert np.allclose(C, 3 * (2 * A + 1) - 1)


def test_a_container_tasklet_code_names_is_renamed_in_the_code():
    """After ``InlineTaskletConnectors`` a tasklet names ``T2`` in its code; sharing ``T1`` renames it there too."""
    from dace.transformation.passes.inline_tasklet_connectors import InlineTaskletConnectors

    sdfg = new_sdfg("reuse_inlined_tasklet_code", ["A", "B", "C"], ["T1", "T2"])
    chain(sdfg.add_state("s0", is_start_block=True), "A", "2 * x", "T1", "x + 1", "B")
    chain(sdfg.add_state_after(sdfg.start_block, "s1"), "B", "3 * x", "T2", "x - 1", "C")
    InlineTaskletConnectors().apply_pass(sdfg, {})
    assert any("T2" in n.code.as_string for s in sdfg.states() for n in s.nodes() if isinstance(n, dace.nodes.Tasklet))

    assert reuse(sdfg) == {sdfg.cfg_id: {"T2": "T1"}}
    assert not any(
        "T2" in n.code.as_string for s in sdfg.states() for n in s.nodes() if isinstance(n, dace.nodes.Tasklet)
    )
    A = np.random.rand(N_VALUE)
    B, C = np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, B=B, C=C)
    assert np.allclose(C, 3 * (2 * A + 1) - 1)


def test_same_state_reader_of_one_writing_the_other_keeps_both():
    sdfg = new_sdfg("reuse_same_state_reversal", ["A", "B", "C"], ["T1", "T2", "T3"])
    state = sdfg.add_state("s0", is_start_block=True)
    a, t1, t2, b, t3, c = (state.add_access(n) for n in ("A", "T1", "T2", "B", "T3", "C"))
    elementwise(state, a, t1, "2 * x")
    elementwise(state, t1, t2, "x", src_index="N - 1 - i")
    elementwise(state, t2, b, "x + 1")
    elementwise(state, b, t3, "3 * x")
    elementwise(state, t3, c, "x - 1")

    reuse(sdfg)

    assert buffers(sdfg) == ["T1", "T2"]
    A = np.random.rand(N_VALUE)
    B, C = np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, B=B, C=C)
    assert np.allclose(C, 3 * ((2 * A)[::-1] + 1) - 1)


def test_loop_carried_transient_is_not_shared():
    sdfg = new_sdfg("reuse_loop_carried", ["A", "C"], ["T1", "T2", "T3"])
    sdfg.add_symbol("K", dace.int64)
    init = sdfg.add_state("init", is_start_block=True)
    chain(init, "A", "x", "T1")
    loop = LoopRegion("loop", "k < K", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())
    first = loop.add_state("first", is_start_block=True)
    chain(first, "T1", "2 * x", "T2")
    chain(loop.add_state_after(first, "second"), "T2", "x + 1", "T1")
    after = sdfg.add_state_after(loop, "after")
    chain(after, "T1", "x", "C")
    chain(sdfg.add_state_after(after, "last"), "C", "x + 1", "T3", "2 * x", "C")

    renamed = reuse(sdfg)

    assert renamed == {sdfg.cfg_id: {"T3": "T1"}}
    assert buffers(sdfg) == ["T1", "T2"]
    A = np.random.rand(N_VALUE)
    C = np.zeros(N_VALUE)
    run(sdfg, A=A, C=C, K=K_VALUE)
    expected = A.copy()
    for _ in range(K_VALUE):
        expected = 2 * expected + 1
    assert np.allclose(C, 2 * (expected + 1))


def test_larger_buffer_is_reused_only_when_provably_large_enough():
    sizes = {"Small": "N - 1", "D": "M", "E": "M", "Other": "M"}
    sdfg = new_sdfg("reuse_symbolic_sizes", ["A", "B", "C", "D", "E"], ["Small", "Big", "Other"], sizes)
    s0 = sdfg.add_state("s0", is_start_block=True)
    a, small, b = s0.add_access("A"), s0.add_access("Small"), s0.add_access("B")
    elementwise(s0, a, small, "2 * x", extent="N - 1")
    elementwise(s0, small, b, "x + 1", extent="N - 1")
    s1 = sdfg.add_state_after(s0, "s1")
    chain(s1, "A", "3 * x", "Big", "x - 1", "C")
    s2 = sdfg.add_state_after(s1, "s2")
    d, other, e = s2.add_access("D"), s2.add_access("Other"), s2.add_access("E")
    elementwise(s2, d, other, "4 * x", extent="M")
    elementwise(s2, other, e, "x + 2", extent="M")

    renamed = reuse(sdfg)

    assert renamed == {sdfg.cfg_id: {"Small": "Big"}}
    assert buffers(sdfg) == ["Big", "Other"]
    assert sdfg.arrays["Big"].lifetime == dtypes.AllocationLifetime.Persistent
    A, D = np.random.rand(N_VALUE), np.random.rand(N_VALUE + 5)
    B, C, E = np.zeros(N_VALUE), np.zeros(N_VALUE), np.zeros(N_VALUE + 5)
    run(sdfg, A=A, B=B, C=C, D=D, E=E, M=N_VALUE + 5)
    assert np.allclose(B[:-1], 2 * A[:-1] + 1)
    assert np.allclose(C, 3 * A - 1)
    assert np.allclose(E, 4 * D + 2)


def nested_increment() -> dace.SDFG:
    inner = dace.SDFG("reuse_nested_increment")
    inner.add_array("inp", ["N"], dace.float64)
    inner.add_array("out", ["N"], dace.float64)
    chain(inner.add_state("body", is_start_block=True), "inp", "x + 1", "out")
    return inner


def test_transient_read_by_later_nested_sdfg_is_not_shared():
    sdfg = new_sdfg("reuse_nested_reader", ["A", "C", "D", "E"], ["T1", "T2", "T3"])
    s0 = sdfg.add_state("s0", is_start_block=True)
    chain(s0, "A", "2 * x", "T1")
    s1 = sdfg.add_state_after(s0, "s1")
    chain(s1, "A", "3 * x", "T2", "x", "C")
    s2 = sdfg.add_state_after(s1, "s2")
    call = s2.add_nested_sdfg(nested_increment(), {"inp": None}, {"out": None}, symbol_mapping={"N": "N"})
    s2.add_edge(s2.add_access("T1"), None, call, "inp", Memlet("T1[0:N]"))
    s2.add_edge(call, "out", s2.add_access("D"), None, Memlet("D[0:N]"))
    chain(sdfg.add_state_after(s2, "s3"), "C", "2 * x", "T3", "x", "E")

    renamed = reuse(sdfg)

    assert renamed == {sdfg.cfg_id: {"T3": "T1"}}
    assert buffers(sdfg) == ["T1", "T2"]
    A = np.random.rand(N_VALUE)
    C, D, E = np.zeros(N_VALUE), np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, C=C, D=D, E=E)
    assert np.allclose(D, 2 * A + 1)
    assert np.allclose(E, 6 * A)


# Reproducer: TransientReuse: a transient a nested SDFG's connector is bound to shares a buffer only of... (3453ed2362)
def test_transient_bound_to_a_nested_sdfg_keeps_its_shape():
    """A nested SDFG's connector must match the array it is bound to: ``T`` (``N``) reaches one, so it may share a
    buffer only of its own shape, never the larger ``Big`` (cp2k_trs4's ``diag_offset`` into a ``9 N`` scratch)."""
    sdfg = new_sdfg("reuse_nested_shape", ["A", "C", "D"], ["T", "Big"], {"Big": "2 * N", "C": "2 * N"})
    s0 = sdfg.add_state("s0", is_start_block=True)
    chain(s0, "A", "2 * x", "T")
    s1 = sdfg.add_state_after(s0, "s1")
    call = s1.add_nested_sdfg(nested_increment(), {"inp": None}, {"out": None}, symbol_mapping={"N": "N"})
    s1.add_edge(s1.add_access("T"), None, call, "inp", Memlet("T[0:N]"))
    s1.add_edge(call, "out", s1.add_access("D"), None, Memlet("D[0:N]"))
    s2 = sdfg.add_state_after(s1, "s2")
    a, big, c = s2.add_access("A"), s2.add_access("Big"), s2.add_access("C")
    elementwise(s2, a, big, "3 * x", extent="N")
    elementwise(s2, big, c, "x - 1", extent="N")

    assert reuse(sdfg) is None
    assert buffers(sdfg) == ["Big", "T"]
    A = np.random.rand(N_VALUE)
    C, D = np.zeros(2 * N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, C=C, D=D)
    assert np.allclose(D, 2 * A + 1)
    assert np.allclose(C[:N_VALUE], 3 * A - 1)


def test_viewed_transient_is_not_shared():
    sdfg = new_sdfg("reuse_viewed", ["A", "B", "C", "D"], ["T1", "T2", "T3"])
    sdfg.add_view("V", ["N"], dace.float64)
    s0 = sdfg.add_state("s0", is_start_block=True)
    a, t1, view, b = s0.add_access("A"), s0.add_access("T1"), s0.add_access("V"), s0.add_access("B")
    elementwise(s0, a, t1, "2 * x")
    s0.add_edge(t1, None, view, "views", Memlet("T1[0:N]"))
    elementwise(s0, view, b, "x + 1")
    s1 = sdfg.add_state_after(s0, "s1")
    chain(s1, "A", "3 * x", "T2", "x", "C")
    chain(sdfg.add_state_after(s1, "s2"), "A", "4 * x", "T3", "x", "D")

    renamed = reuse(sdfg)

    assert renamed == {sdfg.cfg_id: {"T3": "T2"}}
    assert buffers(sdfg) == ["T1", "T2"]
    A = np.random.rand(N_VALUE)
    B, C, D = np.zeros(N_VALUE), np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, B=B, C=C, D=D)
    assert np.allclose(B, 2 * A + 1)
    assert np.allclose(C, 3 * A)
    assert np.allclose(D, 4 * A)


def test_wcr_accumulator_is_not_shared():
    sdfg = new_sdfg("reuse_wcr_accumulator", ["A", "B", "C", "D"], ["Acc", "T2", "T3"])
    s0 = sdfg.add_state("s0", is_start_block=True)
    a0, acc0 = s0.add_access("A"), s0.add_access("Acc")
    elementwise(s0, a0, acc0, "x")
    s1 = sdfg.add_state_after(s0, "s1")
    a1, acc1, b = s1.add_access("A"), s1.add_access("Acc"), s1.add_access("B")
    elementwise(s1, a1, acc1, "2 * x", wcr="lambda u, v: u + v")
    elementwise(s1, acc1, b, "x")
    s2 = sdfg.add_state_after(s1, "s2")
    chain(s2, "A", "3 * x", "T2", "x", "C")
    chain(sdfg.add_state_after(s2, "s3"), "A", "4 * x", "T3", "x", "D")

    renamed = reuse(sdfg)

    assert renamed == {sdfg.cfg_id: {"T3": "T2"}}
    assert buffers(sdfg) == ["Acc", "T2"]
    A = np.random.rand(N_VALUE)
    B, C, D = np.zeros(N_VALUE), np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, B=B, C=C, D=D)
    assert np.allclose(B, 3 * A)
    assert np.allclose(C, 3 * A)
    assert np.allclose(D, 4 * A)


def add_loop(sdfg, after=None):
    loop = LoopRegion("loop", "k < K", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop, is_start_block=after is None)
    if after is not None:
        sdfg.add_edge(after, loop, dace.InterstateEdge())
    return loop


def test_states_of_one_loop_body_share_one_buffer():
    sdfg = new_sdfg("reuse_loop_body_states", ["A", "B", "C"], ["T1", "T2"])
    sdfg.add_symbol("K", dace.int64)
    loop = add_loop(sdfg)
    first = loop.add_state("first", is_start_block=True)
    chain(first, "A", "2 * x", "T1", "x + 1", "B")
    chain(loop.add_state_after(first, "second"), "B", "3 * x", "T2", "x - 1", "C")

    renamed = reuse(sdfg)

    assert renamed == {sdfg.cfg_id: {"T2": "T1"}}
    assert buffers(sdfg) == ["T1"]
    even = N_VALUE - 1  # whole lanes only
    A = np.random.rand(even)
    B, C = np.zeros(even), np.zeros(even)
    run(sdfg, A=A, B=B, C=C, K=K_VALUE)
    assert np.allclose(C, 3 * (2 * A + 1) - 1)


def increment_two() -> dace.SDFG:
    """One lane of a tile: ``out[lo:lo + 2] = inp[lo:lo + 2] + 1``, on the whole arrays."""
    inner = dace.SDFG("reuse_increment_two")
    inner.add_symbol("lo", dace.int64)
    inner.add_array("inp", ["N"], dace.float64)
    inner.add_array("out", ["N"], dace.float64)
    state = inner.add_state("body", is_start_block=True)
    elementwise(state, state.add_read("inp"), state.add_write("out"), "x + 1", "2", "lo + i", "lo + i")
    return inner


# Reproducer (never remove): a transient that the nests of a tile map store whole was live all around the loop holding it,
# so no buffer was shared (icon_aes_graupel: 64 fields over all levels)
def test_a_store_through_the_nests_of_a_tile_map_ends_the_value_of_the_last_iteration():
    sdfg = new_sdfg("reuse_nest_store", ["A", "B", "C"], ["T1", "T2"])
    sdfg.add_symbol("K", dace.int64)
    loop = add_loop(sdfg)
    state = loop.add_state("first", is_start_block=True)
    for source, transient, target in [("A", "T1", "B"), ("B", "T2", "C")]:
        body = state.add_nested_sdfg(increment_two(), {"inp": None}, {"out": None}, {"lo": "i", "N": "N"})
        entry, exit_node = state.add_map(f"fill_{transient}", {"i": "0:N:2"})
        state.add_memlet_path(state.add_access(source), entry, body, dst_conn="inp", memlet=Memlet(f"{source}[0:N]"))
        written = state.add_access(transient)
        state.add_memlet_path(body, exit_node, written, src_conn="out", memlet=Memlet(f"{transient}[0:N]"))
        state = loop.add_state_after(state, f"use_{transient}")
        chain(state, transient, "2 * x", target)
        state = loop.add_state_after(state, f"after_{transient}")

    renamed = reuse(sdfg)

    assert renamed == {sdfg.cfg_id: {"T2": "T1"}}
    even = N_VALUE - 1  # whole lanes only
    A = np.random.rand(even)
    B, C = np.zeros(even), np.zeros(even)
    sdfg.validate()
    sdfg(A=A, B=B, C=C, K=K_VALUE, N=even)
    assert np.allclose(C, 2 * (2 * (A + 1) + 1))


# Reproducer (never remove): a per-column scratch hoisted out of its kernel was live all around the loop holding it
# (icon_aes_graupel: 21 fields over all levels that one kernel writes and reads itself)
@pytest.mark.parametrize("filled, shared", [("0:2", True), ("0:1", False)])
def test_a_scratch_each_map_iteration_fills_for_itself_is_dead_between_two_runs(filled, shared):
    sdfg = new_sdfg("reuse_scoped_scratch", ["A", "B", "C"], [])
    sdfg.add_symbol("K", dace.int64)
    loop = add_loop(sdfg)
    state = loop.add_state("first", is_start_block=True)
    for source, transient, target in [("A", "T1", "B"), ("B", "T2", "C")]:
        sdfg.add_array(transient, ["N", 2], dace.float64, transient=True, lifetime=dtypes.AllocationLifetime.SDFG)
        entry, exit_node = state.add_map(f"rows_{transient}", {"i": "0:N"})
        fill_entry, fill_exit = state.add_map(f"fill_{transient}", {"j": filled})
        add = state.add_tasklet("add", {"x"}, {"y"}, "y = x + 1")
        scratch = state.add_access(transient)
        double = state.add_tasklet("double", {"x"}, {"y"}, "y = 2 * x")
        state.add_memlet_path(
            state.add_access(source), entry, fill_entry, add, dst_conn="x", memlet=Memlet(f"{source}[i]")
        )
        state.add_memlet_path(add, fill_exit, scratch, src_conn="y", memlet=Memlet(f"{transient}[i, j]"))
        state.add_edge(scratch, None, double, "x", Memlet(f"{transient}[i, 0]"))
        state.add_memlet_path(double, exit_node, state.add_access(target), src_conn="y", memlet=Memlet(f"{target}[i]"))
        state = loop.add_state_after(state, f"after_{transient}")

    renamed = reuse(sdfg)

    assert renamed == ({sdfg.cfg_id: {"T2": "T1"}} if shared else None)
    A = np.random.rand(N_VALUE)
    B, C = np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, B=B, C=C, K=K_VALUE)
    assert np.allclose(C, 2 * (2 * (A + 1) + 1))


# Reproducer (never remove): a nest storing one element of a buffer counted as storing element 0 of it, the index of its
# body, so the maps around the nest never added up to the whole buffer
def test_a_scratch_filled_through_slice_connectors_is_dead_between_two_runs():
    sdfg = new_sdfg("reuse_slice_scratch", ["A", "B", "C"], [])
    sdfg.add_symbol("K", dace.int64)
    loop = add_loop(sdfg)
    state = loop.add_state("first", is_start_block=True)
    for source, transient, target in [("A", "T1", "B"), ("B", "T2", "C")]:
        sdfg.add_array(transient, ["N", 2], dace.float64, transient=True, lifetime=dtypes.AllocationLifetime.SDFG)
        inner = dace.SDFG(f"add_one_{transient}")
        inner.add_array("inp", [1], dace.float64)
        inner.add_array("out", [1, 1], dace.float64)
        body = inner.add_state("body", is_start_block=True)
        add = body.add_tasklet("add", {"x"}, {"y"}, "y = x + 1")
        body.add_edge(body.add_read("inp"), None, add, "x", Memlet("inp[0]"))
        body.add_edge(add, "y", body.add_write("out"), None, Memlet("out[0, 0]"))
        entry, exit_node = state.add_map(f"rows_{transient}", {"i": "0:N"})
        fill_entry, fill_exit = state.add_map(f"fill_{transient}", {"j": "0:2"})
        call = state.add_nested_sdfg(inner, {"inp": None}, {"out": None})
        scratch = state.add_access(transient)
        double = state.add_tasklet("double", {"x"}, {"y"}, "y = 2 * x")
        state.add_memlet_path(
            state.add_access(source), entry, fill_entry, call, dst_conn="inp", memlet=Memlet(f"{source}[i]")
        )
        state.add_memlet_path(call, fill_exit, scratch, src_conn="out", memlet=Memlet(f"{transient}[i, j]"))
        state.add_edge(scratch, None, double, "x", Memlet(f"{transient}[i, 1]"))
        state.add_memlet_path(double, exit_node, state.add_access(target), src_conn="y", memlet=Memlet(f"{target}[i]"))
        state = loop.add_state_after(state, f"after_{transient}")

    renamed = reuse(sdfg)

    assert renamed == {sdfg.cfg_id: {"T2": "T1"}}
    A = np.random.rand(N_VALUE)
    B, C = np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, B=B, C=C, K=K_VALUE)
    assert np.allclose(C, 2 * (2 * (A + 1) + 1))


def test_buffer_written_again_shares_the_gap_between_its_live_ranges():
    sdfg = new_sdfg("reuse_two_live_ranges", ["A", "B", "C", "D"], ["T", "U"])
    s0 = sdfg.add_state("s0", is_start_block=True)
    chain(s0, "A", "2 * x", "T", "x + 1", "B")
    s1 = sdfg.add_state_after(s0, "s1")
    chain(s1, "A", "3 * x", "U", "x + 1", "C")
    s2 = sdfg.add_state_after(s1, "s2")
    chain(s2, "A", "4 * x", "T", "x + 1", "D")

    assert reuse(sdfg) == {sdfg.cfg_id: {"U": "T"}}
    A = np.random.rand(N_VALUE)
    B, C, D = np.zeros(N_VALUE), np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, B=B, C=C, D=D)
    assert np.allclose(B, 2 * A + 1) and np.allclose(C, 3 * A + 1) and np.allclose(D, 4 * A + 1)


def test_whole_copy_between_arrays_goes_with_their_shared_buffer():
    sdfg = new_sdfg("reuse_handed_over", ["A", "B", "C"], ["T", "U"])
    s0 = sdfg.add_state("s0", is_start_block=True)
    chain(s0, "A", "2 * x", "T")
    s1 = sdfg.add_state_after(s0, "s1")
    s1.add_nedge(s1.add_access("T"), s1.add_access("U"), Memlet("T[0:N]"))
    s2 = sdfg.add_state_after(s1, "s2")
    chain(s2, "U", "x + 1", "B")

    assert reuse(sdfg) == {sdfg.cfg_id: {"U": "T"}}
    assert all(e.data.is_empty() for e in s1.edges())
    A = np.random.rand(N_VALUE)
    B = np.zeros(N_VALUE)
    run(sdfg, A=A, B=B, C=np.zeros(N_VALUE))
    assert np.allclose(B, 2 * A + 1)


def test_indirect_write_does_not_end_a_live_range():
    """``T[(i * i) % N]`` propagates to ``T[0:N]``: what it misses stays live across the back edge."""
    sdfg = new_sdfg("reuse_indirect_write", ["A", "B", "C"], ["T", "U"])
    init = sdfg.add_state("init", is_start_block=True)
    chain(init, "A", "x", "T")
    loop = LoopRegion("loop", "k < 2", "k", "k = 0", "k = k + 1", sdfg=sdfg)
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())
    body = loop.add_state("body", is_start_block=True)
    t = body.add_access("T")
    elementwise(body, body.add_access("A"), t, "2 * x", dst_index="(i * i) % N")
    elementwise(body, t, body.add_access("B"), "x")
    chain(loop.add_state_after(body, "other"), "A", "5 * x", "U", "x", "C")

    assert reuse(sdfg) is None


def test_value_kept_across_calls_is_not_shared():
    sdfg = new_sdfg("reuse_kept_across_calls", ["A", "B", "C"], ["T", "U"])
    sdfg.arrays["T"].lifetime = dtypes.AllocationLifetime.Persistent
    s0 = sdfg.add_state("s0", is_start_block=True)
    chain(s0, "T", "x", "B")
    s1 = sdfg.add_state_after(s0, "s1")
    chain(s1, "A", "x", "T")
    chain(sdfg.add_state_after(s1, "s2"), "A", "2 * x", "U", "x", "C")

    assert reuse(sdfg) is None


def test_branches_of_a_conditional_share_one_buffer():
    sdfg = new_sdfg("reuse_conditional_branches", ["A", "B"], ["T1", "T2"])
    sdfg.add_symbol("c", dace.int64)
    cond = ConditionalBlock("cond")
    sdfg.add_node(cond, is_start_block=True)
    for i, (condition, name, expr) in enumerate((("c > 0", "T1", "2 * x"), (None, "T2", "3 * x"))):
        branch = ControlFlowRegion(f"branch{i}", sdfg=sdfg)
        cond.add_branch(CodeBlock(condition) if condition else None, branch)
        chain(branch.add_state(f"body{i}", is_start_block=True), "A", expr, name, "x + 1", "B")

    renamed = reuse(sdfg)

    assert renamed == {sdfg.cfg_id: {"T2": "T1"}}
    assert buffers(sdfg) == ["T1"]
    A = np.random.rand(N_VALUE)
    for c, factor in ((1, 2), (0, 3)):
        B = np.zeros(N_VALUE)
        run(sdfg, A=A, B=B, c=c)
        assert np.allclose(B, factor * A + 1)


def test_transient_live_across_loop_is_not_shared_with_the_loop_body():
    sdfg = new_sdfg("reuse_live_across_loop", ["A", "B", "C"], ["T1", "T2"])
    sdfg.add_symbol("K", dace.int64)
    init = sdfg.add_state("init", is_start_block=True)
    chain(init, "A", "2 * x", "T1")
    loop = add_loop(sdfg, init)
    chain(loop.add_state("body", is_start_block=True), "A", "3 * x", "T2", "x + 1", "B")
    chain(sdfg.add_state_after(loop, "after"), "T1", "x - 1", "C")

    assert reuse(sdfg) is None
    assert buffers(sdfg) == ["T1", "T2"]
    even = N_VALUE - 1  # whole lanes only
    A = np.random.rand(even)
    B, C = np.zeros(even), np.zeros(even)
    run(sdfg, A=A, B=B, C=C, K=K_VALUE)
    assert np.allclose(B, 3 * A + 1)
    assert np.allclose(C, 2 * A - 1)


def test_value_carried_across_back_edge_is_not_shared():
    """``T1`` is read in ``first`` before ``second`` writes it: the previous iteration's value, live across ``third``."""
    sdfg = new_sdfg("reuse_back_edge_carried", ["A", "C", "D"], ["T1", "T2"])
    sdfg.add_symbol("K", dace.int64)
    loop = add_loop(sdfg)
    first = loop.add_state("first", is_start_block=True)
    chain(first, "T1", "x", "C")
    second = loop.add_state_after(first, "second")
    chain(second, "A", "2 * x", "T1")
    chain(loop.add_state_after(second, "third"), "A", "3 * x", "T2", "x", "D")

    assert reuse(sdfg) is None
    assert buffers(sdfg) == ["T1", "T2"]
    A = np.random.rand(N_VALUE)
    C, D = np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, C=C, D=D, K=K_VALUE)
    assert np.allclose(C, 2 * A)
    assert np.allclose(D, 3 * A)


def test_transient_read_on_interstate_edge_is_not_shared():
    sdfg = new_sdfg("reuse_interstate_read", ["A", "B", "C"], ["T1", "T2"])
    sdfg.add_symbol("m", dace.float64)
    s0 = sdfg.add_state("s0", is_start_block=True)
    chain(s0, "A", "x", "T1")
    s1 = sdfg.add_state_after(s0, "s1")
    chain(s1, "A", "2 * x", "T2", "x", "B")
    s2 = sdfg.add_state("s2")
    sdfg.add_edge(s1, s2, dace.InterstateEdge(assignments={"m": "T1[1]"}))
    chain(s2, "A", "x + m", "C")

    assert reuse(sdfg) is None
    assert buffers(sdfg) == ["T1", "T2"]
    A = np.random.rand(N_VALUE)
    B, C = np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, B=B, C=C)
    assert np.allclose(C, A + A[1])


def in_map_temporary(state, src, tmp, dst, expr):
    """``dst[i] = f(src[i])`` through ``tmp[i]``, whose access node is inside the map."""
    entry, exit_ = state.add_map(f"{tmp}_map", {"i": "0:N"})
    write = state.add_tasklet(f"{tmp}_write", {"x": None}, {"y": None}, f"y = {expr}")
    read = state.add_tasklet(f"{tmp}_read", {"x": None}, {"y": None}, "y = x + 1")
    node = state.add_access(tmp)
    state.add_memlet_path(state.add_access(src), entry, write, dst_conn="x", memlet=Memlet(f"{src}[i]"))
    state.add_edge(write, "y", node, None, Memlet(f"{tmp}[i]"))
    state.add_edge(node, None, read, "x", Memlet(f"{tmp}[i]"))
    state.add_memlet_path(read, exit_, state.add_access(dst), src_conn="y", memlet=Memlet(f"{dst}[i]"))


def test_in_map_transients_share_only_when_allocated_outside_the_map():
    """SDFG-lifetime ``T1``/``T2`` are one buffer for all iterations already; Scope-lifetime ``P1``/``P2`` may be
    allocated privately per iteration and stay apart."""
    sdfg = new_sdfg("reuse_in_map", ["A", "B", "C", "D", "E"], ["T1", "T2", "P1", "P2"])
    for name in ("T1", "T2", "P1", "P2"):
        sdfg.arrays[name].storage = dtypes.StorageType.CPU_Heap
    for name in ("T1", "T2"):
        sdfg.arrays[name].lifetime = dtypes.AllocationLifetime.SDFG
    s0 = sdfg.add_state("s0", is_start_block=True)
    in_map_temporary(s0, "A", "T1", "B", "2 * x")
    s1 = sdfg.add_state_after(s0, "s1")
    in_map_temporary(s1, "A", "T2", "C", "3 * x")
    s2 = sdfg.add_state_after(s1, "s2")
    in_map_temporary(s2, "A", "P1", "D", "4 * x")
    in_map_temporary(sdfg.add_state_after(s2, "s3"), "A", "P2", "E", "5 * x")

    renamed = reuse(sdfg)

    assert renamed == {sdfg.cfg_id: {"T2": "T1"}}
    assert buffers(sdfg) == ["P1", "P2", "T1"]
    A = np.random.rand(N_VALUE)
    B, C, D, E = (np.zeros(N_VALUE) for _ in range(4))
    run(sdfg, A=A, B=B, C=C, D=D, E=E)
    for out, factor in ((B, 2), (C, 3), (D, 4), (E, 5)):
        assert np.allclose(out, factor * A + 1)


def gpu_sequential_states(name: str) -> dace.SDFG:
    sdfg = new_sdfg(name, ["A", "B", "C"], ["T1", "T2"])
    chain(sdfg.add_state("s0", is_start_block=True), "A", "2 * x", "T1", "x + 1", "B")
    chain(sdfg.add_state_after(sdfg.start_block, "s1"), "B", "3 * x", "T2", "x - 1", "C")
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    return sdfg


@pytest.mark.gpu
@pytest.mark.parametrize("streams", [-1, 0])
def test_gpu_transients_shared_only_on_one_stream(streams):
    backend = Config.get("compiler", "cuda", "backend")
    sdfg = gpu_sequential_states(f"reuse_gpu_{backend}_streams_{abs(streams)}")
    gpu = [n for n, d in sdfg.arrays.items() if d.transient and d.storage == dtypes.StorageType.GPU_Global]
    with dace.config.set_temporary("compiler", "cuda", "max_concurrent_streams", value=streams):
        reuse(sdfg)
        after = [n for n, d in sdfg.arrays.items() if d.transient and d.storage == dtypes.StorageType.GPU_Global]
        assert len(after) == (len(gpu) - 2 if streams == -1 else len(gpu))
        A = np.random.rand(N_VALUE)
        B, C = np.zeros(N_VALUE), np.zeros(N_VALUE)
        run(sdfg, A=A, B=B, C=C)
    assert np.allclose(C, 3 * (2 * A + 1) - 1)


def test_a_scope_connector_named_after_another_array_keeps_the_renamed_one_apart():
    """Connector names need not match their data: a map passing ``B`` through ``IN_T1`` also reads ``T2``, which is
    renamed to ``T1``; its connector keeps its own name instead of becoming a second ``IN_T1``."""
    sdfg = new_sdfg("reuse_taken_connector", ["A", "B", "C"], ["T1", "T2"])
    chain(sdfg.add_state("s0", is_start_block=True), "A", "2 * x", "T1", "x + 1", "B")
    s1 = sdfg.add_state_after(sdfg.start_block, "s1")
    chain(s1, "B", "3 * x", "T2")
    t2 = next(n for n in s1.data_nodes() if n.data == "T2")
    b = next(n for n in s1.data_nodes() if n.data == "B")
    _, entry, _ = s1.add_mapped_tasklet(
        "T2_plus_B",
        {"i": "0:N"},
        {"x": Memlet("T2[i]"), "z": Memlet("B[i]")},
        "y = x + z",
        {"y": Memlet("C[i]")},
        input_nodes={"T2": t2, "B": b},
        external_edges=True,
    )
    for edge in s1.in_edges_by_connector(entry, "IN_B"):
        edge.dst_conn = "IN_T1"
    for edge in s1.out_edges_by_connector(entry, "OUT_B"):
        edge.src_conn = "OUT_T1"
    entry.add_in_connector("IN_T1", entry.in_connectors.pop("IN_B"), force=True)
    entry.add_out_connector("OUT_T1", entry.out_connectors.pop("OUT_B"), force=True)

    assert reuse(sdfg) == {sdfg.cfg_id: {"T2": "T1"}}
    A = np.random.rand(N_VALUE)
    B, C = np.zeros(N_VALUE), np.zeros(N_VALUE)
    run(sdfg, A=A, B=B, C=C)
    assert np.allclose(C, 4 * (2 * A + 1))


if __name__ == "__main__":
    test_sequential_states_share_one_buffer()
    test_same_state_reader_of_one_writing_the_other_keeps_both()
    test_loop_carried_transient_is_not_shared()
    test_larger_buffer_is_reused_only_when_provably_large_enough()
    test_transient_read_by_later_nested_sdfg_is_not_shared()
    test_viewed_transient_is_not_shared()
    test_wcr_accumulator_is_not_shared()
    test_states_of_one_loop_body_share_one_buffer()
    test_a_store_through_the_nests_of_a_tile_map_ends_the_value_of_the_last_iteration()
    test_a_scratch_filled_through_slice_connectors_is_dead_between_two_runs()
    test_buffer_written_again_shares_the_gap_between_its_live_ranges()
    test_whole_copy_between_arrays_goes_with_their_shared_buffer()
    test_indirect_write_does_not_end_a_live_range()
    test_value_kept_across_calls_is_not_shared()
    test_branches_of_a_conditional_share_one_buffer()
    test_transient_live_across_loop_is_not_shared_with_the_loop_body()
    test_value_carried_across_back_edge_is_not_shared()
    test_transient_read_on_interstate_edge_is_not_shared()
    test_in_map_transients_share_only_when_allocated_outside_the_map()
    test_gpu_transients_shared_only_on_one_stream(-1)
    test_gpu_transients_shared_only_on_one_stream(0)
    test_a_scope_connector_named_after_another_array_keeps_the_renamed_one_apart()
