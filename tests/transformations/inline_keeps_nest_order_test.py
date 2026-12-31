# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""InlineSDFG keeps the order a nested SDFG enforced as a unit: a later write to a container the nest read must still
come after that read once the nest is spliced in."""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.interstate.sdfg_nesting import InlineSDFG

N = dace.symbol("N")


def single_state(name: str, tasklets: list[tuple[str, dict[str, str], str, dict[str, str]]]) -> dace.SDFG:
    """One state of tasklets; each reads and writes one-element arrays named by its connector maps."""
    sdfg = dace.SDFG(name)
    for _, reads, _, writes in tasklets:
        for data in (*reads.values(), *writes.values()):
            if data not in sdfg.arrays:
                sdfg.add_array(data, [1], dace.float64)
    state = sdfg.add_state()
    for label, reads, code, writes in tasklets:
        tasklet = state.add_tasklet(label, dict.fromkeys(reads), dict.fromkeys(writes), code)
        for conn, data in reads.items():
            state.add_edge(state.add_read(data), None, tasklet, conn, dace.Memlet(f"{data}[0]"))
        for conn, data in writes.items():
            state.add_edge(tasklet, conn, state.add_write(data), None, dace.Memlet(f"{data}[0]"))
    return sdfg


def read_then_write() -> dace.SDFG:
    """``first`` reads G (t = 2 * G) and computes f = 3 * x; its sibling ``second`` writes q = t and G = f. Only the
    nesting orders ``first``'s read of G before ``second``'s write of it: the write depends on f, not on the read."""
    sdfg = dace.SDFG("inline_keeps_nest_order")
    for name in ("G", "q", "x"):
        sdfg.add_array(name, [1], dace.float64)
    sdfg.add_transient("T", [1], dace.float64)
    sdfg.add_transient("F", [1], dace.float64)
    state = sdfg.add_state()
    first = state.add_nested_sdfg(
        single_state(
            "first",
            [
                ("read_g", {"a": "g_in"}, "b = 2.0 * a", {"b": "t_out"}),
                ("scale", {"a": "x_in"}, "b = 3.0 * a", {"b": "f_out"}),
            ],
        ),
        dict.fromkeys(["g_in", "x_in"]),
        dict.fromkeys(["t_out", "f_out"]),
    )
    second = state.add_nested_sdfg(
        single_state(
            "second",
            [("write_q", {"a": "t_in"}, "b = a", {"b": "q_out"}), ("write_g", {"a": "f_in"}, "b = a", {"b": "g_out"})],
        ),
        dict.fromkeys(["t_in", "f_in"]),
        dict.fromkeys(["g_out", "q_out"]),
    )
    state.add_edge(state.add_read("G"), None, first, "g_in", dace.Memlet("G[0]"))
    state.add_edge(state.add_read("x"), None, first, "x_in", dace.Memlet("x[0]"))
    t, f = state.add_access("T"), state.add_access("F")
    state.add_edge(first, "t_out", t, None, dace.Memlet("T[0]"))
    state.add_edge(first, "f_out", f, None, dace.Memlet("F[0]"))
    state.add_edge(t, None, second, "t_in", dace.Memlet("T[0]"))
    state.add_edge(f, None, second, "f_in", dace.Memlet("F[0]"))
    state.add_edge(second, "g_out", state.add_write("G"), None, dace.Memlet("G[0]"))
    state.add_edge(second, "q_out", state.add_write("q"), None, dace.Memlet("q[0]"))
    sdfg.validate()
    return sdfg


def has_path(state: dace.SDFGState, src: nodes.Node, dst: nodes.Node) -> bool:
    stack, seen = [src], {src}
    while stack:
        for edge in state.out_edges(stack.pop()):
            if edge.dst is dst:
                return True
            if edge.dst not in seen:
                seen.add(edge.dst)
                stack.append(edge.dst)
    return False


def tasklet(state: dace.SDFGState, label: str) -> nodes.Tasklet:
    return next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == label)


def test_the_read_of_a_container_stays_before_a_later_write_of_it():
    sdfg = read_then_write()

    assert sdfg.apply_transformations_repeated(InlineSDFG, validate=False) == 2

    state = sdfg.start_state
    assert has_path(state, tasklet(state, "read_g"), tasklet(state, "write_g"))
    sdfg.validate()


def test_the_inlined_program_reads_the_old_value():
    sdfg = read_then_write()
    sdfg.apply_transformations_repeated(InlineSDFG)
    G, q, x = np.array([5.0]), np.array([0.0]), np.array([1.0])

    sdfg(G=G, q=q, x=x)

    assert (q[0], G[0]) == (10.0, 3.0)


def test_a_map_in_the_nest_runs_before_a_copy_of_what_it_wrote():
    """A one-state nest holds two input-less fill maps; the copy out of the second must see its values."""
    inner = dace.SDFG("two_fills")
    state = inner.add_state(is_start_block=True)
    for name, value in (("a", 1), ("b", 2)):
        inner.add_array(name, [4], dace.float64)
        state.add_mapped_tasklet(
            f"fill_{name}", {"j": "0:4"}, {}, f"o = {value}", {"o": dace.Memlet(f"{name}[j]")}, external_edges=True
        )
    sdfg = dace.SDFG("nest_of_two_fills")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_transient("b", [4], dace.float64)
    sdfg.add_array("c", [4], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    nest = state.add_nested_sdfg(inner, {}, {"a": None, "b": None})
    b = state.add_access("b")
    state.add_edge(nest, "a", state.add_write("a"), None, dace.Memlet("a[0:4]"))
    state.add_edge(nest, "b", b, None, dace.Memlet("b[0:4]"))
    state.add_nedge(b, state.add_write("c"), dace.Memlet("b[0:4]"))
    assert sdfg.apply_transformations_repeated(InlineSDFG) == 1
    a, c = np.zeros(4), np.zeros(4)

    sdfg(a=a, c=c)

    assert np.all(c == 2.0)


def test_a_mapped_value_is_not_captured_by_an_inner_map():
    inner = dace.SDFG("inner_map_i")
    inner.add_array("a", [3, 3], dace.float64)
    inner.add_array("b", [3, 3], dace.float64)
    inner.add_symbol("k", dace.int64)
    inner.add_state(is_start_block=True).add_mapped_tasklet(
        "m", {"i": "0:3"}, {"q": dace.Memlet("a[k, i]")}, "o = q", {"o": dace.Memlet("b[k, i]")}, external_edges=True
    )
    sdfg = dace.SDFG("outer_map_i")
    sdfg.add_array("A", [3, 3], dace.float64)
    sdfg.add_array("B", [3, 3], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("outer", {"i": "0:3"})
    nest = state.add_nested_sdfg(inner, {"a": None}, {"b": None}, symbol_mapping={"k": "i"})
    state.add_memlet_path(state.add_read("A"), entry, nest, dst_conn="a", memlet=dace.Memlet("A[0:3, 0:3]"))
    state.add_memlet_path(nest, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[0:3, 0:3]"))

    assert sdfg.apply_transformations_repeated(InlineSDFG) == 1
    assert [n.map.params for n in state.nodes() if isinstance(n, dace.nodes.MapEntry)] == [["i"], ["i_0"]]
    A, B = np.arange(9.0).reshape(3, 3), np.zeros((3, 3))
    sdfg(A=A, B=B)
    assert np.array_equal(A, B)


@dace.program
def shift_by(a: dace.float64[N], k: dace.int64):
    for i in dace.map[0:N]:
        a[i] = a[i] * 2 + k


@dace.program
def calls_with_its_iterator(a: dace.float64[N]):
    for i in range(3):
        shift_by(a, i)


@dace.program
def fill_row(row: dace.float64[N]):
    for i in dace.map[0:N]:
        row[i] = i


@dace.program
def calls_with_a_row(A: dace.float64[3, N]):
    for i in range(3):
        fill_row(A[i])


@pytest.mark.parametrize("simplify", [False, True])
def test_a_callee_map_named_like_the_callers_loop_keeps_the_loop_value(simplify):
    """Reproducer: simplification moved the loop's ``i`` (as ``k``) into the callee's ``Map i``, which captured it."""
    a = np.arange(5.0)
    expected = a.copy()
    for i in range(3):
        expected = expected * 2 + i
    calls_with_its_iterator.to_sdfg(simplify=simplify)(a=a, N=5)
    assert np.array_equal(a, expected)


@pytest.mark.parametrize("simplify", [False, True])
def test_a_row_passed_to_a_callee_map_named_like_the_loop_stays_that_row(simplify):
    """Reproducer: the window ``A[i, :]`` composed into the callee's ``Map i`` became ``A[i, i]``."""
    A = np.zeros((3, 5))
    calls_with_a_row.to_sdfg(simplify=simplify)(A=A, N=5)
    assert np.array_equal(A, np.tile(np.arange(5.0), (3, 1)))


def test_a_nested_constant_does_not_take_over_a_parent_symbol():
    inner = dace.SDFG("reads_constant")
    inner.add_array("o", [2], dace.float64)
    inner.add_constant("c", 3)
    tasklet_state = inner.add_state(is_start_block=True)
    t = tasklet_state.add_tasklet("t", {}, {"v"}, "v = c")
    tasklet_state.add_edge(t, "v", tasklet_state.add_write("o"), None, dace.Memlet("o[0]"))
    sdfg = dace.SDFG("parent_symbol_c")
    sdfg.add_array("o", [2], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    first = sdfg.add_state(is_start_block=True)
    state = sdfg.add_state()
    sdfg.add_edge(first, state, dace.InterstateEdge(assignments={"c": "100"}))
    out = state.add_write("o")
    nest = state.add_nested_sdfg(inner, {}, {"o": None})
    state.add_edge(nest, "o", out, None, dace.Memlet("o[0]"))
    t = state.add_tasklet("read", {}, {"v"}, "v = c")
    state.add_edge(t, "v", out, None, dace.Memlet("o[1]"))
    assert sdfg.apply_transformations_repeated(InlineSDFG) == 1
    o = np.zeros(2)

    sdfg(o=o)

    assert list(o) == [3.0, 100.0]


def copy_beside_a_produced_input() -> dace.SDFG:
    """In a map over i, ``produce`` writes ``t``; a one-state nest copies ``B[i]`` into its scalar ``s`` and adds ``t``.
    The copy into ``s`` depends on nothing ``produce`` touches."""
    inner = dace.SDFG("copy_and_add")
    inner.add_array("x", [1], dace.float64)
    inner.add_array("b", [4], dace.float64)
    inner.add_array("o", [4], dace.float64)
    inner.add_symbol("i", dace.int64)
    inner.add_scalar("s", dace.float64, transient=True)
    nstate = inner.add_state(is_start_block=True)
    s = nstate.add_access("s")
    nstate.add_nedge(nstate.add_read("b"), s, dace.Memlet(data="s", subset="0", other_subset="i"))
    add = nstate.add_tasklet("add", {"p", "q"}, {"r"}, "r = p + q")
    nstate.add_edge(s, None, add, "p", dace.Memlet("s[0]"))
    nstate.add_edge(nstate.add_read("x"), None, add, "q", dace.Memlet("x[0]"))
    nstate.add_edge(add, "r", nstate.add_write("o"), None, dace.Memlet("o[i]"))
    sdfg = dace.SDFG("copy_beside_a_produced_input")
    for name in ("A", "B", "O"):
        sdfg.add_array(name, [4], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("outer", {"i": "0:4"})
    produce = state.add_tasklet("produce", {"a"}, {"r"}, "r = 2.0 * a")
    state.add_memlet_path(state.add_read("A"), entry, produce, dst_conn="a", memlet=dace.Memlet("A[i]"))
    t = state.add_access("t")
    state.add_edge(produce, "r", t, None, dace.Memlet("t[0]"))
    nest = state.add_nested_sdfg(inner, {"x", "b"}, {"o"}, symbol_mapping={"i": "i"})
    state.add_edge(t, None, nest, "x", dace.Memlet("t[0]"))
    state.add_memlet_path(state.add_read("B"), entry, nest, dst_conn="b", memlet=dace.Memlet("B[0:4]"))
    state.add_memlet_path(nest, exit_node, state.add_write("O"), src_conn="o", memlet=dace.Memlet("O[0:4]"))
    sdfg.validate()
    return sdfg


# Reproducer: canonicalize_real_world_patterns_test::test_cloudsc_iphase_shape kept three JL maps where two fuse, because
# inlining ordered the copy ``iphase -> iphase_index`` behind the fluxq producer: the map entry feeding that copy counted
# as an earlier write of ``iphase_index``.
def test_a_copy_the_scope_entry_feeds_is_not_ordered_behind_an_unrelated_input():
    sdfg = copy_beside_a_produced_input()

    assert sdfg.apply_transformations_repeated(InlineSDFG) == 1

    state = sdfg.start_state
    s = next(n for n in state.data_nodes() if n.data == "s")
    t = next(n for n in state.data_nodes() if n.data == "t")
    assert not has_path(state, t, s)
    A, B, O = np.arange(4.0), np.arange(4.0) + 10.0, np.zeros(4)
    sdfg(A=A, B=B, O=O)
    assert np.allclose(O, 2.0 * A + B)


if __name__ == "__main__":
    test_the_read_of_a_container_stays_before_a_later_write_of_it()
    test_the_inlined_program_reads_the_old_value()
    test_a_map_in_the_nest_runs_before_a_copy_of_what_it_wrote()
    test_a_mapped_value_is_not_captured_by_an_inner_map()
    for simplify in (False, True):
        test_a_callee_map_named_like_the_callers_loop_keeps_the_loop_value(simplify)
        test_a_row_passed_to_a_callee_map_named_like_the_loop_stays_that_row(simplify)
    test_a_nested_constant_does_not_take_over_a_parent_symbol()
    test_a_copy_the_scope_entry_feeds_is_not_ordered_behind_an_unrelated_input()


@pytest.mark.parametrize("order", [(0, 1, 2, 3, 4, 5), (5, 4, 3, 2, 1, 0), (2, 5, 0, 3, 1, 4), (4, 1, 3, 0, 5, 2)])
def test_the_ordering_edges_follow_the_edges_of_the_nest(order: tuple[int, ...]):
    """Six writes of ``A`` follow the nest that reads it. The edges ordering the read ahead of them come in the order of
    the nest's out-edges in every run, as two compilations of one program must give one SDFG."""
    inner = single_state(
        "inner",
        [("read", {"a": "A"}, "b = a", {"b": "B"})] + [(f"make{i}", {}, "o = 1", {"o": f"O{i}"}) for i in order],
    )
    sdfg = dace.SDFG("outer")
    for name in inner.arrays:
        sdfg.add_array(name, [1], dace.float64)
    state = sdfg.add_state()
    nest = state.add_nested_sdfg(inner, {"A"}, {"B", *(f"O{i}" for i in order)})
    state.add_edge(state.add_read("A"), None, nest, "A", dace.Memlet("A[0]"))
    state.add_edge(nest, "B", state.add_write("B"), None, dace.Memlet("B[0]"))
    made = {i: state.add_access(f"O{i}") for i in range(len(order))}
    for i in order:
        state.add_edge(nest, f"O{i}", made[i], None, dace.Memlet(f"O{i}[0]"))
        after = state.add_tasklet(f"write{i}", {"o"}, {"a"}, "a = o")
        state.add_edge(made[i], None, after, "o", dace.Memlet(f"O{i}[0]"))
        state.add_edge(after, "a", state.add_write("A"), None, dace.Memlet("A[0]"))

    assert sdfg.apply_transformations(InlineSDFG) == 1

    ordered = [e.dst.data for e in state.edges() if e.data.is_empty() and e.src is tasklet(state, "read")]
    assert ordered == [f"O{i}" for i in order]
