# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for :mod:`dace.transformation.passes.canonicalize.redundant_ordering_edge_elimination`."""

import numpy as np

import dace
from dace import graphlib as nx
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation.passes.canonicalize.pipeline import canonicalize, maximal_fusion
from dace.transformation.passes.canonicalize.redundant_ordering_edge_elimination import (
    RedundantOrderingEdgeElimination,
    drop_unguarding_edges,
)


def scope_ids(state: SDFGState) -> dict[int, int | None]:
    """Identity view of the state's scope dict, so the comparison is by object and not by value."""
    return {id(n): (None if s is None else id(s)) for n, s in state.scope_dict().items()}


def tasklet_named(state: SDFGState, label: str) -> nodes.Tasklet:
    """The tasklet of ``state`` carrying ``label``."""
    return next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == label)


def build_chain(name: str) -> tuple[dace.SDFG, SDFGState]:
    """``A -> t1 -> B -> t2 -> C`` in one state, all scalars."""
    sdfg = dace.SDFG(name)
    for arr in ("A", "B", "C"):
        sdfg.add_array(arr, [1], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    a, b, c = state.add_access("A"), state.add_access("B"), state.add_access("C")
    t1 = state.add_tasklet("t1", {"inp": None}, {"out": None}, "out = inp + 1.0")
    t2 = state.add_tasklet("t2", {"inp": None}, {"out": None}, "out = inp * 2.0")
    state.add_edge(a, None, t1, "inp", dace.Memlet("A[0]"))
    state.add_edge(t1, "out", b, None, dace.Memlet("B[0]"))
    state.add_edge(b, None, t2, "inp", dace.Memlet("B[0]"))
    state.add_edge(t2, "out", c, None, dace.Memlet("C[0]"))
    return sdfg, state


def build_two_chains(name: str, side_effects: bool = True) -> tuple[dace.SDFG, SDFGState]:
    """Two independent chains, ``A -> t1 -> B`` and ``C -> t2 -> D``, in one state. With ``side_effects`` the two
    tasklets do more than their memlets say, so an order between them is the only thing keeping it."""
    sdfg = dace.SDFG(name)
    for arr in ("A", "B", "C", "D"):
        sdfg.add_array(arr, [1], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    t1 = state.add_tasklet("t1", {"inp": None}, {"out": None}, "out = inp + 1.0")
    t2 = state.add_tasklet("t2", {"inp": None}, {"out": None}, "out = inp * 2.0")
    t1.side_effects = t2.side_effects = side_effects
    state.add_edge(state.add_access("A"), None, t1, "inp", dace.Memlet("A[0]"))
    state.add_edge(t1, "out", state.add_access("B"), None, dace.Memlet("B[0]"))
    state.add_edge(state.add_access("C"), None, t2, "inp", dace.Memlet("C[0]"))
    state.add_edge(t2, "out", state.add_access("D"), None, dace.Memlet("D[0]"))
    return sdfg, state


def build_map_state(name: str) -> tuple[dace.SDFG, SDFGState]:
    """A map whose body holds a no-input ``seed`` tasklet attached to the entry by ordering only."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:8"})
    seed = state.add_tasklet("seed", {}, {"out": None}, "out = 1.0")
    body = state.add_tasklet("body", {"inp": None, "off": None}, {"out": None}, "out = inp + off")
    tmp = state.add_access("tmp")
    state.add_memlet_path(state.add_access("A"), entry, body, dst_conn="inp", memlet=dace.Memlet("A[i]"))
    state.add_nedge(entry, seed, dace.Memlet())
    state.add_edge(seed, "out", tmp, None, dace.Memlet("tmp[0]"))
    state.add_edge(tmp, None, body, "off", dace.Memlet("tmp[0]"))
    state.add_memlet_path(body, exit_node, state.add_access("B"), src_conn="out", memlet=dace.Memlet("B[i]"))
    return sdfg, state


def test_redundant_ordering_edge_is_removed():
    sdfg, state = build_chain("roee_redundant")
    ordering = state.add_nedge(tasklet_named(state, "t1"), tasklet_named(state, "t2"), dace.Memlet())
    sdfg.validate()

    assert RedundantOrderingEdgeElimination().apply_pass(sdfg, {}) == 1
    assert all(e is not ordering for e in state.edges())
    assert state.number_of_edges() == 4
    sdfg.validate()


def test_only_path_ordering_edge_is_kept():
    sdfg, state = build_two_chains("roee_only_path")
    ordering = state.add_nedge(tasklet_named(state, "t1"), tasklet_named(state, "t2"), dace.Memlet())
    sdfg.validate()

    assert RedundantOrderingEdgeElimination().apply_pass(sdfg, {}) is None
    assert any(e is ordering for e in state.edges())
    sdfg.validate()


def test_ordering_edge_that_guards_nothing_is_removed():
    """Between tasklets that do only what their memlets say and share no data, an order guards nothing."""
    sdfg, state = build_two_chains("roee_unguarding", side_effects=False)
    ordering = state.add_nedge(tasklet_named(state, "t1"), tasklet_named(state, "t2"), dace.Memlet())

    # Canonicalization keeps it (loop distribution groups statements by it); the GPU offload drops it
    assert RedundantOrderingEdgeElimination().apply_pass(sdfg, {}) is None
    assert drop_unguarding_edges(state) == 1
    assert all(e is not ordering for e in state.edges())
    sdfg.validate()


def test_a_moved_ordering_edge_orders_the_writer_of_the_access_node():
    # Reproducer: remat_over_the_limit's ``t = x`` ran before ``a = s + t`` read the old ``t``
    sdfg = dace.SDFG("roee_writer")
    for name in ("a", "b", "t", "x"):
        sdfg.add_array(name, [1], dace.float64, transient=name in ("t", "x"))
    state = sdfg.add_state()
    read = state.add_tasklet("read", {"inp": None}, {"out": None}, "out = inp + 1.0")
    state.add_edge(state.add_access("t"), None, read, "inp", dace.Memlet("t[0]"))
    state.add_edge(read, "out", state.add_access("a"), None, dace.Memlet("a[0]"))
    produce = state.add_tasklet("produce", {"inp": None}, {"out": None}, "out = inp * 2.0")
    x = state.add_access("x")
    state.add_edge(state.add_access("b"), None, produce, "inp", dace.Memlet("b[0]"))
    state.add_edge(produce, "out", x, None, dace.Memlet("x[0]"))
    state.add_edge(x, None, state.add_access("t"), None, dace.Memlet("x[0]"))
    state.add_nedge(read, x, dace.Memlet())
    sdfg.validate()
    drop_unguarding_edges(state)
    assert nx.has_path(state.nx, read, x), "the copy into t is no longer ordered after the read of t"
    sdfg.validate()


def test_parallel_ordering_edges_keep_the_first_inserted():
    sdfg, state = build_two_chains("roee_parallel")
    t1, t2 = tasklet_named(state, "t1"), tasklet_named(state, "t2")
    first = state.add_nedge(t1, t2, dace.Memlet())
    second = state.add_nedge(t1, t2, dace.Memlet())

    assert RedundantOrderingEdgeElimination().apply_pass(sdfg, {}) == 1
    survivors = list(state.edges_between(t1, t2))
    assert len(survivors) == 1
    assert survivors[0] is first
    assert all(e is not second for e in state.edges())
    sdfg.validate()


def test_scope_edge_is_kept_and_scopes_are_unchanged():
    sdfg, state = build_map_state("roee_scope")
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    seed, body = tasklet_named(state, "seed"), tasklet_named(state, "body")
    scope_edge = list(state.edges_between(entry, seed))[0]
    implied = state.add_nedge(seed, body, dace.Memlet())  # already implied by seed -> tmp -> body
    sdfg.validate()
    before = scope_ids(state)

    assert RedundantOrderingEdgeElimination().apply_pass(sdfg, {}) == 1
    assert all(e is not implied for e in state.edges())
    assert any(e is scope_edge for e in state.edges())
    assert scope_ids(state) == before
    assert state.scope_dict()[seed] is entry
    sdfg.validate()


def test_ordering_edge_that_is_the_scopes_only_link_is_kept():
    sdfg, state = build_map_state("roee_scope_only_link")
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    seed = tasklet_named(state, "seed")
    sdfg.validate()
    before = scope_ids(state)

    assert RedundantOrderingEdgeElimination().apply_pass(sdfg, {}) is None
    assert len(list(state.edges_between(entry, seed))) == 1
    assert scope_ids(state) == before
    sdfg.validate()


def test_idempotence_leaves_the_sdfg_bit_identical():
    sdfg, state = build_chain("roee_idempotent")
    state.add_nedge(tasklet_named(state, "t1"), tasklet_named(state, "t2"), dace.Memlet())

    assert RedundantOrderingEdgeElimination().apply_pass(sdfg, {}) == 1
    after_first = sdfg.to_json()
    assert RedundantOrderingEdgeElimination().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == after_first


def test_non_applying_pass_leaves_the_sdfg_bit_identical():
    sdfg, state = build_two_chains("roee_no_apply")
    state.add_nedge(tasklet_named(state, "t1"), tasklet_named(state, "t2"), dace.Memlet())
    before = sdfg.to_json()

    assert RedundantOrderingEdgeElimination().apply_pass(sdfg, {}) is None
    assert sdfg.to_json() == before


def test_implied_data_edge_is_never_removed():
    sdfg, state = build_chain("roee_data_edge")
    a = next(n for n in state.nodes() if isinstance(n, nodes.AccessNode) and n.data == "A")
    t2 = tasklet_named(state, "t2")
    t2.add_in_connector("inp2")
    t2.code.as_string = "out = inp * 2.0 + inp2"
    # Ordering-wise implied by A -> t1 -> B -> t2, but it also moves data, so it must stay.
    state.add_edge(a, None, t2, "inp2", dace.Memlet("A[0]"))
    before = state.number_of_edges()
    sdfg.validate()

    assert RedundantOrderingEdgeElimination().apply_pass(sdfg, {}) is None
    assert state.number_of_edges() == before


def test_nested_sdfg_states_are_reduced():
    inner, inner_state = build_chain("roee_inner")
    inner.arrays["B"].transient = True
    ordering = inner_state.add_nedge(tasklet_named(inner_state, "t1"), tasklet_named(inner_state, "t2"), dace.Memlet())

    outer = dace.SDFG("roee_outer")
    outer.add_array("A", [1], dace.float64)
    outer.add_array("C", [1], dace.float64)
    outer_state = outer.add_state("main", is_start_block=True)
    nsdfg = outer_state.add_nested_sdfg(inner, {"A"}, {"C"}, {})
    outer_state.add_edge(outer_state.add_access("A"), None, nsdfg, "A", dace.Memlet("A[0]"))
    outer_state.add_edge(nsdfg, "C", outer_state.add_access("C"), None, dace.Memlet("C[0]"))
    outer.validate()

    assert RedundantOrderingEdgeElimination().apply_pass(outer, {}) == 1
    assert all(e is not ordering for e in inner_state.edges())
    outer.validate()


def test_end_to_end_numbers_are_unchanged():
    sdfg, state = build_chain("roee_e2e")
    state.add_nedge(tasklet_named(state, "t1"), tasklet_named(state, "t2"), dace.Memlet())
    assert RedundantOrderingEdgeElimination().apply_pass(sdfg, {}) == 1
    sdfg.validate()

    a = np.array([3.0], dtype=np.float64)
    b = np.zeros(1, dtype=np.float64)
    c = np.zeros(1, dtype=np.float64)
    sdfg(A=a, B=b, C=c)
    assert np.allclose(b, [4.0])
    assert np.allclose(c, [8.0])


def test_pipeline_kernel_is_still_correct():
    rng = np.random.default_rng(42)
    N = dace.symbol("N", dtype=dace.int64)

    @dace.program
    def roee_kernel(a: dace.float64[N], b: dace.float64[N], out: dace.float64[N]):
        for i in range(N):
            b[i] = a[i] * 2.0
        for i in range(N):
            out[i] = b[i] + a[i]

    sdfg = roee_kernel.to_sdfg(simplify=False)
    canonicalize(sdfg)
    sdfg.validate()

    a = rng.random(24)
    b = np.zeros(24)
    out = np.zeros(24)
    sdfg(a=a, b=b, out=out, N=24)
    assert np.allclose(b, a * 2.0)
    assert np.allclose(out, a * 3.0)


def test_removed_node_leaves_one_order_hub_that_dissolves_once_implied():
    """Removing a node between two producers and two consumers orders them through one hub; once direct edges imply
    every pair, the pass removes the hub."""
    sdfg = dace.SDFG("order_hub_dissolves")
    state = sdfg.add_state("main", is_start_block=True)
    a1, a2, c1, c2, mid = (state.add_tasklet(n, {}, {}, "", side_effects=True) for n in ("a1", "a2", "c1", "c2", "mid"))
    for src, dst in ((a1, mid), (a2, mid), (mid, c1), (mid, c2)):
        state.add_nedge(src, dst, dace.Memlet())
    state.remove_node(mid)
    hub = tasklet_named(state, "order_hub")
    assert {e.src for e in state.in_edges(hub)} == {a1, a2} and {e.dst for e in state.out_edges(hub)} == {c1, c2}
    RedundantOrderingEdgeElimination().apply_pass(sdfg, {})
    assert hub in state.nodes()
    for src in (a1, a2):
        for dst in (c1, c2):
            state.add_nedge(src, dst, dace.Memlet())
    RedundantOrderingEdgeElimination().apply_pass(sdfg, {})
    assert hub not in state.nodes() and state.number_of_edges() == 4


def build_ordered_nest(guarding: bool) -> tuple[dace.SDFG, SDFGState, nodes.NestedSDFG]:
    """A nest ``a -> b`` ordered before a tasklet ``x -> y`` and, if ``guarding``, before one ``x -> b``."""
    inner = dace.SDFG("inner")
    inner.add_array("a", [1], dace.float64)
    inner.add_array("b", [1], dace.float64)
    inner.add_state("body", is_start_block=True)
    sdfg = dace.SDFG("nest_order_guards_nothing")
    for name in "abxy":
        sdfg.add_array(name, [1], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    nest = state.add_nested_sdfg(inner, {"a"}, {"b"})
    state.add_edge(state.add_read("a"), None, nest, "a", dace.Memlet("a[0]"))
    state.add_edge(nest, "b", state.add_write("b"), None, dace.Memlet("b[0]"))
    for label, out in (("other", "y"), ("overwrite", "b"))[: 1 + guarding]:
        tasklet = state.add_tasklet(label, {"i"}, {"o"}, "o = i")
        state.add_edge(state.add_read("x"), None, tasklet, "i", dace.Memlet("x[0]"))
        state.add_edge(tasklet, "o", state.add_write(out), None, dace.Memlet(f"{out}[0]"))
        state.add_nedge(nest, tasklet, dace.Memlet())
    return sdfg, state, nest


def test_nested_sdfg_ordering_edges_that_guard_nothing_are_removed():
    """A nest whose ordering edges all guard nothing loses them; one that keeps a guarding edge keeps both."""
    sdfg, state, nest = build_ordered_nest(guarding=False)
    RedundantOrderingEdgeElimination().apply_pass(sdfg, {})
    assert not any(e.data.is_empty() for e in state.out_edges(nest))
    sdfg, state, nest = build_ordered_nest(guarding=True)
    RedundantOrderingEdgeElimination().apply_pass(sdfg, {})
    assert sorted(e.dst.label for e in state.out_edges(nest) if e.data.is_empty()) == ["other", "overwrite"]


def test_a_moved_ordering_edge_skips_a_library_node_already_ordered():
    # Reproducer (E1 GPU canon, banded_mmt): the moved edge reached the Transpose the copy map's output already
    # feeds, a second input the node's validation rejects
    from dace.libraries.linalg.nodes.transpose import Transpose

    sdfg = dace.SDFG("roee_transpose")
    sdfg.add_array("R", [2, 2], dace.float64)
    sdfg.add_array("T", [2, 2], dace.float64)
    sdfg.add_transient("X", [2, 2], dace.float64)
    state = sdfg.add_state()
    zeroed = state.add_access("X")
    state.add_mapped_tasklet(
        "zero",
        {"i": "0:2", "j": "0:2"},
        {},
        "o = 0.0",
        {"o": dace.Memlet("X[i, j]")},
        output_nodes={"X": zeroed},
        external_edges=True,
    )
    r = state.add_access("R")
    state.add_nedge(zeroed, r, dace.Memlet())
    copied = state.add_access("X")
    state.add_mapped_tasklet(
        "copy",
        {"i": "0:2", "j": "0:2"},
        {"v": dace.Memlet("R[i, j]")},
        "o = v",
        {"o": dace.Memlet("X[i, j]")},
        input_nodes={"R": r},
        output_nodes={"X": copied},
        external_edges=True,
    )
    transpose = Transpose("tr", dtype=dace.float64)
    state.add_node(transpose)
    state.add_edge(copied, None, transpose, "_inp", dace.Memlet("X[0:2, 0:2]"))
    state.add_edge(transpose, "_out", state.add_access("T"), None, dace.Memlet("T[0:2, 0:2]"))
    sdfg.validate()
    assert drop_unguarding_edges(state) == 1
    assert state.in_degree(transpose) == 1
    assert nx.has_path(state.nx, zeroed, copied), "the zero fill is no longer ordered before the copy"
    sdfg.validate()


def test_an_ordering_edge_before_an_access_node_that_accumulates_out_of_the_map_is_kept():
    # Reproducer (E1 GPU canon, azimint_hist): ``e[i] = i * st`` and ``e[i] += lo`` fused into one body, the add
    # through a private that the exit accumulates; dropped, the add ran first and the store overwrote it
    sdfg = dace.SDFG("roee_private_wcr")
    sdfg.add_array("E", [8], dace.float64)
    sdfg.add_array("S", [1], dace.float64)
    sdfg.add_array("L", [1], dace.float64)
    sdfg.add_transient("priv", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:8"})
    store = state.add_tasklet("store", {"s"}, {"o"}, "o = i * s")
    priv = state.add_access("priv")
    e = state.add_access("E")
    state.add_memlet_path(state.add_access("S"), entry, store, dst_conn="s", memlet=dace.Memlet("S[0]"))
    state.add_memlet_path(state.add_access("L"), entry, priv, memlet=dace.Memlet("L[0]"))
    state.add_memlet_path(store, exit_node, e, src_conn="o", memlet=dace.Memlet("E[i]"))
    state.add_memlet_path(priv, exit_node, e, memlet=dace.Memlet("E[i]", wcr="lambda a, b: a + b"))
    state.add_nedge(store, priv, dace.Memlet())
    sdfg.validate()
    drop_unguarding_edges(state)
    assert nx.has_path(state.nx, store, priv), "the accumulation is no longer ordered after the store"


# Reproducer: the Givens rotation of gmres, bdf_newton_krylov and jfnk_bratu on the GPU. ``R`` is written by ``add`` and by
# the copy out of ``t``. The read reached ``R`` through ``add``, so its order before ``t`` was dropped as redundant
def test_a_read_stays_before_a_copy_into_a_node_that_another_writer_shares():
    """``old = R[0]; R[1] = -old; R[0] = t``, both stores into one access node of ``R``."""
    sdfg = dace.SDFG("shared_write_node")
    sdfg.add_array("R", [2], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    for name in ("old", "t"):
        sdfg.add_transient(name, [1], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    old, t, written = state.add_access("old"), state.add_access("t"), state.add_access("R")
    add = state.add_tasklet("add", {"inp"}, {"out"}, "out = -inp")
    double = state.add_tasklet("double", {"inp"}, {"out"}, "out = 2.0 * inp")
    state.add_edge(state.add_access("R"), None, old, None, dace.Memlet("R[0]"))
    state.add_edge(old, None, add, "inp", dace.Memlet("old[0]"))
    state.add_edge(add, "out", written, None, dace.Memlet("R[1]"))
    state.add_edge(state.add_access("s"), None, double, "inp", dace.Memlet("s[0]"))
    state.add_edge(double, "out", t, None, dace.Memlet("t[0]"))
    state.add_edge(t, None, written, None, dace.Memlet("t[0] -> R[0]"))
    state.add_edge(old, None, t, None, dace.Memlet())
    sdfg.validate()

    drop_unguarding_edges(state)

    assert nx.has_path(state.nx, old, t), "the copy into R[0] is no longer ordered after the read of R[0]"
    sdfg.validate()


def test_maps_behind_a_state_order_fuse_and_keep_the_order_of_the_write_that_may_meet():
    """The second state reads ``X`` in two Maps and rewrites ``B`` in one. Fusing the states orders their shared source
    behind the first write of ``B``, which alone kept all the Maps apart on the CPU."""
    sdfg = dace.SDFG("order_the_conflicting_writer")
    for name in ("X", "B", "C"):
        sdfg.add_array(name, (8,), dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet(
        "double",
        {"i": "0:8"},
        {"a": dace.Memlet("X[i]")},
        "b = a * 2.0",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    second = sdfg.add_state_after(first, "second")
    source = second.add_read("X")
    for target, code in (("B", "o = a + 1.0"), ("C", "o = a * 3.0")):
        second.add_mapped_tasklet(
            f"write_{target}",
            {"j": "0:8"},
            {"a": dace.Memlet("X[j]")},
            code,
            {"o": dace.Memlet(f"{target}[j]")},
            input_nodes={"X": source},
            external_edges=True,
        )

    maximal_fusion("cpu").apply_pass(sdfg, {})
    sdfg.validate()

    assert sum(isinstance(n, nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive()) == 1
    x = np.arange(8.0)
    b, c = np.zeros(8), np.zeros(8)
    sdfg(X=x, B=b, C=c)
    np.testing.assert_array_equal(b, x + 1.0)
    np.testing.assert_array_equal(c, x * 3.0)


N = dace.symbol("N", dace.int64)


@dace.program
def read_before_it_is_overwritten(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):
    for i in range(1, N):
        B[i] = A[i - 1]
        A[i - 1] = C[i] * 2


# Reproducer (never remove): in a map, the copy of ``A[i]`` into a scalar comes from the map entry, and the check of the
# edge that orders it before the store of ``A[i]`` did not see that it reads ``A``. The edge went, and ``B`` got the new
# values (found in the review of 1.2.1)
def test_a_copy_from_the_map_entry_stays_ordered_before_the_store_of_its_source():
    sdfg = dace.SDFG("copy_from_the_map_entry")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state("main", is_start_block=True)
    entry, exit_ = state.add_map("m", {"i": "0:N"})
    copy, store = state.add_access("s"), state.add_tasklet("store", {}, {"out": None}, "out = i")
    state.add_memlet_path(state.add_read("A"), entry, copy, memlet=dace.Memlet("A[i] -> [0]"))
    state.add_memlet_path(copy, exit_, state.add_write("B"), memlet=dace.Memlet("[0] -> B[i]"))
    state.add_nedge(copy, store, dace.Memlet())
    state.add_nedge(entry, store, dace.Memlet())
    state.add_memlet_path(store, exit_, state.add_write("A"), src_conn="out", memlet=dace.Memlet("A[i]"))
    sdfg.validate()
    drop_unguarding_edges(state)
    assert nx.has_path(state.nx, copy, store)


def test_a_value_read_before_its_overwrite_in_a_loop_is_the_old_one():
    sdfg = read_before_it_is_overwritten.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    rng = np.random.default_rng(0)
    a, b, c = rng.random(9), rng.random(9), rng.random(9)
    got = [a.copy(), b.copy()]
    sdfg(A=got[0], B=got[1], C=c, N=9)
    assert np.array_equal(got[1][1:], a[:-1])
    assert np.array_equal(got[0][:-1], 2 * c[1:])


if __name__ == "__main__":
    test_a_copy_from_the_map_entry_stays_ordered_before_the_store_of_its_source()
    test_a_value_read_before_its_overwrite_in_a_loop_is_the_old_one()
    test_redundant_ordering_edge_is_removed()
    test_only_path_ordering_edge_is_kept()
    test_ordering_edge_that_guards_nothing_is_removed()
    test_a_moved_ordering_edge_orders_the_writer_of_the_access_node()
    test_parallel_ordering_edges_keep_the_first_inserted()
    test_scope_edge_is_kept_and_scopes_are_unchanged()
    test_ordering_edge_that_is_the_scopes_only_link_is_kept()
    test_idempotence_leaves_the_sdfg_bit_identical()
    test_non_applying_pass_leaves_the_sdfg_bit_identical()
    test_implied_data_edge_is_never_removed()
    test_nested_sdfg_states_are_reduced()
    test_end_to_end_numbers_are_unchanged()
    test_pipeline_kernel_is_still_correct()
    test_removed_node_leaves_one_order_hub_that_dissolves_once_implied()
    test_nested_sdfg_ordering_edges_that_guard_nothing_are_removed()
    test_a_moved_ordering_edge_skips_a_library_node_already_ordered()
    test_an_ordering_edge_before_an_access_node_that_accumulates_out_of_the_map_is_kept()
    test_maps_behind_a_state_order_fuse_and_keep_the_order_of_the_write_that_may_meet()
