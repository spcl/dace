# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""InlineSDFG inlines a nested SDFG whose connector access nodes carry empty-memlet ordering edges, as an earlier
inline leaves them, and keeps every such order on an empty tasklet."""

import numpy as np

import dace
from dace import graphlib as nx
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.transformation.interstate.sdfg_nesting import InlineSDFG

N = 8


def ordered_inputs(name: str, copy_input: bool) -> dace.SDFG:
    """``map i: r = 0; r = r + 2 s; c = f + 1`` where empty memlets order the reads of ``s`` and ``f`` after the
    first write of ``r`` (``r -> s``, ``r -> f -> f``). With ``copy_input`` ``f`` is instead copied into ``s``, which
    is then written and so an output as well."""
    sdfg = dace.SDFG(name)
    for data in "SFRC":
        sdfg.add_array(data, [N], dace.float64)
    inner = dace.SDFG(f"{name}_inner")
    inner.add_symbol("i", dace.int64)
    for data in "sfrc":
        inner.add_array(data, [N], dace.float64)
    nstate = inner.add_state()
    init = nstate.add_tasklet("init", {}, {"y"}, "y = 0")
    acc = nstate.add_tasklet("acc", {"x", "z"}, {"y"}, "y = x + 2 * z")
    inc = nstate.add_tasklet("inc", {"x"}, {"y"}, "y = x + 1")
    r1, r2, s = nstate.add_access("r"), nstate.add_write("r"), nstate.add_access("s")
    f1, f2 = nstate.add_access("f"), nstate.add_access("f")
    nstate.add_edge(init, "y", r1, None, dace.Memlet("r[i]"))
    nstate.add_nedge(r1, s, dace.Memlet())
    if copy_input:
        nstate.add_edge(f1, None, s, None, dace.Memlet(data="f", subset="i", other_subset="i"))
    else:
        nstate.add_nedge(r1, f1, dace.Memlet())
    nstate.add_nedge(f1, f2, dace.Memlet())
    nstate.add_edge(r1, None, acc, "x", dace.Memlet("r[i]"))
    nstate.add_edge(s, None, acc, "z", dace.Memlet("s[i]"))
    nstate.add_edge(acc, "y", r2, None, dace.Memlet("r[i]"))
    nstate.add_edge(f2, None, inc, "x", dace.Memlet("f[i]"))
    nstate.add_edge(inc, "y", nstate.add_write("c"), None, dace.Memlet("c[i]"))

    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": f"0:{N}"})
    outputs = "rcs" if copy_input else "rc"
    node = state.add_nested_sdfg(inner, {"s": None, "f": None}, dict.fromkeys(outputs), symbol_mapping={"i": "i"})
    for conn in "sf":
        state.add_memlet_path(
            state.add_read(conn.upper()), entry, node, dst_conn=conn, memlet=dace.Memlet(f"{conn.upper()}[i]")
        )
    for conn in outputs:
        state.add_memlet_path(
            node, exit_, state.add_write(conn.upper()), src_conn=conn, memlet=dace.Memlet(f"{conn.upper()}[i]")
        )
    if not copy_input:  # the validator rejects a write to an input connector: the shape the inliner must refuse
        sdfg.validate()
    return sdfg


def reaches(state: dace.SDFGState, src: nodes.Node, dst: nodes.Node) -> bool:
    stack, seen = [src], {src}
    while stack:
        for edge in state.out_edges(stack.pop()):
            if edge.dst is dst:
                return True
            if edge.dst not in seen:
                seen.add(edge.dst)
                stack.append(edge.dst)
    return False


# Reproducer: InlineSDFG: ordering edges on connector access nodes no longer block inlining; an empty ta... (816be4c6b5)
def test_inline_keeps_ordering_edges_of_boundary_nodes_on_a_tasklet():
    sdfg = ordered_inputs("inline_ordering_edges", copy_input=False)
    node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    InlineSDFG.apply_to(sdfg, nested_sdfg=node)
    sdfg.validate()
    assert not any(isinstance(n, nodes.NestedSDFG) for n, _ in sdfg.all_nodes_recursive())
    state = sdfg.start_block
    tasklets = {n.label: n for n in state.nodes() if isinstance(n, nodes.Tasklet)}
    assert reaches(state, tasklets["init"], tasklets["acc"])
    assert reaches(state, tasklets["init"], tasklets["inc"]), "the ordering of f after r was lost"
    s, f = np.random.rand(N), np.random.rand(N)
    r, c = np.zeros(N), np.zeros(N)
    sdfg(S=s, F=f, R=r, C=c)
    assert np.allclose(r, 2 * s) and np.allclose(c, f + 1)


# Reproducer: InlineSDFG: ordering edges on connector access nodes no longer block inlining; an empty ta... (816be4c6b5)
def test_inline_refuses_an_input_copied_into_another_behind_ordering_edges():
    sdfg = ordered_inputs("inline_ordering_edges_copy", copy_input=True)
    node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    assert not InlineSDFG.can_be_applied_to(sdfg, nested_sdfg=node)


def ordered_reduce(name: str, init_reads_s: bool) -> tuple[dace.SDFG, nodes.NestedSDFG]:
    """``r = 0`` ordered (empty memlet ``r -> s``) before ``c = sum(s)``, a Reduce reading ``s``. With
    ``init_reads_s`` the init reads ``t``, bound to the same outer access node of ``S`` as ``s``."""
    sdfg = dace.SDFG(name)
    inner = dace.SDFG(f"{name}_inner")
    for graph in (sdfg, inner):
        for data, shape in (("s", [N]), ("r", [1]), ("c", [1])):
            graph.add_array(data if graph is inner else data.upper(), shape, dace.float64)
    nstate = inner.add_state()
    r, s, red = nstate.add_write("r"), nstate.add_read("s"), nstate.add_reduce("lambda a, b: a + b", None, 0)
    init = nstate.add_tasklet("init", {"x"} if init_reads_s else {}, {"y"}, "y = 0 * x" if init_reads_s else "y = 0")
    if init_reads_s:
        inner.add_array("t", [N], dace.float64)
        nstate.add_edge(nstate.add_read("t"), None, init, "x", dace.Memlet("t[0]"))
    nstate.add_edge(init, "y", r, None, dace.Memlet("r[0]"))
    nstate.add_nedge(r, s, dace.Memlet())
    nstate.add_edge(s, None, red, "_in", dace.Memlet(f"s[0:{N}]"))
    nstate.add_edge(red, "_out", nstate.add_write("c"), None, dace.Memlet("c[0]"))
    state = sdfg.add_state()
    node = state.add_nested_sdfg(inner, {"s": None, **({"t": None} if init_reads_s else {})}, {"r": None, "c": None})
    outer_s = state.add_read("S")
    for conn in ("s", "t") if init_reads_s else ("s",):
        state.add_edge(outer_s, None, node, conn, dace.Memlet(f"S[0:{N}]"))
    for conn in "rc":
        state.add_edge(node, conn, state.add_write(conn.upper()), None, dace.Memlet(f"{conn.upper()}[0]"))
    sdfg.validate()
    return sdfg, node


def test_inline_orders_a_library_node_through_the_access_node_feeding_it():
    """The empty tasklet standing in for ``s`` cannot take an edge to the Reduce, which has exactly one input: it
    orders the outer access node of ``S`` that feeds the Reduce instead."""
    sdfg, node = ordered_reduce("inline_ordering_edges_reduce", init_reads_s=False)
    InlineSDFG.apply_to(sdfg, nested_sdfg=node)
    sdfg.validate()
    assert not any(isinstance(n, nodes.NestedSDFG) for n, _ in sdfg.all_nodes_recursive())
    state = sdfg.start_block
    red = next(n for n in state.nodes() if isinstance(n, nodes.LibraryNode))
    init = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "init")
    assert state.in_degree(red) == 1 and state.out_degree(red) == 1
    assert reaches(state, init, red), "the ordering of the sum after r = 0 was lost"
    s, r, c = np.random.rand(N), np.ones(1), np.zeros(1)
    sdfg(S=s, R=r, C=c)
    assert r[0] == 0 and np.isclose(c[0], s.sum())


def test_inline_refuses_an_ordered_library_input_whose_outer_node_feeds_another_connector():
    """The fallback: the only access node feeding the Reduce, the outer ``S``, also feeds ``t``, which the init reads;
    ordering ``S`` after the init would close a cycle, so the body stays nested."""
    sdfg, node = ordered_reduce("inline_ordering_edges_reduce_cycle", init_reads_s=True)
    assert not InlineSDFG.can_be_applied_to(sdfg, nested_sdfg=node)


def test_inline_orders_a_library_input_another_read_of_its_data_runs_before_through_a_fresh_node():
    """The init reads ``s`` through a second access node, so ``s -> init -> r -> s``: inlined, both reads are the one
    outer node of ``S``, which already runs before the order tasklet (sdpa's scores after NestForge's default moves).
    The Reduce reads a fresh access node of ``S`` after both instead, so the state stays acyclic."""
    sdfg, node = ordered_reduce("inline_ordering_edges_reduce_twin", init_reads_s=False)
    nstate = node.sdfg.start_block
    init = next(n for n in nstate.nodes() if isinstance(n, nodes.Tasklet) and n.label == "init")
    init.add_in_connector("x")
    init.code = CodeBlock("y = 0 * x")
    nstate.add_edge(nstate.add_read("s"), None, init, "x", dace.Memlet("s[0]"))
    sdfg.validate()

    InlineSDFG.apply_to(sdfg, nested_sdfg=node)

    sdfg.validate()
    state = sdfg.start_block
    red = next(n for n in state.nodes() if isinstance(n, nodes.LibraryNode))
    (feed,) = [e.src for e in state.in_edges(red)]
    assert nx.is_directed_acyclic_graph(state.nx)
    assert isinstance(feed, nodes.AccessNode) and feed.data == "S" and state.in_degree(feed) == 2
    assert reaches(state, init, red), "the ordering of the sum after r = 0 was lost"
    s, r, c = np.random.rand(N), np.ones(1), np.zeros(1)
    sdfg(S=s, R=r, C=c)
    assert r[0] == 0 and np.isclose(c[0], s.sum())


def ordered_nest(name: str, copy_body: bool = False) -> tuple[dace.SDFG, nodes.NestedSDFG]:
    """``B = A + 1``, a nest writing ``A = 2``, then ``C = A``. The nest has no input: only empty memlets order it
    after the write of ``B`` (whose map reads the old ``A``) and before the access node ``C`` reads ``A`` from. With
    ``copy_body`` the nest instead copies an input ``e`` straight into ``a``."""
    sdfg = dace.SDFG(name)
    for data in "ABCE":
        sdfg.add_array(data, [N], dace.float64)
    inner = dace.SDFG(f"{name}_inner")
    inner.add_array("a", [N], dace.float64)
    nstate = inner.add_state()
    if copy_body:
        inner.add_array("e", [N], dace.float64)
        nstate.add_nedge(nstate.add_read("e"), nstate.add_write("a"), dace.Memlet(f"e[0:{N}] -> [0:{N}]"))
    else:
        nstate.add_mapped_tasklet("two", {"j": f"0:{N}"}, {}, "y = 2", {"y": dace.Memlet("a[j]")}, external_edges=True)
    state = sdfg.add_state()
    b = state.add_write("B")
    state.add_mapped_tasklet(
        "inc",
        {"i": f"0:{N}"},
        {"x": dace.Memlet("A[i]")},
        "y = x + 1",
        {"y": dace.Memlet("B[i]")},
        input_nodes={"A": state.add_read("A")},
        output_nodes={"B": b},
        external_edges=True,
    )
    node = state.add_nested_sdfg(inner, {"e"} if copy_body else {}, {"a"})
    if copy_body:
        state.add_edge(state.add_read("E"), None, node, "e", dace.Memlet(f"E[0:{N}]"))
    state.add_edge(node, "a", state.add_write("A"), None, dace.Memlet(f"A[0:{N}]"))
    a = state.add_read("A")
    state.add_nedge(b, node, dace.Memlet())
    state.add_nedge(node, a, dace.Memlet())
    state.add_mapped_tasklet(
        "copy",
        {"i": f"0:{N}"},
        {"x": dace.Memlet("A[i]")},
        "y = x",
        {"y": dace.Memlet("C[i]")},
        input_nodes={"A": a},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, node


def test_inline_moves_the_ordering_edges_of_the_nested_node_onto_its_body():
    """MapToForLoop keeps a map's ordering edges on the nest it makes; a nest left ordered so is still inlined, with
    what ran before it ahead of its body and what ran after it behind."""
    sdfg, node = ordered_nest("inline_ordered_nest")
    InlineSDFG.apply_to(sdfg, nested_sdfg=node)
    sdfg.validate()
    assert not any(isinstance(n, nodes.NestedSDFG) for n, _ in sdfg.all_nodes_recursive())
    state = sdfg.start_block
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.label.startswith("two"))
    b = next(n for n in state.data_nodes() if n.data == "B")
    a = next(
        n
        for n in state.data_nodes()
        if n.data == "A" and any(e.dst.label.startswith("copy") for e in state.out_edges(n))
    )
    assert reaches(state, b, entry), "the body must still run after the old A is read"
    assert reaches(state, state.exit_node(entry), a), "the body must still run before the new A is read"
    a_in = np.random.rand(N)
    b_out, c_out = np.zeros(N), np.zeros(N)
    sdfg(A=a_in.copy(), B=b_out, C=c_out, E=np.zeros(N))
    assert np.allclose(b_out, a_in + 1) and np.allclose(c_out, 2)


def test_inline_refuses_an_ordered_nest_copying_a_source_into_a_sink():
    """Inlined, the copy would be an edge between two outer access nodes, with no body node left to order."""
    sdfg, node = ordered_nest("inline_ordered_nest_copy", copy_body=True)
    assert not InlineSDFG.can_be_applied_to(sdfg, nested_sdfg=node)


def test_inline_refuses_an_ordered_library_input_read_through_a_map_entry():
    """In a map the Reduce reads ``S`` straight from the map entry: an access node of ``S`` placed there to take the
    ordering edge would write ``S``, an input only of the enclosing nest, so the body stays nested. Every iteration
    writes the same ``R = 0`` and ``C = sum(S)``."""
    inner = ordered_reduce("inline_ordering_edges_reduce_in_map", init_reads_s=False)[1].sdfg
    mid = dace.SDFG("inline_ordering_edges_reduce_in_map_mid")
    outer = dace.SDFG("inline_ordering_edges_reduce_in_map_outer")
    for graph in (mid, outer):
        for data, shape in (("S", [N]), ("R", [1]), ("C", [1])):
            graph.add_array(data, shape, dace.float64)
    state = mid.add_state()
    node = state.add_nested_sdfg(inner, {"s": None}, {"r": None, "c": None})
    entry, exit_ = state.add_map("in_map", dict(i=f"0:{N}"))
    state.add_memlet_path(state.add_read("S"), entry, node, dst_conn="s", memlet=dace.Memlet(f"S[0:{N}]"))
    for conn in "rc":
        state.add_memlet_path(
            node, exit_, state.add_write(conn.upper()), src_conn=conn, memlet=dace.Memlet(f"{conn.upper()}[0]")
        )
    ostate = outer.add_state()
    mid_node = ostate.add_nested_sdfg(mid, {"S": None}, {"R": None, "C": None})
    ostate.add_edge(ostate.add_read("S"), None, mid_node, "S", dace.Memlet(f"S[0:{N}]"))
    for data in "RC":
        ostate.add_edge(mid_node, data, ostate.add_write(data), None, dace.Memlet(f"{data}[0]"))
    outer.validate()
    assert not InlineSDFG.can_be_applied_to(mid, nested_sdfg=node)


# Reproducer: InlineSDFG orders two code nodes of one scope, and the SDFG saves back the same
def test_inline_orders_two_code_nodes_of_one_scope_with_an_empty_edge():
    """An ordering tasklet standing in for a boundary node ends next to another tasklet of the Map: the order between
    them is an empty edge, and the SDFG saves back to the same file."""
    sdfg = ordered_inputs("inline_ordering_tokens", copy_input=False)
    node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    InlineSDFG.apply_to(sdfg, nested_sdfg=node)
    sdfg.validate()
    state = sdfg.start_block
    acc = next(n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "acc")
    assert any(edge.data.is_empty() for edge in state.in_edges(acc))
    assert dace.SDFG.from_json(sdfg.to_json()).to_json() == sdfg.to_json()


def shifted_history(name: str, width: int, distance: int = 1) -> tuple[dace.SDFG, nodes.NestedSDFG]:
    """``h[row] = h[row - distance]`` for the last three of ``distance + 3`` rows, last row first and ``width`` columns
    at a time, in a nested SDFG. Each copy has access nodes of its own and an empty memlet orders it after the one
    before; the copies are added in the opposite order."""
    sdfg, inner = dace.SDFG(name), dace.SDFG(f"{name}_inner")
    count = distance + 3
    sdfg.add_array("H", [count, N], dace.float64)
    inner.add_array("h", [count, N], dace.float64)
    nstate = inner.add_state()
    rows = range(distance, count)
    ends = {row: (nstate.add_read("h"), nstate.add_write("h")) for row in rows}
    for row in rows:
        copied = dace.Memlet(data="h", subset=f"{row - distance}, 0:{width}", other_subset=f"{row}, 0:{width}")
        nstate.add_edge(ends[row][0], None, ends[row][1], None, copied)
    for row in rows[1:]:
        nstate.add_nedge(ends[row][1], ends[row - 1][0], dace.Memlet())
    state = sdfg.add_state()
    node = state.add_nested_sdfg(inner, {"h"}, {"h"})
    whole = f"H[0:{count}, 0:{N}]"
    state.add_edge(state.add_read("H"), None, node, "h", dace.Memlet(whole))
    state.add_edge(node, "h", state.add_write("H"), None, dace.Memlet(whole))
    sdfg.validate()
    return sdfg, node


def test_inline_keeps_the_order_of_copies_between_connector_nodes():
    """Reproducer (bdf_newton_krylov on the GPU): the copies became edges side by side between the two outer nodes,
    and the empty tasklets with their order touched none of them."""
    sdfg, node = shifted_history("inline_ordered_copies", width=1)
    InlineSDFG.apply_to(sdfg, nested_sdfg=node)
    sdfg.validate()
    state = sdfg.start_block
    assert not any(isinstance(n, nodes.NestedSDFG) for n in state.nodes())
    into = {
        int(e.data.subset[0][0]): e.src
        for e in state.edges()
        if isinstance(e.dst, nodes.AccessNode) and not e.data.is_empty()
    }
    assert reaches(state, into[3], into[2]) and reaches(state, into[2], into[1])
    h = np.random.default_rng(0).random((4, N))
    expected = h.copy()
    expected[1:, 0] = h[:-1, 0]
    sdfg(H=h)
    np.testing.assert_array_equal(h, expected)


def test_the_tasklet_of_an_ordered_copy_keeps_the_marks_of_its_memlet():
    """A copy that may not run stays one: without ``dynamic`` its target reads as written in every run."""
    sdfg, node = shifted_history("inline_ordered_dynamic_copies", width=1)
    for edge in node.sdfg.start_block.edges():
        if not edge.data.is_empty():
            edge.data.dynamic = True
            edge.data.wcr = "lambda a, b: a + b"
            edge.data.wcr_nonatomic = True
    InlineSDFG.apply_to(sdfg, nested_sdfg=node)
    written = [e.data for e in sdfg.start_block.edges() if isinstance(e.src, nodes.Tasklet) and not e.data.is_empty()]
    assert len(written) == 3
    assert all(memlet.dynamic and memlet.wcr_nonatomic and memlet.wcr is not None for memlet in written), written


def test_inline_refuses_ordered_copies_of_more_than_one_element():
    """No tasklet can carry such a copy, so its order stays inside the nested SDFG."""
    sdfg, node = shifted_history("inline_ordered_wide_copies", width=N)
    assert not InlineSDFG.can_be_applied_to(sdfg, nested_sdfg=node)


def test_inline_takes_wide_copies_of_different_elements():
    """The rows read and the rows written are apart: the ordering edges between the copies order nothing."""
    sdfg, node = shifted_history("inline_unordered_wide_copies", width=N, distance=3)
    InlineSDFG.apply_to(sdfg, nested_sdfg=node)
    sdfg.validate()
    assert not any(isinstance(n, nodes.NestedSDFG) for n in sdfg.start_block.nodes())
    h = np.random.default_rng(0).random((6, N))
    expected = np.concatenate([h[:3], h[:3]])
    sdfg(H=h)
    np.testing.assert_array_equal(h, expected)


if __name__ == "__main__":
    test_inline_keeps_ordering_edges_of_boundary_nodes_on_a_tasklet()
    test_inline_refuses_an_input_copied_into_another_behind_ordering_edges()
    test_inline_orders_a_library_node_through_the_access_node_feeding_it()
    test_inline_refuses_an_ordered_library_input_whose_outer_node_feeds_another_connector()
    test_inline_orders_a_library_input_another_read_of_its_data_runs_before_through_a_fresh_node()
    test_inline_moves_the_ordering_edges_of_the_nested_node_onto_its_body()
    test_inline_refuses_an_ordered_nest_copying_a_source_into_a_sink()
    test_inline_refuses_an_ordered_library_input_read_through_a_map_entry()
    test_inline_orders_two_code_nodes_of_one_scope_with_an_empty_edge()
    test_inline_keeps_the_order_of_copies_between_connector_nodes()
    test_the_tasklet_of_an_ordered_copy_keeps_the_marks_of_its_memlet()
    test_inline_refuses_ordered_copies_of_more_than_one_element()
    test_inline_takes_wide_copies_of_different_elements()
