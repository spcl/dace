# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for :class:`InlineMultistateSDFG`.

Covers shapes that ``MapToForLoop`` and the
canonicalize pipeline rely on:

* a pre/post tasklet pair that share an array name with the NSDFG but
  use SEPARATE outer ``AccessNode`` objects (the data-name ordering case
  that drives ``isolate_nested_sdfg``);
* non-identity ``symbol_mapping`` entries that must be lowered to
  interstate-edge assignments on the predecessor edge (and the matching
  new outer symbol declarations);
* connectors whose inner array name differs from the outer array name
  must be renamed before the inline so the inlined dataflow references
  the outer name;
* map-scoped NSDFGs must be refused (inherits from
  ``isolate_nested_sdfg``).
"""

import copy

import numpy as np

import dace
from dace import Memlet, dtypes
from dace.sdfg import SDFG, nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.multistate_inline import InlineMultistateSDFG, outer_names

N = dace.symbol("N")


def _find_nsdfg(sdfg: SDFG):
    for state in sdfg.states():
        for nd in state.nodes():
            if isinstance(nd, nodes.NestedSDFG):
                return state, nd
    return None, None


def _apply_inline(sdfg: SDFG):
    state, nsdfg_node = _find_nsdfg(sdfg)
    assert nsdfg_node is not None
    xf = InlineMultistateSDFG()
    xf.nested_sdfg = nsdfg_node
    xf.expr_index = 0
    assert xf.can_be_applied(state, 0, sdfg, permissive=False)
    xf.apply(state, sdfg)
    sdfg.validate()


def _build_pre_nsdfg_post() -> SDFG:
    """Outer state holds ``pre_map(inp -> mid1)``, an NSDFG reading
    ``mid1`` and writing ``mid2``, then ``post_map(mid2 -> out)``. The
    outer state uses SEPARATE ``AccessNode`` objects for each side of
    the chain (the harder shape ``isolate_nested_sdfg`` must classify
    by data-name ordering).
    """
    outer = SDFG("pre_inner_post")
    outer.add_array("inp", [N], dtypes.float64)
    outer.add_array("out", [N], dtypes.float64)
    outer.add_array("mid1", [N], dtypes.float64, transient=True)
    outer.add_array("mid2", [N], dtypes.float64, transient=True)
    s = outer.add_state("main", is_start_block=True)

    inp_r = s.add_read("inp")
    mid1_w = s.add_write("mid1")
    me, mx = s.add_map("pre_map", dict(i="0:N"))
    pre_t = s.add_tasklet("pre", {"x"}, {"y"}, "y = x * 2.0")
    s.add_memlet_path(inp_r, me, pre_t, dst_conn="x", memlet=Memlet("inp[i]"))
    s.add_memlet_path(pre_t, mx, mid1_w, src_conn="y", memlet=Memlet("mid1[i]"))

    inner = SDFG("inner")
    inner.add_array("mid1", [N], dtypes.float64)
    inner.add_array("mid2", [N], dtypes.float64)
    ist = inner.add_state("inner_main", is_start_block=True)
    me2, mx2 = ist.add_map("inner_map", dict(j="0:N"))
    t = ist.add_tasklet("inner_t", {"x"}, {"y"}, "y = x + 1.0")
    ist.add_memlet_path(ist.add_read("mid1"), me2, t, dst_conn="x", memlet=Memlet("mid1[j]"))
    ist.add_memlet_path(t, mx2, ist.add_write("mid2"), src_conn="y", memlet=Memlet("mid2[j]"))
    inner.validate()

    nsdfg_node = s.add_nested_sdfg(inner, {"mid1"}, {"mid2"}, symbol_mapping={"N": "N"})
    s.add_edge(s.add_read("mid1"), None, nsdfg_node, "mid1", Memlet("mid1[0:N]"))
    s.add_edge(nsdfg_node, "mid2", s.add_write("mid2"), None, Memlet("mid2[0:N]"))

    mid2_r = s.add_read("mid2")
    out_w = s.add_write("out")
    me3, mx3 = s.add_map("post_map", dict(k="0:N"))
    post_t = s.add_tasklet("post", {"x"}, {"y"}, "y = x * x")
    s.add_memlet_path(mid2_r, me3, post_t, dst_conn="x", memlet=Memlet("mid2[k]"))
    s.add_memlet_path(post_t, mx3, out_w, src_conn="y", memlet=Memlet("out[k]"))
    outer.validate()
    return outer


def test_inline_preserves_pre_and_post_numerics():
    sdfg = _build_pre_nsdfg_post()
    n = 16
    rng = np.random.default_rng(0xCAFE)
    inp_a = rng.standard_normal(n).astype(np.float64)
    expected = ((inp_a * 2.0) + 1.0) ** 2

    out_baseline = np.zeros(n, dtype=np.float64)
    copy.deepcopy(sdfg)(inp=inp_a.copy(), out=out_baseline, N=n)
    assert np.allclose(out_baseline, expected, atol=1e-12)

    _apply_inline(sdfg)
    out_inlined = np.zeros(n, dtype=np.float64)
    sdfg(inp=inp_a.copy(), out=out_inlined, N=n)
    assert np.allclose(out_inlined, expected, atol=1e-12)
    assert sum(1 for _ in (n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))) == 0


def _build_non_identity_symbol_mapping_sdfg() -> SDFG:
    """Outer SDFG passes ``M = N // 2`` into the NSDFG's symbol ``M``."""
    outer = SDFG("non_identity_mapping")
    outer.add_array("a", [N], dtypes.float64)
    outer.add_array("b", [N], dtypes.float64)
    s = outer.add_state("main", is_start_block=True)

    inner = SDFG("inner")
    M = dace.symbol("M", dtype=dtypes.int64)
    inner.add_symbol("M", dtypes.int64)
    inner.add_array("a", [N], dtypes.float64)
    inner.add_array("b", [N], dtypes.float64)
    ist = inner.add_state("inner_main", is_start_block=True)
    me, mx = ist.add_map("m", dict(j="0:N"))
    t = ist.add_tasklet("t", {"x"}, {"y"}, "y = x + M")
    ist.add_memlet_path(ist.add_read("a"), me, t, dst_conn="x", memlet=Memlet("a[j]"))
    ist.add_memlet_path(t, mx, ist.add_write("b"), src_conn="y", memlet=Memlet("b[j]"))
    inner.validate()

    nsdfg_node = s.add_nested_sdfg(inner, {"a"}, {"b"}, symbol_mapping={"N": "N", "M": "N // 2"})
    s.add_edge(s.add_read("a"), None, nsdfg_node, "a", Memlet("a[0:N]"))
    s.add_edge(nsdfg_node, "b", s.add_write("b"), None, Memlet("b[0:N]"))
    outer.validate()
    return outer


def test_inline_lowers_non_identity_symbol_mapping_to_iedge_assignment():
    sdfg = _build_non_identity_symbol_mapping_sdfg()
    _apply_inline(sdfg)

    # The assignment binds M, which the outer SDFG declares with the nested SDFG's type.
    assert sdfg.symbols["M"] == dtypes.int64
    # Some interstate edge must carry an assignment for ``M`` equal to ``N // 2`` (the inline lowers it)
    want = dace.symbolic.pystr_to_symbolic("N // 2")
    found = any(
        "M" in e.data.assignments
        and dace.symbolic.equal(dace.symbolic.pystr_to_symbolic(e.data.assignments["M"]), want) is True
        for e in sdfg.all_interstate_edges()
    )
    assert found, "non-identity symbol_mapping entry must surface as iedge assignment"


def _build_renamed_inner_connector_sdfg() -> SDFG:
    """NSDFG has its input array named ``buf`` internally, but the
    outer edge wires array ``data_outer`` to that connector. The inline
    must rename the inner connector to the outer array name."""
    outer = SDFG("renamed_conn")
    outer.add_array("data_outer", [N], dtypes.float64)
    outer.add_array("out_outer", [N], dtypes.float64)
    s = outer.add_state("main", is_start_block=True)

    inner = SDFG("inner")
    inner.add_array("buf", [N], dtypes.float64)
    inner.add_array("result", [N], dtypes.float64)
    ist = inner.add_state("inner_main", is_start_block=True)
    me, mx = ist.add_map("m", dict(j="0:N"))
    t = ist.add_tasklet("t", {"x"}, {"y"}, "y = x * 3.0")
    ist.add_memlet_path(ist.add_read("buf"), me, t, dst_conn="x", memlet=Memlet("buf[j]"))
    ist.add_memlet_path(t, mx, ist.add_write("result"), src_conn="y", memlet=Memlet("result[j]"))
    inner.validate()

    nsdfg_node = s.add_nested_sdfg(inner, {"buf"}, {"result"}, symbol_mapping={"N": "N"})
    s.add_edge(s.add_read("data_outer"), None, nsdfg_node, "buf", Memlet("data_outer[0:N]"))
    s.add_edge(nsdfg_node, "result", s.add_write("out_outer"), None, Memlet("out_outer[0:N]"))
    outer.validate()
    return outer


def test_inline_renames_inner_connector_to_outer_array_name():
    sdfg = _build_renamed_inner_connector_sdfg()
    n = 12
    rng = np.random.default_rng(0xC0DE)
    a = rng.standard_normal(n).astype(np.float64)
    expected = a * 3.0

    out_baseline = np.zeros(n, dtype=np.float64)
    copy.deepcopy(sdfg)(data_outer=a.copy(), out_outer=out_baseline, N=n)
    assert np.allclose(out_baseline, expected, atol=1e-12)

    _apply_inline(sdfg)
    # After inline no AccessNode in the SDFG should reference the inner
    # connector names anymore.
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.AccessNode):
            assert node.data != "buf", "inner connector buf must have been renamed to data_outer"
            assert node.data != "result", "inner connector result must have been renamed to out_outer"

    out_inlined = np.zeros(n, dtype=np.float64)
    sdfg(data_outer=a.copy(), out_outer=out_inlined, N=n)
    assert np.allclose(out_inlined, expected, atol=1e-12)


def _build_clashing_connector_names_sdfg() -> SDFG:
    """Inner state holds a Reduce whose ``_in``/``_out`` connectors and a tasklet
    whose ``res`` connector all collide with outer array names.
    """
    outer = SDFG("clashing_connectors")
    outer.add_array("_in", [N], dtypes.float64)
    outer.add_array("_out", [1], dtypes.float64)
    outer.add_array("res", [1], dtypes.float64)
    s = outer.add_state("main", is_start_block=True)

    inner = SDFG("inner_clash")
    inner.add_array("src", [N], dtypes.float64)
    inner.add_array("dst", [1], dtypes.float64)
    inner.add_array("acc", [1], dtypes.float64, transient=True)
    ist = inner.add_state("inner_main", is_start_block=True)
    red = ist.add_reduce("lambda a, b: a + b", None, 0.0)
    red.add_in_connector("_in")
    red.add_out_connector("_out")
    ist.add_edge(ist.add_read("src"), None, red, "_in", Memlet("src[0:N]"))
    acc_w = ist.add_write("acc")
    ist.add_edge(red, "_out", acc_w, None, Memlet("acc[0]"))
    scale = ist.add_tasklet("scale", {"res"}, {"y"}, "y = res * 2.0")
    ist.add_edge(ist.add_read("acc"), None, scale, "res", Memlet("acc[0]"))
    ist.add_edge(scale, "y", ist.add_write("dst"), None, Memlet("dst[0]"))
    inner.validate()

    nsdfg_node = s.add_nested_sdfg(inner, {"src"}, {"dst"}, symbol_mapping={"N": "N"})
    s.add_edge(s.add_read("_in"), None, nsdfg_node, "src", Memlet("_in[0:N]"))
    s.add_edge(nsdfg_node, "dst", s.add_write("res"), None, Memlet("res[0]"))
    outer.validate()
    return outer


# Reproducer: fix: do not rename library-node connectors when inlining a multistate SDFG, explanation: _... (c2cf4233d0)
def test_inline_keeps_library_node_connectors_but_renames_tasklet_ones():
    """Library-node connector names are an interface (schema parameters, BLAS
    operands); the inline pass must not disambiguate them, while tasklet
    connectors that shadow an outer array still have to be renamed.
    """
    sdfg = _build_clashing_connector_names_sdfg()
    n = 10
    rng = np.random.default_rng(0xBEEF)
    a = rng.standard_normal(n).astype(np.float64)
    expected = np.array([a.sum() * 2.0])

    # No pre-inline baseline run here: codegen inlines through InlineSDFG, which does not
    # disambiguate connectors, so the un-inlined graph does not compile with this clash.
    _apply_inline(sdfg)

    reduce_nodes = [(nd, parent) for nd, parent in sdfg.all_nodes_recursive() if isinstance(nd, nodes.LibraryNode)]
    assert len(reduce_nodes) == 1
    red, red_state = reduce_nodes[0]
    assert set(red.in_connectors) == {"_in"}, "library-node connectors must survive the inline unrenamed"
    assert set(red.out_connectors) == {"_out"}
    assert [e.dst_conn for e in red_state.in_edges(red)] == ["_in"]
    assert [e.src_conn for e in red_state.out_edges(red)] == ["_out"]

    tasklets = [nd for nd, _ in sdfg.all_nodes_recursive() if isinstance(nd, nodes.Tasklet)]
    scale = next(t for t in tasklets if t.label == "scale")
    assert "res" not in scale.in_connectors, "tasklet connector shadowing outer array res must be renamed"
    new_conn = next(iter(scale.in_connectors))
    assert new_conn in scale.code.as_string

    out = np.zeros(1, dtype=np.float64)
    sdfg(_in=a.copy(), _out=np.zeros(1, dtype=np.float64), res=out, N=n)
    assert np.allclose(out, expected, atol=1e-12)


def test_inline_renames_a_clashing_connector_of_a_cpp_tasklet():
    """A C++ tasklet connector shadowing an outer array is renamed in its code too."""
    outer = SDFG("clashing_cpp_connector")
    outer.add_array("inp", [1], dtypes.float64)
    outer.add_array("res", [1], dtypes.float64)
    s = outer.add_state("main", is_start_block=True)
    inner = SDFG("inner_cpp_clash")
    inner.add_array("src", [1], dtypes.float64)
    inner.add_array("dst", [1], dtypes.float64)
    ist = inner.add_state("inner_main", is_start_block=True)
    scale = ist.add_tasklet("scale", {"res": None}, {"y": None}, "y = res * 2.0;", language=dtypes.Language.CPP)
    ist.add_edge(ist.add_read("src"), None, scale, "res", Memlet("src[0]"))
    ist.add_edge(scale, "y", ist.add_write("dst"), None, Memlet("dst[0]"))
    nsdfg_node = s.add_nested_sdfg(inner, {"src": None}, {"dst": None})
    s.add_edge(s.add_read("inp"), None, nsdfg_node, "src", Memlet("inp[0]"))
    s.add_edge(nsdfg_node, "dst", s.add_write("res"), None, Memlet("res[0]"))
    outer.validate()

    _apply_inline(outer)
    assert "res" not in scale.in_connectors
    assert f"{next(iter(scale.in_connectors))} * 2.0" in scale.code.as_string
    out = np.zeros(1)
    outer(inp=np.array([1.5]), res=out)
    assert out[0] == 3.0


def test_inline_refuses_inside_map_scope():
    """An NSDFG nested inside a Map scope must not be inlined."""

    @dace.program
    def kernel(a: dace.float64[N, N], b: dace.float64[N, N]):
        for i in dace.map[0:N]:
            for j in range(N):
                b[i, j] = a[i, j] + 1.0

    sdfg = kernel.to_sdfg(simplify=True)
    # Find any NSDFG inside a Map scope and assert can_be_applied is False.
    refused = 0
    for state in sdfg.states():
        for nd in state.nodes():
            if isinstance(nd, nodes.NestedSDFG) and state.scope_dict()[nd] is not None:
                xf = InlineMultistateSDFG()
                xf.nested_sdfg = nd
                xf.expr_index = 0
                assert not xf.can_be_applied(state, 0, sdfg, permissive=False)
                refused += 1
    # If the frontend does not surface any Map-scoped NSDFG here, the test
    # is vacuous - skip rather than silently pass.
    assert refused != 0, "frontend did not produce a Map-scoped NSDFG for this kernel"


def outer_names_by_walks(sdfg: SDFG):
    """The three walks ``outer_names`` replaced, as ``InlineMultistateSDFG.apply`` made them."""
    symbols = {str(k) for k in sdfg.symbols}
    for edge in sdfg.all_interstate_edges():
        symbols |= edge.data.new_symbols(sdfg, dict(sdfg.symbols)).keys()
    assignments = set()
    for edge in sdfg.all_interstate_edges():
        assignments |= edge.data.assignments.keys()
    assignments |= {
        b.loop_variable for b in sdfg.all_control_flow_blocks() if isinstance(b, LoopRegion) and b.loop_variable
    }
    labels = {b.label for b in sdfg.all_control_flow_blocks(recursive=True)}
    return symbols, assignments, labels


def sdfg_with_names_everywhere() -> SDFG:
    inner = SDFG("inner")
    inner.add_symbol("m", dace.int64)
    first = inner.add_state("inner_first", is_start_block=True)
    inner_loop = LoopRegion("inner_loop", "q < m", "q", "q = 0", "q = q + 1")
    inner_loop.add_state("inner_body", is_start_block=True)
    inner.add_node(inner_loop)
    inner.add_edge(first, inner_loop, dace.InterstateEdge(assignments={"inner_only": "1"}))

    sdfg = SDFG("outer")
    sdfg.add_symbol("n", dace.int64)
    entry = sdfg.add_state("entry", is_start_block=True)
    loop = LoopRegion("outer_loop", "i < n", "i", "i = 0", "i = i + 1")
    body = loop.add_state("outer_body", is_start_block=True)
    body.add_nested_sdfg(inner, {}, {}, symbol_mapping={"m": "n"})
    sdfg.add_node(loop)
    after = sdfg.add_state("after")
    sdfg.add_edge(entry, loop, dace.InterstateEdge(assignments={"k": "n + 1", "j": "j + 1"}))
    sdfg.add_edge(loop, after, dace.InterstateEdge(assignments={"t": "k * 2"}))
    return sdfg


def test_outer_names_are_what_the_three_walks_collected():
    """``outer_names`` decides which inlined symbols and blocks get renamed; one name more or less
    than before and the inlined graph comes out differently named."""
    sdfg = sdfg_with_names_everywhere()
    symbols, assignments, labels = outer_names(sdfg)
    assert (set(symbols), assignments, labels) == outer_names_by_walks(sdfg)
    assert "inner_only" not in assignments and "q" not in assignments
    assert {"inner_first", "inner_loop", "inner_body"} <= labels
    assert "j" not in symbols and "k" in symbols


def test_outer_names_of_a_nested_sdfg_stop_at_its_subtree():
    """The names are read off the kept CFG list; a nested SDFG's slice of it ends where its subtree does."""
    sdfg = sdfg_with_names_everywhere()
    late = LoopRegion("late_loop", "p < n", "p", "p = 0", "p = p + 1")
    late.add_state("late_body", is_start_block=True)
    sdfg.add_node(late)
    sdfg.add_edge(next(b for b in sdfg.nodes() if b.label == "after"), late, dace.InterstateEdge())
    inner = next(n.sdfg for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    assert sdfg.cfg_list[-1] is late
    symbols, assignments, labels = outer_names(inner)
    assert (set(symbols), assignments, labels) == outer_names_by_walks(inner)
    assert labels == {"inner_first", "inner_loop", "inner_body"}
    assert assignments == {"inner_only", "q"}


def test_outer_names_of_a_nested_sdfg_skip_a_sibling():
    """The names come off the CFG list, which holds the whole tree: a nested SDFG's names must still be its
    own subtree's, not its parent's or a sibling's, or an inline into it renames what it need not."""
    sdfg = sdfg_with_names_everywhere()
    sibling = SDFG("sibling")
    sibling.add_state("sibling_only", is_start_block=True)
    sdfg.nodes()[-1].add_nested_sdfg(sibling, {}, {})
    inner = next(sd for sd in sdfg.all_sdfgs_recursive() if sd.name == "inner")
    symbols, assignments, labels = outer_names(inner)
    assert (set(symbols), assignments, labels) == outer_names_by_walks(inner)
    assert labels == {"inner_first", "inner_loop", "inner_body"}, labels


def test_outer_names_stay_exact_across_lowered_maps():
    """Lowering maps adds and inlines nested SDFGs one after another; the CFG list the names are read from
    has to follow every one of those edits."""

    @dace.program
    def two_maps(a: dace.float64[N], b: dace.float64[N]):
        for i in dace.map[0:N]:
            a[i] = a[i] + 1.0
        for j in dace.map[0:N]:
            b[j] = a[j] * 2.0

    from dace.transformation.dataflow import MapToForLoop

    sdfg = two_maps.to_sdfg(simplify=True)
    lowered = 0
    while sdfg.apply_transformations(MapToForLoop, validate=False):
        lowered += 1
        for sd in sdfg.all_sdfgs_recursive():
            symbols, assignments, labels = outer_names(sd)
            assert (set(symbols), assignments, labels) == outer_names_by_walks(sd), sd.label
    assert lowered == 2, lowered


def test_inline_keeps_a_constant_mapped_symbol_the_nested_loop_reassigns():
    """A nested loop counter mapped to a constant (``i: 1``, as constant propagation leaves it) seeds the loop;
    substituting ``1`` for ``i`` throughout the body would also rewrite ``i = i + 1`` and never end the loop."""
    N = dace.symbol("N")
    sdfg = dace.SDFG("inline_constant_seeded_counter")
    sdfg.add_array("A", (N,), dace.int32)
    state = sdfg.add_state()
    inner = dace.SDFG("counter_loop")
    inner.add_array("B", (N,), dace.int32)
    guard = inner.add_state("guard", is_start_block=True)
    body = inner.add_state("body")
    done = inner.add_state("done")
    inner.add_edge(guard, body, dace.InterstateEdge(condition="i <= N"))
    inner.add_edge(body, guard, dace.InterstateEdge(assignments={"i": "i + 1"}))
    inner.add_edge(guard, done, dace.InterstateEdge(condition="i > N"))
    tasklet = body.add_tasklet("write", {}, {"__out"}, "__out = i - 1")
    body.add_edge(tasklet, "__out", body.add_write("B"), None, Memlet("B[i - 1]"))
    node = state.add_nested_sdfg(inner, {}, {"B"}, {"N": "N", "i": 1})
    state.add_edge(node, "B", state.add_write("A"), None, Memlet.from_array("A", sdfg.arrays["A"]))

    _apply_inline(sdfg)
    assigned = {k: v for e in sdfg.all_interstate_edges() for k, v in e.data.assignments.items()}
    assert assigned.get("i") in ("i + 1", "1"), assigned
    A = np.zeros(10, dtype=np.int32)
    sdfg(A=A, N=10)
    assert np.array_equal(A, np.arange(10, dtype=np.int32))


def _while_loop(label: str, counter: str, bound: str) -> LoopRegion:
    """``while counter < bound: counter = counter + 1`` -- a LoopRegion with no loop variable."""
    loop = LoopRegion(label, f"{counter} < {bound}")
    first = loop.add_state(f"{label}_body", is_start_block=True)
    last = loop.add_state(f"{label}_latch")
    loop.add_edge(first, last, dace.InterstateEdge(assignments={counter: f"{counter} + 1"}))
    return loop


def test_inline_nested_while_loop_into_sdfg_with_a_while_loop():
    """A while loop is a ``LoopRegion`` whose ``loop_variable`` is ``""``, not ``None``. Counting that empty name
    as an assigned symbol on both sides made it a collision to rename, and the rename of ``""`` failed to parse
    (the ``spgemm_hash`` kernel: a probing ``while`` in the kernel and in an inlined helper)."""
    sdfg = SDFG("while_outer")
    sdfg.add_array("A", [1], dtypes.int64)
    entry = sdfg.add_state("entry", is_start_block=True)
    outer_loop = _while_loop("outer_while", "p", "3")
    sdfg.add_node(outer_loop)
    sdfg.add_edge(entry, outer_loop, dace.InterstateEdge(assignments={"p": "0"}))
    call = sdfg.add_state("call")
    sdfg.add_edge(outer_loop, call, dace.InterstateEdge())

    inner = SDFG("while_inner")
    inner.add_array("B", [1], dtypes.int64)
    inner_entry = inner.add_state("inner_entry", is_start_block=True)
    inner_loop = _while_loop("inner_while", "q", "5")
    inner.add_node(inner_loop)
    inner.add_edge(inner_entry, inner_loop, dace.InterstateEdge(assignments={"q": "0"}))
    store = inner.add_state("store")
    inner.add_edge(inner_loop, store, dace.InterstateEdge())
    tasklet = store.add_tasklet("store", {}, {"__out"}, "__out = q")
    store.add_edge(tasklet, "__out", store.add_write("B"), None, Memlet("B[0]"))

    node = call.add_nested_sdfg(inner, {}, {"B"})
    call.add_edge(node, "B", call.add_write("A"), None, Memlet("A[0]"))
    sdfg.validate()
    assert "" in {b.loop_variable for b in sdfg.all_control_flow_blocks() if isinstance(b, LoopRegion)}

    _apply_inline(sdfg)
    assert not any(isinstance(n, nodes.NestedSDFG) for n, _ in sdfg.all_nodes_recursive())
    assert "" not in outer_names(sdfg)[1]
    A = np.zeros(1, dtype=np.int64)
    sdfg(A=A)
    assert A[0] == 5


def test_a_mapped_symbol_a_parent_scope_binds_is_renamed():
    """Inner ``k`` becomes a parent symbol, which a sibling map over ``k`` forbids."""
    sdfg = dace.SDFG("scope_named_like_a_mapped_symbol")
    sdfg.add_array("y", [8], dace.float64)
    sdfg.add_array("w", [1], dace.float64)
    sdfg.add_symbol("M", dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet("m", {"k": "0:8"}, {}, "o = k", {"o": dace.Memlet("y[k]")}, external_edges=True)
    second = sdfg.add_state_after(first, "second")
    inner = dace.SDFG("scope_named_like_a_mapped_symbol_inner")
    inner.add_array("z", [1], dace.float64)
    inner.add_symbol("k", dace.int64)
    store = inner.add_state("store", is_start_block=True)
    tasklet = store.add_tasklet("store", {}, {"o": None}, "o = k")
    store.add_edge(tasklet, "o", store.add_write("z"), None, dace.Memlet("z[0]"))
    bump = inner.add_state_after(store, "bump")
    tasklet = bump.add_tasklet("bump", {"q": None}, {"o": None}, "o = q + 1")
    bump.add_edge(bump.add_read("z"), None, tasklet, "q", dace.Memlet("z[0]"))
    bump.add_edge(tasklet, "o", bump.add_write("z"), None, dace.Memlet("z[0]"))
    nest = second.add_nested_sdfg(inner, {}, {"z": None}, symbol_mapping={"k": "M"})
    second.add_edge(nest, "z", second.add_write("w"), None, dace.Memlet("w[0]"))

    InlineMultistateSDFG.apply_to(sdfg, nested_sdfg=nest)

    w = np.zeros(1)
    sdfg(y=np.zeros(8), w=w, M=3)
    assert w[0] == 4.0


def test_a_renamed_mapped_symbol_avoids_other_parent_scope_bound_names():
    """Reproducer (swin_transformer_v2): when colliding inner ``k`` is renamed, it must also skip ``k_0`` if another
    parent map/loop scope binds ``k_0``."""
    sdfg = dace.SDFG("scope_named_like_renamed_mapped_symbol")
    sdfg.add_array("y", [4, 2], dace.float64)
    sdfg.add_array("w", [1], dace.float64)
    sdfg.add_symbol("M", dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    first.add_mapped_tasklet(
        "m",
        {"k": "0:4", "k_0": "0:2"},
        {},
        "o = k + k_0",
        {"o": dace.Memlet("y[k, k_0]")},
        external_edges=True,
    )
    second = sdfg.add_state_after(first, "second")
    inner = dace.SDFG("scope_named_like_renamed_mapped_symbol_inner")
    inner.add_array("z", [1], dace.float64)
    inner.add_symbol("k", dace.int64)
    store = inner.add_state("store", is_start_block=True)
    tasklet = store.add_tasklet("store", {}, {"o": None}, "o = k")
    store.add_edge(tasklet, "o", store.add_write("z"), None, dace.Memlet("z[0]"))
    bump = inner.add_state_after(store, "bump")
    tasklet = bump.add_tasklet("bump", {"q": None}, {"o": None}, "o = q + 1")
    bump.add_edge(bump.add_read("z"), None, tasklet, "q", dace.Memlet("z[0]"))
    bump.add_edge(tasklet, "o", bump.add_write("z"), None, dace.Memlet("z[0]"))
    nest = second.add_nested_sdfg(inner, {}, {"z": None}, symbol_mapping={"k": "M"})
    second.add_edge(nest, "z", second.add_write("w"), None, dace.Memlet("w[0]"))

    InlineMultistateSDFG.apply_to(sdfg, nested_sdfg=nest)
    sdfg.validate()
    assert "k_0" not in sdfg.symbols

    w = np.zeros(1)
    sdfg(y=np.zeros((4, 2)), w=w, M=3)
    assert w[0] == 4.0


def test_a_persistent_transient_sized_by_a_mapped_symbol_is_sized_from_outside():
    """A persistent array is allocated ahead of the edge binding the inner symbol, so its shape names the outer one."""
    sdfg = dace.SDFG("persistent_sized_by_mapped_symbol")
    sdfg.add_array("y", [8], dace.float64)
    sdfg.add_symbol("M", dace.int64)
    state = sdfg.add_state("outer", is_start_block=True)
    inner = dace.SDFG("persistent_sized_by_mapped_symbol_inner")
    inner.add_array("z", [8], dace.float64)
    inner.add_symbol("k", dace.int64)
    inner.add_transient("t", ["k"], dace.float64, lifetime=dace.AllocationLifetime.Persistent)
    fill = inner.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet("f", {"j": "0:k"}, {}, "o = j + 1", {"o": dace.Memlet("t[j]")}, external_edges=True)
    copy_out = inner.add_state_after(fill, "copy_out")
    copy_out.add_mapped_tasklet(
        "g", {"j": "0:k"}, {"q": dace.Memlet("t[j]")}, "o = q", {"o": dace.Memlet("z[j]")}, external_edges=True
    )
    nest = state.add_nested_sdfg(inner, {}, {"z": None}, symbol_mapping={"k": "M"})
    state.add_edge(nest, "z", state.add_write("y"), None, dace.Memlet("y[0:8]"))

    InlineMultistateSDFG.apply_to(sdfg, nested_sdfg=nest)

    y = np.zeros(8)
    sdfg(y=y, M=4)
    assert np.array_equal(y, [1, 2, 3, 4, 0, 0, 0, 0])


if __name__ == "__main__":
    test_inline_preserves_pre_and_post_numerics()
    test_inline_lowers_non_identity_symbol_mapping_to_iedge_assignment()
    test_inline_renames_inner_connector_to_outer_array_name()
    test_inline_keeps_library_node_connectors_but_renames_tasklet_ones()
    test_inline_renames_a_clashing_connector_of_a_cpp_tasklet()
    test_inline_refuses_inside_map_scope()
    test_outer_names_are_what_the_three_walks_collected()
    test_outer_names_of_a_nested_sdfg_stop_at_its_subtree()
    test_outer_names_of_a_nested_sdfg_skip_a_sibling()
    test_outer_names_stay_exact_across_lowered_maps()
    test_inline_keeps_a_constant_mapped_symbol_the_nested_loop_reassigns()
    test_inline_nested_while_loop_into_sdfg_with_a_while_loop()
    test_a_mapped_symbol_a_parent_scope_binds_is_renamed()
    test_a_persistent_transient_sized_by_a_mapped_symbol_is_sized_from_outside()
    print("all ok")
