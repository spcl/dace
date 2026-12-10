# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
import warnings

import networkx as nx
import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import sdfg_to_tree
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, StateSubgraphView
from dace.transformation.dataflow.prune_connectors import PruneConnectors
from dace.transformation.helpers import nest_sdfg_control_flow, nest_sdfg_subgraph, nest_state_subgraph
from dace.transformation.interstate.multistate_inline import InlineMultistateSDFG
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.scalar_fission import ScalarFission


@dace.program
def nest_subgraph(A: dace.float64[1], B: dace.float64[1]):
    for i in dace.map[0:1]:
        with dace.tasklet:
            a << A[i]
            b >> B[i]
            b = a


def test_nest_oneelementmap():
    A, B = np.random.rand(1), np.random.rand(1)
    sdfg: dace.SDFG = nest_subgraph.to_sdfg()
    state: dace.SDFGState
    # Nest outer region
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            subgraph = state.scope_subgraph(node)
            nest_state_subgraph(sdfg, state, subgraph)
    # Nest inner scope
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            subgraph = state.scope_subgraph(node, include_entry=False, include_exit=False)
            nest_state_subgraph(state.parent, state, subgraph)

    sdfg(A=A, B=B)
    assert np.allclose(A, B)


def test_internal_outarray():
    sdfg = dace.SDFG("internal_outarr")
    sdfg.add_array("A", [20], dace.float64)
    state = sdfg.add_state()

    me, mx = state.add_map("_", dict(i="0:1"))
    t = state.add_tasklet("doit", {}, {"a"}, "a = 0")
    w = state.add_write("A")
    state.add_nedge(me, t, dace.Memlet())
    state.add_edge(t, "a", w, None, dace.Memlet("A[1]"))
    state.add_nedge(w, mx, dace.Memlet())

    subgraph = StateSubgraphView(state, [t, w])
    nest_state_subgraph(sdfg, state, subgraph)

    a = np.random.rand(20)
    sdfg(A=a)
    assert a[1] == 0


def test_nest_keeps_ordering_memlets_empty():
    """An empty (happens-before) memlet hanging off the same scope connector as a boundary memlet
    must stay empty after nesting, rather than being stamped with the boundary array."""
    sdfg = dace.SDFG("ordering_memlet_nesting")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_scalar("tmp", dace.float64, transient=True)
    state = sdfg.add_state()

    a = state.add_read("A")
    b = state.add_write("B")
    me, mx = state.add_map("m", dict(i="0:20"))
    me.add_in_connector("IN_A")
    me.add_out_connector("OUT_A")
    mx.add_in_connector("IN_B")
    mx.add_out_connector("OUT_B")
    compute = state.add_tasklet("compute", {"_in"}, {"_out"}, "_out = _in + 1")
    side = state.add_tasklet("side", {}, {"_out"}, "_out = 0")
    scal = state.add_access("tmp")

    state.add_edge(a, None, me, "IN_A", dace.Memlet("A[0:20]"))
    state.add_edge(me, "OUT_A", compute, "_in", dace.Memlet("A[i]"))
    # Ordering edge: empty memlet, but on the same scope connector as the boundary memlet above
    state.add_edge(me, "OUT_A", side, None, dace.Memlet())
    state.add_edge(side, "_out", scal, None, dace.Memlet("tmp"))
    state.add_edge(scal, None, compute, None, dace.Memlet())
    state.add_edge(compute, "_out", mx, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(mx, "OUT_B", b, None, dace.Memlet("B[0:20]"))
    sdfg.validate()

    nsdfg_node = nest_state_subgraph(sdfg, state, state.scope_subgraph(me))
    sdfg.validate()

    nstate = next(iter(nsdfg_node.sdfg.states()))
    inner_me = next(n for n in nstate.nodes() if isinstance(n, dace.nodes.MapEntry))
    inner_side = next(n for n in nstate.nodes() if isinstance(n, dace.nodes.Tasklet) and n.label == "side")

    ordering = [e for e in nstate.out_edges(inner_me) if e.dst is inner_side]
    assert len(ordering) == 1
    ordering = ordering[0]
    assert ordering.data.is_empty()
    assert ordering.data.data is None
    assert ordering.data.subset is None
    assert ordering.dst_conn is None

    # The sibling data memlet on the very same connector must still carry the boundary array
    inner_compute = next(n for n in nstate.nodes() if isinstance(n, dace.nodes.Tasklet) and n.label == "compute")
    data_edge = next(e for e in nstate.out_edges(inner_me) if e.dst is inner_compute and e.dst_conn == "_in")
    assert not data_edge.data.is_empty()
    assert data_edge.data.data == "A"

    # No empty memlet anywhere in the nested state gained a data name
    assert all(e.data.subset is not None for e in nstate.edges() if e.data.data is not None)

    A = np.random.rand(20)
    B = np.random.rand(20)
    sdfg(A=A, B=B)
    assert np.allclose(B, A + 1)


def test_nesting_a_body_with_an_ordering_token_moves_its_descriptor():
    """Detaching the body releases the parent's token descriptor; final transient cleanup must not release it twice."""
    sdfg = dace.SDFG("ordering_token_nesting")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_scalar("tmp", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:1"})
    first = state.add_tasklet("first", {"a"}, {"b"}, "b = a")
    second = state.add_tasklet("second", {"x"}, {"y"}, "y = x + 1")
    tmp = state.add_access("tmp")
    state.add_memlet_path(state.add_read("A"), entry, first, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(first, "b", tmp, None, dace.Memlet("tmp[0]"))
    state.add_edge(tmp, None, second, "x", dace.Memlet("tmp[0]"))
    state.add_memlet_path(second, exit_node, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))
    token = state.add_dependency(first, second)
    sdfg.validate()

    nested = nest_state_subgraph(sdfg, state, SubgraphView(state, [first, second, token]))

    inner = nested.sdfg.start_state
    assert token in inner.nodes()
    assert inner.in_edges(token)[0].src is first
    assert inner.out_edges(token)[0].dst is second
    assert token.data in nested.sdfg.arrays
    assert token.data not in sdfg.arrays
    assert "tmp" in nested.sdfg.arrays and "tmp" not in sdfg.arrays
    sdfg.validate()


def test_nested_symbol_dtypes():
    M = dace.symbol("M", dace.int64)
    sdfg = dace.SDFG("nested_symbol_dtypes")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("A", [M], dace.float64)
    sdfg.add_array("B", [M], dace.float64)
    state = sdfg.add_state()

    me, mx = state.add_map("m", dict(j="0:M"))
    t = state.add_tasklet("doit", {"a"}, {"b"}, "b = a + j")
    r = state.add_read("A")
    w = state.add_write("B")
    state.add_memlet_path(r, me, t, dst_conn="a", memlet=dace.Memlet("A[j]"))
    state.add_memlet_path(t, mx, w, src_conn="b", memlet=dace.Memlet("B[j]"))

    nsdfg = nest_state_subgraph(sdfg, state, StateSubgraphView(state, [t]))
    # Scope symbols must keep their parent-defined types (j is an int64 map parameter)
    assert nsdfg.sdfg.symbols["M"] == dace.int64
    assert nsdfg.sdfg.symbols["j"] == dace.int64

    a = np.random.rand(10)
    b = np.zeros(10)
    sdfg(A=a, B=b, M=10)
    assert np.allclose(b, a + np.arange(10))


def test_symbolic_return():

    @dace.program
    def symbolic_return():
        a = 6
        for i in range(10):
            a = 5
        a -= 1
        return i, a

    sdfg = symbolic_return.to_sdfg()

    stree = sdfg_to_tree.as_schedule_tree(sdfg)
    for_scope = None
    for i, child in enumerate(stree.children):
        if isinstance(child, tn.LoopScope):
            for_scope = child
            break
    assert for_scope

    assert i < len(stree.children) - 1
    exit_scope = stree.children[i + 1]
    assert isinstance(exit_scope, (tn.AssignNode, tn.TaskletNode))

    states = for_scope.loop.nodes()

    nest_sdfg_subgraph(sdfg, SubgraphView(for_scope.loop, states))

    result = sdfg()
    val = result[1][0]
    _, ref = symbolic_return.f()
    assert val == ref


def test_nest_cf_simple_for_loop():

    @dace.program
    def simple_for_loop():
        A = np.ndarray((10,), dtype=np.int32)
        for i in range(10):
            A[i] = i
        return A

    sdfg = simple_for_loop.to_sdfg()
    nest_sdfg_control_flow(sdfg)

    assert np.array_equal(sdfg(), np.arange(10, dtype=np.int32))


def test_nest_cf_simple_while_loop():

    def force_callback(f):
        return f

    @force_callback
    def update(x):
        return x + 1

    @dace.program
    def simple_while_loop():
        i = 0
        A = np.ndarray((10,), dtype=np.int32)
        while i < 10:
            A[i] = i
            i = update(A[i])
        return A

    with pytest.warns(match="Automatically creating callback"):
        sdfg = simple_while_loop.to_sdfg()
    nest_sdfg_control_flow(sdfg)

    assert np.array_equal(sdfg(update=update), np.arange(10, dtype=np.int32))


def test_nest_cf_simple_if():

    @dace.program
    def simple_if(i: dace.int64):
        if i < 5:
            return 0
        else:
            return 1

    sdfg = simple_if.to_sdfg()
    nest_sdfg_control_flow(sdfg)

    assert sdfg(2)[0] == 0
    assert sdfg(5)[0] == 1


def test_nest_cf_simple_if_elif():

    @dace.program
    def simple_if_elif(i: dace.int64):
        if i < 2:
            return 0
        elif i < 4:
            return 1
        elif i < 6:
            return 2
        elif i < 8:
            return 3
        else:
            return 4

    sdfg = simple_if_elif.to_sdfg()
    nest_sdfg_control_flow(sdfg)

    assert sdfg(0)[0] == 0
    assert sdfg(2)[0] == 1
    assert sdfg(4)[0] == 2
    assert sdfg(7)[0] == 3
    assert sdfg(15)[0] == 4


def test_nest_cf_simple_if_chain():

    @dace.program
    def simple_if_chain(i: dace.int64):
        if i < 2:
            return 0
        if i < 4:
            return 1
        if i < 6:
            return 2
        if i < 8:
            return 3
        return 4

    sdfg = simple_if_chain.to_sdfg()
    nest_sdfg_control_flow(sdfg)

    assert sdfg(0)[0] == 0
    assert sdfg(2)[0] == 1
    assert sdfg(4)[0] == 2
    assert sdfg(7)[0] == 3
    assert sdfg(15)[0] == 4


def test_region_local_transient_is_not_exported_as_a_connector():
    """A transient only the outlined REGION touches moves INTO the nest, it does not cross it.

    The locality test compares ``sdfg.states()`` -- which yields the states nested inside a
    control-flow region -- against the subgraph at BLOCK level, where that whole region is one
    node. For a region subgraph the two never matched, so every region-local transient came back
    out as an in AND out connector: a value handed across a boundary it never crosses, and one that
    any per-clone duplication of the nest would then have several writers for.
    """
    N = dace.symbol("N")
    sdfg = dace.SDFG("region_local_transient")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_scalar("tmp", dace.float64, transient=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    st = loop.add_state("body", is_start_block=True)
    t0 = st.add_tasklet("t0", {"inp"}, {"out"}, "out = inp * 2.0")
    wtmp = st.add_access("tmp")
    st.add_edge(st.add_read("x"), None, t0, "inp", dace.Memlet("x[i]"))
    st.add_edge(t0, "out", wtmp, None, dace.Memlet("tmp"))
    t1 = st.add_tasklet("t1", {"v"}, {"out"}, "out = v + 1.0")
    st.add_edge(wtmp, None, t1, "v", dace.Memlet("tmp"))
    st.add_edge(t1, "out", st.add_write("a"), None, dace.Memlet("a[i]"))

    outer = nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [loop]))
    sdfg.reset_cfg_list()
    node = next(n for n in outer.nodes() if isinstance(n, nodes.NestedSDFG))
    assert "tmp" not in node.in_connectors
    assert "tmp" not in node.out_connectors
    # Moved in, not merely disconnected: the nest owns it and the parent no longer declares it.
    assert "tmp" not in sdfg.arrays
    assert node.sdfg.arrays["tmp"].transient
    sdfg.validate()

    n = 16
    rng = np.random.default_rng(4)
    x = rng.random(n)
    a = np.zeros(n)
    sdfg(a=a, x=x, N=n)
    assert np.allclose(a, x * 2.0 + 1.0)


def test_region_local_transient_read_by_an_outside_edge_stays_a_connector():
    """A promoted scalar is read by NAME on an interstate edge, never through an access node.

    The node walk alone calls it unused, so it would be moved into the nest and the outside read
    left dangling.
    """
    N = dace.symbol("N")
    sdfg = dace.SDFG("region_local_promoted")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_scalar("flag", dace.float64, transient=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    st = loop.add_state("body", is_start_block=True)
    t0 = st.add_tasklet("t0", {"inp"}, {"out"}, "out = inp")
    st.add_edge(st.add_read("x"), None, t0, "inp", dace.Memlet("x[i]"))
    st.add_edge(t0, "out", st.add_write("flag"), None, dace.Memlet("flag"))
    t1 = st.add_tasklet("t1", {"inp"}, {"out"}, "out = inp")
    st.add_edge(st.add_read("x"), None, t1, "inp", dace.Memlet("x[i]"))
    st.add_edge(t1, "out", st.add_write("a"), None, dace.Memlet("a[i]"))
    after = sdfg.add_state("after")
    sdfg.add_edge(loop, after, dace.InterstateEdge(condition="flag > 0.0"))

    nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [loop]))
    sdfg.reset_cfg_list()
    assert "flag" in sdfg.arrays
    sdfg.validate()


def test_symbol_needing_an_incoming_value_stays_an_argument():
    """A symbol the subgraph reassigns but READS FIRST takes its value from the caller.

    "Nothing outside the subgraph reads it" is not enough to call a symbol subgraph-owned: here every
    use of ``N`` sits inside the region, yet the first read precedes the assignment, so the value
    comes in from the caller. Treating it as owned drops it from ``sdfg.symbols`` while it is still
    free, and the SDFG can no longer build its own argument list.
    """
    sdfg = dace.SDFG("incoming_symbol")
    sdfg.add_array("A", [4], dace.int32)
    sdfg.add_symbol("N", dace.int32)
    pre = sdfg.add_state("pre", is_start_block=True)
    reg = ControlFlowRegion("reg", sdfg)
    sdfg.add_node(reg)
    sdfg.add_edge(pre, reg, dace.InterstateEdge())
    # Read N, rebind it, read it again -- all inside the region, nothing outside touches it.
    s0 = reg.add_state("s0", is_start_block=True)
    t0 = s0.add_tasklet("use0", {}, {"o"}, "o = N")
    s0.add_edge(t0, "o", s0.add_access("A"), None, dace.Memlet("A[0]"))
    s1 = reg.add_state("s1")
    reg.add_edge(s0, s1, dace.InterstateEdge(assignments={"N": "7"}))
    t1 = s1.add_tasklet("use1", {}, {"o"}, "o = N")
    s1.add_edge(t1, "o", s1.add_access("A"), None, dace.Memlet("A[1]"))
    sdfg.add_edge(reg, sdfg.add_state("post"), dace.InterstateEdge())

    reference = np.zeros(4, dtype=np.int32)
    dace.SDFG.from_json(sdfg.to_json())(A=reference, N=3)

    nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [reg]))
    sdfg.reset_cfg_list()
    # Still free, so it must still be declared and still be a required argument.
    assert "N" in sdfg.free_symbols
    assert "N" in sdfg.symbols
    assert "N" in sdfg.arglist()
    nested = next(n for st in sdfg.states() for n in st.nodes() if isinstance(n, nodes.NestedSDFG))
    assert "N" in nested.symbol_mapping
    sdfg.validate()

    A = np.zeros(4, dtype=np.int32)
    sdfg(A=A, N=3)
    assert np.array_equal(A, reference)


def test_view_on_the_boundary_is_nested_as_an_array():
    """A View feeding the subgraph from outside becomes a plain array inside the nested SDFG.

    A View is a view only next to the data it views: the ``views`` edge stays in the parent, which
    resolves it before the memlet ever reaches the nested SDFG's connector. Carrying the View class
    across the boundary leaves an access node whose single edge runs to a code node, which
    ``get_view_edge`` cannot resolve -- validation rejects it as an ambiguous View edge.
    """
    sdfg = dace.SDFG("view_boundary")
    sdfg.add_array("A", [4, 4], dace.float64)
    sdfg.add_array("B", [16], dace.float64)
    sdfg.add_view("A_flat", [16], dace.float64)
    state = sdfg.add_state()

    a = state.add_access("A")
    view = state.add_access("A_flat")
    state.add_edge(a, None, view, "views", dace.Memlet("A[0:4, 0:4] -> [0:16]"))
    tasklet = state.add_tasklet("copy", {"i"}, {"o"}, "o = i * 2.0")
    state.add_edge(view, None, tasklet, "i", dace.Memlet("A_flat[0]"))
    state.add_edge(tasklet, "o", state.add_access("B"), None, dace.Memlet("B[0]"))

    # Only the tasklet: the view and its ``views`` edge stay outside, so the tasklet's read crosses
    # the boundary and has to be given a descriptor of its own.
    nsdfg = nest_state_subgraph(sdfg, state, StateSubgraphView(state, [tasklet]))
    sdfg.validate()

    inner = [nsdfg.sdfg.arrays[c] for c in nsdfg.in_connectors]
    assert inner, "the boundary read should have produced an input connector"
    assert not any(isinstance(desc, dace.data.View) for desc in inner)

    A = np.arange(16, dtype=np.float64).reshape(4, 4)
    B = np.zeros(16, dtype=np.float64)
    sdfg(A=A, B=B)
    assert B[0] == 0.0


def _staged_scalar_sdfg(fission: bool) -> dace.SDFG:
    """``B[i] = A[i] * c2`` with the loop-invariant ``c2`` staged into the map through ``IN_c2``.

    The staging copy names the SAME container on both sides of the map entry, so ``ScalarFission``
    versions it into an outer ``c2_0`` and a scope-local ``c2_1``, and the boundary memlet is left
    naming the inner one.

    :param fission: Whether to run ``ScalarFission`` before returning.
    :returns: The built (and validated) SDFG.
    """
    N = dace.symbol("N")
    sdfg = dace.SDFG("staged_scalar")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("c2", [1], dace.float64)

    state = sdfg.add_state("compute")
    setc = state.add_tasklet("setc", {}, {"_o"}, "_o = 2.0")
    outer = state.add_access("c2")
    state.add_edge(setc, "_o", outer, None, dace.Memlet("c2[0]"))
    me, mx = state.add_map("m", dict(i="0:N"))
    me.add_in_connector("IN_c2")
    me.add_out_connector("OUT_c2")
    inner = state.add_access("c2")
    mul = state.add_tasklet("mul", {"_a": None, "_c": None}, {"_o"}, "_o = _a * _c")
    state.add_memlet_path(state.add_access("A"), me, mul, dst_conn="_a", memlet=dace.Memlet("A[i]"))
    state.add_edge(outer, None, me, "IN_c2", dace.Memlet("c2[0]"))
    state.add_edge(me, "OUT_c2", inner, None, dace.Memlet("c2[0]"))
    state.add_edge(inner, None, mul, "_c", dace.Memlet("c2[0]"))
    state.add_memlet_path(mul, mx, state.add_access("B"), src_conn="_o", memlet=dace.Memlet("B[i]"))
    sdfg.validate()

    if fission:
        Pipeline([ScalarFission()]).apply_pass(sdfg, {})
        sdfg.validate()
    return sdfg


def _map_body(state: dace.SDFGState):
    """The map entry of ``state``'s single map, and its scope contents without the exit node."""
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    return entry, [n for n in state.scope_children()[entry] if not isinstance(n, nodes.MapExit)]


def _run(sdfg: dace.SDFG) -> None:
    """Compile and run the staged-scalar SDFG, asserting ``B == 2 * A``."""
    A = np.random.rand(16)
    B = np.full(16, -1.0)
    sdfg(A=A, B=B, N=16)
    assert np.allclose(B, 2.0 * A)


def test_boundary_memlet_naming_a_moved_container_is_reanchored():
    """A boundary memlet naming a container that moves INTO the nested SDFG is re-anchored outside.

    ``ScalarFission`` versions the two ends of the staging copy apart and the boundary memlet keeps
    the inner name, which nesting then moves into the nested SDFG. Leaving the parent edge on that
    name references data the parent no longer has, and the connector is minted around the moved
    descriptor instead ("Array c2_1 not found in SDFG").
    """
    sdfg = _staged_scalar_sdfg(fission=True)
    state = next(iter(sdfg.states()))
    entry, body = _map_body(state)
    inner = next(n for n in body if isinstance(n, nodes.AccessNode))
    boundary = next(e for e in state.out_edges(entry) if e.dst is inner)
    outer = state.memlet_path(boundary)[0].src

    assert isinstance(outer, nodes.AccessNode)
    assert outer.data != inner.data, "ScalarFission should have versioned the two ends apart"
    assert boundary.data.data == inner.data, "the boundary memlet should follow the inner version"

    nsdfg = nest_state_subgraph(sdfg, state, StateSubgraphView(state, body))
    sdfg.validate()

    assert inner.data not in sdfg.arrays
    assert inner.data in nsdfg.sdfg.arrays
    assert all(e.data.data in sdfg.arrays for e in state.edges() if not e.data.is_empty())
    crossing = [e for e in state.in_edges(nsdfg) if e.data.data == outer.data]
    assert len(crossing) == 1
    assert crossing[0].dst_conn == outer.data

    _run(sdfg)


def test_boundary_carried_access_node_gets_no_second_interface():
    """An AccessNode a boundary edge already carries gets one connector, not two.

    The "referenced in full" path would mint a second interface for the same container: an extra
    input connector fed by a fresh in-scope AccessNode over an empty ordering edge, plus an output
    connector that turns a container the scope only reads into one the map writes on every
    iteration. Pruning the unused half then takes the ordering edge with it and the map is emitted
    before its input is assigned.
    """
    sdfg = _staged_scalar_sdfg(fission=False)
    state = next(iter(sdfg.states()))
    _, body = _map_body(state)

    nsdfg = nest_state_subgraph(sdfg, state, StateSubgraphView(state, body))
    sdfg.validate()

    assert set(nsdfg.in_connectors) == {"A", "c2"}
    assert set(nsdfg.out_connectors) == {"B"}
    assert "c2" not in nsdfg.sdfg.read_and_write_sets()[1]
    assert len([n for n in state.data_nodes() if n.data == "c2"]) == 1
    assert not [e for e in state.edges() if e.data.is_empty()]

    assert sdfg.apply_transformations_repeated(PruneConnectors) == 0
    assert "c2" in nsdfg.in_connectors
    assert [e for e in state.in_edges(nsdfg) if e.data.data == "c2"]
    sdfg.validate()

    _run(sdfg)


def test_input_edge_on_the_whole_container_gets_no_inner_copy():
    """An input boundary edge already ending on the whole container needs no access node inside.

    The connector IS that array inside the nested SDFG, so the added ``c2 -> c2`` copy is a no-op
    whose write turns an input connector into a written descriptor.
    """
    sdfg = _staged_scalar_sdfg(fission=False)
    state = next(iter(sdfg.states()))
    _, body = _map_body(state)

    nsdfg = nest_state_subgraph(sdfg, state, StateSubgraphView(state, body))
    sdfg.validate()

    nstate = next(iter(nsdfg.sdfg.states()))
    assert not [
        e for e in nstate.edges() if isinstance(e.src, nodes.AccessNode) and isinstance(e.dst, nodes.AccessNode)
    ]
    staged = [n for n in nstate.data_nodes() if n.data == "c2"]
    assert len(staged) == 1
    assert nstate.in_degree(staged[0]) == 0
    assert [name for name in nsdfg.sdfg.arrays if name.startswith("c2")] == ["c2"]

    _run(sdfg)


def test_folded_write_ordering_is_not_reanchored_into_a_cycle():
    """A folded body write hands its ordering to the scope that delivers it, not to a shared node.

    ``fold`` writes ``B`` twice, to ``kept`` and ``stranded``; ``stranded`` orders ``m2``, which also
    writes ``kept``. Nesting ``fold``'s body folds both writes onto ``kept``. Moving ``stranded``'s
    ordering onto ``kept`` closed ``kept -> m2 -> kept`` (CloudSC GPU, single_state_body_85).
    """
    sdfg = dace.SDFG("nest_folded_write_ordering")
    sdfg.add_array("B", [10], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    me1, mx1 = state.add_map("fold", dict(i="0:1"))
    t1 = state.add_tasklet("t1", {}, {"out": None}, "\n".join(f"out[{k}] = 1.0" for k in range(4)))
    t2 = state.add_tasklet("t2", {}, {"out": None}, "\n".join(f"out[{k}] = 2.0" for k in range(2)))
    state.add_nedge(me1, t1, dace.Memlet())
    state.add_nedge(me1, t2, dace.Memlet())
    mx1.add_scope_connectors("1")
    mx1.add_scope_connectors("2")
    state.add_edge(t1, "out", mx1, "IN_1", dace.Memlet("B[0:4]"))
    state.add_edge(t2, "out", mx1, "IN_2", dace.Memlet("B[4:6]"))
    kept = state.add_access("B")
    stranded = state.add_access("B")
    state.add_edge(mx1, "OUT_1", kept, None, dace.Memlet("B[0:4]"))
    state.add_edge(mx1, "OUT_2", stranded, None, dace.Memlet("B[4:6]"))
    me2, mx2 = state.add_map("m2", dict(j="0:1"))
    state.add_nedge(stranded, me2, dace.Memlet())
    t3 = state.add_tasklet("t3", {}, {"out": None}, "\n".join(f"out[{k}] = 3.0" for k in range(4)))
    state.add_nedge(me2, t3, dace.Memlet())
    mx2.add_scope_connectors("3")
    state.add_edge(t3, "out", mx2, "IN_3", dace.Memlet("B[6:10]"))
    state.add_edge(mx2, "OUT_3", kept, None, dace.Memlet("B[6:10]"))
    sdfg.validate()

    nest_state_subgraph(sdfg, state, SubgraphView(state, [t1, t2]))

    sdfg.validate()
    nsdfg = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
    assert list(nsdfg.out_connectors) == ["B"] and state.out_degree(nsdfg) == 1
    assert nx.has_path(state._nx, mx1, me2), "the fold dropped the ordering of m2 after fold"
    assert list(state.data_nodes()) == [kept]
    got = np.zeros(10)
    sdfg(B=got)
    assert np.array_equal(got, np.array([1, 1, 1, 1, 2, 2, 3, 3, 3, 3], dtype=np.float64))


def test_a_folded_input_keeps_the_moved_tasklets_connectors():
    """Two boundary edges carrying one scalar fold onto one nested connector. Dropping the duplicate outer
    edge must leave the moved tasklet both of its inputs: its inner edges still use them, and a stripped
    connector leaks its name as a free symbol of the nested SDFG."""
    sdfg = dace.SDFG("folded_input_connectors")
    sdfg.add_scalar("scale", dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    state = sdfg.add_state()
    read = state.add_read("scale")
    tasklet = state.add_tasklet("add", ["__in1", "__in2"], ["__out"], "__out = __in1 + __in2")
    state.add_edge(read, None, tasklet, "__in1", dace.Memlet("scale[0]"))
    state.add_edge(read, None, tasklet, "__in2", dace.Memlet("scale[0]"))
    state.add_edge(tasklet, "__out", state.add_write("out"), None, dace.Memlet("out[0]"))

    nest_state_subgraph(sdfg, state, StateSubgraphView(state, [tasklet]))

    assert set(tasklet.in_connectors) == {"__in1", "__in2"}
    sdfg.validate()
    out = np.zeros(1)
    sdfg(scale=1.5, out=out)
    assert out[0] == 3.0


@pytest.mark.parametrize("with_scope", [False, True])
def test_a_wide_copy_named_by_a_moved_container_is_reanchored_on_the_source(with_scope: bool):
    """icon_scatter: a map body copies a slice of ``A`` into the body-local ``tmp``, the copy named by ``tmp``
    with ``A``'s subset as its other subset. ``tmp`` moves into the nested SDFG, so the parent edges must name
    ``A`` -- they carry its subset exactly. Nesting the map itself (``BlockTileKernels``) keeps the copy inside,
    and its memlet keeps naming ``tmp``: renamed to ``A`` it would read ``tmp``'s subset as ``A``'s."""
    sdfg = dace.SDFG("nest_wide_copy_named_by_moved_container")
    sdfg.add_array("A", [4, 8], dace.float64)
    sdfg.add_array("B", [4, 8], dace.float64)
    sdfg.add_transient("tmp", [8], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    entry, exit_node = state.add_map("rows", {"i": "0:4"})
    tmp = state.add_access("tmp")
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[0:4, 0:8]"))
    state.add_edge(entry, "OUT_A", tmp, None, dace.Memlet(data="tmp", subset="0:8", other_subset="i, 0:8"))
    inner_entry, inner_exit = state.add_map("cols", {"j": "0:8"})
    tasklet = state.add_tasklet("double", {"t"}, {"o"}, "o = 2.0 * t")
    state.add_memlet_path(tmp, inner_entry, tasklet, dst_conn="t", memlet=dace.Memlet("tmp[j]"))
    state.add_memlet_path(
        tasklet, inner_exit, exit_node, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i, j]")
    )
    sdfg.validate()

    nest_state_subgraph(sdfg, state, state.scope_subgraph(entry, include_entry=with_scope, include_exit=with_scope))
    sdfg.validate()
    assert "tmp" not in sdfg.arrays
    assert all(e.data.data in sdfg.arrays for e in state.edges() if not e.data.is_empty())

    A = np.arange(32, dtype=np.float64).reshape(4, 8)
    B = np.zeros((4, 8))
    sdfg(A=A, B=B)
    assert np.array_equal(B, 2.0 * A)


def test_an_rmw_chain_through_an_interior_access_node_writes_back_through_one_connector():
    """``A[i] = (A[i] + 1) * 2`` staged through an interior ``A`` node binds ``A`` to one output connector.

    A second, full-array output interface for the interior node wrote ``A`` back unordered with the
    boundary connector, so the stale middle value could land last.
    """
    sdfg = dace.SDFG("rmw_chain_interior_access_node")
    sdfg.add_array("A", [16], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i="0:16"))
    inc = state.add_tasklet("inc", {"a"}, {"b"}, "b = a + 1.0")
    dbl = state.add_tasklet("dbl", {"a"}, {"b"}, "b = a * 2.0")
    middle = state.add_access("A")
    state.add_memlet_path(state.add_read("A"), me, inc, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(inc, "b", middle, None, dace.Memlet("A[i]"))
    state.add_edge(middle, None, dbl, "a", dace.Memlet("A[i]"))
    state.add_memlet_path(dbl, mx, state.add_write("A"), src_conn="b", memlet=dace.Memlet("A[i]"))
    sdfg.validate()

    _, body = _map_body(state)
    nsdfg = nest_state_subgraph(sdfg, state, StateSubgraphView(state, body))
    sdfg.validate()

    assert set(nsdfg.out_connectors) == {"A"}
    A = np.random.rand(16)
    expected = (A + 1.0) * 2.0
    sdfg(A=A)
    assert np.allclose(A, expected)


def test_nest_two_loops_with_same_variable():
    """Nesting a second region that defines the same symbol must name its symbol output consistently."""

    @dace.program
    def two_loops(A: dace.float64[10], B: dace.float64[10]):
        for i in range(10):
            A[i] = A[i] * 2
        for i in range(10):
            B[i] = B[i] + A[i]

    sdfg = two_loops.to_sdfg(simplify=True)
    loops = [b for b in sdfg.bfs_nodes(sdfg.start_block) if isinstance(b, LoopRegion)]
    assert len(loops) == 2
    nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [loops[0]]))
    nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [loops[1]]))
    sdfg.reset_cfg_list()
    sdfg.validate()

    A = np.random.rand(10)
    B = np.random.rand(10)
    A_ref = A * 2
    B_ref = B + A_ref
    sdfg(A=A, B=B)
    assert np.allclose(A, A_ref) and np.allclose(B, B_ref)


def test_a_container_moved_across_the_boundary_gets_one_connector():
    """``A`` flows in, through an interior access node of ``A`` (a read-modify-write chain), and out: the
    nested SDFG binds it through one input and one output connector, not a second ``A_0`` pair whose
    writeback is unordered with the first."""
    sdfg = dace.SDFG("rmw_chain")
    sdfg.add_array("A", [8], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:8"})
    first = state.add_tasklet("first", {"x"}, {"y"}, "y = x + 1")
    second = state.add_tasklet("second", {"x"}, {"y"}, "y = x * 2")
    middle = state.add_access("A")
    state.add_memlet_path(state.add_read("A"), entry, first, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_edge(first, "y", middle, None, dace.Memlet("A[i]"))
    state.add_edge(middle, None, second, "x", dace.Memlet("A[i]"))
    state.add_memlet_path(second, exit_, state.add_write("A"), src_conn="y", memlet=dace.Memlet("A[i]"))

    nested = nest_state_subgraph(sdfg, state, state.scope_subgraph(entry))

    assert set(nested.in_connectors) == {"A"} and set(nested.out_connectors) == {"A"}
    sdfg.validate()
    a = np.arange(8.0)
    sdfg(A=a)
    assert np.allclose(a, (np.arange(8.0) + 1) * 2)


def test_a_counter_the_loop_sets_and_the_parent_reads_is_exported_not_mapped():
    """``loop_i = base`` sets the counter inside the nest, so the parent passes no ``loop_i`` and the nested SDFG
    declares none (its loop binds it); the value after the loop still reaches the parent."""
    sdfg = dace.SDFG("exported_counter")
    sdfg.add_array("a", [20], dace.float64)
    sdfg.add_array("b", [1], dace.int64)
    for name in ("base", "bound", "step"):
        sdfg.add_symbol(name, dace.int32)
    loop = LoopRegion("loop", "loop_i <= bound", "loop_i", "loop_i = base", "loop_i = loop_i + step")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("t", {}, {"o"}, "o = 1.0")
    body.add_edge(tasklet, "o", body.add_write("a"), None, dace.Memlet("a[loop_i]"))
    after = sdfg.add_state("after")
    sdfg.add_edge(loop, after, dace.InterstateEdge(assignments={"final": "loop_i"}))
    tasklet = after.add_tasklet("t", {}, {"o"}, "o = final")
    after.add_edge(tasklet, "o", after.add_write("b"), None, dace.Memlet("b[0]"))

    state = nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [loop]))

    nsdfg = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
    assert "loop_i" not in nsdfg.symbol_mapping
    assert "loop_i" not in nsdfg.sdfg.symbols
    assert "loop_i" not in sdfg.symbols
    a, b = np.zeros(20), np.zeros(1, dtype=np.int64)
    sdfg(a=a, b=b, base=2, bound=9, step=3)
    assert np.nonzero(a)[0].tolist() == [2, 5, 8]
    assert b[0] == 11


def symbol_reset_then_loop(start_reads_k: bool) -> tuple[dace.SDFG, list]:
    """``[pre --k = 7-->] start --k = 0--> loop(k = loop_i) --> after(b[0] = k)``; the group is ``[start, loop]``,
    and ``pre`` (only when ``start`` reads ``k``) gives that read a value."""
    sdfg = dace.SDFG(f"symbol_reset_then_loop_{int(start_reads_k)}")
    sdfg.add_array("a", [1], dace.int64)
    sdfg.add_array("b", [1], dace.int64)
    sdfg.add_symbol("k", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    if start_reads_k:
        sdfg.add_state_before(start, "pre", is_start_block=True, assignments={"k": "7"})
        tasklet = start.add_tasklet("t", {}, {"o"}, "o = k")
        start.add_edge(tasklet, "o", start.add_write("a"), None, dace.Memlet("a[0]"))
    loop = LoopRegion("loop", "loop_i < 5", "loop_i", "loop_i = 0", "loop_i = loop_i + 1")
    sdfg.add_node(loop)
    first = loop.add_state("first", is_start_block=True)
    loop.add_edge(first, loop.add_state("second"), dace.InterstateEdge(assignments={"k": "loop_i"}))
    sdfg.add_edge(start, loop, dace.InterstateEdge(assignments={"k": "0"}))
    after = sdfg.add_state("after")
    sdfg.add_edge(loop, after, dace.InterstateEdge())
    tasklet = after.add_tasklet("t", {}, {"o"}, "o = k")
    after.add_edge(tasklet, "o", after.add_write("b"), None, dace.Memlet("b[0]"))
    return sdfg, [start, loop]


def test_a_symbol_the_start_block_resets_is_bound_inside_not_an_argument():
    """``k = 0`` leaves the start block before anything reads ``k``, so the parent's ``k`` is dead: mapping it in
    would make ``k`` a required argument of the root SDFG. The final ``k`` still reaches ``after``."""
    sdfg, blocks = symbol_reset_then_loop(start_reads_k=False)

    state = nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, blocks), start=blocks[0])

    nsdfg = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
    assert "k" not in nsdfg.symbol_mapping
    assert "k" not in sdfg.free_symbols
    a, b = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
    sdfg(a=a, b=b)
    assert b[0] == 4


def test_a_symbol_the_start_block_reads_before_the_reset_stays_mapped():
    """The start block reads ``k`` before ``k = 0`` runs, so the parent's ``k`` is live and must cross the boundary."""
    sdfg, blocks = symbol_reset_then_loop(start_reads_k=True)

    state = nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, blocks), start=blocks[0])

    nsdfg = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
    assert "k" in nsdfg.symbol_mapping
    a, b = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.validate()
    sdfg(a=a, b=b)
    assert a[0] == 7
    assert b[0] == 4


def nested_node(state: dace.SDFGState) -> nodes.NestedSDFG:
    return next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))


def loop_through_a_scalar(read_after: bool) -> tuple[dace.SDFG, LoopRegion]:
    """``for i: tmp = x[i] * 2; a[i] = tmp + 1``; with ``read_after``, ``tmp`` is also set before the loop and read by
    the edge after it."""
    N = dace.symbol("N")
    sdfg = dace.SDFG(f"loop_through_a_scalar_{int(read_after)}")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_scalar("tmp", dace.float64, transient=True)
    loop = LoopRegion("loop", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    st = loop.add_state("body", is_start_block=True)
    t0 = st.add_tasklet("t0", {"inp": None}, {"out": None}, "out = inp * 2.0")
    tmp = st.add_access("tmp")
    st.add_edge(st.add_read("x"), None, t0, "inp", dace.Memlet("x[i]"))
    st.add_edge(t0, "out", tmp, None, dace.Memlet("tmp"))
    t1 = st.add_tasklet("t1", {"v": None}, {"out": None}, "out = v + 1.0")
    st.add_edge(tmp, None, t1, "v", dace.Memlet("tmp"))
    st.add_edge(t1, "out", st.add_write("a"), None, dace.Memlet("a[i]"))
    if read_after:
        init = sdfg.add_state_before(loop, "init", is_start_block=True)
        zero = init.add_tasklet("zero", {}, {"out": None}, "out = 0.0")
        init.add_edge(zero, "out", init.add_write("tmp"), None, dace.Memlet("tmp"))
        sdfg.add_edge(loop, sdfg.add_state("after"), dace.InterstateEdge(condition="tmp > 0.0"))
    return sdfg, loop


@pytest.mark.parametrize("read_after", [False, True], ids=["loop_only", "read_after"])
def test_a_transient_moves_into_the_nest_only_if_nothing_else_uses_it(read_after):
    """Without a use after the loop, ``tmp`` and the loop counter ``i`` stay inside the nested SDFG."""
    sdfg, loop = loop_through_a_scalar(read_after)

    node = nested_node(nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [loop])))
    sdfg.validate()

    assert ("tmp" in sdfg.arrays) == read_after
    assert set(node.in_connectors) == {"x"} | ({"tmp"} if read_after else set())
    if not read_after:
        assert node.sdfg.arrays["tmp"].transient
        assert sdfg.number_of_nodes() == 1  # No state hands ``i`` out
        x = np.random.default_rng(4).random(16)
        a = np.zeros(16)
        sdfg(a=a, x=x, N=16)
        assert np.allclose(a, x * 2.0 + 1.0)


def test_a_symbol_the_subgraph_owns_keeps_its_declared_type():
    """``x: float64`` is set to ``3`` and read only inside the nested region: nested, and inlined again at
    compilation, it stays a double (an inferred ``int64_t`` made ``x / 2`` give 1)."""
    sdfg = dace.SDFG("nest_float_symbol")
    sdfg.add_array("B", [1], dace.float64)
    sdfg.add_symbol("x", dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    use = sdfg.add_state("use")
    sdfg.add_edge(first, use, dace.InterstateEdge(assignments={"x": "3"}))
    sdfg.add_edge(use, sdfg.add_state("last"), dace.InterstateEdge())
    t = use.add_tasklet("w", {}, {"o"}, "o = x / 2")
    use.add_edge(t, "o", use.add_write("B"), None, dace.Memlet("B[0]"))

    nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [first, use]))
    (nsdfg,) = [n.sdfg for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)]
    assert nsdfg.symbols["x"] == dace.float64
    B = np.zeros(1)
    sdfg(B=B)
    assert B[0] == 1.5


def branch_assigned_symbol() -> tuple[dace.SDFG, list]:
    """``i = 1 if first else start`` in both branches of a conditional, then ``A[i] = i``; ``i`` is ``int32``."""
    sdfg = dace.SDFG("branch_assigned_symbol")
    for name in ("first", "start", "i"):
        sdfg.add_symbol(name, dace.int32)
    sdfg.add_array("A", [10], dace.float64)
    begin = sdfg.add_state("begin", is_start_block=True)
    pick = ConditionalBlock("pick")
    sdfg.add_node(pick)
    sdfg.add_edge(begin, pick, dace.InterstateEdge())
    for condition, value in (("first != 0", "1"), (None, "start")):
        branch = ControlFlowRegion(f"pick_{value}")
        pick.add_branch(condition, branch)
        branch.add_edge(
            branch.add_state(is_start_block=True), branch.add_state(), dace.InterstateEdge(assignments={"i": value})
        )
    use = sdfg.add_state("use")
    sdfg.add_edge(pick, use, dace.InterstateEdge())
    tasklet = use.add_tasklet("store", {}, {"out"}, "out = i")
    use.add_edge(tasklet, "out", use.add_write("A"), None, dace.Memlet("A[i]"))
    sdfg.add_edge(use, sdfg.add_state("end"), dace.InterstateEdge())
    return sdfg, [pick, use]


def test_a_symbol_the_subgraph_assigns_keeps_its_declared_type():
    sdfg, blocks = branch_assigned_symbol()

    state = nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, blocks))

    nested = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
    assert nested.sdfg.symbols["i"] == dace.int32
    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert "int64_t i;" not in code
    for first, start, index in ((1, 7, 1), (0, 7, 7)):
        data = np.zeros(10)
        sdfg(A=data, first=first, start=start)
        assert data[index] == index and np.count_nonzero(data) == 1


def test_inlining_the_nest_back_keeps_the_declared_type():
    sdfg, blocks = branch_assigned_symbol()
    state = nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, blocks))
    nested = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))

    InlineMultistateSDFG.apply_to(sdfg, nested_sdfg=nested)

    assert sdfg.symbols["i"] == dace.int32


def test_an_sdfg_nested_in_a_moved_state_gets_the_new_sdfg_as_parent():
    """The loop body calls a nested SDFG; after nesting the loop, that SDFG's parent is the new nested SDFG."""
    sdfg, loop = loop_through_a_scalar(read_after=False)
    body = loop.start_block
    inner = nest_state_subgraph(sdfg, body, SubgraphView(body, body.nodes()))

    outer = nested_node(nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [loop])))

    assert inner.sdfg.parent_sdfg is outer.sdfg
    sdfg.validate()
    x = np.random.default_rng(5).random(16)
    a = np.zeros(16)
    sdfg(a=a, x=x, N=16)
    assert np.allclose(a, x * 2.0 + 1.0)


def test_inlining_keeps_the_declared_type_of_a_loop_variable():
    inner = dace.SDFG("inner_loop")
    inner.add_array("A", [10], dace.float64)
    loop = LoopRegion("fill", "i < 10", "i", "i = 0", "i = i + 1")
    inner.add_node(loop, is_start_block=True)
    inner.symbol_repo.add("i", dace.int32, at=loop)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("store", {}, {"out"}, "out = i")
    body.add_edge(tasklet, "out", body.add_write("A"), None, dace.Memlet("A[i]"))
    sdfg = dace.SDFG("loop_variable_inline")
    sdfg.add_array("A", [10], dace.float64)
    state = sdfg.add_state()
    nested = state.add_nested_sdfg(inner, {}, {"A"})
    state.add_edge(nested, "A", state.add_write("A"), None, dace.Memlet("A[0:10]"))

    InlineMultistateSDFG.apply_to(sdfg, nested_sdfg=nested)

    assert sdfg.symbol_repo.scope(loop).types["i"] == dace.int32
    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert "int64_t i;" not in code
    data = np.zeros(10)
    sdfg(A=data)
    np.testing.assert_array_equal(data, np.arange(10.0))


def test_a_container_only_an_ordering_node_names_goes_into_the_nest():
    """An access node joined by empty memlets alone orders two tasklets and moves no data. The read and write sets
    do not name its container, and the nest still holds the node."""
    sdfg = dace.SDFG("ordering_node")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_transient("order", [1], dace.float64)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    first = state.add_tasklet("first", {}, {"o"}, "o = 1.0")
    second = state.add_tasklet("second", {}, {"o"}, "o = 2.0")
    state.add_edge(first, "o", state.add_write("A"), None, dace.Memlet("A[i]"))
    order = state.add_access("order")
    state.add_nedge(first, order, dace.Memlet())
    state.add_nedge(order, second, dace.Memlet())
    state.add_edge(second, "o", state.add_write("A"), None, dace.Memlet("A[i]"))

    nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [loop]))

    (nsdfg,) = [n for s in sdfg.states() for n in s.nodes() if isinstance(n, nodes.NestedSDFG)]
    assert "order" in nsdfg.sdfg.arrays and "order" not in sdfg.arrays
    sdfg.validate()
    A = np.zeros(4)
    sdfg(A=A)
    assert np.array_equal(A, np.full(4, 2.0))


def test_nesting_a_block_ahead_of_a_symbol_binding_does_not_free_the_symbol():
    """``for i: a[i] = 0`` then ``k = N`` then ``b[0:k] = 1``, with ``k`` declared as the Python frontend declares it."""
    sdfg = dace.SDFG("late_symbol")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("a", ["N"], dace.float64)
    sdfg.add_array("b", ["N"], dace.float64)
    loop = LoopRegion("zero_a", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    body.add_edge(body.add_tasklet("z", {}, {"o"}, "o = 0.0"), "o", body.add_write("a"), None, dace.Memlet("a[i]"))
    bind, use = sdfg.add_state("bind"), sdfg.add_state("use")
    sdfg.add_edge(loop, bind, dace.InterstateEdge())
    sdfg.add_edge(bind, use, dace.InterstateEdge(assignments={"k": "N"}))
    use.add_mapped_tasklet("one", {"j": "0:k"}, {}, "o = 1.0", {"o": dace.Memlet("b[j]")}, external_edges=True)

    nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [loop]))

    nested = next(n for s in sdfg.states() for n in s.nodes() if isinstance(n, nodes.NestedSDFG))
    assert "k" not in nested.symbol_mapping
    assert {str(s) for s in sdfg.free_symbols} == {"N"}
    assert "k" not in sdfg.arglist()
    sdfg.validate()


def loop_with_declared_scopes() -> tuple[dace.SDFG, LoopRegion, nodes.MapEntry]:
    """A loop over a state with a map; the loop iterator and the map parameter have scope declarations."""
    sdfg = dace.SDFG("declared_scopes")
    sdfg.add_array("A", [10, 10], dace.float64)
    loop = LoopRegion("rows", "i < 10", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    entry, exit_node = body.add_map("cols", {"j": "0:10"})
    tasklet = body.add_tasklet("store", {}, {"out"}, "out = i + j")
    body.add_nedge(entry, tasklet, dace.Memlet())
    body.add_memlet_path(tasklet, exit_node, body.add_write("A"), src_conn="out", memlet=dace.Memlet("A[i, j]"))
    sdfg.symbol_repo.add("i", dace.int32, at=loop)
    sdfg.symbol_repo.add("j", dace.int32, frozenset({dace.symbolic.Predicate.NONNEGATIVE}), at=entry)
    return sdfg, loop, entry


def test_nesting_and_inlining_control_flow_move_scope_declarations():
    sdfg, loop, entry = loop_with_declared_scopes()
    declared = {owner: sdfg.symbol_repo.scope(owner) for owner in (loop, entry)}

    state = nest_sdfg_subgraph(sdfg, SubgraphView(sdfg, [loop]))
    nested = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
    assert nested.sdfg.symbol_repo.scopes == declared
    assert not sdfg.symbol_repo.scopes

    InlineMultistateSDFG.apply_to(sdfg, nested_sdfg=nested)
    assert sdfg.symbol_repo.scopes == declared


def test_nesting_and_inlining_a_state_subgraph_move_scope_declarations():
    sdfg, loop, entry = loop_with_declared_scopes()
    declared = sdfg.symbol_repo.scope(entry)
    body = loop.start_block

    nested = nest_state_subgraph(sdfg, body, body.scope_subgraph(entry))
    assert nested.sdfg.symbol_repo.scopes == {entry: declared}
    assert entry not in sdfg.symbol_repo.scopes

    InlineSDFG.apply_to(sdfg, nested_sdfg=nested)
    assert sdfg.symbol_repo.scopes[entry] is declared


if __name__ == "__main__":
    test_nest_oneelementmap()
    test_internal_outarray()
    test_nested_symbol_dtypes()
    test_nest_keeps_ordering_memlets_empty()
    test_nesting_a_body_with_an_ordering_token_moves_its_descriptor()
    test_symbolic_return()
    test_nest_cf_simple_for_loop()
    test_nest_cf_simple_while_loop()
    test_nest_cf_simple_if()
    test_nest_cf_simple_if_elif()
    test_nest_cf_simple_if_chain()
    test_region_local_transient_is_not_exported_as_a_connector()
    test_region_local_transient_read_by_an_outside_edge_stays_a_connector()
    test_symbol_needing_an_incoming_value_stays_an_argument()
    test_view_on_the_boundary_is_nested_as_an_array()
    test_boundary_memlet_naming_a_moved_container_is_reanchored()
    test_boundary_carried_access_node_gets_no_second_interface()
    test_input_edge_on_the_whole_container_gets_no_inner_copy()
    test_folded_write_ordering_is_not_reanchored_into_a_cycle()
    test_a_folded_input_keeps_the_moved_tasklets_connectors()
    test_a_wide_copy_named_by_a_moved_container_is_reanchored_on_the_source(False)
    test_a_wide_copy_named_by_a_moved_container_is_reanchored_on_the_source(True)
    test_an_rmw_chain_through_an_interior_access_node_writes_back_through_one_connector()

    test_nest_two_loops_with_same_variable()
    test_a_container_moved_across_the_boundary_gets_one_connector()
    test_a_counter_the_loop_sets_and_the_parent_reads_is_exported_not_mapped()
    test_a_symbol_the_start_block_resets_is_bound_inside_not_an_argument()
    test_a_symbol_the_start_block_reads_before_the_reset_stays_mapped()
    test_a_transient_moves_into_the_nest_only_if_nothing_else_uses_it(False)
    test_a_transient_moves_into_the_nest_only_if_nothing_else_uses_it(True)
    test_a_symbol_the_subgraph_owns_keeps_its_declared_type()
    test_a_symbol_the_subgraph_assigns_keeps_its_declared_type()
    test_inlining_the_nest_back_keeps_the_declared_type()
    test_an_sdfg_nested_in_a_moved_state_gets_the_new_sdfg_as_parent()
    test_a_symbol_the_subgraph_assigns_keeps_its_declared_type()
    test_inlining_the_nest_back_keeps_the_declared_type()
    test_inlining_keeps_the_declared_type_of_a_loop_variable()
    test_a_container_only_an_ordering_node_names_goes_into_the_nest()
    test_nesting_a_block_ahead_of_a_symbol_binding_does_not_free_the_symbol()
    test_nesting_and_inlining_control_flow_move_scope_declarations()
    test_nesting_and_inlining_a_state_subgraph_move_scope_declarations()
