# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests schedule tree input/output memlet computation
"""

import numpy as np
import pytest

import dace
from dace import Memlet, subsets
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import tree_to_sdfg as t2s
from dace.sdfg.analysis.schedule_tree import treenodes as tn


def _array(*shape):
    return dace.data.Array(dace.float64, list(shape))


def _tasklet(in_memlets, out_memlets):
    """Build a :class:`TaskletNode` from ``{conn: "A[subset]"}`` mappings."""
    node = dace.nodes.Tasklet("t", set(in_memlets), set(out_memlets), "pass")
    return tn.TaskletNode(
        node=node,
        in_memlets={c: Memlet(m) for c, m in in_memlets.items()},
        out_memlets={c: Memlet(m) for c, m in out_memlets.items()},
    )


def _assign(name, expr):
    return tn.AssignNode(name=name, value=CodeBlock(expr))


def _root(child, *, containers, symbols):
    """Wrap a single scope/node as the only child of a fresh root (fixing up parents)."""
    return tn.ScheduleTreeRoot(name="t", children=[child], containers=containers, symbols=symbols)


def _by_data(memlets):
    return {(m.data, str(m.subset), bool(m.dynamic)) for m in memlets}


def test_stree_propagation_forloop():
    N = dace.symbol("N")

    @dace.program
    def tester(a: dace.float64[20]):
        for i in range(1, N):
            a[i] = 2
        a[1] = 1

    stree = tester.to_sdfg().as_schedule_tree()
    stree = t2s._insert_state_boundaries_to_tree(stree)

    node_types = list(stree.preorder_traversal())
    assert isinstance(node_types[2], tn.ForScope)
    memlet = dace.Memlet("a[1:N]")
    memlet._is_data_src = False
    assert list(node_types[2].output_memlets()) == [memlet]


@pytest.mark.skip("Suboptimal memlet propagation: https://github.com/spcl/dace/issues/2293")
def test_stree_propagation_symassign():
    # Manually create a schedule tree
    N = dace.symbol("N")
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": dace.data.Array(dace.float64, [20]),
        },
        symbols={
            "N": N,
        },
        children=[
            tn.MapScope(
                node=dace.nodes.MapEntry(dace.nodes.Map("map", ["i"], dace.subsets.Range([(1, N - 1, 1)]))),
                children=[
                    tn.AssignNode("j", CodeBlock("N + i")),
                    tn.TaskletNode(
                        nodes.Tasklet("inner", {}, {"out"}, "out = inp + 2"),
                        {"inp": dace.Memlet("A[j]")},
                        {"out": dace.Memlet("A[j]")},
                    ),
                ],
            ),
        ],
    )
    stree.children[0].parent = stree
    for c in stree.children[0].children:
        c.parent = stree.children[0]

    assert list(stree.children[0].input_memlets()) == [dace.Memlet("A[0:20]", volume=N - 1)]


@pytest.mark.skip("Suboptimal memlet propagation: https://github.com/spcl/dace/issues/2293")
def test_stree_propagation_dynset():
    H = dace.symbol("H")
    nnz = dace.symbol("nnz")
    W = dace.symbol("W")

    @dace.program
    def spmv(A_row: dace.uint32[H + 1], A_col: dace.uint32[nnz], A_val: dace.float32[nnz], x: dace.float32[W]):
        b = np.zeros([H], dtype=np.float32)

        for i in dace.map[0:H]:
            for j in dace.map[A_row[i] : A_row[i + 1]]:
                b[i] += A_val[j] * x[A_col[j]]

        return b

    sdfg = spmv.to_sdfg()
    stree = sdfg.as_schedule_tree()
    assert len(stree.children) == 2
    assert all(isinstance(c, tn.MapScope) for c in stree.children)
    mapscope = stree.children[1]
    _, _, dynrangemap = mapscope.children
    assert isinstance(dynrangemap, tn.MapScope)

    # Check dynamic range map memlets
    internal_memlets = list(dynrangemap.input_memlets())
    internal_memlet_data = [m.data for m in internal_memlets]
    assert "x" in internal_memlet_data
    assert "A_val" in internal_memlet_data
    assert "A_row" not in internal_memlet_data
    for m in internal_memlets:
        if m.data == "A_val":
            assert m.subset != dace.subsets.Range([(0, nnz - 1, 1)])  # Not propagated

    # Check top-level scope memlets
    external_memlets = list(mapscope.input_memlets())
    assert dace.Memlet("A_row[0:H]") in external_memlets
    assert dace.Memlet("A_row[1:H+1]") in external_memlets
    assert dace.Memlet("x[0:W]", volume=0, dynamic=True) in external_memlets
    assert dace.Memlet("A_val[0:nnz]", volume=0, dynamic=True) in external_memlets
    for m in external_memlets:
        if m.data == "A_val":
            assert m.subset == dace.subsets.Range([(0, nnz - 1, 1)])  # Propagated


def test_stree_ifscope_gathers_children():
    """A scope without a propagation range (an ``if``) still reports its children's memlets."""
    N = dace.symbol("N", positive=True)
    containers = {"A": _array(N), "C": _array(N)}
    ifs = tn.IfScope(condition=CodeBlock("N > 1"), children=[_tasklet({"a": "A[0]"}, {"c": "C[0]"})])
    _root(ifs, containers=containers, symbols={"N": dace.int64})

    assert _by_data(ifs.input_memlets()) == {("A", "0", False)}
    assert _by_data(ifs.output_memlets()) == {("C", "0", False)}


def test_stree_root_through_if_nonempty():
    """The root propagates memlets of an ``if`` around a map (previously empty)."""
    N = dace.symbol("N", positive=True)
    containers = {"A": _array(N), "C": _array(N)}
    mapscope = tn.MapScope(
        node=dace.nodes.MapEntry(dace.nodes.Map("m", ["i"], subsets.Range([(0, N - 1, 1)]))),
        children=[_tasklet({"a": "A[i]"}, {"c": "C[i]"})],
    )
    ifs = tn.IfScope(condition=CodeBlock("N > 1"), children=[mapscope])
    root = _root(ifs, containers=containers, symbols={"N": dace.int64})

    assert _by_data(root.input_memlets()) == {("A", "0:N", False)}
    assert _by_data(root.output_memlets()) == {("C", "0:N", False)}


def test_stree_while_widens_loop_locals():
    """A ``while`` loop with no range widens memlets that use iteration-varying symbols."""
    N = dace.symbol("N", positive=True)
    containers = {"A": _array(N), "C": _array(N)}
    loop = dace.sdfg.state.LoopRegion("L", condition_expr="i < N")
    scope = tn.WhileScope(
        loop=loop,
        children=[_tasklet({"a": "A[i]"}, {"c": "C[i]"}), _assign("i", "i + 1")],
    )
    _root(scope, containers=containers, symbols={"N": dace.int64, "i": dace.int64})

    # ``i`` changes every iteration (assigned in the body), so reads/writes through it are over-approximated
    # to the full extent, marked dynamic with unknown volume.
    assert _by_data(scope.input_memlets()) == {("A", "0:N", True)}
    assert _by_data(scope.output_memlets()) == {("C", "0:N", True)}
    for m in scope.input_memlets():
        assert m.volume == 0


def test_stree_keep_locals_forwarding():
    """``keep_locals=True`` must be forwarded by overriding scopes and return the raw union."""
    N = dace.symbol("N", positive=True)
    containers = {"A": _array(N), "C": _array(N)}
    loop = dace.sdfg.state.LoopRegion("L", condition_expr="i < N")
    scope = tn.WhileScope(
        loop=loop,
        children=[_tasklet({"a": "A[i]"}, {"c": "C[i]"}), _assign("i", "i + 1")],
    )
    _root(scope, containers=containers, symbols={"N": dace.int64, "i": dace.int64})

    # With keep_locals, no widening: the raw, un-propagated memlets are returned.
    assert _by_data(scope.input_memlets(keep_locals=True)) == {("A", "i", False)}
    assert _by_data(scope.output_memlets(keep_locals=True)) == {("C", "i", False)}


def test_stree_loop_body_locals_up_front():
    """A symbol assigned *after* its use in a loop body is still a local for the whole body."""
    N = dace.symbol("N", positive=True)
    containers = {"B": _array(N), "C": _array(N)}
    loop = dace.sdfg.state.LoopRegion("L", condition_expr="i < N")
    # Read B[k] before k is (re)assigned: k is loop-carried and must be treated as local throughout.
    scope = tn.WhileScope(
        loop=loop,
        children=[_tasklet({"b": "B[k]"}, {"c": "C[i]"}), _assign("k", "k + 1"), _assign("i", "i + 1")],
    )
    _root(scope, containers=containers, symbols={"N": dace.int64, "i": dace.int64, "k": dace.int64})

    assert _by_data(scope.input_memlets()) == {("B", "0:N", True)}
    # Without the up-front computation, B[k] would be reported verbatim (treating k as defined).
    assert _by_data(scope.input_memlets(keep_locals=True)) == {("B", "k", False)}


def test_stree_dyn_scope_copy_local():
    """A ``DynScopeCopyNode`` target is a local for the nodes that follow it in the scope."""
    N = dace.symbol("N", positive=True)
    containers = {"A": _array(N), "C": _array(N), "B": _array(N), "d": _array(1)}
    dscopy = tn.DynScopeCopyNode(target="d", memlet=Memlet("B[0]"))
    ifs = tn.IfScope(
        condition=CodeBlock("N > 1"),
        children=[dscopy, _tasklet({"a": "A[d]"}, {"c": "C[0]"})],
    )
    _root(ifs, containers=containers, symbols={"N": dace.int64, "d": dace.int64})

    # The read A[d] mentions the dynamic-scope local ``d`` and is widened to the full extent; the dscopy's own
    # read B[0] (a whole-container access would otherwise have ``subset=None``) is reported exactly.
    assert _by_data(ifs.input_memlets()) == {("A", "0:N", True), ("B", "0", False)}


def test_stree_map_scope_disallow_forwarding():
    """A ``MapScope`` overrides ``propagate`` but still forwards ``disallow_propagation``."""
    N = dace.symbol("N", positive=True)
    containers = {"A": _array(N), "C": _array(N)}
    mapscope = tn.MapScope(
        node=dace.nodes.MapEntry(dace.nodes.Map("m", ["i"], subsets.Range([(0, N - 1, 1)]))),
        children=[_tasklet({"a": "A[i]"}, {"c": "C[i]"})],
    )
    _root(mapscope, containers=containers, symbols={"N": dace.int64})

    # Treat ``i`` as disallowed: the map range is still used as the propagation range, but ``i`` being an
    # extra local must not crash and must be forwarded through (no exception, memlets still produced).
    inputs = mapscope.input_memlets(disallow_propagation={"foo"})
    assert _by_data(inputs) == {("A", "0:N", False)}


def test_stree_general_block_widens_assigned_symbols():
    """Gotos can jump backwards, so a symbol that is assigned later in a general block changes for the whole block."""
    N = dace.symbol("N", positive=True)
    containers = {"A": _array(N), "C": _array(N)}
    gblock = tn.GBlock(
        children=[
            tn.StateLabel(state="body"),
            _tasklet({"a": "A[i]"}, {"c": "C[i]"}),
            _assign("i", "i + 1"),
            tn.StateIfScope(condition=CodeBlock("i < N"), children=[tn.GotoNode(target="body")]),
        ]
    )
    _root(gblock, containers=containers, symbols={"N": dace.int64, "i": dace.int64})

    assert _by_data(gblock.input_memlets()) == {("A", "0:N", True)}
    assert _by_data(gblock.output_memlets()) == {("C", "0:N", True)}


def test_stree_consume_widens_pe_index():
    """The index of the processing element has no meaning outside of its consume scope."""
    N = dace.symbol("N", positive=True)
    containers = {"A": _array(N), "C": _array(N)}
    consume = tn.ConsumeScope(
        node=nodes.ConsumeEntry(nodes.Consume("consume", ("p", 4), None)),
        children=[_tasklet({"a": "A[p]"}, {"c": "C[0]"})],
    )
    _root(consume, containers=containers, symbols={"N": dace.int64})

    assert _by_data(consume.input_memlets()) == {("A", "0:N", True)}
    assert _by_data(consume.output_memlets()) == {("C", "0", False)}


@pytest.mark.parametrize("conditional", [False, True])
def test_stree_conditional_write_does_not_hide_read(conditional):
    """A read after a write in the same scope is not an input, unless the write may not happen."""
    N = dace.symbol("N", positive=True)
    containers = {"A": _array(N), "B": _array(N)}
    write = _tasklet({}, {"a": "A[i]"})
    if conditional:
        write = tn.IfScope(condition=CodeBlock("i > 2"), children=[write])
    mapscope = tn.MapScope(
        node=dace.nodes.MapEntry(dace.nodes.Map("m", ["i"], subsets.Range([(0, N - 1, 1)]))),
        children=[write, _tasklet({"a": "A[i]"}, {"b": "B[i]"})],
    )
    _root(mapscope, containers=containers, symbols={"N": dace.int64})

    assert _by_data(mapscope.input_memlets()) == ({("A", "0:N", False)} if conditional else set())
    assert _by_data(mapscope.output_memlets()) == {("A", "0:N", False), ("B", "0:N", False)}


if __name__ == "__main__":
    test_stree_propagation_forloop()
    test_stree_propagation_symassign()
    test_stree_propagation_dynset()
    test_stree_ifscope_gathers_children()
    test_stree_root_through_if_nonempty()
    test_stree_while_widens_loop_locals()
    test_stree_keep_locals_forwarding()
    test_stree_loop_body_locals_up_front()
    test_stree_dyn_scope_copy_local()
    test_stree_map_scope_disallow_forwarding()
    test_stree_general_block_widens_assigned_symbols()
    test_stree_consume_widens_pe_index()
    test_stree_conditional_write_does_not_hide_read(False)
    test_stree_conditional_write_does_not_hide_read(True)
