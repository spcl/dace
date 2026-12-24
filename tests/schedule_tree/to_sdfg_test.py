# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests components in conversion of schedule trees to SDFGs.
"""

import copy

import numpy as np
import pytest

import dace
from dace import data
from dace import subsets as sbs
from dace.codegen import control_flow as cf
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg import utils as sdutils
from dace.sdfg.analysis.schedule_tree import tree_to_sdfg as t2s
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    LoopRegion,
    ReturnBlock,
    SDFGState,
    UnstructuredControlFlow,
)


def test_state_boundaries_none() -> None:
    # Manually create a schedule tree
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        children=[
            tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("A[1]")}),
            tn.TaskletNode(
                nodes.Tasklet("bla2", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("A[1]")},
                {"out": dace.Memlet("A[1]")},
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert tn.StateBoundaryNode not in [type(n) for n in stree.children]


def test_state_boundaries_waw() -> None:
    # Manually create a schedule tree
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        children=[
            tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("A[1]")}),
            tn.TaskletNode(nodes.Tasklet("bla2", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[1]")}),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [tn.TaskletNode, tn.StateBoundaryNode, tn.TaskletNode] == [type(n) for n in stree.children]


def test_state_boundaries_waw_chain() -> None:
    # The node after a boundary is part of the new state, so a subsequent write to the same data needs another boundary
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        children=[
            tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("A[1]")}),
            tn.TaskletNode(
                nodes.Tasklet("bla2", {"inp"}, {"out"}, "out = inp"),
                {"inp": dace.Memlet("A[2]")},
                {"out": dace.Memlet("A[1]")},
            ),
            tn.TaskletNode(
                nodes.Tasklet("bla3", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("A[2]")},
                {"out": dace.Memlet("A[1]")},
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [tn.TaskletNode, tn.StateBoundaryNode, tn.TaskletNode, tn.StateBoundaryNode, tn.TaskletNode] == [
        type(n) for n in stree.children
    ]


@pytest.mark.parametrize("overlap", (False, True))
def test_state_boundaries_waw_ranges(overlap: bool) -> None:
    # Manually create a schedule tree
    N = dace.symbol("N")
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        symbols={"N": N},
        children=[
            tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "pass"), {}, {"out": dace.Memlet("A[0:N/2]")}),
            tn.TaskletNode(
                nodes.Tasklet("bla2", {}, {"out"}, "pass"),
                {},
                {"out": dace.Memlet("A[1:N]" if overlap else "A[N/2+1:N]")},
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    if overlap:
        assert [tn.TaskletNode, tn.StateBoundaryNode, tn.TaskletNode] == [type(n) for n in stree.children]
    else:
        assert [tn.TaskletNode, tn.TaskletNode] == [type(n) for n in stree.children]


def test_state_boundaries_war() -> None:
    # Manually create a schedule tree
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
            "B": data.Array(dace.float64, [20]),
        },
        children=[
            tn.TaskletNode(
                nodes.Tasklet("bla", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("A[1]")},
                {"out": dace.Memlet("B[0]")},
            ),
            tn.TaskletNode(nodes.Tasklet("bla2", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[1]")}),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [tn.TaskletNode, tn.StateBoundaryNode, tn.TaskletNode] == [type(n) for n in stree.children]


def test_state_boundaries_read_write_chain() -> None:
    # Manually create a schedule tree
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
            "B": data.Array(dace.float64, [20]),
        },
        children=[
            tn.TaskletNode(
                nodes.Tasklet("bla1", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("A[1]")},
                {"out": dace.Memlet("B[0]")},
            ),
            tn.TaskletNode(
                nodes.Tasklet("bla2", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("B[0]")},
                {"out": dace.Memlet("A[1]")},
            ),
            tn.TaskletNode(
                nodes.Tasklet("bla3", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("A[1]")},
                {"out": dace.Memlet("B[0]")},
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [tn.TaskletNode, tn.TaskletNode, tn.TaskletNode] == [type(n) for n in stree.children]


def test_state_boundaries_data_race() -> None:
    # Manually create a schedule tree
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
            "B": data.Array(dace.float64, [20]),
        },
        children=[
            tn.TaskletNode(
                nodes.Tasklet("bla1", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("A[1]")},
                {"out": dace.Memlet("B[0]")},
            ),
            tn.TaskletNode(
                nodes.Tasklet("bla11", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("A[1]")},
                {"out": dace.Memlet("B[1]")},
            ),
            tn.TaskletNode(
                nodes.Tasklet("bla2", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("B[0]")},
                {"out": dace.Memlet("A[1]")},
            ),
            tn.TaskletNode(
                nodes.Tasklet("bla3", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("A[1]")},
                {"out": dace.Memlet("B[0]")},
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [tn.TaskletNode, tn.TaskletNode, tn.StateBoundaryNode, tn.TaskletNode, tn.TaskletNode] == [
        type(n) for n in stree.children
    ]


def _save_overwrite_restore_tree() -> tn.ScheduleTreeRoot:
    """
    A loop that saves an element to a temporary, overwrites the element, and restores it from the temporary, i.e.,
    leaves ``A`` unchanged.
    """
    loop = LoopRegion(
        label="save_restore_loop",
        loop_var="i",
        initialize_expr=CodeBlock("i = 0"),
        condition_expr=CodeBlock("i < 20"),
        update_expr=CodeBlock("i = i + 1"),
    )
    return tn.ScheduleTreeRoot(
        name="save_overwrite_restore",
        containers={
            "A": data.Array(dace.float64, [20]),
            "B": data.Array(dace.float64, [20]),
            "tmp": data.Array(dace.float64, [1], transient=True),
        },
        children=[
            tn.ForScope(
                loop=loop,
                children=[
                    tn.TaskletNode(
                        nodes.Tasklet("save", {"inp"}, {"out"}, "out = inp"),
                        {"inp": dace.Memlet("A[i]")},
                        {"out": dace.Memlet("tmp[0]")},
                    ),
                    tn.TaskletNode(
                        nodes.Tasklet("overwrite", {"inp"}, {"out"}, "out = 2 * inp"),
                        {"inp": dace.Memlet("B[i]")},
                        {"out": dace.Memlet("A[i]")},
                    ),
                    tn.TaskletNode(
                        nodes.Tasklet("restore", {"inp"}, {"out"}, "out = inp"),
                        {"inp": dace.Memlet("tmp[0]")},
                        {"out": dace.Memlet("A[i]")},
                    ),
                ],
            )
        ],
    )


def test_state_boundaries_save_overwrite_restore() -> None:
    # The node after a state boundary starts the new state, so its write must be ordered with the restore
    stree = t2s._insert_state_boundaries_to_tree(_save_overwrite_restore_tree())
    loop = stree.children[-1]
    assert isinstance(loop, tn.ForScope)
    assert [tn.TaskletNode, tn.StateBoundaryNode, tn.TaskletNode, tn.StateBoundaryNode, tn.TaskletNode] == [
        type(n) for n in loop.children
    ]


def test_state_boundaries_write_after_unrelated_read() -> None:
    # The last write of A[1] depends neither on the first write nor on the read of A[1], so it may race with both
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
            "B": data.Array(dace.float64, [20]),
            "C": data.Array(dace.float64, [20]),
        },
        children=[
            tn.TaskletNode(nodes.Tasklet("write", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("A[1]")}),
            tn.TaskletNode(
                nodes.Tasklet("read", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("A[1]")},
                {"out": dace.Memlet("B[0]")},
            ),
            tn.TaskletNode(
                nodes.Tasklet("write_again", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("C[0]")},
                {"out": dace.Memlet("A[1]")},
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [tn.TaskletNode, tn.TaskletNode, tn.StateBoundaryNode, tn.TaskletNode] == [type(n) for n in stree.children]


@pytest.mark.parametrize("simplify", (False, True))
def test_save_overwrite_restore_values(simplify: bool) -> None:
    sdfg = _save_overwrite_restore_tree().as_sdfg(simplify=simplify, validate=True)
    sdfg.name = f"save_overwrite_restore_{int(simplify)}"

    # The overwrite and the restore must not write the same element in the same state
    for state in sdfg.states():
        labels = {n.label for n in state.nodes() if isinstance(n, nodes.Tasklet)}
        assert not {"overwrite", "restore"} <= labels

    a = np.arange(20, dtype=np.float64)
    b = np.full(20, 100.0)
    sdfg(A=a, B=b)
    assert np.array_equal(a, np.arange(20, dtype=np.float64))


def test_state_boundaries_cfg() -> None:
    # Manually create a schedule tree
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        children=[
            tn.TaskletNode(nodes.Tasklet("bla1", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[1]")}),
            tn.ForScope(
                loop=cf.LoopRegion(
                    label="for-loop",
                    condition_expr=CodeBlock("i < 20"),
                    loop_var="i",
                    initialize_expr=CodeBlock("i=0"),
                    update_expr=CodeBlock("i = i+1"),
                ),
                children=[
                    tn.TaskletNode(nodes.Tasklet("bla2", {}, {"out"}, "out = i"), {}, {"out": dace.Memlet("A[1]")}),
                ],
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [tn.TaskletNode, tn.StateBoundaryNode, tn.ForScope] == [type(n) for n in stree.children]


def test_state_boundaries_state_transition() -> None:
    # Manually create a schedule tree
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        symbols={
            "N": dace.symbol("N"),
        },
        children=[
            tn.AssignNode("irrelevant", CodeBlock("N + 1"), dace.InterstateEdge(assignments=dict(irrelevant="N + 1"))),
            tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[1]")}),
            tn.AssignNode(
                "relevant", CodeBlock("A[1] + 2"), dace.InterstateEdge(assignments=dict(relevant="A[1] + 2"))
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [
        tn.AssignNode,
        tn.StateBoundaryNode,
        tn.TaskletNode,
        tn.StateBoundaryNode,
        tn.AssignNode,
        tn.StateBoundaryNode,
    ] == [type(n) for n in stree.children]


@pytest.mark.parametrize("boundary", (False, True))
def test_state_boundaries_propagation(boundary: bool) -> None:
    # Manually create a schedule tree
    N = dace.symbol("N")
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        symbols={
            "N": N,
        },
        children=[
            tn.MapScope(
                node=dace.nodes.MapEntry(dace.nodes.Map("map", ["i"], dace.subsets.Range([(1, N - 1, 1)]))),
                children=[
                    tn.TaskletNode(nodes.Tasklet("inner", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[i]")}),
                ],
            ),
            tn.TaskletNode(
                nodes.Tasklet("bla", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[1]" if boundary else "A[0]")}
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)

    node_types = [type(n) for n in stree.preorder_traversal()]
    if boundary:
        assert [tn.MapScope, tn.TaskletNode, tn.StateBoundaryNode, tn.TaskletNode] == node_types[1:]
    else:
        assert [tn.MapScope, tn.TaskletNode, tn.TaskletNode] == node_types[1:]


@pytest.mark.parametrize("control_flow", (True, False))
def test_create_state_boundary_state_transition(control_flow: bool) -> None:
    sdfg = dace.SDFG("tester")
    state = sdfg.add_state("start", is_start_block=True)
    bnode = tn.StateBoundaryNode(control_flow)

    t2s._create_state_boundary(bnode, state)
    new_label = "cf_state_boundary" if control_flow else "state_boundary"
    assert ["start", new_label] == [state.label for state in sdfg.states()]


def _tasklet_node(code: str, inputs: dict[str, str], outputs: dict[str, str]) -> tn.TaskletNode:
    """
    Creates a tasklet node with the given code and memlets per connector.
    """
    return tn.TaskletNode(
        nodes.Tasklet("tasklet", set(inputs.keys()), set(outputs.keys()), code),
        {k: dace.Memlet(v) for k, v in inputs.items()},
        {k: dace.Memlet(v) for k, v in outputs.items()},
    )


def _map_node(param: str, children: list[tn.ScheduleTreeNode]) -> tn.MapScope:
    """
    Creates a map scope over ``0:10``.
    """
    return tn.MapScope(
        node=nodes.MapEntry(nodes.Map(f"map_{param}", [param], sbs.Range.from_string("0:10"))), children=children
    )


def _boundary_tree_waw() -> tn.ScheduleTreeRoot:
    return tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [10])},
        children=[
            _tasklet_node("out = 1", {}, {"out": "A[1]"}),
            _tasklet_node("out = 2", {}, {"out": "A[1]"}),
        ],
    )


def _boundary_tree_read_write_race() -> tn.ScheduleTreeRoot:
    # The first read must happen before the write, even though the tasklets do not depend on each other
    return tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [10]), "B": data.Array(dace.float64, [10])},
        children=[
            _tasklet_node("out = inp + 1", {"inp": "A[1]"}, {"out": "B[0]"}),
            _tasklet_node("out = inp + 1", {"inp": "A[1]"}, {"out": "B[1]"}),
            _tasklet_node("out = inp * 10", {"inp": "B[0]"}, {"out": "A[1]"}),
            _tasklet_node("out = inp + 1", {"inp": "A[1]"}, {"out": "B[0]"}),
        ],
    )


def _boundary_tree_maps() -> tn.ScheduleTreeRoot:
    # Two maps writing the same data, followed by a tasklet reading it
    return tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [10]), "B": data.Array(dace.float64, [10])},
        children=[
            _map_node("i", [_tasklet_node("out = i", {}, {"out": "A[i]"})]),
            _map_node("j", [_tasklet_node("out = j * 2", {}, {"out": "A[j]"})]),
            _tasklet_node("out = inp", {"inp": "A[3]"}, {"out": "B[0]"}),
        ],
    )


def _boundary_tree_copies() -> tn.ScheduleTreeRoot:
    # A copy overwrites a tasklet's result, and another tasklet reads the copy
    return tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [10]), "B": data.Array(dace.float64, [10])},
        children=[
            _tasklet_node("out = 5", {}, {"out": "A[2]"}),
            tn.CopyNode(target="A", memlet=dace.Memlet("B[0:10]")),
            _tasklet_node("out = inp + 1", {"inp": "A[2]"}, {"out": "B[2]"}),
        ],
    )


def _boundary_tree_assignment() -> tn.ScheduleTreeRoot:
    # The symbol assignment reads the first write, the later write must not be visible to it
    return tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [10])},
        symbols={"k": dace.int64},
        children=[
            _tasklet_node("out = 5", {}, {"out": "A[0]"}),
            tn.AssignNode("k", CodeBlock("A[0]"), dace.InterstateEdge(assignments={"k": "A[0]"})),
            _tasklet_node("out = 1", {}, {"out": "A[0]"}),
            _tasklet_node("out = k", {}, {"out": "A[k]"}),
        ],
    )


def _boundary_tree_in_map() -> tn.ScheduleTreeRoot:
    # State boundaries in a map require a nested SDFG, whose boundaries are then converted
    return tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [10])},
        children=[
            _map_node(
                "i",
                [
                    _tasklet_node("out = 1", {}, {"out": "A[i]"}),
                    _tasklet_node("out = i + 1", {}, {"out": "A[i]"}),
                ],
            ),
        ],
    )


def _boundary_tree_control_flow() -> tn.ScheduleTreeRoot:
    return tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [10])},
        symbols={"i": dace.int64},
        children=[
            _tasklet_node("out = 1", {}, {"out": "A[0]"}),
            _tasklet_node("out = 2", {}, {"out": "A[0]"}),
            tn.ForScope(
                loop=LoopRegion("loop", "i < 10", "i", "i = 1", "i = i + 1"),
                children=[
                    _tasklet_node("out = inp + i", {"inp": "A[i - 1]"}, {"out": "A[i]"}),
                    _tasklet_node("out = inp * 2", {"inp": "A[i]"}, {"out": "A[i]"}),
                    _tasklet_node("out = 0", {}, {"out": "A[i]"}),
                    _tasklet_node("out = inp + 1", {"inp": "A[i - 1]"}, {"out": "A[i]"}),
                ],
            ),
        ],
    )


def _boundary_tree_view() -> tn.ScheduleTreeRoot:
    # A write to a view aliases a later write to the viewed array
    A = data.Array(dace.float64, [20])
    return tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": A, "B": data.ArrayView(dace.float64, [10], transient=True)},
        children=[
            _view_node("B", "A[5:15]", A, [10]),
            _tasklet_node("out = 1", {}, {"out": "B[0]"}),
            _tasklet_node("out = inp + 2", {"inp": "A[4]"}, {"out": "A[5]"}),
            _tasklet_node("out = inp * 3", {"inp": "B[0]"}, {"out": "A[6]"}),
        ],
    )


#: Schedule trees with state boundaries, mapped to the expected values of ``A``, the expected number of states (in all
#: SDFGs) when converting boundaries with empty memlets, and whether empty memlet edges are needed for ordering (as
#: opposed to existing dataflow).
_BOUNDARY_TREES = {
    "waw": (_boundary_tree_waw, {1: 2}, 1, True),
    "read_write_race": (_boundary_tree_read_write_race, {1: 10}, 1, False),
    "maps": (_boundary_tree_maps, {3: 6, 9: 18}, 1, True),
    "copies": (_boundary_tree_copies, {2: 0}, 1, True),
    "assignment": (_boundary_tree_assignment, {0: 1, 5: 5}, 2, True),
    "in_map": (_boundary_tree_in_map, {i: i + 1 for i in range(10)}, 3, True),
    "control_flow": (_boundary_tree_control_flow, {0: 2, 1: 3, 9: 11}, 4, True),
    "view": (_boundary_tree_view, {5: 2, 6: 6}, 1, False),
}


@pytest.mark.parametrize("name", _BOUNDARY_TREES.keys())
def test_state_boundary_empty_memlet(name: str) -> None:
    factory, expected_a, expected_states, needs_empty_edges = _BOUNDARY_TREES[name]

    # Both boundary behaviors must compute the same results
    results = {}
    states = {}
    empty_edges = {}
    for behavior in (t2s.StateBoundaryBehavior.STATE_TRANSITION, t2s.StateBoundaryBehavior.EMPTY_MEMLET):
        sdfg = factory().as_sdfg(simplify=False, state_boundary_behavior=behavior)
        sdfg.name = f"tester_{name}_{behavior.name.lower()}"
        all_states = [state for nested in sdfg.all_sdfgs_recursive() for state in nested.states()]
        states[behavior] = len(all_states)
        empty_edges[behavior] = [
            e
            for state in all_states
            for e in state.edges()
            if e.data.is_empty() and not isinstance(e.src, nodes.EntryNode) and not isinstance(e.dst, nodes.ExitNode)
        ]

        arrays = {aname: np.zeros(desc.shape) for aname, desc in sdfg.arrays.items() if not desc.transient}
        sdfg(**arrays)
        results[behavior] = arrays

    transition = results[t2s.StateBoundaryBehavior.STATE_TRANSITION]
    empty_memlet = results[t2s.StateBoundaryBehavior.EMPTY_MEMLET]
    for aname in transition:
        assert np.allclose(transition[aname], empty_memlet[aname]), f"{aname} differs between boundary behaviors"
    for index, value in expected_a.items():
        assert empty_memlet["A"][index] == value

    # Boundaries that do not precede control flow or assignments are converted within states
    assert states[t2s.StateBoundaryBehavior.EMPTY_MEMLET] == expected_states
    assert states[t2s.StateBoundaryBehavior.STATE_TRANSITION] > expected_states
    assert not empty_edges[t2s.StateBoundaryBehavior.STATE_TRANSITION]
    assert bool(empty_edges[t2s.StateBoundaryBehavior.EMPTY_MEMLET]) == needs_empty_edges


def test_state_boundary_empty_memlet_order() -> None:
    # The write after the boundary is ordered after the first write through an empty memlet edge
    sdfg = _boundary_tree_waw().as_sdfg(simplify=False, state_boundary_behavior=t2s.StateBoundaryBehavior.EMPTY_MEMLET)
    (state,) = sdfg.states()
    writes = [n for n in state.data_nodes() if n.data == "A"]
    assert len(writes) == 2
    first, second = sorted(writes, key=lambda n: state.in_edges(n)[0].src.code.as_string)
    second_tasklet = state.in_edges(second)[0].src
    assert [e.data.is_empty() for e in state.edges_between(first, second_tasklet)] == [True]


def test_create_tasklet_raw() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        children=[
            tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("A[1]")}),
            tn.TaskletNode(
                nodes.Tasklet("bla2", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("A[1]")},
                {"out": dace.Memlet("A[1]")},
            ),
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    assert sdfg.num_states() == 1
    state = next(iter(sdfg.states()))
    first_tasklet, write_read_node, second_tasklet, write_node = state.nodes()

    assert isinstance(first_tasklet, nodes.Tasklet)
    assert first_tasklet.label == "bla"
    assert not first_tasklet.in_connectors
    assert first_tasklet.out_connectors.keys() == {"out"}

    assert isinstance(second_tasklet, nodes.Tasklet)
    assert second_tasklet.label == "bla2"
    assert second_tasklet.in_connectors.keys() == {"inp"}
    assert second_tasklet.out_connectors.keys() == {"out"}

    assert [(first_tasklet, write_read_node), (write_read_node, second_tasklet), (second_tasklet, write_node)] == [
        (edge.src, edge.dst) for edge in state.edges()
    ]


def test_create_tasklet_waw() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        children=[
            tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("A[1]")}),
            tn.TaskletNode(nodes.Tasklet("bla2", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[1]")}),
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    assert sdfg.num_states() == 2
    s1, s2 = sdfg.states()

    s1_tasklet, s1_anode = s1.nodes()
    assert [(s1_tasklet, s1_anode)] == [(edge.src, edge.dst) for edge in s1.edges()]

    s2_tasklet, s2_anode = s2.nodes()
    assert [(s2_tasklet, s2_anode)] == [(edge.src, edge.dst) for edge in s2.edges()]


def test_create_tasklet_war() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.TaskletNode(
                nodes.Tasklet("read_write", {"read"}, {"write"}, "write = read + 1"),
                {"read": dace.Memlet("A[1]")},
                {"write": dace.Memlet("A[1]")},
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)

    sdfg_states = list(sdfg.states())
    assert len(sdfg_states) == 1

    state_nodes = list(sdfg_states[0].nodes())
    assert [node.name for node in state_nodes if isinstance(node, nodes.Tasklet)] == ["read_write"], (
        "Expect one Tasklet node."
    )
    assert [node.data for node in state_nodes if isinstance(node, nodes.AccessNode)] == ["A", "A"], (
        "Expect two AccessNodes for A."
    )


def test_create_loop_for() -> None:
    for_scope = tn.ForScope(
        loop=LoopRegion(
            label="my_for_loop",
            loop_var="i",
            initialize_expr=CodeBlock("i = 0 "),
            condition_expr=CodeBlock("i < 3"),
            update_expr=CodeBlock("i = i+1"),
        ),
        children=[
            tn.TaskletNode(nodes.Tasklet("assign_1", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("A[1]")}),
            tn.TaskletNode(nodes.Tasklet("assign_2", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[1]")}),
        ],
    )

    stree = tn.ScheduleTreeRoot(name="tester", containers={"A": data.Array(dace.float64, [20])}, children=[for_scope])
    sdfg = stree.as_sdfg(validate=True)

    loops = list(filter(lambda x: isinstance(x, LoopRegion), sdfg.cfg_list))
    assert len(loops) == 1, "SDFG contains one LoopRegion"

    loop = loops[0]
    assert isinstance(loop, LoopRegion)
    assert loop.loop_variable == "i"
    assert loop.init_statement == CodeBlock("i = 0")
    assert loop.loop_condition == CodeBlock("i < 3")
    assert loop.update_statement == CodeBlock("i = i+1")

    loop_states = list(filter(lambda x: isinstance(x, SDFGState), loop.nodes()))
    assert len(loop_states) == 2, "Loop contains two states"

    tasklet_1: nodes.Tasklet = list(filter(lambda x: isinstance(x, nodes.Tasklet), loop_states[0].nodes()))[0]
    assert tasklet_1.label == "assign_1"
    tasklet_2: nodes.Tasklet = list(filter(lambda x: isinstance(x, nodes.Tasklet), loop_states[1].nodes()))[0]
    assert tasklet_2.label == "assign_2"


def test_create_loop_for_same_name() -> None:
    label = "same_label"
    loop_1 = tn.ForScope(
        loop=LoopRegion(
            label=label,
            loop_var="i",
            initialize_expr=CodeBlock("i = 0 "),
            condition_expr=CodeBlock("i < 3"),
            update_expr=CodeBlock("i = i+1"),
        ),
        children=[
            tn.TaskletNode(nodes.Tasklet("assign_1", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("A[1]")}),
        ],
    )
    loop_2 = tn.ForScope(
        loop=LoopRegion(
            label=label,
            loop_var="i",
            initialize_expr=CodeBlock("i = 0 "),
            condition_expr=CodeBlock("i < 3"),
            update_expr=CodeBlock("i = i+1"),
        ),
        children=[
            tn.TaskletNode(nodes.Tasklet("assign_2", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[1]")}),
        ],
    )
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[loop_1, loop_2],
    )
    sdfg = stree.as_sdfg(validate=True)

    assert len(list(filter(lambda sdfg: isinstance(sdfg, LoopRegion) and sdfg.label == label, sdfg.cfg_list))) == 1
    assert len(list(filter(lambda sdfg: isinstance(sdfg, LoopRegion) and sdfg.label != label, sdfg.cfg_list))) == 1


def test_create_loop_while() -> None:
    while_scope = tn.WhileScope(
        children=[
            tn.TaskletNode(nodes.Tasklet("assign_1", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("A[1]")}),
            tn.TaskletNode(nodes.Tasklet("assign_2", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[1]")}),
        ],
        loop=LoopRegion(
            label="my_while_loop",
            condition_expr=CodeBlock("A[1] > 5"),
        ),
    )

    stree = tn.ScheduleTreeRoot(name="tester", containers={"A": data.Array(dace.float64, [20])}, children=[while_scope])

    sdfg = stree.as_sdfg(validate=True)

    loops = list(filter(lambda x: isinstance(x, LoopRegion), sdfg.cfg_list))
    assert len(loops) == 1, "SDFG contains one LoopRegion"

    loop = loops[0]
    assert isinstance(loop, LoopRegion)
    assert loop.loop_variable == ""
    assert loop.init_statement == None
    assert loop.loop_condition == CodeBlock("A[1] > 5")
    assert loop.update_statement == None

    loop_states = list(filter(lambda x: isinstance(x, SDFGState), loop.nodes()))
    assert len(loop_states) == 2, "Loop contains two states"

    tasklet_1: nodes.Tasklet = list(filter(lambda x: isinstance(x, nodes.Tasklet), loop_states[0].nodes()))[0]
    assert tasklet_1.label == "assign_1"
    tasklet_2: nodes.Tasklet = list(filter(lambda x: isinstance(x, nodes.Tasklet), loop_states[1].nodes()))[0]
    assert tasklet_2.label == "assign_2"


def test_create_if_else():
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.IfScope(
                condition=CodeBlock("A[0] > 0"),
                children=[
                    tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out=1"), {}, {"out": dace.Memlet("A[1]")}),
                ],
            ),
            tn.ElseScope(
                children=[tn.TaskletNode(nodes.Tasklet("blub", {}, {"out"}, "out=2"), {}, {"out": dace.Memlet("A[1]")})]
            ),
        ],
    )

    sdfg = stree.as_sdfg(validate=True)

    blocks = list(filter(lambda x: isinstance(x, ConditionalBlock), sdfg.cfg_list))
    assert len(blocks) == 1, "SDFG contains one ConditionalBlock"

    block = blocks[0]
    assert isinstance(block, ConditionalBlock)
    assert len(block.branches) == 2, "Block contains two branches"

    if_branch = list(filter(lambda x: x[0] is not None, block.branches))[0]
    tasklets = list(filter(lambda x: isinstance(x, nodes.Tasklet), if_branch[1].nodes()[0].nodes()))
    assert if_branch[0] == CodeBlock("A[0] > 0"), "If branch has condition"
    assert tasklets[0].label == "bla", "If branch contains Tasklet('bla')"

    else_branch = list(filter(lambda x: x[0] is None, block.branches))[0]
    tasklets = list(filter(lambda x: isinstance(x, nodes.Tasklet), else_branch[1].nodes()[0].nodes()))
    assert else_branch[0] is None, "Else branch has no condition"
    assert tasklets[0].label == "blub", "Else branch contains Tasklet('blub')"


def test_create_if_elif_else() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.IfScope(
                condition=CodeBlock("A[0] > 0"),
                children=[
                    tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out=1"), {}, {"out": dace.Memlet("A[1]")}),
                ],
            ),
            tn.ElifScope(
                condition=CodeBlock("A[0] == 0"),
                children=[
                    tn.TaskletNode(nodes.Tasklet("blub", {}, {"out"}, "out=2"), {}, {"out": dace.Memlet("A[1]")}),
                ],
            ),
            tn.ElseScope(
                children=[tn.TaskletNode(nodes.Tasklet("test", {}, {"out"}, "out=3"), {}, {"out": dace.Memlet("A[1]")})]
            ),
        ],
    )

    sdfg = stree.as_sdfg(validate=True)

    blocks = list(filter(lambda x: isinstance(x, ConditionalBlock), sdfg.cfg_list))
    assert len(blocks) == 1, "SDFG contains one ConditionalBlock"

    block = blocks[0]
    assert isinstance(block, ConditionalBlock)
    assert len(block.branches) == 3, "Block contains three branches"


def test_cfg_list_complete() -> None:
    """Regions are added without updating the CFG list each time; the converted SDFG still lists every region once,
    with its position as its ID."""

    def assign(value: int) -> tn.TaskletNode:
        return tn.TaskletNode(
            nodes.Tasklet(f"assign_{value}", {}, {"out"}, f"out = {value}"), {}, {"out": dace.Memlet("A[i]")}
        )

    loop = LoopRegion(
        label="outer",
        loop_var="i",
        initialize_expr=CodeBlock("i = 0"),
        condition_expr=CodeBlock("i < 3"),
        update_expr=CodeBlock("i = i + 1"),
    )
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.ForScope(
                loop=loop,
                children=[
                    tn.IfScope(condition=CodeBlock("i > 0"), children=[assign(1)]),
                    tn.ElseScope(children=[assign(2)]),
                ],
            )
        ],
    )
    sdfg = stree.as_sdfg(validate=True, simplify=False)

    regions = list(sdfg.all_control_flow_regions(recursive=True))
    assert len(regions) == 5  # The SDFG, the loop, the conditional block and its two branches
    assert sdfg.cfg_list == regions
    assert [r.cfg_id for r in regions] == list(range(len(regions)))


def test_create_if_without_else() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.IfScope(
                condition=CodeBlock("A[0] > 0"),
                children=[
                    tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out=1"), {}, {"out": dace.Memlet("A[1]")}),
                ],
            ),
        ],
    )

    sdfg = stree.as_sdfg(validate=True)

    blocks = list(filter(lambda x: isinstance(x, ConditionalBlock), sdfg.cfg_list))
    assert len(blocks) == 1, "SDFG contains one ConditionalBlock"

    block = blocks[0]
    assert isinstance(block, ConditionalBlock)
    assert len(block.branches) == 1, "Block contains one branch"

    branch = list(filter(lambda x: x[0] is not None, block.branches))[0]
    tasklets = list(filter(lambda x: isinstance(x, nodes.Tasklet), branch[1].nodes()[0].nodes()))
    assert branch[0] == CodeBlock("A[0] > 0"), "Branch has condition"
    assert tasklets[0].label == "bla", "Branch contains Tasklet('bla')"


def test_create_map_scope_write() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("bla", "i", sbs.Range.from_string("0:20"))),
                children=[
                    tn.TaskletNode(nodes.Tasklet("assign_i", {}, {"out"}, "out = i"), {}, {"out": dace.Memlet("A[i]")})
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)

    states = list(sdfg.states())
    assert len(states) == 1
    assert [type(node) for node in states[0].nodes()] == [
        nodes.MapEntry,
        nodes.Tasklet,
        nodes.MapExit,
        nodes.AccessNode,
    ]


def test_create_map_scope_read() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("bla", "i", sbs.Range.from_string("0:20"))),
                children=[
                    tn.TaskletNode(
                        nodes.Tasklet("print_i", {"read"}, {}, "print(read)"), {"read": dace.Memlet("A[i]")}, {}
                    )
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(simplify=False, validate=True)
    sdfg.validate()


def test_create_map_scope_hello_world():
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("bla", "i", sbs.Range.from_string("0:2"))),
                children=[tn.TaskletNode(nodes.Tasklet("print_hi", {}, {}, "print('Hello world!')"), {}, {})],
            )
        ],
    )

    sdfg = stree.as_sdfg(simplify=False, validate=True)
    sdfg.validate()


def test_create_map_scope_read_after_write() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
            "B": data.Array(dace.float64, [20], transient=True),
        },
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("bla", "i", sbs.Range.from_string("0:20"))),
                children=[
                    tn.TaskletNode(nodes.Tasklet("write", {}, {"out"}, "out = i"), {}, {"out": dace.Memlet("B[i]")}),
                    tn.TaskletNode(
                        nodes.Tasklet("read", {"in_field"}, {"out_field"}, "out_field = in_field"),
                        {"in_field": dace.Memlet("B[i]")},
                        {"out_field": dace.Memlet("A[i]")},
                    ),
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    sdfg.validate()


def test_create_map_scope_write_after_read() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("bla", "i", sbs.Range.from_string("0:20"))),
                children=[
                    tn.TaskletNode(
                        nodes.Tasklet("read_write", {"read"}, {"write"}, "write = read+1"),
                        {"read": dace.Memlet("A[i]")},
                        {"write": dace.Memlet("A[i]")},
                    )
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    sdfg.validate()


def test_create_map_scope_copy() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
            "B": data.Array(dace.float64, [20]),
        },
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("bla", "i", sbs.Range.from_string("0:20"))),
                children=[
                    tn.TaskletNode(
                        nodes.Tasklet("copy", {"inp"}, {"out"}, "out = inp"),
                        {"inp": dace.Memlet("A[i]")},
                        {"out": dace.Memlet("B[i]")},
                    )
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    sdfg.validate()


def test_create_map_scope_double_memlet() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
            "B": data.Array(dace.float64, [20]),
        },
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("bla", "i", sbs.Range.from_string("0:10"))),
                children=[
                    tn.TaskletNode(
                        nodes.Tasklet("sum", {"first", "second"}, {"out"}, "out = first + second"),
                        {"first": dace.Memlet("A[i]"), "second": dace.Memlet("A[i+10]")},
                        {"out": dace.Memlet("B[i]")},
                    )
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    sdfg.validate()


def test_create_map_scope_write_in_two_tasklets() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
            "B": data.Array(dace.float32, [20]),
        },
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("bla", "i", sbs.Range.from_string("0:20"))),
                children=[
                    tn.TaskletNode(nodes.Tasklet("assign_i", {}, {"out"}, "out = i"), {}, {"out": dace.Memlet("A[i]")}),
                    tn.TaskletNode(nodes.Tasklet("assign_i", {}, {"out"}, "out = i"), {}, {"out": dace.Memlet("B[i]")}),
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    sdfg.validate()


def test_create_nested_map_scope() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("map_i", "i", sbs.Range.from_string("0:4"))),
                children=[
                    tn.MapScope(
                        node=nodes.MapEntry(nodes.Map("map_j", "j", sbs.Range.from_string("0:5"))),
                        children=[
                            tn.TaskletNode(
                                nodes.Tasklet("assign", {}, {"out"}, "out = i*5+j"),
                                {},
                                {"out": dace.Memlet("A[i*5+j]")},
                            )
                        ],
                    )
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    sdfg.validate()


def test_read_after_write_nested_SDFG() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float32, [60], transient=True),
            "B": data.Array(dace.float32, [60]),
            "tmp_condition": data.Scalar(dace.bool, transient=True),
        },
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("map_A", "i", sbs.Range.from_string("0:60"))),
                children=[
                    tn.TaskletNode(nodes.Tasklet("fill", {}, {"out"}, "out = 42.42"), {}, {"out": dace.Memlet("A[i]")})
                ],
            ),
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("map_i", "i", sbs.Range.from_string("0:2"))),
                children=[
                    tn.TaskletNode(
                        node=nodes.Tasklet("masklet", {"B0"}, {"out"}, "out = B0 < 0"),
                        in_memlets={"B0": dace.Memlet("B[0]")},
                        out_memlets={"out": dace.Memlet("tmp_condition[0]")},
                    ),
                    tn.IfScope(
                        condition=CodeBlock("tmp_condition"),
                        children=[
                            tn.TaskletNode(
                                nodes.Tasklet("assign", {}, {"out"}, "out = 0"),
                                {},
                                {"out": dace.Memlet("B[0]")},
                            )
                        ],
                    ),
                    tn.MapScope(
                        node=nodes.MapEntry(nodes.Map("map_j", "j", sbs.Range.from_string("0:10"))),
                        children=[
                            tn.TaskletNode(
                                nodes.Tasklet("assign", {}, {"out"}, "out = 1.0"),
                                {},
                                {"out": dace.Memlet("A[i*15+j*3]")},
                            )
                        ],
                    ),
                    tn.MapScope(
                        node=nodes.MapEntry(nodes.Map("map_k", "k", sbs.Range.from_string("10:20"))),
                        children=[
                            tn.TaskletNode(
                                nodes.Tasklet("assign", {"read"}, {"out"}, "out = read"),
                                {"read": dace.Memlet("A[k]")},
                                {"out": dace.Memlet("B[k]")},
                            )
                        ],
                    ),
                ],
            ),
        ],
    )

    sdfg = stree.as_sdfg(validate=True, simplify=True)

    # Make sure we keep the initialization of A = 42.42
    assert (
        len(
            list(
                filter(
                    lambda node: isinstance(node, nodes.Tasklet) and node.label == "fill",
                    [node for node, _ in sdfg.all_nodes_recursive()],
                )
            )
        )
        == 1
    )

    # Ensure that A isn't transient in the nested SDFG
    nested_sdfg: dace.SDFG = list(filter(lambda node: node.label == "nested_sdfg", sdfg.cfg_list))[0]
    assert not nested_sdfg.arrays["A"].transient

    # Ensure that `tmp_condition` is a boolean symbol inside the nested SDFG
    tmp_condition = nested_sdfg.symbols.get("tmp_condition", None)
    assert tmp_condition == dace.bool


def test_double_map_with_for_loop() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [60])},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("map_i", "i", sbs.Range.from_string("0:4"))),
                children=[
                    tn.MapScope(
                        node=nodes.MapEntry(nodes.Map("map_j", "j", sbs.Range.from_string("0:5"))),
                        children=[
                            tn.ForScope(
                                loop=LoopRegion(
                                    label="loop_k",
                                    loop_var="k",
                                    initialize_expr=CodeBlock("k = 0 "),
                                    condition_expr=CodeBlock("k < 3"),
                                    update_expr=CodeBlock("k = k+1"),
                                ),
                                children=[
                                    tn.TaskletNode(
                                        nodes.Tasklet("assign", {}, {"out"}, "out = 1.0"),
                                        {},
                                        {"out": dace.Memlet("A[i*15+j*3+k]")},
                                    )
                                ],
                            ),
                        ],
                    )
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    assert sdfg.is_valid()


def test_triple_map_flat_if() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [60])},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("map_i", "i", sbs.Range.from_string("0:4"))),
                children=[
                    tn.MapScope(
                        node=nodes.MapEntry(nodes.Map("map_j", "j", sbs.Range.from_string("0:5"))),
                        children=[
                            tn.MapScope(
                                node=nodes.MapEntry(nodes.Map("map_k", "k", sbs.Range.from_string("0:3"))),
                                children=[
                                    tn.IfScope(
                                        condition=CodeBlock("A[0] > 0"),
                                        children=[
                                            tn.TaskletNode(
                                                nodes.Tasklet("assign", {}, {"out"}, "out = 1"),
                                                {},
                                                {"out": dace.Memlet("A[i*15+j*3+k]")},
                                            )
                                        ],
                                    ),
                                    tn.ElseScope(
                                        children=[
                                            tn.TaskletNode(
                                                nodes.Tasklet("assign", {}, {"out"}, "out = 2"),
                                                {},
                                                {"out": dace.Memlet("A[i*15+j*3+k]")},
                                            )
                                        ],
                                    ),
                                ],
                            )
                        ],
                    )
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    sdfg.validate()


def test_triple_map_nested_if() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [60])},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("map_i", "i", sbs.Range.from_string("0:4"))),
                children=[
                    tn.MapScope(
                        node=nodes.MapEntry(nodes.Map("map_j", "j", sbs.Range.from_string("0:5"))),
                        children=[
                            tn.MapScope(
                                node=nodes.MapEntry(nodes.Map("map_k", "k", sbs.Range.from_string("0:3"))),
                                children=[
                                    tn.IfScope(
                                        condition=CodeBlock("A[0] > 0"),
                                        children=[
                                            tn.TaskletNode(
                                                nodes.Tasklet("assign", {}, {"out"}, "out = 1"),
                                                {},
                                                {"out": dace.Memlet("A[i*15+j*3+k]")},
                                            )
                                        ],
                                    ),
                                    tn.ElseScope(
                                        children=[
                                            tn.IfScope(
                                                condition=CodeBlock("A[1] > 0"),
                                                children=[
                                                    tn.TaskletNode(
                                                        nodes.Tasklet("assign", {}, {"out"}, "out = 2"),
                                                        {},
                                                        {"out": dace.Memlet("A[i*15+j*3+k]")},
                                                    )
                                                ],
                                            ),
                                            tn.ElseScope(
                                                children=[
                                                    tn.TaskletNode(
                                                        nodes.Tasklet("assign", {}, {"out"}, "out = 3"),
                                                        {},
                                                        {"out": dace.Memlet("A[i*15+j*3+k]")},
                                                    )
                                                ],
                                            ),
                                        ],
                                    ),
                                ],
                            )
                        ],
                    )
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    sdfg.validate()


def test_triple_map_if_condition_outside() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [60]),
            "tmp": data.Scalar(dace.float64, transient=True),
        },
        children=[
            tn.TaskletNode(
                nodes.Tasklet("assign", {"read"}, {"out"}, "out = read"),
                {"read": dace.Memlet("A[1]")},
                {"out": dace.Memlet("tmp[0]")},
            ),
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("map_i", "i", sbs.Range.from_string("0:4"))),
                children=[
                    tn.MapScope(
                        node=nodes.MapEntry(nodes.Map("map_j", "j", sbs.Range.from_string("0:5"))),
                        children=[
                            tn.MapScope(
                                node=nodes.MapEntry(nodes.Map("map_k", "k", sbs.Range.from_string("0:3"))),
                                children=[
                                    tn.IfScope(
                                        condition=CodeBlock("tmp + 1 > 0"),
                                        children=[
                                            tn.TaskletNode(
                                                nodes.Tasklet("assign", {}, {"out"}, "out = 1"),
                                                {},
                                                {"out": dace.Memlet("A[i*15+j*3+k]")},
                                            )
                                        ],
                                    ),
                                    tn.ElseScope(
                                        children=[
                                            tn.TaskletNode(
                                                nodes.Tasklet("assign", {}, {"out"}, "out = 2"),
                                                {},
                                                {"out": dace.Memlet("A[i*15+j*3+k]")},
                                            )
                                        ],
                                    ),
                                ],
                            )
                        ],
                    )
                ],
            ),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False, validate=True)
    sdfg.compile()


def test_create_nested_map_scope_multi_read() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20]), "B": data.Array(dace.float64, [10])},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("bla", "i", sbs.Range.from_string("0:2"))),
                children=[
                    tn.MapScope(
                        node=nodes.MapEntry(nodes.Map("blub", "j", sbs.Range.from_string("0:5"))),
                        children=[
                            tn.TaskletNode(
                                nodes.Tasklet("asdf", {"a_1", "a_2"}, {"out"}, "out = a_1 + a_2"),
                                {
                                    "a_1": dace.Memlet("A[i*5+j]"),
                                    "a_2": dace.Memlet("A[10+i*5+j]"),
                                },
                                {"out": dace.Memlet("B[i*5+j]")},
                            )
                        ],
                    )
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    sdfg.validate()


def test_map_with_state_boundary_inside() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("bla", "i", sbs.Range.from_string("0:20"))),
                children=[
                    tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out = i"), {}, {"out": dace.Memlet("A[1]")}),
                    tn.TaskletNode(nodes.Tasklet("bla2", {}, {"out"}, "out = 2*i"), {}, {"out": dace.Memlet("A[1]")}),
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(validate=True)
    sdfg.validate()


def test_map_calculate_temporary_in_two_loops() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20]), "tmp": data.Array(dace.float64, [20], transient=True)},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("first_half", "i", sbs.Range.from_string("0:10"))),
                children=[
                    tn.TaskletNode(
                        nodes.Tasklet("beginning", {}, {"out"}, "out = i"), {}, {"out": dace.Memlet("tmp[i]")}
                    )
                ],
            ),
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("second_half", "i", sbs.Range.from_string("10:20"))),
                children=[
                    tn.TaskletNode(nodes.Tasklet("end", {}, {"out"}, "out = i"), {}, {"out": dace.Memlet("tmp[i]")})
                ],
            ),
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("read_tmp", "i", sbs.Range.from_string("0:20"))),
                children=[
                    tn.TaskletNode(
                        nodes.Tasklet("read_temp", {"read"}, {"out"}, "out = read + 1"),
                        {"read": dace.Memlet("tmp[i]")},
                        {"out": dace.Memlet("A[i]")},
                    )
                ],
            ),
        ],
    )

    sdfg = stree.as_sdfg(simplify=True, validate=True)

    assert [node.name for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.Tasklet)] == [
        "beginning",
        "end",
        "read_temp",
    ]


def test_edge_assignment_read_after_write() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={},
        children=[
            tn.AssignNode("my_condition", CodeBlock("True"), dace.InterstateEdge()),
            tn.AssignNode("condition", CodeBlock("my_condition"), dace.InterstateEdge()),
            tn.StateBoundaryNode(),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False, validate=True)

    assert [node.name for node in sdfg.nodes()] == ["tree_root", "state_boundary", "state_boundary_0"]
    assert [edge.data.assignments for edge in sdfg.edges()] == [{"my_condition": "True"}, {"condition": "my_condition"}]


def test_assign_nodes_force_state_transition() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        children=[
            tn.AssignNode("mySymbol", CodeBlock("1"), dace.InterstateEdge()),
            tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out = mySymbol"), {}, {"out": dace.Memlet("A[1]")}),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [type(child) for child in stree.children] == [tn.AssignNode, tn.StateBoundaryNode, tn.TaskletNode]


def test_assign_nodes_multiple_force_one_transition() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        children=[
            tn.AssignNode("mySymbol", CodeBlock("1"), dace.InterstateEdge()),
            tn.AssignNode("myOtherSymbol", CodeBlock("2"), dace.InterstateEdge()),
            tn.TaskletNode(
                nodes.Tasklet("bla", {}, {"out"}, "out = mySymbol + myOtherSymbol"), {}, {"out": dace.Memlet("A[1]")}
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [type(child) for child in stree.children] == [
        tn.AssignNode,
        tn.AssignNode,
        tn.StateBoundaryNode,
        tn.TaskletNode,
    ]


def test_assign_nodes_avoid_duplicate_boundaries() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        children=[
            tn.AssignNode("mySymbol", CodeBlock("1"), dace.InterstateEdge()),
            tn.StateBoundaryNode(),
            tn.TaskletNode(
                nodes.Tasklet("bla", {}, {"out"}, "out = mySymbol + myOtherSymbol"), {}, {"out": dace.Memlet("A[1]")}
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [type(child) for child in stree.children] == [tn.AssignNode, tn.StateBoundaryNode, tn.TaskletNode]


def test_create_view_read():
    import numpy as np

    source_desc = data.Array(dace.float64, [20])
    view_desc = data.ArrayView(dace.float64, [4], transient=True)
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": source_desc,
            "b": view_desc,
            "B": data.Array(dace.float64, [4]),
        },
        children=[
            tn.ViewNode(
                target="b", source="A", memlet=dace.Memlet("A[1:5]"), src_desc=source_desc, view_desc=view_desc
            ),
            tn.TaskletNode(
                nodes.Tasklet("bla", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("b[0]")},
                {"out": dace.Memlet("B[0]")},
            ),
        ],
    )

    sdfg = stree.as_sdfg()
    A = np.random.rand(20)
    B = np.zeros(4)
    sdfg(A=A, B=B)
    assert B[0] == A[1] + 1


def test_create_refset():
    import numpy as np

    source_desc = data.Array(dace.float64, [20])
    ref_desc = data.Reference.view(data.Array(dace.float64, [4]))
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": source_desc,
            "ref": ref_desc,
            "B": data.Array(dace.float64, [4]),
        },
        children=[
            tn.RefSetNode(target="ref", memlet=dace.Memlet("A[1:5]"), src_desc=source_desc, ref_desc=ref_desc),
            tn.TaskletNode(
                nodes.Tasklet("bla", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("ref[0]")},
                {"out": dace.Memlet("B[0]")},
            ),
        ],
    )

    sdfg = stree.as_sdfg()
    A = np.random.rand(20)
    B = np.zeros(4)
    sdfg(A=A, B=B)
    assert B[0] == A[1] + 1


def test_multiple_copy_nodes() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [20]),
        },
        children=[
            tn.CopyNode("A", dace.Memlet("A[0] -> [10]")),
            tn.CopyNode("A", dace.Memlet("A[1] -> [11]")),
            tn.CopyNode("A", dace.Memlet("A[2] -> [12]")),
        ],
    )

    sdfg = stree.as_sdfg(validate=True)

    states = list(sdfg.states())
    assert len(states) == 1, "expect one state"

    nodes = states[0].nodes()
    assert len(nodes) == 4, "expect four access nodes"
    for node in nodes:
        assert isinstance(node, dace.nodes.AccessNode)
        assert node.data == "A"


def _view_node(target: str, memlet: str, source_desc: data.Data, shape: list[int]) -> tn.ViewNode:
    """
    Creates a view node of the given shape that views the subset described by ``memlet``.
    """
    view_memlet = dace.Memlet(memlet)
    return tn.ViewNode(
        target=target,
        source=view_memlet.data,
        memlet=view_memlet,
        src_desc=source_desc,
        view_desc=data.ArrayView(source_desc.dtype, shape, transient=True),
    )


def test_state_boundaries_view_alias() -> None:
    A = data.Array(dace.float64, [20])
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": A, "B": data.ArrayView(dace.float64, [10], transient=True)},
        children=[
            _view_node("B", "A[5:15]", A, [10]),
            tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("B[0]")}),
            tn.TaskletNode(nodes.Tasklet("bla2", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[5]")}),
        ],
    )

    # The view itself does not write, but the write to A aliases the write to B
    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert [tn.ViewNode, tn.TaskletNode, tn.StateBoundaryNode, tn.TaskletNode] == [type(n) for n in stree.children]


def test_create_view() -> None:
    A = data.Array(dace.float64, [20])
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": A,
            "B": data.ArrayView(dace.float64, [10], transient=True),
            "C": data.Array(dace.float64, [1]),
        },
        children=[
            _view_node("B", "A[5:15]", A, [10]),
            tn.TaskletNode(nodes.Tasklet("write", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("B[1]")}),
            tn.TaskletNode(
                nodes.Tasklet("read", {"inp"}, {"out"}, "out = inp + 1"),
                {"inp": dace.Memlet("B[1]")},
                {"out": dace.Memlet("C[0]")},
            ),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False)

    state = sdfg.start_block
    views = [n for n in state.data_nodes() if n.data == "B"]
    assert len(views) == 2
    for view in views:
        view_edge = sdutils.get_view_edge(state, view)
        assert view_edge is not None
        assert view_edge.data.data == "A"
        assert "views" in (view_edge.src_conn, view_edge.dst_conn)

    a = np.random.rand(20)
    c = np.random.rand(1)
    sdfg(A=a, C=c)
    assert a[6] == 1
    assert c[0] == 2


def test_create_view_in_map_with_state_boundary() -> None:
    A = data.Array(dace.float64, [30])
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": A,
            "B": data.ArrayView(dace.float64, [20], transient=True),
            "x": data.Array(dace.float64, [20]),
        },
        children=[
            _view_node("B", "A[5:25]", A, [20]),
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("map_i", "i", sbs.Range.from_string("0:20"))),
                children=[
                    tn.TaskletNode(nodes.Tasklet("first", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("B[i]")}),
                    tn.TaskletNode(nodes.Tasklet("second", {}, {"out"}, "out = i"), {}, {"out": dace.Memlet("B[i]")}),
                    tn.TaskletNode(
                        nodes.Tasklet("read", {"inp"}, {"out"}, "out = inp + 1"),
                        {"inp": dace.Memlet("B[i]")},
                        {"out": dace.Memlet("x[i]")},
                    ),
                ],
            ),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False)

    # The write-after-write in the map body is placed into a nested SDFG, in which the view is re-created
    nsdfgs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)]
    assert len(nsdfgs) == 1
    assert isinstance(nsdfgs[0].sdfg.arrays["B"], data.View)
    assert "B" not in nsdfgs[0].in_connectors and "B" not in nsdfgs[0].out_connectors

    a = np.random.rand(30)
    x = np.random.rand(20)
    expected = a.copy()
    expected[5:25] = np.arange(20)
    sdfg(A=a, x=x)
    assert np.allclose(a, expected)
    assert np.allclose(x, np.arange(20) + 1)


def test_create_dynamic_map_range() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "bounds": data.Array(dace.int64, [2]),
            "A": data.Array(dace.float64, [20]),
        },
        children=[
            tn.DynScopeCopyNode("begin", dace.Memlet("bounds[0]")),
            tn.DynScopeCopyNode("end", dace.Memlet("bounds[1]")),
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("map_i", "i", sbs.Range.from_string("begin:end"))),
                children=[
                    tn.TaskletNode(nodes.Tasklet("assign", {}, {"out"}, "out = i"), {}, {"out": dace.Memlet("A[i]")})
                ],
            ),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False)

    map_entry = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert {"begin", "end"} <= set(map_entry.in_connectors.keys())

    a = np.zeros(20)
    sdfg(bounds=np.array([3, 7], dtype=np.int64), A=a)
    expected = np.zeros(20)
    expected[3:7] = np.arange(3, 7)
    assert np.allclose(a, expected)


@pytest.mark.parametrize("control_block", ("break", "continue"))
def test_create_loop_control_block(control_block: str) -> None:
    control_node = tn.BreakNode() if control_block == "break" else tn.ContinueNode()
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [10])},
        symbols={"i": dace.int64},
        children=[
            tn.ForScope(
                loop=LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1"),
                children=[
                    tn.IfScope(condition=CodeBlock("i == 5"), children=[control_node]),
                    tn.TaskletNode(
                        nodes.Tasklet("increment", {"inp"}, {"out"}, "out = inp + 1"),
                        {"inp": dace.Memlet("A[i]")},
                        {"out": dace.Memlet("A[i]")},
                    ),
                ],
            )
        ],
    )

    sdfg = stree.as_sdfg(simplify=False)

    block_type = BreakBlock if control_block == "break" else ContinueBlock
    assert any(isinstance(n, block_type) for n, _ in sdfg.all_nodes_recursive())

    a = np.zeros(10)
    sdfg(A=a)
    expected = np.ones(10)
    if control_block == "break":
        expected[5:] = 0
    else:
        expected[5] = 0
    assert np.allclose(a, expected)


@pytest.mark.parametrize("value", (7, 3, -1))
def test_create_if_elif_else_values(value: int) -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [1])},
        symbols={"n": dace.int64},
        children=[
            tn.IfScope(
                condition=CodeBlock("n > 5"),
                children=[
                    tn.TaskletNode(nodes.Tasklet("first", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("A[0]")})
                ],
            ),
            tn.ElifScope(
                condition=CodeBlock("n > 2"),
                children=[
                    tn.TaskletNode(nodes.Tasklet("second", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[0]")})
                ],
            ),
            tn.ElseScope(
                children=[
                    tn.TaskletNode(nodes.Tasklet("third", {}, {"out"}, "out = 3"), {}, {"out": dace.Memlet("A[0]")})
                ]
            ),
        ],
    )

    sdfg = stree.as_sdfg()

    a = np.zeros(1)
    sdfg(A=a, n=value)
    assert a[0] == {7: 1, 3: 2, -1: 3}[value]


def _write_node(value: str, memlet: str) -> tn.TaskletNode:
    """
    Creates a tasklet node that writes ``value`` to the given memlet.
    """
    return tn.TaskletNode(nodes.Tasklet("write", {}, {"out"}, f"out = {value}"), {}, {"out": dace.Memlet(memlet)})


def _node_types(sdfg: dace.SDFG) -> set[type]:
    """
    Returns the types of all nodes and control flow blocks in the SDFG and its nested SDFGs.
    """
    return {type(n) for n, _ in sdfg.all_nodes_recursive()}


def test_goto_exit_in_loop() -> None:
    # The exit cannot be restructured out of the loop, so it becomes a return block
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [10]),
            "B": data.Array(dace.float64, [1]),
        },
        symbols={"i": dace.int64},
        children=[
            tn.ForScope(
                loop=LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1"),
                children=[
                    tn.IfScope(condition=CodeBlock("i == 5"), children=[tn.GotoNode(target=None)]),
                    _write_node("i", "A[i]"),
                ],
            ),
            _write_node("1", "B[0]"),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False)
    assert ReturnBlock in _node_types(sdfg)

    a = np.zeros(10)
    b = np.zeros(1)
    sdfg(A=a, B=b)
    assert np.allclose(a, [0, 1, 2, 3, 4, 0, 0, 0, 0, 0])
    assert b[0] == 0


@pytest.mark.parametrize("value", (10, 0))
def test_forward_goto_structured(value: int) -> None:
    # The statements after the if/else chain only run in the else branch, and the write after the goto is unreachable
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [3])},
        symbols={"n": dace.int64},
        children=[
            tn.IfScope(
                condition=CodeBlock("n > 5"),
                children=[_write_node("1", "A[0]"), tn.GotoNode(target="end"), _write_node("99", "A[0]")],
            ),
            tn.ElseScope(children=[_write_node("2", "A[0]")]),
            _write_node("3", "A[1]"),
            tn.StateLabel(state="end"),
            _write_node("4", "A[2]"),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False)
    node_types = _node_types(sdfg)
    assert ReturnBlock not in node_types
    assert nodes.NestedSDFG not in node_types
    assert not any(isinstance(n, nodes.Tasklet) and "99" in n.code.as_string for n, _ in sdfg.all_nodes_recursive())

    a = np.zeros(3)
    sdfg(A=a, n=value)
    assert np.allclose(a, [1, 0, 4] if value > 5 else [2, 3, 4])


def test_forward_goto_at_sdfg_end() -> None:
    # Jumping to the end of the program is equivalent to returning
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [10])},
        symbols={"i": dace.int64},
        children=[
            tn.ForScope(
                loop=LoopRegion("loop", "i < 10", "i", "i = 0", "i = i + 1"),
                children=[
                    tn.IfScope(condition=CodeBlock("i == 3"), children=[tn.GotoNode(target="end")]),
                    _write_node("i", "A[i]"),
                ],
            ),
            tn.StateLabel(state="end"),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False)
    node_types = _node_types(sdfg)
    assert ReturnBlock in node_types
    assert nodes.NestedSDFG not in node_types

    a = np.zeros(10)
    sdfg(A=a)
    assert np.allclose(a, [0, 1, 2, 0, 0, 0, 0, 0, 0, 0])


@pytest.mark.parametrize("value", (10, 3, 0))
def test_forward_goto_nested_sdfg(value: int) -> None:
    # Two branches fall through to the statements after the chain, which would have to be duplicated. Instead, the
    # statements up to the label are nested, and the goto returns from the nested SDFG.
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [3])},
        symbols={"n": dace.int64},
        children=[
            tn.IfScope(condition=CodeBlock("n > 5"), children=[tn.GotoNode(target="end")]),
            tn.ElifScope(condition=CodeBlock("n > 2"), children=[_write_node("2", "A[0]")]),
            _write_node("3", "A[1]"),
            tn.StateLabel(state="end"),
            _write_node("4", "A[2]"),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False)
    nested = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)]
    assert len(nested) == 1
    assert any(isinstance(block, ReturnBlock) for block in nested[0].sdfg.all_control_flow_blocks(recursive=True))

    a = np.zeros(3)
    sdfg(A=a, n=value)
    assert np.allclose(a, {10: [0, 0, 4], 3: [2, 3, 4], 0: [0, 3, 4]}[value])


@pytest.mark.parametrize("target", ("missing", "backward"))
def test_invalid_goto(target: str) -> None:
    children = [_write_node("1", "A[0]"), tn.GotoNode(target=target)]
    if target == "backward":
        children.insert(0, tn.StateLabel(state="backward"))
    stree = tn.ScheduleTreeRoot(name="tester", containers={"A": data.Array(dace.float64, [1])}, children=children)

    with pytest.raises(ValueError):
        stree.as_sdfg(simplify=False)


def test_gblock_goto_loop() -> None:
    # A loop written with forward and backward gotos, with assignments on transitions
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={
            "A": data.Array(dace.float64, [10]),
            "B": data.Array(dace.float64, [1]),
        },
        symbols={"i": dace.int64},
        children=[
            tn.GBlock(
                children=[
                    tn.StateLabel(state="start"),
                    tn.AssignNode("i", CodeBlock("0"), dace.InterstateEdge(assignments={"i": "0"})),
                    tn.GotoNode(target="check"),
                    tn.StateLabel(state="check"),
                    tn.StateIfScope(condition=CodeBlock("i >= 5"), children=[tn.GotoNode(target="done")]),
                    _write_node("i", "A[i]"),
                    tn.AssignNode("i", CodeBlock("i + 1"), dace.InterstateEdge(assignments={"i": "i + 1"})),
                    tn.GotoNode(target="check"),
                    tn.StateLabel(state="done"),
                    _write_node("1", "B[0]"),
                ]
            ),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False)
    assert UnstructuredControlFlow in _node_types(sdfg)

    a = np.zeros(10)
    b = np.zeros(1)
    sdfg(A=a, B=b)
    assert np.allclose(a, [0, 1, 2, 3, 4, 0, 0, 0, 0, 0])
    assert b[0] == 1


@pytest.mark.parametrize("value", (7, 3, 0))
def test_gblock_conditional_gotos(value: int) -> None:
    # Two conditional gotos out of one segment, followed by statements that only run if neither is taken. Falling off
    # the end of a segment exits the general block.
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [2])},
        symbols={"n": dace.int64},
        children=[
            tn.GBlock(
                children=[
                    tn.StateLabel(state="entry"),
                    tn.StateIfScope(condition=CodeBlock("n > 5"), children=[tn.GotoNode(target="big")]),
                    tn.StateIfScope(condition=CodeBlock("n > 2"), children=[tn.GotoNode(target="medium")]),
                    _write_node("3", "A[0]"),
                    tn.StateLabel(state="big"),
                    _write_node("1", "A[0]"),
                    tn.StateLabel(state="medium"),
                    _write_node("2", "A[0]"),
                ]
            ),
            tn.TaskletNode(
                nodes.Tasklet("after", {"inp"}, {"out"}, "out = inp + 10"),
                {"inp": dace.Memlet("A[0]")},
                {"out": dace.Memlet("A[1]")},
            ),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False)

    a = np.zeros(2)
    sdfg(A=a, n=value)
    expected = {7: 1, 3: 2, 0: 3}[value]
    assert np.allclose(a, [expected, expected + 10])


def test_gblock_goto_to_loop() -> None:
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [10])},
        symbols={"i": dace.int64},
        children=[
            tn.GBlock(
                children=[
                    tn.StateLabel(state="entry"),
                    tn.GotoNode(target="loop"),
                    tn.StateLabel(state="unreachable"),
                    _write_node("99", "A[9]"),
                    tn.StateLabel(state="loop"),
                    tn.ForScope(
                        loop=LoopRegion("loop", "i < 5", "i", "i = 0", "i = i + 1"), children=[_write_node("i", "A[i]")]
                    ),
                ]
            ),
        ],
    )

    sdfg = stree.as_sdfg(simplify=False)

    a = np.zeros(10)
    sdfg(A=a)
    assert np.allclose(a, [0, 1, 2, 3, 4, 0, 0, 0, 0, 0])


def test_state_boundaries_read_modify_write() -> None:
    # A node that reads and writes the same data does not race with itself
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.MapScope(
                node=nodes.MapEntry(nodes.Map("map_i", "i", sbs.Range.from_string("0:20"))),
                children=[
                    tn.TaskletNode(
                        nodes.Tasklet("increment", {"inp"}, {"out"}, "out = inp + 1"),
                        {"inp": dace.Memlet("A[i]")},
                        {"out": dace.Memlet("A[i]")},
                    )
                ],
            ),
        ],
    )

    stree = t2s._insert_state_boundaries_to_tree(stree)
    assert not any(isinstance(n, tn.StateBoundaryNode) for n in stree.preorder_traversal())

    sdfg = stree.as_sdfg(simplify=False)
    assert nodes.NestedSDFG not in _node_types(sdfg)
    a = np.random.rand(20)
    expected = a + 1
    sdfg(A=a)
    assert np.allclose(a, expected)


@pytest.mark.parametrize("scope", ("if", "elif", "else", "loop"))
def test_trailing_assignment_in_body(scope: str) -> None:
    # Assignments at the end of a body are performed in that body, even without a state boundary after them
    assign = tn.AssignNode("k", CodeBlock("k + 10"), dace.InterstateEdge(assignments={"k": "k + 10"}))
    if scope == "loop":
        body = [tn.ForScope(loop=LoopRegion("loop", "i < 3", "i", "i = 0", "i = i + 1"), children=[assign])]
    else:
        conditions = {"if": ("n > 5", "n > 2"), "elif": ("n > 50", "n > 2"), "else": ("n > 50", "n > 20")}[scope]
        branches = [[], [], []]
        branches[("if", "elif", "else").index(scope)] = [assign]
        body = [
            tn.IfScope(condition=CodeBlock(conditions[0]), children=branches[0]),
            tn.ElifScope(condition=CodeBlock(conditions[1]), children=branches[1]),
            tn.ElseScope(children=branches[2]),
        ]
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [1])},
        symbols={"i": dace.int64, "k": dace.int64, "n": dace.int64},
        children=[
            tn.AssignNode("k", CodeBlock("0"), dace.InterstateEdge(assignments={"k": "0"})),
            tn.StateBoundaryNode(),
            *body,
            tn.StateBoundaryNode(True),
            _write_node("k", "A[0]"),
        ],
    )

    # Convert without inserting state boundaries after assignments
    sdfg = dace.SDFG("tester")
    sdfg._arrays.update(copy.deepcopy(stree.containers))
    sdfg.symbols.update(stree.symbols)
    t2s._StreeToSDFG().visit(stree, sdfg=sdfg)
    sdfg.validate()

    # With n=10, the body with the assignment is executed. With n=1, only the else branch is.
    for n, expected in ((10, 10), (1, 10 if scope == "else" else 0)):
        a = np.zeros(1)
        sdfg(A=a, n=n)
        assert a[0] == (30 if scope == "loop" else expected)


@pytest.mark.parametrize("in_place", (False, True))
def test_from_schedule_tree_in_place(in_place: bool) -> None:
    # A write-after-write makes the conversion insert a state boundary into the tree
    stree = tn.ScheduleTreeRoot(
        name="tester",
        containers={"A": data.Array(dace.float64, [20])},
        children=[
            tn.TaskletNode(nodes.Tasklet("bla", {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet("A[1]")}),
            tn.TaskletNode(nodes.Tasklet("bla2", {}, {"out"}, "out = 2"), {}, {"out": dace.Memlet("A[1]")}),
        ],
    )
    before = stree.as_string()
    children = list(stree.children)

    sdfg = stree.as_sdfg(simplify=False, in_place=in_place)
    sdfg.validate()

    if in_place:
        assert any(isinstance(n, tn.StateBoundaryNode) for n in stree.children)
    else:
        assert stree.as_string() == before
        assert len(stree.children) == len(children)
        assert all(a is b for a, b in zip(stree.children, children))


def test_sibling_maps_without_inputs():
    """Every map without inputs is connected to the map around it, not only the first one."""

    def write(name: str) -> tn.MapScope:
        tasklet = tn.TaskletNode(nodes.Tasklet(name, {}, {"out"}, "out = 1"), {}, {"out": dace.Memlet(f"{name}[i, j]")})
        entry = nodes.MapEntry(nodes.Map(name, ["j"], sbs.Range([(0, 9, 1)])))
        return tn.MapScope(node=entry, children=[tasklet])

    outer = nodes.MapEntry(nodes.Map("outer", ["i"], sbs.Range([(0, 9, 1)])))
    stree = tn.ScheduleTreeRoot(
        name="sibling_maps",
        containers={name: data.Array(dace.float64, [10, 10]) for name in ("A", "B")},
        children=[tn.MapScope(node=outer, children=[write("A"), write("B")])],
    )
    sdfg = stree.as_sdfg()
    A, B = np.zeros((10, 10)), np.zeros((10, 10))
    sdfg(A=A, B=B)
    assert np.all(A == 1) and np.all(B == 1)


def test_copy_through_map():
    """A copy between two containers outside of a map does not connect the entry of the map to its exit."""
    copy_node = tn.CopyNode(target="B", memlet=dace.Memlet(data="A", subset="4:9", other_subset="5*i:5*i + 5"))
    entry = nodes.MapEntry(nodes.Map("copy", ["i"], sbs.Range([(0, 1, 1)])))
    stree = tn.ScheduleTreeRoot(
        name="copy_through_map",
        containers={name: data.Array(dace.float64, [10]) for name in ("A", "B")},
        children=[tn.MapScope(node=entry, children=[copy_node])],
    )
    sdfg = stree.as_sdfg()
    A, B = np.random.rand(10), np.zeros(10)
    sdfg(A=A, B=B)
    assert np.array_equal(B, np.concatenate([A[4:9], A[4:9]]))


def _assignment(target: str, code: str, inputs: dict[str, dace.Memlet] | None = None) -> tn.TaskletNode:
    """A tasklet that writes the element ``target``."""
    inputs = inputs or {}
    return tn.TaskletNode(
        nodes.Tasklet("assign", set(inputs), {"out"}, f"out = {code}"), inputs, {"out": dace.Memlet(target)}
    )


def _map(param: str, size: int | str, children: list[tn.ScheduleTreeNode]) -> tn.MapScope:
    entry = nodes.MapEntry(nodes.Map(f"map_{param}", [param], sbs.Range.from_string(f"0:{size}")))
    return tn.MapScope(node=entry, children=children)


def test_view_in_condition():
    """Conditions are evaluated between states, where views are not bound, and read the viewed container."""
    A = data.Array(dace.int64, [4, 4])
    row, last = (data.ArrayView(dace.int64, [size], transient=True) for size in (4, 2))
    stree = tn.ScheduleTreeRoot(
        name="view_in_condition",
        containers={"A": A, "row": row, "last": last, "B": data.Array(dace.int64, [1])},
        children=[
            tn.ViewNode(target="row", source="A", memlet=dace.Memlet("A[1, 0:4]"), src_desc=A, view_desc=row),
            tn.ViewNode(target="last", source="row", memlet=dace.Memlet("row[2:4]"), src_desc=row, view_desc=last),
            tn.IfScope(condition=CodeBlock("last[1] > 5"), children=[_assignment("B[0]", "1")]),
            tn.ElseScope(children=[_assignment("B[0]", "2")]),
        ],
    )
    sdfg = stree.as_sdfg()
    for value, expected in ((9, 1), (3, 2)):
        A, B = np.zeros((4, 4), dtype=np.int64), np.zeros(1, dtype=np.int64)
        A[1, 3] = value
        sdfg(A=A, B=B)
        assert B[0] == expected


def test_multiple_writes_to_container_in_map():
    """Every write of a map body leaves the map on its own, instead of as a copy of the container onto itself."""
    N = dace.symbol("N")
    stree = tn.ScheduleTreeRoot(
        name="multiple_writes",
        containers={"A": data.Array(dace.int64, [N, 3])},
        symbols={"N": dace.int64},
        children=[_map("i", "N", [_assignment(f"A[i, {j}]", f"i + {j}") for j in range(3)])],
    )
    sdfg = stree.as_sdfg()
    exits = [(state, node) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapExit)]
    assert all(isinstance(e.src, nodes.Tasklet) for state, node in exits for e in state.in_edges(node))
    A = np.zeros((50, 3), dtype=np.int64)
    sdfg(A=A, N=50)
    assert np.array_equal(A, np.arange(50)[:, None] + np.arange(3))


def test_buffer_written_by_inner_map_is_local_to_iteration():
    """A transient that every iteration of a parallel map allocates and an inner map fills is not shared."""
    stree = tn.ScheduleTreeRoot(
        name="iteration_buffer",
        containers={
            "A": data.Array(dace.int64, [50, 8]),
            "buffer": data.Array(dace.int64, [8], transient=True),
        },
        children=[
            _map(
                "i",
                50,
                [
                    tn.AllocNode(target="buffer"),
                    _map("j", 8, [_assignment("buffer[j]", "i * j")]),
                    _map("j", 8, [_assignment("A[i, j]", "inp + 1", {"inp": dace.Memlet("buffer[j]")})]),
                ],
            )
        ],
    )
    sdfg = stree.as_sdfg(simplify=False)
    exits = [(state, node) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapExit)]
    outer = [(state, node) for state, node in exits if node.map.params == ["i"]]
    assert all(e.data.data != "buffer" for state, node in outer for e in state.out_edges(node))
    A = np.zeros((50, 8), dtype=np.int64)
    sdfg(A=A)
    assert np.array_equal(A, np.arange(50)[:, None] * np.arange(8) + 1)


if __name__ == "__main__":
    test_state_boundaries_none()
    test_state_boundaries_waw()
    test_state_boundaries_waw_chain()
    test_state_boundaries_waw_ranges(overlap=False)
    test_state_boundaries_waw_ranges(overlap=True)
    test_state_boundaries_war()
    test_state_boundaries_read_write_chain()
    test_state_boundaries_data_race()
    test_state_boundaries_save_overwrite_restore()
    test_state_boundaries_write_after_unrelated_read()
    test_save_overwrite_restore_values(simplify=False)
    test_save_overwrite_restore_values(simplify=True)
    test_state_boundaries_cfg()
    test_state_boundaries_state_transition()
    test_state_boundaries_propagation(boundary=False)
    test_state_boundaries_propagation(boundary=True)
    test_create_state_boundary_state_transition(control_flow=True)
    test_create_state_boundary_state_transition(control_flow=False)
    for name in _BOUNDARY_TREES:
        test_state_boundary_empty_memlet(name)
    test_state_boundary_empty_memlet_order()
    test_create_tasklet_raw()
    test_create_tasklet_waw()
    test_create_tasklet_war()
    test_create_loop_for()
    test_create_loop_for_same_name()
    test_create_loop_while()
    test_create_if_else()
    test_create_if_elif_else()
    test_cfg_list_complete()
    test_create_if_without_else()
    test_create_map_scope_write()
    test_create_map_scope_read()
    test_create_map_scope_hello_world()
    test_create_map_scope_read_after_write()
    test_create_map_scope_write_after_read()
    test_create_map_scope_copy()
    test_create_map_scope_double_memlet()
    test_create_map_scope_write_in_two_tasklets()
    test_create_nested_map_scope()
    test_double_map_with_for_loop()
    test_triple_map_flat_if()
    test_triple_map_if_condition_outside()
    test_create_nested_map_scope_multi_read()
    test_map_with_state_boundary_inside()
    test_map_calculate_temporary_in_two_loops()
    test_edge_assignment_read_after_write()
    test_create_view_read()
    test_create_refset()
    test_assign_nodes_force_state_transition()
    test_assign_nodes_multiple_force_one_transition()
    test_assign_nodes_avoid_duplicate_boundaries()
    test_multiple_copy_nodes()
    test_state_boundaries_view_alias()
    test_create_view()
    test_create_view_in_map_with_state_boundary()
    test_create_dynamic_map_range()
    test_create_loop_control_block("break")
    test_create_loop_control_block("continue")
    test_create_if_elif_else_values(7)
    test_create_if_elif_else_values(3)
    test_create_if_elif_else_values(-1)
    test_goto_exit_in_loop()
    test_forward_goto_structured(10)
    test_forward_goto_structured(0)
    test_forward_goto_at_sdfg_end()
    test_forward_goto_nested_sdfg(10)
    test_forward_goto_nested_sdfg(3)
    test_forward_goto_nested_sdfg(0)
    test_invalid_goto("missing")
    test_invalid_goto("backward")
    test_gblock_goto_loop()
    test_gblock_conditional_gotos(7)
    test_gblock_conditional_gotos(3)
    test_gblock_conditional_gotos(0)
    test_gblock_goto_to_loop()
    test_state_boundaries_read_modify_write()
    for scope in ("if", "elif", "else", "loop"):
        test_trailing_assignment_in_body(scope)
    test_from_schedule_tree_in_place(False)
    test_from_schedule_tree_in_place(True)
    test_sibling_maps_without_inputs()
    test_copy_through_map()
    test_view_in_condition()
    test_multiple_writes_to_container_in_map()
    test_buffer_written_by_inner_map_is_local_to_iteration()
