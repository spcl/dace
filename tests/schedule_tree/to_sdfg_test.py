# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests components in conversion of schedule trees to SDFGs.
"""

import copy

import numpy as np
import pytest
from dace.properties import CodeBlock

import dace
from dace import data
from dace import subsets as sbs
from dace.codegen import control_flow as cf
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg import utils as sdutils
from dace.sdfg.analysis.schedule_tree import tree_to_sdfg as t2s
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.state import ConditionalBlock, LoopRegion, SDFGState


def test_state_boundaries_none():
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
