# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests that schedule trees record which dataflow scope allocates a container."""

import warnings

import numpy as np
import pytest

import dace
from dace import data
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.analysis.schedule_tree import passes as stpasses
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion


def _transient_in_map() -> dace.SDFG:
    """Every iteration writes and reads its own array, in one state."""
    sdfg = dace.SDFG("allocation_transient_in_map")
    sdfg.add_array("A", [64], dace.float64)
    sdfg.add_transient("local", [2], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", {"i": "0:64"})
    access = state.add_access("local")
    write = state.add_tasklet("write", {}, {"out"}, "out = i")
    state.add_nedge(entry, write, dace.Memlet())
    state.add_edge(write, "out", access, None, dace.Memlet("local[1]"))
    read = state.add_tasklet("read", {"inp"}, {"out"}, "out = inp")
    state.add_edge(access, None, read, "inp", dace.Memlet("local[1]"))
    state.add_memlet_path(read, exit_node, state.add_access("A"), src_conn="out", memlet=dace.Memlet("A[i]"))
    return sdfg


def _transient_between_maps() -> dace.SDFG:
    """An array of the outer map is written by one inner map, and read by another."""
    sdfg = dace.SDFG("allocation_transient_between_maps")
    sdfg.add_array("A", [16, 8], dace.float64)
    sdfg.add_transient("local", [8], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", {"i": "0:16"})
    access = state.add_access("local")
    first_entry, first_exit = state.add_map("first", {"j": "0:8"})
    write = state.add_tasklet("write", {}, {"out"}, "out = i * j")
    state.add_nedge(entry, first_entry, dace.Memlet())
    state.add_nedge(first_entry, write, dace.Memlet())
    state.add_memlet_path(write, first_exit, access, src_conn="out", memlet=dace.Memlet("local[j]"))
    second_entry, second_exit = state.add_map("second", {"j": "0:8"})
    read = state.add_tasklet("read", {"inp"}, {"out"}, "out = inp + 1")
    state.add_memlet_path(access, second_entry, read, dst_conn="inp", memlet=dace.Memlet("local[7 - j]"))
    state.add_memlet_path(
        read, second_exit, exit_node, state.add_access("A"), src_conn="out", memlet=dace.Memlet("A[i, j]")
    )
    return sdfg


def _nested_sdfg_reads_first(size: str = "2") -> dace.SDFG:
    """A nested SDFG in a map reads an element of its array before writing it, without using the value."""
    nested = dace.SDFG("nested")
    nested.add_array("result", [64], dace.float64)
    nested.add_symbol("i", dace.int64)
    nested.add_transient("local", [dace.symbolic.pystr_to_symbolic(size)], dace.float64)

    first = nested.add_state(is_start_block=True)
    second = nested.add_state_after(first)
    third = nested.add_state_after(second)
    copy = first.add_tasklet("copy", {"inp"}, {"out"}, "out = inp")
    first.add_edge(first.add_access("local"), None, copy, "inp", dace.Memlet("local[0]"))
    first.add_edge(copy, "out", first.add_access("local"), None, dace.Memlet("local[1]"))
    write = second.add_tasklet("write", {}, {"out"}, "out = i")
    second.add_edge(write, "out", second.add_access("local"), None, dace.Memlet("local[0]"))
    read = third.add_tasklet("read", {"inp"}, {"out"}, "out = inp")
    third.add_edge(third.add_access("local"), None, read, "inp", dace.Memlet("local[0]"))
    third.add_edge(read, "out", third.add_access("result"), None, dace.Memlet("result[i]"))

    sdfg = dace.SDFG("allocation_nested_sdfg_reads_first")
    sdfg.add_array("A", [64], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", {"i": "0:64"})
    node = state.add_nested_sdfg(nested, {}, {"result"}, symbol_mapping={"i": "i"})
    state.add_nedge(entry, node, dace.Memlet())
    state.add_memlet_path(node, exit_node, state.add_access("A"), src_conn="result", memlet=dace.Memlet("A[0:64]"))
    return sdfg


def _iteration_dependent_size() -> dace.SDFG:
    sdfg = _nested_sdfg_reads_first("i + 2")
    sdfg.name = "allocation_iteration_dependent_size"
    return sdfg


PROGRAMS = [_transient_in_map, _transient_between_maps, _nested_sdfg_reads_first, _iteration_dependent_size]


def _allocations(tree: tn.ScheduleTreeRoot) -> list[tuple[str, tn.ScheduleTreeScope]]:
    return [(node.target, node.parent) for node in tree.preorder_traversal() if isinstance(node, tn.AllocNode)]


def _is_local_to_map(sdfg: dace.SDFG, name: str) -> bool:
    """Whether a container is only a transient, and all of its access nodes are in a map or a nested SDFG in a map."""
    for nested in sdfg.all_sdfgs_recursive():
        if name not in nested.arrays:
            continue
        if not nested.arrays[name].transient:
            return False
        nsdfg_node = nested.parent_nsdfg_node
        in_map = nsdfg_node is not None and nested.parent.entry_node(nsdfg_node) is not None
        for state in nested.states():
            for node in state.data_nodes():
                if node.data == name and not in_map and state.entry_node(node) is None:
                    return False
    return True


@pytest.mark.parametrize("create", PROGRAMS)
def test_allocation_is_recorded(create):
    ((name, scope),) = _allocations(create().as_schedule_tree())
    assert name == "local"
    assert isinstance(scope, tn.MapScope)
    assert scope.node.map.label == "outer"


@pytest.mark.parametrize("simplify", (False, True))
@pytest.mark.parametrize("create", PROGRAMS)
def test_roundtrip(create, simplify):
    original = create()
    expected = np.zeros(original.arrays["A"].shape)
    original(A=expected)

    sdfg = create().as_schedule_tree().as_sdfg(simplify=simplify)
    sdfg.name += f"_roundtrip_{simplify}"
    assert _is_local_to_map(sdfg, "local")
    assert [name for name, _ in _allocations(sdfg.as_schedule_tree())] == ["local"]
    result = np.zeros_like(expected)
    sdfg(A=result)
    assert np.array_equal(result, expected)


def test_transient_outside_of_maps_is_shared():
    """Without an allocation node, all iterations and maps share a container."""
    sdfg = dace.SDFG("allocation_shared")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_transient("shared", [8], dace.float64)
    state = sdfg.add_state()
    access = state.add_access("shared")
    state.add_mapped_tasklet(
        "write",
        {"i": "0:8"},
        {},
        "out = i",
        {"out": dace.Memlet("shared[i]")},
        external_edges=True,
        output_nodes={"shared": access},
    )
    state.add_mapped_tasklet(
        "read",
        {"i": "0:8"},
        {"inp": dace.Memlet("shared[7 - i]")},
        "out = inp",
        {"out": dace.Memlet("A[i]")},
        external_edges=True,
        input_nodes={"shared": access},
    )
    tree = sdfg.as_schedule_tree()
    assert not _allocations(tree)
    assert not _is_local_to_map(tree.as_sdfg(simplify=False), "shared")


def test_access_outside_of_the_allocating_scope():
    tree = _transient_in_map().as_schedule_tree()
    tree.add_child(tn.CopyNode(target="A", memlet=dace.Memlet("local[0:2] -> [0:2]")))
    with pytest.warns(UserWarning, match='"local" is accessed outside of the dataflow scope'):
        sdfg = tree.as_sdfg(simplify=False)
    assert "local" in sdfg.arrays
    assert not _is_local_to_map(sdfg, "local")


def test_split_of_the_allocating_scope():
    """If a pass splits a map without copying its allocations, both parts share the container."""
    write = _tasklet("out = 5", {}, "local[0]")
    parts = [
        _map(
            "j",
            4,
            dace.ScheduleType.Sequential,
            [_tasklet(f"out = inp + {k}", {"inp": "local[0]"}, f"A[4 * i + j + {8 * k}]")],
        )
        for k in range(2)
    ]
    tree = tn.ScheduleTreeRoot(
        name="allocation_split",
        containers={"A": data.Array(dace.float64, [16]), "local": data.Scalar(dace.float64, transient=True)},
        children=[
            _map("i", 2, dace.ScheduleType.Sequential, [tn.AllocNode(target="local"), write, parts[0]]),
            _map("i", 2, dace.ScheduleType.Sequential, [parts[1]]),
        ],
    )
    with pytest.warns(UserWarning, match='"local" is accessed outside of the dataflow scope'):
        sdfg = tree.as_sdfg()
    assert _run(sdfg) == [5] * 8 + [6] * 8


def test_copies_of_maps_have_their_own_containers():
    """Splitting a map duplicates its body, so that every copy allocates its own container."""
    tree = _transient_in_map().as_schedule_tree()
    (scope,) = [node for node in tree.preorder_traversal() if isinstance(node, tn.MapScope)]
    index = next(i for i, node in enumerate(scope.children) if isinstance(node, tn.TaskletNode))
    guard = tn.IfScope(condition=CodeBlock("i < 32"), children=[scope.children[index]])
    guard.parent = scope
    scope.children[index] = guard

    assert stpasses.split_iteration_spaces(tree) == 1
    allocations = _allocations(tree)
    assert len(allocations) == 2
    assert len({name for name, _ in allocations}) == 2
    for name, copied_scope in allocations:
        assert name in tree.containers
        read = {memlet.data for node in copied_scope.preorder_traversal() for memlet in node.own_input_memlets}
        assert read == {name}


def test_maps_that_only_allocate_are_empty():
    tree = _transient_in_map().as_schedule_tree()
    (scope,) = [node for node in tree.preorder_traversal() if isinstance(node, tn.MapScope)]
    scope.children = [node for node in scope.children if isinstance(node, tn.AllocNode)]
    assert not stpasses.remove_empty_scopes(tree).children


def _add_control_flow(sdfg: dace.SDFG, kind: str) -> list[dace.SDFGState]:
    """
    Adds control flow to an SDFG. Returns the states to fill, which run in this order (for loops, with ``t`` from 0 to 2).

    :param kind: A branch on ``i``, a loop region, or a cycle of states. The unstructured cycle cannot be converted to a
                 loop region, as it assigns another symbol.
    """
    init = sdfg.add_state("init", is_start_block=True)
    if kind == "branch":
        conditional = ConditionalBlock("branch")
        for condition in ("i % 2 == 0", None):
            branch = ControlFlowRegion(f"branch_{condition is None}", sdfg=sdfg)
            branch.add_state("body", is_start_block=True)
            conditional.add_branch(None if condition is None else CodeBlock(condition), branch)
        sdfg.add_node(conditional)
        sdfg.add_edge(init, conditional, dace.InterstateEdge())
        return [branch.nodes()[0] for _, branch in conditional.branches]

    if kind == "loop":
        loop = LoopRegion("loop", "t < 3", "t", "t = 0", "t = t + 1")
        sdfg.add_node(loop)
        sdfg.add_edge(init, loop, dace.InterstateEdge())
        return [loop.add_state("body", is_start_block=True)]

    sdfg.add_symbol("t", dace.int64)
    guard, body, end = sdfg.add_state("guard"), sdfg.add_state("body"), sdfg.add_state("end")
    other = {}
    if kind == "unstructured cycle":
        sdfg.add_symbol("other", dace.int64)
        other = {"other": "0"}
    sdfg.add_edge(init, guard, dace.InterstateEdge(assignments={"t": "0", **other}))
    sdfg.add_edge(guard, body, dace.InterstateEdge("t < 3"))
    sdfg.add_edge(guard, end, dace.InterstateEdge("t >= 3"))
    other = {"other": "other + 1"} if other else {}
    sdfg.add_edge(body, guard, dace.InterstateEdge(assignments={"t": "t + 1", **other}))
    return [body]


CONTROL_FLOW = ("branch", "loop", "cycle", "unstructured cycle")


def _control_flow_in_map(kind: str) -> dace.SDFG:
    """A map with control flow that uses an array of the iteration. Loops carry its contents."""
    nested = dace.SDFG("nested")
    nested.add_array("result", [16], dace.float64)
    nested.add_symbol("i", dace.int64)
    nested.add_transient("local", [2], dace.float64)
    for index, state in enumerate(_add_control_flow(nested, kind)):
        if kind == "branch":
            compute = state.add_tasklet("compute", {}, {"out"}, f"out = 10 * i + {index}")
        else:
            compute = state.add_tasklet("compute", {"inp"}, {"out"}, "out = (i if t == 0 else inp) + 1")
            state.add_edge(state.add_access("local"), None, compute, "inp", dace.Memlet("local[0]"))
        access = state.add_access("local")
        state.add_edge(compute, "out", access, None, dace.Memlet("local[0]"))
        read = state.add_tasklet("read", {"inp"}, {"out"}, "out = inp")
        state.add_edge(access, None, read, "inp", dace.Memlet("local[0]"))
        state.add_edge(read, "out", state.add_access("result"), None, dace.Memlet("result[i]"))

    sdfg = dace.SDFG(f"allocation_{kind.replace(' ', '_')}_in_map")
    sdfg.add_array("A", [16], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("outer", {"i": "0:16"})
    node = state.add_nested_sdfg(nested, {}, {"result"}, symbol_mapping={"i": "i"})
    state.add_nedge(entry, node, dace.Memlet())
    state.add_memlet_path(node, exit_node, state.add_access("A"), src_conn="result", memlet=dace.Memlet("A[0:16]"))
    return sdfg


def _map_in_control_flow(kind: str) -> dace.SDFG:
    """
    Control flow around maps. Every iteration of a map uses its own array ``local``, and loops carry the contents of
    ``shared``, although only the map accesses it.
    """
    sdfg = dace.SDFG(f"allocation_map_in_{kind.replace(' ', '_')}")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_transient("shared", [16], dace.float64)
    sdfg.add_symbol("i", dace.int64)
    for index, state in enumerate(_add_control_flow(sdfg, kind)):
        name = f"local_{index}"
        sdfg.add_transient(name, [2], dace.float64)
        entry, exit_node = state.add_map("outer", {"j": "0:16"})
        if kind == "branch":
            compute = state.add_tasklet("compute", {}, {"out"}, f"out = 10 * j + {index}")
            state.add_nedge(entry, compute, dace.Memlet())
        else:
            compute = state.add_tasklet("compute", {"inp"}, {"out"}, "out = (j if t == 0 else inp) + 1")
            state.add_memlet_path(
                state.add_access("shared"), entry, compute, dst_conn="inp", memlet=dace.Memlet("shared[j]")
            )
        access = state.add_access(name)
        state.add_edge(compute, "out", access, None, dace.Memlet(f"{name}[0]"))
        read = state.add_tasklet("read", {"inp"}, {"out", "keep"}, "out = inp; keep = inp")
        state.add_edge(access, None, read, "inp", dace.Memlet(f"{name}[0]"))
        state.add_memlet_path(read, exit_node, state.add_access("A"), src_conn="out", memlet=dace.Memlet("A[j]"))
        state.add_memlet_path(
            read, exit_node, state.add_access("shared"), src_conn="keep", memlet=dace.Memlet("shared[j]")
        )
    return sdfg


def _run(sdfg: dace.SDFG) -> list[float]:
    result = np.zeros(16)
    sdfg(A=result, **({"i": 1} if "i" in sdfg.free_symbols else {}))
    return result.tolist()


@pytest.mark.parametrize("simplify", (False, True))
@pytest.mark.parametrize("kind", CONTROL_FLOW)
def test_control_flow_in_map(kind, simplify):
    tree = _control_flow_in_map(kind).as_schedule_tree()
    ((name, scope),) = _allocations(tree)
    assert name == "local"
    assert isinstance(scope, tn.MapScope)

    expected = [10 * i + i % 2 if kind == "branch" else i + 3 for i in range(16)]
    sdfg = tree.as_sdfg(simplify=simplify)
    sdfg.name += f"_{simplify}"
    assert _is_local_to_map(sdfg, "local")
    assert _run(sdfg) == expected


@pytest.mark.parametrize("simplify", (False, True))
@pytest.mark.parametrize("kind", CONTROL_FLOW)
def test_map_in_control_flow(kind, simplify):
    tree = _map_in_control_flow(kind).as_schedule_tree()
    allocations = dict(_allocations(tree))
    assert allocations.keys() == ({"local_0", "local_1"} if kind == "branch" else {"local_0"})
    assert all(isinstance(scope, tn.MapScope) for scope in allocations.values())

    expected = [10 * j + 1 if kind == "branch" else j + 3 for j in range(16)]
    sdfg = tree.as_sdfg(simplify=simplify)
    sdfg.name += f"_{simplify}"
    for name in allocations:
        assert _is_local_to_map(sdfg, name)
    assert _run(sdfg) == expected


def _nested_loops(in_map: bool) -> dace.SDFG:
    """Two nested loops with a branch in the inner loop that uses an array. Optionally, all of it is in a map."""
    sdfg = dace.SDFG("nested" if in_map else "allocation_nested_loops")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_symbol("i", dace.int64)
    sdfg.add_transient("local", [2], dace.float64)
    outer = LoopRegion("outer_loop", "t < 3", "t", "t = 0", "t = t + 1")
    inner = LoopRegion("inner_loop", "u < 3", "u", "u = 0", "u = u + 1")
    conditional = ConditionalBlock("conditional")
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    sdfg.add_node(outer, is_start_block=True)
    outer.add_node(inner, is_start_block=True)
    conditional.add_branch(CodeBlock("u >= 0"), branch)
    inner.add_node(conditional, is_start_block=True)
    state = branch.add_state("body", is_start_block=True)
    write = state.add_tasklet("write", {}, {"out"}, "out = i + t * u")
    access = state.add_access("local")
    state.add_edge(write, "out", access, None, dace.Memlet("local[0]"))
    read = state.add_tasklet("read", {"inp"}, {"out"}, "out = inp")
    state.add_edge(access, None, read, "inp", dace.Memlet("local[0]"))
    state.add_edge(read, "out", state.add_access("A"), None, dace.Memlet("A[i]"))
    if not in_map:
        return sdfg

    parent = dace.SDFG("allocation_nested_loops_in_map")
    parent.add_array("A", [16], dace.float64)
    state = parent.add_state()
    entry, exit_node = state.add_map("outer", {"i": "0:16"})
    node = state.add_nested_sdfg(sdfg, {}, {"A"}, symbol_mapping={"i": "i"})
    state.add_nedge(entry, node, dace.Memlet())
    state.add_memlet_path(node, exit_node, state.add_access("A"), src_conn="A", memlet=dace.Memlet("A[0:16]"))
    return parent


def _move_allocation(tree: tn.ScheduleTreeRoot, scope: tn.ScheduleTreeScope, index: int = 0) -> None:
    """Moves the allocation of ``local`` to a scope, or adds it."""
    for node in list(tree.preorder_traversal()):
        if isinstance(node, tn.AllocNode) and node.target == "local":
            node.parent.children.remove(node)
    allocation = tn.AllocNode(target="local")
    allocation.parent = scope
    scope.children.insert(index, allocation)


def _lifetime(sdfg: dace.SDFG, name: str = "local") -> dace.AllocationLifetime:
    (lifetime,) = {nested.arrays[name].lifetime for nested in sdfg.all_sdfgs_recursive() if name in nested.arrays}
    return lifetime


@pytest.mark.parametrize("in_map", (False, True))
@pytest.mark.parametrize("levels_up, scope_type", ((0, tn.IfScope), (1, tn.ForScope), (2, tn.ForScope)))
def test_position_is_region_lifetime(levels_up, scope_type, in_map):
    """The control flow scope of an allocation is the level of the lifetime, in both directions."""
    tree = _nested_loops(in_map).as_schedule_tree()
    scopes = [node for node in tree.preorder_traversal() if isinstance(node, (tn.ForScope, tn.IfScope))][::-1]
    assert isinstance(scopes[levels_up], scope_type)
    _move_allocation(tree, scopes[levels_up])
    sdfg = tree.as_sdfg(simplify=False)
    sdfg.name += f"_{levels_up}"
    assert _lifetime(sdfg) == dace.AllocationLifetime.Region(levels_up=levels_up)
    expected = [i + 4 for i in range(16)] if in_map else [0, 5] + [0] * 14
    assert _run(sdfg) == expected

    ((name, scope),) = _allocations(sdfg.as_schedule_tree())
    assert name == "local"
    assert type(scope) is scope_type
    if scope_type is tn.ForScope:
        assert scope.loop.loop_variable == scopes[levels_up].loop.loop_variable


def test_negative_level_in_tree():
    sdfg = _nested_loops(False)
    sdfg.arrays["local"].lifetime = dace.AllocationLifetime.Region(levels_up=-2)
    ((_, scope),) = _allocations(sdfg.as_schedule_tree())
    assert isinstance(scope, tn.ForScope)
    assert scope.loop.loop_variable == "t"


@pytest.mark.parametrize("in_map", (False, True))
def test_allocation_outside_of_loops(in_map):
    """Moving an allocation out of all loops removes the restriction to a region."""
    sdfg = _nested_loops(in_map)
    for nested in sdfg.all_sdfgs_recursive():
        if "local" in nested.arrays:
            nested.arrays["local"].lifetime = dace.AllocationLifetime.Region(levels_up=1)
    tree = sdfg.as_schedule_tree()
    ((_, scope),) = _allocations(tree)
    assert isinstance(scope, tn.ForScope)
    outside = next(node for node in tree.preorder_traversal() if isinstance(node, tn.MapScope)) if in_map else tree
    _move_allocation(tree, outside)
    assert _lifetime(tree.as_sdfg(simplify=False)) is dace.AllocationLifetime.Automatic


@pytest.mark.parametrize("in_map", (False, True))
def test_sdfg_lifetime_in_tree(in_map):
    """The lifetime of an SDFG is kept, although the allocation is not in a region."""
    sdfg = _nested_loops(in_map)
    for nested in sdfg.all_sdfgs_recursive():
        if "local" in nested.arrays:
            nested.arrays["local"].lifetime = dace.AllocationLifetime.SDFG
    assert _lifetime(sdfg.as_schedule_tree().as_sdfg(simplify=False)) is dace.AllocationLifetime.SDFG


def test_allocation_after_use():
    """If a loop uses a container before allocating it, the use needs the contents of the previous iteration."""
    tree = _nested_loops(False).as_schedule_tree()
    loop = next(node for node in tree.preorder_traversal() if isinstance(node, tn.ForScope))
    _move_allocation(tree, loop, index=len(loop.children))
    assert _lifetime(tree.as_sdfg(simplify=False)) is dace.AllocationLifetime.Automatic


def test_allocation_in_one_branch():
    """An allocation in a branch does not limit the lifetime of a container that is also used after the branch."""
    tree = _nested_loops(False).as_schedule_tree()
    loop = [node for node in tree.preorder_traversal() if isinstance(node, tn.ForScope)][-1]
    branch = next(node for node in loop.children if isinstance(node, tn.IfScope))
    _move_allocation(tree, branch)
    loop.add_child(tn.CopyNode(target="A", memlet=dace.Memlet("local[0] -> [0]")))
    assert _lifetime(tree.as_sdfg(simplify=False)) is dace.AllocationLifetime.Automatic


def test_other_lifetimes_are_kept():
    tree = _nested_loops(False).as_schedule_tree()
    tree.containers["local"].lifetime = dace.AllocationLifetime.Persistent
    _move_allocation(tree, next(node for node in tree.preorder_traversal() if isinstance(node, tn.ForScope)))
    assert _lifetime(tree.as_sdfg(simplify=False)) is dace.AllocationLifetime.Persistent


@pytest.mark.parametrize("kind", ("loop", "cycle"))
def test_allocation_around_map(kind):
    """An allocation in a loop around a map creates one container per iteration of the loop, which the map shares."""
    tree = _map_in_control_flow(kind).as_schedule_tree()
    # A cycle of states is a block with labels and gotos in the tree
    scope = next(node for node in tree.preorder_traversal() if isinstance(node, tn.MapScope)).parent
    assert isinstance(scope, tn.LoopScope if kind == "loop" else tn.GBlock)
    index = next(i for i, node in enumerate(scope.children) if isinstance(node, tn.MapScope))
    scope.children.insert(index, tn.AllocNode(target="shared"))
    scope.children[index].parent = scope
    result = tree.as_sdfg(simplify=False)
    assert _lifetime(result, "shared") == dace.AllocationLifetime.Region(levels_up=0)
    assert not _is_local_to_map(result, "shared")


@pytest.mark.parametrize(
    "dtype, name",
    (
        (dace.float64, "float64"),
        (dace.dtypes.opaque("MPI_Request"), "MPI_Request"),
        (dace.dtypes.pyobject(), "pyobject"),
        (dace.dtypes.vector(dace.float32, 4), "vector(float32, 4)"),
        (dace.dtypes.struct("Point", x=dace.float32), "Point"),
    ),
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_allocation_as_string(dtype, name):
    allocation = tn.AllocNode(target="local")
    tree = tn.ScheduleTreeRoot(
        name="tree", children=[allocation], containers={"local": dace.data.Array(dtype, [2, 3], transient=True)}
    )
    assert tree.as_string().strip() == f"local = alloc {name}[2, 3]"


def _tasklet(code: str, inputs: dict[str, str], output: str) -> tn.TaskletNode:
    """A tasklet that assigns ``out``."""
    return tn.TaskletNode(
        node=nodes.Tasklet("compute", set(inputs), {"out"}, code),
        in_memlets={connector: dace.Memlet(memlet) for connector, memlet in inputs.items()},
        out_memlets={"out": dace.Memlet(output)},
    )


def _map(param: str, size: int, schedule: dace.ScheduleType, children: list[tn.ScheduleTreeNode]) -> tn.MapScope:
    return tn.MapScope(
        node=nodes.MapEntry(nodes.Map("map", [param], dace.subsets.Range([(0, size - 1, 1)]), schedule=schedule)),
        children=children,
    )


def _scalars_without_allocation(schedule: dace.ScheduleType, size: int = 20000) -> tn.ScheduleTreeRoot:
    """
    A tree that was not created from an SDFG, and does not allocate its scalars. The scalar ``outer`` belongs to an
    iteration of the outer map, while ``condition`` and ``inner`` belong to the branch or the sequential map in it.
    """
    branch = tn.IfScope(
        condition=CodeBlock("condition"),
        children=[
            _tasklet("out = inp + j", {"inp": "outer[0]"}, "inner[0]"),
            _tasklet("out = inp", {"inp": "inner[0]"}, "A[i, j]"),
        ],
    )
    return tn.ScheduleTreeRoot(
        name=f"allocation_missing_{schedule.name}_{size}",
        containers={
            "A": data.Array(dace.float64, [size, 4]),
            "outer": data.Scalar(dace.float64, transient=True),
            "condition": data.Scalar(dace.bool_, transient=True),
            "inner": data.Array(dace.float64, [1], transient=True),
        },
        children=[
            _map(
                "i",
                size,
                schedule,
                [
                    _tasklet("out = i", {}, "outer[0]"),
                    _tasklet("out = inp + 1", {"inp": "outer[0]"}, "outer[0]"),
                    _map(
                        "j",
                        4,
                        dace.ScheduleType.Sequential,
                        [_tasklet("out = inp > j", {"inp": "outer[0]"}, "condition[0]"), branch],
                    ),
                ],
            )
        ],
    )


def test_missing_allocation_in_concurrent_scope():
    """Concurrent iterations do not share scalars, even if the tree does not allocate them."""
    sdfg = _scalars_without_allocation(dace.ScheduleType.CPU_Multicore).as_sdfg(simplify=False)
    for name in ("outer", "condition", "inner"):
        assert name not in sdfg.arrays
        assert any(name in nested.arrays and nested.arrays[name].transient for nested in sdfg.all_sdfgs_recursive())

    result = np.full((20000, 4), -1.0)
    sdfg(A=result)
    i, j = np.indices(result.shape)
    assert np.array_equal(result, np.where(i + 1 > j, i + 1 + j, -1.0))


@pytest.mark.parametrize(
    "schedule, size", ((dace.ScheduleType.Sequential, 20000), (dace.ScheduleType.CPU_Multicore, 1))
)
def test_missing_allocation_in_sequential_scope(schedule, size):
    """Iterations that run one after the other can share a scalar, so that the tree means what it says."""
    sdfg = _scalars_without_allocation(schedule, size).as_sdfg(simplify=False)
    assert {"outer", "condition", "inner"} <= sdfg.arrays.keys()


@pytest.mark.parametrize("lifetime", (dace.AllocationLifetime.SDFG, dace.AllocationLifetime.Persistent))
def test_missing_allocation_with_explicit_lifetime(lifetime):
    tree = _scalars_without_allocation(dace.ScheduleType.CPU_Multicore)
    tree.containers["outer"].lifetime = lifetime
    sdfg = tree.as_sdfg(simplify=False)
    assert sdfg.arrays["outer"].lifetime == lifetime
    assert "inner" not in sdfg.arrays


def test_unused_scalar_is_removed():
    """Simplification removes scalars that an iteration allocates, but does not read."""
    computation = nodes.Tasklet("compute", set(), {"out", "unused"}, "out = i; unused = i + 1")
    tasklet = tn.TaskletNode(
        node=computation, in_memlets={}, out_memlets={"out": dace.Memlet("A[i]"), "unused": dace.Memlet("local[0]")}
    )
    tree = tn.ScheduleTreeRoot(
        name="allocation_unused_scalar",
        containers={"A": data.Array(dace.float64, [16]), "local": data.Scalar(dace.float64, transient=True)},
        children=[_map("i", 16, dace.ScheduleType.CPU_Multicore, [tasklet])],
    )
    sdfg = tree.as_sdfg()
    assert all("local" not in nested.arrays for nested in sdfg.all_sdfgs_recursive())
    assert _run(sdfg) == list(range(16))


def test_scalar_allocation_in_branch():
    """Passes may move the contents of a map, including its allocations, to a branch. Scalars do not depend on it."""
    tree = _scalars_without_allocation(dace.ScheduleType.CPU_Multicore, 16)
    (scope,) = [node for node in tree.children if isinstance(node, tn.MapScope)]
    guard = tn.IfScope(condition=CodeBlock("i >= 2"), children=[tn.AllocNode(target="outer"), *scope.children])
    guard.parent = scope
    for child in guard.children:
        child.parent = guard
    scope.children = [guard]
    sdfg = tree.as_sdfg()
    sdfg.name += "_branch"
    assert sdfg.arrays.keys() == {"A"}
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*cannot have the lifetime.*")
        sdfg.generate_code()


@pytest.mark.parametrize("simplify", (False, True))
def test_loop_carries_array_through_map(simplify):
    """An array that only a map uses may carry values between the iterations of a loop around the map."""
    update = _tasklet("out = (i if t == 0 else inp) + 1", {"inp": "carried[i]"}, "carried[i]")
    # The branch turns the map body into a nested SDFG
    result = tn.IfScope(condition=CodeBlock("t == 2"), children=[_tasklet("out = inp", {"inp": "carried[i]"}, "A[i]")])
    loop = LoopRegion("loop", "t < 3", "t", "t = 0", "t = t + 1")
    tree = tn.ScheduleTreeRoot(
        name=f"allocation_carried_{simplify}",
        containers={"A": data.Array(dace.float64, [16]), "carried": data.Array(dace.float64, [16], transient=True)},
        children=[tn.ForScope(loop=loop, children=[_map("i", 16, dace.ScheduleType.CPU_Multicore, [update, result])])],
    )
    assert _run(tree.as_sdfg(simplify=simplify)) == [i + 3 for i in range(16)]


if __name__ == "__main__":
    for control_flow in CONTROL_FLOW:
        for simplified in (False, True):
            test_control_flow_in_map(control_flow, simplified)
            test_map_in_control_flow(control_flow, simplified)
    for map_around in (False, True):
        test_position_is_region_lifetime(0, tn.IfScope, map_around)
        test_position_is_region_lifetime(1, tn.ForScope, map_around)
        test_position_is_region_lifetime(2, tn.ForScope, map_around)
        test_allocation_outside_of_loops(map_around)
        test_sdfg_lifetime_in_tree(map_around)
    test_negative_level_in_tree()
    test_allocation_after_use()
    test_allocation_in_one_branch()
    test_other_lifetimes_are_kept()
    test_allocation_around_map("loop")
    test_allocation_around_map("cycle")
    test_allocation_as_string(dace.dtypes.vector(dace.float32, 4), "vector(float32, 4)")
    test_missing_allocation_in_concurrent_scope()
    test_missing_allocation_in_sequential_scope(dace.ScheduleType.Sequential, 20000)
    test_missing_allocation_in_sequential_scope(dace.ScheduleType.CPU_Multicore, 1)
    test_missing_allocation_with_explicit_lifetime(dace.AllocationLifetime.SDFG)
    test_missing_allocation_with_explicit_lifetime(dace.AllocationLifetime.Persistent)
    test_access_outside_of_the_allocating_scope()
    test_split_of_the_allocating_scope()
    test_unused_scalar_is_removed()
    test_scalar_allocation_in_branch()
    test_loop_carries_array_through_map(False)
    test_loop_carries_array_through_map(True)
