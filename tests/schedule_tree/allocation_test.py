# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests that schedule trees record which dataflow scope allocates a container."""

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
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
    with pytest.raises(ValueError, match="accessed outside of the dataflow scope"):
        tree.as_sdfg()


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

    sdfg.add_symbol("t", dace.int64)
    if kind == "loop":
        loop = LoopRegion("loop", "t < 3", "t", "t = 0", "t = t + 1")
        sdfg.add_node(loop)
        sdfg.add_edge(init, loop, dace.InterstateEdge())
        return [loop.add_state("body", is_start_block=True)]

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


@pytest.mark.parametrize("scope_type", (tn.IfScope, tn.ForScope))
def test_allocation_within_control_flow(scope_type):
    """The dataflow scope owns the container, wherever the allocation is within the control flow of the scope."""
    kind = "branch" if scope_type is tn.IfScope else "loop"
    tree = _control_flow_in_map(kind).as_schedule_tree()
    allocation = next(node for node in tree.preorder_traversal() if isinstance(node, tn.AllocNode))
    allocation.parent.children.remove(allocation)
    scope = next(node for node in tree.preorder_traversal() if type(node) is scope_type)
    scope.children.insert(0, allocation)
    allocation.parent = scope
    assert _is_local_to_map(tree.as_sdfg(simplify=False), "local")


@pytest.mark.parametrize("kind", ("loop", "cycle"))
def test_allocation_without_dataflow_scope(kind):
    """An allocation in a loop that is not in a dataflow scope only states that the loop carries no contents."""
    sdfg = _map_in_control_flow(kind)
    tree = sdfg.as_schedule_tree()
    # A cycle of states is a block with labels and gotos in the tree
    scope = next(node for node in tree.preorder_traversal() if isinstance(node, tn.MapScope)).parent
    assert isinstance(scope, tn.LoopScope if kind == "loop" else tn.GBlock)
    index = next(i for i, node in enumerate(scope.children) if isinstance(node, tn.MapScope))
    scope.children.insert(index, tn.AllocNode(target="shared"))
    scope.children[index].parent = scope
    tree.containers["shared"].lifetime = dace.AllocationLifetime.Region
    result = tree.as_sdfg(simplify=False)
    assert result.arrays["shared"].transient
    assert result.arrays["shared"].lifetime == dace.AllocationLifetime.Region
    assert not _is_local_to_map(result, "shared")


if __name__ == "__main__":
    for control_flow in CONTROL_FLOW:
        for simplified in (False, True):
            test_control_flow_in_map(control_flow, simplified)
            test_map_in_control_flow(control_flow, simplified)
    test_allocation_within_control_flow(tn.IfScope)
    test_allocation_within_control_flow(tn.ForScope)
    test_allocation_without_dataflow_scope("loop")
    test_allocation_without_dataflow_scope("cycle")
    for create_program in PROGRAMS:
        test_allocation_is_recorded(create_program)
        test_roundtrip(create_program, False)
        test_roundtrip(create_program, True)
    test_transient_outside_of_maps_is_shared()
    test_access_outside_of_the_allocating_scope()
    test_copies_of_maps_have_their_own_containers()
    test_maps_that_only_allocate_are_empty()
