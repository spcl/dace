# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests that schedule trees record which dataflow scope allocates a container."""

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import passes as stpasses
from dace.sdfg.analysis.schedule_tree import treenodes as tn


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


if __name__ == "__main__":
    for create_program in PROGRAMS:
        test_allocation_is_recorded(create_program)
        test_roundtrip(create_program, False)
        test_roundtrip(create_program, True)
    test_transient_outside_of_maps_is_shared()
    test_access_outside_of_the_allocating_scope()
    test_copies_of_maps_have_their_own_containers()
    test_maps_that_only_allocate_are_empty()
