# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for what schedule tree nodes say about themselves (accesses, side effects), and that passes neither remove nor
move nor repeat nodes with side effects. Reading from a stream is one, since it removes an element from the stream."""

from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.passes import (
    coarsen_guards,
    convert_diamonds_to_selects,
    forward_substitute_conditions,
    fuse_loops_for_reuse,
    fuse_rolled_loops,
    hoist_condition_reads,
    hoist_select_arms,
    pair_complementary_guards,
    remove_dead_assignments,
    remove_dead_stores,
    reroll_statements,
    sink_into_guards,
)
from dace.sdfg.analysis.schedule_tree.passes.common import clone_body, clone_subtree, names_read, names_written
from dace.sdfg.state import LoopRegion


def _tree(children: list[tn.ScheduleTreeNode]) -> tn.ScheduleTreeRoot:
    """A tree over arrays ``A`` and ``B`` of 8 elements, transient scalars ``t`` and ``u``, a transient stream ``S``
    and a callback ``callback``."""
    sdfg = dace.SDFG("side_effects")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    sdfg.add_scalar("u", dace.float64, transient=True)
    sdfg.add_stream("S", dace.float64, transient=True, buffer_size=64)
    sdfg.add_symbol("callback", dace.callback(dace.float64, dace.float64))
    sdfg.add_state(is_start_block=True)
    stree = sdfg.as_schedule_tree()
    stree.children = []
    stree.add_children(children)
    return stree


def _tasklet(code: str, inputs: dict[str, str], outputs: dict[str, str]) -> tn.TaskletNode:
    """A tasklet from connector-to-memlet-string maps."""
    return tn.TaskletNode(
        node=dace.nodes.Tasklet("compute", dict.fromkeys(inputs), dict.fromkeys(outputs), code),
        in_memlets={connector: dace.Memlet(memlet) for connector, memlet in inputs.items()},
        out_memlets={connector: dace.Memlet(memlet) for connector, memlet in outputs.items()},
    )


def _loop(children: list[tn.ScheduleTreeNode], variable: str = "i", size: int = 8) -> tn.ForScope:
    header = LoopRegion(
        f"loop_{variable}", f"{variable} < {size}", variable, f"{variable} = 0", f"{variable} = {variable} + 1"
    )
    return tn.ForScope(loop=header, children=children)


def _if(condition: str, children: list[tn.ScheduleTreeNode]) -> tn.IfScope:
    return tn.IfScope(condition=CodeBlock(condition), children=children)


def _map(children: list[tn.ScheduleTreeNode]) -> tn.MapScope:
    entry, _ = dace.SDFG("unused").add_state().add_map("map", {"i": "0:8"})
    return tn.MapScope(node=entry, children=children)


_PURE = {
    "tasklet": lambda: _tasklet("b = a + 1", {"a": "A[0]"}, {"b": "t[0]"}),
    "copy": lambda: tn.CopyNode(target="t", memlet=dace.Memlet("A[0]")),
    "dynamic scope copy": lambda: tn.DynScopeCopyNode(target="bound", memlet=dace.Memlet("t[0]")),
    "assignment": lambda: tn.AssignNode("s", CodeBlock("3"), dace.InterstateEdge(assignments={"s": "3"})),
    "break": lambda: tn.BreakNode(),
}

_EFFECTFUL = {
    "stream read": lambda: _tasklet("b = a + 1", {"a": "S[0]"}, {"b": "t[0]"}),
    "stream write": lambda: _tasklet("b = a + 1", {"a": "A[0]"}, {"b": "S[0]"}),
    "copy from stream": lambda: tn.CopyNode(target="t", memlet=dace.Memlet("S[0]")),
    "copy to stream": lambda: tn.CopyNode(target="S", memlet=dace.Memlet("t[0]")),
    "dynamic scope copy from stream": lambda: tn.DynScopeCopyNode(target="bound", memlet=dace.Memlet("S[0]")),
    "callback": lambda: _tasklet("b = callback(a)", {"a": "A[0]"}, {"b": "t[0]"}),
    "no outputs": lambda: _tasklet("pass", {"a": "A[0]"}, {}),
}


@pytest.mark.parametrize("kind", list(_PURE))
def test_no_side_effects(kind: str) -> None:
    node = _PURE[kind]()
    stree = _tree([_loop([_if("A[i] > 0", [node])])])
    assert not node.has_side_effects() and not stree.has_side_effects()


@pytest.mark.parametrize("kind", list(_EFFECTFUL))
def test_side_effects(kind: str) -> None:
    node = _EFFECTFUL[kind]()
    stree = _tree([_loop([_if("A[i] > 0", [node])]), _PURE["tasklet"]()])
    assert node.has_side_effects() and node.has_side_effects(stree)
    assert stree.has_side_effects() and not stree.children[1].has_side_effects()


def test_side_effects_property_takes_precedence() -> None:
    node = _EFFECTFUL["callback"]()
    node.node.side_effects = False
    _tree([node])
    assert not node.has_side_effects()
    node.node.side_effects = True
    assert node.has_side_effects()


def test_own_accesses() -> None:
    tasklet = _tasklet("b = a", {"a": "A[i]"}, {"b": "B[j]"})
    copy = tn.CopyNode(target="t", memlet=dace.Memlet("A[k]"))
    condition = _if("A[n] > 0", [tasklet])
    loop = _loop([condition])
    _tree([loop, copy])
    assert tasklet.underlying_node is tasklet.node and loop.underlying_node is None
    assert tasklet.own_input_memlets[0] is tasklet.in_memlets["a"]
    assert tasklet.own_output_memlets[0] is tasklet.out_memlets["b"]
    assert tasklet.assigned_name is None and copy.assigned_name == "t"
    assert copy.own_input_memlets[0] is copy.memlet and not copy.own_output_memlets
    assert condition.own_code_blocks == [condition.condition] and not condition.own_input_memlets
    assert names_read(tasklet) == {"A", "i", "j"} and names_written(tasklet) == {"B"}
    assert names_read(copy) == {"A", "k"} and names_written(copy) == {"t"}
    assert names_read(condition) == {"A", "n"} and names_written(condition) == set()
    assert names_read(loop) == {"i"} and names_written(loop) == {"i"}


def test_clone_owns_its_nodes_and_memlets() -> None:
    original = _loop([_if("A[i] > 0", [_tasklet("b = a", {"a": "A[i]"}, {"b": "B[i]"})])])
    _tree([original])
    clone = clone_subtree(original)
    tn.validate_children_and_parents_align(clone)
    condition, cloned_condition = original.children[0], clone.children[0]
    tasklet, cloned_tasklet = condition.children[0], cloned_condition.children[0]
    assert clone.parent is None and clone.as_string() == original.as_string()
    assert cloned_condition.condition is not condition.condition
    assert cloned_tasklet.node is not tasklet.node
    assert cloned_tasklet.in_memlets["a"] is not tasklet.in_memlets["a"]


def test_clone_map_body_renames_loop_bounds() -> None:
    """The bound of an inner loop that reads a transient of the map reads the transient of the copy."""
    inner = _loop([_tasklet("b = 1", {}, {"b": "B[i]"})], variable="j")
    inner.loop.loop_condition = CodeBlock("j < t")
    scope = _map([_tasklet("b = 3", {}, {"b": "t[0]"}), inner])
    _tree([scope])
    copied_tasklet, copied_loop = clone_body(scope, scope.children, lambda scope, name: False)
    name = copied_tasklet.out_memlets["b"].data
    assert name != "t" and names_read(copied_loop) == {"j", name}
    assert names_read(inner) == {"j", "t"}  # The original is unchanged


@pytest.mark.parametrize("kind", ["stream read", "copy from stream", "callback"])
@pytest.mark.parametrize("remove", [remove_dead_stores, remove_dead_assignments])
def test_dead_result_with_side_effects_kept(kind: str, remove: Callable[[tn.ScheduleTreeRoot], int]) -> None:
    """The value is never read, but later reads of the stream would return other elements without the statement."""
    stree = _tree([_EFFECTFUL[kind]()])
    assert remove(stree) == 0
    assert len(stree.children) == 1


@pytest.mark.parametrize("kind", ["tasklet", "copy"])
@pytest.mark.parametrize("remove", [remove_dead_stores, remove_dead_assignments])
def test_dead_result_without_side_effects_removed(kind: str, remove: Callable[[tn.ScheduleTreeRoot], int]) -> None:
    assert remove(_tree([_PURE[kind]()])) == 1


@pytest.mark.parametrize("kind", ["stream read", "copy from stream", "callback"])
def test_value_with_side_effects_not_substituted(kind: str) -> None:
    stree = _tree([_EFFECTFUL[kind](), _if("t > 2", [_tasklet("b = 1", {}, {"b": "B[0]"})])])
    assert forward_substitute_conditions(stree) == 0


@pytest.mark.parametrize(
    "code, inputs", [("b = 2 * a", {"a": "S[0]"}), ("b = callback(a)", {"a": "A[i]"}), ("b = 2 * a", {"a": "A[i]"})]
)
def test_select_does_not_speculate_side_effects(code: str, inputs: dict[str, str]) -> None:
    taken = _if("A[i] > 0", [_tasklet(code, inputs, {"b": "B[i]"})])
    otherwise = tn.ElseScope(children=[_tasklet("b = 3 * a", {"a": "A[i]"}, {"b": "B[i]"})])
    stree = _tree([_loop([taken, otherwise])])
    assert convert_diamonds_to_selects(stree) == (1 if code == "b = 2 * a" and inputs["a"] == "A[i]" else 0)


@pytest.mark.parametrize("code, hoisted", [("callback(a) + 1", 0), ("a * 3 + 1", 1)])
def test_select_arms_with_side_effects_not_hoisted(code: str, hoisted: int) -> None:
    stree = _tree([_tasklet(f"b = ({code}) if a > 0 else 0", {"a": "A[0]"}, {"b": "B[0]"})])
    assert hoist_select_arms(stree) == hoisted


def test_side_effects_not_reordered_by_rolled_loop_fusion() -> None:
    """Merging the last loop into the first would read the stream earlier than the loop in between."""
    read = lambda variable, target: _loop(
        [_tasklet("b = a", {"a": "S[0]"}, {"b": f"{target}[{variable}]"})], variable=variable, size=4
    )
    stree = _tree([read("i", "A"), read("j", "B")])
    assert fuse_rolled_loops(stree) == 0


def test_stream_reads_not_rolled() -> None:
    statements = [_tasklet("b = a", {"a": "S[0]"}, {"b": f"B[{k}]"}) for k in range(4)]
    assert reroll_statements(_tree(statements)) == 0


def test_loops_with_side_effects_not_fused() -> None:
    body = lambda variable, source: [
        _loop([_tasklet("b = a", {"a": source}, {"b": f"B[{variable}]"})], variable=f"{variable}_inner")
    ]
    log = []
    stree = _tree([_loop(body("i", "S[0]")), _loop(body("i", "B[i]"))])
    assert fuse_loops_for_reuse(stree, cache_bytes=1, log=log) == 0
    assert "side effects" in log[0]


def test_statement_with_side_effects_not_sunk() -> None:
    read = lambda source: [
        _tasklet("b = a", {"a": source}, {"b": "t[0]"}),
        _if("A[i] > 0", [_tasklet("b = a", {"a": "t[0]"}, {"b": "B[i]"})]),
    ]
    assert sink_into_guards(_tree([_loop(read("A[i]"))])) == 1
    assert sink_into_guards(_tree([_loop(read("S[0]"))])) == 0


def test_guards_not_paired_across_side_effects() -> None:
    guards = lambda kind: [
        _if("A[0] > 0", [{**_PURE, **_EFFECTFUL}[kind]()]),
        _if("A[0] <= 0", [_tasklet("b = 1", {}, {"b": "B[0]"})]),
    ]
    assert pair_complementary_guards(_tree(guards("tasklet"))) == 1
    assert pair_complementary_guards(_tree(guards("callback"))) == 0  # May write what the condition reads


@pytest.mark.parametrize("transform", [coarsen_guards, hoist_condition_reads])
def test_conditions_reading_streams_left_alone(transform: Callable[[tn.ScheduleTreeRoot], int]) -> None:
    """Testing such a guard before the loop, or reading it in a tasklet, would read other elements of the stream."""
    stree = _tree([_loop([_loop([_if("S[0] > 0", [_tasklet("b = 1", {}, {"b": "B[i]"})])], variable="j")])])
    assert transform(stree) == 0


def test_stream_contents_unchanged_by_cleanup() -> None:
    """Pushes eight values and pops them in pairs, of which only the second is used."""

    def make() -> tn.ScheduleTreeRoot:
        push = _tasklet("b = a", {"a": "A[i]"}, {"b": "S[0]"})
        unused = _tasklet("b = a", {"a": "S[0]"}, {"b": "t[0]"})
        used = _tasklet("b = a", {"a": "S[0]"}, {"b": "B[i]"})
        return _tree([_loop([push]), _loop([unused, used], size=4)])

    stree = make()
    assert remove_dead_stores(stree) == 0 and remove_dead_assignments(stree) == 0
    inputs = np.random.rand(8)
    result = np.zeros(8)
    sdfg = stree.as_sdfg(simplify=False)
    sdfg(A=inputs.copy(), B=result, callback=lambda value: value)
    assert np.array_equal(result[:4], inputs[1::2])


if __name__ == "__main__":
    for kind in _PURE:
        test_no_side_effects(kind)
    for kind in _EFFECTFUL:
        test_side_effects(kind)
    test_side_effects_property_takes_precedence()
    test_own_accesses()
    test_clone_owns_its_nodes_and_memlets()
    test_clone_map_body_renames_loop_bounds()
    for remove in (remove_dead_stores, remove_dead_assignments):
        for kind in ("stream read", "copy from stream", "callback"):
            test_dead_result_with_side_effects_kept(kind, remove)
        for kind in ("tasklet", "copy"):
            test_dead_result_without_side_effects_removed(kind, remove)
    for kind in ("stream read", "copy from stream", "callback"):
        test_value_with_side_effects_not_substituted(kind)
    test_select_does_not_speculate_side_effects("b = 2 * a", {"a": "S[0]"})
    test_select_does_not_speculate_side_effects("b = callback(a)", {"a": "A[i]"})
    test_select_does_not_speculate_side_effects("b = 2 * a", {"a": "A[i]"})
    test_select_arms_with_side_effects_not_hoisted("callback(a) + 1", 0)
    test_select_arms_with_side_effects_not_hoisted("a * 3 + 1", 1)
    test_side_effects_not_reordered_by_rolled_loop_fusion()
    test_stream_reads_not_rolled()
    test_loops_with_side_effects_not_fused()
    test_statement_with_side_effects_not_sunk()
    test_guards_not_paired_across_side_effects()
    test_conditions_reading_streams_left_alone(coarsen_guards)
    test_conditions_reading_streams_left_alone(hoist_condition_reads)
    test_stream_contents_unchanged_by_cleanup()
