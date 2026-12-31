# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for fusing coarse loops for data reuse, and refining loop-local transients, in schedule trees."""

from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace.sdfg.analysis.schedule_tree import treenodes as tn
from dace.sdfg.analysis.schedule_tree.passes import fuse_loops_for_reuse, refine_loop_local_transients
from dace.sdfg.analysis.schedule_tree.passes.common import repository_of
from dace.sdfg.analysis.schedule_tree.passes.loop_fusion import _rename_symbol
from dace.sdfg.memlet_utils import MemletSet

NI, NJ, NK = 4, 4, 16


def _tasklet(code: str, inputs: dict, outputs: dict) -> tn.TaskletNode:
    tasklet = dace.nodes.Tasklet("t", dict.fromkeys(inputs), dict.fromkeys(outputs), code)
    return tn.TaskletNode(
        node=tasklet,
        in_memlets={c: dace.Memlet(m) for c, m in inputs.items()},
        out_memlets={c: dace.Memlet(m) for c, m in outputs.items()},
    )


def _plane(body: list, name: str) -> tn.ForScope:
    """``for j in range(NJ): for i in range(NI): <body>``."""
    inner = dace.sdfg.state.LoopRegion(f"{name}_i", f"i < {NI}", "i", "i = 0", "i = i + 1")
    outer = dace.sdfg.state.LoopRegion(f"{name}_j", f"j < {NJ}", "j", "j = 0", "j = j + 1")
    return tn.ForScope(loop=outer, children=[tn.ForScope(loop=inner, children=body)])


def _tree(loops: list) -> tn.ScheduleTreeRoot:
    """Vertical loops ``for k in range(first, last + 1): <plane>``, one per ``(first, last, body)``, over arrays
    ``A`` to ``D`` of shape (NI, NJ, NK), a transient ``T`` of the same shape and a transient scalar ``t``."""
    sdfg = dace.SDFG("fusion")
    for name in "ABCD":
        sdfg.add_array(name, [NI, NJ, NK], dace.float64)
    sdfg.add_array("T", [NI, NJ, NK], dace.float64, transient=True)
    sdfg.add_scalar("t", dace.float64, transient=True)
    sdfg.add_state(is_start_block=True)
    stree = sdfg.as_schedule_tree()
    children = []
    for n, (first, last, body, var) in enumerate(loops):
        loop = dace.sdfg.state.LoopRegion(
            f"vertical{n}", f"{var} < {last + 1}", var, f"{var} = {first}", f"{var} = {var} + 1"
        )
        children.append(tn.ForScope(loop=loop, children=[_plane(body, f"plane{n}")]))
    stree.children = []
    stree.add_children(children)
    return stree


def _check(make: Callable[[], tn.ScheduleTreeRoot], fused: int, cache_bytes: int = 1024) -> list:
    stree, reference = make(), make()
    log = []
    assert fuse_loops_for_reuse(stree, cache_bytes=cache_bytes, log=log) == fused, log
    tn.validate_children_and_parents_align(stree, root=True)
    rng = np.random.default_rng(0)
    inputs = {name: rng.random((NI, NJ, NK)) for name in "ABCD"}
    results = []
    for tree in (reference, stree):
        arrays = {name: value.copy() for name, value in inputs.items()}
        tree.as_sdfg(simplify=dace.config.Config.get_bool("optimizer", "automatic_simplification"))(**arrays)
        results.append(arrays)
    for name in "ABCD":
        assert np.array_equal(results[0][name], results[1][name]), name
    return log


def _producer_consumer(
    read: str, var: str = "k", first: int = 1, last: int = NK - 1
) -> Callable[[], tn.ScheduleTreeRoot]:
    return lambda: _tree(
        [
            (0, NK - 1, [_tasklet("b = 2 * a", {"a": "A[i, j, k]"}, {"b": "B[i, j, k]"})], "k"),
            (first, last, [_tasklet("c = b + 1", {"b": read}, {"c": f"C[i, j, {var}]"})], var),
        ]
    )


@pytest.mark.parametrize("read", ["B[i, j, k]", "B[i, j, k - 1]"])
def test_fuse_producer_consumer(read: str) -> None:
    _check(_producer_consumer(read), fused=1)


def test_fuse_renames_loop_variable_and_guards_range() -> None:
    make = _producer_consumer("B[i, j, kk - 1]", var="kk", first=2)
    stree = make()
    assert fuse_loops_for_reuse(stree, cache_bytes=1024) == 1
    assert len([n for n in stree.preorder_traversal() if isinstance(n, tn.IfScope)]) == 1
    _check(make, fused=1)


@pytest.mark.parametrize("read_after, fused", [("k", 0), ("kk", 0), ("other", 1)])
def test_fuse_not_if_loop_variable_used_after(read_after: str, fused: int) -> None:
    """The fused loop ends at another value of ``k`` than the first loop did, and does not assign ``kk``."""
    stree = _producer_consumer("B[i, j, kk - 1]", var="kk", first=2)()
    stree.add_child(_tasklet(f"a = {read_after}", {}, {"a": "A[0, 0, 0]"}))
    log = []
    assert fuse_loops_for_reuse(stree, cache_bytes=1024, log=log) == fused
    assert fused or "loop variable" in log[0]


def test_fuse_not_forward_read() -> None:
    """The second loop reads ``B[k + 1]``, which the first computes only in its next iteration."""
    log = _check(_producer_consumer("B[i, j, k + 1]", first=0, last=NK - 2), fused=0)
    assert "B" in log[0]


def test_fuse_not_anti_dependence() -> None:
    """The first loop reads ``A[k - 1]``, which the second overwrites in the previous iteration."""
    make = lambda: _tree(
        [
            (1, NK - 1, [_tasklet("b = a", {"a": "A[i, j, k - 1]"}, {"b": "B[i, j, k]"})], "k"),
            (0, NK - 1, [_tasklet("o = b + 1", {"b": "B[i, j, k]"}, {"o": "A[i, j, k]"})], "k"),
        ]
    )
    log = _check(make, fused=0)
    assert "A" in log[0]


def _scalar_bodies(second_writes_first: bool) -> Callable[[], tn.ScheduleTreeRoot]:

    def make() -> tn.ScheduleTreeRoot:
        first = [
            _tasklet("o = 2 * a", {"a": "A[i, j, k]"}, {"o": "t[0]"}),
            _tasklet("b = x", {"x": "t[0]"}, {"b": "B[i, j, k]"}),
        ]
        second = [_tasklet("c = x + b", {"x": "t[0]", "b": "B[i, j, k]"}, {"c": "C[i, j, k]"})]
        if second_writes_first:
            second.insert(0, _tasklet("o = 3 * b", {"b": "B[i, j, k]"}, {"o": "t[0]"}))
        return _tree([(0, NK - 1, first, "k"), (0, NK - 1, second, "k")])

    return make


def test_fuse_with_shared_scalar_temporary() -> None:
    _check(_scalar_bodies(second_writes_first=True), fused=1)


def test_fuse_not_scalar_carried_between_loops() -> None:
    """The second loop reads the value of ``t`` the first loop left."""
    log = _check(_scalar_bodies(second_writes_first=False), fused=0)
    assert "t" in log[0]


def test_fuse_not_without_shared_data() -> None:
    make = lambda: _tree(
        [
            (0, NK - 1, [_tasklet("b = a", {"a": "A[i, j, k]"}, {"b": "B[i, j, k]"})], "k"),
            (0, NK - 1, [_tasklet("d = c", {"c": "C[i, j, k]"}, {"d": "D[i, j, k]"})], "k"),
        ]
    )
    log = _check(make, fused=0)
    assert "no shared data" in log[0]


def test_fuse_not_when_data_stays_in_cache() -> None:
    log = _check(_producer_consumer("B[i, j, k]"), fused=0, cache_bytes=1 << 20)
    assert "stays in cache" in log[0]


def test_fuse_not_when_iteration_overflows_cache() -> None:
    log = _check(_producer_consumer("B[i, j, k]"), fused=0, cache_bytes=256)
    assert "exceeds" in log[0]


def test_fuse_not_through_view() -> None:
    """The second loop reads what the first writes through a view, whose indices are not analyzed."""

    def make() -> tn.ScheduleTreeRoot:
        stree = _producer_consumer("Bv[i, j, k]", first=0)()
        stree.containers["Bv"] = dace.data.ArrayView(dace.float64, [NI, NJ, NK], transient=True)
        view = tn.ViewNode(
            target="Bv",
            source="B",
            memlet=dace.Memlet.from_array("B", stree.containers["B"]),
            src_desc=stree.containers["B"],
            view_desc=stree.containers["Bv"],
        )
        children = list(stree.children)
        stree.children = []
        stree.add_children([view] + children)
        return stree

    log = _check(make, fused=0)
    assert "B" in log[0]


def test_fuse_not_innermost_loops() -> None:
    """Loops whose bodies contain no loops are left to the vectorizer."""
    sdfg = dace.SDFG("innermost")
    sdfg.add_array("A", [NK], dace.float64)
    sdfg.add_array("B", [NK], dace.float64)
    sdfg.add_state(is_start_block=True)
    stree = sdfg.as_schedule_tree()
    loops = []
    for n, (inp, out) in enumerate([("A", "B"), ("B", "A")]):
        loop = dace.sdfg.state.LoopRegion(f"loop{n}", f"k < {NK}", "k", "k = 0", "k = k + 1")
        loops.append(tn.ForScope(loop=loop, children=[_tasklet("b = a + 1", {"a": f"{inp}[k]"}, {"b": f"{out}[k]"})]))
    stree.children = []
    stree.add_children(loops)
    assert fuse_loops_for_reuse(stree, cache_bytes=16) == 0


# ----------------------------------------------------------------------------------------------------------------------
# Refining loop-local transients
# ----------------------------------------------------------------------------------------------------------------------


def _run_equal(stree: tn.ScheduleTreeRoot, reference: tn.ScheduleTreeRoot) -> None:
    rng = np.random.default_rng(1)
    inputs = {name: rng.random((NI, NJ, NK)) for name in "ABCD"}
    results = []
    for tree in (reference, stree):
        arrays = {name: value.copy() for name, value in inputs.items()}
        tree.as_sdfg(simplify=dace.config.Config.get_bool("optimizer", "automatic_simplification"))(**arrays)
        results.append(arrays)
    for name in "ABCD":
        assert np.array_equal(results[0][name], results[1][name]), name


def _two_nests(read: str) -> tn.ScheduleTreeRoot:
    """``for k: [plane: T[i, j, k] = 2 * A[i, j, k]]; [plane: B[i, j, k] = <read of T>]``."""
    stree = _tree([(0, NK - 1, [_tasklet("o = 2 * a", {"a": "A[i, j, k]"}, {"o": "T[i, j, k]"})], "k")])
    loop = stree.children[0]
    loop.add_children([_plane([_tasklet("b = x + 1", {"x": read}, {"b": "B[i, j, k]"})], "second")])
    return stree


def test_refine_field_to_plane() -> None:
    stree, reference = _two_nests("T[i, j, k]"), _two_nests("T[i, j, k]")
    assert refine_loop_local_transients(stree) == 1
    assert tuple(stree.containers["T"].shape) == (NI, NJ, 1)
    _run_equal(stree, reference)


def _condition_tree(condition: str) -> tn.ScheduleTreeRoot:
    stree = _tree([])
    consumer = _tasklet("b = value", {"value": "T[0, 0, k]"}, {"b": "B[0, 0, k]"})
    guard = tn.IfScope(condition=dace.properties.CodeBlock(condition), children=[consumer])
    producer = _tasklet("b = a", {"a": "A[0, 0, k]"}, {"b": "T[0, 0, k]"})
    loop = dace.sdfg.state.LoopRegion("vertical", f"k < {NK}", "k", "k = 0", "k = k + 1")
    stree.add_children([tn.ForScope(loop=loop, children=[producer, guard])])
    return stree


def test_refine_condition_access() -> None:
    stree, reference = _condition_tree("T[0, 0, k] >= 0"), _condition_tree("T[0, 0, k] >= 0")
    guard = next(n for n in stree.preorder_traversal() if isinstance(n, tn.IfScope))

    assert refine_loop_local_transients(stree) == 1
    assert tuple(stree.containers["T"].shape) == (NI, NJ, 1)
    assert guard.condition.as_string == "(T[0, 0, 0] >= 0)"
    _run_equal(stree, reference)


def test_refine_condition_access_can_be_disabled() -> None:
    stree = _condition_tree("T[0, 0, k] >= 0")

    assert refine_loop_local_transients(stree, refine_in_conditions=False) == 0
    assert tuple(stree.containers["T"].shape) == (NI, NJ, NK)


def test_refine_condition_access_not_across_levels() -> None:
    stree = _condition_tree("T[0, 0, k - 1] >= 0")

    assert refine_loop_local_transients(stree) == 0
    assert tuple(stree.containers["T"].shape) == (NI, NJ, NK)


def test_refine_condition_read_before_written() -> None:
    """The condition reads ``T`` before the iteration writes it, i.e., the element of the level before."""

    def make() -> tn.ScheduleTreeRoot:
        guard = tn.IfScope(
            condition=dace.properties.CodeBlock("T[0, 0, k] >= 0"),
            children=[_tasklet("b = a", {"a": "A[0, 0, k]"}, {"b": "B[0, 0, k]"})],
        )
        producer = _tasklet("b = a", {"a": "A[0, 0, k]"}, {"b": "T[0, 0, k]"})
        loop = dace.sdfg.state.LoopRegion("vertical", f"k < {NK}", "k", "k = 0", "k = k + 1")
        stree = _tree([])
        stree.add_children([tn.ForScope(loop=loop, children=[guard, producer])])
        return stree

    assert refine_loop_local_transients(make()) == 0
    assert refine_loop_local_transients(make(), trust_reads=True) == 1


def test_refine_not_across_levels() -> None:
    """``T[k - 1]`` is read in the next iteration of the vertical loop."""
    make = lambda: _two_nests("T[i, j, k - 1]")
    stree = make()
    stree.children[0].loop = dace.sdfg.state.LoopRegion("vertical0", f"k < {NK}", "k", "k = 1", "k = k + 1")
    assert refine_loop_local_transients(stree) == 0


def test_refine_not_across_loops() -> None:
    """Written in one vertical loop and read in another."""
    make = lambda: _tree(
        [
            (0, NK - 1, [_tasklet("o = 2 * a", {"a": "A[i, j, k]"}, {"o": "T[i, j, k]"})], "k"),
            (0, NK - 1, [_tasklet("b = x", {"x": "T[i, j, k]"}, {"b": "B[i, j, k]"})], "k"),
        ]
    )
    assert refine_loop_local_transients(make()) == 0


def test_refine_not_read_before_written() -> None:
    """
    ``T`` is written on even levels only and read on every level: an odd level reads the element that no level wrote
    (zero here, as the program zero-initializes it), while a plane would hold the value of the level before.
    """

    def make() -> tn.ScheduleTreeRoot:
        guarded = tn.IfScope(
            condition=dace.properties.CodeBlock("k % 2 == 0"),
            children=[_tasklet("o = 2 * a", {"a": "A[i, j, k]"}, {"o": "T[i, j, k]"})],
        )
        stree = _tree([(0, NK - 1, [guarded], "k")])
        stree.children[0].add_children(
            [_plane([_tasklet("b = x + 1", {"x": "T[i, j, k]"}, {"b": "B[i, j, k]"})], "second")]
        )
        return stree

    assert refine_loop_local_transients(make()) == 0
    # Trusting reads (undefined before written, as with temporaries on the stack) refines it
    assert refine_loop_local_transients(make(), trust_reads=True) == 1


def test_refine_pointwise_to_scalar() -> None:
    body = lambda: [
        _tasklet("o = 2 * a", {"a": "A[i, j, k]"}, {"o": "T[i, j, k]"}),
        _tasklet("b = x + 1", {"x": "T[i, j, k]"}, {"b": "B[i, j, k]"}),
    ]
    stree, reference = _tree([(0, NK - 1, body(), "k")]), _tree([(0, NK - 1, body(), "k")])
    assert refine_loop_local_transients(stree) == 3
    assert isinstance(stree.containers["T"], dace.data.Scalar)
    _run_equal(stree, reference)


def test_fuse_then_refine() -> None:
    """Fusing a producer and its consumer makes their transient loop-local."""
    make = lambda: _tree(
        [
            (0, NK - 1, [_tasklet("o = 2 * a", {"a": "A[i, j, k]"}, {"o": "T[i, j, k]"})], "k"),
            (0, NK - 1, [_tasklet("b = x", {"x": "T[i, j, k]"}, {"b": "B[i, j, k]"})], "k"),
        ]
    )
    stree, reference = make(), make()
    assert fuse_loops_for_reuse(stree, cache_bytes=1024) == 1
    assert refine_loop_local_transients(stree) == 1
    assert tuple(stree.containers["T"].shape) == (NI, NJ, 1)
    _run_equal(stree, reference)


def test_renaming_the_loop_variable_keeps_the_memlet_set_of_a_library_call():
    """Reproducer: a ``MemletSet`` keeps its type and renamed subsets."""
    memlets = MemletSet([dace.Memlet("A[k]")])
    call = tn.LibraryCall(node=dace.nodes.LibraryNode("call"), in_memlets=memlets, out_memlets=MemletSet())
    _rename_symbol(call, "k", "kk")
    assert [str(memlet.subset) for memlet in call.in_memlets] == ["kk"]


# Reproducer (never remove): renaming read the facts of a plain set, which a call without connectors stores (#2673)
def test_renaming_the_loop_variable_accepts_the_plain_set_of_a_library_call():
    call = tn.LibraryCall(node=dace.nodes.LibraryNode("call"), in_memlets={dace.Memlet("A[k]")}, out_memlets=set())
    _rename_symbol(call, "k", "kk")
    assert [str(memlet.subset) for memlet in call.in_memlets] == ["kk"]


def test_a_tree_may_give_its_symbols_as_symbol_objects():
    root = tn.ScheduleTreeRoot(name="tree", children=[], symbols={"N": dace.symbol("N", dace.int64)})
    assert repository_of(root).symbols == {"N": dace.int64}


if __name__ == "__main__":
    test_renaming_the_loop_variable_keeps_the_memlet_set_of_a_library_call()
    test_fuse_producer_consumer("B[i, j, k - 1]")
    test_fuse_renames_loop_variable_and_guards_range()
    test_fuse_not_forward_read()
    test_fuse_not_anti_dependence()
    test_fuse_with_shared_scalar_temporary()
    test_fuse_not_scalar_carried_between_loops()
    test_fuse_not_without_shared_data()
    test_fuse_not_when_data_stays_in_cache()
    test_fuse_not_when_iteration_overflows_cache()
    test_fuse_not_through_view()
    test_fuse_not_innermost_loops()
    test_refine_field_to_plane()
    test_refine_condition_access()
    test_refine_condition_access_can_be_disabled()
    test_refine_condition_access_not_across_levels()
    test_refine_condition_read_before_written()
    test_refine_not_across_levels()
    test_refine_not_across_loops()
    test_refine_not_read_before_written()
    test_refine_pointwise_to_scalar()
    test_fuse_then_refine()
    test_fuse_not_if_loop_variable_used_after("k", 0)
    test_fuse_not_if_loop_variable_used_after("kk", 0)
    test_fuse_not_if_loop_variable_used_after("other", 1)
    test_renaming_the_loop_variable_keeps_the_memlet_set_of_a_library_call()
    test_renaming_the_loop_variable_accepts_the_plain_set_of_a_library_call()
    test_a_tree_may_give_its_symbols_as_symbol_objects()
