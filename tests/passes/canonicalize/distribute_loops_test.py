# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for dependence-driven loop distribution (``DistributeLoops``).

``DistributeLoops`` splits a loop body into one loop per strongly connected component of its
shared dependence analysis (``canonicalize.dependences``), in dependence order. The unit half
pins the partition rule on hand-built dependence lists: forward dependences order, backward
flow orders its destination first, unknown ones couple, output dependences only order, cycles
merge, and ties break by least member index. The pass half drives the corpus nests (copied from the member test files, which keep
passing unchanged) and asserts STRUCTURE -- how many loops, in which order -- plus the values.
"""

import numpy as np
import sympy as sp

import dace
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.dependences import (
    Dependence,
    DepKind,
    Statement,
    components,
    dependences,
    splits_cleanly,
)
from dace.transformation.passes.canonicalize.loop_distribution import (
    DistributeLoops,
    dependence_component_groups,
)

N = dace.symbol("N")


def statements(count: int) -> list[Statement]:
    """Bare schedulable units: the partition only reads indices, never the nodes."""
    return [Statement(node=nodes.Tasklet(f"t{index}"), reads=(), writes=()) for index in range(count)]


def flow(src: int, dst: int, distance: tuple[sp.Basic, ...] | None) -> Dependence:
    """A flow dependence with a hand-picked distance."""
    return Dependence(src, dst, DepKind.FLOW, distance)


def anti(src: int, dst: int, distance: tuple[sp.Basic, ...] | None) -> Dependence:
    """An anti dependence with a hand-picked distance."""
    return Dependence(src, dst, DepKind.ANTI, distance)


def test_clean_split_needs_a_known_forward_distance():
    """The split rule, one case per row: unknown and backward couple, the rest order. Anti
    distances arrive ``(src - dst)``-signed (against the ``dependences`` docstring), so a backward
    anti dependence reports positive and a read-ahead one negative."""
    assert not splits_cleanly(DepKind.FLOW, None)
    assert splits_cleanly(DepKind.FLOW, (sp.Integer(0),))
    assert splits_cleanly(DepKind.FLOW, (sp.Integer(2),))
    assert not splits_cleanly(DepKind.FLOW, (sp.Integer(-1),))
    assert not splits_cleanly(DepKind.FLOW, (N - 1,))
    assert not splits_cleanly(DepKind.ANTI, None)
    assert splits_cleanly(DepKind.ANTI, (sp.Integer(0),))
    assert splits_cleanly(DepKind.ANTI, (sp.Integer(-2),))
    assert not splits_cleanly(DepKind.ANTI, (sp.Integer(1),))


def test_no_dependences_gives_singletons_in_order():
    """Independent statements each get their own loop, in program order."""
    assert components(statements(3), []) == [[0], [1], [2]]


def test_zero_flow_orders():
    """A same-iteration hand-off runs the producer loop before the consumer loop."""
    assert components(statements(2), [flow(0, 1, (sp.Integer(0),))]) == [[0], [1]]


def test_forward_carried_flow_orders():
    """A consumer reading an earlier iteration's write still runs after the producer loop."""
    assert components(statements(2), [flow(0, 1, (sp.Integer(1),))]) == [[0], [1]]


def test_unknown_flow_couples():
    """An unpinned footprint may read a later iteration's write, so the pair stays fused."""
    assert components(statements(2), [flow(0, 1, None)]) == [[0, 1]]


def test_backward_flow_orders_destination_first():
    """A consumer reading a LATER iteration's write runs BEFORE its producer: in the fused loop
    it reads the pre-loop value, so the consumer-first order reproduces it (read-ahead)."""
    assert components(statements(2), [flow(0, 1, (sp.Integer(-1),))]) == [[1], [0]]


def test_zero_anti_orders():
    """A same-iteration read-then-write keeps its order across two loops."""
    assert components(statements(2), [anti(0, 1, (sp.Integer(0),))]) == [[0], [1]]


def test_backward_anti_couples():
    """A reader of a write from an earlier iteration stays fused with its writer. The dependence
    reports ``(src - dst)``, so the backward carry arrives positive."""
    assert components(statements(2), [anti(0, 1, (sp.Integer(1),))]) == [[0, 1]]


def test_forward_anti_orders():
    """A read-ahead anti dependence reports negative and keeps its order across two loops."""
    assert components(statements(2), [anti(0, 1, (sp.Integer(-1),))]) == [[0], [1]]


def test_unknown_anti_couples():
    """An unpinned read-then-write may read across iterations, so the pair stays fused."""
    assert components(statements(2), [anti(0, 1, None)]) == [[0, 1]]


def test_output_only_orders():
    """Two writes to one container only order: the later write wins either way."""
    assert components(statements(2), [Dependence(0, 1, DepKind.OUTPUT, None)]) == [[0], [1]]


def test_self_dependences_do_not_couple():
    """A statement's dependence on itself never fuses it with another statement."""
    assert components(statements(2), [flow(0, 0, None), flow(1, 1, None)]) == [[0], [1]]


def test_cycle_merges():
    """Mutually dependent statements are one component, whichever way each edge points."""
    assert components(statements(2), [flow(0, 1, (sp.Integer(0),)), flow(1, 0, (sp.Integer(0),))]) == [[0, 1]]


def test_straddle_keeps_the_tie_after_the_component():
    """The coupled pair straddling an independent statement emits first: the tie breaks by least
    member index, so the independent middle statement never interleaves the component."""
    assert components(statements(3), [anti(0, 2, (sp.Integer(1),))]) == [[0, 2], [1]]


# Corpus nests, copied from tests/passes/canonicalize/dependences_test.py.


@dace.program
def per_iteration_producer(x: dace.float64[N, N], t: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(N):
        for j in range(N):
            x[j, i] = b[j, i] + 1.0
        for j in range(N):
            t[j, i] = x[j, i] * 2.0


@dace.program
def backward_carried(x: dace.float64[N, N], t: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(1, N):
        for j in range(N):
            t[j, i] = x[j, i - 1] * 2.0
        for j in range(N):
            x[j, i] = b[j, i] + 1.0


@dace.program
def chain_plus_independent(
    p: dace.float64[N, N], q: dace.float64[N, N], r: dace.float64[N, N], s: dace.float64[N, N], a: dace.float64[N, N]
):
    for i in range(N):
        for j in range(N):
            s[j, i] = a[j, i] * 4.0
        for j in range(N):
            p[j, i] = a[j, i] + 1.0
        for j in range(N):
            q[j, i] = p[j, i] * 2.0
        for j in range(N):
            r[j, i] = q[j, i] + 3.0


@dace.program
def straddled_component(x: dace.float64[N, N], t: dace.float64[N, N], s: dace.float64[N, N], a: dace.float64[N, N]):
    for i in range(1, N):
        for j in range(N):
            t[j, i] = x[j, i - 1] * 2.0
        for j in range(N):
            s[j, i] = a[j, i] * 4.0
        for j in range(N):
            x[j, i] = a[j, i] + 1.0


@dace.program
def forward_carried(x: dace.float64[N, N], y: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(1, N):
        for j in range(N):
            x[j, i] = b[j, i] + 1.0
        for j in range(N):
            y[j, i] = x[j, i - 1] * 2.0


def only_loop(sdfg: dace.SDFG) -> LoopRegion:
    """The SDFG's single top-level ``LoopRegion`` (all fixtures here have exactly one)."""
    return next(block for block in sdfg.nodes() if isinstance(block, LoopRegion))


def top_level_nests(sdfg: dace.SDFG) -> int:
    """How many top-level loops the SDFG holds."""
    return sum(1 for block in sdfg.nodes() if isinstance(block, LoopRegion))


def written_arrays(block) -> list[str]:
    """The non-transient containers ``block`` writes, in first-seen order."""
    names = []
    for state in block.states():
        for node in state.data_nodes():
            if state.in_degree(node) > 0 and not state.sdfg.arrays[node.data].transient and node.data not in names:
                names.append(node.data)
    return names


def emitted_write_order(sdfg: dace.SDFG) -> list[list[str]]:
    """What each distributed nest writes, in EXECUTION order -- the emitted component order."""
    return [
        written_arrays(block)
        for block in sdutil.dfs_topological_sort(sdfg, [sdfg.start_block])
        if isinstance(block, LoopRegion)
    ]


def run_matches_untransformed(program, transformed, size=6, seed=11) -> bool:
    """Whether ``transformed`` still computes what the untransformed program computes."""
    rng = np.random.default_rng(seed)
    names = [
        name for name, desc in program.to_sdfg(simplify=True).arglist().items() if isinstance(desc, dace.data.Array)
    ]
    inputs = {name: rng.random((size, size)) for name in names}

    reference = program.to_sdfg(simplify=True)
    expected = {name: arr.copy() for name, arr in inputs.items()}
    reference(**expected, N=size)
    got = {name: arr.copy() for name, arr in inputs.items()}
    transformed(**got, N=size)
    return all(np.allclose(expected[name], got[name]) for name in names)


def test_producer_consumer_components():
    """The per-iteration hand-off is two ordered components."""
    sdfg = per_iteration_producer.to_sdfg(simplify=True)
    statements, deps = dependences(only_loop(sdfg), ("i",))
    assert len(statements) == 2
    assert components(statements, deps) == [[0], [1]]


def test_backward_carry_components():
    """The backward carry fuses both statements into one component."""
    sdfg = backward_carried.to_sdfg(simplify=True)
    statements, deps = dependences(only_loop(sdfg), ("i",))
    assert len(statements) == 2
    assert components(statements, deps) == [[0, 1]]


def test_chain_components():
    """The chain links in order while the independent first child stands alone."""
    sdfg = chain_plus_independent.to_sdfg(simplify=True)
    statements, deps = dependences(only_loop(sdfg), ("i",))
    assert len(statements) == 4
    assert components(statements, deps) == [[0], [1], [2], [3]]


def test_straddled_components():
    """The dependence across the independent middle child fuses the outer two."""
    sdfg = straddled_component.to_sdfg(simplify=True)
    statements, deps = dependences(only_loop(sdfg), ("i",))
    assert len(statements) == 3
    assert components(statements, deps) == [[0, 2], [1]]


def test_forward_carried_components():
    """The consumer reading the previous iteration's write is its own later component."""
    sdfg = forward_carried.to_sdfg(simplify=True)
    statements, deps = dependences(only_loop(sdfg), ("i",))
    assert len(statements) == 2
    assert (0, 1) in [(dep.src, dep.dst) for dep in deps if dep.kind == DepKind.FLOW]
    assert components(statements, deps) == [[0], [1]]


def test_grouping_refuses_a_single_component():
    """A fused body is not a grouping: the pass has nothing to emit."""
    sdfg = backward_carried.to_sdfg(simplify=True)
    assert dependence_component_groups(only_loop(sdfg)) is None


def test_distributes_producer_consumer():
    """One loop per component, producer before consumer, values preserved."""
    sdfg = per_iteration_producer.to_sdfg(simplify=True)
    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert top_level_nests(sdfg) == 2
    assert emitted_write_order(sdfg) == [["x"], ["t"]]
    assert run_matches_untransformed(per_iteration_producer, sdfg)


def test_distributes_chain_and_independent():
    """Four components become four loops in program order, values preserved."""
    sdfg = chain_plus_independent.to_sdfg(simplify=True)
    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert top_level_nests(sdfg) == 4
    assert emitted_write_order(sdfg) == [["s"], ["p"], ["q"], ["r"]]
    assert run_matches_untransformed(chain_plus_independent, sdfg)


def test_keeps_backward_carry_fused():
    """The backward carry refuses: one loop in, one loop out, values preserved."""
    sdfg = backward_carried.to_sdfg(simplify=True)
    assert DistributeLoops().apply_pass(sdfg, {}) is None
    sdfg.validate()
    assert top_level_nests(sdfg) == 1
    assert run_matches_untransformed(backward_carried, sdfg)


def test_straddle_emits_component_before_independent():
    """The straddling component emits first, the independent sibling after, values preserved."""
    sdfg = straddled_component.to_sdfg(simplify=True)
    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert top_level_nests(sdfg) == 2
    assert emitted_write_order(sdfg) == [["t", "x"], ["s"]]
    assert run_matches_untransformed(straddled_component, sdfg)


def test_distributes_forward_carried():
    """The forward-carried hand-off splits: the consumer reads finished values either way."""
    sdfg = forward_carried.to_sdfg(simplify=True)
    assert DistributeLoops().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert top_level_nests(sdfg) == 2
    assert emitted_write_order(sdfg) == [["x"], ["y"]]
    assert run_matches_untransformed(forward_carried, sdfg)


if __name__ == "__main__":
    test_clean_split_needs_a_known_forward_distance()
    test_no_dependences_gives_singletons_in_order()
    test_zero_flow_orders()
    test_forward_carried_flow_orders()
    test_unknown_flow_couples()
    test_backward_flow_orders_destination_first()
    test_zero_anti_orders()
    test_backward_anti_couples()
    test_forward_anti_orders()
    test_unknown_anti_couples()
    test_output_only_orders()
    test_self_dependences_do_not_couple()
    test_cycle_merges()
    test_straddle_keeps_the_tie_after_the_component()
    test_producer_consumer_components()
    test_backward_carry_components()
    test_chain_components()
    test_straddled_components()
    test_forward_carried_components()
    test_grouping_refuses_a_single_component()
    test_distributes_producer_consumer()
    test_distributes_chain_and_independent()
    test_keeps_backward_carry_fused()
    test_straddle_emits_component_before_independent()
    test_distributes_forward_carried()
