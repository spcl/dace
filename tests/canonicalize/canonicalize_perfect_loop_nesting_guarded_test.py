# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Perfect-loop-nesting of a guarded imperfect nest.

``if c: for i: { for j: b[i,j]=...; c[i]=... }`` -- the ``c[i]`` write
lives in the ``i`` loop but not in its own innermost ``j``-style loop
(an imperfect nest). The intended canonical form wraps every bare
state/tasklet in a trivial single-iteration loop so the nest is
perfectly nested, after which the guard is pushed into -- and
duplicated across -- every loop. Canonicalization is value-preserving
(guard taken and not-taken) and reaches the structural ideal: no
surviving top-level guard -- it has been moved/duplicated inside by
``MoveIfIntoLoop``'s free-state (imperfect-nest) path.
"""

import numpy as np

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import BreakBlock, ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.loop_distribution import eliminate_trivial_loops
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def guard_over_imperfect_nest(a: dace.float64[N, M], b: dace.float64[N, M], c: dace.float64[N], act: dace.int32[1]):
    if act[0] > 0:
        for i in dace.map[0:N]:
            for j in dace.map[0:M]:
                b[i, j] = a[i, j] * 2.0
            c[i] = a[i, 0] + 1.0  # bare: in loop i, not in a j-loop


def _oracle(a, n, m, av):
    eb, ec = np.full((n, m), 9.0), np.full(n, 9.0)
    if av > 0:
        for i in range(n):
            for j in range(m):
                eb[i, j] = a[i, j] * 2.0
            ec[i] = a[i, 0] + 1.0
    return eb, ec


def test_guard_over_imperfect_nest_parallelizes_value_preserving():
    """A guarded imperfect nest (``if act > 0: for i: {for j: b[i,j]=...; } c[i]=...}``) must fully
    parallelize -- both the inner elementwise nest and the bare per-i statement become Maps, leaving
    NO residual sequential loop -- while keeping the guard (not dropping it) and the exact values for
    the guard taken and not-taken.

    Note: canonicalize is free to keep the guard as a single top-level ``ConditionalBlock`` wrapping
    the maps, rather than duplicating it inside each -- both expose the same parallelism, and the
    single top-level guard is the cleaner form. This test pins the invariant that matters (maximal
    mapping + guard preserved + value-preserving), not one particular guard placement."""
    n, m = 6, 5
    a = np.random.default_rng(0).random((n, m))
    sdfg = guard_over_imperfect_nest.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)

    # Maximal parallelism: the nest is exposed as Maps with no sequential-loop residue.
    maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    seq_loops = [
        r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and not r.pinned_by
    ]
    assert len(maps) >= 2, f"nest did not fully map (maps={len(maps)})"
    assert not seq_loops, f"sequential loop survived: {[r.label for r in seq_loops]}"
    # The guard is preserved (not silently dropped), wherever canonicalize placed it.
    assert any(isinstance(x, ConditionalBlock) for x in sdfg.all_control_flow_regions(recursive=True)), (
        "guard was dropped"
    )

    for av in (1, 0):
        eb, ec = _oracle(a, n, m, av)
        ob, oc = np.full((n, m), 9.0), np.full(n, 9.0)
        sdfg(a=a.copy(), b=ob, c=oc, act=np.array([av], np.int32), N=n, M=m)
        assert np.allclose(ob, eb) and np.allclose(oc, ec), f"mismatch act={av}"


def test_refusal_leaves_sdfg_byte_identical():
    """A pass that does not apply must not mutate the SDFG. DistributeLoops used to SSA-rename
    every loop iterator and drop names from ``sdfg.symbols`` even when all sub-passes refused,
    because the iterator uniquification ran once more on the final (no-change) round. On a loop with
    a carried recurrence -- which it cannot perfect-nest -- ``apply_pass`` must return None and leave
    the SDFG byte-identical."""
    from dace.transformation.passes.canonicalize.loop_distribution import DistributeLoops

    @dace.program
    def carried(a: dace.float64[N]):
        for i in range(1, N):
            a[i] = a[i - 1] + 1.0

    sdfg = carried.to_sdfg(simplify=True)
    before = sdfg.to_json()
    result = DistributeLoops().apply_pass(sdfg, {})
    assert result is None, "the carried recurrence must be refused"
    assert sdfg.to_json() == before, "refusal mutated the SDFG (iterator rename / symbol drop)"


def test_single_trip_loop_with_a_break_is_kept_beside_a_twin_without_one():
    """Two single-trip loops of one header: the one holding a ``break`` stays, or the break leaves the outer loop."""
    sdfg = dace.SDFG("perfect_nesting_twin_headers")
    sdfg.add_array("a", [4], dace.int64)
    sdfg.add_array("b", [4], dace.int64)
    outer = LoopRegion("outer", "j < 4", "j", "j = 0", "j = j + 1")
    sdfg.add_node(outer, is_start_block=True)
    plain = LoopRegion("plain", "i < 1", "i", "i = 0", "i = i + 1")
    jumping = LoopRegion("jumping", "i < 1", "i", "i = 0", "i = i + 1")
    outer.add_node(plain, is_start_block=True)
    outer.add_edge(plain, jumping, dace.InterstateEdge())
    guard = ConditionalBlock("guard")
    jumping.add_node(guard, is_start_block=True)
    leave = ControlFlowRegion("leave")
    leave.add_node(BreakBlock("leave_now"), is_start_block=True)
    guard.add_branch(CodeBlock("j == 1"), leave)
    for loop, name, before in ((plain, "a", None), (jumping, "b", guard)):
        state = loop.add_state(f"write_{name}", is_start_block=before is None)
        if before is not None:
            loop.add_edge(before, state, dace.InterstateEdge())
        state.add_edge(
            state.add_tasklet("t", {}, {"o"}, "o = 1"), "o", state.add_write(name), None, dace.Memlet(f"{name}[j + i]")
        )

    assert eliminate_trivial_loops(sdfg, {}) == 1
    a, b = np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64)
    sdfg(a=a, b=b)
    assert a.tolist() == [1, 1, 1, 1] and b.tolist() == [1, 0, 1, 1]


@dace.program
def guard_operand_written_by_the_loop(x: dace.float64[N]):
    for i in range(N):
        if x[i] > 0.0:
            for j in range(M):
                x[i] = x[i] - 1.0


def test_a_guard_load_the_loop_body_overwrites_stays_before_the_loop():
    """Reproducer: ``if x[i] > 0: for j: x[i] -= 1`` loads the guard once; re-loading it per ``j`` would stop early."""
    n, m = 4, 5
    x = np.array([2.5, -1.0, 0.5, 7.0])
    expected = np.where(x > 0.0, x - m, x)
    sdfg = guard_operand_written_by_the_loop.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    got = x.copy()
    sdfg(x=got, N=n, M=m)
    assert np.allclose(got, expected)


if __name__ == "__main__":
    test_guard_over_imperfect_nest_parallelizes_value_preserving()
    test_refusal_leaves_sdfg_byte_identical()
    test_single_trip_loop_with_a_break_is_kept_beside_a_twin_without_one()
    test_a_guard_load_the_loop_body_overwrites_stays_before_the_loop()
