# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""# Reproducer: a buffer a nested loop carries is not an iteration-private expansion candidate.

The block loop of ICON's velocity tendencies shares ``maxvcfl`` with the level loop nested inside it. Expanding that
carried accumulator by the block index made the level loop's writes growing prefixes, so ``ParallelizeLoops`` refused
it and canonicalization left ``loop_jk_247`` as a loop. An expansion candidate must exclude a buffer a nested loop
writes; the level loop then lifts as a WCR reduction.

Runs as a script: no pytest fixtures.
"""

import dace
from dace.transformation.passes.canonicalize.dependences import Statement, expansion_candidates
from dace.transformation.passes.parallelization.parallelize_loops import ProbeSession, Verdict


class RefusingSession(ProbeSession):
    """A probe session that reports the loop as refused, so expansion is considered."""

    def verdict(
        self,
        loop: dace.sdfg.state.LoopRegion,
        arrays: frozenset[str] = frozenset(),
        reads: frozenset[str] = frozenset(),
        private: frozenset[str] = frozenset(),
        ignore_pin: bool = False,
    ) -> Verdict:
        return Verdict(False, None)


def build_nested_carry() -> tuple[dace.SDFG, dace.sdfg.state.LoopRegion]:
    """An outer loop whose inner loop reads and writes a shared transient accumulator."""
    sdfg = dace.SDFG("nested_carry")
    sdfg.add_transient("acc", (1,), dace.float64)
    outer = dace.sdfg.state.LoopRegion("outer", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)
    seed = outer.add_state("seed", is_start_block=True)
    tasklet = seed.add_tasklet("seed_acc", {}, {"out"}, "out = 0.0")
    seed.add_edge(tasklet, "out", seed.add_access("acc"), None, dace.Memlet("acc[0]"))
    inner = dace.sdfg.state.LoopRegion("inner", "j < 4", "j", "j = 0", "j = j + 1")
    outer.add_node(inner)
    outer.add_edge(seed, inner, dace.InterstateEdge())
    body = inner.add_state("body", is_start_block=True)
    update = body.add_tasklet("update_acc", {"prev"}, {"out"}, "out = prev + 1.0")
    body.add_edge(body.add_access("acc"), None, update, "prev", dace.Memlet("acc[0]"))
    body.add_edge(update, "out", body.add_access("acc"), None, dace.Memlet("acc[0]"))
    return sdfg, outer


def test_expansion_does_not_privatize_a_nested_loop_carry() -> None:
    built, outer = build_nested_carry()
    assert built.arrays["acc"].transient
    subset = dace.subsets.Range([(0, 0, 1)])
    nodes = list(outer.states())[:2]
    statements = [Statement(node=node, reads=(("acc", subset),), writes=(("acc", subset),)) for node in nodes]
    found = expansion_candidates(outer, statements, RefusingSession())
    assert found is None or "acc" not in found[0]


if __name__ == "__main__":
    test_expansion_does_not_privatize_a_nested_loop_carry()
