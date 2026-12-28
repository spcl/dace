# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Regression: ``TrivialLoopElimination`` must not eliminate a ZERO-trip loop.

polybench ``nussinov`` walks a triangular domain::

    for i in range(N - 1, -1, -1):
        for j in range(i + 1, N):
            ...  table[i, j] = max(table[i, j], ...)

At the LAST outer iteration ``i = N-1`` the inner loop is ``for j in range(N, N)`` --
provably EMPTY. Best-effort peeling materializes that boundary
iteration as its own loop, so the pipeline is left holding a literal zero-trip
``for j = N; j < N; j += 1``.

``TrivialLoopElimination.can_be_applied`` classified that loop as trivial and spliced
its body into the parent with ``j = N``. Its guard only ever rejected loops running
TWO-or-more times::

    if stride > 0 and start + stride < end + 1:   # ``get_loop_end`` is INCLUSIVE
        return False

For the empty loop ``start = N``, ``end = N - 1``, ``stride = 1``, so the test reads
``N + 1 < N`` -> False -> "trivial". Nothing checked that the loop runs at ALL, so a
zero-trip loop passed and its body was fabricated into existence at ``j = N``, one
column past the end of ``table[N, N]``::

    dace.sdfg.validation.InvalidSDFGEdgeError: Memlet subset out-of-bounds
      memlet  : table[N - 1, N]
      data    : table   shape=(N, N)
      axis 1  : max element N   vs bound N

(The exception's ``__str__`` re-raises on a stale node id, masking the message as
``<exception str() failed>`` -- hence the explicit ``.message`` assert style here.)

The fix requires a provable FIRST iteration before eliminating (``start <= end`` for a
positive stride, ``start >= end`` for a negative one); an undecidable comparison refuses,
which is the sound direction. Genuinely single-trip loops (``range(1, 2)``, and the
``for tv = 0; tv < 1`` wrappers ``MoveIfIntoLoop`` emits for the ``untrivialize`` stage
to splice back out) are unaffected -- their ``start == end``.
"""

import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.trivial_loop_elimination import TrivialLoopElimination
from dace.transformation.passes.canonicalize import canonicalize
from dace.transformation.passes.parallelization.wavefront.skew import SKEW_P_PREFIX

N = dace.symbol("N", dace.int64)


def _zero_trip_sdfg() -> dace.SDFG:
    """``for j = N; j < N; j += 1`` writing ``table[N-1, j]`` -- nussinov's inner loop at
    the peeled ``i = N-1``, reduced to the smallest SDFG that carries the defect."""
    N = dace.symbol("N", nonnegative=True)
    sdfg = dace.SDFG("zero_trip_loop")
    sdfg.add_array("table", [N, N], dace.int32)
    sdfg.add_symbol("j", dace.int64)

    loop = LoopRegion("jloop", "j < N", "j", "j = N", "j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("set", {}, {"out"}, "out = 1")
    body.add_edge(tasklet, "out", body.add_write("table"), None, dace.Memlet(data="table", subset="N - 1, j"))
    return sdfg


def test_trivial_loop_elimination_deletes_zero_trip_loop():
    """The unit regression: a provably empty loop must never run its body.

    The original defect spliced the body out with ``j = N`` substituted, rewriting the write
    memlet to the out-of-bounds ``table[N - 1, N]``. The contract since is that a PROVABLE
    zero-trip loop is deleted outright (user ruling 2026-08-18): the loop disappears, its body
    with it, and no ``table`` access -- in-bounds or not -- survives.
    """
    sdfg = _zero_trip_sdfg()
    applied = sdfg.apply_transformations_repeated([TrivialLoopElimination])
    assert applied == 1, "TrivialLoopElimination must delete a provably zero-trip loop"

    assert not [b for b in sdfg.all_control_flow_blocks() if isinstance(b, LoopRegion)]
    memlets = [e.data for state in sdfg.states() for e in state.edges() if e.data.data == "table"]
    assert not memlets, f"zero-trip body survived: table[{memlets[0].subset if memlets else ''}]"
    sdfg.validate()


def test_trivial_loop_elimination_still_eliminates_single_trip_loop():
    """Guard the fix against over-refusal: a genuine one-iteration loop still folds.

    ``for j = N-1; j < N; j += 1`` runs exactly once (``start == end == N-1``), so the
    added first-iteration check must not reject it.
    """
    N = dace.symbol("N", nonnegative=True)
    sdfg = dace.SDFG("single_trip_loop")
    sdfg.add_array("table", [N, N], dace.int32)
    sdfg.add_symbol("j", dace.int64)

    loop = LoopRegion("jloop", "j < N", "j", "j = N - 1", "j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("set", {}, {"out"}, "out = 1")
    body.add_edge(tasklet, "out", body.add_write("table"), None, dace.Memlet(data="table", subset="N - 1, j"))

    assert sdfg.apply_transformations_repeated([TrivialLoopElimination]) == 1, (
        "a genuine single-iteration loop must still be eliminated"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-x", "-q"])


@dace.program
def nussinov_fill(seq: dace.int32[N], table: dace.int32[N, N]):
    for i in range(N - 1, -1, -1):
        for j in range(i + 1, N):
            table[i, j] = max(table[i, j], table[i, j - 1])
            if i + 1 < N:
                table[i, j] = max(table[i, j], table[i + 1, j])
                if i < j - 1:
                    pair = 0
                    if seq[i] + seq[j] == 3:
                        pair = 1
                    table[i, j] = max(table[i, j], table[i + 1, j - 1] + pair)
                else:
                    table[i, j] = max(table[i, j], table[i + 1, j - 1])
            for k in range(i + 1, j):
                table[i, j] = max(table[i, j], table[i, k] + table[k + 1, j])


def test_the_nussinov_table_fill_is_skewed_into_a_parallel_wavefront():
    sdfg = nussinov_fill.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")

    skewed = [
        node.map
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.params[0].startswith(SKEW_P_PREFIX)
    ]
    assert skewed
