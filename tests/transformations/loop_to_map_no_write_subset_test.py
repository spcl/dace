# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``LoopToMap``'s SMT fallback must refuse a write it has no subset for, not crash on it.

``Memlet.get_dst_subset`` returns ``None`` whenever the memlet names its edge's SOURCE rather
than its destination -- an ``A -> B`` copy carrying ``A``'s subset resolves ``dst_subset`` to the
unset ``other_subset``. ``can_be_applied`` handles that for its own affine test (``bool(dst_subset)
and _check_range(...)``), but that guard is exactly what routes such an edge on to the SMT oracle,
which then dereferenced the ``None`` it was handed. On CloudSC that surfaced as
``AttributeError: 'NoneType' object has no attribute 'ndrange'`` raised out of ``ParallelizeLoops``
-- a crash in the middle of canonicalization, not a refusal.
"""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate import LoopToMap
from dace.transformation.interstate.loop_to_map import smt_proves_injective_write
from dace.transformation.passes.parallelization.parallelize_loops import ProbeSession

N = dace.symbol("N")


def test_the_oracle_refuses_a_write_with_no_subset():
    """The documented contract is conservative refusal; ``None`` must take that path.

    Asserted directly on the oracle because that is where the contract lives: every caller reaches
    it through the branch where the subset test already failed, so any of them can hand it a
    ``None``, and a guard added at one call site would leave the others exposed.
    """
    assert smt_proves_injective_write(None, dace.symbolic.pystr_to_symbolic("i"), 0, N - 1, 1) is False


def test_a_copy_carrying_the_source_subset_has_no_destination_subset():
    """The shape behind the ``None``: pin that this really is how such an edge resolves.

    Without this the test above is a statement about ``None`` in the abstract. Here a plain
    ``A -> B`` copy whose memlet names ``A`` is built and asked for its destination subset, which
    is what ``can_be_applied`` calls before deciding whether to consult the oracle.
    """
    sdfg = dace.SDFG("copy_named_after_source")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state("copy", is_start_block=True)
    src, dst = state.add_access("A"), state.add_access("B")
    edge = state.add_edge(src, None, dst, None, dace.Memlet(data="A", subset="0:N"))

    assert edge.data.get_dst_subset(edge, state) is None
    assert (
        smt_proves_injective_write(
            edge.data.get_dst_subset(edge, state), dace.symbolic.pystr_to_symbolic("i"), 0, N - 1, 1
        )
        is False
    )


@dace.program
def stored_and_read_in_a_map(a: dace.float64[N, N], p: dace.float64[N, N], q: dace.float64[N, N]):
    for b in range(N):
        for i in dace.map[0:N]:
            p[b, i] = 2.0 * a[b, i]
            q[b, i] = p[b, i] + 1.0


@dace.program
def stored_and_read_a_row_back(a: dace.float64[N, N], p: dace.float64[N, N], q: dace.float64[N, N]):
    for b in range(1, N):
        for i in dace.map[0:N]:
            p[b, i] = 2.0 * a[b, i]
            q[b, i] = p[b - 1, i] + 1.0


def store_through_a_node_in_the_map(sdfg: dace.SDFG) -> None:
    """Put a node of ``p`` on the edge of its store in the map, as map fusion does for the reads of the map: the memlet
    behind it names the outer side."""
    ((state, edge),) = [
        (state, e)
        for state in sdfg.states()
        for e in state.edges()
        if isinstance(e.dst, nodes.MapExit) and e.data.data == "p"
    ]
    inner = state.add_access("p")
    state.add_edge(edge.src, edge.src_conn, inner, None, dace.Memlet("p[b, i]"))
    state.add_edge(inner, None, edge.dst, edge.dst_conn, edge.data)
    state.remove_edge(edge)
    assert edge.data.src_subset is None
    sdfg.validate()


# Reproducer (never remove): the edge that hands the store of a node in a map on to the same container outside was
# taken for a read without a subset, AttributeError in LoopToMap (ICON solve_nh, block loop jb_1)
def test_a_node_in_a_map_that_hands_its_store_on_is_no_read():
    sdfg = stored_and_read_in_a_map.to_sdfg(simplify=True)
    store_through_a_node_in_the_map(sdfg)
    assert sdfg.apply_transformations_repeated(LoopToMap) == 1
    a = np.random.default_rng(0).uniform(size=(6, 6))
    p, q = np.zeros_like(a), np.zeros_like(a)
    sdfg(a=a, p=p, q=q, N=6)
    assert np.array_equal(p, 2.0 * a) and np.array_equal(q, 2.0 * a + 1.0)


# Reproducer (never remove): the second probe of a refused loop checks the recorded reason again, and raised the same
# AttributeError there
def test_a_refused_loop_with_such_a_node_can_be_probed_again():
    sdfg = stored_and_read_a_row_back.to_sdfg(simplify=True)
    store_through_a_node_in_the_map(sdfg)
    # The node that reads the row before comes last, so that the edge without a source subset is asked about first
    ((state, first),) = [(s, n) for s in sdfg.states() for n in s.source_nodes() if getattr(n, "data", None) == "p"]
    last = state.add_read("p")
    for edge in list(state.out_edges(first)):
        state.add_edge(last, edge.src_conn, edge.dst, edge.dst_conn, edge.data)
    state.remove_node(first)
    (loop,) = [region for region in sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)]
    session = ProbeSession()
    for unused in range(2):
        lift = LoopToMap()
        lift.loop = loop
        assert not session.bind(lift, sdfg).probe()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
