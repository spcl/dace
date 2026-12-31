# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A chain of copies within one array becomes one map when no copy writes what another reads or writes."""

import json

import numpy as np

import dace
from dace.transformation.passes.offloading.fuse_copy_chains import FuseCopyChains, copy_chains, fusible

N = dace.symbol("N")


@dace.program
def corner_copies(q: dace.float64[6, 6, N]):
    q[0, 0] = q[0, 5]
    q[1, 0] = q[1, 4]
    q[0, 1] = q[0, 4]


@dace.program
def dependent_copies(q: dace.float64[6, 6, N]):
    q[0, 0] = q[0, 5]
    q[0, 5] = q[1, 5]


def copy_edges(sdfg: dace.SDFG) -> int:
    return sum(
        1
        for state in sdfg.states()
        for e in state.edges()
        if isinstance(e.src, dace.nodes.AccessNode) and isinstance(e.dst, dace.nodes.AccessNode)
    )


def test_independent_copies_within_an_array_are_one_map():
    sdfg = corner_copies.to_sdfg(simplify=True)
    assert copy_edges(sdfg) == 3, "the frontend chains one copy per statement"
    assert FuseCopyChains().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert copy_edges(sdfg) == 0
    maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert len(maps) == 1 and [str(s) for s in maps[0].map.range.size()] == ["N"]

    q = np.random.default_rng(20261118).random((6, 6, 7))
    ref = q.copy()
    ref[0, 0], ref[1, 0], ref[0, 1] = ref[0, 5], ref[1, 4], ref[0, 4]
    sdfg(q=q, N=7)
    assert np.array_equal(q, ref)


def test_a_copy_overwriting_what_an_earlier_one_reads_keeps_its_order():
    sdfg = dependent_copies.to_sdfg(simplify=True)
    before = copy_edges(sdfg)
    assert before >= 2, "the frontend chains one copy per statement"
    assert FuseCopyChains().apply_pass(sdfg, {}) is None
    assert copy_edges(sdfg) == before, "the copies stay as they were, in their order"


def test_scalar_singleton_chain_is_left_alone():
    sdfg = dace.SDFG("scalar_singleton_chain")
    sdfg.add_array("q", [6], dace.float64)
    state = sdfg.add_state("copies", is_start_block=True)
    start, middle, end = (state.add_access("q") for _ in range(3))
    state.add_edge(start, None, middle, None, dace.Memlet(data="q", subset="0:1", other_subset="5:6"))
    state.add_edge(middle, None, end, None, dace.Memlet(data="q", subset="1:2", other_subset="4:5"))
    sdfg.validate()
    before = json.dumps(sdfg.to_json(), sort_keys=True, default=str)
    chains = copy_chains(state)
    assert len(chains) == 1 and len(chains[0]) == 2
    assert fusible(state, chains[0]) is None
    assert FuseCopyChains().apply_pass(sdfg, {}) is None
    sdfg.validate()
    assert json.dumps(sdfg.to_json(), sort_keys=True, default=str) == before
    assert copy_edges(sdfg) == 2
    maps = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert maps == []

    q = np.arange(6, dtype=np.float64)
    ref = q.copy()
    ref[5], ref[4] = ref[0], ref[1]
    sdfg(q=q)
    assert np.array_equal(q, ref)


if __name__ == "__main__":
    test_independent_copies_within_an_array_are_one_map()
    test_a_copy_overwriting_what_an_earlier_one_reads_keeps_its_order()
    test_scalar_singleton_chain_is_left_alone()
