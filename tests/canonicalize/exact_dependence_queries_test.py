# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Repeated access geometries need one ISL query; a backward conflict still refuses distribution."""

from unittest import mock

import dace
from dace.sdfg.analysis import polyhedral_isl
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import exact_dependence

N = dace.symbol("N")


def two_block_loop(read_offset: str) -> tuple[LoopRegion, dace.SDFGState, dace.SDFGState]:
    sdfg = dace.SDFG("two_blocks")
    sdfg.add_symbol("N", dace.int64)
    for name in "abc":
        sdfg.add_array(name, [N + 1], dace.float64)
    loop = LoopRegion("l", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    first = loop.add_state("first", is_start_block=True)
    second = loop.add_state_after(first, "second")
    # Two stores of a[i] in the first block, three loads of it in the second: six pairs, one distinct
    for copy in range(2):
        tasklet = first.add_tasklet("store", {"x"}, {"y"}, "y = x")
        first.add_edge(first.add_read("b"), None, tasklet, "x", dace.Memlet("b[i]"))
        first.add_edge(tasklet, "y", first.add_write("a"), None, dace.Memlet("a[i]"))
    for copy in range(3):
        tasklet = second.add_tasklet("load", {"x"}, {"y"}, "y = x")
        second.add_edge(second.add_read("a"), None, tasklet, "x", dace.Memlet(f"a[i + {read_offset}]"))
        second.add_edge(tasklet, "y", second.add_write("c"), None, dace.Memlet("c[i]"))
    return loop, first, second


def count_queries(read_offset: str) -> tuple[bool, int]:
    loop, first, second = two_block_loop(read_offset)
    with mock.patch.object(
        polyhedral_isl, "is_domain_empty", autospec=True, side_effect=polyhedral_isl.is_domain_empty
    ) as query:
        verdict = exact_dependence.runs_whole_before(loop, first, second, "a")
    return verdict, query.call_count


def test_repeated_pairs_ask_once():
    assert count_queries("0") == (True, 1)


def test_backward_conflict_still_found():
    # The second block reads a[i + 1], which the first block of the next iteration stores: no split
    assert count_queries("1") == (False, 1)


if __name__ == "__main__":
    test_repeated_pairs_ask_once()
    test_backward_conflict_still_found()
