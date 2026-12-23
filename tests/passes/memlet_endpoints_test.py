# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A copy edge's memlet names one of its two ends, and ``subset`` belongs to that end. Every pass that asks what a
copy reads or writes must answer the same for both spellings."""

import numpy as np
import pytest
from ordered_set import OrderedSet

import dace
from dace import Memlet
from dace.sdfg import SDFG, SDFGState, nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize import dead_stores
from dace.transformation.passes.canonicalize.reroll_unrolled_loops import RerollUnrolledLoops
from dace.transformation.passes.parallelization.contracts import guarded_scatter
from dace.transformation.passes.vectorization.widen_accesses import WidenAccesses

NAMES = ("source", "destination")

def copy(state: SDFGState, src, dst, src_subset: str, dst_subset: str, names: str, wcr=None):
    """``src[src_subset] -> dst[dst_subset]``, the memlet named after ``names``."""
    named, here, there = (src, src_subset, dst_subset) if names == "source" else (dst, dst_subset, src_subset)
    return state.add_edge(src, None, dst, None, Memlet(data=named.data, subset=here, other_subset=there, wcr=wcr))


def one_loop(sdfg: SDFG, end: str = "N") -> LoopRegion:
    loop = LoopRegion("loop", f"i < {end}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    return loop


@pytest.mark.parametrize("names", NAMES)
def test_dead_store_elimination_compares_the_written_elements(names):
    """Two stores in different columns are no kill, whichever end the copies name."""
    sdfg = SDFG("dead_store")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [5, 2], dace.float64)
    loop = one_loop(sdfg, "4")
    first = loop.add_state("first", is_start_block=True)
    copy(first, first.add_read("A"), first.add_write("B"), "0", "i + 1, 0", names)
    second = loop.add_state_after(first, "second")
    copy(second, second.add_read("A"), second.add_write("B"), "0", "i, 1", names)

    dead_stores.EliminateDeadStores().apply_pass(sdfg, {})
    b = np.zeros((5, 2))
    sdfg(A=np.array([7.0]), B=b)

    expected = np.zeros((5, 2))
    expected[1:, 0] = 7
    expected[:4, 1] = 7
    np.testing.assert_array_equal(b, expected)


@pytest.mark.parametrize("names", NAMES)
def test_scatter_index_found_behind_a_copy_store(names):
    """``out[idx[i]] = tmp`` written as a copy scatters through ``idx``."""
    sdfg = SDFG("scatter_copy")
    sdfg.add_array("idx", ["N"], dace.int32)
    sdfg.add_array("out", ["N"], dace.float64)
    sdfg.add_transient("tmp", [1, 1], dace.float64)
    sdfg.add_symbol("s", dace.int32)
    loop = one_loop(sdfg)
    head = loop.add_state("head", is_start_block=True)
    body = loop.add_state("body")
    loop.add_edge(head, body, dace.InterstateEdge(assignments={"s": "idx[i]"}))
    copy(body, body.add_read("tmp"), body.add_write("out"), "0, 0", "s", names)

    found = guarded_scatter._scatter_idx_targets_for_loop(loop, sdfg)

    assert found == {"idx": ({"out"}, None)}


@pytest.mark.parametrize("names", NAMES)
def test_scatter_own_slot_reads_compare_the_written_slot(names):
    """A store to ``out[0]`` beside a read of ``out[s]`` is not one slot."""
    sdfg = SDFG("own_slot")
    sdfg.add_array("out", ["N"], dace.float64)
    sdfg.add_transient("tmp", ["N"], dace.float64)
    sdfg.add_scalar("x", dace.float64)
    sdfg.add_symbol("s", dace.int32)
    loop = one_loop(sdfg)
    state = loop.add_state("body", is_start_block=True)
    copy(state, state.add_read("tmp"), state.add_write("out"), "s", "0", names)
    tasklet = state.add_tasklet("use", {"v"}, {"o"}, "o = v")
    state.add_edge(state.add_read("out"), None, tasklet, "v", Memlet("out[s]"))
    state.add_edge(tasklet, "o", state.add_write("x"), None, Memlet("x[0]"))

    assert guarded_scatter.own_slot_reads(loop, sdfg, {"out"}, {}) == frozenset()


@pytest.mark.parametrize("names", NAMES)
def test_widening_folds_the_copied_private_element(names):
    """``priv[3] -> oc[0]`` folds ``priv[3]`` into ``oc[0]``."""
    sdfg = SDFG("copyback")
    sdfg.add_transient("priv", [4], dace.float64)
    sdfg.add_array("oc", [1], dace.float64)
    state = sdfg.add_state()
    edge = copy(state, state.add_access("priv"), state.add_access("oc"), "3", "0", names)

    WidenAccesses(widths=(4,))._rewrite_copyback_to_fold(state, edge, "oc", "__in1 + __in2")

    (tasklet,) = [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]
    reads = {e.dst_conn: (e.data.data, str(e.data.subset)) for e in state.in_edges(tasklet)}
    assert reads == {"__in1": ("oc", "0"), "__in2": ("priv", "3")}
    assert [str(e.data.subset) for e in state.out_edges(tasklet)] == ["0"]


@pytest.mark.parametrize("names", NAMES)
def test_reroll_keeps_both_ends_of_the_copy_behind_a_collapsed_merge(names):
    """``tmp = max(L[1]); C[2] = tmp`` collapses to the copy ``L[1] -> C[2]``."""
    sdfg = SDFG("collapse")
    sdfg.add_array("L", [2], dace.float64)
    sdfg.add_array("C", [4], dace.float64)
    sdfg.add_transient("tmp", [1], dace.float64)
    state = sdfg.add_state()
    merge = state.add_tasklet("merge", {"a"}, {"o"}, "o = a")
    tmp = state.add_access("tmp")
    state.add_edge(state.add_read("L"), None, merge, "a", Memlet("L[1]"))
    state.add_edge(merge, "o", tmp, None, Memlet("tmp[0]"))
    copy(state, tmp, state.add_write("C"), "0", "2", names)

    RerollUnrolledLoops()._collapse_merge_tree(state, OrderedSet([merge]))
    sdfg.validate()
    c = np.zeros(4)
    sdfg(L=np.array([3.0, 8.0]), C=c)

    np.testing.assert_array_equal(c, [0.0, 0.0, 8.0, 0.0])


if __name__ == "__main__":
    for case in [f for name, f in list(globals().items()) if name.startswith("test_")]:
        for names in NAMES:
            case(names)
