# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A copy edge's memlet names one of its two ends, and ``subset`` belongs to that end. Every pass that asks what a
copy reads or writes must answer the same for both spellings."""

import numpy as np
import pytest

import dace
from dace import Memlet
from dace.sdfg import SDFG, SDFGState
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize import dead_stores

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


if __name__ == "__main__":
    for case in [f for name, f in list(globals().items()) if name.startswith("test_")]:
        for names in NAMES:
            case(names)
