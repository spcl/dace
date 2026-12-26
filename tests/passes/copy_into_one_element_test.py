# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The element a copy stores is the one its memlet names on the target side, whichever container the memlet names."""

import numpy as np
import pytest

import dace
from dace import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize

ROWS, COLUMNS = 16, 40


def nested_last_write(memlet: str) -> dace.SDFG:
    """``B[i, 0] = A[i, j]`` for ``j`` in ``0:COLUMNS`` and every ``i``: the last trip over ``j`` wins."""
    sdfg = dace.SDFG("nested_last_write_" + memlet[0])
    for name in ("A", "B"):
        sdfg.add_array(name, [ROWS, COLUMNS], dace.float64)
    rows = LoopRegion("rows", f"i < {ROWS}", "i", "i = 0", "i = i + 1")
    columns = LoopRegion("columns", f"j < {COLUMNS}", "j", "j = 0", "j = j + 1")
    sdfg.add_node(rows, is_start_block=True)
    rows.add_node(columns, is_start_block=True)
    state = columns.add_state("copy", is_start_block=True)
    state.add_nedge(state.add_read("A"), state.add_write("B"), dace.Memlet(memlet))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("memlet", ["A[i, j] -> [i, 0]", "B[i, 0] -> [i, j]"])
def test_the_last_trip_of_a_nested_loop_wins(memlet):
    sdfg = nested_last_write(memlet)
    canonicalize(sdfg, validate=True, target="cpu")
    for state in sdfg.states():
        for node in state.data_nodes():
            for edge in state.in_edges(node):
                if node.data == "B" and isinstance(edge.src, nodes.MapExit):
                    assert edge.src.map.range.num_elements() == ROWS
    a = np.random.default_rng(0).random((ROWS, COLUMNS))
    b, expected = np.zeros_like(a), np.zeros_like(a)
    expected[:, 0] = a[:, -1]
    sdfg(A=a.copy(), B=b)
    assert np.array_equal(b, expected)


if __name__ == "__main__":
    pytest.main([__file__])
