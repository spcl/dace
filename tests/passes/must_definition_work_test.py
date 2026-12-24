# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A must-definition query reads the names of a write once, however many blocks it flows through."""

from unittest import mock

import dace
from dace import symbolic
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.scalar_fission import AccessIndex, MustDefinition, SubsetAccesses


def name_reads(blocks: int) -> int:
    """How often the query reads the names of a subset bound, for a write that flows through ``blocks`` blocks."""
    sdfg = dace.SDFG("chain")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("tmp", ["N"], dace.float64, transient=True)
    loop = LoopRegion("outer", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    last = loop.add_state(is_start_block=True)
    value = last.add_tasklet("zero", {}, {"out"}, "out = 0.0")
    last.add_edge(value, "out", last.add_write("tmp"), None, dace.Memlet("tmp[i]"))
    for index in range(blocks):
        block = loop.add_state(f"s{index}")
        loop.add_edge(last, block, dace.InterstateEdge(assignments={"k": "i"}))
        last = block
    facts = sdfg.facts()
    reads = symbolic.arrays
    with mock.patch.object(symbolic, "arrays", autospec=True, side_effect=reads) as asked:
        assert not MustDefinition(SubsetAccesses("tmp", facts), AccessIndex(sdfg)).exposed(loop)
    return asked.call_count


def test_the_names_of_a_write_are_read_once():
    assert name_reads(20) == name_reads(2)


if __name__ == "__main__":
    test_the_names_of_a_write_are_read_once()
