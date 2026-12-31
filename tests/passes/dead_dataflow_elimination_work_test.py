# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Whether a written container is read later is asked of its readers, not of every block after the write."""

from unittest import mock

import dace
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.analysis.reachability import BlockNumbering
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination


def chain(states: int) -> dace.SDFG:
    """A state writes ``kept`` and ``dead``, and only the last of ``states`` further states reads ``kept``."""
    sdfg = dace.SDFG("chain")
    for name in ("kept", "dead"):
        sdfg.add_scalar(name, dace.float64, transient=True)
    sdfg.add_array("out", [1], dace.float64)
    first = sdfg.add_state(is_start_block=True)
    for name in ("kept", "dead"):
        tasklet = first.add_tasklet(f"set_{name}", {}, {"o"}, "o = 1.0")
        first.add_edge(tasklet, "o", first.add_write(name), None, dace.Memlet(name))
    last = first
    for index in range(states):
        block = sdfg.add_state(f"s{index}")
        sdfg.add_edge(last, block, dace.InterstateEdge())
        last = block
    last.add_nedge(last.add_read("kept"), last.add_write("out"), dace.Memlet("kept"))
    return sdfg


def test_the_blocks_after_a_write_are_not_listed():
    sdfg = chain(20)
    listed = AssertionError("listed the descendants of a block")
    with mock.patch.object(BlockNumbering, "blocks_at", autospec=True, side_effect=listed):
        Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})
    assert [node.data for node in sdfg.start_block.data_nodes()] == ["kept"]
    sdfg.validate()


if __name__ == "__main__":
    test_the_blocks_after_a_write_are_not_listed()
