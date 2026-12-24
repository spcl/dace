# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""An empty memlet only orders: it makes an access node neither written nor read."""

import dace
from dace.transformation.passes.cpu_specialization.recompute_oversized_intermediates import reader_counts
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator


def ordered_read() -> tuple[dace.SDFG, dace.SDFGState, dace.nodes.MapEntry]:
    """A map reads ``a``, which a tasklet only orders itself before; ``b`` only orders a later tasklet."""
    sdfg = dace.SDFG("ordering_edges")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("b", [4], dace.float64)
    state = sdfg.add_state()
    before = state.add_tasklet("before", set(), set(), "pass")
    after = state.add_tasklet("after", set(), set(), "pass")
    read, write = state.add_access("a"), state.add_access("b")
    entry, exit_node = state.add_map("copy", dict(i="0:4"))
    body = state.add_tasklet("body", {"x"}, {"y"}, "y = x")
    state.add_nedge(before, read, dace.Memlet())
    state.add_memlet_path(read, entry, body, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(body, exit_node, write, src_conn="y", memlet=dace.Memlet("b[i]"))
    state.add_nedge(write, after, dace.Memlet())
    return sdfg, state, entry


def test_an_ordering_edge_into_a_node_is_no_write_before_the_map():
    _, state, entry = ordered_read()
    assert not OffloadToAccelerator.written_before(state, entry, "a")


def test_an_ordering_edge_out_of_a_node_is_no_read():
    sdfg, _, _ = ordered_read()
    assert reader_counts(sdfg) == {"a": 1}


if __name__ == "__main__":
    test_an_ordering_edge_into_a_node_is_no_write_before_the_map()
    test_an_ordering_edge_out_of_a_node_is_no_read()
