# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``writes_scanned_segments`` walks the whole SDFG for scans only where the map's body writes at an offset it reads."""

from unittest import mock

import dace
from dace.transformation.dataflow.map_for_loop import writes_scanned_segments
from dace.transformation.passes.analysis import array_facts


def test_a_body_that_writes_at_its_own_index_asks_for_no_scan():
    body = dace.SDFG("body")
    body.add_array("a", [1], dace.float64)
    body.add_array("b", [1], dace.float64)
    inner = body.add_state(is_start_block=True)
    copy = inner.add_tasklet("copy", {"x"}, {"y"}, "y = x")
    inner.add_edge(inner.add_read("a"), None, copy, "x", dace.Memlet("a[0]"))
    inner.add_edge(copy, "y", inner.add_write("b"), None, dace.Memlet("b[0]"))

    sdfg = dace.SDFG("own_index")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit = state.add_map("m", {"i": "0:8"})
    nest = state.add_nested_sdfg(body, {"a"}, {"b"})
    state.add_memlet_path(state.add_read("A"), entry, nest, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(nest, exit, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))

    with mock.patch.object(array_facts, "write_edges", wraps=array_facts.write_edges) as walked:
        assert not writes_scanned_segments(state, entry)
    assert walked.call_count == 0


if __name__ == "__main__":
    test_a_body_that_writes_at_its_own_index_asks_for_no_scan()
