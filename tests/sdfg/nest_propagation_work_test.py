# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Propagating through a nest derives no facts that nothing reads, and derives the rest once."""

from unittest import mock

import dace
from dace.sdfg.facts_analysis import FactsAnalysis
from dace.sdfg.propagation import propagate_memlets_nested_sdfg

def test_a_nest_without_control_flow_reads_derives_no_facts_for_them():
    inner = dace.SDFG("inner")
    inner.add_array("x", [4], dace.float64)
    inner.add_array("y", [4], dace.float64)
    body = inner.add_state()
    body.add_nedge(body.add_read("x"), body.add_write("y"), dace.Memlet("x[0:4]"))
    sdfg = dace.SDFG("outer")
    sdfg.add_array("A", [4], dace.float64)
    sdfg.add_array("B", [4], dace.float64)
    state = sdfg.add_state()
    nest = state.add_nested_sdfg(inner, {"x"}, {"y"})
    state.add_edge(state.add_read("A"), None, nest, "x", dace.Memlet("A[0:4]"))
    state.add_edge(nest, "y", state.add_write("B"), None, dace.Memlet("B[0:4]"))
    facts_at = FactsAnalysis.facts_at
    with mock.patch.object(FactsAnalysis, "facts_at", autospec=True, side_effect=facts_at) as asked:
        propagate_memlets_nested_sdfg(sdfg, state, nest)
    blocks = [call.args[1] for call in asked.call_args_list]
    assert body in blocks and inner not in blocks


if __name__ == "__main__":
    test_a_nest_without_control_flow_reads_derives_no_facts_for_them()
