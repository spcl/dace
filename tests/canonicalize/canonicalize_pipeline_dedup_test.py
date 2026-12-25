# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Pipeline ownership checks for the canonicalization cleanups."""

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.pipeline import StructuralCleanup, canonicalize
from dace.transformation.passes.canonicalize.symbol_dedup import SymbolDedup

N = dace.symbol("N")


def duplicate_exposed_by_propagation_sdfg() -> dace.SDFG:
    """``y = idx[k]`` and ``z = idx[0]`` with ``k = 0``: only propagation exposes the duplicate."""
    sdfg = dace.SDFG("dedup_exposed_by_propagation")
    sdfg.add_array("idx", [8], dace.int64)
    sdfg.add_array("out", [2], dace.int64)
    for name in ("k", "y", "z"):
        sdfg.add_symbol(name, dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    mid = sdfg.add_state("mid")
    use = sdfg.add_state("use")
    sdfg.add_edge(start, mid, dace.InterstateEdge(assignments={"k": "0"}))
    sdfg.add_edge(mid, use, dace.InterstateEdge(assignments={"y": "idx[k]", "z": "idx[0]"}))
    tasklet = use.add_tasklet("read", {}, {"o0": dace.int64, "o1": dace.int64}, "o0 = y\no1 = z")
    use.add_edge(tasklet, "o0", use.add_write("out"), None, dace.Memlet("out[0]"))
    use.add_edge(tasklet, "o1", use.add_write("out"), None, dace.Memlet("out[1]"))
    sdfg.validate()
    return sdfg


def test_the_second_symbol_dedup_in_structural_cleanup_is_needed():
    """The first SymbolDedup cannot see ``idx[k] == idx[0]``; PropagateSymbols folds ``k`` and the second merges."""
    sdfg = duplicate_exposed_by_propagation_sdfg()
    dedup_results = []
    for unit in StructuralCleanup().units():
        if isinstance(unit, SymbolDedup):
            dedup_results.append(unit.apply_pass(sdfg, {}))
            if len(dedup_results) == 2:
                break
        else:
            unit.apply_pass(sdfg, {})

    assert dedup_results == [None, 1]
    assignments = [edge.data.assignments for edge in sdfg.all_interstate_edges() if edge.data.assignments]
    assert len(assignments) == 1 and len(assignments[0]) == 1
    assert list(assignments[0].values()) == ["idx[0]"]


@dace.program
def reverse_copy(a: dace.float64[N], b: dace.float64[N]):
    for i in range(N - 1, -1, -1):
        b[i] = a[i] + 1.0


def test_canonicalize_still_normalizes_negative_stride_through_iteration_domains():
    sdfg = reverse_copy.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)

    loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable]
    assert all(loop_analysis.get_loop_stride(loop) > 0 for loop in loops)
    assert sum(1 for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)) >= 1
    sdfg.validate()


if __name__ == "__main__":
    test_the_second_symbol_dedup_in_structural_cleanup_is_needed()
    test_canonicalize_still_normalizes_negative_stride_through_iteration_domains()
