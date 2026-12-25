# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A declined row-scan replacement must not fission: ``None`` means unchanged."""

import hashlib
import json

import dace
from dace.libraries.standard.nodes.scan import Scan
from dace.sdfg import nodes
from dace.transformation.dataflow import MapFission
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.offloading.batch_row_scans import BatchRowScans

N = dace.symbol("N", dtype=dace.int64, positive=True)


@dace.program
def map_of_scans(a: dace.float64[N, N], b: dace.float64[N, N]):
    for i in range(N):
        for j in range(1, N):
            b[i, j] = b[i, j - 1] + a[i, j]


def canonical_row_scan_sdfg() -> dace.SDFG:
    sdfg = map_of_scans.to_sdfg()
    canonicalize(sdfg, target="gpu", validate_all=False)
    sdfg.validate()
    return sdfg


def graph_hash(sdfg: dace.SDFG) -> str:
    return hashlib.sha256(json.dumps(sdfg.to_json(), sort_keys=True, default=str).encode()).hexdigest()


def test_successful_batch_reports_one_as_control():
    """One fissionable row map batches to a top-level segmented scan."""
    sdfg = canonical_row_scan_sdfg()
    candidates = [(state, entry, scan) for state in sdfg.states() for entry, scan in BatchRowScans.row_scan_maps(state)]
    assert len(candidates) == 1
    state, entry, _ = candidates[0]
    assert MapFission.can_be_applied_to(sdfg, map_entry=entry)
    assert BatchRowScans().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    scans = [(node, parent) for node, parent in sdfg.all_nodes_recursive() if isinstance(node, Scan)]
    assert len(scans) == 1
    scan, parent = scans[0]
    assert parent.entry_node(scan) is None
    assert scan.segments == N


def test_declined_replacement_reports_none_and_leaves_graph_unchanged():
    """A post-fission row check failure reports no change and mutates nothing."""
    sdfg = canonical_row_scan_sdfg()
    candidates = [(state, entry, scan) for state in sdfg.states() for entry, scan in BatchRowScans.row_scan_maps(state)]
    assert len(candidates) == 1
    state, entry, scan = candidates[0]
    assert MapFission.can_be_applied_to(sdfg, map_entry=entry)
    scan_edges = list(state.in_edges(scan)) + list(state.out_edges(scan))
    changed = []
    for name in sorted({edge.data.data for edge in scan_edges}):
        desc = sdfg.arrays[name]
        if desc.transient and isinstance(desc, dace.data.Array) and len(desc.shape) == 1:
            desc.strides = [2 * stride for stride in desc.strides]
            desc.total_size = 2 * desc.total_size
            changed.append(name)
    assert changed
    sdfg.validate()
    before = graph_hash(sdfg)
    before_descs = {
        name: (tuple(sdfg.arrays[name].shape), tuple(sdfg.arrays[name].strides), sdfg.arrays[name].total_size)
        for name in changed
    }
    assert BatchRowScans().apply_pass(sdfg, {}) is None
    assert graph_hash(sdfg) == before
    sdfg.validate()
    for name in changed:
        desc = sdfg.arrays[name]
        assert desc.transient
        assert (tuple(desc.shape), tuple(desc.strides), desc.total_size) == before_descs[name]
    assert not any(
        isinstance(node, nodes.MapEntry) and node.map.label.endswith("_fission")
        for node, _ in sdfg.all_nodes_recursive()
    )
    assert state.entry_node(scan) is not None


if __name__ == "__main__":
    test_successful_batch_reports_one_as_control()
    test_declined_replacement_reports_none_and_leaves_graph_unchanged()
