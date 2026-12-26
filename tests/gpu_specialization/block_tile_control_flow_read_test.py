# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A per-row hash table the lanes would fill strided but control flow probes (spgemm_hash, E1 job 772178)."""

import numpy as np
import pytest

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.move_array_out_of_kernel import MoveArrayOutOfKernel

K = dace.symbol("K")
TABLE = 512
KEYS = 8


@dace.program
def distinct_per_row(keys: dace.int64[K, KEYS], out: dace.int64[K]):
    for k in range(K):
        table = np.empty((TABLE,), dtype=np.int64)
        for t in range(TABLE):
            table[t] = -1
        distinct = 0
        for e in range(KEYS):
            key = keys[k, e]
            slot = key % TABLE
            probing = 1
            # Bounded, so a table the lanes split gives wrong counts instead of hanging the device
            steps = 0
            while probing == 1 and steps < TABLE:
                steps = steps + 1
                held = table[slot]
                if held == key:
                    probing = 0
                elif held == -1:
                    table[slot] = key
                    distinct = distinct + 1
                    probing = 0
                else:
                    slot = (slot + 1) % TABLE
        out[k] = distinct


def canonical_gpu() -> dace.SDFG:
    sdfg = distinct_per_row.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    return sdfg


def test_a_table_control_flow_probes_is_not_split_across_the_lanes():
    """Each lane would fill 1/256 of its own copy of ``table``: wrong probes, and 256 copies per row (~870 GB)."""
    sdfg = canonical_gpu()
    # What the device codegen allocates: one table per row, not one per lane
    MoveArrayOutOfKernel().apply_pass(sdfg, {})
    sizes = [
        dace.symbolic.evaluate(desc.total_size, {"K": 300})
        for nested in sdfg.all_sdfgs_recursive()
        for name, desc in nested.arrays.items()
        if name == "table"
    ]
    assert sizes and max(sizes) <= 300 * TABLE


@pytest.mark.gpu
def test_a_table_control_flow_probes_counts_what_numpy_does():
    cupy = pytest.importorskip("cupy")
    rng = np.random.default_rng(5)
    keys = rng.integers(0, 3 * TABLE, (300, KEYS))
    keys[:, 4:] = keys[:, :4]
    expected = np.array([len(set(row)) for row in keys.tolist()])
    out = cupy.zeros(300, np.int64)

    canonical_gpu()(keys=cupy.asarray(keys), out=out, K=300)

    np.testing.assert_array_equal(cupy.asnumpy(out), expected)


if __name__ == "__main__":
    test_a_table_control_flow_probes_is_not_split_across_the_lanes()
    test_a_table_control_flow_probes_counts_what_numpy_does()
