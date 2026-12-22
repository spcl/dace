# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ChunkStreamCompaction: a lifted stream compaction runs as per-block counts and ordered per-block writes on the CPU,
with the same results and no mask or rank buffer."""

import numpy as np
import pytest

import dace
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.standard.nodes.scan import Scan
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.annotate_loop_kinds import AnnotateLoopKinds
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import IDX_PREFIX, MASK_PREFIX
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.chunk_stream_compaction import BLOCK
from dace.transformation.passes.finalize.finalize import finalize_for_target

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def compact_scaled(src: dace.float64[N], weight: dace.float64[N], packed: dace.float64[N], count: dace.int64[1]):
    j = 0
    for i in range(N):
        if src[i] > 0.0:
            packed[j] = src[i] * weight[i]
            j = j + 1
    count[0] = j


def lowered() -> dace.SDFG:
    sdfg = compact_scaled.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    finalize_for_target(sdfg, "cpu", validate=True)
    return sdfg


def test_the_chunked_form_has_no_mask_rank_scan_or_reduce():
    sdfg = lowered()
    assert not any(name.startswith((MASK_PREFIX, IDX_PREFIX)) for name in sdfg.arrays)
    assert not any(isinstance(node, (Scan, Reduce)) for node, _ in sdfg.all_nodes_recursive())
    assert any(name.startswith("compaction_counts") for name in sdfg.arrays)


# Reproducer: the sum over the blocks runs to ``int_ceil(N, BLOCK)``, which the witness search took for an opaque value
def test_the_loop_summing_the_block_counts_is_labelled_sequential():
    sdfg = lowered()
    AnnotateLoopKinds().apply_pass(sdfg, {})
    loops = [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert loops and all(loop.specialization_hint.startswith("sequential -- proven dependence") for loop in loops)


@pytest.mark.parametrize("n", [1, 7, BLOCK - 1, BLOCK, 3 * BLOCK + 11])
def test_the_chunked_form_packs_in_order_and_counts(n: int):
    sdfg = lowered()
    rng = np.random.default_rng(n)
    src = rng.standard_normal(n)
    weight = rng.standard_normal(n)
    packed = np.zeros(n)
    count = np.zeros(1, dtype=np.int64)
    sdfg(src=src, weight=weight, packed=packed, count=count, N=n)
    kept = src > 0.0
    want = src[kept] * weight[kept]
    assert int(count[0]) == want.size
    np.testing.assert_array_equal(packed[: want.size], want)


M = dace.symbol("M", dtype=dace.int64)


@dace.program
def compact_every_third(run: dace.float64[N], packed: dace.float64[N], c: dace.int64[1]):
    j = 0
    for i in range(N):
        if i % 3 == 0:
            packed[j] = run[i]
            j = j + 1
    c[0] = j


@dace.program
def compact_block(block: dace.float64[N], s: dace.float64[N], packed: dace.float64[N], c: dace.int64[1]):
    j = 0
    for i in range(N):
        if block[i] > 0.0:
            packed[j] = block[i] * s[i]
            j = j + 1
    c[0] = j


def chunked_result(program, inputs: dict[str, np.ndarray], n: int) -> np.ndarray:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    finalize_for_target(sdfg, "cpu", validate=True)
    assert any(name.startswith("compaction_counts") for name in sdfg.arrays)
    packed, c = np.zeros(n), np.zeros(1, dtype=np.int64)
    sdfg(**inputs, packed=packed, c=c, N=n)
    return packed[: int(c[0])]


def test_a_guard_on_the_index_alone_is_chunked():
    """Its mask map reads no container, so only an empty memlet holds the body in the map."""
    n = 2 * BLOCK + 5
    values = np.random.default_rng(1).random(n)
    np.testing.assert_array_equal(chunked_result(compact_every_third, {"run": values}, n), values[::3])


def test_the_chunked_form_keeps_its_names_apart_from_the_program():
    n = 2 * BLOCK + 5
    rng = np.random.default_rng(2)
    block, s = rng.standard_normal(n), rng.standard_normal(n)
    got = chunked_result(compact_block, {"block": block, "s": s}, n)
    np.testing.assert_array_equal(got, (block * s)[block > 0.0])


@dace.program
def compact_rows(src: dace.float64[M, N], packed: dace.float64[M, N], count: dace.int64[M]):
    for r in range(M):
        j = 0
        for i in range(N):
            if src[r, i] > 0.0:
                packed[r, j] = src[r, i]
                j = j + 1
        count[r] = j


def test_a_compaction_in_each_row_of_a_parallel_row_loop_is_not_chunked():
    """Independent rows become one parallel map; a compaction inside it runs sequentially in its iteration, so
    no parallel block map is nested in the row map, and every row still packs in order."""
    sdfg = compact_rows.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    finalize_for_target(sdfg, "cpu", validate=True)
    assert not any(name.startswith("compaction_counts") for unused_sdfg, name, unused_desc in sdfg.arrays_recursive())
    rows, n = 3, 2 * BLOCK + 5
    rng = np.random.default_rng(7)
    src = rng.standard_normal((rows, n))
    packed = np.zeros((rows, n))
    count = np.zeros(rows, dtype=np.int64)
    sdfg(src=src, packed=packed, count=count, M=rows, N=n)
    for r in range(rows):
        want = src[r][src[r] > 0.0]
        assert int(count[r]) == want.size
        np.testing.assert_array_equal(packed[r, : want.size], want)


@dace.program
def compact_rows_carried(src: dace.float64[M, N], packed: dace.float64[M, N], count: dace.int64[M]):
    scale = 1.0
    for r in range(M):
        j = 0
        for i in range(N):
            if src[r, i] > 0.0:
                packed[r, j] = scale * src[r, i]
                j = j + 1
        count[r] = j
        scale = 0.5 * scale + src[r, 0]


def test_a_compaction_under_a_sequential_outer_loop_reads_the_outer_iterator_in_its_blocks():
    """The row loop carries ``scale``, so it stays a loop and the compaction inside it is chunked; the block
    bodies read ``r`` and ``scale``, which only the enclosing loop defines: the chunked form must pass them down."""
    sdfg = compact_rows_carried.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    finalize_for_target(sdfg, "cpu", validate=True)
    assert any(name.startswith("compaction_counts") for unused_sdfg, name, unused_desc in sdfg.arrays_recursive())
    rows, n = 3, 2 * BLOCK + 5
    rng = np.random.default_rng(7)
    src = rng.standard_normal((rows, n))
    packed = np.zeros((rows, n))
    count = np.zeros(rows, dtype=np.int64)
    sdfg(src=src, packed=packed, count=count, M=rows, N=n)
    scale = 1.0
    for r in range(rows):
        want = scale * src[r][src[r] > 0.0]
        assert int(count[r]) == want.size
        np.testing.assert_array_equal(packed[r, : want.size], want)
        scale = 0.5 * scale + src[r, 0]


@dace.program
def row_offsets(width: dace.int64[N], start: dace.int64[N], total: dace.int64[1]):
    n = 0
    for i in range(N):
        start[i] = n
        if width[i] > 2:
            n = n + width[i]
    total[0] = n


def test_a_running_total_stored_per_iteration_stays_a_scan():
    """Every iteration keeps the total at a slot of its own, so there is nothing to pack."""
    sdfg = row_offsets.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    finalize_for_target(sdfg, "cpu", validate=True)
    assert not any(name.startswith("compaction_") for unused_sdfg, name, unused_desc in sdfg.arrays_recursive())
    n = 2 * BLOCK + 5
    width = np.random.default_rng(3).integers(0, 9, n)
    start, total = np.zeros(n, np.int64), np.zeros(1, np.int64)
    sdfg(width=width, start=start, total=total, N=n)
    taken = np.where(width > 2, width, 0)
    np.testing.assert_array_equal(start, np.cumsum(taken) - taken)
    assert int(total[0]) == taken.sum()


if __name__ == "__main__":
    test_the_chunked_form_has_no_mask_rank_scan_or_reduce()
    test_the_loop_summing_the_block_counts_is_labelled_sequential()
    for n in (1, 7, BLOCK - 1, BLOCK, 3 * BLOCK + 11):
        test_the_chunked_form_packs_in_order_and_counts(n)
    test_a_compaction_in_each_row_of_a_parallel_row_loop_is_not_chunked()
    test_a_compaction_under_a_sequential_outer_loop_reads_the_outer_iterator_in_its_blocks()
    test_a_running_total_stored_per_iteration_stays_a_scan()
    test_a_guard_on_the_index_alone_is_chunked()
    test_the_chunked_form_keeps_its_names_apart_from_the_program()
