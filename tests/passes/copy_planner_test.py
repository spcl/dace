# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for the static copy planner: contiguous axes, vector widths, staging, conflicts."""

import pytest

from dace.sdfg.analysis.copy_planner import CopyImplementation, Pattern, plan_copy


def test_row_contiguous_is_direct():
    # [90 levels, 4096 cells] float64, copying a row of 4096 cells (32 KiB).
    plan = plan_copy(Pattern(extents=(90, 4096), strides=(4096 * 8, 8), dtype_bytes=8))
    assert plan.axis == 1
    assert plan.vector_elements == 2
    assert plan.run_bytes == 4096 * 8
    assert plan.lines == 256
    assert not plan.staged
    assert plan.amplification == 1.0


def test_column_of_90_levels_is_still_line_granular():
    # [4096 cells, 90 levels] float64, copying all 90 levels of one cell (720 B).
    plan = plan_copy(Pattern(extents=(4096, 90), strides=(90 * 8, 8), dtype_bytes=8))
    assert plan.axis == 1
    assert plan.run_bytes == 720
    assert plan.lines == 6
    assert not plan.staged


def test_single_element_column_gathers():
    # [4096 cells, 90 levels] float64, one level of each cell: an 8 B run every 720 B.
    plan = plan_copy(Pattern(extents=(4096, 1), strides=(90 * 8, 8), dtype_bytes=8))
    assert plan.axis is None
    assert plan.kind == "gather"
    assert plan.amplification == 16.0
    assert plan.staged


def test_fp16_row_fills_less_than_one_line():
    # 90 fp16 levels = 180 B: more than one 128 B line, so still direct.
    plan = plan_copy(Pattern(extents=(90,), strides=(2,), dtype_bytes=2))
    assert plan.axis == 0
    assert plan.vector_elements == 8
    assert plan.run_bytes == 180
    assert plan.lines == 2
    assert not plan.staged


def test_fp16_single_level_gathers():
    plan = plan_copy(Pattern(extents=(1,), strides=(2,), dtype_bytes=2))
    assert plan.axis is None
    assert plan.kind == "gather"
    assert plan.lines == 32
    assert plan.transactions == 32
    assert plan.amplification == 64.0


def test_bank_conflict_from_power_of_two_stride():
    # Stride 32 float64 elements: every lane hits the same bank if gathered.
    plan = plan_copy(Pattern(extents=(32,), strides=(32 * 8,), dtype_bytes=8))
    assert plan.axis is None
    assert plan.kind == "gather"
    assert plan.bank_conflict == 32


def test_large_run_is_direct():
    plan = plan_copy(Pattern(extents=(1024 * 1024,), strides=(8,), dtype_bytes=8), shared_bytes=48 * 1024)
    assert plan.kind == "line"
    assert plan.run_bytes >= 8 * 1024 * 1024
    assert not plan.staged


def test_amplification_counts_partial_lines():
    # 200 B touches two 128 B lines: 1.28x, not 1.0.
    plan = plan_copy(Pattern(extents=(25,), strides=(8,), dtype_bytes=8))
    assert plan.lines == 2
    assert plan.amplification == pytest.approx(2 * 128 / 200)
    assert not plan.staged  # 1.28x is below the staging threshold


def test_reuse_removes_the_overfetch_amplification():
    # A 32 B run reused four times uses every fetched line; phi falls to 1.
    plan = plan_copy(Pattern(extents=(4,), strides=(8,), dtype_bytes=8, reuse=4))
    assert plan.amplification == 1.0
    assert not plan.staged


@pytest.mark.parametrize("dtype_bytes,expected", [(8, 2), (4, 4), (2, 8), (1, 16)])
def test_vector_width_follows_element_size(dtype_bytes: int, expected: int):
    plan = plan_copy(Pattern(extents=(1024,), strides=(dtype_bytes,), dtype_bytes=dtype_bytes))
    assert plan.vector_elements == expected


def test_warp_assignment_for_a_long_line():
    # A 32 KiB line needs 16 lanes of 2-element vectors; two lines fit one warp.
    plan = plan_copy(Pattern(extents=(4096,), strides=(8,), dtype_bytes=8))
    assert plan.kind is CopyImplementation.LINE
    assert "CopyKind::Line" in plan.template_name
    assert plan.axis == 0
    assert plan.lanes_per_line == 32
    assert plan.columns_per_warp == 1


def test_warp_assignment_for_a_short_line():
    # A 16 B line needs one lane; the warp takes 32 such lines at once.
    plan = plan_copy(Pattern(extents=(2,), strides=(8,), dtype_bytes=8))
    assert plan.lanes_per_line == 1
    assert plan.columns_per_warp == 32


def test_gather_uses_one_warp_per_column():
    plan = plan_copy(Pattern(extents=(4096, 1), strides=(720, 8), dtype_bytes=8))
    assert plan.kind is CopyImplementation.GATHER
    assert "CopyKind::Gather" in plan.template_name
    assert plan.axis is None
    assert plan.columns_per_warp == 1


if __name__ == "__main__":
    test_row_contiguous_is_direct()
    test_column_of_90_levels_is_still_line_granular()
    test_single_element_column_gathers()
    test_fp16_row_fills_less_than_one_line()
    test_fp16_single_level_gathers()
    test_bank_conflict_from_power_of_two_stride()
    test_large_run_is_direct()
    test_amplification_counts_partial_lines()
    test_reuse_removes_the_overfetch_amplification()
    test_vector_width_follows_element_size(8, 2)
    test_vector_width_follows_element_size(4, 4)
    test_vector_width_follows_element_size(2, 8)
    test_vector_width_follows_element_size(1, 16)
    test_warp_assignment_for_a_long_line()
    test_warp_assignment_for_a_short_line()
    test_gather_uses_one_warp_per_column()
