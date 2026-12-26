# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The walker-primary ``VectorizeCPUMultiDim`` pipeline on minimal kernels: it leaves an empty SDFG
alone and refuses tile ranks it does not support. (Vectorized-copy numerics are covered, with
``assert_tiled``, by the walker-primary e2e numeric suites.)"""

import pytest

import dace
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim


def test_an_empty_sdfg_is_left_unchanged_and_reported_untiled():
    sdfg = dace.SDFG("vectorize_empty")
    sdfg.add_state("s")
    with pytest.warns(UserWarning, match="tiled nothing"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    assert [len(state.nodes()) for state in sdfg.states()] == [0]


@pytest.mark.parametrize("widths,rank", [((), 0), ((8, 8, 8, 8), 4)], ids=["k0", "k4"])
def test_a_tile_rank_outside_one_to_three_is_refused(widths, rank):
    with pytest.raises(NotImplementedError, match=f"K={rank} not in"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=widths, target_isa=ISA.SCALAR))


@pytest.mark.parametrize(
    "branch_mode,remainder",
    [
        (BranchMode.MERGE, RemainderStrategy.SCALAR_POSTAMBLE),
        (BranchMode.FP_FACTOR, RemainderStrategy.SCALAR_POSTAMBLE),
    ],
    ids=["merge", "fp_factor"],
)
def test_every_branch_mode_runs_on_an_empty_sdfg(branch_mode, remainder):
    """``fp_factor`` needs K=1 and a scalar postamble; ``merge`` accepts any combination."""
    sdfg = dace.SDFG(f"vectorize_branch_{branch_mode.name.lower()}")
    sdfg.add_state("s")
    config = VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR, branch_mode=branch_mode, remainder_strategy=remainder)
    with pytest.warns(UserWarning, match="tiled nothing"):
        VectorizeCPUMultiDim(config).apply_pass(sdfg, {})
    assert config.branch_mode is branch_mode


def test_orchestrator_rejects_non_power_of_two():
    """Locked: every width must be a power of 2."""
    with pytest.raises(NotImplementedError, match="power of 2"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=(3,)))
    with pytest.raises(NotImplementedError, match="power of 2"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=(8, 6)))


def test_orchestrator_rejects_avx512_innermost_not_8_aligned():
    """AVX-512 requires ``widths[-1] % 8 == 0``."""
    with pytest.raises(NotImplementedError, match="widths\\[-1\\] %% 8 == 0|widths\\[-1\\] % 8 == 0"):
        VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.AVX512))


def test_orchestrator_rejects_a_target_isa_that_is_not_an_isa_member():
    """``VectorizeConfig`` takes knob enum members only; a string, even a member's name, is refused."""
    with pytest.raises(TypeError, match="target_isa must be a ISA member"):
        VectorizeConfig(widths=(8,), target_isa="AVX512")


if __name__ == "__main__":
    test_an_empty_sdfg_is_left_unchanged_and_reported_untiled()
    test_a_tile_rank_outside_one_to_three_is_refused((), 0)
    test_a_tile_rank_outside_one_to_three_is_refused((8, 8, 8, 8), 4)
    test_every_branch_mode_runs_on_an_empty_sdfg(BranchMode.MERGE, RemainderStrategy.SCALAR_POSTAMBLE)
    test_every_branch_mode_runs_on_an_empty_sdfg(BranchMode.FP_FACTOR, RemainderStrategy.SCALAR_POSTAMBLE)
    test_orchestrator_rejects_non_power_of_two()
    test_orchestrator_rejects_avx512_innermost_not_8_aligned()
    test_orchestrator_rejects_a_target_isa_that_is_not_an_isa_member()
