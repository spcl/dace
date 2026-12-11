# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Refusal tests for :class:`VectorizeCPUMultiDim` constructor knobs.

The K-rank refusal lives in ``test_walker_primary_smoke`` and the K=1/K=2 axpy
runs-and-validates smokes are covered by the walker-primary numeric e2e suites.
"""

import pytest

from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_cpu_multi_dim import (
    VectorizeCPUMultiDim,
)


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
