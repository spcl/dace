# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``finalize_for_target(sdfg, "cpu")`` takes a vectorized graph whose stores are masked per lane."""

import pytest

from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, RemainderStrategy
from dace.transformation.passes.vectorization.vectorize_multi_dim import (
    EMITTABLE_TILE_NODE_TYPES,
    VectorizeCPUMultiDim,
)
from tests.corpus import corpus_suite

KERNELS = [
    ("tsvc", "vif_d_single"),
    ("tsvc25", "masked_store_const"),
    ("tsvc25", "masked_store_sym"),
    ("tsvc25", "scan_conditional"),
    ("tsvc25", "scan_multi_5carry"),
]


# Reproducer: MinimizeTransients renamed the tile a masked store reads to the heap array the tile was loaded from
@pytest.mark.parametrize("suite, name", KERNELS)
def test_a_masked_store_keeps_its_register_tile(suite, name):
    def transform(sdfg):
        canonicalize(sdfg, target="cpu")
        config = VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR, remainder_strategy=RemainderStrategy.MASKED_TAIL)
        VectorizeCPUMultiDim(config).apply_pass(sdfg, {})
        finalize_for_target(sdfg, "cpu")

    full_name = next(k for s, k in corpus_suite.kernels() if s == suite and k.endswith(name))
    context = corpus_suite.make(suite, full_name)
    sdfg = corpus_suite.build(context, transform, "vectorized_finalized")
    sdfg.validate()
    assert any(isinstance(node, EMITTABLE_TILE_NODE_TYPES) for node, state in sdfg.all_nodes_recursive())
    assert corpus_suite.run_matches(context, sdfg)


if __name__ == "__main__":
    for suite, name in KERNELS:
        test_a_masked_store_keeps_its_register_tile(suite, name)
