# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The vectorizer takes a graph ``finalize_for_target(sdfg, "cpu")`` has already given schedules and storage."""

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

#: Kernels that failed in this order, and whether they tile: of huffman_decode, which scatters through an index of an
#: index, only the pre-pass that finds the rows each thread writes
KERNELS = [
    ("tsvc", "s116_d_single", True),
    ("tsvc", "s3111_d_single", True),
    ("tsvc", "vas_d_single", True),
    ("tsvc25", "vas_ssym", True),
    ("automata", "aho_corasick", True),
    ("automata", "huffman_decode", True),
]


@pytest.mark.parametrize("suite, name, tiles", KERNELS)
def test_a_finalized_kernel_vectorizes_and_matches_its_reference(suite, name, tiles):
    def transform(sdfg):
        canonicalize(sdfg, target="cpu")
        finalize_for_target(sdfg, "cpu")
        config = VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR, remainder_strategy=RemainderStrategy.MASKED_TAIL)
        VectorizeCPUMultiDim(config).apply_pass(sdfg, {})

    full_name = next(k for s, k in corpus_suite.kernels() if s == suite and k.endswith(name))
    context = corpus_suite.make(suite, full_name)
    sdfg = corpus_suite.build(context, transform, "finalized_vectorized")
    assert tiles == any(isinstance(node, EMITTABLE_TILE_NODE_TYPES) for node, state in sdfg.all_nodes_recursive())
    assert corpus_suite.run_matches(context, sdfg)


if __name__ == "__main__":
    for suite, name, tiles in KERNELS:
        test_a_finalized_kernel_vectorizes_and_matches_its_reference(suite, name, tiles)
