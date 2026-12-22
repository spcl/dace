# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""TSVC kernels with branches and indirect stores, as thread-block tiles on a device, compared to numpy."""

import numpy as np
import pytest

from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import offload_to_gpu
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim
from tests.corpus.tsvc import tsvc
from tests.corpus.tsvc.tsvc_numpy import REFERENCES
from tests.passes.vectorization.tsvc_canonicalize_vectorize_corpus_test import known_nonnegative

#: The lanes one thread takes. A tile holds 128 times as many, and all tiles of a kernel share the memory of a block.
WIDTH = 2
KERNELS = [f"{name}_d_single" for name in ("s123", "s124", "s161", "s253", "s258", "s441", "s443")]


# Reproducer: s124, 'SharedMemoryCollective ... declares thread-block sizes [(128, 1, 1), (1, 1, 1)]'
@pytest.mark.gpu
@pytest.mark.parametrize("name", KERNELS)
def test_a_kernel_in_block_tiles_matches_numpy(name: str):
    import cupy

    (kernel,) = tsvc.collect(name=name)
    sdfg = tsvc.to_sdfg(kernel, tag="block_tiles", simplify=True)
    canonicalize(sdfg, target="gpu", peel_limit=4, nonnegative_symbols=known_nonnegative(sdfg))
    offload_to_gpu(sdfg)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(WIDTH,))).apply_pass(sdfg, {})
    assert any(isinstance(node, TileOp) for node, parent in sdfg.all_nodes_recursive())
    arrays, symbols = tsvc.make_inputs(kernel)
    want = {key: array.copy() for key, array in arrays.items()}
    REFERENCES[kernel.name](**want, **symbols)
    on_device = {key: cupy.asarray(array) for key, array in arrays.items()}
    sdfg(**on_device, **symbols)
    for key, array in on_device.items():
        np.testing.assert_allclose(array.get(), want[key], rtol=1e-9, atol=1e-9, err_msg=key)


if __name__ == "__main__":
    for kernel_name in KERNELS:
        test_a_kernel_in_block_tiles_matches_numpy(kernel_name)
