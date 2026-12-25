# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The shift of a short history array in a tiled GPU body: every element is loaded before it is stored to."""

import numpy as np
import pytest

import dace
from dace import graphlib as nx
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

STEPS = 6
N = dace.symbol("N")


@dace.program
def shift_history(hist: dace.float64[STEPS, N, N], latest: dace.float64[N, N]):
    for step in range(STEPS - 1, 0, -1):
        hist[step, :, :] = hist[step - 1, :, :]
    hist[0, :, :] = latest[:, :]


def tiled_shift() -> dace.SDFG:
    sdfg = shift_history.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu", validate=True)
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, target="gpu")
    return sdfg


def test_every_tile_load_comes_before_the_store_to_its_elements():
    """Reproducer (bdf_newton_krylov): the load of ``hist[4]`` and the store to it were unordered."""
    checked = 0
    for state in [st for sd in tiled_shift().all_sdfgs_recursive() for st in sd.states()]:
        tiles = [n for n in state.nodes() if isinstance(n, nodes.LibraryNode)]
        loads = {str(e.data.subset): n for n in tiles for e in state.in_edges(n) if e.data.data == "hist"}
        stores = {str(e.data.subset): n for n in tiles for e in state.out_edges(n) if e.data.data == "hist"}
        for window in loads.keys() & stores.keys():
            assert nx.has_path(state.nx, loads[window], stores[window]), window
            checked += 1
    assert checked >= STEPS - 2


@pytest.mark.gpu
@pytest.mark.parametrize("size", [8, 9])
def test_the_tiled_shift_computes_what_numpy_does(size: int):
    import cupy as cp

    rng = np.random.default_rng(0)
    hist, latest = rng.random((STEPS, size, size)), rng.random((size, size))
    expected = np.concatenate([latest[None], hist[:-1]])
    # The arguments of an offloaded program live on the device
    hist = cp.asarray(hist)
    tiled_shift()(hist=hist, latest=cp.asarray(latest), N=size)
    np.testing.assert_array_equal(cp.asnumpy(hist), expected)
