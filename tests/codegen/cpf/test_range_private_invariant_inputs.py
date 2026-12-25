# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scatter whose row reads a scalar set before the map and gathers from a read-only array range-privatizes."""

from unittest import mock

import numpy as np

import dace
from dace.codegen.cpf import render
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.codegen.cpf.conftest import assert_matches, build_standalone, call_standalone

N = dace.symbol("N", dtype=dace.int64, positive=True)
M = dace.symbol("M", dtype=dace.int64, positive=True)


@dace.program
def radial_histogram(data: dace.float64[N], radius: dace.float64[N], res: dace.float64[M]):
    rmax = radius.max()
    edges = rmax * np.arange(M + 1, dtype=radius.dtype) / M
    guess = np.clip(np.floor(radius * M / rmax).astype(np.int64), 0, M)
    slot = np.clip(guess - (edges[guess] > radius), 0, M - 1)
    sums = np.zeros(M, dtype=data.dtype)
    for i in range(N):
        sums[slot[i]] = sums[slot[i]] + data[i]
    res[:] = sums


def reference(data: np.ndarray, radius: np.ndarray, bins: int) -> np.ndarray:
    rmax = radius.max()
    edges = rmax * np.arange(bins + 1, dtype=radius.dtype) / bins
    guess = np.clip(np.floor(radius * bins / rmax).astype(np.int64), 0, bins)
    slot = np.clip(guess - (edges[guess] > radius), 0, bins - 1)
    out = np.zeros(bins)
    np.add.at(out, slot, data)
    return out


# Reproducer: azimint_naive's bin scatter took contended atomics; its row read rmax and gathered edges[...]
def test_a_scatter_reading_a_set_scalar_and_a_gather_range_privatizes():
    sdfg = radial_histogram.to_sdfg(simplify=True)
    sdfg.name = "cpf_rp_radial_histogram"
    # Every array fold takes the copies of only the rows a thread writes
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        canonicalize(sdfg, target="cpu", validate=True, validate_all=False)
        finalize_for_target(sdfg, "cpu")
    rendering = render(sdfg, language="c")
    code = rendering.code
    # The scatter folds into the transient ``sums``, which then copies to ``res``
    assert "sums_range_private" in code and "sums_thread_private" not in code, code
    rng = np.random.default_rng(11)
    data, radius = rng.random(4099), rng.random(4099)
    res = np.zeros(37)
    call_standalone(
        build_standalone(code, sdfg.name, language="c"),
        rendering.sdfg,
        {"data": data, "radius": radius, "res": res, "N": 4099, "M": 37},
    )
    assert_matches({"res": reference(data, radius, 37)}, {"res": res}, sdfg.name)


if __name__ == "__main__":
    test_a_scatter_reading_a_set_scalar_and_a_gather_range_privatizes()
