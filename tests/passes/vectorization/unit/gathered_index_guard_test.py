# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A guard on an index each lane loads for itself keeps the map scalar: one symbol holds one lane's index."""

import copy

import numpy as np

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")
K = dace.symbol("K")


@dace.program
def lower_triangular_sweep(
    A: dace.float64[K], ind: dace.int64[K], ptr: dace.int64[N + 1], r: dace.float64[N], y: dace.float64[N]
):
    for i in range(N):
        s = r[i]
        for k in range(ptr[i], ptr[i + 1]):
            j = ind[k]
            if j < i:
                s = s - A[k] * y[j]
        y[i] = s


def test_a_sweep_guarded_by_a_loaded_column_index_computes_the_scalar_values():
    scalar = lower_triangular_sweep.to_sdfg(simplify=False)
    canonicalize(scalar, validate=True, target="cpu")
    vectorized = copy.deepcopy(scalar)
    vectorized.name = f"{scalar.name}_vectorized"
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa())).apply_pass(vectorized, {})

    rows, per_row = 40, 19
    rng = np.random.default_rng(0)
    ptr = np.arange(rows + 1, dtype=np.int64) * per_row
    ind = rng.integers(0, rows, ptr[-1])
    A = rng.random(ptr[-1]) * 0.01
    r = rng.random(rows)
    results = []
    for sdfg in (scalar, vectorized):
        y = np.zeros(rows)
        sdfg(A=A.copy(), ind=ind.copy(), ptr=ptr.copy(), r=r.copy(), y=y, N=rows, K=int(ptr[-1]))
        results.append(y)
    np.testing.assert_allclose(results[1], results[0], rtol=1e-13)


if __name__ == "__main__":
    test_a_sweep_guarded_by_a_loaded_column_index_computes_the_scalar_values()
