# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A contraction no library serves is a fold like any other to the CPU's decision on axes."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target

N, K = (dace.symbol(s, dtype=dace.int64) for s in "NK")


# Reproducer: laplacian_stencil_3d, 9 to 20 times slower than 1.1.10
def test_a_contraction_without_a_library_form_folds_into_a_copy_per_thread():
    @dace.program
    def whole_folds_einsum(a: dace.float64[N, N, K], b: dace.float64[N, N, K], out: dace.float64[K]):
        out[:] = np.einsum("xyk,xyk->k", a, b)

    sdfg = whole_folds_einsum.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    finalize_for_target(sdfg, "cpu", validate=True)
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    # Without the commits, and the flag by which a thread says that it has a copy
    updates = [line for line in code.splitlines() if "atomic" in line and "private_commit" not in line]
    updates = [line for line in updates if "omp atomic write" not in line]
    # The one left: a thread whose elements outnumber its iterations takes no copy
    assert len(updates) == 1 and "reduce_atomic" in updates[0], updates
    rng = np.random.default_rng(2)
    for n, k in ((20, 3), (4, 700)):
        a, b, out = rng.random((n, n, k)), rng.random((n, n, k)), np.full(k, np.nan)
        sdfg(a=a, b=b, out=out, N=n, K=k)
        np.testing.assert_allclose(out, np.einsum("xyk,xyk->k", a, b), rtol=1e-12)


if __name__ == "__main__":
    test_a_contraction_without_a_library_form_folds_into_a_copy_per_thread()
