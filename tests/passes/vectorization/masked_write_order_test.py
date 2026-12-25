# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A guarded write that becomes a masked store keeps what follows it behind the read of its condition."""

import numpy as np

import dace
from dace import graphlib as nx
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")


@dace.program
def two_guarded_writes(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    for i in range(N):
        if a[i] > b[i]:
            s = a[i] - b[i]
            c[i] = c[i] + s
            a[i] = s


def test_the_condition_is_read_before_a_later_write_of_its_operand() -> None:
    """Reproducer (12-25): in vectorized tsvc_2_s253 the ``a`` of the condition of ``c[i]`` had no order with the store
    to ``a[i]``: the condition went to the masked store of ``c`` and left the graph ahead of the store to ``a``."""
    sdfg = two_guarded_writes.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=detect_host_isa(), validate=True)).apply_pass(sdfg, {})
    stores = 0
    for state in (s for nested in sdfg.all_sdfgs_recursive() for s in nested.states()):
        accesses = [n for n in state.data_nodes() if n.data == "a"]
        loads = [e.dst for n in accesses for e in state.out_edges(n) if isinstance(e.dst, dace.nodes.LibraryNode)]
        for store in (e.src for n in accesses for e in state.in_edges(n) if isinstance(e.src, dace.nodes.LibraryNode)):
            stores += 1
            assert loads
            assert all(nx.has_path(state.nx, load, store) for load in loads)
    assert stores > 0

    rng = np.random.default_rng(0)
    a, b, c = (rng.random(37) for unused in range(3))
    want_a, want_c = np.where(a > b, a - b, a), np.where(a > b, c + (a - b), c)
    sdfg(a=a, b=b, c=c, N=37)
    np.testing.assert_allclose(a, want_a, rtol=1e-14)
    np.testing.assert_allclose(c, want_c, rtol=1e-14)


if __name__ == "__main__":
    test_the_condition_is_read_before_a_later_write_of_its_operand()
