# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``BypassTrivialAssignTasklets`` must never touch a dependency edge.

Bypassing ``AN(src) -> [_out = _in] -> AN(dst) -> C`` re-sources each consumer ``C`` directly from
``src``, rebuilding the memlet from both ends of the bypassed chain. An EMPTY memlet carries no
data -- it only orders two nodes -- so rebuilding one as dataflow invents a copy the program never
had. When the destination is an array the enclosing nested SDFG only takes as an INPUT, that
invented copy is a write to a read-only input, which validation rejects.

TSVC s471 is the shape::

    for i in range(N):
        x[i] = b[i] + d[i] * d[i]
        b[i] = c[i] + d[i] * e[i]

``b`` is read then written in the same iteration, and the ordering edges that sequence the two
statements ran into ``d`` and ``e``. Rebuilt as data they became ``b -> d`` and ``b -> e``.
"""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes as nd
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.convert_tasklets_to_tile_ops import (
    data_in_edges,
    data_out_edges,
    reanchor_order_edges,
)
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")


@dace.program
def read_then_overwrite(
    x: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N], e: dace.float64[N]
):
    for i in range(N):
        x[i] = b[i] + d[i] * d[i]
        b[i] = c[i] + d[i] * e[i]


def _vectorized(tag):
    sdfg = read_then_overwrite.to_sdfg(simplify=True)
    sdfg.name = tag
    canonicalize(sdfg, validate=True)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


def test_read_only_inputs_are_never_written():
    """The validator's own rule, asserted directly: nothing writes ``d`` or ``e``."""
    sdfg = _vectorized("bypass_dep_struct")
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            for node in state.nodes():
                if not isinstance(node, nd.AccessNode) or node.data not in ("d", "e"):
                    continue
                real = [ed for ed in state.in_edges(node) if ed.data is not None and not ed.data.is_empty()]
                assert not real, f"write to read-only input {node.data} in {state.label}: {[str(r.data) for r in real]}"


def test_value_preserving():
    n = 64
    rng = np.random.default_rng(7)
    b, c, d, e = rng.random(n), rng.random(n), rng.random(n), rng.random(n)
    want_x = b + d * d
    want_b = c + d * e

    sdfg = _vectorized("bypass_dep_value")
    got_x, got_b = np.zeros(n), b.copy()
    sdfg.compile()(x=got_x, b=got_b, c=c, d=d, e=e, N=n)
    assert np.allclose(got_x, want_x, rtol=1e-12, atol=1e-12)
    assert np.allclose(got_b, want_b, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# Reproducer: vectorizing TSVC vbor failed validation with "Isolated node (... __dep_17)": an order became a token
# pair (#2812), the conversion counted the token edges as data edges and removed them with the tasklet.
def test_a_token_pair_is_an_ordering_edge_not_data():
    sdfg = dace.SDFG("token_pair_order")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    first = state.add_tasklet("first", {}, {"o"}, "o = 1.0")
    second = state.add_tasklet("second", {}, {"o"}, "o = 2.0")
    written = state.add_write("A")
    state.add_edge(first, "o", written, None, dace.Memlet("A[0]"))
    state.add_edge(second, "o", state.add_write("B"), None, dace.Memlet("B[0]"))
    token = state.add_order(first, second)

    assert [e.dst.data for e in data_out_edges(state, first)] == ["A"]
    assert list(data_in_edges(state, second)) == []

    # A conversion to a plain copy anchors the order on the node the tasklet wrote
    source = state.add_read("B")
    state.add_edge(source, None, written, None, dace.Memlet("B[0] -> [0]"))
    reanchor_order_edges(state, first, written)
    state.remove_node(first)
    assert token not in state.nodes()
    sdfg.validate()
