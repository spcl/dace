# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The dot product an einsum expands to is scaled after it is computed."""

import numpy as np

import dace
from dace import graphlib as nx
from dace.libraries.blas import Dot
from dace.libraries.blas.nodes.einsum import Einsum
from dace.sdfg import nodes


def scaled_dot() -> tuple[dace.SDFG, dace.SDFGState, Einsum]:
    """``r = 3 * (x @ y)`` as one einsum node."""
    sdfg = dace.SDFG("einsum_scaled_dot")
    for name, size in (("x", 8), ("y", 8), ("r", 1)):
        sdfg.add_array(name, [size], dace.float64)
    state = sdfg.add_state()
    node = Einsum("dot", inputs=["a", "b"], outputs=["c"])
    node.einsum_str, node.alpha = "i,i->", 3.0
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "a", dace.Memlet("x[0:8]"))
    state.add_edge(state.add_read("y"), None, node, "b", dace.Memlet("y[0:8]"))
    state.add_edge(node, "c", state.add_write("r"), None, dace.Memlet("r[0]"))
    return sdfg, state, node


# Reproducer: jfnk_bratu. The scale read the result from an access node of its own, which no edge ordered behind the dot
def test_the_scale_follows_the_dot():
    sdfg, state, node = scaled_dot()
    sdfg.validate()
    node.expand(state, "specialize")
    ((dot, inner),) = [(n, parent) for n, parent in sdfg.all_nodes_recursive() if isinstance(n, Dot)]
    (scale,) = [n for n in inner.nodes() if isinstance(n, nodes.MapEntry)]
    assert nx.has_path(inner.nx, dot, scale)

    x, y, r = np.arange(8.0), np.full(8, 2.0), np.zeros(1)
    sdfg(x=x, y=y, r=r)
    np.testing.assert_allclose(r, 3.0 * (x @ y))
