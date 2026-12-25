# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A copy that an expansion puts ahead of or behind its library node keeps the order the node has by empty edges."""

import numpy as np
import pytest

import dace
from dace import Memlet
from dace import graphlib as nx
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.comm.nodes.allreduce import Allreduce

POINT = {"i": "0:4", "j": "0:4"}
WHOLE = "0:4, 0:4"


def add_map(state: dace.SDFGState, read: str, write: str) -> tuple[dace.nodes.Node, dace.nodes.Node]:
    """``write = read`` over 4 by 4 elements: the map entry and the access node written."""
    unused, entry, exit_node = state.add_mapped_tasklet(
        "assign", POINT, {"x": Memlet(read)}, "y = x", {"y": Memlet(write)}, external_edges=True
    )
    return entry, state.out_edges(exit_node)[0].dst


def product(case: str, map_first: bool) -> dace.SDFG:
    """``C[0:4] = A @ B`` and a map that only an empty edge orders with it. The node or the map enters the state first.

    ``fold``: the product is added to ``C``, then ``R = C``. ``prior``: ``C[k:k + 4] = R`` comes first and is added to
    the product. ``cast``: ``A = R`` comes first, with ``A`` in single precision."""
    sdfg = dace.SDFG(f"expansion_order_{case}_{map_first}")
    sdfg.add_array("A", (4, 4), dace.float32 if case == "cast" else dace.float64)
    sdfg.add_array("C", (8, 4), dace.float64)
    for name in "BR":
        sdfg.add_array(name, (4, 4), dace.float64)
    sdfg.add_symbol("k", dace.int64)
    state = sdfg.add_state()
    maps = {"fold": ("C[i, j]", "R[i, j]"), "prior": ("R[i, j]", "C[i + k, j]"), "cast": ("R[i, j]", "A[i, j]")}
    node = Gemm("gemm", beta=float(case == "prior"), cin=case == "prior")
    node.implementation = "OpenBLAS" if case == "cast" else "pure"
    if map_first:
        entry, written = add_map(state, *maps[case])
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_a", Memlet(f"A[{WHOLE}]"))
    state.add_edge(state.add_read("B"), None, node, "_b", Memlet(f"B[{WHOLE}]"))
    if case == "prior":
        state.add_edge(state.add_read("C"), None, node, "_c", Memlet("C[k:k + 4, 0:4]"))
    wcr = "lambda x, y: x + y" if case == "fold" else None
    state.add_edge(node, "_c", state.add_write("C"), None, Memlet(f"C[{WHOLE}]", wcr=wcr))
    if not map_first:
        entry, written = add_map(state, *maps[case])
    if case == "fold":
        state.add_nedge(node, entry, Memlet())
    else:
        state.add_nedge(written, node, Memlet())
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("map_first", [False, True])
@pytest.mark.parametrize("case", ["fold", "prior", "cast"])
def test_a_copy_around_a_product_keeps_its_order(case: str, map_first: bool) -> None:
    """The map that reads or writes the container of the copy is still ordered with it, and the values are right."""
    sdfg = product(case, map_first)
    sdfg.expand_library_nodes()
    (state,) = sdfg.states()
    entries = [n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry)]
    (assign,) = (n for n in entries if n.map.label.startswith("assign"))
    copies = [n for n in entries if n is not assign]
    assert copies
    for copy in copies:
        first, then = (copy, assign) if case == "fold" else (assign, copy)
        assert nx.has_path(state.nx, state.exit_node(first), then)


@pytest.mark.parametrize("map_first", [False, True])
@pytest.mark.parametrize("case", ["fold", "prior"])
def test_values_around_a_product(case: str, map_first: bool) -> None:
    """The reader behind the product gets the sum, and the product adds what the writer ahead of it stored."""
    sdfg = product(case, map_first)
    rng = np.random.default_rng(0)
    a, b, r, c = (rng.random(shape) for shape in ((4, 4), (4, 4), (4, 4), (8, 4)))
    want_c, want_r = c.copy(), r.copy()
    if case == "fold":
        want_c[:4] += a @ b
        want_r[:] = want_c[:4]
    else:
        want_c[1:5] = r
        want_c[:4] = a @ b + r
    sdfg(A=a, B=b, C=c, R=r, k=1)
    np.testing.assert_allclose(c, want_c, rtol=1e-12)
    np.testing.assert_allclose(r, want_r, rtol=1e-12)


def test_packed_buffers_of_a_collective_keep_its_order() -> None:
    """Every second column is packed: the copy in waits for the map that fills the buffer, and the map that reads the
    received columns waits for the copy out."""
    sdfg = dace.SDFG("packed_buffer_order")
    for name in "ST":
        sdfg.add_array(name, (4, 8), dace.float64)
    sdfg.add_array("R", (4, 4), dace.float64)
    state = sdfg.add_state()
    node = Allreduce("allreduce")
    state.add_node(node)
    state.add_edge(state.add_read("S"), None, node, "_inbuffer", Memlet("S[0:4, 0:8:2]"))
    state.add_edge(node, "_outbuffer", state.add_write("T"), None, Memlet("T[0:4, 0:8:2]"))
    unused, filled = add_map(state, "R[i, j]", "S[i, 2 * j]")
    read, unused = add_map(state, "T[i, 2 * j]", "R[i, j]")
    state.add_nedge(filled, node, Memlet())
    state.add_nedge(node, read, Memlet())
    node.implementation = "MPI"
    node.expand(state)
    (call,) = (n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet) and "MPI_Allreduce" in n.code.as_string)
    (packed,), (received,) = (
        [n for n in near if isinstance(n, dace.nodes.AccessNode) and n is not filled]
        for near in (state.predecessors(call), state.successors(call))
    )
    (copied_in,) = (n for n in state.predecessors(packed) if state.in_degree(n))
    (copied_out,) = state.successors(received)
    assert nx.has_path(state.nx, filled, copied_in)
    assert nx.has_path(state.nx, copied_out, read)


if __name__ == "__main__":
    pytest.main([__file__])
