# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""LoopToMap's private copy of a buffer filled ahead of the loop keeps the elements the loop reads and never stores."""

import types

import numpy as np
import pytest

import dace
from dace import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N, M = dace.symbol("N"), dace.symbol("M")


@dace.program
def first_element_from_outside(A: dace.float64[N, M], B: dace.float64[N, M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        row[1:] = A[i, 1:] * 2.0
        for j in range(1, M):
            B[i, j] = row[j] + row[j - 1]


@dace.program
def first_element_from_outside_on_the_stack(A: dace.float64[N, 6], B: dace.float64[N, 6]):
    row = np.ones(6, dtype=np.float64)
    for i in range(N):
        row[1:] = A[i, 1:] * 2.0
        for j in range(1, 6):
            B[i, j] = row[j] + row[j - 1]


@dace.program
def every_other_element_stored(A: dace.float64[N, M], B: dace.float64[N, M]):
    row = np.ones(2 * M, dtype=np.float64)
    for i in range(N):
        for k in range(M):
            row[2 * k] = A[i, k]
        for j in range(1, M):
            B[i, j] = row[j] + row[j - 1]


@dace.program
def every_element_stored(A: dace.float64[N, M], B: dace.float64[N, M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(M):
            row[k] = A[i, k] * 2.0
        for j in range(1, M):
            B[i, j] = row[j] + row[j - 1]


@dace.program
def refilled_from_an_argument(A: dace.float64[N, M], B: dace.float64[N, M], C: dace.float64[M]):
    row = np.zeros(M, dtype=np.float64)
    row[:] = C[:]
    for i in range(N):
        for k in range(1, M):
            row[k] = A[i, k]
        for j in range(1, M):
            B[i, j] = row[j] + row[j - 1]


@dace.program
def filled_in_part(A: dace.float64[N, M], B: dace.float64[N, M], C: dace.float64[M]):
    row = np.empty(M, dtype=np.float64)
    row[0:2] = C[0:2]
    for i in range(N):
        for k in range(1, M):
            row[k] = A[i, k]
        for j in range(1, M):
            B[i, j] = row[j] + row[j - 1]


@dace.program
def stored_part_shrinks(A: dace.float64[N, M], B: dace.float64[N, M], C: dace.float64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(M - i):
            row[k] = A[i, k]
        for j in range(M):
            B[i, j] = row[j] + C[j]


@dace.program
def one_element_per_iteration(A: dace.float64[N, M], B: dace.float64[N, M], C: dace.float64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        row[i] = A[i, 0]
        for j in range(M):
            B[i, j] = row[j] + C[j]


@dace.program
def read_before_the_store(A: dace.float64[N, M], B: dace.float64[N, M], C: dace.float64[M]):
    row = np.ones(M, dtype=np.float64)
    row[0] = 3.0
    for i in range(N):
        for j in range(1, M):
            B[i, j] = row[j] + row[0] + C[j]
        for k in range(1, M):
            row[k] = A[i, k]


@dace.program
def read_after_the_loop(A: dace.float64[N, M], B: dace.float64[N, M], C: dace.float64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(1, M):
            row[k] = A[i, k]
        for j in range(1, M):
            B[i, j] = row[j] + row[j - 1]
    C[:] = row[:]


@dace.program
def shrinking_part_read_back(A: dace.float64[N, M], B: dace.float64[N, M], C: dace.float64[M]):
    row = np.ones(M, dtype=np.float64)
    for i in range(N):
        for k in range(M - i):
            row[k] = A[i, k]
        for j in range(M - i):
            B[i, j] = row[j] + C[j]


def canonical(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, target="cpu")
    return sdfg


def outer_loops(sdfg: dace.SDFG) -> list[str]:
    return [r.label for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]


def private_copies(sdfg: dace.SDFG) -> list[str]:
    """Transients of a map body that a whole copy of another container of their shape fills."""
    return [
        edge.dst.data
        for state in sdfg.states()
        for edge in state.edges()
        if isinstance(edge.dst, nodes.AccessNode)
        and state.entry_node(edge.dst) is not None
        and edge.dst.desc(sdfg).transient
        and not edge.data.is_empty()
        and isinstance(source := state.memlet_path(edge)[0].src, nodes.AccessNode)
        and source.data != edge.dst.data
        and source.desc(sdfg).shape == edge.dst.desc(sdfg).shape
    ]


def sequential_reference(program, a: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``B`` and ``C`` as the Python source computes them."""
    b, c = np.zeros_like(a), c.copy()
    source = types.FunctionType(program.f.__code__, {**program.f.__globals__, "N": a.shape[0], "M": a.shape[1]})
    source(a, b, c)
    return b, c


@pytest.mark.parametrize("program, m", [(first_element_from_outside, 40), (first_element_from_outside_on_the_stack, 6)])
def test_an_element_only_the_outside_fill_stores_reaches_every_iteration(program, m):
    sdfg = canonical(program)
    assert not outer_loops(sdfg)
    assert private_copies(sdfg)
    a = np.random.default_rng(0).random((16, m))
    b = np.zeros_like(a)
    sdfg(A=a, B=b, N=16, **({"M": m} if "M" in sdfg.arglist() else {}))
    row = np.concatenate([np.ones((16, 1)), 2.0 * a[:, 1:]], axis=1)
    assert np.allclose(b[:, 1:], row[:, 1:] + row[:, :-1])


def test_the_elements_a_strided_store_skips_keep_the_outside_value():
    sdfg = canonical(every_other_element_stored)
    a = np.random.default_rng(1).random((16, 40))
    b = np.zeros_like(a)
    sdfg(A=a, B=b, N=16, M=40)
    row = np.ones((16, 80))
    row[:, ::2] = a
    assert np.allclose(b[:, 1:], row[:, 1:40] + row[:, :39])


@pytest.mark.parametrize("n", [16, 0])
@pytest.mark.parametrize(
    "program, lifted, copied",
    [
        (refilled_from_an_argument, True, True),
        (filled_in_part, True, True),
        (shrinking_part_read_back, True, False),
        (stored_part_shrinks, False, False),
        (one_element_per_iteration, False, False),
        (read_before_the_store, False, False),
        (read_after_the_loop, False, False),
    ],
)
def test_a_loop_lifts_with_the_outside_value_or_stays_sequential(program, lifted, copied, n):
    """What an earlier iteration stored, or what is read after the loop, keeps the loop sequential."""
    sdfg = canonical(program)
    assert bool(outer_loops(sdfg)) != lifted
    assert bool(private_copies(sdfg)) == copied
    a = np.random.default_rng(2).random((max(n, 1), 40))
    c = np.random.default_rng(3).random(40)
    b, after = np.zeros_like(a), c.copy()
    sdfg(A=a, B=b, C=after, N=n, M=40)
    expected, expected_after = sequential_reference(program, a[:n], c)
    assert np.allclose(b[:n], expected) and np.allclose(after, expected_after)


def test_a_buffer_the_iteration_stores_whole_takes_no_copy_of_the_outside_value():
    sdfg = canonical(every_element_stored)
    assert not outer_loops(sdfg)
    fills = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet) and not n.in_connectors]
    assert not fills, fills
    names = {name for sd in sdfg.all_sdfgs_recursive() for name in sd.arrays}
    assert not {name for name in names if name.startswith("row_outside")}, names


if __name__ == "__main__":
    pytest.main([__file__])
