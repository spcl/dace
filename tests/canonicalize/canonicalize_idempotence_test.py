# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Canonicalizing an already-canonical SDFG must not undo its parallelization.

The recipe lowers every Map back to a LoopRegion at its ``lower`` stage and re-parallelizes at
``parallelize``, so a second run is a full round trip through the loop form. Anything that
widened a memlet on the way through -- a scope summary recomputed against a body that indexes
absolutely, say -- shows up here as a map that does not come back, and nowhere else: the first
run still looks perfect.

The vectorizer runs ``canonicalize`` at its OWN entry, so a caller that canonicalizes first
takes exactly this path on every kernel.
"""

import numpy as np
import pytest

import dace
from dace.sdfg import nodes as nd
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def guarded_elementwise(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]):
    """A guard the body needs for its range: ``b[i + 1]`` runs off the end at ``i = N - 1``."""
    for i in range(N):
        if i + 1 < N:
            a[i] = a[i] + b[i + 1] * c[i]


@dace.program
def triangular_wavefront(a: dace.float64[N, N]):
    """A map lifted on a proof ``LoopToMap`` cannot redo (a skewed wavefront)."""
    for i in range(1, N):
        for j in range(i, N):
            a[i, j] = (a[i, j] + a[i - 1, j] + a[i, j - 1]) / 3.0


@dace.program
def threshold_pack(src: dace.float64[N], packed: dace.float64[N], count: dace.int64[1]):
    """A stream compaction, lifted to a scan and a scatter map."""
    n = 0
    for i in range(N):
        if src[i] > 0.0:
            packed[n] = src[i] * 2.0
            n = n + 1
    count[0] = n


@dace.program
def nested_rows(a: dace.float64[M, N], b: dace.float64[M, N]):
    for j in range(M):
        for i in range(N):
            a[j, i] = a[j, i] + b[j, i] * 2.0


def map_dims(sdfg):
    """The dimensionality of every map, sorted: a second run may rename parameters, never drop a map."""
    return sorted(len(m.map.params) for m, _ in sdfg.all_nodes_recursive() if isinstance(m, nd.MapEntry))


def canonicalized_twice(program) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, peel_limit=4)
    first = map_dims(sdfg)
    assert first, "fixture stopped producing a map -- the round trip is no longer under test"

    canonicalize(sdfg, validate=True, peel_limit=4)
    assert map_dims(sdfg) == first, "a second canonicalize dropped a map the first one had proven parallel"
    return sdfg


@pytest.mark.parametrize("program", [guarded_elementwise, nested_rows], ids=["guarded", "nested"])
def test_second_canonicalize_keeps_every_map(program):
    canonicalized_twice(program)


def test_a_wavefront_map_survives_a_second_canonicalization():
    sdfg = canonicalized_twice(triangular_wavefront)
    got = np.arange(36.0).reshape(6, 6).copy()
    expected = got.copy()
    for i in range(1, 6):
        for j in range(i, 6):
            expected[i, j] = (expected[i, j] + expected[i - 1, j] + expected[i, j - 1]) / 3.0
    sdfg(a=got, N=6)
    assert np.allclose(got, expected)


def test_a_stream_compaction_map_survives_a_second_canonicalization():
    sdfg = canonicalized_twice(threshold_pack)
    src = np.array([1.0, -1.0, 2.0, -2.0, 3.0, 0.0])
    packed, count = np.zeros(6), np.zeros(1, dtype=np.int64)
    sdfg(src=src, packed=packed, count=count, N=6)
    assert count[0] == 3 and np.array_equal(packed, [2.0, 4.0, 6.0, 0.0, 0.0, 0.0])


def test_second_canonicalize_leaves_no_growing_subset():
    """No memlet inside a map scope may span ``0`` up to the map's own parameter.

    ``a[0:i + 1]`` says iteration ``i`` touches everything written so far -- a triangular write.
    It is a sound over-approximation of the single element ``a[i]``, which is why it survives
    validation, and it is exactly what makes the next ``LoopToMap`` refuse the loop. Pinned as a
    shape, not as a specific subset string, so it catches the pathology wherever it appears.
    """
    sdfg = guarded_elementwise.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, peel_limit=4)
    canonicalize(sdfg, validate=True, peel_limit=4)

    checked = 0
    for entry, state in sdfg.all_nodes_recursive():
        if not isinstance(entry, nd.MapEntry):
            continue
        params = {dace.symbolic.symbol(p) for p in entry.map.params}
        for node in state.scope_subgraph(entry, include_entry=True, include_exit=True).nodes():
            for edge in state.all_edges(node):
                if edge.data is None or edge.data.subset is None:
                    continue
                checked += 1
                for begin, end, _ in edge.data.subset.ndrange():
                    growing = begin == 0 and (dace.symbolic.pystr_to_symbolic(str(end)).free_symbols & params)
                    assert not growing, (
                        f"{edge.src} -> {edge.dst}: subset {edge.data.subset} grows with the "
                        f"map parameter instead of naming one element"
                    )
    assert checked, "no in-scope memlet was inspected -- fixture no longer covers the case"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
