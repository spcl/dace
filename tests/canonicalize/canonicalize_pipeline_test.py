# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-end unit tests for the full ``canonicalize`` pipeline.

Each kernel exercises a different stage path (lower-to-loops, fission,
normalize, parallelize, fuse, conditional recombination, indirection)
and asserts the canonicalized SDFG validates and is numerically
identical to a deep-copied pre-canonicalization run. Includes an
idempotence check (canonicalizing twice stays valid and value-
preserving). Kernels use the dace Python frontend.
"""

import copy

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
M = dace.symbol("M")


def nmaps(sdfg: dace.SDFG) -> int:
    return sum(1 for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))


def nloops(sdfg: dace.SDFG) -> int:
    return sum(1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion))


def nconds(sdfg: dace.SDFG) -> int:
    return sum(1 for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, ConditionalBlock))


def structure(sdfg: dace.SDFG) -> str:
    """Node/edge/memlet shape of the whole SDFG, with block LABELS and edge insertion order left
    out: canonicalize re-mints a state name on every run and a state name is not the product, while
    a node appearing, a memlet widening or a map range moving all show up as a diff.
    """
    lines: list[str] = []
    for index, state in enumerate(sdfg.states()):
        lines.append(f"STATE {index}")
        ids = {n: i for i, n in enumerate(state.nodes())}
        for node in state.nodes():
            if isinstance(node, nodes.AccessNode):
                lines.append(f"  N{ids[node]} access {node.data}")
            elif isinstance(node, nodes.Tasklet):
                lines.append(f"  N{ids[node]} tasklet {node.code.as_string}")
            elif isinstance(node, nodes.MapEntry):
                lines.append(f"  N{ids[node]} map {node.map.params} {node.map.range}")
            else:
                lines.append(f"  N{ids[node]} {type(node).__name__}")
        lines.extend(
            sorted(f"  E N{ids[e.src]}:{e.src_conn} -> N{ids[e.dst]}:{e.dst_conn} {e.data}" for e in state.edges())
        )
    lines.extend(
        f"CFG {type(region).__name__} {len(region.nodes())}" for region in sdfg.all_control_flow_regions(recursive=True)
    )
    return "\n".join(lines)


@dace.program
def elemwise(a: dace.float64[N], b: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] * 2.0 + 1.0


@dace.program
def stencil1d(a: dace.float64[N], b: dace.float64[N]):
    for i in dace.map[1 : N - 1]:
        b[i] = a[i - 1] + a[i] + a[i + 1]


@dace.program
def two_independent(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] + 1.0
        d[i] = c[i] * 3.0


@dace.program
def nested_maps(a: dace.float64[N, M], b: dace.float64[N, M]):
    for i in dace.map[0:N]:
        for j in dace.map[0:M]:
            b[i, j] = a[i, j] * 2.0 + 1.0


@dace.program
def jacobi2d(a: dace.float64[N, M], b: dace.float64[N, M]):
    for i, j in dace.map[1 : N - 1, 1 : M - 1]:
        b[i, j] = 0.25 * (a[i - 1, j] + a[i + 1, j] + a[i, j - 1] + a[i, j + 1])


@dace.program
def gather(a: dace.float64[N], idx: dace.int32[N], b: dace.float64[N], c: dace.float64[N], e: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[idx[i]]
        e[i] = c[idx[i]]


@dace.program
def strided(a: dace.float64[40], b: dace.float64[40]):
    for i in dace.map[3:31:4]:
        b[i] = a[i] + 5.0


@dace.program
def guarded(a: dace.float64[N], b: dace.float64[N], active: dace.int32[1]):
    if active[0] > 0:
        for i in dace.map[0:N]:
            b[i] = a[i] * 2.0


def test_canonicalize_elementwise():
    rng = np.random.default_rng(42)
    n = 24
    a = rng.random(n)
    ref = np.zeros(n)
    copy.deepcopy(elemwise.to_sdfg(simplify=True))(a=a.copy(), b=ref, N=n)

    sdfg = elemwise.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, N=n)
    assert np.allclose(out, ref) and np.allclose(out, a * 2.0 + 1.0)
    assert (nmaps(sdfg), nloops(sdfg)) == (1, 0), "the elementwise map did not survive as the one parallel map"


def test_canonicalize_stencil_1d():
    rng = np.random.default_rng(42)
    n = 32
    a = rng.random(n)
    ref = np.zeros(n)
    copy.deepcopy(stencil1d.to_sdfg(simplify=True))(a=a.copy(), b=ref, N=n)

    sdfg = stencil1d.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    out = np.zeros(n)
    sdfg(a=a.copy(), b=out, N=n)
    assert np.allclose(out, ref)
    exp = np.zeros(n)
    exp[1 : n - 1] = a[0 : n - 2] + a[1 : n - 1] + a[2:n]
    assert np.allclose(out, exp)
    assert (nmaps(sdfg), nloops(sdfg)) == (1, 0), "the stencil did not stay one parallel map"


def test_canonicalize_two_independent_fission_fuse_roundtrip():
    rng = np.random.default_rng(42)
    n = 20
    a, c = rng.random(n), rng.random(n)
    ref_b, ref_d = np.zeros(n), np.zeros(n)
    copy.deepcopy(two_independent.to_sdfg(simplify=True))(a=a.copy(), b=ref_b, c=c.copy(), d=ref_d, N=n)

    sdfg = two_independent.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    out_b, out_d = np.zeros(n), np.zeros(n)
    sdfg(a=a.copy(), b=out_b, c=c.copy(), d=out_d, N=n)
    assert np.allclose(out_b, ref_b) and np.allclose(out_d, ref_d)
    assert np.allclose(out_b, a + 1.0) and np.allclose(out_d, c * 3.0)
    # Fission splits the body, fusion puts the two independent statements back under one map.
    assert (nmaps(sdfg), nloops(sdfg)) == (1, 0), f"fission/fuse left {nmaps(sdfg)} maps, {nloops(sdfg)} loops"


@pytest.mark.parametrize("target", [None, "cpu", "gpu"])
def test_nested_maps_collapse_on_every_target(target):
    """The canonical form collapses a perfect map nest on every target; CPU codegen renders it as a nest again."""
    dimensions = [2]
    sdfg = nested_maps.to_sdfg(simplify=False)
    if target is None:
        canonicalize(sdfg, validate=True)
    else:
        canonicalize(sdfg, target=target, validate=True)

    state = next(sdfg.states())
    entries = [node for node in state.nodes() if isinstance(node, nodes.MapEntry)]
    assert sorted(len(entry.map.params) for entry in entries) == dimensions
    assert sum(state.entry_node(entry) in entries for entry in entries) == len(dimensions) - 1

    a = np.arange(30.0).reshape(5, 6).copy()
    out = np.zeros_like(a)
    sdfg(a=a, b=out, N=5, M=6)
    np.testing.assert_allclose(out, a * 2.0 + 1.0)


def test_canonicalize_jacobi_2d():
    rng = np.random.default_rng(42)
    n, m = 16, 12
    a = rng.random((n, m))
    ref = np.zeros((n, m))
    copy.deepcopy(jacobi2d.to_sdfg(simplify=True))(a=a.copy(), b=ref, N=n, M=m)

    sdfg = jacobi2d.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    out = np.zeros((n, m))
    sdfg(a=a.copy(), b=out, N=n, M=m)
    assert np.allclose(out, ref)
    exp = np.zeros((n, m))
    exp[1 : n - 1, 1 : m - 1] = 0.25 * (
        a[0 : n - 2, 1 : m - 1] + a[2:n, 1 : m - 1] + a[1 : n - 1, 0 : m - 2] + a[1 : n - 1, 2:m]
    )
    assert np.allclose(out, exp)
    assert (nmaps(sdfg), nloops(sdfg)) == (1, 0), "the 2-D nest must stay one collapsed map"


def test_canonicalize_indirect_gather():
    rng = np.random.default_rng(42)
    n = 28
    a, c = rng.random(n), rng.random(n)
    idx = rng.integers(0, n, size=n).astype(np.int32)
    ref_b, ref_e = np.zeros(n), np.zeros(n)
    copy.deepcopy(gather.to_sdfg(simplify=True))(a=a.copy(), idx=idx.copy(), b=ref_b, c=c.copy(), e=ref_e, N=n)

    sdfg = gather.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    out_b, out_e = np.zeros(n), np.zeros(n)
    sdfg(a=a.copy(), idx=idx.copy(), b=out_b, c=c.copy(), e=out_e, N=n)
    assert np.allclose(out_b, ref_b) and np.allclose(out_e, ref_e)
    assert np.allclose(out_b, a[idx]) and np.allclose(out_e, c[idx])
    assert (nmaps(sdfg), nloops(sdfg)) == (1, 0), "the indirection must not cost the parallel map"


def test_canonicalize_strided_map_normalized():
    rng = np.random.default_rng(42)
    a = rng.random(40)
    ref = np.zeros(40)
    copy.deepcopy(strided.to_sdfg(simplify=True))(a=a.copy(), b=ref)

    sdfg = strided.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    out = np.zeros(40)
    sdfg(a=a.copy(), b=out)
    assert np.allclose(out, ref)
    exp = np.zeros(40)
    exp[3:31:4] = a[3:31:4] + 5.0
    assert np.allclose(out, exp)
    (entry,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert str(entry.map.range) == "0:25:4", f"the strided map must start at 0 and keep its stride: {entry.map.range}"
    assert nloops(sdfg) == 0


@pytest.mark.parametrize("av", [1, 0])
def test_canonicalize_guarded_conditional(av):
    rng = np.random.default_rng(42)
    n = 18
    a = rng.random(n)
    ref = np.full(n, 7.0)
    copy.deepcopy(guarded.to_sdfg(simplify=True))(a=a.copy(), b=ref, active=np.array([av], np.int32), N=n)

    sdfg = guarded.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    out = np.full(n, 7.0)
    sdfg(a=a.copy(), b=out, active=np.array([av], np.int32), N=n)
    assert np.allclose(out, ref), f"mismatch active={av}"
    assert np.allclose(out, a * 2.0 if av > 0 else np.full(n, 7.0))
    assert (nmaps(sdfg), nloops(sdfg)) == (1, 0), "the guarded body lost its parallel map"
    assert nconds(sdfg) == 1, f"the data-dependent guard must survive; got {nconds(sdfg)} conditionals"


def test_canonicalize_is_idempotent():
    """The second application is a FIXED POINT: same values is the weaker half, the structure being
    byte-identical is the claim, since a pipeline that keeps rewriting its own output can stay
    value-preserving forever while the graph drifts."""
    rng = np.random.default_rng(42)
    n = 22
    a, c = rng.random(n), rng.random(n)
    ref_b, ref_d = np.zeros(n), np.zeros(n)
    copy.deepcopy(two_independent.to_sdfg(simplify=True))(a=a.copy(), b=ref_b, c=c.copy(), d=ref_d, N=n)

    sdfg = two_independent.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    once = structure(sdfg)
    canonicalize(sdfg, validate=True)
    assert structure(sdfg) == once, "the second canonicalize rewrote its own output"

    out_b, out_d = np.zeros(n), np.zeros(n)
    sdfg(a=a.copy(), b=out_b, c=c.copy(), d=out_d, N=n)
    assert np.allclose(out_b, ref_b) and np.allclose(out_d, ref_d)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
