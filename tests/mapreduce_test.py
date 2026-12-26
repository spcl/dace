# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import contextlib
import io

import numpy as np
import pytest

import dace
import dace.libraries.standard as stdlib
from dace.transformation.dataflow import MapCollapse, MapFusionVertical, MapReduceFusion, MapWCRFusion
from dace.transformation.passes import FuseMaps

W = dace.symbol("W")
H = dace.symbol("H")

M = dace.symbol("M")
N = dace.symbol("N")
K = dace.symbol("K")
BINS = 256


@dace.program
def histogram(A: dace.uint8[H, W], hist: dace.uint32[BINS]):
    # Declarative version
    tmp = dace.define_local([BINS, H, W], dace.uint32)

    @dace.map(_[0:H, 0:W, 0:BINS])
    def zero_tmp(i, j, b):
        t >> tmp[b, i, j]
        t = 0

    @dace.map(_[0:H, 0:W])
    def compute_declarative(i, j):
        a << A[i, j]
        out >> tmp(1)[:, i, j]
        out[a] = 1

    dace.reduce(lambda a, b: a + b, tmp, hist, axis=(1, 2))


@dace.program
def mapreduce_test(A: dace.float32[H, W], B: dace.float32[H, W], sum: dace.float32[1]):
    tmp = dace.define_local([H, W], dace.float32)

    @dace.map(_[0:H, 0:W])
    def compute_tile(i, j):
        a << A[i, j]
        b >> B[i, j]
        t >> tmp[i, j]

        b = a * 5
        t = a * 5

    sum[:] = dace.reduce(lambda a, b: a + b, tmp, identity=0)


@dace.program
def mapreduce_test_2(A: dace.float64[M, N], B: dace.float64[N, K], C: dace.float64[M, K]):
    # Transient variable
    tmp = dace.define_local([M, K, N], dtype=A.dtype)

    @dace.map(_[0:K, 0:N, 0:M])
    def multiplication(j, k, i):
        in_A << A[i, k]
        in_B << B[k, j]
        out >> tmp[i, j, k]

        out = in_A * in_B

    C[:] = dace.reduce(lambda a, b: a + b, tmp, axis=2, identity=0)


@dace.program
def mapreduce_test_3(A: dace.float32[1, H, 1, W, 1], B: dace.float32[H, W], sum: dace.float32[1]):
    tmp = dace.define_local([1, H, 1, W, 1], dace.float32)

    @dace.map(_[0:H, 0:W])
    def compute_tile(i, j):
        a << A[0, i, 0, j, 0]
        b >> B[i, j]
        t >> tmp[0, i, 0, j, 0]

        b = a * 5
        t = a * 5

    dace.reduce(lambda a, b: a + b, tmp, sum)


@dace.program
def mapreduce_test_4(A: dace.float64[M, N], B: dace.float64[N, K], C: dace.float64[M, K], D: dace.float64[M, K, N]):
    # Transient variable
    tmp = dace.define_local([M, K, N], dtype=A.dtype)

    @dace.map(_[0:K, 0:N, 0:M])
    def multiplication(j, k, i):
        in_A << A[i, k]
        in_B << B[k, j]
        scale >> D[i, j, k]
        out >> tmp[i, j, k]

        out = in_A * in_B
        scale = in_A * 5

    dace.reduce(lambda a, b: a + b, tmp, C, axis=2, identity=0)


@dace.program
def mapreduce_twomaps(A: dace.float64[M, K], B: dace.float64[K, N], C: dace.float64[M, N]):
    # Transient variable
    tmp = dace.define_local([M, N, K], dtype=A.dtype)

    @dace.map(_[0:K, 0:N, 0:M])
    def multiplication(k, j, i):
        in_A << A[i, k]
        in_B << B[k, j]
        out >> tmp[i, j, k]

        out = in_A * in_B

    @dace.mapscope
    def summation_outer(i: _[0:M], j: _[0:N]):

        @dace.map
        def summation_inner(k: _[0:K]):
            ti << tmp[i, j, k]
            out_C >> C(1, lambda a, b: a + b)[i, j]
            out_C = ti


@dace.program
def mapreduce_onemap(A: dace.float64[M, K], B: dace.float64[K, N], C: dace.float64[M, N]):
    # Transient variable
    tmp = dace.define_local([M, N, K], dtype=A.dtype)

    @dace.map(_[0:K, 0:N, 0:M])
    def multiplication(k, j, i):
        in_A << A[i, k]
        in_B << B[k, j]
        out >> tmp[i, j, k]

        out = in_A * in_B

    @dace.map
    def summation_outer(i: _[0:M], k: _[0:K], j: _[0:N]):
        ti << tmp[i, j, k]
        out_C >> C(1, lambda a, b: a + b)[i, j]
        out_C = ti


def onetest(program):
    M = 50
    N = 20
    K = 5

    print("Matrix multiplication %dx%dx%d" % (M, N, K))

    A = np.random.rand(M, K)
    B = np.random.rand(K, N)
    C = np.zeros([M, N], np.float64)
    C_regression = A @ B

    sdfg = program.to_sdfg()
    sdfg.simplify()
    sdfg.apply_transformations([MapFusionVertical, MapWCRFusion])
    sdfg(A=A, B=B, C=C, M=M, N=N, K=K)

    diff = np.linalg.norm(C_regression - C) / (M * N)
    print("Difference:", diff)
    assert diff <= 1e-5


def test_basic():
    W = 128
    H = 128

    print("Map-Reduce Test %dx%d" % (W, H))

    A = dace.ndarray([H, W], dtype=dace.float32)
    B = dace.ndarray([H, W], dtype=dace.float32)
    res = dace.ndarray([1], dtype=dace.float32)
    A[:] = np.random.rand(H, W).astype(dace.float32.type)
    B[:] = dace.float32(0)
    res[:] = dace.float32(0)

    mapreduce_test(A, B, res)

    diff = np.linalg.norm(5 * A - B) / np.linalg.norm(5 * A)
    diff_res = np.linalg.norm(np.sum(B) - res[0]) / np.linalg.norm(np.sum(B))
    # diff_res = abs((np.sum(B) - res[0])).view(type=np.ndarray)
    print("Difference:", diff, diff_res)
    print("==== Program end ====")
    assert diff <= 1e-5 and diff_res <= 1


def test_mmm():
    M = 50
    N = 20
    K = 5

    print("Matrix multiplication %dx%dx%d" % (M, N, K))

    # Initialize arrays: Randomize A and B, zero C
    A = dace.ndarray([M, N], dtype=dace.float64)
    B = dace.ndarray([N, K], dtype=dace.float64)
    C = dace.ndarray([M, K], dtype=dace.float64)
    A[:] = np.random.rand(M, N).astype(dace.float64.type)
    B[:] = np.random.rand(N, K).astype(dace.float64.type)
    C[:] = dace.float64(0)

    A_regression = np.ndarray([M, N], dtype=np.float64)
    B_regression = np.ndarray([N, K], dtype=np.float64)
    C_regression = np.ndarray([M, K], dtype=np.float64)
    A_regression[:] = A[:]
    B_regression[:] = B[:]
    C_regression[:] = C[:]

    mapreduce_test_2(A, B, C)
    np.dot(A_regression, B_regression, C_regression)

    diff = np.linalg.norm(C_regression - C) / np.linalg.norm(C_regression)
    print(C_regression)
    print(C)
    print("Difference:", diff)
    assert diff <= 1e-10


def test_extradims():
    W = 128
    H = 128

    print("Map-Reduce Test %dx%d" % (W, H))

    A = dace.ndarray([1, H, 1, W, 1], dtype=dace.float32)
    B = dace.ndarray([H, W], dtype=dace.float32)
    res = dace.ndarray([1], dtype=dace.float32)
    A[:] = np.random.rand(1, H, 1, W, 1).astype(dace.float32.type)
    B[:] = dace.float32(0)
    res[:] = dace.float32(0)

    mapreduce_test_3(A, B, res)

    diff = np.linalg.norm(5 * A.reshape((H, W)) - B) / (H * W)
    diff_res = abs(np.sum(B) - res[0]).view(type=np.ndarray)
    print("Difference:", diff, diff_res)
    print("==== Program end ====")
    assert diff <= 1e-5 and diff_res <= 1


def test_permuted():
    M = 50
    N = 20
    K = 5

    print("Matrix multiplication %dx%dx%d" % (M, N, K))

    # Initialize arrays: Randomize A and B, zero C
    A = dace.ndarray([M, N], dtype=dace.float64)
    B = dace.ndarray([N, K], dtype=dace.float64)
    C = dace.ndarray([M, K], dtype=dace.float64)
    D = dace.ndarray([M, K, N], dtype=dace.float64)
    A[:] = np.random.rand(M, N).astype(dace.float64.type)
    B[:] = np.random.rand(N, K).astype(dace.float64.type)
    C[:] = dace.float64(0)
    D[:] = dace.float64(0)

    A_regression = np.ndarray([M, N], dtype=np.float64)
    B_regression = np.ndarray([N, K], dtype=np.float64)
    C_regression = np.ndarray([M, K], dtype=np.float64)
    A_regression[:] = A[:]
    B_regression[:] = B[:]
    C_regression[:] = C[:]

    mapreduce_test_4(A, B, C, D)
    np.dot(A_regression, B_regression, C_regression)

    diff = np.linalg.norm(C_regression - C) / (M * K)
    print("Difference:", diff)
    assert diff <= 1e-5


def test_histogram():
    W = 32
    H = 32

    print("Histogram (dec) %dx%d" % (W, H))

    A = np.random.randint(0, BINS, (H, W)).astype(np.uint8)
    hist = np.zeros([BINS], dtype=np.uint32)

    sdfg = histogram.to_sdfg()
    sdfg.simplify()
    sdfg.apply_transformations(MapReduceFusion)
    sdfg(A=A, hist=hist, H=H, W=W)

    diff = np.linalg.norm(np.histogram(A, bins=BINS, range=(0, BINS))[0] - hist)
    print("Difference:", diff)
    print("==== Program end ====")
    assert diff <= 1e-5


def test_mapreduce_twomaps():
    onetest(mapreduce_twomaps)


def test_mapreduce_onemap():
    onetest(mapreduce_onemap)


def test_fuse_maps_removes_the_reduced_intermediate():
    """``FuseMaps``'s vertical phase must reach a Map that feeds a Reduce, not only a Map.

    ``MapFusionVertical`` matches Map -> Map, so on its own it leaves the whole reduced array
    materialized between the two. That intermediate is the size of the input, and it is why a
    reduction over a computed expression costs a second pass over it.
    """
    N = 64

    @dace.program
    def reduce_a_product(a: dace.float64[N], b: dace.float64[N], out: dace.float64[1]):
        out[0] = np.sum(a * b)

    def sized_transients(sdfg):
        return sorted(k for k, v in sdfg.arrays.items() if v.transient and v.total_size != 1)

    without = reduce_a_product.to_sdfg(simplify=True)
    FuseMaps(perform_vertical_map_fusion=False).apply_pass(without, {})
    assert sized_transients(without), "nothing to remove: the test no longer covers the case"

    with_it = reduce_a_product.to_sdfg(simplify=True)
    FuseMaps().apply_pass(with_it, {})
    assert not sized_transients(with_it), f"intermediate survived: {sized_transients(with_it)}"
    assert not [n for n, _ in with_it.all_nodes_recursive() if isinstance(n, stdlib.Reduce)]
    assert any(e.data.wcr for sd in with_it.all_sdfgs_recursive() for st in sd.states() for e in st.edges()), (
        "the Reduce went away without leaving a WCR behind"
    )

    with_it.validate()
    rng = np.random.default_rng(0)
    a, b = rng.random(N), rng.random(N)
    out = np.zeros(1)
    with_it(a=a.copy(), b=b.copy(), out=out)
    # A parallel WCR reassociates, so this is close, not bit-identical.
    assert np.allclose(out[0], np.sum(a * b))


def test_a_second_body_tasklet_does_not_break_the_match():
    """``apply`` finds the reduced intermediate among ALL the exit's in-edges, so ``can_be_applied``
    must too. Reading only the matched tasklet's own edges raised a bare StopIteration as soon as a
    map body held a second tasklet writing elsewhere and the matcher bound that one -- swallowed by
    the matcher into a printed warning, six per npbench nbody build."""
    n = 8
    sdfg = dace.SDFG("two_body_writers")
    sdfg.add_array("a", (N,), dace.float64)
    sdfg.add_array("other", (N,), dace.float64)
    sdfg.add_array("out", (1,), dace.float64)
    sdfg.add_transient("tmp", (N,), dace.float64)

    state = sdfg.add_state()
    me, mx = state.add_map("m", dict(i="0:N"))
    read = state.add_read("a")
    # Insertion order is load-bearing: the matcher reaches the non-producing tasklet first, which is
    # exactly the binding that used to raise.
    copy = state.add_tasklet("copy", {"inp"}, {"o"}, "o = inp + 1.0")
    scale = state.add_tasklet("scale", {"inp"}, {"o"}, "o = inp * 2.0")
    tmp = state.add_access("tmp")
    state.add_memlet_path(read, me, copy, dst_conn="inp", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(read, me, scale, dst_conn="inp", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(copy, mx, state.add_write("other"), src_conn="o", memlet=dace.Memlet("other[i]"))
    state.add_memlet_path(scale, mx, tmp, src_conn="o", memlet=dace.Memlet("tmp[i]"))

    red = state.add_reduce("lambda a, b: a + b", None, identity=0)
    state.add_edge(tmp, None, red, "_in", dace.Memlet("tmp[0:N]"))
    state.add_edge(red, "_out", state.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()

    with contextlib.redirect_stdout(io.StringIO()) as captured:
        applied = sdfg.apply_transformations_repeated(MapReduceFusion)
    # The matcher prints and swallows every exception a `can_be_applied` raises, so the warning it
    # prints is the only place the failure is observable.
    assert "exception" not in captured.getvalue(), captured.getvalue()
    assert applied == 1, "the reduction should still fuse into the map"
    assert not [node for node in state.nodes() if isinstance(node, stdlib.Reduce)]

    rng = np.random.default_rng(20260830)
    a = rng.random(n)
    other, out = np.zeros(n), np.zeros(1)
    sdfg(a=a.copy(), other=other, out=out, N=n)
    assert np.allclose(out[0], (a * 2.0).sum()), f"reduction wrong: {out[0]}"
    assert np.allclose(other, a + 1.0), "the second body tasklet lost its output"


def test_a_reduction_inside_an_outer_map_is_reinitialized_every_outer_iteration():
    """The fused WCR accumulates into a transient that lives inside an outer map, so its identity
    has to be written once per outer iteration. An init state before the whole state writes it once
    for all of them: every row then sums the rows before it, and the parallel rows race."""
    n, m = 6, 5
    sdfg = dace.SDFG("reduce_in_outer_map")
    sdfg.add_array("a", (N, M), dace.float64)
    sdfg.add_array("out", (N,), dace.float64)
    sdfg.add_transient("tmp", (M,), dace.float64)
    sdfg.add_transient("s", (1,), dace.float64)

    state = sdfg.add_state()
    ome, omx = state.add_map("rows", dict(b="0:N"))
    ime, imx = state.add_map("cols", dict(j="0:M"))
    square = state.add_tasklet("square", {"inp"}, {"o"}, "o = inp * inp")
    tmp, acc = state.add_access("tmp"), state.add_access("s")
    previous = state.add_tasklet("previous", {}, {"o"}, "o = 7.0")
    previous_acc = state.add_access("s")
    state.add_nedge(ome, previous, dace.Memlet())
    state.add_edge(previous, "o", previous_acc, None, dace.Memlet("s[0]"))
    state.add_nedge(previous_acc, tmp, dace.Memlet())
    state.add_memlet_path(state.add_read("a"), ome, ime, square, dst_conn="inp", memlet=dace.Memlet("a[b, j]"))
    state.add_memlet_path(square, imx, tmp, src_conn="o", memlet=dace.Memlet("tmp[j]"))
    red = state.add_reduce("lambda x, y: x + y", None, identity=0)
    state.add_edge(tmp, None, red, "_in", dace.Memlet("tmp[0:M]"))
    state.add_edge(red, "_out", acc, None, dace.Memlet("s[0]"))
    store = state.add_tasklet("store", {"inp"}, {"o"}, "o = inp")
    state.add_edge(acc, None, store, "inp", dace.Memlet("s[0]"))
    state.add_memlet_path(store, omx, state.add_write("out"), src_conn="o", memlet=dace.Memlet("out[b]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    ordered = [
        edge
        for edge in state.out_edges(previous_acc)
        if edge.data.is_empty() and isinstance(edge.dst, dace.nodes.MapEntry)
    ]
    assert len(ordered) == 1
    assert ordered[0].dst.map.label.startswith("freduce_init")
    identity_out = [
        edge.dst
        for edge in state.out_edges(state.exit_node(ordered[0].dst))
        if isinstance(edge.dst, dace.nodes.AccessNode) and edge.dst.data == "s"
    ]
    assert len(identity_out) == 1
    assert any(edge.src is identity_out[0] and edge.dst is ime and edge.data.is_empty() for edge in state.in_edges(ime))

    a = np.random.default_rng(20261013).random((n, m))
    out = np.zeros(n)
    sdfg(a=a.copy(), out=out, N=n, M=m)
    assert np.allclose(out, (a * a).sum(axis=1)), out


# Reproducer: reducing every axis into one element of a 2-D output (np.sum(X * X, axis=1, keepdims=True)) wrote the
# fused WCR to element [0] of that output, which validation refused (kmeans, L sweep 927096)
def test_a_full_reduction_into_an_element_of_a_matrix_keeps_the_element():
    n, m = 6, 5
    sdfg = dace.SDFG("reduce_into_matrix_element")
    sdfg.add_array("a", (N, M), dace.float64)
    sdfg.add_array("out", (N, 1), dace.float64)
    sdfg.add_transient("tmp", (1, M), dace.float64)

    state = sdfg.add_state()
    ome, omx = state.add_map("rows", dict(b="0:N"))
    ime, imx = state.add_map("cols", dict(j="0:M"))
    square = state.add_tasklet("square", {"inp"}, {"o"}, "o = inp * inp")
    tmp = state.add_access("tmp")
    state.add_memlet_path(state.add_read("a"), ome, ime, square, dst_conn="inp", memlet=dace.Memlet("a[b, j]"))
    state.add_memlet_path(square, imx, tmp, src_conn="o", memlet=dace.Memlet("tmp[0, j]"))
    red = state.add_reduce("lambda x, y: x + y", [0, 1], identity=0)
    state.add_edge(tmp, None, red, "_in", dace.Memlet("tmp[0, 0:M]"))
    state.add_memlet_path(red, omx, state.add_write("out"), memlet=dace.Memlet("out[b, 0]"), src_conn="_out")
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    sdfg.validate()

    a = np.random.default_rng(20261129).random((n, m))
    out = np.zeros((n, 1))
    sdfg(a=a.copy(), out=out, N=n, M=m)
    assert np.allclose(out, (a * a).sum(axis=1, keepdims=True)), out


def test_a_partial_reduction_preserves_singleton_output_axes():
    sdfg = dace.SDFG("reduce_keepdims")
    sdfg.add_array("a", (N, M), dace.float64)
    sdfg.add_array("out", (N, 1), dace.float64)
    sdfg.add_transient("tmp", (N, M), dace.float64)
    state = sdfg.add_state()
    sq = state.add_access("tmp")
    state.add_mapped_tasklet(
        "square",
        dict(i="0:N", j="0:M"),
        dict(inp=dace.Memlet("a[i, j]")),
        "o = inp * inp",
        dict(o=dace.Memlet("tmp[i, j]")),
        output_nodes={"tmp": sq},
        external_edges=True,
    )
    red = state.add_reduce("lambda x, y: x + y", axes=[1], identity=0)
    state.add_edge(sq, None, red, "_in", dace.Memlet("tmp[0:N, 0:M]"))
    state.add_edge(red, "_out", state.add_write("out"), None, dace.Memlet("out[0:N, 0:1]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    sdfg.validate()
    assert "tmp" not in sdfg.arrays

    n, m = 4, 3
    a = np.random.default_rng(20261129).random((n, m))
    out = np.full((n, 1), np.nan)
    sdfg(a=a, out=out, N=n, M=m)
    np.testing.assert_allclose(out, np.sum(a * a, axis=1, keepdims=True))


# Reproducer: npbench resnet's ``output[:, i, j, :] = np.sum(..., axis=(1, 2, 3))`` fused into the write
# ``output[n, c]``, two dimensions short, and canonicalize ended in an invalid SDFG
@pytest.mark.parametrize(
    ("operand", "axis", "output", "target"),
    [
        (("N", "K", "M"), 1, ("N", "3", "4", "M"), "0:N, 1, 2, 0:M"),
        (("K", "N"), 0, ("N", "3"), "0:N, 2"),
    ],
    ids=["elements_between_the_kept_axes", "as_many_dimensions_as_the_operand"],
)
def test_a_reduction_into_a_slice_keeps_the_fixed_elements(operand, axis, output, target):
    sizes = {"N": 5, "K": 3, "M": 2}
    sdfg = dace.SDFG("reduce_into_fixed_elements")
    sdfg.add_array("a", operand, dace.float64)
    sdfg.add_array("out", output, dace.float64)
    sdfg.add_transient("sq", operand, dace.float64)
    state = sdfg.add_state()
    sq = state.add_access("sq")
    point = ", ".join(f"i{d}" for d in range(len(operand)))
    state.add_mapped_tasklet(
        "square",
        {f"i{d}": f"0:{size}" for d, size in enumerate(operand)},
        {"inp": dace.Memlet(f"a[{point}]")},
        "o = inp * inp",
        {"o": dace.Memlet(f"sq[{point}]")},
        output_nodes={"sq": sq},
        external_edges=True,
    )
    red = state.add_reduce("lambda x, y: x + y", axes=[axis], identity=0)
    state.add_edge(sq, None, red, "_in", dace.Memlet.from_array("sq", sdfg.arrays["sq"]))
    state.add_edge(red, "_out", state.add_write("out"), None, dace.Memlet(f"out[{target}]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    sdfg.validate()

    a = np.random.default_rng(7).random([sizes[size] for size in operand])
    out = np.full([sizes.get(size) or int(size) for size in output], -1.0)
    expected = out.copy()
    expected[(slice(None), 1, 2) if len(output) == 4 else (slice(None), 2)] = (a * a).sum(axis=axis)
    sdfg(a=a.copy(), out=out, **{size: sizes[size] for size in operand})
    np.testing.assert_allclose(out, expected)


# Reproducer: a Reduce without identity folds into its zero fill, ordered by an empty edge the fusion dropped with the
# Reduce, so the fill ran after the accumulation and x_sqnorm came out zero (kmeans, L recheck 927127)
def test_a_reduction_folding_into_an_earlier_fill_stays_after_it():
    n, m = 6, 5
    sdfg = dace.SDFG("reduce_after_its_fill")
    sdfg.add_array("a", (N, M), dace.float64)
    sdfg.add_array("out", (N, 1), dace.float64)
    sdfg.add_transient("tmp", (1, M), dace.float64)

    state = sdfg.add_state()
    ome, omx = state.add_map("rows", dict(b="0:N"))
    fill = state.add_tasklet("fill", {}, {"o"}, "o = 0")
    out = state.add_write("out")
    state.add_nedge(ome, fill, dace.Memlet())
    ime, imx = state.add_map("cols", dict(j="0:M"))
    square = state.add_tasklet("square", {"inp"}, {"o"}, "o = inp * inp")
    tmp = state.add_access("tmp")
    state.add_memlet_path(state.add_read("a"), ome, ime, square, dst_conn="inp", memlet=dace.Memlet("a[b, j]"))
    state.add_memlet_path(square, imx, tmp, src_conn="o", memlet=dace.Memlet("tmp[0, j]"))
    red = state.add_reduce("lambda x, y: x + y", [0, 1], identity=None)
    state.add_edge(tmp, None, red, "_in", dace.Memlet("tmp[0, 0:M]"))
    state.add_nedge(fill, red, dace.Memlet())
    state.add_memlet_path(red, omx, out, memlet=dace.Memlet("out[b, 0]", wcr="lambda x, y: x + y"), src_conn="_out")
    state.add_memlet_path(fill, omx, out, src_conn="o", memlet=dace.Memlet("out[b, 0]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    sdfg.validate()
    (inner,) = [n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry) and n.map.label == "cols"]
    assert fill in state.predecessors(inner), "the fill no longer precedes the fused accumulation"

    a = np.random.default_rng(20261129).random((n, m))
    result = np.full((n, 1), 7.0)
    sdfg(a=a.copy(), out=result, N=n, M=m)
    assert np.allclose(result, (a * a).sum(axis=1, keepdims=True)), result


def test_an_ordering_edge_to_the_reduced_intermediate_does_not_block_fusion():
    sdfg = dace.SDFG("reduce_ordered_intermediate")
    sdfg.add_array("a", (8,), dace.float64)
    sdfg.add_array("out", (1,), dace.float64)
    sdfg.add_scalar("factor", dace.float64, transient=True)
    sdfg.add_transient("tmp", (8,), dace.float64)
    state = sdfg.add_state()
    init = state.add_tasklet("init", {}, {"value": None}, "value = 3.0")
    factor = state.add_access("factor")
    state.add_edge(init, "value", factor, None, dace.Memlet("factor[0]"))
    entry, exit_node = state.add_map("scale", {"i": "0:8"})
    scale = state.add_tasklet("scale", {"ain": None, "fin": None}, {"result": None}, "result = ain * fin")
    state.add_memlet_path(state.add_read("a"), entry, scale, dst_conn="ain", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(factor, entry, scale, dst_conn="fin", memlet=dace.Memlet("factor[0]"))
    tmp = state.add_access("tmp")
    state.add_memlet_path(scale, exit_node, tmp, src_conn="result", memlet=dace.Memlet("tmp[i]"))
    state.add_nedge(factor, tmp, dace.Memlet())
    init_out = state.add_tasklet("init_out", {}, {"value": None}, "value = 7.0")
    old_out = state.add_write("out")
    state.add_edge(init_out, "value", old_out, None, dace.Memlet("out[0]"))
    state.add_nedge(old_out, tmp, dace.Memlet())
    reduction = state.add_reduce("lambda a, b: a + b", axes=None, identity=0)
    state.add_edge(tmp, None, reduction, "_in", dace.Memlet("tmp[0:8]"))
    state.add_edge(reduction, "_out", state.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    sdfg.validate()
    assert "tmp" not in sdfg.arrays
    ordered = [e for e in state.out_edges(old_out) if e.data.is_empty()]
    assert len(ordered) == 1 and isinstance(ordered[0].dst, dace.nodes.MapEntry)
    identity_entry = ordered[0].dst
    assert identity_entry.map.label.startswith("freduce_init")
    assert any(
        e.src is factor and e.dst is identity_entry and e.data.is_empty() for e in state.in_edges(identity_entry)
    )
    identity_exit = state.exit_node(identity_entry)
    identity_out = [e.dst for e in state.out_edges(identity_exit) if isinstance(e.dst, dace.nodes.AccessNode)]
    assert len(identity_out) == 1 and identity_out[0].data == "out"
    assert any(e.src is identity_out[0] and e.dst is entry and e.data.is_empty() for e in state.in_edges(entry))
    a = np.random.default_rng(20261130).random(8)
    out = np.zeros(1)
    sdfg(a=a, out=out)
    np.testing.assert_allclose(out[0], 3.0 * np.sum(a))


def test_a_reduction_written_straight_into_the_outer_map_exit_fuses():
    """``InlineSDFG`` drops the access node between a Reduce and the scope exit, so a per-block
    ``out[4b:4b+4] = (A[4b:4b+4] * A[4b:4b+4]).sum(1)`` reaches fusion as ``Reduce -> MapExit``.
    It fuses all the same: unfused, the (4, M) operand is a full-size transient per block (gem's
    per-block sums, two (1024, natoms) stack arrays per thread)."""
    n, m = 8, 5
    sdfg = dace.SDFG("reduce_into_outer_exit")
    sdfg.add_array("a", (n, M), dace.float64)
    sdfg.add_array("out", (n,), dace.float64)
    sdfg.add_transient("sq", (4, M), dace.float64)

    state = sdfg.add_state()
    ome, omx = state.add_map("blocks", dict(b="0:2"))
    ime, imx = state.add_map("elems", dict(i="0:4", j="0:M"))
    square = state.add_tasklet("square", {"inp"}, {"o"}, "o = inp * inp")
    state.add_memlet_path(state.add_read("a"), ome, ime, square, dst_conn="inp", memlet=dace.Memlet("a[4*b + i, j]"))
    sq = state.add_access("sq")
    state.add_memlet_path(square, imx, sq, src_conn="o", memlet=dace.Memlet("sq[i, j]"))
    red = state.add_reduce("lambda x, y: x + y", axes=[1], identity=0)
    state.add_edge(sq, None, red, "_in", dace.Memlet("sq[0:4, 0:M]"))
    state.add_memlet_path(red, omx, state.add_write("out"), memlet=dace.Memlet("out[4*b:4*b + 4]"), src_conn="_out")
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    sdfg.validate()
    assert "sq" not in sdfg.arrays

    a = np.random.default_rng(20261018).random((n, m))
    out = np.zeros(n)
    sdfg(a=a.copy(), out=out, M=m)
    assert np.allclose(out, (a * a).sum(axis=1)), out


def blocked_row_sums(stride: int, flag: bool = False, tail: bool = False) -> dace.SDFG:
    """``out[stride*b : stride*b + 4] = (a[4b:4b+4] * a[4b:4b+4]).sum(1)`` for ``b`` in ``0:N``: gem's point blocks.
    With ``flag``, every block also stores ``1`` into ``out[stride*N]``, past the tiles; with ``tail``, a tasklet
    beside the block map does (gem's leftover points)."""
    sdfg = dace.SDFG(f"blocked_row_sums_{stride}_{flag}_{tail}")
    sdfg.add_array("a", (4 * N, M), dace.float64)
    sdfg.add_array("out", (stride * N + int(flag or tail),), dace.float64)
    sdfg.add_transient("sq", (4, M), dace.float64)
    state = sdfg.add_state()
    ome, omx = state.add_map("blocks", dict(b="0:N"))
    ime, imx = state.add_map("elems", dict(i="0:4", j="0:M"))
    square = state.add_tasklet("square", {"inp"}, {"o"}, "o = inp * inp")
    state.add_memlet_path(state.add_read("a"), ome, ime, square, dst_conn="inp", memlet=dace.Memlet("a[4*b + i, j]"))
    sq = state.add_access("sq")
    state.add_memlet_path(square, imx, sq, src_conn="o", memlet=dace.Memlet("sq[i, j]"))
    red = state.add_reduce("lambda x, y: x + y", axes=[1], identity=0)
    state.add_edge(sq, None, red, "_in", dace.Memlet("sq[0:4, 0:M]"))
    out = state.add_write("out")
    state.add_memlet_path(red, omx, out, memlet=dace.Memlet(f"out[{stride}*b:{stride}*b + 4]"), src_conn="_out")
    if flag:
        mark = state.add_tasklet("mark", {}, {"o"}, "o = 1.0")
        state.add_nedge(ome, mark, dace.Memlet())
        state.add_memlet_path(mark, omx, out, src_conn="o", memlet=dace.Memlet(f"out[{stride}*N]"))
    if tail:
        mark = state.add_tasklet("mark", {}, {"o"}, "o = 1.0")
        state.add_edge(mark, "o", state.add_write("out"), None, dace.Memlet(f"out[{stride}*N]"))
    sdfg.validate()
    return sdfg


def test_blocks_reducing_into_their_own_tiles_initialize_once_and_collapse():
    """Every block reduces into a tile of its own, so the identity is written over all tiles once, ahead of the block
    map, which is then left holding the fused map alone and collapses with it into one map over every point."""
    sdfg = blocked_row_sums(4)
    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    assert len(list(sdfg.states())) == 2, "the identity goes into a state of its own, ahead of the blocks"
    assert sdfg.apply_transformations_repeated(MapCollapse) == 1
    sdfg.validate()

    n, m = 3, 5
    a = np.random.default_rng(20261112).random((4 * n, m))
    out = np.full(4 * n, 7.0)
    sdfg(a=a.copy(), out=out, N=n, M=m)
    assert np.allclose(out, (a * a).sum(axis=1)), out


def test_a_write_beside_the_blocks_past_their_tiles_still_initializes_once():
    """A tasklet beside the block map stores into ``out`` past every tile: the identity over the tiles cannot
    overwrite it, so it is still written once ahead of the blocks and the block map collapses."""
    sdfg = blocked_row_sums(4, tail=True)
    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    assert len(list(sdfg.states())) == 2, "the identity goes into a state of its own, ahead of the blocks"
    assert sdfg.apply_transformations_repeated(MapCollapse) == 1
    sdfg.validate()

    n, m = 3, 5
    a = np.random.default_rng(20261118).random((4 * n, m))
    out = np.full(4 * n + 1, 7.0)
    sdfg(a=a.copy(), out=out, N=n, M=m)
    assert np.allclose(out[:-1], (a * a).sum(axis=1)) and out[-1] == 1.0, out


def test_blocks_leaving_gaps_between_their_tiles_keep_the_identity_per_block():
    """Blocks that write ``out[8b : 8b+4]`` leave the gaps between their tiles untouched: one identity write over the
    hull of the tiles would zero them, so each block keeps its own."""
    sdfg = blocked_row_sums(8)
    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    assert len(list(sdfg.states())) == 1, "the identity stays inside the block map"

    n, m = 3, 5
    a = np.random.default_rng(20261113).random((4 * n, m))
    out = np.full(8 * n, 7.0)
    sdfg(a=a.copy(), out=out, N=n, M=m)
    ref = np.full(8 * n, 7.0)
    for b in range(n):
        ref[8 * b : 8 * b + 4] = (a[4 * b : 4 * b + 4] ** 2).sum(axis=1)
    assert np.allclose(out, ref), out


def test_blocks_also_writing_the_output_elsewhere_keep_the_identity_per_block():
    """Every block also stores into ``out`` past its tile: the block map writes ``out`` other than through the
    reduction, so the identity is not hoisted ahead of it (a per-block write would overwrite such a store, a hoisted
    one would not)."""
    sdfg = blocked_row_sums(4, flag=True)
    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    assert len(list(sdfg.states())) == 1, "the identity stays inside the block map"

    n, m = 3, 5
    a = np.random.default_rng(20261114).random((4 * n, m))
    out = np.full(4 * n + 1, 7.0)
    sdfg(a=a.copy(), out=out, N=n, M=m)
    assert np.allclose(out[:-1], (a * a).sum(axis=1)) and out[-1] == 1.0, out


def test_a_reduction_into_an_offset_slice_keeps_the_offset():
    """``out[2:6] = (a * a).sum(1)``: the fused write indexes ``out`` at ``2 + i``, not at the intermediate's ``i``."""
    sdfg = dace.SDFG("reduce_into_offset_slice")
    sdfg.add_array("a", (4, M), dace.float64)
    sdfg.add_array("out", (8,), dace.float64)
    sdfg.add_transient("sq", (4, M), dace.float64)
    state = sdfg.add_state()
    sq = state.add_access("sq")
    state.add_mapped_tasklet(
        "square",
        dict(i="0:4", j="0:M"),
        dict(inp=dace.Memlet("a[i, j]")),
        "o = inp * inp",
        dict(o=dace.Memlet("sq[i, j]")),
        output_nodes={"sq": sq},
        external_edges=True,
    )
    red = state.add_reduce("lambda x, y: x + y", axes=[1], identity=0)
    state.add_edge(sq, None, red, "_in", dace.Memlet("sq[0:4, 0:M]"))
    state.add_edge(red, "_out", state.add_write("out"), None, dace.Memlet("out[2:6]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    a = np.random.default_rng(7).random((4, 5))
    out = np.zeros(8)
    sdfg(a=a.copy(), out=out, M=5)
    ref = np.zeros(8)
    ref[2:6] = (a * a).sum(axis=1)
    assert np.allclose(out, ref), out


def test_a_map_reading_the_reduction_output_is_not_fused():
    """Fused, the identity seed lands ahead of the map, which then reads it instead of the output's old value."""

    def run(fuse: bool) -> np.ndarray:
        sdfg = dace.SDFG(f"reduce_reads_output_{fuse}")
        sdfg.add_array("O", (1,), dace.float64)
        sdfg.add_array("A", (4,), dace.float64)
        sdfg.add_array("T", (4,), dace.float64, transient=True)
        state = sdfg.add_state()
        intermediate = state.add_access("T")
        state.add_mapped_tasklet(
            "scale",
            {"i": "0:4"},
            {"_a": dace.Memlet("A[i]"), "_o": dace.Memlet("O[0]")},
            "_b = _a * _o",
            {"_b": dace.Memlet("T[i]")},
            external_edges=True,
            output_nodes={"T": intermediate},
        )
        reduction = stdlib.Reduce("sum", "lambda a, b: a + b", axes=None, identity=0)
        state.add_node(reduction)
        state.add_edge(intermediate, None, reduction, "_in", dace.Memlet("T[0:4]"))
        state.add_edge(reduction, "_out", state.add_write("O"), None, dace.Memlet("O[0]"))
        if fuse:
            FuseMaps().apply_pass(sdfg, {})
        out = np.array([3.0])
        sdfg(A=np.ones(4), O=out)
        return out

    assert run(False)[0] == 12.0
    assert run(True)[0] == 12.0


def sequential_inner_wcr_nest() -> dace.SDFG:
    """A producer map feeding an expanded reduce whose inner map runs Sequential: public MapCollapse refuses the
    schedule mismatch, so only MapWCRFusion matches."""
    sdfg = dace.SDFG("sequential_inner_wcr")
    sdfg.add_array("A", (8, 8), dace.float64)
    sdfg.add_array("C", (8,), dace.float64)
    sdfg.add_transient("tmp", (8, 8), dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("prod", dict(i="0:8", j="0:8"))
    read = state.add_read("A")
    tmp = state.add_access("tmp")
    tasklet = state.add_tasklet("mul", {"a"}, {"o"}, "o = a * 2")
    state.add_memlet_path(read, entry, tasklet, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(tasklet, exit_node, tmp, src_conn="o", memlet=dace.Memlet("tmp[i, j]"))
    outer_entry, outer_exit = state.add_map("outer", dict(i="0:8"))
    inner_entry, inner_exit = state.add_map("inner", dict(j="0:8"))
    inner_entry.map.schedule = dace.dtypes.ScheduleType.Sequential
    accumulate = state.add_tasklet("acc", {"tin"}, {"o"}, "o = tin")
    state.add_memlet_path(tmp, outer_entry, inner_entry, accumulate, dst_conn="tin", memlet=dace.Memlet("tmp[i, j]"))
    state.add_memlet_path(
        accumulate,
        inner_exit,
        outer_exit,
        state.add_write("C"),
        src_conn="o",
        memlet=dace.Memlet("C[i]", wcr="lambda a, b: a + b"),
    )
    sdfg.validate()
    return sdfg


def test_mapwcrfusion_fuses_a_nest_public_collapse_refuses() -> None:
    """MapWCRFusion stays: it fuses the expanded reduce that public MapCollapse refuses and FuseMaps leaves behind."""
    sdfg = sequential_inner_wcr_nest()
    assert sdfg.apply_transformations_repeated(MapCollapse) == 0
    FuseMaps().apply_pass(sdfg, {})
    assert "tmp" in sdfg.arrays

    sdfg = sequential_inner_wcr_nest()
    assert sdfg.apply_transformations_repeated(MapWCRFusion) == 1
    sdfg.validate()
    assert "tmp" not in sdfg.arrays

    rng = np.random.default_rng(0)
    a = rng.random((8, 8))
    out = np.zeros(8)
    sdfg(A=a, C=out)
    np.testing.assert_allclose(out, (2 * a).sum(axis=1))


def test_positive_symbol_preserves_assumptions_on_map_and_fuses():
    """Positive symbols declared in Python must keep their assumptions on ``@dace.map`` bounds and fuse."""
    P = dace.symbol("P", positive=True)
    Q = dace.symbol("Q", positive=True)

    @dace.program
    def prog(A: dace.float64[P, Q]):
        tmp = dace.define_local([P, Q], dtype=A.dtype)

        @dace.map
        def scale(i: _[0:P], j: _[0:Q]):
            inp << A[i, j]
            out >> tmp[i, j]
            out = inp * 2.0

        return dace.reduce(lambda a, b: a + b, tmp, axis=1, identity=0)

    sdfg = prog.to_sdfg(simplify=True)
    me = next(n for st in sdfg.states() for n in st.nodes() if isinstance(n, dace.nodes.MapEntry))
    # A symbol is its name on this branch: the positive declaration lives in the SDFG's symbol repository
    predicates = sdfg.symbol_repo.params.predicates
    assert all(
        dace.symbolic.Predicate.POSITIVE in predicates.get(str(s), frozenset())
        for (_, hi, _) in me.map.range.ranges
        for s in hi.free_symbols
    )
    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1

    a = np.random.default_rng(1).random((6, 5))
    assert np.allclose(sdfg(A=a, P=6, Q=5), (2.0 * a).sum(axis=1))


def test_mapreduce_fusion_tolerates_differing_symbol_assumptions():
    """SDFG API: a ``positive=True`` array shape still fuses with a string-parsed ``0:P`` map range."""
    P = dace.symbol("P", positive=True)
    sdfg = dace.SDFG("mapreduce_mixed_assumptions")
    sdfg.add_array("a", (4, P), dace.float64)
    sdfg.add_array("out", (4,), dace.float64)
    sdfg.add_transient("sq", (4, P), dace.float64)
    state = sdfg.add_state()
    sq = state.add_access("sq")
    state.add_mapped_tasklet(
        "square",
        dict(i="0:4", j="0:P"),
        dict(inp=dace.Memlet("a[i, j]")),
        "o = inp * inp",
        dict(o=dace.Memlet("sq[i, j]")),
        output_nodes={"sq": sq},
        external_edges=True,
    )
    red = state.add_reduce("lambda x, y: x + y", axes=[1], identity=0)
    state.add_edge(sq, None, red, None, dace.Memlet.from_array("sq", sdfg.arrays["sq"]))
    state.add_edge(red, None, state.add_write("out"), None, dace.Memlet.from_array("out", sdfg.arrays["out"]))

    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    a = np.random.default_rng(2).random((4, 5))
    out = np.zeros(4)
    sdfg(a=a, out=out, P=5)
    assert np.allclose(out, (a * a).sum(axis=1))


if __name__ == "__main__":
    test_basic()
    test_mmm()
    test_extradims()
    test_permuted()
    test_histogram()
    test_mapreduce_onemap()
    test_mapreduce_twomaps()
    test_fuse_maps_removes_the_reduced_intermediate()
    test_a_second_body_tasklet_does_not_break_the_match()
    test_a_reduction_inside_an_outer_map_is_reinitialized_every_outer_iteration()
    test_a_full_reduction_into_an_element_of_a_matrix_keeps_the_element()
    test_a_partial_reduction_preserves_singleton_output_axes()
    test_a_reduction_folding_into_an_earlier_fill_stays_after_it()
    test_an_ordering_edge_to_the_reduced_intermediate_does_not_block_fusion()
    test_a_reduction_written_straight_into_the_outer_map_exit_fuses()
    test_a_write_beside_the_blocks_past_their_tiles_still_initializes_once()
    test_a_reduction_into_an_offset_slice_keeps_the_offset()
    test_a_map_reading_the_reduction_output_is_not_fused()
    test_mapwcrfusion_fuses_a_nest_public_collapse_refuses()
    test_positive_symbol_preserves_assumptions_on_map_and_fuses()
    test_mapreduce_fusion_tolerates_differing_symbol_assumptions()


def test_a_device_reduction_initializes_its_device_output_on_the_device():
    """A GPU map reducing into a GPU scalar: the identity write goes to device memory, so it runs on the device too.
    It ran on the host and wrote ``GPU_Global`` memory there (qe_vexx_k's ``min_expr``, spcl/tactics#124)."""
    sdfg = dace.SDFG("device_reduction_init")
    sdfg.add_array("a", (N,), dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", (1,), dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("tmp", (N,), dace.float64, storage=dace.StorageType.GPU_Global)

    state = sdfg.add_state()
    entry, exit_ = state.add_map("square", dict(i="0:N"), schedule=dace.ScheduleType.GPU_Device)
    square = state.add_tasklet("square", {"inp"}, {"o"}, "o = inp * inp")
    tmp = state.add_access("tmp")
    state.add_memlet_path(state.add_read("a"), entry, square, dst_conn="inp", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(square, exit_, tmp, src_conn="o", memlet=dace.Memlet("tmp[i]"))
    red = state.add_reduce("lambda x, y: min(x, y)", None, identity=dace.dtypes.max_value(dace.float64))
    red.schedule = dace.ScheduleType.GPU_Device
    state.add_edge(tmp, None, red, "_in", dace.Memlet("tmp[0:N]"))
    state.add_edge(red, "_out", state.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(MapReduceFusion) == 1
    sdfg.validate()
    inits = [
        (n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet) and n.label == "freduce_init"
    ]
    assert len(inits) == 1
    init, init_state = inits[0]
    assert init_state.entry_node(init).map.schedule in dace.dtypes.GPU_SCHEDULES
