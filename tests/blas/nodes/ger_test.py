#!/usr/bin/env python3
# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import argparse

import numpy as np
import pytest
import scipy

import dace
from dace.codegen.common import get_gpu_backend
from dace.libraries import blas
from dace.libraries.standard.memory import aligned_ndarray
from dace.memlet import Memlet
from dace.transformation.interstate.sdfg_nesting import InlineSDFG


def pure_graph(implementation, dtype, veclen):

    m = dace.symbol("m")
    n = dace.symbol("n")
    vtype = dace.vector(dtype, veclen)

    sdfg = dace.SDFG("ger_test")

    state = sdfg.add_state("ger")

    sdfg.add_symbol("alpha", dtype)
    sdfg.add_symbol("m", dace.int64)
    sdfg.add_symbol("n", dace.int64)

    sdfg.add_array("x", shape=[m], dtype=dtype)
    sdfg.add_array("y", shape=[n / veclen], dtype=vtype)
    sdfg.add_array("A", shape=[m, n / veclen], dtype=vtype)
    sdfg.add_array("res", shape=[m, n / veclen], dtype=vtype)

    x = state.add_read("x")
    y = state.add_read("y")
    A = state.add_read("A")
    res = state.add_write("res")

    ger_node = blas.Ger(name="ger")
    ger_node.implementation = implementation

    state.add_memlet_path(x, ger_node, dst_conn="_x", memlet=Memlet("x[0:m]"))
    state.add_memlet_path(y, ger_node, dst_conn="_y", memlet=Memlet(f"y[0:n/{veclen}]"))
    state.add_memlet_path(A, ger_node, dst_conn="_A", memlet=Memlet(f"A[0:m, 0:n/{veclen}]"))
    state.add_memlet_path(ger_node, res, src_conn="_res", memlet=Memlet(f"res[0:m, 0:n/{veclen}]"))

    return ger_node, state, sdfg


def run_ger(
    target: str,
    n: int,
    m: int,
    tile_size_x: int,
    tile_size_y: int,
    alpha: float = 1,
    veclen: int = 1,
    eps: float = 1e-6,
):

    if target == "pure":
        ger_node, state, sdfg = pure_graph("pure", dace.float32, veclen)
        ger_node.expand(state)
        sdfg.apply_transformations_repeated([InlineSDFG])
    else:
        raise ValueError("Unsupported target")

    x = aligned_ndarray(np.random.rand(m).astype(np.float32), alignment=4 * veclen)
    y = aligned_ndarray(np.random.rand(n).astype(np.float32), alignment=4 * veclen)
    A = aligned_ndarray(np.random.rand(m, n).astype(np.float32), alignment=4 * veclen)
    res = aligned_ndarray(np.empty(A.shape, dtype=A.dtype), alignment=4 * veclen)
    ref = aligned_ndarray(np.empty(A.shape, dtype=A.dtype), alignment=4 * veclen)
    res[:] = A[:]
    ref[:] = A[:]

    with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
        sdfg(x=x, y=y, A=A, res=res, m=dace.int64(m), n=dace.int64(n), alpha=alpha)

    ref = scipy.linalg.blas.sger(alpha=alpha, x=x, y=y, a=ref)

    diff = np.linalg.norm(res - ref)
    if diff >= eps * n * m:
        raise RuntimeError(f"Validation failed: {diff}")
    else:
        print("Validation successful.")

    return sdfg


def test_validate_accepts_reparsed_symbol_instances():
    """The same-named dim reaching Ger.validate as two distinct sympy instances (a
    descriptor built at one dtype, a memlet built at another) must compare equal by
    name, not by sympy identity. An extent that cannot be proved equal warns (as Gemm does);
    one proved different is rejected."""
    M32 = dace.symbol("M", dace.int32)
    M64 = dace.symbol("M", dace.int64)
    N = dace.symbol("N", dace.int32)
    sdfg = dace.SDFG("ger_validate_symbol_identity")
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [M32, N], dace.float64)
    sdfg.add_array("x", [M64], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("res", [M32, N], dace.float64)
    state = sdfg.add_state()
    node = blas.Ger("ger")
    state.add_node(node)
    state.add_edge(state.add_read("A"), None, node, "_A", Memlet.from_array("A", sdfg.arrays["A"]))
    state.add_edge(state.add_read("x"), None, node, "_x", Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_edge(state.add_read("y"), None, node, "_y", Memlet.from_array("y", sdfg.arrays["y"]))
    state.add_edge(node, "_res", state.add_write("res"), None, Memlet.from_array("res", sdfg.arrays["res"]))
    node.validate(sdfg, state)  # must not raise

    x_edge = next(e for e in state.in_edges(node) if e.dst_conn == "_x")
    sdfg.arrays["x"].shape = (dace.symbol("P", dace.int32),)
    x_edge.data = Memlet.from_array("x", sdfg.arrays["x"])
    with pytest.warns(UserWarning, match="may not match"):
        node.validate(sdfg, state)

    sdfg.arrays["x"].shape = (M32 + 1,)
    x_edge.data = Memlet.from_array("x", sdfg.arrays["x"])
    with pytest.raises(ValueError):
        node.validate(sdfg, state)


def test_ger_pure():
    run_ger("pure", 256, 512, 16, 32)


@pytest.mark.gpu
@pytest.mark.parametrize("order", ["C", "F"])
def test_complex_ger_on_the_gpu_does_not_conjugate(order):
    """``Ger`` is ``A + alpha x y^T``: the complex vendor routine is ``?geru``, not the conjugating ``?gerc``, and a
    row-major ``A`` reaches the column-major library transposed."""
    cupy = pytest.importorskip("cupy")
    m, n = 5, 4
    rng = np.random.default_rng(0)
    a = np.asarray(rng.random((m, n)) + 1j * rng.random((m, n)), order=order)
    x, y = rng.random(m) + 1j * rng.random(m), rng.random(n) + 1j * rng.random(n)

    sdfg = dace.SDFG(f"complex_ger_gpu_{order}")
    gpu = dace.StorageType.GPU_Global
    strides = [s // a.itemsize for s in a.strides]
    sdfg.add_array("A", [m, n], dace.complex128, gpu, strides=strides)
    sdfg.add_array("res", [m, n], dace.complex128, gpu, strides=strides)
    sdfg.add_array("x", [m], dace.complex128, gpu)
    sdfg.add_array("y", [n], dace.complex128, gpu)
    state = sdfg.add_state()
    node = blas.Ger("ger", m=m, n=n, alpha=1.5)
    node.implementation = "hipBLAS" if get_gpu_backend() == "hip" else "cuBLAS"
    for connector, name in (("_A", "A"), ("_x", "x"), ("_y", "y")):
        state.add_edge(state.add_read(name), None, node, connector, Memlet.from_array(name, sdfg.arrays[name]))
    state.add_edge(node, "_res", state.add_write("res"), None, Memlet.from_array("res", sdfg.arrays["res"]))

    device = {name: cupy.asarray(v, order=order) for name, v in (("A", a), ("x", x), ("y", y))}
    device["res"] = cupy.zeros((m, n), complex, order=order)
    sdfg(**device)
    assert np.allclose(device["res"].get(), a + 1.5 * np.outer(x, y))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("N", type=int, nargs="?", default=256)
    parser.add_argument("M", type=int, nargs="?", default=512)
    parser.add_argument("tile_size_x", type=int, nargs="?", default=16)
    parser.add_argument("tile_size_y", type=int, nargs="?", default=32)
    parser.add_argument("alpha", type=np.float32, nargs="?", default=1.0)
    parser.add_argument("--target", dest="target", default="pure")
    parser.add_argument("--veclen", type=int, default=8)
    parser.add_argument("--eps", type=float, default=1e-6)
    args = parser.parse_args()

    run_ger(args.target, args.N, args.M, args.tile_size_x, args.tile_size_y, args.alpha, args.veclen, args.eps)
