# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A library node that reads a slice of an array through its memlet needs no View in front of it.

Each case wires the node to Views of a plane (``X[1, :, :]``) or a strided column (``X[:, 1]``) of a larger array,
runs ``RemoveViews`` and checks that no View is left and that the program computes what the same program with the
Views kept computes.
"""

import copy

import numpy as np
import pytest

import dace
from dace import data
from dace import nodes as nd
from dace.libraries import blas
from dace.transformation.passes.remove_views import RemoveViews

N, M = 6, 5

#: ``(label, factory, connectors, outputs)``; a connector is ``(shape, backing)``: ``"mat"`` reads the plane ``X[1]`` of
#: a 3-D array, ``"window"`` the rows ``X[:, 1:1 + n]`` of a 3-D array, ``"block"`` the rows ``X[1:1 + n]`` of a matrix, ``"vec"`` the column ``X[:, 1]`` of a matrix
CASES = {
    "gemm": (
        lambda: blas.Gemm("op"),
        {"_a": ((M, N), "mat"), "_b": ((N, M), "mat"), "_c": ((M, M), "mat")},
        {"_c"},
    ),
    "gemm_unit_row": (
        lambda: blas.Gemm("op"),
        {"_a": ((1, N), "block"), "_b": ((N, M), "mat"), "_c": ((1, M), "block")},
        {"_c"},
    ),
    "batched_matmul": (
        lambda: blas.BatchedMatMul("op"),
        {"_a": ((2, M, N), "window"), "_b": ((2, N, M), "window"), "_c": ((2, M, M), "window")},
        {"_c"},
    ),
    "scal": (lambda: blas.Scal("op", a=2), {"_x": ((N,), "vec"), "_res": ((N,), "vec")}, {"_res"}),
    "axpy": (
        lambda: blas.Axpy("op", a=2, n=N),
        {"_x": ((N,), "vec"), "_y": ((N,), "vec"), "_res": ((N,), "vec")},
        {"_res"},
    ),
    "dot": (
        lambda: blas.Dot("op", n=N),
        {"_x": ((N,), "vec"), "_y": ((N,), "vec"), "_result": ((1,), "vec")},
        {"_result"},
    ),
    "gemv": (
        lambda: blas.Gemv("op"),
        {"_A": ((M, N), "mat"), "_x": ((N,), "vec"), "_y": ((M,), "vec")},
        {"_y"},
    ),
    "ger": (
        lambda: blas.Ger("op", n=N, m=M),
        {"_x": ((M,), "vec"), "_y": ((N,), "vec"), "_A": ((M, N), "mat"), "_res": ((M, N), "mat")},
        {"_res"},
    ),
    "symv": (
        lambda: blas.Symv("op", beta=1),
        {"_A": ((N, N), "mat"), "_x": ((N,), "vec"), "_yin": ((N,), "vec"), "_yout": ((N,), "vec")},
        {"_yout"},
    ),
    "symm": (
        lambda: blas.Symm("op", beta=1),
        {"_A": ((M, M), "mat"), "_B": ((M, N), "mat"), "_Cin": ((M, N), "mat"), "_Cout": ((M, N), "mat")},
        {"_Cout"},
    ),
    "syrk": (
        lambda: blas.Syrk("op", beta=1),
        {"_A": ((M, N), "mat"), "_Cin": ((M, M), "mat"), "_Cout": ((M, M), "mat")},
        {"_Cout"},
    ),
    "syr2k": (
        lambda: blas.Syr2k("op", beta=1),
        {"_A": ((M, N), "mat"), "_B": ((M, N), "mat"), "_Cin": ((M, M), "mat"), "_Cout": ((M, M), "mat")},
        {"_Cout"},
    ),
}


def build(case: str, implementation: str) -> dace.SDFG:
    factory, connectors, outputs = CASES[case]
    sdfg = dace.SDFG(f"operand_subsets_{case}_{implementation.replace(' ', '_').replace('(', '').replace(')', '')}")
    state = sdfg.add_state()
    node = factory()
    node.implementation = implementation
    state.add_node(node)
    for conn, (shape, kind) in connectors.items():
        if kind == "mat":
            backing, subset = (3, *shape), "1, " + ", ".join(f"0:{n}" for n in shape)
            strides = [int(np.prod(shape[i + 1 :])) for i in range(len(shape))]
        elif kind == "window":
            backing, subset = (shape[0], shape[1] + 2, shape[2]), f"0:{shape[0]}, 1:{1 + shape[1]}, 0:{shape[2]}"
            strides = [(shape[1] + 2) * shape[2], shape[2], 1]
        elif kind == "block":
            backing, subset, strides = (shape[0] + 2, shape[1]), f"1:{1 + shape[0]}, 0:{shape[1]}", [shape[1], 1]
        else:
            backing, subset, strides = (shape[0], 2), f"0:{shape[0]}, 1", [2]
        sdfg.add_array(f"X{conn}", backing, dace.float64)
        sdfg.add_view(f"V{conn}", list(shape), dace.float64, strides=strides)
        view = state.add_access(f"V{conn}")
        whole = dace.Memlet.from_array(f"V{conn}", sdfg.arrays[f"V{conn}"])
        if conn in outputs:
            state.add_edge(node, conn, view, None, whole)
            state.add_edge(view, "views", state.add_write(f"X{conn}"), None, dace.Memlet(f"X{conn}[{subset}]"))
        else:
            state.add_edge(state.add_read(f"X{conn}"), None, view, "views", dace.Memlet(f"X{conn}[{subset}]"))
            state.add_edge(view, None, node, conn, whole)
    sdfg.validate()
    return sdfg


def view_names(sdfg: dace.SDFG) -> list[str]:
    return [
        n.data
        for n, s in sdfg.all_nodes_recursive()
        if isinstance(n, nd.AccessNode) and isinstance(n.desc(s.sdfg), data.View)
    ]


def cases() -> list:
    return [
        pytest.param(case, implementation, id=f"{case}-{implementation}")
        for case, spec in CASES.items()
        for implementation in ("pure", "OpenBLAS")
        if implementation in spec[0]().implementations
    ]


@pytest.mark.parametrize("case,implementation", cases())
def test_a_node_reads_a_slice_in_place_of_its_view(case, implementation):
    kept = build(case, implementation)
    removed = copy.deepcopy(kept)
    removed.name += "_removed"
    RemoveViews().apply_pass(removed, {})
    assert not view_names(removed)
    assert view_names(kept)
    rng = np.random.default_rng(0)
    args = {name: rng.random(desc.shape) for name, desc in kept.arglist().items()}
    expected = {k: v.copy() for k, v in args.items()}
    got = {k: v.copy() for k, v in args.items()}
    kept(**expected)
    removed(**got)
    for name in args:
        assert np.allclose(got[name], expected[name]), name
