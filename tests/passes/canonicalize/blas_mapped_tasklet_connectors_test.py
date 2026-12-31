# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""add_nested_mapped_tasklet keeps caller connector order; pure symv/symm match NumPy."""

import warnings

import numpy as np

import dace
from dace import nodes
from dace.libraries.blas import blas_helpers
from dace.libraries.blas.nodes import Symm, Symv

_rng = np.random.default_rng(1234)


def mapped_tasklet_state(input_names, output_names):
    """A state holding one nested mapped tasklet; returns (sdfg, state, inputs, outputs)."""
    sdfg = dace.SDFG("mapped_tasklet_order")
    sdfg.add_array("src", [4], dace.float64)
    sdfg.add_array("dst", [4], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    inputs = {name: dace.Memlet("src[__i]") for name in input_names}
    outputs = {name: dace.Memlet("dst[__i]") for name in output_names}
    code = "\n".join(f"{out} = {' + '.join(input_names)}" for out in output_names)
    blas_helpers.add_nested_mapped_tasklet(state, "prod", {"__i": "0:4"}, {"__j": "0:2"}, inputs, code, outputs)
    return sdfg, state, inputs, outputs


def test_mapped_tasklet_keeps_caller_connector_order():
    input_names = ["__zebra", "__alpha", "__mid"]
    output_names = ["__out2", "__out1"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg, state, inputs, outputs = mapped_tasklet_state(input_names, output_names)
    assert list(inputs) == input_names
    assert list(outputs) == output_names
    (tasklet,) = [n for n in state.nodes() if isinstance(n, nodes.Tasklet) and n.label == "prod"]
    assert list(tasklet.in_connectors) == input_names
    assert list(tasklet.out_connectors) == output_names
    assert len(set(tasklet.in_connectors)) == len(input_names)
    assert len(set(tasklet.out_connectors)) == len(output_names)
    sdfg.validate()


def symmetric_from(a, upper):
    """The symmetric matrix of which ``a`` holds the stored triangle."""
    triangle = np.triu(a) if upper else np.tril(a)
    return triangle + triangle.T - np.diag(np.diag(a))


def expand_pure(name, node):
    """An SDFG with ``node`` expanded through its pure loops, ready to run."""
    sdfg = dace.SDFG(f"{name}_pure")
    state = sdfg.add_state("s", is_start_block=True)
    node.implementation = "pure"
    state.add_node(node)
    return sdfg, state


def test_nested_symv_matches_numpy():
    n = 5
    a = np.asarray(_rng.standard_normal((n, n)), order="C")
    x, y, out = _rng.standard_normal(n), _rng.standard_normal(n), np.zeros(n)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg, state = expand_pure("symv", Symv("symv", uplo=True, alpha=2.0, beta=0.5))
        for connector, (array, value) in {
            "_A": ("A", a),
            "_x": ("x", x),
            "_yin": ("y", y),
        }.items():
            sdfg.add_array(array, list(value.shape), dace.float64)
            state.add_edge(
                state.add_read(array),
                None,
                state.nodes()[0],
                connector,
                dace.Memlet.from_array(array, sdfg.arrays[array]),
            )
        sdfg.add_array("out", [n], dace.float64)
        state.add_edge(
            state.nodes()[0], "_yout", state.add_write("out"), None, dace.Memlet.from_array("out", sdfg.arrays["out"])
        )
        sdfg.expand_library_nodes()
        sdfg.validate()
    products = [
        t
        for t, _ in sdfg.all_nodes_recursive()
        if isinstance(t, nodes.Tasklet) and t.label == "symv" and "__a" in t.in_connectors
    ]
    assert len(products) == 2
    for tasklet in products:
        assert list(tasklet.in_connectors) == ["__a", "__x"]
        assert list(tasklet.out_connectors) == ["__out"]
    sdfg(A=a.copy(), x=x.copy(), y=y.copy(), out=out)
    np.testing.assert_allclose(out, 2.0 * symmetric_from(a, True) @ x + 0.5 * y)


def test_nested_symm_matches_numpy():
    m, n = 4, 3
    a = np.asarray(_rng.standard_normal((m, m)), order="C")
    b = np.asarray(_rng.standard_normal((m, n)), order="C")
    c, out = np.asarray(_rng.standard_normal((m, n)), order="C"), np.zeros((m, n), order="C")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg, state = expand_pure("symm", Symm("symm", side=False, uplo=False, alpha=2.0, beta=0.5))
        for connector, (array, value) in {
            "_A": ("A", a),
            "_B": ("B", b),
            "_Cin": ("C", c),
        }.items():
            sdfg.add_array(array, list(value.shape), dace.float64)
            state.add_edge(
                state.add_read(array),
                None,
                state.nodes()[0],
                connector,
                dace.Memlet.from_array(array, sdfg.arrays[array]),
            )
        sdfg.add_array("out", [m, n], dace.float64)
        state.add_edge(
            state.nodes()[0], "_Cout", state.add_write("out"), None, dace.Memlet.from_array("out", sdfg.arrays["out"])
        )
        sdfg.expand_library_nodes()
        sdfg.validate()
    products = [
        t
        for t, _ in sdfg.all_nodes_recursive()
        if isinstance(t, nodes.Tasklet) and t.label == "symm" and "__a" in t.in_connectors
    ]
    assert len(products) == 2
    for tasklet in products:
        assert list(tasklet.in_connectors) == ["__a", "__b"]
        assert list(tasklet.out_connectors) == ["__out"]
    sdfg(A=a.copy(), B=b.copy(), C=c.copy(), out=out)
    np.testing.assert_allclose(out, 2.0 * symmetric_from(a, False) @ b + 0.5 * c)


if __name__ == "__main__":
    test_mapped_tasklet_keeps_caller_connector_order()
    test_nested_symv_matches_numpy()
    test_nested_symm_matches_numpy()
    print("OK")
