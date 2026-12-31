# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The CPU TensorTranspose expansion: one call to DaCe's tiled kernel ``dace::ttranspose`` (``dace/ttranspose.h``),
checked against numpy per permutation class, element type, alpha/beta and layout."""

import numpy as np
import pytest

import dace
from dace.libraries.linalg import TensorTranspose
from dace.libraries.linalg.nodes.ttranspose import ExpandCPU


def transpose_sdfg(
    name: str, shape: tuple[int, ...], axes: tuple[int, ...], dtype: dace.typeclass, alpha: float, beta: float
) -> tuple[dace.SDFG, dace.SDFGState, TensorTranspose]:
    """``y = alpha * transpose(x, axes) + beta * y`` through the CPU expansion."""
    sdfg = dace.SDFG(name)
    out_shape = tuple(shape[a] for a in axes)
    sdfg.add_array("x", shape, dtype)
    sdfg.add_array("y", out_shape, dtype)
    state = sdfg.add_state()
    node = TensorTranspose("t", axes=list(axes), alpha=alpha, beta=beta)
    node.implementation = "CPU"
    state.add_node(node)
    full = lambda dims: ", ".join(f"0:{d}" for d in dims)
    state.add_edge(state.add_read("x"), None, node, "_inp_tensor", dace.Memlet(f"x[{full(shape)}]"))
    state.add_edge(node, "_out_tensor", state.add_write("y"), None, dace.Memlet(f"y[{full(out_shape)}]"))
    return sdfg, state, node


def random_array(rng: np.random.Generator, shape: tuple[int, ...], dtype: dace.typeclass) -> np.ndarray:
    values = rng.random(shape)
    if dtype in (dace.complex64, dace.complex128):
        values = values + 1j * rng.random(shape)
    return values.astype(dtype.type)


CASES = {
    "2d": ((96, 96), (1, 0)),
    "non_square": ((70, 45), (1, 0)),
    "odd": ((13, 7, 11), (2, 0, 1)),
    "3d_fixed_inner": ((9, 33, 17), (1, 0, 2)),
    "4d": ((6, 11, 5, 19), (3, 1, 0, 2)),
    "inner_kept_4d": ((4, 5, 6, 7), (2, 0, 1, 3)),
    "one_element": ((1, 1, 1), (2, 0, 1)),
}


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("dtype", [dace.float64, dace.float32, dace.complex64, dace.complex128, dace.int64])
def test_a_cpu_transpose_matches_numpy(case: str, dtype: dace.typeclass):
    shape, axes = CASES[case]
    sdfg, _, _ = transpose_sdfg(f"ttranspose_{case}_{dtype.to_string()}", shape, axes, dtype, 1.0, 0.0)
    rng = np.random.default_rng(1)
    x = random_array(rng, shape, dtype)
    y = random_array(rng, tuple(shape[a] for a in axes), dtype)
    sdfg(x=x, y=y)
    np.testing.assert_array_equal(y, np.transpose(x, axes))


@pytest.mark.parametrize("dtype", [dace.float64, dace.complex128])
def test_alpha_and_beta_scale_the_input_and_keep_the_output(dtype: dace.typeclass):
    shape, axes = (12, 30, 7), (2, 0, 1)
    check_scaled(shape, axes, dtype)


@pytest.mark.parametrize("dtype", [dace.float64, dace.complex128])
def test_alpha_and_beta_scale_a_one_element_tensor(dtype: dace.typeclass):
    check_scaled((1, 1, 1), (2, 0, 1), dtype)


def check_scaled(shape: tuple[int, ...], axes: tuple[int, ...], dtype: dace.typeclass) -> None:
    sdfg, _, _ = transpose_sdfg(f"ttranspose_scaled_{shape[0]}_{dtype.to_string()}", shape, axes, dtype, 2.0, 0.5)
    rng = np.random.default_rng(2)
    x = random_array(rng, shape, dtype)
    y = random_array(rng, tuple(shape[a] for a in axes), dtype)
    want = 2.0 * np.transpose(x, axes) + 0.5 * y
    sdfg(x=x, y=y)
    np.testing.assert_allclose(y, want, rtol=1e-14)


def test_a_transpose_past_the_threading_threshold_matches_numpy():
    """1024 x 600 complex elements: the call shares its tiles over the OpenMP team."""
    shape, axes = (1024, 600), (1, 0)
    sdfg, _, _ = transpose_sdfg("ttranspose_threaded", shape, axes, dace.complex128, 1.0, 0.0)
    rng = np.random.default_rng(3)
    x = random_array(rng, shape, dace.complex128)
    y = np.zeros((600, 1024), np.complex128)
    sdfg(x=x, y=y)
    np.testing.assert_array_equal(y, x.T)


def test_a_transpose_of_a_strided_window_writes_only_the_window():
    """``x[1:4, 0:8:2, 1:3]`` into ``y[0:2, 1:4, 0:4]``: an offset, a step and a padded output, as strides."""
    sdfg = dace.SDFG("ttranspose_window")
    sdfg.add_array("x", (4, 8, 3), dace.float64)
    sdfg.add_array("y", (3, 4, 8), dace.float64)
    state = sdfg.add_state()
    node = TensorTranspose("t", axes=[2, 0, 1])
    node.implementation = "CPU"
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_inp_tensor", dace.Memlet("x[1:4, 0:8:2, 1:3]"))
    state.add_edge(node, "_out_tensor", state.add_write("y"), None, dace.Memlet("y[0:2, 1:4, 0:4]"))
    rng = np.random.default_rng(4)
    x, y = rng.random((4, 8, 3)), rng.random((3, 4, 8))
    want = y.copy()
    want[0:2, 1:4, 0:4] = np.transpose(x[1:4, 0:8:2, 1:3], (2, 0, 1))
    sdfg(x=x, y=y)
    np.testing.assert_array_equal(y, want)


def test_a_symbolic_transpose_declares_the_parent_symbol_with_its_dtype():
    """Symbolic extents reuse the parent symbol: the nested SDFG declares ``N`` with its dtype."""
    N = dace.symbol("N", dtype=dace.int64)
    sdfg = dace.SDFG("ttranspose_symbolic_dtype")
    sdfg.add_symbol(N)
    sdfg.add_array("x", [N, N], dace.float64)
    sdfg.add_array("y", [N, N], dace.float64)
    state = sdfg.add_state()
    node = TensorTranspose("t", axes=[1, 0])
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_inp_tensor", dace.Memlet("x[0:N, 0:N]"))
    state.add_edge(node, "_out_tensor", state.add_write("y"), None, dace.Memlet("y[0:N, 0:N]"))
    sdfg.expand_library_nodes()
    nested = [n.sdfg for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]
    assert nested, "pure transpose must expand to a nested SDFG"
    assert nested[0].symbols["N"] == dace.int64
    rng = np.random.default_rng(7)
    x = rng.random((4, 4))
    y = np.zeros((4, 4))
    sdfg(x=x, y=y, N=4)
    np.testing.assert_array_equal(y, x.T)


def test_the_cpu_expansion_calls_dace_ttranspose():
    sdfg, state, node = transpose_sdfg("ttranspose_call", (4, 8, 3), (2, 0, 1), dace.float64, 1.0, 0.0)
    code = ExpandCPU.expansion(node, state, sdfg).code.as_string
    assert "dace::ttranspose<double>(" in code, code


def test_a_2d_transpose_node_takes_the_cpu_kernel():
    """The matrix ``Transpose`` node's CPU implementation is a ``TensorTranspose`` on the same kernel."""

    @dace.program
    def matrix(a: dace.float64[50, 30], b: dace.float64[30, 50]):
        b[:] = np.transpose(a)

    sdfg = matrix.to_sdfg(simplify=True)
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.LibraryNode):
            node.implementation = "CPU"
    sdfg.expand_library_nodes()
    code = [n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    assert any("dace::ttranspose<double>(" in c for c in code), code
    a = np.random.default_rng(5).random((50, 30))
    b = np.zeros((30, 50))
    sdfg(a=a, b=b)
    np.testing.assert_array_equal(b, a.T)


if __name__ == "__main__":
    test_a_symbolic_transpose_declares_the_parent_symbol_with_its_dtype()
    for kind in (dace.float64, dace.float32, dace.complex64, dace.complex128, dace.int64):
        for name in sorted(CASES):
            test_a_cpu_transpose_matches_numpy(name, kind)
    for kind in (dace.float64, dace.complex128):
        test_alpha_and_beta_scale_the_input_and_keep_the_output(kind)
        test_alpha_and_beta_scale_a_one_element_tensor(kind)
    test_a_transpose_past_the_threading_threshold_matches_numpy()
    test_a_transpose_of_a_strided_window_writes_only_the_window()
    test_the_cpu_expansion_calls_dace_ttranspose()
    test_a_2d_transpose_node_takes_the_cpu_kernel()
