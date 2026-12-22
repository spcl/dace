# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The HPTT expansion of TensorTranspose: a C unit calls the C entry point of its element type with that type's
signature, C++ code one plan per layout from DaCe's plan cache (``dace_hptt.h``)."""

import os

import numpy as np
import pytest

import dace
from dace import cpf_lowering
from dace.libraries.linalg import TensorTranspose
from dace.libraries.linalg.nodes.ttranspose import ExpandHPTT


@pytest.mark.parametrize(
    "dtype, call",
    [
        (dace.float64, "dTensorTranspose(perm, 2, 1, _inp_tensor"),
        (dace.complex128, "zTensorTranspose(perm, 2, 1, false, (const double _Complex*)(_inp_tensor)"),
    ],
)
def test_an_hptt_call_matches_the_signature_of_its_type(dtype, call):
    """HPTT's complex entry points take ``conjA`` right after ``alpha``; without it the input pointer lands on the
    ``conjA`` bool and the call does not compile."""
    sdfg, state, node = matrix_transpose_sdfg(f"hptt_call_{dtype.to_string()}", dtype)
    with cpf_lowering.dialect_scope(cpf_lowering.Dialect.STANDALONE_C):
        assert call in ExpandHPTT.expansion(node, state, sdfg).code.as_string


def matrix_transpose_sdfg(name: str, dtype) -> tuple[dace.SDFG, dace.SDFGState, TensorTranspose]:
    sdfg = dace.SDFG(name)
    sdfg.add_array("x", (4, 8), dtype)
    sdfg.add_array("y", (8, 4), dtype)
    state = sdfg.add_state(is_start_block=True)
    node = TensorTranspose("_TensorTranspose", axes=[1, 0])
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_inp_tensor", dace.Memlet("x[0:4, 0:8]"))
    state.add_edge(node, "_out_tensor", state.add_write("y"), None, dace.Memlet("y[0:8, 0:4]"))
    return sdfg, state, node


def test_a_cpp_hptt_call_takes_its_plan_from_the_cache():
    # Reproducer: every call planned anew through ?TensorTranspose (chebyshev_filter_subspace 1.21x, max_filter
    # 1.11x at L on ault25)
    sdfg, state, node = matrix_transpose_sdfg("hptt_cached", dace.float64)
    code = ExpandHPTT.expansion(node, state, sdfg).code.as_string
    assert "dace::linalg::HpttTranspose<double>(perm, 2, double(1), _inp_tensor" in code, code
    assert "TensorTranspose(perm" not in code


def two_transposes(name: str) -> dace.SDFG:
    """``y1 = x1^T`` then ``y2 = x2^T``: two calls of one layout, so the second reuses the first's plan."""
    sdfg = dace.SDFG(name)
    for i in (1, 2):
        sdfg.add_array(f"x{i}", (5, 7), dace.float64)
        sdfg.add_array(f"y{i}", (7, 5), dace.float64)
    previous = None
    for i in (1, 2):
        state = sdfg.add_state(f"transpose{i}", is_start_block=previous is None)
        if previous is not None:
            sdfg.add_edge(previous, state, dace.InterstateEdge())
        node = TensorTranspose(f"transpose{i}", axes=[1, 0])
        node.implementation = "HPTT"
        state.add_node(node)
        state.add_edge(state.add_read(f"x{i}"), None, node, "_inp_tensor", dace.Memlet(f"x{i}[0:5, 0:7]"))
        state.add_edge(node, "_out_tensor", state.add_write(f"y{i}"), None, dace.Memlet(f"y{i}[0:7, 0:5]"))
        previous = state
    return sdfg


@pytest.mark.skipif("HPTT_ROOT" not in os.environ, reason="HPTT is not installed")
def test_a_cached_plan_transposes_the_operands_of_each_call():
    """A cached plan holds the addresses it was made with: each call points it at its own operands, the second
    transpose and every later run included."""
    compiled = two_transposes("hptt_plan_reuse").compile()
    rng = np.random.default_rng(6)
    for _ in range(3):
        x1, x2 = rng.random((5, 7)), rng.random((5, 7))
        y1, y2 = np.zeros((7, 5)), np.zeros((7, 5))
        compiled(x1=x1, x2=x2, y1=y1, y2=y2)
        np.testing.assert_array_equal(y1, x1.T)
        np.testing.assert_array_equal(y2, x2.T)


def test_hptt_inside_an_sdfg_that_names_its_output_out_tensor_validates():
    """TensorDot's TTGT expansion puts a TensorTranspose into an SDFG holding a container ``_out_tensor``; the HPTT
    expansion renames its pointer connectors so they cannot shadow that container (cp2k_grid_integrate)."""
    sdfg = dace.SDFG("hptt_out_tensor_name")
    sdfg.add_array("_inp_tensor", (4, 8), dace.float64)
    sdfg.add_array("_out_tensor", (8, 4), dace.float64)
    state = sdfg.add_state(is_start_block=True)
    node = TensorTranspose("_TensorTranspose", axes=[1, 0])
    node.implementation = "HPTT"
    state.add_node(node)
    state.add_edge(state.add_read("_inp_tensor"), None, node, "_inp_tensor", dace.Memlet("_inp_tensor[0:4, 0:8]"))
    state.add_edge(node, "_out_tensor", state.add_write("_out_tensor"), None, dace.Memlet("_out_tensor[0:8, 0:4]"))
    sdfg.expand_library_nodes()
    sdfg.validate()


@dace.program
def ttgt_conv_tap(x: dace.float64[2, 3, 6, 5], w: dace.float64[4, 3]):
    return np.tensordot(x[:, :, 1:5, 1:4], w, axes=([1], [1]))


def test_hptt_transposes_a_ttgt_window_through_its_outer_sizes():
    """TTGT transposes a convolution window held in a container of the window's shape with the input's strides
    (NestForge #87). HPTT reads it through per-mode outer sizes, the strides' quotients, instead of packed."""
    sdfg = ttgt_conv_tap.to_sdfg(simplify=True)
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, dace.libraries.linalg.TensorDot):
            node.implementation = "TTGT"
    sdfg.expand_library_nodes(recursive=False)
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, TensorTranspose):
            node.implementation = "HPTT"
    sdfg.expand_library_nodes()
    code = [n.code.as_string for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    assert any("outer_inp[4]={2,3,6,5}" in c.replace(" ", "") for c in code), code


def test_hptt_refuses_a_subset_without_a_unit_innermost_stride():
    """A step on the innermost axis leaves no outer size HPTT can take: the expansion raises."""
    sdfg, state, node = transpose_sdfg("hptt_inner_step", dace.float64)
    (edge,) = state.in_edges(node)
    edge.data = dace.Memlet("x[0:2, 0:4, 0:3:2]")
    (edge,) = state.out_edges(node)
    edge.data = dace.Memlet("y[0:2, 0:2, 0:4]")
    with pytest.raises(NotImplementedError, match="HPTT takes no stride array"):
        ExpandHPTT.expansion(node, state, sdfg)


@pytest.mark.skipif("HPTT_ROOT" not in os.environ, reason="HPTT is not installed")
def test_an_hptt_transpose_of_a_strided_offset_window_matches_numpy():
    """``x[1:4, 0:8:2, 1:3]`` into ``y[0:2, 1:4, 0:4]``: offsets, a step and a padded output, all in the outer sizes."""
    sdfg, state, node = transpose_sdfg("hptt_window", dace.float64)
    (edge,) = state.in_edges(node)
    edge.data = dace.Memlet("x[1:4, 0:8:2, 1:3]")
    (edge,) = state.out_edges(node)
    edge.data = dace.Memlet("y[0:2, 1:4, 0:4]")
    rng = np.random.default_rng(4)
    x = rng.standard_normal((4, 8, 3))
    y = np.zeros((3, 4, 8))
    ref = y.copy()
    ref[0:2, 1:4, 0:4] = np.transpose(x[1:4, 0:8:2, 1:3], (2, 0, 1))
    sdfg(x=x, y=y)
    assert np.allclose(y, ref)


def transpose_sdfg(name: str, dtype) -> tuple[dace.SDFG, dace.SDFGState, TensorTranspose]:
    sdfg = dace.SDFG(name)
    sdfg.add_array("x", (4, 8, 3), dtype)
    sdfg.add_array("y", (3, 4, 8), dtype)
    state = sdfg.add_state(is_start_block=True)
    node = TensorTranspose("_TensorTranspose", axes=[2, 0, 1])
    node.implementation = "HPTT"
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_inp_tensor", dace.Memlet("x[0:4, 0:8, 0:3]"))
    state.add_edge(node, "_out_tensor", state.add_write("y"), None, dace.Memlet("y[0:3, 0:4, 0:8]"))
    return sdfg, state, node


@pytest.mark.skipif("HPTT_ROOT" not in os.environ, reason="HPTT is not installed")
def test_a_complex_hptt_transpose_compiles_and_matches_numpy():
    """``dace::complex128`` is not HPTT's ``double _Complex``: the call casts its pointers (vexx_k did not compile)."""
    sdfg, _, _ = transpose_sdfg("hptt_complex", dace.complex128)
    rng = np.random.default_rng(1)
    x = rng.random((4, 8, 3)) + 1j * rng.random((4, 8, 3))
    y = np.zeros((3, 4, 8), dtype=np.complex128)
    sdfg(x=x, y=y)
    np.testing.assert_allclose(y, np.transpose(x, (2, 0, 1)))


def test_a_top_level_hptt_call_uses_the_openmp_team():
    """The machine's core count (192 on mi300) is not the team: the call asks OpenMP."""
    sdfg, state, node = transpose_sdfg("hptt_threads", dace.float64)
    assert "omp_get_max_threads()" in ExpandHPTT.expansion(node, state, sdfg).code.as_string


def test_the_sequential_transpose_is_one_in_thread_loop():
    """The lowering a node inside a parallel region takes: DaCe's tiled kernel, which stays on its thread there, no
    map and no library call."""
    sdfg, state, node = transpose_sdfg("transpose_sequential", dace.float64)
    node.implementation = "sequential"
    sdfg.expand_library_nodes()
    assert not [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    code = [n.code.as_string for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    assert any("dace::ttranspose<double>(" in c for c in code), code
    x = np.random.default_rng(2).random((4, 8, 3))
    y = np.zeros((3, 4, 8))
    sdfg(x=x, y=y)
    np.testing.assert_allclose(y, np.transpose(x, (2, 0, 1)))


@pytest.mark.parametrize(
    "shape, axes",
    [((70, 45), (1, 0)), ((5, 40, 33), (2, 0, 1)), ((5, 40, 33), (0, 2, 1)), ((3, 4, 37, 35), (3, 1, 0, 2))],
)
@pytest.mark.parametrize("dtype, beta", [(dace.float64, 0), (dace.float32, 0.5), (dace.complex128, 0)])
def test_the_sequential_transpose_matches_numpy(shape, axes, dtype, beta):
    """Tiles cross the extents unevenly (70 x 45 over 32 x 32), the contiguous axes coincide or not, beta reads."""
    out_shape = tuple(shape[a] for a in axes)
    sdfg = dace.SDFG(f"seq_transpose_{len(shape)}_{''.join(map(str, axes))}_{dtype.to_string()}_{int(beta * 2)}")
    sdfg.add_array("x", shape, dtype)
    sdfg.add_array("y", out_shape, dtype)
    state = sdfg.add_state()
    node = TensorTranspose("transpose", axes=list(axes), beta=beta)
    node.implementation = "sequential"
    state.add_node(node)
    full = lambda dims: ", ".join(f"0:{d}" for d in dims)
    state.add_edge(state.add_read("x"), None, node, "_inp_tensor", dace.Memlet(f"x[{full(shape)}]"))
    state.add_edge(node, "_out_tensor", state.add_write("y"), None, dace.Memlet(f"y[{full(out_shape)}]"))
    rng = np.random.default_rng(3)
    npdt = dtype.type
    x = rng.random(shape).astype(npdt)
    y = rng.random(out_shape).astype(npdt)
    expected = np.transpose(x, axes) + beta * y
    sdfg(x=x, y=y)
    np.testing.assert_allclose(y, expected, rtol=1e-6 if dtype == dace.float32 else 1e-14)


def test_the_sequential_transpose_writes_a_slice_of_a_larger_output():
    """The output strides are the container's: a transpose into columns 2:7 of a wider array."""
    sdfg = dace.SDFG("seq_transpose_slice")
    sdfg.add_array("x", [5, 40], dace.float64)
    sdfg.add_array("y", [40, 9], dace.float64)
    state = sdfg.add_state()
    node = TensorTranspose("transpose", axes=[1, 0])
    node.implementation = "sequential"
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_inp_tensor", dace.Memlet("x[0:5, 0:40]"))
    state.add_edge(node, "_out_tensor", state.add_write("y"), None, dace.Memlet("y[0:40, 2:7]"))
    x = np.random.default_rng(4).random((5, 40))
    y = np.zeros((40, 9))
    sdfg(x=x, y=y)
    expected = np.zeros((40, 9))
    expected[:, 2:7] = x.T
    np.testing.assert_array_equal(y, expected)


def test_a_transpose_between_two_host_storages_validates():
    """A forced register beside a heap temporary (TTGT inside a parallel map) is host to host; host to device is not."""
    sdfg = dace.SDFG("host_storages_transpose")
    sdfg.add_array("x", [3, 4], dace.float64)
    sdfg.add_transient("r", [3, 4], dace.float64, storage=dace.StorageType.Register)
    sdfg.add_array("y", [4, 3], dace.float64)
    state = sdfg.add_state()
    copy_in = state.add_access("r")
    state.add_nedge(state.add_read("x"), copy_in, dace.Memlet("x[0:3, 0:4]"))
    node = TensorTranspose("transpose", axes=[1, 0])
    node.implementation = "sequential"
    state.add_node(node)
    state.add_edge(copy_in, None, node, "_inp_tensor", dace.Memlet("r[0:3, 0:4]"))
    state.add_edge(node, "_out_tensor", state.add_write("y"), None, dace.Memlet("y[0:4, 0:3]"))
    sdfg.validate()
    x = np.random.default_rng(5).random((3, 4))
    y = np.zeros((4, 3))
    sdfg(x=x, y=y)
    np.testing.assert_array_equal(y, x.T)
    sdfg.arrays["y"].storage = dace.StorageType.GPU_Global
    with pytest.raises(dace.sdfg.InvalidSDFGNodeError):
        sdfg.validate()


if __name__ == "__main__":
    test_an_hptt_call_matches_the_signature_of_its_type(dace.float64, "dTensorTranspose(perm, 2, 1, _inp_tensor")
    test_an_hptt_call_matches_the_signature_of_its_type(
        dace.complex128, "zTensorTranspose(perm, 2, 1, false, (const double _Complex*)(_inp_tensor)"
    )
    test_a_cpp_hptt_call_takes_its_plan_from_the_cache()
    if "HPTT_ROOT" in os.environ:
        test_a_complex_hptt_transpose_compiles_and_matches_numpy()
        test_a_cached_plan_transposes_the_operands_of_each_call()
    test_a_top_level_hptt_call_uses_the_openmp_team()
    test_the_sequential_transpose_is_one_in_thread_loop()
    test_the_sequential_transpose_writes_a_slice_of_a_larger_output()
    test_a_transpose_between_two_host_storages_validates()
    test_hptt_inside_an_sdfg_that_names_its_output_out_tensor_validates()
    test_hptt_transposes_a_ttgt_window_through_its_outer_sizes()
    test_hptt_refuses_a_subset_without_a_unit_innermost_stride()
    if "HPTT_ROOT" in os.environ:
        test_an_hptt_transpose_of_a_strided_offset_window_matches_numpy()
    for shape, axes in (
        ((70, 45), (1, 0)),
        ((5, 40, 33), (2, 0, 1)),
        ((5, 40, 33), (0, 2, 1)),
        ((3, 4, 37, 35), (3, 1, 0, 2)),
    ):
        for dtype, beta in ((dace.float64, 0), (dace.float32, 0.5), (dace.complex128, 0)):
            test_the_sequential_transpose_matches_numpy(shape, axes, dtype, beta)
