# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Triton has no complex type: ``ComplexToRealPairs`` stores complex data as float pairs and rewrites the code on it,
so a complex program runs as Triton tile kernels over the caller's complex buffers and matches NumPy."""

import json

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes.gemm import Gemm
from dace.transformation.passes.canonicalize import canonicalize
from dace.transformation.passes.canonicalize.finalize import offload_to_gpu
from dace.transformation.passes.complex_to_real_pairs import ComplexToRealPairs
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_gpu import VectorizeGPU

N = dace.symbol("N")


def triton_program(program: dace.frontend.python.parser.DaceProgram) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    VectorizeGPU(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})
    return sdfg


def run_triton(sdfg: dace.SDFG, **arguments) -> None:
    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value="triton"),
    ):
        sdfg.compile()(**arguments)


def random_complex(shape: tuple[int, ...], dtype: type, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random(shape) + 0.5 + 1j * (rng.random(shape) - 0.5)).astype(dtype)


@dace.program
def elementwise(
    a: dace.complex128[N],
    b: dace.complex128[N],
    product: dace.complex128[N],
    mixed: dace.complex128[N],
    norm: dace.float64[N],
):
    for i in dace.map[0:N]:
        product[i] = a[i] * b[i]
        mixed[i] = np.conj(a[i]) + b[i] / a[i] - np.exp(b[i]) * (1 - 2j)
        norm[i] = np.abs(a[i]) + a[i].real - np.imag(b[i])


@dace.program
def complex_sum(a: dace.complex128[N], b: dace.complex128[N], total: dace.complex128[1]):
    for i in dace.map[0:N]:
        total[0] += a[i] * np.conj(b[i])


@dace.program
def complex_matmul(a: dace.complex64[N, N], b: dace.complex64[N, N], c: dace.complex64[N, N]):
    c[:] = a @ b


@dace.program
def complex_power(a: dace.complex128[N], b: dace.complex128[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] ** 3


@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
def test_complex_elementwise_ops_run_as_float_pair_tiles_and_match_numpy():
    import cupy

    n = 50
    a, b = random_complex((n,), np.complex128, 1), random_complex((n,), np.complex128, 2)
    product, mixed = cupy.zeros(n, np.complex128), cupy.zeros(n, np.complex128)
    norm = cupy.zeros(n)

    sdfg = triton_program(elementwise)
    assert sdfg.arrays["a"].dtype == dace.float64 and tuple(sdfg.arrays["a"].shape)[-1] == 2
    run_triton(sdfg, a=cupy.asarray(a), b=cupy.asarray(b), product=product, mixed=mixed, norm=norm, N=n)

    np.testing.assert_allclose(product.get(), a * b, rtol=1e-12)
    np.testing.assert_allclose(mixed.get(), np.conj(a) + b / a - np.exp(b) * (1 - 2j), rtol=1e-12)
    np.testing.assert_allclose(norm.get(), np.abs(a) + a.real - b.imag, rtol=1e-12)


@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
def test_a_complex_sum_reduction_accumulates_both_components():
    import cupy

    n = 70
    a, b = random_complex((n,), np.complex128, 3), random_complex((n,), np.complex128, 4)
    total = cupy.zeros(1, np.complex128)

    run_triton(triton_program(complex_sum), a=cupy.asarray(a), b=cupy.asarray(b), total=total, N=n)

    np.testing.assert_allclose(total.get(), [np.sum(a * np.conj(b))], rtol=1e-12)


@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
def test_a_complex_matmul_runs_as_four_real_products():
    import cupy

    n = 16
    a, b = random_complex((n, n), np.complex64, 5), random_complex((n, n), np.complex64, 6)
    c = cupy.zeros((n, n), np.complex64)

    sdfg = triton_program(complex_matmul)
    products = [
        type(node).__name__ for node, parent in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.LibraryNode)
    ]
    assert products == ["Gemm"] * 4
    run_triton(sdfg, a=cupy.asarray(a), b=cupy.asarray(b), c=c, N=n)

    np.testing.assert_allclose(c.get(), a @ b, rtol=1e-3, atol=1e-3)


def test_a_gemm_adds_the_c_it_reads_from_another_array():
    """The complex product chains a ``Gemm`` that reads ``C`` from a partial and writes the output: the Python
    backend's expansion must add the partial, not the output it overwrites."""
    sdfg = dace.SDFG("gemm_other_c")
    for name in "ABDC":
        sdfg.add_array(name, [4, 4], dace.float64)
    state = sdfg.add_state()
    node = Gemm("gemm", alpha=2.0, beta=0.5)
    state.add_node(node)
    for name, conn in (("A", "_a"), ("B", "_b"), ("D", "_c")):
        state.add_edge(state.add_read(name), None, node, conn, dace.Memlet.from_array(name, sdfg.arrays[name]))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet.from_array("C", sdfg.arrays["C"]))
    rng = np.random.default_rng(7)
    a, b, d, c = rng.random((4, 4)), rng.random((4, 4)), rng.random((4, 4)), np.zeros((4, 4))

    with dace.config.set_temporary("compiler", "backend", value="python"):
        sdfg.compile()(A=a, B=b, D=d, C=c)

    np.testing.assert_allclose(c, 2 * a @ b + 0.5 * d, rtol=1e-12)


def test_a_complex_power_is_refused_and_leaves_the_sdfg_unchanged():
    sdfg = complex_power.to_sdfg(simplify=True)
    before = json.dumps(sdfg.to_json(), sort_keys=True)

    with pytest.warns(UserWarning, match="ComplexToRealPairs: .* left complex: no float form for complex operator Pow"):
        assert ComplexToRealPairs().apply_pass(sdfg, {}) is None

    assert json.dumps(sdfg.to_json(), sort_keys=True) == before


if __name__ == "__main__":
    test_complex_elementwise_ops_run_as_float_pair_tiles_and_match_numpy()
    test_a_complex_sum_reduction_accumulates_both_components()
    test_a_complex_matmul_runs_as_four_real_products()
    test_a_gemm_adds_the_c_it_reads_from_another_array()
    test_a_complex_power_is_refused_and_leaves_the_sdfg_unchanged()
