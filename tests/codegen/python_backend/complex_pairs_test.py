# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Triton has no complex type: ``ComplexToRealPairs`` stores complex data as float pairs and rewrites the code on it,
so a complex program runs as Triton tile kernels over the caller's complex buffers and matches NumPy."""

import json

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.fft.nodes.fft import FFT
from dace.libraries.tileops.nodes.tile_op import TileOp
from dace.transformation.passes.canonicalize.finalize import offload_to_gpu
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.complex_to_real_pairs import ComplexToRealPairs
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeGPUMultiDim

N = dace.symbol("N")
R = dace.symbol("R")


def triton_program(program: dace.frontend.python.parser.DaceProgram) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})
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
def square_plus_i(a: dace.complex64[N], b: dace.complex64[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] * a[i] + 1j


@dace.program
def folded_row_sums(a: dace.complex128[R, N], out: dace.complex128[R]):
    for r in dace.map[0:R]:
        acc = 0j
        for i in range(N):
            acc += a[r, i] * a[r, i]
        out[r % 2] += acc * (1 + 1j)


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


@dace.program
def complex_library_calls(a: dace.complex128[N, N], out: dace.complex128[N, N], total: dace.complex128[1]):
    scaled = np.transpose(a) * (1 + 2j)
    out[:] = np.fft.fft2(scaled)
    total[0] = np.sum(scaled)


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
def test_a_complex_tile_is_loaded_and_stored_whole_as_a_pair_tile():
    """A complex element stays one ``[..., 0:2]`` connector: the tile kernel loads ``a`` as ``[T, 2]`` tiles, never
    one part at a time, splits them into their parts and joins the parts it stores as one ``[T, 2]`` tile."""
    import cupy

    n = 70
    a, b = random_complex((n,), np.complex64, 8), cupy.zeros(n, np.complex64)

    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value="triton"),
    ):
        compiled = triton_program(square_plus_i).compile()
        compiled(a=cupy.asarray(a), b=b, N=n)
    source = compiled.path.read_text()
    kernel = source[source.index("\ndef kernel_") :]

    # Every load and store moves the two parts as the last axis of the tile
    moves = [line for line in kernel.splitlines() if "tl.load(a + " in line or "tl.store(b + " in line]
    assert moves and all("tl.arange(0, 2)[None, :]" in line for line in moves)
    assert "tl.split(" in kernel and "tl.join(" in kernel
    np.testing.assert_allclose(b.get(), a * a + 1j, rtol=1e-5)


# Reproducer: the unlowerable-subscript entry gate refused the pair part ``part = pair[0]``, so nothing was tiled
@pytest.mark.parametrize("dialect", ["cutile", "tilelang"])
def test_a_tile_dsl_without_split_and_join_refuses_a_pair_tile(dialect: str):
    sdfg = triton_program(square_plus_i)

    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value=dialect),
        pytest.raises(dace.codegen.exceptions.CodegenError, match="moves a pair tile, which this tile DSL cannot"),
    ):
        sdfg.compile()


@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
def test_a_complex_element_a_kernel_adds_outside_its_tiles_is_added_part_by_part():
    """Outside a tile, a kernel stores or adds a complex element's two parts one by one, as the join tasklet that
    assembles it writes them."""
    import cupy

    a, out = random_complex((3, 37), np.complex128, 11), cupy.ones(3, np.complex128)

    run_triton(triton_program(folded_row_sums), a=cupy.asarray(a), out=out, R=3, N=37)

    rows = (a * a).sum(1) * (1 + 1j)
    np.testing.assert_allclose(out.get(), [1 + rows[0] + rows[2], 1 + rows[1], 1], rtol=1e-12)


def element_buffer_program() -> dace.SDFG:
    """``element[0] = a[i] * 2; b[i] = element[0] + 1j``: a complex buffer of one element in the map."""
    sdfg = dace.SDFG("complex_element_buffer")
    for name in "ab":
        sdfg.add_array(name, [N], dace.complex128, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("element", [1], dace.complex128, transient=True, storage=dace.StorageType.Register)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    element = state.add_access("element")
    double = state.add_tasklet("double", {"x"}, {"y"}, "y = x * 2")
    shift = state.add_tasklet("shift", {"x"}, {"y"}, "y = x + 1j")
    state.add_memlet_path(state.add_read("a"), entry, double, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_edge(double, "y", element, None, dace.Memlet("element[0]"))
    state.add_edge(element, None, shift, "x", dace.Memlet("element[0]"))
    state.add_memlet_path(shift, exit_node, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[i]"))
    return sdfg


@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
def test_a_complex_buffer_of_one_element_splits_into_a_value_per_part():
    """A one-element complex buffer is read and written per part, as a complex scalar is: it splits into two real
    values, which the tile pipeline widens as any per-lane temporary."""
    import cupy

    n = 70
    a, b = random_complex((n,), np.complex128, 10), cupy.zeros(n, np.complex128)

    sdfg = element_buffer_program()
    VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})
    assert not any("element" in nested.arrays for nested in sdfg.all_sdfgs_recursive())
    run_triton(sdfg, a=cupy.asarray(a), b=b, N=n)

    np.testing.assert_allclose(b.get(), a * 2 + 1j, rtol=1e-12)


# Reproducer: the sum of 70 products came out as one tile's partial (3.08 for 77.49): the map the gate left scalar added into
# ``total`` by a racing load-add-store of each part, which the nest pass had lowered from the conflict resolution
def test_a_pair_accumulator_in_a_scalar_map_adds_each_part_atomically():
    sdfg = triton_program(complex_sum)

    with (
        dace.config.set_temporary("compiler", "backend", value="python"),
        dace.config.set_temporary("compiler", "python", "tile_dialect", value="triton"),
    ):
        source = "\n".join(code.clean_code for code in sdfg.generate_code())

    assert "tl.atomic_add(total" in source and "tl.store(total" not in source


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


# Reproducer (fft_3d, eigh_generalized): a library node on complex data left the SDFG complex, and Triton failed with
# "KeyError: 'complex128'" on the first kernel that took a complex pointer
@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
@pytest.mark.parametrize("tiled", [False, True])
def test_library_calls_on_complex_data_run_as_array_calls_over_the_pairs(tiled: bool):
    import cupy

    n = 8
    a = random_complex((n, n), np.complex128, 3)
    out, total = cupy.zeros((n, n), np.complex128), cupy.zeros(1, np.complex128)

    sdfg = complex_library_calls.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)
    if tiled:
        VectorizeGPUMultiDim(VectorizeConfig(widths=(4,), tile_programs=True)).apply_pass(sdfg, {})
    assert not any(desc.dtype.is_complex() for desc in sdfg.arrays.values())
    run_triton(sdfg, a=cupy.asarray(a), out=out, total=total, N=n)

    scaled = a.T * (1 + 2j)
    np.testing.assert_allclose(out.get(), np.fft.fft2(scaled), rtol=1e-10)
    np.testing.assert_allclose(total.get(), [scaled.sum()], rtol=1e-10)


# Reproducer (qe_vloc_psi_k_acc): the pass refused "ArrayView 'psic_0'", a reshape view of a complex array feeding an
# FFT, and left the SDFG complex
def test_a_reshape_view_of_a_complex_array_pairs_with_it_and_feeds_an_fft():
    sdfg = dace.SDFG("complex_view_fft")
    sdfg.add_array("x", [24], dace.complex128)
    sdfg.add_array("y", [4, 6], dace.complex128)
    sdfg.add_view("v", [4, 6], dace.complex128)
    state = sdfg.add_state()
    view = state.add_access("v")
    node = FFT("fft")
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, view, "views", dace.Memlet("x[0:24]", other_subset="0:4, 0:6"))
    state.add_edge(view, None, node, "_inp", dace.Memlet("v[0:4, 0:6]"))
    state.add_edge(node, "_out", state.add_write("y"), None, dace.Memlet("y[0:4, 0:6]"))
    x = random_complex((24,), np.complex128, 5)
    y = np.zeros((4, 6), np.complex128)

    assert ComplexToRealPairs().apply_pass(sdfg, {}) is not None
    sdfg.validate()
    assert tuple(sdfg.arrays["v"].shape) == (4, 6, 2)
    with dace.config.set_temporary("compiler", "backend", value="python"):
        sdfg.compile()(x=x, y=y)

    np.testing.assert_allclose(y, np.fft.fftn(x.reshape(4, 6)), rtol=1e-12)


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


# Reproducer (qe_newdxx_g): a nested complex scalar bound to a one-element complex array paired to (2,) against the
# outer (1, 2): "the internal data descriptor ... is not equivalent to the data descriptor connected to it"
def test_a_nested_complex_scalar_bound_to_a_one_element_array_pairs_to_the_same_shape():
    inner = dace.SDFG("inner")
    inner.add_scalar("s", dace.complex128)
    inner.add_array("x", [1], dace.complex128)
    state = inner.add_state()
    tasklet = state.add_tasklet("double", {"a": None}, {"b": None}, "b = a + a")
    state.add_edge(state.add_read("x"), None, tasklet, "a", dace.Memlet("x[0]"))
    state.add_edge(tasklet, "b", state.add_write("s"), None, dace.Memlet("s[0]"))

    outer = dace.SDFG("outer")
    outer.add_array("x", [1], dace.complex128)
    outer.add_array("y", [1], dace.complex128)
    ostate = outer.add_state()
    node = ostate.add_nested_sdfg(inner, {"x": None}, {"s": None})
    ostate.add_edge(ostate.add_read("x"), None, node, "x", dace.Memlet("x[0]"))
    ostate.add_edge(node, "s", ostate.add_write("y"), None, dace.Memlet("y[0]"))
    outer.validate()

    ComplexToRealPairs().apply_pass(outer, {})

    outer.validate()
    assert inner.arrays["s"].shape == outer.arrays["y"].shape == (1, 2)


@dace.program
def complex_linear_algebra(
    a: dace.complex128[N, N], b: dace.complex128[N], inverse: dace.complex128[N, N], x: dace.complex128[N]
):
    inverse[:] = np.linalg.inv(a)
    x[:] = np.linalg.solve(a, b)


# Reproducer (qe_cegterg): Inv, Solve and Einsum on complex data left the SDFG complex
@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
def test_linear_algebra_on_complex_data_runs_as_array_calls_over_the_pairs():
    import cupy

    n = 6
    a = random_complex((n, n), np.complex128, 7) + n * np.eye(n)
    b = random_complex((n,), np.complex128, 8)
    inverse, x = cupy.zeros((n, n), np.complex128), cupy.zeros(n, np.complex128)
    sdfg = complex_linear_algebra.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)

    assert not any(desc.dtype.is_complex() for desc in sdfg.arrays.values())
    run_triton(sdfg, a=cupy.asarray(a), b=cupy.asarray(b), inverse=inverse, x=x, N=n)

    np.testing.assert_allclose(inverse.get(), np.linalg.inv(a), rtol=1e-10)
    np.testing.assert_allclose(x.get(), np.linalg.solve(a, b), rtol=1e-10)


@dace.program
def complex_times_real(a: dace.complex128[N, N], b: dace.float64[N, N], c: dace.complex128[N, N]):
    c[:] = a @ b


# Reproducer (qe_cegterg): "'_MatMult_' mixes complex and real operands" left the SDFG complex
@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
def test_a_complex_by_real_matmul_runs_as_one_real_product_per_part():
    import cupy

    n = 12
    a, b = random_complex((n, n), np.complex128, 9), np.random.default_rng(10).random((n, n))
    c = cupy.zeros((n, n), np.complex128)

    sdfg = triton_program(complex_times_real)
    products = [
        type(node).__name__ for node, parent in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.LibraryNode)
    ]
    assert products == ["Gemm"] * 2
    run_triton(sdfg, a=cupy.asarray(a), b=cupy.asarray(b), c=c, N=n)

    np.testing.assert_allclose(c.get(), a @ b, rtol=1e-10)


@dace.program
def batched_complex_product(a: dace.complex128[N, N, N], b: dace.complex128[N, N], c: dace.complex128[N, N, N]):
    c[:] = a @ b


# Reproducer (qe_vexx_k): "'einsum_gemm' is no product of two matrices" left the SDFG complex
@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
def test_a_batched_complex_matmul_runs_as_an_array_call_over_the_pairs():
    import cupy

    n = 3
    a, b = random_complex((n, n, n), np.complex128, 11), random_complex((n, n), np.complex128, 12)
    c = cupy.zeros((n, n, n), np.complex128)

    sdfg = triton_program(batched_complex_product)
    assert not [n for n, p in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.LibraryNode)]
    run_triton(sdfg, a=cupy.asarray(a), b=cupy.asarray(b), c=c, N=n)

    np.testing.assert_allclose(c.get(), a @ b, rtol=1e-10)


@dace.program
def complex_axes_permuted(a: dace.complex128[N, N, N], c: dace.complex128[N, N, N]):
    c[:] = np.transpose(a, (2, 0, 1))


# Reproducer (qe_vexx_k): "the library node TensorTranspose 'einsum_transpose' on complex data" left it complex
@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
def test_a_complex_tensor_transpose_runs_as_an_array_call_over_the_pairs():
    import cupy

    n = 3
    a = random_complex((n, n, n), np.complex128, 13)
    c = cupy.zeros((n, n, n), np.complex128)

    sdfg = triton_program(complex_axes_permuted)
    assert all(desc.dtype is dace.float64 for desc in sdfg.arrays.values())
    run_triton(sdfg, a=cupy.asarray(a), c=c, N=n)

    np.testing.assert_allclose(c.get(), np.transpose(a, (2, 0, 1)), rtol=1e-12)


def complex_scatter() -> dace.SDFG:
    """``out[idx[i]] = 2 * v[i]`` by a tasklet that writes the window ``out[0:N]``, as qe_vexx_k's frontend builds it."""
    sdfg = dace.SDFG("complex_scatter")
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("v", [N], dace.complex128)
    sdfg.add_array("out", [N], dace.complex128)
    state = sdfg.add_state(is_start_block=True)
    state.add_mapped_tasklet(
        "scatter",
        {"i": "0:N"},
        {"k": dace.Memlet("idx[i]"), "x": dace.Memlet("v[i]")},
        "o[k] = 2.0 * x",
        {"o": dace.Memlet("out[0:N]", dynamic=True)},
        external_edges=True,
    )
    return sdfg


# Reproducer (qe_vexx_k): "the complex output window '__out' of 'assign_166_24'" left the SDFG complex
@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
def test_a_complex_scatter_writes_both_components_of_its_element():
    import cupy

    n = 16
    idx = np.random.default_rng(14).permutation(n)
    v = random_complex((n,), np.complex128, 15)
    out = cupy.zeros(n, np.complex128)

    sdfg = complex_scatter()
    offload_to_gpu(sdfg, tile_programs=True)
    assert not any(desc.dtype.is_complex() for desc in sdfg.arrays.values())
    run_triton(sdfg, idx=cupy.asarray(idx), v=cupy.asarray(v), out=out, N=n)

    expected = np.zeros(n, np.complex128)
    expected[idx] = v * 2.0
    np.testing.assert_allclose(out.get(), expected, rtol=1e-12)


def guarded_by_a_complex_magnitude() -> dace.SDFG:
    """``out = 2 * a`` if ``abs(a[0]) > 1``, else ``a``: the condition reads a complex element."""
    sdfg = dace.SDFG("guarded_by_a_complex_magnitude")
    sdfg.add_array("a", [N], dace.complex128)
    sdfg.add_array("out", [N], dace.complex128)
    start = sdfg.add_state(is_start_block=True)
    doubled, kept = sdfg.add_state("doubled"), sdfg.add_state("kept")
    sdfg.add_edge(start, doubled, dace.InterstateEdge("abs(a[0]) > 1.0"))
    sdfg.add_edge(start, kept, dace.InterstateEdge("not (abs(a[0]) > 1.0)"))
    for state, code in ((doubled, "o = 2.0 * i"), (kept, "o = i")):
        state.add_mapped_tasklet(
            "copy", {"j": "0:N"}, {"i": dace.Memlet("a[j]")}, code, {"o": dace.Memlet("out[j]")}, external_edges=True
        )
    return sdfg


# Reproducer (qe_cegterg): "interstate code 'abs(__inl9_ys[...])' reads ['__inl9_ys']" left the SDFG complex
@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_interstate_code_reads_a_complex_element_by_its_components(scale: float):
    import cupy

    sdfg = guarded_by_a_complex_magnitude()
    a = random_complex((5,), np.complex128, 11) * scale
    out = cupy.zeros(5, np.complex128)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg, tile_programs=True)

    assert not any(desc.dtype.is_complex() for desc in sdfg.arrays.values())
    run_triton(sdfg, a=cupy.asarray(a), out=out, N=5)

    np.testing.assert_allclose(out.get(), 2.0 * a if abs(a[0]) > 1.0 else a, rtol=1e-12)


def one_element_conjugate() -> dace.SDFG:
    """``t[0] = conj(a[j]); out[j] = t[0] + a[j]`` in a map, ``t`` a one-element complex array."""
    sdfg = dace.SDFG("one_element_conjugate")
    sdfg.add_array("a", [N], dace.complex128)
    sdfg.add_array("out", [N], dace.complex128)
    sdfg.add_transient("t", [1], dace.complex128)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("conjugate", {"j": "0:N"})
    conjugate = state.add_tasklet("conjugate", {"x"}, {"c"}, "c = np.conj(x)")
    add = state.add_tasklet("add", {"c", "y"}, {"o"}, "o = c + y")
    a, t, out = state.add_read("a"), state.add_access("t"), state.add_write("out")
    state.add_memlet_path(a, entry, conjugate, dst_conn="x", memlet=dace.Memlet("a[j]"))
    state.add_memlet_path(a, entry, add, dst_conn="y", memlet=dace.Memlet("a[j]"))
    state.add_edge(conjugate, "c", t, None, dace.Memlet("t[0]"))
    state.add_edge(t, None, add, "c", dace.Memlet("t[0]"))
    state.add_memlet_path(add, exit_node, out, src_conn="o", memlet=dace.Memlet("out[j]"))
    return sdfg


# Reproducer (qe_cegterg): a one-element complex array became a pair a kernel read and wrote whole, by index
# (``pair[0] = re``), which Triton refuses ("conj___inl9_a_slice is not defined"); it splits as a scalar does
def test_a_one_element_complex_array_splits_into_two_scalars():
    sdfg = one_element_conjugate()

    assert ComplexToRealPairs().apply_pass(sdfg, {}) is not None
    sdfg.validate()

    assert "t" not in sdfg.arrays
    assert all(desc.total_size == 1 for name, desc in sdfg.arrays.items() if name.startswith("t_"))


@dace.program
def complex_diagonal(a: dace.complex128[N], vc: dace.complex128[N, N]):
    for i in dace.map[0:N]:
        vc[i, i] = a[i] * 2.0


# Reproducer (qe_cegterg): the scatter of the diagonal ``vc[i, i, 0:2]`` took the pair dim as a lane dim
# ("TileScatter: dim_strides [0] has a 0 on a non-scatter tile dim")
# Reproducer: the scatter of the diagonal pair was refused after tiling began ("a scatter of the float pairs of 'vc'");
# the gate leaves its map scalar
def test_a_complex_diagonal_scatter_leaves_its_map_untiled():
    with pytest.warns(UserWarning, match="scatter of the float pairs"):
        sdfg = triton_program(complex_diagonal)

    assert not any(isinstance(node, TileOp) for node, _ in sdfg.all_nodes_recursive())


@pytest.mark.gpu
@pytest.mark.tile
@pytest.mark.triton
def test_a_complex_diagonal_write_keeps_its_map_scalar():
    import cupy

    n = 11
    a = random_complex((n,), np.complex128, 13)
    vc = cupy.zeros((n, n), np.complex128)

    run_triton(triton_program(complex_diagonal), a=cupy.asarray(a), vc=vc, N=n)

    np.testing.assert_allclose(vc.get(), np.diag(a * 2.0), rtol=1e-12)


if __name__ == "__main__":
    test_complex_elementwise_ops_run_as_float_pair_tiles_and_match_numpy()
    test_a_complex_tile_is_loaded_and_stored_whole_as_a_pair_tile()
    test_a_complex_buffer_of_one_element_splits_into_a_value_per_part()
    test_a_complex_element_a_kernel_adds_outside_its_tiles_is_added_part_by_part()
    test_a_tile_dsl_without_split_and_join_refuses_a_pair_tile("cutile")
    test_a_tile_dsl_without_split_and_join_refuses_a_pair_tile("tilelang")
    test_a_pair_accumulator_in_a_scalar_map_adds_each_part_atomically()
    test_a_complex_sum_reduction_accumulates_both_components()
    test_a_complex_matmul_runs_as_four_real_products()
    test_library_calls_on_complex_data_run_as_array_calls_over_the_pairs(False)
    test_library_calls_on_complex_data_run_as_array_calls_over_the_pairs(True)
    test_a_reshape_view_of_a_complex_array_pairs_with_it_and_feeds_an_fft()
    test_a_gemm_adds_the_c_it_reads_from_another_array()
    test_a_complex_power_is_refused_and_leaves_the_sdfg_unchanged()
    test_a_nested_complex_scalar_bound_to_a_one_element_array_pairs_to_the_same_shape()
    test_linear_algebra_on_complex_data_runs_as_array_calls_over_the_pairs()
    test_a_complex_by_real_matmul_runs_as_one_real_product_per_part()
    test_a_batched_complex_matmul_runs_as_an_array_call_over_the_pairs()
    test_a_complex_tensor_transpose_runs_as_an_array_call_over_the_pairs()
    test_a_complex_scatter_writes_both_components_of_its_element()
    test_interstate_code_reads_a_complex_element_by_its_components(0.5)
    test_interstate_code_reads_a_complex_element_by_its_components(2.0)
    test_a_one_element_complex_array_splits_into_two_scalars()
    test_a_complex_diagonal_scatter_leaves_its_map_untiled()
    test_a_complex_diagonal_write_keeps_its_map_scalar()
