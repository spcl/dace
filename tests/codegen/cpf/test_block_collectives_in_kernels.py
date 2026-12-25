# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A library node at thread-block level inside a kernel renders as its block collective: one thread block runs the
node, its lanes striding the operand, with CUB's block primitives and ``__syncthreads``, standalone in both device
dialects. Finalize picks the block lowering and gives the kernel one iteration per block; CPF used to swap in the
per-thread ``pure`` loop, which then ran the whole node on every lane of the block.
"""

import ctypes
import pathlib
import tempfile
from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace import data as dt
from dace.codegen.cpf import Rendering, render
from dace.frontend.python.parser import DaceProgram
from dace.libraries.blas import Gemm
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.libraries.standard.nodes.scan import Scan, ScanOp
from dace.transformation.passes.gpu_specialization.gpu_specialization_pipeline import GPUSpecializationOptions
from tests.codegen.cpf.conftest import assert_standalone_units, entry_argtypes, render_gpu, require_gpu_backend
from tests.codegen.cpf.test_emission_cuda import nvcc_library

M, N = dace.symbol("M"), dace.symbol("N")
ROWS, LENGTH = 5, 1000  # a row longer than the 256-lane block and not a multiple of it: the carry crosses chunks

HostArrays = dict[str, np.ndarray]


@dace.program
def row_sum(a: dace.float64[M, N], out: dace.float64[M]):
    for i in dace.map[0:M]:
        out[i] = np.sum(a[i, :])


@dace.program
def row_cumsum(a: dace.float64[M, N], b: dace.float64[M, N]):
    for i in dace.map[0:M]:
        b[i, :] = np.cumsum(a[i, :])


@dace.program
def masked_rows(flag: dace.int64[M], a: dace.float64[M, N], b: dace.float64[M, N]):
    for i in dace.map[0:M]:
        if flag[i] > 0:
            b[i, :] = 0.0
        else:
            b[i, :] = a[i, :]


def masked_rows_in_numpy(host: HostArrays) -> HostArrays:
    return {"b": np.where(host["flag"][:, None] > 0, 0.0, host["a"])}


#: Each family, the CUB primitive its block lowering calls, its lane-strided loops, and NumPy's result.
FAMILIES: dict[str, tuple[DaceProgram, str | None, int, Callable[[HostArrays], HostArrays]]] = {
    "reduce": (row_sum, "gpucub::BlockReduce", 1, lambda host: {"out": host["a"].sum(axis=1)}),
    "scan": (row_cumsum, "gpucub::BlockScan", 1, lambda host: {"b": np.cumsum(host["a"], axis=1)}),
}


def row_fill_sdfg(name: str) -> dace.SDFG:
    """One ``Fill`` per row of ``b`` inside a ``GPU_Device`` map, set to its block lowering, as finalize leaves it. The
    canonical form expands a fill to a map (``ExpandFillCopy``), so no program reaches this shape any more."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("b", [M, N], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = FillLibraryNode("fill", value=0)
    node.implementation = "CUDA (block)"
    entry, exit_node = state.add_map("rows", {"i": "0:M"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    state.add_nedge(entry, node, dace.Memlet())
    state.add_memlet_path(
        node,
        exit_node,
        state.add_write("b"),
        src_conn=FillLibraryNode.OUTPUT_CONNECTOR_NAME,
        memlet=dace.Memlet("b[i, 0:N]"),
    )
    return sdfg


def row_scan_sdfg(name: str, op: ScanOp, exclusive: bool = False, affine: bool = False) -> dace.SDFG:
    """One ``Scan`` per row of ``a`` inside a ``GPU_Device`` map, set to its block lowering, as finalize leaves it."""
    sdfg = dace.SDFG(name)
    for array in ("a", "b") + (("c",) if affine else ()):
        sdfg.add_array(array, [M, N], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Scan("scan", op=op, exclusive=exclusive)
    node.implementation = "CUDA (block)"
    entry, exit_node = state.add_map("rows", {"i": "0:M"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    state.add_memlet_path(state.add_read("a"), entry, node, dst_conn="_scan_in", memlet=dace.Memlet("a[i, 0:N]"))
    if affine:
        state.add_memlet_path(state.add_read("c"), entry, node, dst_conn="_scan_coef", memlet=dace.Memlet("c[i, 0:N]"))
    state.add_memlet_path(node, exit_node, state.add_write("b"), src_conn="_scan_out", memlet=dace.Memlet("b[i, 0:N]"))
    return sdfg


def affine_in_numpy(host: HostArrays) -> HostArrays:
    """``b[j] = c[j] * b[j - 1] + a[j]`` from ``b[-1] = 0``."""
    b = np.zeros_like(host["a"])
    for j in range(host["a"].shape[1]):
        b[:, j] = host["a"][:, j] + (host["c"][:, j] * b[:, j - 1] if j > 0 else 0.0)
    return {"b": b}


#: Scan shapes the frontend does not produce inside a kernel, and NumPy's result for each.
SCANS: dict[str, tuple[Callable[[str], dace.SDFG], Callable[[HostArrays], HostArrays]]] = {
    "max": (
        lambda name: row_scan_sdfg(name, ScanOp.MAX),
        lambda host: {"b": np.maximum.accumulate(host["a"], axis=1)},
    ),
    "exclusive_sum": (
        lambda name: row_scan_sdfg(name, ScanOp.SUM, exclusive=True),
        lambda host: {"b": np.cumsum(host["a"], axis=1) - host["a"]},
    ),
    "affine": (lambda name: row_scan_sdfg(name, ScanOp.AFFINE, affine=True), affine_in_numpy),
}


#: Small literal GEMM shapes, ``(M, N, K)``: one element of C per lane, and strips of 8 rows per lane.
GEMM_SHAPES = {"one_element_per_lane": (16, 16, 16), "strips": (48, 40, 8)}


def batched_gemm_sdfg(name: str, shape: tuple[int, int, int]) -> dace.SDFG:
    """``map i (GPU_Device) { c[i] = a[i] @ b }`` of a literal small shape, the GEMM on its block lowering."""
    m, n, k = shape
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [M, m, k], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("b", [k, n], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    sdfg.add_array("c", [M, m, n], dace.float64, storage=dace.dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Gemm("gemm")
    node.implementation = "CUDA (block strided)"
    entry, exit_node = state.add_map("batch", {"i": "0:M"}, schedule=dace.dtypes.ScheduleType.GPU_Device)
    state.add_memlet_path(state.add_read("a"), entry, node, dst_conn="_a", memlet=dace.Memlet(f"a[i, 0:{m}, 0:{k}]"))
    state.add_memlet_path(state.add_read("b"), entry, node, dst_conn="_b", memlet=dace.Memlet(f"b[0:{k}, 0:{n}]"))
    state.add_memlet_path(
        node, exit_node, state.add_write("c"), src_conn="_c", memlet=dace.Memlet(f"c[i, 0:{m}, 0:{n}]")
    )
    return sdfg


def assert_block_collective(rendering: Rendering, primitive: str | None, label: str, loops: int = 1) -> None:
    """The device unit runs the node on a 256-lane block, the lanes striding the row in ``loops`` loops, and fences
    after it."""
    assert_standalone_units(rendering, label)
    device = rendering.device_code
    assert "__launch_bounds__(256)" in device, f"{label}: the kernel is one 256-lane block per row"
    assert device.count("+= 256") == loops, f"{label}: the lanes stride the row\n{device}"
    assert "__syncthreads()" in device, f"{label}: the collective fences before the lanes read its result"
    if primitive is not None:
        assert primitive in device, f"{label}: the block collective is {primitive}\n{device}"


# Reproducer: CPF re-pointed a kernel's block-level Reduce/Scan/Fill at per-thread ``pure``.
@pytest.mark.parametrize("language", ["cuda", "hip"])
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_block_level_node_renders_as_its_block_collective(family: str, language: str):
    program, primitive, loops, _ = FAMILIES[family]
    rendering = render_gpu(program, f"cpf_block_{family}_{language}", language=language)
    assert_block_collective(rendering, primitive, f"{family}/{language}", loops)


# Reproducer: CPF re-pointed a kernel's block-level Fill at per-thread ``pure``.
@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_a_block_level_fill_renders_as_its_lane_loop(language: str):
    rendering = render(row_fill_sdfg(f"cpf_block_fill_{language}"), language=language)
    assert_block_collective(rendering, None, f"fill/{language}")


# The arms of a row's if/else (a fill and a copy) are one selecting [M, N] map: a 2-D grid, no lane loop per arm.
@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_a_masked_row_fill_or_copy_is_one_two_dimensional_selecting_kernel(language: str):
    device = render_gpu(
        masked_rows,
        f"cpf_masked_rows_{language}",
        language=language,
        gpu=GPUSpecializationOptions(auto_specialize=False),
    ).device_code
    assert device.count("__global__") == 1, device
    assert "? 0.0 :" in device and "+= 256" not in device, device


# The auto-specialized form of the same kernel: two lanes per thread select between the arms as one tile select.
@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_an_auto_specialized_masked_row_kernel_selects_two_lanes_per_thread(language: str):
    device = render_gpu(masked_rows, f"cpf_masked_rows_vec_{language}", language=language).device_code
    assert device.count("__global__") == 1, device
    assert "select_b_t[2]" in device and "(2 * threadIdx.x)" in device and "+= 256" not in device, device


# Reproducer: the block scan called ``dace::cuda_scan::detail::block_scan``, a runtime symbol no standalone unit has.
@pytest.mark.parametrize("language", ["cuda", "hip"])
@pytest.mark.parametrize("shape", sorted(SCANS))
def test_a_block_scan_renders_without_the_runtime(shape: str, language: str):
    build, _ = SCANS[shape]
    rendering = render(build(f"cpf_block_scan_{shape}_{language}"), language=language)
    assert_block_collective(rendering, "gpucub::BlockScan", f"{shape}/{language}")


# Reproducer: CPF re-pointed a kernel's block GEMM at per-thread ``pure``, one thread running the whole product.
@pytest.mark.parametrize("language", ["cuda", "hip"])
@pytest.mark.parametrize("shape", sorted(GEMM_SHAPES))
def test_a_small_gemm_in_a_kernel_renders_as_shape_specialized_block_code(shape: str, language: str):
    rendering = render(batched_gemm_sdfg(f"cpf_block_gemm_{shape}_{language}", GEMM_SHAPES[shape]), language=language)
    assert_standalone_units(rendering, f"gemm {shape}/{language}")
    device = rendering.device_code
    assert "__launch_bounds__(256)" in device and "__gstrip[" in device and "#pragma unroll" in device, device
    assert "__shared__" not in device, f"gemm {shape}/{language}: a small product reads its operands directly"


def run_on_device(rendering: Rendering, tmp_path: pathlib.Path, name: str, host: HostArrays) -> HostArrays:
    """Build ``rendering`` with nvcc, call its entry on device copies of ``host``, and return every array after."""
    import cupy  # Deferred: the optional GPU dependency, needed only where a GPU runs this test.

    sdfg = rendering.sdfg
    entry = ctypes.CDLL(str(nvcc_library(rendering, tmp_path, name)))[name]
    entry.argtypes = entry_argtypes(sdfg)
    device = {arg: cupy.asarray(values) for arg, values in host.items()}
    sizes = {"M": ROWS, "N": LENGTH}
    entry(*[ctypes.c_void_p(device[arg].data.ptr) if arg in device else sizes[arg] for arg in sdfg.arglist()])
    return {arg: cupy.asnumpy(values) for arg, values in device.items()}


def host_arrays(sdfg: dace.SDFG) -> HostArrays:
    generator = np.random.default_rng(11)
    host = {}
    for arg, desc in sdfg.arglist().items():
        if isinstance(desc, dt.Array):
            shape = (ROWS,) if len(desc.shape) == 1 else (ROWS, LENGTH)
            host[arg] = generator.integers(0, 2, shape) if desc.dtype == dace.int64 else generator.random(shape)
    return host


@pytest.mark.gpu
@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_block_collective_computes_what_numpy_computes(tmp_path: pathlib.Path, family: str):
    require_gpu_backend("cuda")
    program, _, _, reference = FAMILIES[family]
    name = f"cpf_block_run_{family}"
    rendering = render_gpu(program, name, language="cuda")
    host = host_arrays(rendering.sdfg)
    result = run_on_device(rendering, tmp_path, name, host)
    for arg, expected in reference(host).items():
        np.testing.assert_allclose(result[arg], expected, rtol=1e-12, atol=1e-12, err_msg=f"{family}: {arg}")


@pytest.mark.gpu
def test_the_masked_row_kernel_computes_what_numpy_computes(tmp_path: pathlib.Path):
    require_gpu_backend("cuda")
    name = "cpf_masked_rows_run"
    rendering = render_gpu(masked_rows, name, language="cuda")
    host = host_arrays(rendering.sdfg)
    result = run_on_device(rendering, tmp_path, name, host)
    np.testing.assert_allclose(result["b"], masked_rows_in_numpy(host)["b"], rtol=0, atol=0)


@pytest.mark.gpu
def test_a_block_fill_computes_what_numpy_computes(tmp_path: pathlib.Path):
    require_gpu_backend("cuda")
    name = "cpf_block_fill_run"
    rendering = render(row_fill_sdfg(name), language="cuda")
    host = {"b": np.random.default_rng(13).random((ROWS, LENGTH))}
    result = run_on_device(rendering, tmp_path, name, host)
    np.testing.assert_array_equal(result["b"], np.zeros((ROWS, LENGTH)))


@pytest.mark.gpu
@pytest.mark.parametrize("shape", sorted(SCANS))
def test_a_block_scan_computes_what_numpy_computes(tmp_path: pathlib.Path, shape: str):
    require_gpu_backend("cuda")
    build, reference = SCANS[shape]
    name = f"cpf_block_scan_run_{shape}"
    rendering = render(build(name), language="cuda")
    host = host_arrays(rendering.sdfg)
    if shape == "affine":
        host["c"] = 0.5 + 0.5 * host["c"]  # contracting, so the recurrence stays well conditioned over 1000 steps
    result = run_on_device(rendering, tmp_path, name, host)
    for arg, expected in reference(host).items():
        np.testing.assert_allclose(result[arg], expected, rtol=1e-12, atol=1e-12, err_msg=f"{shape}: {arg}")


@pytest.mark.gpu
@pytest.mark.parametrize("shape", sorted(GEMM_SHAPES))
def test_a_small_block_gemm_computes_what_numpy_computes(tmp_path: pathlib.Path, shape: str):
    require_gpu_backend("cuda")
    name = f"cpf_block_gemm_run_{shape}"
    rendering = render(batched_gemm_sdfg(name, GEMM_SHAPES[shape]), language="cuda")
    m, n, k = GEMM_SHAPES[shape]
    generator = np.random.default_rng(13)
    host = {"a": generator.random((ROWS, m, k)), "b": generator.random((k, n)), "c": np.zeros((ROWS, m, n))}
    result = run_on_device(rendering, tmp_path, name, host)
    np.testing.assert_allclose(result["c"], host["a"] @ host["b"], rtol=1e-12, atol=1e-12, err_msg=shape)


if __name__ == "__main__":
    for language in ("cuda", "hip"):
        for family in sorted(FAMILIES):
            test_a_block_level_node_renders_as_its_block_collective(family, language)
        test_a_block_level_fill_renders_as_its_lane_loop(language)
        test_a_masked_row_fill_or_copy_is_one_two_dimensional_selecting_kernel(language)
        test_an_auto_specialized_masked_row_kernel_selects_two_lanes_per_thread(language)
        for shape in sorted(SCANS):
            test_a_block_scan_renders_without_the_runtime(shape, language)
        for shape in sorted(GEMM_SHAPES):
            test_a_small_gemm_in_a_kernel_renders_as_shape_specialized_block_code(shape, language)
    for family in sorted(FAMILIES):
        test_a_block_collective_computes_what_numpy_computes(pathlib.Path(tempfile.mkdtemp()), family)
    test_the_masked_row_kernel_computes_what_numpy_computes(pathlib.Path(tempfile.mkdtemp()))
    test_a_block_fill_computes_what_numpy_computes(pathlib.Path(tempfile.mkdtemp()))
    for shape in sorted(SCANS):
        test_a_block_scan_computes_what_numpy_computes(pathlib.Path(tempfile.mkdtemp()), shape)
    for shape in sorted(GEMM_SHAPES):
        test_a_small_block_gemm_computes_what_numpy_computes(pathlib.Path(tempfile.mkdtemp()), shape)
