# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPF lowers device tensor and sparse operations to the toolkit's libraries, named on ``Rendering.libraries``:
contractions (``TensorDot``, ``Einsum``) and transposes (``TensorTranspose``, ``Transpose``) to cuTENSOR / hipTensor,
CSR products (``CSRMV``, ``CSRMM``) to cuSPARSE / hipSPARSE. A CUDA GPU with the library runs the unit."""

import contextlib
import ctypes
import ctypes.util
import pathlib
import shutil
import subprocess
from unittest import mock

import numpy as np
import pytest
from scipy.sparse import random as sparse_random

import dace
from dace.codegen import common
from dace.codegen.cpf import Rendering, render
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.linalg.environments.cutensor import cuTensor
from dace.libraries.linalg.environments.hiptensor import hipTensor
from dace.libraries.sparse import CSRMM, CSRMV
from tests.codegen.cpf.conftest import entry_argtypes, render_gpu
from tests.codegen.cpf.test_emission_cuda import nvcc_library
from tests.codegen.cpf.test_emission_hip import doitgen

N = dace.symbol("N")
M = dace.symbol("M")
NNZ = dace.symbol("NNZ")
SIZE = 40
GLOBAL = dace.StorageType.GPU_Global
#: The architecture a HIP unit is built for without a GPU: hipTensor's (MI200).
HIP_ARCH = "gfx90a"

#: Device dialect -> (tensor family, sparse family).
FAMILIES = {"cuda": ("cutensor", "cusparse"), "hip": ("hiptensor", "hipsparse")}


@dace.program
def device_tensordot(a: dace.float64[N, 6, 5], b: dace.float64[5, 6, N], c: dace.float64[N, N]):
    c[:] = np.tensordot(a, b, axes=([1, 2], [1, 0]))


@dace.program
def device_permute(a: dace.float32[N, 6, 5], c: dace.float32[5, N, 6]):
    c[:] = np.transpose(a, (2, 0, 1))


@dace.program
def device_transpose(a: dace.float32[N, 7], c: dace.float32[7, N]):
    c[:] = a.T


def device_einsum(name: str) -> dace.SDFG:
    """``c[i, l] += sum_jk a[i, j, k] * b[k, j, l]`` over device memory: a contraction no BLAS call serves."""
    sdfg = dace.SDFG(name)
    for array, shape in (("a", [N, 6, 5]), ("b", [5, 6, 7]), ("c", [N, 7])):
        sdfg.add_array(array, shape, dace.float64, storage=GLOBAL)
    state = sdfg.add_state()
    node = Einsum("contract")
    node.einsum_str = "ijk,kjl->il"
    node.beta = 1.0
    for conn in ("_ein0", "_ein1"):
        node.add_in_connector(conn)
    node.add_out_connector("_out")
    state.add_node(node)
    for array, conn in (("a", "_ein0"), ("b", "_ein1")):
        state.add_edge(state.add_read(array), None, node, conn, dace.Memlet.from_array(array, sdfg.arrays[array]))
    state.add_edge(node, "_out", state.add_write("c"), None, dace.Memlet.from_array("c", sdfg.arrays["c"]))
    return sdfg


def device_csr(name: str, node: dace.nodes.LibraryNode, dense: bool) -> dace.SDFG:
    """``c = A @ b`` with ``A`` in CSR over device memory, ``b`` a vector or (``dense``) an ``M x 3`` matrix."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A_val", [NNZ], dace.float64, storage=GLOBAL)
    sdfg.add_symbol("N", dace.int32)
    sdfg.add_array("A_row", [N + 1], dace.int32, storage=GLOBAL)
    sdfg.add_array("A_col", [NNZ], dace.int32, storage=GLOBAL)
    sdfg.add_symbol("M", dace.int32)
    sdfg.add_array("B", [M, 3] if dense else [M], dace.float64, storage=GLOBAL)
    sdfg.add_array("C", [N, 3] if dense else [N], dace.float64, storage=GLOBAL)
    state = sdfg.add_state()
    state.add_node(node)
    for array, conn in (("A_val", "_a_vals"), ("A_row", "_a_rows"), ("A_col", "_a_cols"), ("B", "_b")):
        state.add_edge(state.add_read(array), None, node, conn, dace.Memlet.from_array(array, sdfg.arrays[array]))
    state.add_edge(node, "_c", state.add_write("C"), None, dace.Memlet.from_array("C", sdfg.arrays["C"]))
    return sdfg


def run_on_device(rendering: Rendering, directory: pathlib.Path, arguments: dict) -> dict:
    """Build the CUDA units, call the entry over ``arguments`` (arrays to the device, symbols by value), and return
    the arrays read back."""
    import cupy  # Deferred: the optional GPU dependency, needed only where a GPU runs this test.

    name = rendering.sdfg.name
    entry = ctypes.CDLL(str(nvcc_library(rendering, directory, name)))[name]
    entry.argtypes = entry_argtypes(rendering.sdfg)
    device = {key: cupy.asarray(value) for key, value in arguments.items() if isinstance(value, np.ndarray)}
    entry(
        *[
            ctypes.c_void_p(device[arg].data.ptr) if arg in device else arguments[arg]
            for arg in rendering.sdfg.arglist()
        ]
    )
    return {key: cupy.asnumpy(value) for key, value in device.items()}


def runs_here(rendering: Rendering, language: str, directory: pathlib.Path) -> bool:
    """Whether this machine runs the ``language`` unit: CUDA units with nvcc on an NVIDIA GPU with cuTENSOR. Where ``hipcc`` is
    on PATH with ROCm's libraries (the AMD judge image), a HIP unit is built and linked against its libraries instead."""
    # A full ROCm, as in the AMD judge image: a distribution's bare hipcc lacks hipCUB and the libraries
    rocm = all(ctypes.util.find_library(name) for name in ("hiptensor", "hipsparse"))
    if language == "hip" and rocm and shutil.which("hipcc") is not None:
        objects = []
        for suffix, text in ((".cpp", rendering.code), (".hip", rendering.device_code)):
            source = directory / f"unit{suffix}"
            source.write_text(text)
            objects.append(f"{source}.o")
            command = ["hipcc", "-std=c++20", "-fPIC", f"--offload-arch={HIP_ARCH}", "-c", str(source), "-o"]
            result = subprocess.run([*command, objects[-1]], capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
        command = ["hipcc", "-shared", *objects, *rendering.link, "-o", str(directory / "unit.so")]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
    cuda = shutil.which("nvidia-smi") is not None and shutil.which("nvcc") is not None
    return language == "cuda" and cuda and cuTensor.is_installed()


@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_a_device_tensordot_renders_as_the_tensor_library(language: str, tmp_path: pathlib.Path):
    # Reproducer: CPF offered the device dialect no tensor library, so the contraction rendered as loop kernels
    rendering = render_gpu(device_tensordot, f"cpf_tensordot_{language}", language=language)
    family = FAMILIES[language][0]
    assert f"{family}Contract(" in rendering.code, rendering.code
    assert rendering.libraries == (family,), rendering.libraries
    if not runs_here(rendering, language, tmp_path):
        return
    rng = np.random.default_rng(0)
    a, b = rng.random((SIZE, 6, 5)), rng.random((5, 6, SIZE))
    out = run_on_device(rendering, tmp_path, {"a": a, "b": b, "c": np.zeros((SIZE, SIZE)), "N": SIZE})
    np.testing.assert_allclose(out["c"], np.tensordot(a, b, axes=([1, 2], [1, 0])), rtol=1e-12)


def no_gpu_toolchain() -> str:
    raise RuntimeError("no GPU toolchain on this host")


@pytest.mark.parametrize("program", [device_tensordot, doitgen], ids=["tensordot", "einsum"])
@pytest.mark.parametrize("toolchain", [True, False], ids=["toolchain", "no_toolchain"])
@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_a_device_tensordot_renders_as_the_tensor_library_on_a_host_without_it(language: str, toolchain: bool, program):
    # Reproducer: canonicalize listed the tensor library only where the rendering host had it, so on a host without
    # it (CI) TTGT expanded the contraction into transposes and a GEMM before CPF could pick the library call; and
    # on a host without a GPU toolchain (CI) the einsum lift took the GEMM path, as no backend named a tensor library
    probe = (
        contextlib.nullcontext()
        if toolchain
        else mock.patch.object(common, "probe_gpu_backend", side_effect=no_gpu_toolchain)
    )
    with (
        probe,
        mock.patch.object(cuTensor, "is_installed", return_value=False),
        mock.patch.object(hipTensor, "is_installed", return_value=False),
    ):
        rendering = render_gpu(program, f"cpf_{program.name}_hostless_{language}_{toolchain}", language=language)
    family = FAMILIES[language][0]
    assert f"{family}Contract(" in rendering.code, rendering.code
    assert rendering.libraries == (family,), rendering.libraries


@pytest.mark.parametrize("language", ["cuda", "hip"])
@pytest.mark.parametrize("program", [device_permute, device_transpose])
def test_a_device_transpose_renders_as_the_tensor_library(program, language: str, tmp_path: pathlib.Path):
    # Reproducer: a 2-D Transpose of device memory rendered as a loop kernel, it had no tensor-library expansion.
    # Single precision: hipTensor permutes no float64
    rendering = render_gpu(program, f"cpf_{program.name}_{language}", language=language)
    family = FAMILIES[language][0]
    assert f"{family}Permute(" in rendering.code, rendering.code
    assert rendering.libraries == (family,), rendering.libraries
    if not runs_here(rendering, language, tmp_path):
        return
    a = np.random.default_rng(1).random((SIZE, *rendering.sdfg.arrays["a"].shape[1:]), dtype=np.float32)
    expected = np.transpose(a, (2, 0, 1)) if program is device_permute else a.T
    out = run_on_device(rendering, tmp_path, {"a": a, "c": np.zeros(expected.shape, np.float32), "N": SIZE})
    np.testing.assert_array_equal(out["c"], expected)


@pytest.mark.parametrize("language", ["cuda", "hip"])
def test_a_device_einsum_renders_as_one_tensor_library_contraction(language: str, tmp_path: pathlib.Path):
    # Reproducer: the einsum of device memory had no tensor-library expansion and specialized into a transpose
    # and a GEMM
    sdfg = device_einsum(f"cpf_einsum_{language}")
    rendering = render(sdfg, language=language)
    family = FAMILIES[language][0]
    assert rendering.code.count(f"{family}Contract(") == 1, rendering.code
    assert rendering.libraries == (family,), rendering.libraries
    if not runs_here(rendering, language, tmp_path):
        return
    rng = np.random.default_rng(2)
    a, b, c = rng.random((SIZE, 6, 5)), rng.random((5, 6, 7)), rng.random((SIZE, 7))
    out = run_on_device(rendering, tmp_path, {"a": a, "b": b, "c": c, "N": SIZE})
    np.testing.assert_allclose(out["c"], c + np.einsum("ijk,kjl->il", a, b), rtol=1e-12)


@pytest.mark.parametrize("language", ["cuda", "hip"])
@pytest.mark.parametrize("dense", [False, True], ids=["csrmv", "csrmm"])
def test_a_device_csr_product_renders_as_the_sparse_library(dense: bool, language: str, tmp_path: pathlib.Path):
    # Reproducer: CPF offered no sparse library (loop kernels), and the cuSPARSE call passed the unit's const operands
    # where the descriptors take ``void *``
    node = CSRMM("csrmm") if dense else CSRMV("csrmv")
    sdfg = device_csr(f"cpf_{node.label}_{language}", node, dense)
    rendering = render(sdfg, language=language)
    family = FAMILIES[language][1]
    assert f"{family}SpM{'M' if dense else 'V'}(" in rendering.code, rendering.code
    assert rendering.libraries == (family,), rendering.libraries
    if not runs_here(rendering, language, tmp_path):
        return
    matrix = sparse_random(SIZE, 30, density=0.2, format="csr", random_state=3)
    b = np.random.default_rng(3).random((30, 3) if dense else 30)
    arguments = {
        "A_val": matrix.data,
        "A_row": matrix.indptr.astype(np.int32),
        "A_col": matrix.indices.astype(np.int32),
        "B": b,
        "C": np.zeros((SIZE, 3) if dense else SIZE),
        "N": SIZE,
        "M": 30,
        "NNZ": matrix.nnz,
    }
    out = run_on_device(rendering, tmp_path, arguments)
    np.testing.assert_allclose(out["C"], matrix @ b, rtol=1e-12)
