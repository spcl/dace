# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the ``CUDA``-keyed GPU library nodes declare has to follow the backend, not the key's name.

The nodes that lower to device primitives -- ``Scan``, ``IntegerSort``, ``ArgReduce``, ``FindFirst``,
``ScatterConflictCheck``, ``Symmetrize`` -- register under the implementation key ``CUDA`` and emit
the backend-neutral ``gpucub`` / ``gpu*`` aliases, so one expansion serves CUDA and HIP alike. Their
ENVIRONMENT did not: it asked CMake for ``find_package(CUDA)`` and put ``cuda_runtime.h`` in the host
frame, which aborts the configure on a ROCm-only machine ("Specify CUDA_TOOLKIT_ROOT_DIR") and took
every one of them down at once, long before any code was compiled.

None of this needs a GPU: the CMake flags, the header lists and the implementation priority are all
decided in Python, and the one header question that is not (does the tile-op GPU header reach a
CUDA-toolkit-only include under hipcc?) the C preprocessor answers on its own.
"""

import os
import pathlib
import re
import subprocess
from unittest import mock

import pytest

import dace
import dace.libraries.sort  # noqa: F401  (registers the CUB environments)
from dace import dtypes
from dace.codegen.compiler import get_environment_flags
from dace.libraries.blas.environments import openblas
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.linalg.environments import cutensor, hiptensor
from dace.libraries.linalg.nodes.tensordot import TensorDot
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from dace.libraries.sort.nodes.integer_sort import IntegerSort
from dace.libraries.sort.nodes.scatter_conflict_check import ScatterConflictCheck
from dace.libraries.sort.nodes.sort import Sort
from dace.libraries.standard.nodes.arg_reduce import ArgReduce
from dace.libraries.standard.nodes.find_first import INDEX_NAME, OUTPUT_CONNECTOR_NAME, FindFirst
from dace.libraries.standard.nodes.scan import Scan, ScanOp
from dace.libraries.standard.nodes.symmetrize import Symmetrize
from dace.library import get_environments_and_dependencies
from dace.transformation.auto.auto_optimize import set_fast_implementations
from dace.transformation.passes.finalize.finalize import (
    canonicalize_fast_library_priority,
    canonicalize_set_fast_implementations,
)

#: Every environment on the CUB-backed nodes' dependency chain. Each one reaches the GPU runtime
#: environment through ``dependencies``, which is what carried the CUDA package to a ROCm host.
GPU_ENVIRONMENTS = (
    "dace.libraries.standard.environments.cuda.CUDA",
    "dace.libraries.standard.environments.cub.CUB",
    "dace.libraries.standard.environments.cub.SortScratch",
    "dace.libraries.standard.environments.cub.ScanScratch",
    "dace.libraries.standard.environments.cub.ReduceScratch",
    "dace.libraries.standard.environments.cub.DetectScratch",
)

#: The one shape symbol the lowering fixtures below share.
SIZE_SYMBOL = dace.symbol("N_portability", dtype=dace.int64)

TILE_OPS_GPU_HEADER = pathlib.Path(dace.__file__).parent / "runtime" / "include" / "dace" / "tile_ops" / "cuda.h"


def cmake_flags(env_name: str, backend: str) -> str:
    """The CMake command line one environment contributes, under one GPU backend."""
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        flags, _ = get_environment_flags(get_environments_and_dependencies({env_name}))
    return " ".join(flags)


def frame_headers(env_name: str, backend: str):
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        envs = get_environments_and_dependencies({env_name})
        out = []
        for env in envs:
            headers = env.headers() if callable(env.headers) else env.headers
            out += headers.get("frame", []) if isinstance(headers, dict) else list(headers)
    return out


@pytest.mark.parametrize("env_name", GPU_ENVIRONMENTS)
def test_no_cuda_package_is_requested_on_a_rocm_host(env_name: str) -> None:
    assert "CUDA" not in cmake_flags(env_name, "hip"), (
        f"{env_name} still asks CMake for find_package(CUDA) under the HIP backend; on a ROCm-only "
        "machine that aborts the configure before a single libnode is compiled."
    )


@pytest.mark.parametrize("env_name", GPU_ENVIRONMENTS)
def test_the_cuda_package_is_still_requested_on_a_cuda_host(env_name: str) -> None:
    """Negative control: dropping the package unconditionally would pass the test above."""
    assert 'DACE_ENV_PACKAGES="CUDA"' in cmake_flags(env_name, "cuda")


@pytest.mark.parametrize("env_name", GPU_ENVIRONMENTS)
def test_no_frame_header_names_the_cuda_runtime_on_a_rocm_host(env_name: str) -> None:
    named = [h for h in frame_headers(env_name, "hip") if h.startswith("cuda") or h.startswith("cub/")]
    assert not named, (
        f"{env_name} puts {named} in the host translation unit under HIP, and ROCm "
        "ships neither. dace/cuda/cudacommon.cuh is the one place the two runtimes "
        "are reconciled; name that instead."
    )


@pytest.mark.parametrize(
    "backend, vendors, foreign",
    [
        ("cuda", ("cuBLAS", "cuSolverDn", "cuTENSOR"), ("hipBLAS", "hipSolverDn", "hipTENSOR")),
        ("hip", ("hipBLAS", "hipSolverDn", "hipTENSOR"), ("cuBLAS", "cuSolverDn", "cuTENSOR")),
    ],
)
def test_canonicalize_picks_the_backend_s_own_vendor_libraries(backend, vendors, foreign, monkeypatch) -> None:
    """The canonicalize perf tail forced a pick from a CUDA-only list, so every vendor-lowered
    node fell back to the serial ``pure`` loop on a ROCm host -- the lowering existed and was
    never selected. Both tensor libraries are pinned installed; a host without them is
    :func:`test_the_canonical_list_names_the_tensor_library_the_host_lacks`'s question."""
    monkeypatch.setattr(hiptensor.hipTensor, "is_installed", staticmethod(lambda: True))
    monkeypatch.setattr(cutensor.cuTensor, "is_installed", staticmethod(lambda: True))
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        priority = canonicalize_fast_library_priority(dtypes.DeviceType.GPU)
    assert set(vendors) <= set(priority), f"{backend}: {sorted(set(vendors) - set(priority))} missing from {priority}"
    assert not set(foreign) & set(priority), f"{backend}: {sorted(set(foreign) & set(priority))} leaked into {priority}"
    # The device-primitive keys serve both backends and must survive the split.
    assert {"GPUAuto", "CUB", "CUDA"} <= set(priority)


@pytest.mark.parametrize(
    "backend, tensor_library, env",
    [
        ("cuda", "cuTENSOR", cutensor.cuTensor),
        ("hip", "hipTENSOR", hiptensor.hipTensor),
    ],
)
def test_the_canonical_list_names_the_tensor_library_the_host_lacks(backend, tensor_library, env, monkeypatch) -> None:
    """The canonical form does not depend on the host: the tensor library leads TTGT even where it is absent.

    Owner ruling 12-01: the judge images ship cuTENSOR and hipTensor (ROCm >= 7), so a render host without
    them still emits the call.
    """
    monkeypatch.setattr(env, "is_installed", staticmethod(lambda: False))
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        priority = canonicalize_fast_library_priority(dtypes.DeviceType.GPU)
    assert tensor_library in priority and priority.index(tensor_library) < priority.index("TTGT"), priority
    assert {"GPUAuto", "CUB", "CUDA"} <= set(priority), priority


def tensordot_sdfg(extent: int = 4) -> tuple[dace.SDFG, TensorDot]:
    """``out = tensordot(a, b, ([1], [0]))`` over device-resident fp64, the shape cp2k_grid_integrate's
    Cab transform contracts. fp64 is in both vendors' contraction maps, so only availability can
    keep the node off the tensor library."""
    m, k, n = extent, extent + 1, extent - 1
    sdfg = dace.SDFG(f"portability_tensordot_{extent}")
    for name, shape in (("a", (m, k)), ("b", (k, n)), ("out", (m, n))):
        sdfg.add_array(name, shape, dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = TensorDot("_TensorDot_", left_axes=[1], right_axes=[0])
    state.add_edge(state.add_read("a"), None, node, "_left_tensor", dace.Memlet(f"a[0:{m}, 0:{k}]"))
    state.add_edge(state.add_read("b"), None, node, "_right_tensor", dace.Memlet(f"b[0:{k}, 0:{n}]"))
    state.add_edge(node, "_out_tensor", state.add_write("out"), None, dace.Memlet(f"out[0:{m}, 0:{n}]"))
    return sdfg, node


@pytest.mark.parametrize(
    "backend, tensor_library, env",
    [
        ("cuda", "cuTENSOR", cutensor.cuTensor),
        ("hip", "hipTENSOR", hiptensor.hipTensor),
    ],
)
def test_a_canonical_tensor_contraction_is_the_tensor_library_without_the_host_having_it(
    backend, tensor_library, env, monkeypatch
) -> None:
    """Canonicalize picks the tensor library from its host-independent list."""
    monkeypatch.setattr(env, "is_installed", staticmethod(lambda: False))
    sdfg, node = tensordot_sdfg()
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        canonicalize_set_fast_implementations(sdfg, dtypes.DeviceType.GPU)
    assert node.implementation == tensor_library, node.implementation


@pytest.mark.parametrize(
    "backend, tensor_library, env",
    [
        ("cuda", "cuTENSOR", cutensor.cuTensor),
        ("hip", "hipTENSOR", hiptensor.hipTensor),
    ],
)
def test_an_auto_optimized_tensor_contraction_stays_off_a_library_the_host_cannot_build(
    backend, tensor_library, env, monkeypatch
) -> None:
    """``auto_optimize`` builds on this host, so ``find_fast_library`` keeps a missing tensor library out."""
    monkeypatch.setattr(env, "is_installed", staticmethod(lambda: False))
    sdfg, node = tensordot_sdfg()
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        set_fast_implementations(sdfg, dtypes.DeviceType.GPU)
    assert node.implementation != tensor_library, node.implementation
    assert node.implementation in TensorDot.implementations, node.implementation


@pytest.mark.parametrize(
    "backend, blas, env",
    [
        ("cuda", "cuBLAS", cutensor.cuTensor),
        ("hip", "hipBLAS", hiptensor.hipTensor),
    ],
)
def test_a_tensor_contraction_without_a_tensor_library_reaches_the_vendor_gemm(backend, blas, env, monkeypatch) -> None:
    """Under ``auto_optimize`` on a host without the tensor library: TTGT, not the pure loop nest, and its Gemm on
    the vendor BLAS rather than its own pure default. (Canonicalize names the tensor library instead.)

    Sized past canonicalize's tiny-matmul threshold, below which a Gemm keeps its ``rowwise`` form.
    """
    monkeypatch.setattr(env, "is_installed", staticmethod(lambda: False))
    sdfg, node = tensordot_sdfg(64)
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        set_fast_implementations(sdfg, dtypes.DeviceType.GPU)
    gemms = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, Gemm)]
    assert node.implementation == "TTGT", node.implementation
    assert gemms and all(n.implementation == blas for n in gemms), [n.implementation for n in gemms]


def test_a_host_tensor_contraction_reaches_openblas(monkeypatch) -> None:
    monkeypatch.setattr(openblas.OpenBLAS, "is_installed", staticmethod(lambda: True))
    sdfg, node = tensordot_sdfg(64)
    for desc in sdfg.arrays.values():
        desc.storage = dtypes.StorageType.Default
    canonicalize_set_fast_implementations(sdfg, dtypes.DeviceType.CPU)
    gemms = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, Gemm)]
    assert node.implementation == "TTGT", node.implementation
    assert gemms and all(n.implementation == "Planned" for n in gemms), [n.implementation for n in gemms]


def device_permutation(dtype) -> tuple[dace.SDFG, dace.SDFGState, TensorTranspose]:
    sdfg = dace.SDFG("portability_ttranspose")
    sdfg.add_array("a", (2, 3, 4), dtype, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("b", (4, 3, 2), dtype, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = TensorTranspose("_TensorTranspose_", axes=[2, 1, 0])
    state.add_edge(state.add_read("a"), None, node, "_inp_tensor", dace.Memlet("a[0:2, 0:3, 0:4]"))
    state.add_edge(node, "_out_tensor", state.add_write("b"), None, dace.Memlet("b[0:4, 0:3, 0:2]"))
    return sdfg, state, node


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("dtype", [dace.float32, dace.float64])
def test_the_tiled_kernel_refuses_a_tensor_permutation(backend, dtype) -> None:
    """TensorTranspose's ``CUDA`` key is a rank-2 swap only: a rank-3 permutation was handed to the backend's tensor
    library, whose environment -- with its header -- came along even when the library was absent. It raises now."""
    _, state, node = device_permutation(dtype)
    node.implementation = "CUDA"
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        with pytest.raises(NotImplementedError, match="plain rank-2 swap"):
            node.expand(state)


@pytest.mark.parametrize("backend, env", [("cuda", cutensor.cuTensor), ("hip", hiptensor.hipTensor)])
@pytest.mark.parametrize("dtype", [dace.float32, dace.float64])
def test_the_chooser_gives_a_tensor_permutation_the_pure_map_when_the_host_cannot_build_the_library(
    backend, env, dtype
) -> None:
    """With no tensor library installed the chooser reaches the tiled kernel, which refuses a rank-3 permutation: the
    node takes ``pure``, whose build includes no ``hiptensor/hiptensor.h`` (ROCm 6.3 has none)."""
    sdfg, state, node = device_permutation(dtype)
    with (
        mock.patch.object(env, "is_installed", staticmethod(lambda: False)),
        mock.patch("dace.codegen.common.get_gpu_backend", return_value=backend),
    ):
        set_fast_implementations(sdfg, dtypes.DeviceType.GPU)
        node.expand(state)
    expanded = [n for n in state.nodes() if isinstance(n, (dace.nodes.Tasklet, dace.nodes.NestedSDFG))]
    assert node.implementation == "pure"
    assert len(expanded) == 1, expanded
    assert env.full_class_path() not in expanded[0].environments, expanded[0].environments


def test_hiptensor_counts_as_installed_only_with_its_v2_header(tmp_path, monkeypatch) -> None:
    """The library alone is not enough: ``dace_hiptensor.h`` includes ``hiptensor/hiptensor.h``, which
    ROCm 6.3 does not ship (it has ``hiptensor/hiptensor.hpp``, the older API)."""
    monkeypatch.setattr(hiptensor.hip_dialect, "find_rocm_library", lambda name: f"lib{name}.so")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    header = tmp_path / "include" / "hiptensor"
    header.mkdir(parents=True)
    (header / "hiptensor.hpp").write_text("")
    assert not hiptensor.hipTensor.is_installed()
    (header / "hiptensor.h").write_text("")
    assert hiptensor.hipTensor.is_installed()


#: A header only the CUDA toolkit ships. ``dace/cuda/...`` is backend-neutral and must not match.
CUDA_TOOLKIT_HEADER = re.compile(r"\bcuda_\w+\.hp?p?\b|\bcub/cub\.cuh\b")


def preprocess_gpu_header(device_compiler_macro: str, tmp_path: pathlib.Path) -> subprocess.CompletedProcess:
    """Preprocess the tile-op GPU header with only the HIP fp16/fp8 headers stubbed out.

    Every CUDA-toolkit header is deliberately left unstubbed, and ``-H`` names each header the
    preprocessor opens, so :func:`cuda_headers_reached` answers the question on a host that has the
    toolkit as well as on one that does not -- see there.
    """
    for stub in ("hip/hip_fp16.h", "hip/hip_fp8.h"):
        path = tmp_path / stub
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#pragma once\n")
    cxx = os.environ.get("CXX", "g++")
    cmd = [
        cxx,
        "-E",
        "-H",
        "-x",
        "c++",
        "-std=c++17",
        f"-D{device_compiler_macro}",
        "-I",
        str(tmp_path),
        str(TILE_OPS_GPU_HEADER),
        "-o",
        os.devnull,
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def cuda_headers_reached(result: subprocess.CompletedProcess) -> list:
    """Toolkit headers the preprocess opened, together with any whose lookup it failed.

    A returncode alone cannot decide this. Where the toolkit is installed the include RESOLVES and
    the run succeeds, so a leak reads as a pass; where it is absent the run stops at the first
    missing header and never reports the rest. ``-H`` names every header actually opened, and the
    "No such file" line names the one that was looked for, so both spellings of "the header was
    reached" count and the verdict no longer depends on what the host happens to have installed.
    """
    return sorted({m.group(0) for line in result.stderr.splitlines() for m in [CUDA_TOOLKIT_HEADER.search(line)] if m})


def test_tile_op_gpu_header_reaches_no_cuda_only_include_under_hipcc(tmp_path) -> None:
    result = preprocess_gpu_header("__HIPCC__", tmp_path)
    reached = cuda_headers_reached(result)
    assert result.returncode == 0 and not reached, (
        f"dace/tile_ops/cuda.h reaches {reached or 'a CUDA-toolkit header'} when the device compiler "
        f"is hipcc:\n{result.stderr}"
    )


def test_the_preprocessor_probe_would_notice_a_cuda_only_include(tmp_path) -> None:
    """Negative control: under ``__CUDACC__`` the same probe must see the include, or it proves nothing."""
    result = preprocess_gpu_header("__CUDACC__", tmp_path)
    assert "cuda_fp16.h" in cuda_headers_reached(result), (
        "the probe no longer detects an unstubbed CUDA include, so its HIP twin is vacuous"
    )


#: A CUDA runtime call (``cudaMemcpyAsync``), a toolkit type (``cudaStream_t``), a toolkit header or
#: an NVIDIA-only type. ``dace/cuda/...`` paths and the ``dace::cub::`` scratch namespace are
#: deliberately NOT matched: those are backend-neutral and naming them here would make the check
#: unsatisfiable rather than strict.
CUDA_ONLY_SYMBOL = re.compile(r"\bcuda[A-Z]\w*|\bcuda_\w+\.h|\bcub/cub\.cuh|\b__nv_\w+")

N = 4096


def scan_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("portability_scan")
    sdfg.add_array("x", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("y", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Scan("scan", op=ScanOp.SUM)
    node.implementation = "CUDA"
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_scan_in", dace.Memlet(f"x[0:{N}]"))
    state.add_edge(node, "_scan_out", state.add_write("y"), None, dace.Memlet(f"y[0:{N}]"))
    return sdfg


def arg_reduce_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("portability_argreduce")
    sdfg.add_array("a", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("idx", [1], dace.int64)
    state = sdfg.add_state()
    node = ArgReduce("argreduce", op="max")
    node.implementation = "CUDA"
    state.add_node(node)
    state.add_edge(state.add_read("a"), None, node, "_in", dace.Memlet(f"a[0:{N}]"))
    state.add_edge(node, "_out_idx", state.add_write("idx"), None, dace.Memlet("idx[0]"))
    return sdfg


def integer_sort_sdfg() -> dace.SDFG:
    sdfg = dace.SDFG("portability_integer_sort")
    sdfg.add_array("k", [N], dace.int32, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("o", [N], dace.int32, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = IntegerSort("isort")
    node.implementation = "CUDA"
    state.add_node(node)
    state.add_edge(state.add_read("k"), None, node, "_keys_in", dace.Memlet(f"k[0:{N}]"))
    state.add_edge(node, "_keys_out", state.add_write("o"), None, dace.Memlet(f"o[0:{N}]"))
    return sdfg


def sort_sdfg() -> dace.SDFG:
    """Rows of floats: the segmented sort over encoded keys."""
    sdfg = dace.SDFG("portability_sort")
    sdfg.add_array("k", [3, N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("o", [3, N], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Sort("sort", axis=1)
    node.implementation = "CUDA"
    state.add_node(node)
    state.add_edge(state.add_read("k"), None, node, "_keys_in", dace.Memlet(f"k[0:3, 0:{N}]"))
    state.add_edge(node, "_out", state.add_write("o"), None, dace.Memlet(f"o[0:3, 0:{N}]"))
    return sdfg


def find_first_sdfg() -> dace.SDFG:
    sym_n = dace.symbol("N")
    sdfg = dace.SDFG("portability_find_first")
    sdfg.add_array("a", [sym_n], dace.float64)
    sdfg.add_array("out", [1], dace.int64)
    sdfg.add_transient("a_dev", [sym_n], dace.float64, storage=dace.StorageType.GPU_Global)
    stage = sdfg.add_state("stage", is_start_block=True)
    stage.add_edge(stage.add_read("a"), None, stage.add_write("a_dev"), None, dace.Memlet("a[0:N]"))
    state = sdfg.add_state_after(stage, "search")
    node = FindFirst("search", predicate=f"__r_a[{INDEX_NAME}] > 0.5", begin=0, end=sym_n)
    node.implementation = "CUDA"
    # The CUDA expansion LAUNCHES from the host; a node reading device memory and writing a host
    # scalar has no unambiguous inferred schedule, so say so.
    node.schedule = dace.ScheduleType.Sequential
    state.add_node(node)
    node.add_in_connector("__r_a")
    state.add_edge(state.add_read("a_dev"), None, node, "__r_a", dace.Memlet("a_dev[0:N]"))
    state.add_edge(node, OUTPUT_CONNECTOR_NAME, state.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


def scatter_conflict_sdfg() -> dace.SDFG:
    sym_n = dace.symbol("N")
    sdfg = dace.SDFG("portability_scatter_conflict")
    sdfg.add_array("ip", [sym_n], dace.int64)
    sdfg.add_array("count", [1], dace.int64)
    sdfg.add_transient("owner", [N], dace.int64, storage=dace.StorageType.CPU_Heap)
    sdfg.add_transient("ip_dev", [sym_n], dace.int64, storage=dace.StorageType.GPU_Global)
    stage = sdfg.add_state("stage", is_start_block=True)
    stage.add_edge(stage.add_read("ip"), None, stage.add_write("ip_dev"), None, dace.Memlet("ip[0:N]"))
    state = sdfg.add_state_after(stage, "check")
    node = ScatterConflictCheck("check")
    node.implementation = "CUDA"
    node.schedule = dace.ScheduleType.Sequential
    state.add_node(node)
    node.add_out_connector("_owner_out")
    state.add_edge(state.add_read("ip_dev"), None, node, "_idx_in", dace.Memlet("ip_dev[0:N]"))
    state.add_edge(node, "_count_out", state.add_write("count"), None, dace.Memlet("count[0]"))
    state.add_edge(node, "_owner_out", state.add_write("owner"), None, dace.Memlet(f"owner[0:{N}]"))
    return sdfg


def symmetrize_sdfg() -> dace.SDFG:
    sym_m = dace.symbol("M")
    sdfg = dace.SDFG("portability_symmetrize")
    sdfg.add_array("X", [sym_m, sym_m], dace.float64)
    state = sdfg.add_state()
    node = Symmetrize("sym", row_lo="0", row_hi="M - 1", col_offset=1, col_hi="M", source_upper=True)
    node.implementation = "CUDA"
    state.add_node(node)
    state.add_edge(state.add_read("X"), None, node, "_in", dace.Memlet("X[0:M, 0:M]"))
    state.add_edge(node, "_out", state.add_write("X"), None, dace.Memlet("X[0:M, 0:M]"))
    sdfg.validate()
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    return sdfg


#: The device-primitive nodes whose only GPU key is ``CUDA``. Their emitted text is what decides
#: whether that key is a name or a vendor lock-in.
DEVICE_PRIMITIVE_NODES = {
    "ArgReduce": arg_reduce_sdfg,
    "FindFirst": find_first_sdfg,
    "IntegerSort": integer_sort_sdfg,
    "Sort": sort_sdfg,
    "Scan": scan_sdfg,
    "ScatterConflictCheck": scatter_conflict_sdfg,
    "Symmetrize": symmetrize_sdfg,
}


def generated_code(builder, backend: str) -> str:
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        sdfg = builder()
        sdfg.expand_library_nodes()
        return "\n".join(obj.clean_code for obj in sdfg.generate_code())


@pytest.mark.parametrize("node_name", sorted(DEVICE_PRIMITIVE_NODES))
def test_a_cuda_keyed_expansion_emits_nothing_cuda_only_under_hip(node_name: str) -> None:
    """``CUDA`` is the key these register under, not a statement about the toolchain: their bodies
    name ``gpucub`` / ``gpu*``, which resolve per backend. Anything the toolkit alone provides --
    a ``cuda*`` call, ``cuda_runtime.h``, ``cub/cub.cuh`` -- fails to compile under hipcc."""
    leaked = sorted(set(CUDA_ONLY_SYMBOL.findall(generated_code(DEVICE_PRIMITIVE_NODES[node_name], "hip"))))
    assert not leaked, f"{node_name} emits {leaked} under the HIP backend, and ROCm provides none of them"


@pytest.mark.parametrize("node_name", sorted(DEVICE_PRIMITIVE_NODES))
def test_the_cuda_only_check_sees_real_text(node_name: str) -> None:
    """Negative control: the same node under the CUDA backend must trip the very same pattern, or
    the check above is matching nothing and would pass on any code at all."""
    found = sorted(set(CUDA_ONLY_SYMBOL.findall(generated_code(DEVICE_PRIMITIVE_NODES[node_name], "cuda"))))
    assert found, f"{node_name} names no CUDA symbol even under CUDA, so the HIP assertion is vacuous"


#: A bare ``cub::`` in generated code. ``gpucub::`` (the alias that follows the backend) and
#: ``dace::cub::`` (DaCe's own scratch-pool namespace) are deliberately not matched: only the
#: unqualified vendor namespace is, because under HIP nothing defines it.
BARE_CUB_NAMESPACE = re.compile(r"(?<![\w:])cub::\w+")

#: Everything ``dace.h`` can pull into a GPU translation unit.
RUNTIME_INCLUDE_DIR = pathlib.Path(dace.__file__).parent / "runtime" / "include"


def test_no_runtime_header_reaches_the_vendored_nvidia_cub() -> None:
    """The vendored NVIDIA CUB under ``dace/external/cub`` is unbuildable by hipcc -- it needs
    ``cuda.h`` and ``cudaError_t``. A header that reaches it, even through an ``__has_include``
    fallback that only fires when the toolkit's CUB is absent, takes down every HIP build at once,
    because ``dace.h`` includes the GPU headers for ``__HIPCC__`` too. The backend belongs to
    ``gpucub.cuh`` and nowhere else."""
    offenders = sorted(
        f"{path.relative_to(RUNTIME_INCLUDE_DIR)}:{n}"
        for path in RUNTIME_INCLUDE_DIR.rglob("*")
        if path.is_file() and path.suffix in (".h", ".cuh", ".hpp")
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if "external/cub" in line
    )
    assert not offenders, f"these headers reach the vendored NVIDIA CUB: {offenders}"


#: The gather iterator ``ArgReduce`` reduces a strided or transformed operand through.
CUB_COMPAT_HEADER = RUNTIME_INCLUDE_DIR / "dace" / "cub_compat.cuh"


def test_the_gather_iterator_declares_a_std_random_access_category() -> None:
    """``DeviceReduce::ArgMax`` wraps its input in rocPRIM's ``arg_index_iterator``, which
    static_asserts that ``std::iterator_traits<I>::iterator_category`` IS
    ``std::random_access_iterator_tag``.

    Neither library's transform iterator satisfies that here. rocPRIM's report
    ``thrust::detail::iterator_category_with_system_and_traversal`` the moment thrust is in the
    translation unit, and DaCe puts it there unconditionally through ``thrust::complex`` in
    ``types.h`` / ``math.h`` / ``complex.h`` -- so on HIP the assert fired for every strided or
    transformed ArgReduce (TSVC ``s318``, gfx942) whichever backend's iterator was selected, and
    selecting between them cannot fix it. The tag has to be DECLARED here."""
    text = CUB_COMPAT_HEADER.read_text()
    assert "using iterator_category = ::std::random_access_iterator_tag;" in text, (
        "GatherIterator no longer declares its own std random-access category; a library transform "
        "iterator reports a thrust tag whenever thrust is in the unit, which rocPRIM rejects"
    )
    for banned in ("thrust::transform_iterator", "gpucub::TransformInputIterator"):
        assert banned not in text, (
            f"{banned} is back in cub_compat.cuh: its iterator_category "
            "follows the library, not the std tag rocPRIM asserts on"
        )


def generated_gpu_code(program, backend: str) -> str:
    """Code for ``program`` lowered to the GPU under ``backend``, without compiling it."""
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        sdfg = program.to_sdfg(simplify=True)
        sdfg.apply_gpu_transformations(validate=False, simplify=False)
        return "\n".join(obj.clean_code for obj in sdfg.generate_code())


@dace.program
def wcr_map_exit(a: dace.float64[SIZE_SYMBOL], s: dace.float64[1]):
    for i in dace.map[0:SIZE_SYMBOL]:
        with dace.tasklet:
            x << a[i]
            o >> s(1, lambda p, q: p + q)[0]
            o = x


def test_the_map_exit_wcr_fold_is_backend_neutral() -> None:
    """A map-exit WCR accumulator folds through a block reduction before its one atomic. That fold
    is emitted by the CPU frame (it is the same code on both GPU backends), and it named the vendor
    namespace directly, so it compiled only where NVIDIA's CUB happened to be reachable."""
    code = generated_gpu_code(wcr_map_exit, "hip")
    assert "gpucub::BlockReduce" in code, "the block-reduce fold did not appear; the test lowers nothing"
    assert not BARE_CUB_NAMESPACE.findall(code), BARE_CUB_NAMESPACE.findall(code)


@dace.program
def persistent_kernel(x: dace.float32[SIZE_SYMBOL], b: dace.float32[SIZE_SYMBOL]):
    for ignore in dace.map[0:1]:  # the persistent grid; 0:1 rather than 0, which lowers to a no-op
        for i in dace.map[0:SIZE_SYMBOL]:
            with dace.tasklet:
                a << x[i]
                o >> b[i]
                o = a * 2.0
        # Reads what other blocks wrote, so the grid synchronizes between the two steps
        for i in dace.map[0:SIZE_SYMBOL]:
            with dace.tasklet:
                a << b[SIZE_SYMBOL - 1 - i]
                o >> x[i]
                o = a + 1.0


def persistent_kernel_code(backend: str) -> str:
    sdfg = persistent_kernel.to_sdfg(simplify=True)
    for desc in sdfg.arrays.values():
        desc.storage = dtypes.StorageType.GPU_Global
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, dace.sdfg.nodes.MapEntry):
            is_grid = "ignore" in node.map.params
            node.map.schedule = dtypes.ScheduleType.GPU_Persistent if is_grid else dtypes.ScheduleType.GPU_Device
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
            return "\n".join(obj.clean_code for obj in sdfg.generate_code())


def test_the_grid_barrier_of_a_persistent_kernel_follows_the_backend() -> None:
    """A persistent kernel synchronizes its grid through cooperative groups under a cooperative launch of the
    selected backend, and names nothing in CUB's namespace."""
    code = persistent_kernel_code("hip")
    assert "cooperative_groups::this_grid().sync();" in code, "no grid barrier was emitted; the test lowers nothing"
    assert "hipLaunchCooperativeKernel(" in code
    assert not BARE_CUB_NAMESPACE.findall(code), BARE_CUB_NAMESPACE.findall(code)
