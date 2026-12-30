# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The HIP expansions are the CUDA ones renamed: every library call, enum and type takes its HIP name, and no CUDA
library name is left. Expanding needs neither ROCm nor a device."""

import re

import pytest

import dace
from dace.libraries.blas import BatchedMatMul, Dot, Gemm, Gemv, Ger, Scal, Symm, Symv, Syrk
from dace.libraries.blas.environments import hipblas, rocblas

CUDA_NAMES = re.compile(r"\b(cublas|CUBLAS_|cuComplex|cuDoubleComplex|CUDA_R_|cudaMalloc|cudaFree)")


def code_of(sdfg: dace.SDFG) -> str:
    sdfg.expand_library_nodes()
    return "\n".join(t.code.as_string for t, _ in sdfg.all_nodes_recursive() if isinstance(t, dace.nodes.Tasklet))


def connect(node, inputs: dict, outputs: dict, implementation: str) -> dace.SDFG:
    sdfg = dace.SDFG(f"hip_{type(node).__name__.lower()}")
    state = sdfg.add_state()
    for conn, (name, shape, dtype) in {**inputs, **outputs}.items():
        if name not in sdfg.arrays:
            sdfg.add_array(name, shape, dtype, dace.StorageType.GPU_Global)
    node.implementation = implementation
    state.add_node(node)
    for conn, (name, shape, _) in inputs.items():
        state.add_edge(state.add_read(name), None, node, conn, dace.Memlet.from_array(name, sdfg.arrays[name]))
    for conn, (name, shape, _) in outputs.items():
        state.add_edge(node, conn, state.add_write(name), None, dace.Memlet.from_array(name, sdfg.arrays[name]))
    return sdfg


F64 = dace.float64
CASES = [
    (
        Gemm("gemm"),
        {"_a": ("A", [4, 4], F64), "_b": ("B", [4, 4], F64)},
        {"_c": ("C", [4, 4], F64)},
        "hipBLAS",
        ["hipblasDgemm(__dace_hipblas_handle", "HIPBLAS_OP_N"],
    ),
    (
        Gemv("gemv"),
        {"_A": ("A", [4, 4], F64), "_x": ("x", [4], F64)},
        {"_y": ("y", [4], F64)},
        "hipBLAS",
        ["hipblasDgemv(__dace_hipblas_handle"],
    ),
    (
        Dot("dot"),
        {"_x": ("x", [4], F64), "_y": ("y", [4], F64)},
        {"_result": ("r", [1], F64)},
        "hipBLAS",
        ["hipblasDdot(__dace_hipblas_handle"],
    ),
]


@pytest.mark.parametrize("node,inputs,outputs,implementation,expected", CASES, ids=lambda c: getattr(c, "label", None))
def test_hip_expansion_speaks_hip(node, inputs, outputs, implementation, expected):
    code = code_of(connect(node, inputs, outputs, implementation))
    for name in expected:
        assert name in code, (name, code[:400])
    assert not CUDA_NAMES.search(code), CUDA_NAMES.search(code).group(0)


def test_rocblas_is_hipblas():
    """rocBLAS, the former name of the HIP BLAS implementation, selects the hipBLAS expansion and environment."""
    for node in (BatchedMatMul, Dot, Gemm, Gemv, Ger, Scal, Symm, Symv, Syrk):
        assert node.implementations["rocBLAS"] is node.implementations["hipBLAS"], node.__name__
    assert rocblas.rocBLAS is hipblas.hipBLAS


if __name__ == "__main__":
    for case in CASES:
        test_hip_expansion_speaks_hip(*case)
    test_rocblas_is_hipblas()
