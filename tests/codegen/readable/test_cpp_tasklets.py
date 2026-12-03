# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Connector inlining of C++ tasklets in the readable CPU generator: a scalar connector becomes an ``<array>_idx``
access, a pointer connector a base pointer, across hand-written tasklets and BLAS/fill library expansions."""

import ctypes.util
import os
import re
import shutil

import numpy as np
import pytest

import dace
import dace.libraries.blas as blas
from dace.codegen.exceptions import CompilationError, CompilerConfigurationError
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.sdfg import nodes
from tests.codegen.readable.common import EXPERIMENTAL, assert_bit_exact, code_for, generated_code, use_implementation

N, M, K = (dace.symbol(s) for s in ("N", "M", "K"))


@dace.program
def mm(A: dace.float64[M, K], B: dace.float64[K, N], C: dace.float64[M, N]):
    C[:] = A @ B


def build_ternary(name, comment=""):
    """A CPP scalar-connector tasklet: ``_out = (i < 2) ? 0.0 : _inp;``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("arr", [8], dace.float64)
    sdfg.add_array("arr2", [8], dace.float64)
    st = sdfg.add_state("main")
    me, mx = st.add_map("m", dict(i="0:8"))
    t = st.add_tasklet(
        "tern", {"_inp"}, {"_out"}, "_out = (i < 2) ? 0.0 : _inp;" + comment, language=dace.dtypes.Language.CPP
    )
    ra = st.add_access("arr")
    wb = st.add_access("arr2")
    st.add_memlet_path(ra, me, t, dst_conn="_inp", memlet=dace.Memlet("arr[i]"))
    st.add_memlet_path(t, mx, wb, src_conn="_out", memlet=dace.Memlet("arr2[i]"))
    sdfg.validate()
    return sdfg


def build_ptr_scalar(name):
    """A CPP tasklet with two pointer connectors and one scalar connector."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("src", [4], dace.float64)
    sdfg.add_array("dst", [4], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    st = sdfg.add_state("main")
    t = st.add_tasklet(
        "cpy",
        {"_src", "_scal"},
        {"_dst"},
        "for (int _k = 0; _k < 4; _k++) { _dst[_k] = _src[_k] + _scal; }",
        language=dace.dtypes.Language.CPP,
    )
    rsrc = st.add_access("src")
    rs = st.add_access("s")
    wdst = st.add_access("dst")
    st.add_edge(rsrc, None, t, "_src", dace.Memlet("src[0:4]"))
    st.add_edge(rs, None, t, "_scal", dace.Memlet("s[0]"))
    st.add_edge(t, "_dst", wdst, None, dace.Memlet("dst[0:4]"))
    sdfg.validate()
    return sdfg


def build_offset_ptr(name):
    """Pointer connectors at offset 1, subscripted in the body: ``src + 1`` must be parenthesized."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("src", [5], dace.float64)
    sdfg.add_array("dst", [5], dace.float64)
    st = sdfg.add_state("main")
    t = st.add_tasklet(
        "shift",
        {"_src"},
        {"_dst"},
        "for (int _k = 0; _k < 4; _k++) { _dst[_k] = _src[_k] * 2.0; }",
        language=dace.dtypes.Language.CPP,
    )
    st.add_edge(st.add_access("src"), None, t, "_src", dace.Memlet("src[1:5]"))
    st.add_edge(t, "_dst", st.add_access("dst"), None, dace.Memlet("dst[1:5]"))
    sdfg.validate()
    return sdfg


def build_fill(name):
    """A ``FillLibraryNode`` expanded to a CPP ``std::fill_n(...)`` tasklet."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("out", [8], dace.float64)
    st = sdfg.add_state("main")
    node = FillLibraryNode("memzero")
    node.implementation = "CPU"
    st.add_node(node)
    wout = st.add_access("out")
    st.add_edge(node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, wout, None, dace.Memlet("out[0:8]"))
    sdfg.validate()
    sdfg.expand_library_nodes()
    return sdfg


def build_mixed_cpu_gpu(name):
    """Index helpers referenced from both the host ``.cpp`` and the device ``.cu`` file."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_array("gA", [8], dace.float64, storage=dace.dtypes.StorageType.GPU_Global, transient=True)
    s0 = sdfg.add_state("host")
    me, mx = s0.add_map("hm", dict(i="0:8"))
    t = s0.add_tasklet("h", {"a"}, {"b"}, "b = a + 1.0")
    s0.add_memlet_path(s0.add_access("A"), me, t, dst_conn="a", memlet=dace.Memlet("A[i]"))
    s0.add_memlet_path(t, mx, s0.add_access("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    s1 = sdfg.add_state_after(s0, "h2d")
    s1.add_edge(s1.add_access("A"), None, s1.add_access("gA"), None, dace.Memlet("gA[0:8]"))
    s2 = sdfg.add_state_after(s1, "dev")
    dme, dmx = s2.add_map("dm", dict(i="0:8"), schedule=dace.dtypes.ScheduleType.GPU_Device)
    dt_ = s2.add_tasklet("d", {"x"}, {"y"}, "y = x * 2.0")
    s2.add_memlet_path(s2.add_access("gA"), dme, dt_, dst_conn="x", memlet=dace.Memlet("gA[i]"))
    s2.add_memlet_path(dt_, dmx, s2.add_access("gA"), src_conn="y", memlet=dace.Memlet("gA[i]"))
    sdfg.validate()
    return sdfg


def build_gemm(blas_impl, name, gpu=False):
    """``C = A @ B`` expanded with a specific BLAS ``Gemm`` implementation."""
    sdfg = mm.to_sdfg(simplify=True)
    sdfg.name = name
    if gpu:
        sdfg.apply_gpu_transformations()
    for n, st in list(sdfg.all_nodes_recursive()):
        if isinstance(n, nodes.LibraryNode) and type(n).__name__ == "MatMul":
            n.expand(st, "specialize")
    for n, st in list(sdfg.all_nodes_recursive()):
        if isinstance(n, nodes.LibraryNode) and blas_impl in n.implementations:
            n.implementation = blas_impl
    sdfg.expand_library_nodes()
    return sdfg


def gemm_equiv(blas_impl, gpu=False):
    base = dict(A=np.random.rand(6, 5), B=np.random.rand(5, 7), C=np.zeros((6, 7)), M=6, K=5, N=7)
    assert_bit_exact(
        lambda name: build_gemm(blas_impl, name, gpu), f"mm_{blas_impl.lower()}", base, "gpu" if gpu else "cpu"
    )


def test_cpp_ternary_scalar_inline():
    code = code_for(build_ternary, "tern_codegen")
    assert "arr[arr_idx(" in code and "arr2[arr2_idx(" in code and "double _inp =" not in code
    assert_bit_exact(build_ternary, "tern", dict(arr=np.arange(8, dtype=np.float64) + 1.0, arr2=np.zeros(8)))


def test_cpp_body_with_comment_keeps_connectors():
    """A C++ body with a comment keeps its connectors."""
    code = code_for(lambda name: build_ternary(name, " // keep _inp"), "tern_comment")
    assert "_inp" in code and "arr[arr_idx(" not in code


def test_cpp_pointer_and_scalar_unit():
    code = code_for(build_ptr_scalar, "ptrscalar_codegen")
    bodies = [line for line in code.splitlines() if "_k" in line and "for" in line]
    assert bodies, "tasklet body not found"
    assert "s[s_idx(" in bodies[0] and "src[_k]" in bodies[0] and "dst[_k]" in bodies[0], bodies[0]
    assert "src_idx" not in code and "dst_idx" not in code
    assert "double* _src" not in code and "double *_src" not in code and "double _scal" not in code
    base = dict(src=np.arange(4, dtype=np.float64) + 1.0, dst=np.zeros(4), s=np.array([10.0]))
    assert_bit_exact(build_ptr_scalar, "ptrscalar", base)


def test_offset_pointer_connector_is_parenthesized_before_subscript():
    code = code_for(build_offset_ptr, "offsetptr_codegen")
    subscripts = [line.strip() for line in code.splitlines() if "_k]" in line and "*" in line]
    assert subscripts and "(src + 1)[" in subscripts[0] and "(dst + 1)[" in subscripts[0], subscripts
    assert "_src" not in subscripts[0] and "_dst" not in subscripts[0], subscripts
    base = dict(src=np.arange(5, dtype=np.float64) + 1.0, dst=np.zeros(5))
    experimental = assert_bit_exact(build_offset_ptr, "offsetptr", base)[1]
    assert np.array_equal(experimental["dst"], [0.0, 4.0, 6.0, 8.0, 10.0])


def test_fill_pointer_connector():
    code = code_for(build_fill, "fill_codegen")
    calls = [line.strip() for line in code.splitlines() if line.strip().startswith("std::fill_n(")]
    assert calls and re.search(r"std::fill_n\(\s*out\b", calls[0]) and "_idx(" not in calls[0], calls
    assert FillLibraryNode.OUTPUT_CONNECTOR_NAME not in calls[0], calls
    experimental = assert_bit_exact(build_fill, "fill", dict(out=np.arange(8, dtype=np.float64) + 1.0))[1]
    assert np.array_equal(experimental["out"], np.zeros(8))


def defined_index_functions(code):
    names = set()
    for line in code.splitlines():
        if "constexpr" in line:
            names.update(re.findall(r"(\w+_idx)\s*\(", line))
    return names


def called_index_functions(code):
    names = set()
    for line in code.splitlines():
        if "constexpr" in line or line.lstrip().startswith("#"):
            continue
        names.update(re.findall(r"\b(\w+_idx)\b", line))
    return names


def test_index_functions_defined_in_every_file():
    """Every ``<array>_idx`` a file calls is defined in that file."""
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not available (no CUDA backend for the .cu file)")
    try:
        with use_implementation(EXPERIMENTAL):
            programs = build_mixed_cpu_gpu("idx_mixed").generate_code()
    except (CompilationError, CompilerConfigurationError) as e:
        pytest.skip("mixed CPU+GPU codegen unavailable: %s" % e)
    for prog in programs:
        code = prog.clean_code
        missing = called_index_functions(code) - defined_index_functions(code)
        assert not missing, "file %r calls undefined index functions %s" % (prog.title, missing)


def test_gemm_pure_naive():
    if "pure" not in blas.Gemm.implementations:
        pytest.skip("pure Gemm implementation not registered")
    gemm_equiv("pure")


def test_gemm_openblas_pointers():
    if "OpenBLAS" not in blas.Gemm.implementations:
        pytest.skip("OpenBLAS Gemm implementation not registered")
    code = code_for(lambda name: build_gemm("OpenBLAS", name), "mm_ob_codegen")
    calls = [l.strip() for l in code.splitlines() if "cblas_dgemm" in l]
    assert calls, "no cblas_dgemm call emitted"
    call = calls[0]
    assert "_idx(" not in call, "pointer connector wrongly turned into single-element index: %s" % call
    for conn in ("_a", "_b", "_c"):
        assert not re.search(r"\b%s\b" % conn, call), "connector %s not inlined into base pointer: %s" % (conn, call)
    assert re.search(r"\bA\b", call) and re.search(r"\bB\b", call) and re.search(r"\bC\b", call), call

    if ctypes.util.find_library("openblas") is None and ctypes.util.find_library("blas") is None:
        pytest.skip("OpenBLAS/BLAS runtime library not found for linking")
    try:
        gemm_equiv("OpenBLAS")
    except (CompilationError, CompilerConfigurationError) as e:
        pytest.skip("OpenBLAS build/link unavailable: %s" % e)


def test_gemm_cublas_gpu():
    if shutil.which("nvcc") is None:
        pytest.skip("nvcc not available")
    if "cuBLAS" not in blas.Gemm.implementations:
        pytest.skip("cuBLAS Gemm implementation not registered")
    try:
        with use_implementation(EXPERIMENTAL):
            sdfg = build_gemm("cuBLAS", "mm_cub_codegen", gpu=True)
            code = generated_code(sdfg)
    except (CompilationError, CompilerConfigurationError) as e:
        pytest.skip("cuBLAS codegen unavailable: %s" % e)
    match = re.search(r"cublas\w*[Gg]emm\w*\([^;]*\);", code, re.DOTALL)
    assert match, "no cublas gemm call emitted"
    call = match.group(0)
    assert "_idx(" not in call, "pointer connector wrongly turned into single-element index: %s" % call
    for conn in ("_a", "_b", "_c"):
        assert not re.search(r"\b%s\b" % conn, call), "connector %s not inlined into base pointer: %s" % (conn, call)
    # The offloaders name a device copy ``A_gpu`` or ``gpu_A``
    for operand in ("A", "B", "C"):
        copies = [n for n in sdfg.arrays if n != operand and n.replace("_gpu", "").replace("gpu_", "") == operand]
        assert copies, f"no device copy of {operand} in {list(sdfg.arrays)}"
        assert any(re.search(r"\b%s\b" % re.escape(c), call) for c in copies), (operand, copies, call)

    if shutil.which("nvidia-smi") is None:
        pytest.skip("no GPU device (nvidia-smi missing)")
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        pytest.skip("no GPU device (CUDA_VISIBLE_DEVICES is empty)")
    try:
        gemm_equiv("cuBLAS", gpu=True)
    except (CompilationError, CompilerConfigurationError, RuntimeError) as e:
        pytest.skip("cuBLAS build/run unavailable: %s" % e)


if __name__ == "__main__":
    test_cpp_ternary_scalar_inline()
    test_cpp_body_with_comment_keeps_connectors()
    test_cpp_pointer_and_scalar_unit()
    test_fill_pointer_connector()
    test_index_functions_defined_in_every_file()
    test_gemm_pure_naive()
    test_gemm_openblas_pointers()
    test_gemm_cublas_gpu()
    test_offset_pointer_connector_is_parenthesized_before_subscript()
