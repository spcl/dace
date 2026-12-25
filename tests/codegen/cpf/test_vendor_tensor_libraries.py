# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPF lowers tensor operations to their libraries on the host, named on ``Rendering.libraries``: contractions to
TBLIS, the small products finalize inlines to LIBXSMM. Transposes take DaCe's own kernel (``dace::ttranspose``), no
library: a C++ unit carries the header's definition, a C unit its typed C spelling. A C unit calls LIBXSMM through a
C spelling of DaCe's ``SmallGemm`` wrapper.

A C unit includes TBLIS where this machine's TBLIS headers compile as strict C (:func:`~dace.codegen.cpf.c_unit_includes`;
a runtime locking with POSIX spinlocks does not); otherwise an ``Einsum`` keeps ``specialize`` and a ``TensorDot``
takes TTGT's BLAS GEMM.
"""

import numpy as np
import pytest

import dace
from dace.codegen.cpf import c_unit_includes, render
from dace.libraries.blas.environments.libxsmm import LIBXSMM
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.blas.nodes.gemm import Gemm
from dace.libraries.linalg.environments.tblis import TBLIS
from dace.libraries.linalg.nodes.ttranspose import TensorTranspose
from tests.codegen.cpf.conftest import build_standalone, call_standalone

N = dace.symbol("N")
SIZE = 40


def stacked_accumulation(name: str) -> dace.SDFG:
    """``acc[j] += sum_s q[s, j] * t[j]``: the Einsum the scalar contraction row lifts a stacked accumulation to."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("q", [6, N], dace.float64)
    sdfg.add_array("t", [N], dace.float64)
    sdfg.add_array("acc", [N], dace.float64)
    state = sdfg.add_state()
    node = Einsum("stacked")
    node.einsum_str = "sj,j->j"
    node.beta = 1.0
    for conn in ("_ein0", "_ein1"):
        node.add_in_connector(conn)
    node.add_out_connector("_out")
    state.add_node(node)
    state.add_edge(state.add_read("q"), None, node, "_ein0", dace.Memlet("q[0:6, 0:N]"))
    state.add_edge(state.add_read("t"), None, node, "_ein1", dace.Memlet("t[0:N]"))
    state.add_edge(node, "_out", state.add_write("acc"), None, dace.Memlet("acc[0:N]"))
    return sdfg


@dace.program
def contract_two_axes(a: dace.float64[N, 6, 5], b: dace.float64[6, 5, N], c: dace.float64[N, N]):
    c[:] = np.tensordot(a, b, axes=([1, 2], [0, 1]))


def run(rendering, sdfg: dace.SDFG, arguments: dict, language: str) -> None:
    library = build_standalone(rendering.code, sdfg.name, language=language)
    call_standalone(library, rendering.sdfg, arguments, rendering.arguments)


@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_stacked_accumulation_renders_as_tblis_where_the_unit_can_include_it(language: str):
    # Reproducer: the einsum rendered as a collapsed OpenMP map with an atomic add into acc[j] per term
    if not TBLIS.is_installed():
        pytest.skip("TBLIS is not installed here; the ault judge image has it")
    sdfg = stacked_accumulation(f"cpf_stacked_{'c' if language == 'c' else 'cpp'}")
    rendering = render(sdfg, language=language)
    if language == "c++" or c_unit_includes("TBLIS"):
        assert "tblis_tensor_mult(" in rendering.code and "omp atomic" not in rendering.code, rendering.code
        assert "tblis" in rendering.libraries and "-ltblis" in rendering.link
    else:
        assert "tblis_tensor" not in rendering.code and rendering.libraries == ()
    rng = np.random.default_rng(0)
    q, t, acc = rng.random((6, SIZE)), rng.random(SIZE), rng.random(SIZE)
    arguments = {"q": q, "t": t, "acc": acc.copy(), "N": SIZE}
    run(rendering, sdfg, arguments, language)
    np.testing.assert_allclose(arguments["acc"], acc + (q * t).sum(axis=0), rtol=1e-12)


@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_tensordot_renders_as_tblis_or_else_a_blas_gemm(language: str):
    if not TBLIS.is_installed():
        pytest.skip("TBLIS is not installed here; the ault judge image has it")
    sdfg = contract_two_axes.to_sdfg(simplify=True)
    sdfg.name = f"cpf_tensordot_{'c' if language == 'c' else 'cpp'}"
    rendering = render(sdfg, language=language)
    tblis = language == "c++" or c_unit_includes("TBLIS")
    call, family = ("tblis_tensor_mult(", "tblis") if tblis else ("cblas_dgemm(", "blas")
    assert call in rendering.code, rendering.code
    assert family in rendering.libraries, rendering.libraries
    rng = np.random.default_rng(1)
    a, b = rng.random((SIZE, 6, 5)), rng.random((6, 5, SIZE))
    arguments = {"a": a, "b": b, "c": np.zeros((SIZE, SIZE)), "N": SIZE}
    run(rendering, sdfg, arguments, language)
    np.testing.assert_allclose(arguments["c"], np.tensordot(a, b, axes=([1, 2], [0, 1])), rtol=1e-12)


def integer_contraction(dtype: dace.typeclass, name: str) -> dace.SDFG:
    @dace.program
    def contract(a: dtype[N, 6, 5], b: dtype[6, 5, N], c: dtype[N, N]):
        c[:] = np.tensordot(a, b, axes=([1, 2], [0, 1]))

    sdfg = contract.to_sdfg(simplify=True)
    sdfg.name = name
    return sdfg


@pytest.mark.parametrize("language", ["c++", "c"])
def test_an_integer_tensordot_renders_without_blas(language: str):
    # Reproducer: TTGT went ahead of the loops for every TensorDot and raised "Type int32 not supported in BLAS
    # operations" (comet_int4_gemm)
    sdfg = integer_contraction(dace.int32, f"cpf_tensordot_int_{'c' if language == 'c' else 'cpp'}")
    rendering = render(sdfg, language=language)
    assert "blas" not in rendering.libraries, rendering.libraries
    rng = np.random.default_rng(2)
    a, b = rng.integers(-3, 4, (SIZE, 6, 5), dtype=np.int32), rng.integers(-3, 4, (6, 5, SIZE), dtype=np.int32)
    arguments = {"a": a, "b": b, "c": np.zeros((SIZE, SIZE), np.int32), "N": SIZE}
    run(rendering, sdfg, arguments, language)
    np.testing.assert_array_equal(arguments["c"], np.tensordot(a, b, axes=([1, 2], [0, 1])))


@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_boolean_tensordot_renders_without_blas(language: str):
    # Reproducer: the same TypeError for bool operands (dist_moe_router)
    rendering = render(
        integer_contraction(dace.bool_, f"cpf_tensordot_bool_{'c' if language == 'c' else 'cpp'}"), language=language
    )
    assert "blas" not in rendering.libraries, rendering.libraries


@dace.program
def transpose_matrix(a: dace.float64[N, 24], b: dace.float64[24, N]):
    b[:] = np.transpose(a)


@dace.program
def permute_tensor(a: dace.float64[N, 6, 5], b: dace.float64[5, N, 6]):
    b[:] = np.transpose(a, (2, 0, 1))


@dace.program
def complex_permute(a: dace.complex128[N, 6, 5], b: dace.complex128[5, N, 6]):
    b[:] = np.transpose(a, (2, 0, 1))


@pytest.mark.parametrize("program", [transpose_matrix, permute_tensor, complex_permute])
@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_transpose_renders_as_dace_ttranspose(program, language: str):
    # Reproducer: HPTT transposes ran 1.1-1.6x the loops at L (chebyshev_filter_subspace, max_filter, quatrex_rgf)
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = f"cpf_{program.name}_{'c' if language == 'c' else 'cpp'}"
    rendering = render(sdfg, language=language)
    element = "complex128" if program is complex_permute else "float64"
    call = f"cpf_ttranspose_{element}(" if language == "c" else "ttranspose<"
    assert call in rendering.code and rendering.libraries == (), rendering.code
    assert "omatcopy" not in rendering.code and "Hptt" not in rendering.code
    rng = np.random.default_rng(2)
    a = rng.random((SIZE, *sdfg.arrays["a"].shape[1:]))
    a = a + 1j * rng.random(a.shape) if program is complex_permute else a
    want = np.transpose(a) if program is transpose_matrix else np.transpose(a, (2, 0, 1))
    arguments = {"a": a, "b": np.zeros(want.shape, a.dtype), "N": SIZE}
    run(rendering, sdfg, arguments, language)
    np.testing.assert_array_equal(arguments["b"], want)


@dace.program
def small_product(a: dace.float64[4, 5], b: dace.float64[5, 3], c: dace.float64[4, 3]):
    c[:] = a @ b


@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_small_product_finalize_inlines_renders_as_libxsmm(language: str):
    # Reproducer: a C form kept the inlined loops, DaCe's LIBXSMM wrapper being C++
    if not LIBXSMM.is_installed():
        pytest.skip("LIBXSMM is not installed here; the ault judge image has it")
    sdfg = small_product.to_sdfg(simplify=True)
    sdfg.expand_library_nodes(recursive=False)  # MatMul -> Gemm
    sdfg.name = f"cpf_small_product_{'c' if language == 'c' else 'cpp'}"
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, Gemm):
            node.implementation = "rowwise"
    rendering = render(sdfg, language=language)
    assert "libxsmm" in rendering.libraries, rendering.libraries
    call = "SmallGemm<double>" if language == "c++" else "cpf_small_dgemm_run("
    assert call in rendering.code, rendering.code
    rng = np.random.default_rng(3)
    a, b = rng.random((4, 5)), rng.random((5, 3))
    arguments = {"a": a, "b": b, "c": np.zeros((4, 3))}
    run(rendering, sdfg, arguments, language)
    np.testing.assert_allclose(arguments["c"], a @ b, rtol=1e-12)


def in_parallel_map(name: str, node: dace.nodes.LibraryNode, implementation: str) -> dace.SDFG:
    """``out[b] = node(inp[b], ...)`` for every ``b`` of a parallel map, the node pinned to ``implementation`` as
    finalize pins a library node inside a parallel region."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [N, 4, 5], dace.float64)
    sdfg.add_array("x", [N, 5, 3], dace.float64)
    out_shape = [N, 5, 4] if isinstance(node, TensorTranspose) else [N, 4, 3]
    sdfg.add_array("c", out_shape, dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("batch", {"b": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    node.implementation = implementation
    state.add_node(node)
    if isinstance(node, TensorTranspose):
        state.add_memlet_path(
            state.add_read("a"), entry, node, dst_conn="_inp_tensor", memlet=dace.Memlet("a[b, 0:4, 0:5]")
        )
        state.add_memlet_path(
            node, exit_node, state.add_write("c"), src_conn="_out_tensor", memlet=dace.Memlet("c[b, 0:5, 0:4]")
        )
    else:
        state.add_memlet_path(state.add_read("a"), entry, node, dst_conn="_a", memlet=dace.Memlet("a[b, 0:4, 0:5]"))
        state.add_memlet_path(state.add_read("x"), entry, node, dst_conn="_b", memlet=dace.Memlet("x[b, 0:5, 0:3]"))
        state.add_memlet_path(
            node, exit_node, state.add_write("c"), src_conn="_c", memlet=dace.Memlet("c[b, 0:4, 0:3]")
        )
    return sdfg


@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_transpose_finalize_keeps_in_thread_stays_in_thread_inside_a_parallel_map(language: str):
    # Reproducer: offering HPTT took finalize's in-thread transpose to an HPTT plan per iteration
    unit = "c" if language == "c" else "cpp"
    sdfg = in_parallel_map(f"cpf_transpose_in_map_{unit}", TensorTranspose("t", axes=[0, 2, 1]), "sequential")
    rendering = render(sdfg, language=language)
    assert "TensorTranspose(" not in rendering.code and rendering.libraries == (), rendering.code
    assert ("cpf_ttranspose_float64(" if language == "c" else "ttranspose<") in rendering.code, rendering.code
    rng = np.random.default_rng(4)
    a = rng.random((SIZE, 4, 5))
    arguments = {"a": a, "x": np.zeros((SIZE, 5, 3)), "c": np.zeros((SIZE, 5, 4)), "N": SIZE}
    run(rendering, sdfg, arguments, language)
    np.testing.assert_array_equal(arguments["c"], np.swapaxes(a, 1, 2))


@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_product_finalize_gave_libxsmm_inside_a_parallel_map_keeps_it(language: str):
    if not LIBXSMM.is_installed():
        pytest.skip("LIBXSMM is not installed here; the ault judge image has it")
    sdfg = in_parallel_map(
        f"cpf_gemm_in_map_{'c' if language == 'c' else 'cpp'}", Gemm("g", alpha=1.0, beta=0.0), "LIBXSMM"
    )
    rendering = render(sdfg, language=language)
    call = "SmallGemm<double>" if language == "c++" else "cpf_small_dgemm_run("
    assert call in rendering.code and "libxsmm" in rendering.libraries, rendering.code
    rng = np.random.default_rng(5)
    a, x = rng.random((SIZE, 4, 5)), rng.random((SIZE, 5, 3))
    arguments = {"a": a, "x": x, "c": np.zeros((SIZE, 4, 3)), "N": SIZE}
    run(rendering, sdfg, arguments, language)
    np.testing.assert_allclose(arguments["c"], a @ x, rtol=1e-12)


if __name__ == "__main__":
    for lang in ("c++", "c"):
        test_a_stacked_accumulation_renders_as_tblis_where_the_unit_can_include_it(lang)
        test_a_tensordot_renders_as_tblis_or_else_a_blas_gemm(lang)
        test_an_integer_tensordot_renders_without_blas(lang)
        test_a_boolean_tensordot_renders_without_blas(lang)
        for prog in (transpose_matrix, permute_tensor, complex_permute):
            test_a_transpose_renders_as_dace_ttranspose(prog, lang)
        test_a_small_product_finalize_inlines_renders_as_libxsmm(lang)
    for lang in ("c++", "c"):
        test_a_transpose_finalize_keeps_in_thread_stays_in_thread_inside_a_parallel_map(lang)
    for lang in ("c++", "c"):
        test_a_product_finalize_gave_libxsmm_inside_a_parallel_map_keeps_it(lang)
