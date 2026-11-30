# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""CPF lowers tensor contractions to a tensor library, TBLIS on the host, named on ``Rendering.libraries``.

A C unit includes TBLIS where this machine's TBLIS headers compile as strict C (:func:`~dace.codegen.cpf.c_unit_includes`;
a runtime locking with POSIX spinlocks does not); otherwise an ``Einsum`` keeps ``specialize`` and a ``TensorDot``
takes TTGT's BLAS GEMM.
"""

import numpy as np
import pytest

import dace
from dace.codegen.cpf import c_unit_includes, render
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.linalg.environments.tblis import TBLIS
from tests.codegen.cpf.conftest import build_standalone, call_standalone

N = dace.symbol("N")
SIZE = 40


def stacked_accumulation(name: str) -> dace.SDFG:
    """``acc[j] += sum_s q[s, j] * t[j]``: the Einsum ``loop_to_einsum`` lifts a stacked accumulation to."""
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


if __name__ == "__main__":
    for lang in ("c++", "c"):
        test_a_stacked_accumulation_renders_as_tblis_where_the_unit_can_include_it(lang)
        test_a_tensordot_renders_as_tblis_or_else_a_blas_gemm(lang)
