# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CPF picks the library-node implementation a standalone unit can compile -- not the one named "pure".

The distinction matters twice. It is too NARROW to say "pure": a copy node's ``Auto`` selects one
``std::memcpy`` for a contiguous transfer that runs once and a parallel map past the size where the
map earns its overhead, and pinning ``MappedTasklet`` spent an element-wise loop on every copy. It
is too WIDE to say "declares no environment": ``Reduce``'s ``OpenMP`` declares none and lowers onto
``dace::reduce``, ``FindFirst``'s onto ``dace::find_first_index``, and ``Scan``'s only
environment-free spellings are the CUDA ones -- symbols a unit with no include path cannot resolve.

So the selection is an allowlist that has been checked, and these tests hold both edges of it.
"""

import unittest.mock

import numpy as np
import pytest

import dace
from dace.codegen import cpf
from dace.codegen.cpf import RENDERABLE_IMPLEMENTATIONS, render
from dace.libraries.blas.environments.libxsmm import LIBXSMM
from dace.libraries.standard.helper import is_parallel_cpu_transfer_size
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.copy.select import select_copy_implementation
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from tests.codegen.cpf.conftest import build_standalone, call_standalone

N = 64


@dace.program
def copy_then_scale(a: dace.float64[N], b: dace.float64[N]):
    t = np.copy(a)
    b[:] = t * 2.0


def prepared_sdfg():
    """``copy_then_scale`` with its implicit copies lifted, unsimplified so they survive."""
    sdfg = copy_then_scale.to_sdfg(simplify=False)
    InsertExplicitCopies().apply_pass(sdfg, {})
    return sdfg


def test_a_small_constant_copy_renders_as_one_memcpy():
    sdfg = prepared_sdfg()
    copies = [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, CopyLibraryNode)]
    assert copies, "the fixture is meant to carry copy library nodes for CPF to choose an expansion for"
    # Left at the node's default, so CPF's choice -- not the fixture's -- is what is under test.
    assert all(node.implementation is None for node, _ in copies)
    assert all(select_copy_implementation(node, state) == "MemcpyCPU" for node, state in copies)

    code = render(sdfg, language="c++").code
    assert "memcpy" in code
    # The one branch of Auto that would name a runtime template. It needs a GPU_Shared endpoint,
    # which prepare() has already refused, so reaching it here would mean that guard had moved.
    assert "CopyND" not in code


@pytest.mark.parametrize(
    "elements",
    [
        dace.symbol("N"),
        dace.symbol("N") * dace.symbol("N"),
        1 << 20,
    ],
)
def test_a_large_or_unknown_copy_stays_a_parallel_map(elements):
    """The half that matters at benchmark sizes, and the reason Auto is preferred over a fixed name.

    A single ``memcpy`` is one thread. Past ``parallel_transfer_min_elements`` the mapped form wins
    because it is a PARALLEL map, so the threshold has to route large copies away from the libc
    call -- and a symbolic size, which is every copy in a kernel with a runtime extent, must be
    ASSUMED large rather than treated as unknown-therefore-small.
    """
    assert is_parallel_cpu_transfer_size(elements, dace.symbolic.Facts.none())


def test_a_small_constant_copy_is_the_only_one_that_takes_the_single_call():
    threshold = int(dace.Config.get("compiler", "cpu", "parallel_transfer_min_elements"))
    assert not is_parallel_cpu_transfer_size(threshold - 1, dace.symbolic.Facts.none())
    assert is_parallel_cpu_transfer_size(threshold, dace.symbolic.Facts.none())


@pytest.mark.parametrize("implementation", ["CPU", "vectorized", "Auto", "GPUAuto", "CUDA", "PBLAS"])
def test_implementations_that_lower_onto_a_runtime_are_not_selectable(implementation):
    """Named one by one rather than filtered on ``environments``, which reports none for all of these."""
    assert implementation not in RENDERABLE_IMPLEMENTATIONS


M = dace.symbol("M")


@dace.program
def product(a: dace.float64[M, M], b: dace.float64[M, M], c: dace.float64[M, M]):
    c[:] = a @ b


def product_sdfg(pinned: str | None) -> dace.SDFG:
    """``product`` with its matmul specialized into a GEMM node, pinned to ``pinned`` when given."""
    sdfg = product.to_sdfg(simplify=True)
    sdfg.expand_library_nodes(recursive=False)
    (gemm,) = [n for n, owner in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.LibraryNode)]
    if pinned is not None:
        gemm.implementation = pinned
        gemm.auto_select_implementation = False
    return sdfg


# Reproducer: CPF keeps a library node's implementation when it was chosen deliberately (auto_select_imp... (98482ac25a)
def test_an_unpinned_product_renders_as_the_host_blas_call():
    assert "cblas_dgemm" in render(product_sdfg(None)).code


# Reproducer: CPF keeps a library node's implementation when it was chosen deliberately (auto_select_imp... (98482ac25a)
def test_a_product_pinned_to_its_pure_expansion_keeps_it_and_renders_as_loops():
    code = render(product_sdfg("pure")).code

    assert "cblas_dgemm" not in code
    assert "for (" in code


# Reproducer: lulesh rendered its batches of 4x8 products as one cblas_dgemm per element although finalize chose rowwise
def test_a_batch_of_small_products_finalize_chose_inline_renders_without_a_blas_call_per_element():
    from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
    from dace.transformation.passes.finalize.finalize import canonicalize_set_fast_implementations

    @dace.program
    def corner_products(gam: dace.float64[M, 4, 8], xd: dace.float64[M, 8, 1], out: dace.float64[M, 4, 1]):
        out[:] = gam @ xd

    sdfg = corner_products.to_sdfg()
    canonicalize_set_fast_implementations(sdfg, dace.DeviceType.CPU)
    # A LIBXSMM kernel per product where LIBXSMM is installed (cp2k_trs4's small blocks), else inline
    chosen = "LIBXSMM" if LIBXSMM.is_installed() else "rowwise"
    assert [n.implementation for n, _ in sdfg.all_nodes_recursive() if isinstance(n, BatchedMatMul)] == [chosen]

    # The bench saves the finalized SDFG and renders it from the file
    reloaded = dace.SDFG.from_json(sdfg.to_json())
    code = render(reloaded).code
    if LIBXSMM.is_installed():
        # A C++ unit hands the inlined products to LIBXSMM's generated kernel, one per element; the only BLAS call is
        # the wrapper's fallback for shapes LIBXSMM does not generate
        assert "SmallGemm<double>" in code and code.count("cblas_dgemm(") == 1, code
    else:
        assert "cblas_dgemm" not in code


# Reproducer: finalize gives a small batch LIBXSMM first; a unit that cannot call it must not fall to BLAS per element
@pytest.mark.parametrize("language", ["c++", "c"])
def test_a_small_batch_given_libxsmm_in_a_unit_without_it_renders_inline(language: str):
    from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
    from dace.transformation.passes.finalize.finalize import canonicalize_set_fast_implementations

    @dace.program
    def corner_products(gam: dace.float64[M, 4, 8], xd: dace.float64[M, 8, 1], out: dace.float64[M, 4, 1]):
        out[:] = gam @ xd

    sdfg = corner_products.to_sdfg()
    sdfg.name = f"cpf_batch_without_libxsmm_{'c' if language == 'c' else 'cpp'}"
    canonicalize_set_fast_implementations(sdfg, dace.DeviceType.CPU)
    # What finalize chooses where LIBXSMM is installed
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, BatchedMatMul):
            node.implementation = "LIBXSMM"
    with unittest.mock.patch.object(LIBXSMM, "is_installed", return_value=False):
        cpf.host_vendor_implementations.cache_clear()
        try:
            rendering = render(sdfg, language=language)
        finally:
            cpf.host_vendor_implementations.cache_clear()
    assert "cblas_dgemm" not in rendering.code and "libxsmm" not in rendering.libraries, rendering.code
    rng = np.random.default_rng(6)
    gam, xd = rng.random((9, 4, 8)), rng.random((9, 8, 1))
    library = build_standalone(rendering.code, sdfg.name, language=language)
    arguments = {"gam": gam, "xd": xd, "out": np.zeros((9, 4, 1)), "M": 9}
    call_standalone(library, rendering.sdfg, arguments, rendering.arguments)
    np.testing.assert_allclose(arguments["out"], gam @ xd, rtol=1e-12)


if __name__ == "__main__":
    test_a_batch_of_small_products_finalize_chose_inline_renders_without_a_blas_call_per_element()
    for lang in ("c++", "c"):
        test_a_small_batch_given_libxsmm_in_a_unit_without_it_renders_inline(lang)
    test_a_small_constant_copy_renders_as_one_memcpy()
    test_an_unpinned_product_renders_as_the_host_blas_call()
    test_a_product_pinned_to_its_pure_expansion_keeps_it_and_renders_as_loops()
