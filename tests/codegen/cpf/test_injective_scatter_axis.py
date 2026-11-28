# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A scatter through an index array declared ``INJECTIVE`` is distinct along the axis that loads the index: the CPU
axes split shares that axis out as a plain parallel loop and walks the reduced axes in order inside, without atomics
or private copies (Quantum ESPRESSO ``addusxx_g``, ``rhoc[nl[ig]] += aux[na, ig]``)."""

import numpy as np

import dace
from dace import symbolic
from dace.codegen.cpf import render
from dace.transformation.passes.canonicalize.finalize import finalize_for_target
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from tests.codegen.cpf.conftest import build_standalone, call_standalone

NNR = dace.symbol("NNR", dtype=dace.int64, positive=True)
NGMS = dace.symbol("NGMS", dtype=dace.int64, positive=True)
NAT = dace.symbol("NAT", dtype=dace.int64, positive=True)

FACTS = {"nl": [symbolic.DataFact(symbolic.DataFactKind.INJECTIVE)]}


def g_outer(rhoc: dace.float64[NNR], aux: dace.float64[NAT, NGMS], nl: dace.int64[NGMS]):
    for ig in range(NGMS):
        for na in range(NAT):
            rhoc[nl[ig]] = rhoc[nl[ig]] + aux[na, ig]


def blocked(rhoc: dace.float64[NNR], aux: dace.float64[NAT, NGMS], nl: dace.int64[NGMS], blocksize: dace.int64):
    numblock = (NGMS + blocksize - 1) // blocksize
    for iblock in range(numblock):
        for na in range(NAT):
            for ig in range(iblock * blocksize, min(NGMS, (iblock + 1) * blocksize)):
                rhoc[nl[ig]] = rhoc[nl[ig]] + aux[na, ig]


def shifted(rhoc: dace.float64[NNR], aux: dace.float64[NAT, NGMS], nl: dace.int64[NGMS]):
    for ig in range(NGMS - NAT):
        for na in range(NAT):
            rhoc[nl[ig + na]] = rhoc[nl[ig + na]] + aux[na, ig]


def lowered(function, name: str) -> tuple[dace.SDFG, str]:
    """The CPU CPF of ``function`` with ``nl`` injective."""
    sdfg = dace.program(facts=FACTS)(function).to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, validate=True, validate_all=False, target="cpu")
    finalize_for_target(sdfg, "cpu", validate=True)
    return sdfg, render(sdfg, language="c", check_compiles=False).code


def class_lines(code: str) -> list[str]:
    return [line.strip() for line in code.splitlines() if line.strip().startswith(("// parallel", "// unknown"))]


def check_numbers(sdfg: dace.SDFG, code: str, **scalars) -> None:
    """Build ``code`` and compare it with ``np.add.at`` on a scatter through distinct indices."""
    nnr, ngms, nat = 50, 37, 3
    rng = np.random.default_rng(0)
    nl = rng.permutation(nnr)[:ngms].astype(np.int64)
    aux = rng.random((nat, ngms))
    rhoc = rng.random(nnr)
    expected = rhoc.copy()
    np.add.at(expected, nl, aux.sum(axis=0))
    library = build_standalone(code, sdfg.name, language="c")
    arguments = {"rhoc": rhoc, "aux": aux, "nl": nl, "NNR": nnr, "NGMS": ngms, "NAT": nat, **scalars}
    call_standalone(library, sdfg, arguments)
    assert np.allclose(rhoc, expected)


# Reproducer: CPF built a range-private reduction into rhoc although nl is declared injective (QE addusxx_g, CPF E8)
def test_an_injective_scatter_shares_out_the_axis_that_loads_the_index():
    sdfg, code = lowered(g_outer, "cpf_injective_scatter_g_outer")
    outer, inner = class_lines(code)[:2]
    assert outer.startswith("// parallel -- independent"), outer
    assert inner.startswith("// parallel -- reduction: + into rhoc"), inner
    assert "omp atomic" not in code and "range-private" not in code, code
    check_numbers(sdfg, code)


# Reproducer: CPF kept QE's blocked loop over G-vector blocks a reduction into rhoc although nl is injective (QE addusxx_g, CPF E8)
def test_an_injective_scatter_over_disjoint_blocks_shares_out_the_block_axis():
    """Block ``iblock`` loads ``nl`` at ``[iblock * bs, min(NGMS, (iblock + 1) * bs))``: disjoint across blocks."""
    sdfg, code = lowered(blocked, "cpf_injective_scatter_blocked")
    outer = class_lines(code)[0]
    assert outer.startswith("// parallel -- independent"), outer
    assert "omp atomic" not in code and "range-private" not in code, code
    check_numbers(sdfg, code, blocksize=8)


def test_an_index_that_moves_with_the_reduced_axis_stays_a_reduction():
    """``nl[ig + na]`` hits one element from ``(ig, na)`` and ``(ig + 1, na - 1)``: no axis is distinct."""
    sdfg, code = lowered(shifted, "cpf_injective_scatter_shifted")
    assert not class_lines(code)[0].startswith("// parallel -- independent"), code


if __name__ == "__main__":
    test_an_injective_scatter_shares_out_the_axis_that_loads_the_index()
    test_an_injective_scatter_over_disjoint_blocks_shares_out_the_block_axis()
    test_an_index_that_moves_with_the_reduced_axis_stays_a_reduction()
