# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``SYMMETRIC_LAST_TWO_AXES``: a pair index table with ``T[..., p, q] == T[..., q, p]`` (QE's ``ijtoh``). A sum over
``(i, j)`` that reads ``X[T[j, i], g]`` folds onto ``j >= i``: declared, in place; undeclared, behind one entry check
of the table; a table that is not symmetric takes the original loops."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import ConditionalBlock, LoopRegion
from dace.symbolic import InconsistentAssumptionsError, Premise, PremiseKind
from dace.transformation.passes.canonicalize import pipeline
from dace.transformation.passes.canonicalize.options import canonicalize_options

N = dace.symbol("N")
G = dace.symbol("G")
P = dace.symbol("P")
SYMMETRIC = Premise(PremiseKind.SYMMETRIC_LAST_TWO_AXES)


def bilinear(
    Q: dace.complex128[P, G], T: dace.int64[N, N], b: dace.complex128[N], c: dace.complex128[N], out: dace.complex128[G]
):
    for g in range(G):
        acc = 0j
        for i in range(N):
            a = 0j
            for j in range(N):
                a = a + Q[T[j, i], g] * c[j]
            acc = acc + a * np.conj(b[i])
        out[g] = acc


def bilinear_reference(Q, T, b, c):
    n = T.shape[0]
    return np.array(
        [sum(Q[T[j, i], g] * c[j] * np.conj(b[i]) for i in range(n) for j in range(n)) for g in range(Q.shape[1])]
    )


def contraction(
    Q: dace.complex128[P, G], T: dace.int64[N, N], c: dace.complex128[N], w: dace.complex128[G], out: dace.complex128[N]
):
    for i in range(N):
        acc = 0j
        for g in range(G):
            a = 0j
            for j in range(N):
                a = a + c[j] * np.conj(Q[T[j, i], g])
            acc = acc + np.conj(w[g]) * a
        out[i] = out[i] + acc


def contraction_reference(Q, T, c, w, out):
    n = T.shape[0]
    return out + np.array(
        [
            sum(np.conj(w[g]) * c[j] * np.conj(Q[T[j, i], g]) for g in range(Q.shape[1]) for j in range(n))
            for i in range(n)
        ]
    )


def varying(Q: dace.complex128[P, G], T: dace.int64[N, N], c: dace.complex128[N, G], out: dace.complex128[G]):
    for g in range(G):
        acc = 0j
        for i in range(N):
            a = 0j
            for j in range(N):
                a = a + Q[T[j, i], g] * c[j, g]
            acc = acc + a
        out[g] = acc


def packed(n: int, symmetric: bool = True) -> np.ndarray:
    """QE's packed pair index of ``n`` channels; broken, one entry points at the diagonal row instead."""
    table = np.zeros((n, n), dtype=np.int64)
    row = 0
    for i in range(n):
        for j in range(i, n):
            table[i, j] = table[j, i] = row
            row += 1
    if not symmetric:
        table[0, 1] = table[0, 0]
    return table


def ingested(function, facts: dict, guards: bool) -> dace.SDFG:
    sdfg = dace.program(facts=facts)(function).to_sdfg(simplify=True)
    with canonicalize_options(guards=guards):
        for stage in pipeline.ingest("cpu"):
            stage[1].apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


def folded_loops(sdfg: dace.SDFG) -> list[LoopRegion]:
    return [
        r
        for r in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(r, LoopRegion) and "symmetric in its last two axes" in (r.specialization_hint or "")
    ]


def data(n: int = 5, g: int = 7, symmetric: bool = True) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    rows = n * (n + 1) // 2
    return {
        "Q": rng.standard_normal((rows, g)) + 1j * rng.standard_normal((rows, g)),
        "T": packed(n, symmetric),
        "b": rng.standard_normal(n) + 1j * rng.standard_normal(n),
        "c": rng.standard_normal(n) + 1j * rng.standard_normal(n),
        "w": rng.standard_normal(g) + 1j * rng.standard_normal(g),
    }


def test_a_symmetric_fact_needs_two_equal_last_axes_and_serializes():
    sdfg = dace.program(facts={"T": [SYMMETRIC]})(bilinear).to_sdfg(simplify=True)
    assert sdfg.data_assumptions("T") == (SYMMETRIC,)
    assert dace.SDFG.from_json(sdfg.to_json()).data_assumptions("T") == (SYMMETRIC,)
    assert SYMMETRIC.text("T") == "T symmetric in its last two axes"
    with pytest.raises(InconsistentAssumptionsError):
        sdfg.add_data_assumption("b", SYMMETRIC)
    sdfg.add_array("R", [3, 4], dace.int64)
    with pytest.raises(InconsistentAssumptionsError):
        sdfg.add_data_assumption("R", SYMMETRIC)


def test_a_declared_symmetric_table_folds_the_bilinear_pair_sum():
    sdfg = ingested(bilinear, {"T": [SYMMETRIC]}, guards=False)
    assert folded_loops(sdfg)
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks())
    values = data()
    out = np.zeros(values["Q"].shape[1], dtype=np.complex128)
    sdfg(Q=values["Q"], T=values["T"], b=values["b"], c=values["c"], out=out, N=5, G=7, P=15)
    assert np.allclose(out, bilinear_reference(values["Q"], values["T"], values["b"], values["c"]), rtol=1e-12)


def test_a_declared_symmetric_table_folds_the_contraction_over_g():
    sdfg = ingested(contraction, {"T": [SYMMETRIC]}, guards=False)
    assert folded_loops(sdfg)
    # The pairs stay a rectangle masked to j >= i, so CPU specialization can collapse both axes
    assert any(isinstance(b, ConditionalBlock) and b.label.endswith("_mask") for b in sdfg.all_control_flow_blocks())
    values = data()
    out = np.ones(5, dtype=np.complex128)
    expected = contraction_reference(values["Q"], values["T"], values["c"], values["w"], out)
    sdfg(Q=values["Q"], T=values["T"], c=values["c"], w=values["w"], out=out, N=5, G=7, P=15)
    assert np.allclose(out, expected, rtol=1e-12)


def test_without_facts_or_guards_nothing_folds():
    sdfg = ingested(bilinear, {}, guards=False)
    assert not folded_loops(sdfg)


def test_a_factor_varying_with_g_does_not_fold():
    sdfg = ingested(varying, {"T": [SYMMETRIC]}, guards=False)
    assert not folded_loops(sdfg)


def test_an_undeclared_table_is_checked_once_and_a_nonsymmetric_one_takes_the_original_loops():
    sdfg = ingested(bilinear, {}, guards=True)
    assert "__symmetric_bad_T" in sdfg.symbols
    assert folded_loops(sdfg)
    versions = [b for b in sdfg.all_control_flow_blocks() if isinstance(b, ConditionalBlock)]
    assert any(
        "__symmetric_bad_T == 0" in entry[0].as_string for b in versions for entry in b.branches if entry[0] is not None
    )
    for symmetric in (True, False):
        values = data(symmetric=symmetric)
        out = np.zeros(values["Q"].shape[1], dtype=np.complex128)
        sdfg(Q=values["Q"], T=values["T"], b=values["b"], c=values["c"], out=out, N=5, G=7, P=15)
        assert np.allclose(out, bilinear_reference(values["Q"], values["T"], values["b"], values["c"]), rtol=1e-12)


if __name__ == "__main__":
    test_a_symmetric_fact_needs_two_equal_last_axes_and_serializes()
    test_a_declared_symmetric_table_folds_the_bilinear_pair_sum()
    test_a_declared_symmetric_table_folds_the_contraction_over_g()
    test_without_facts_or_guards_nothing_folds()
    test_a_factor_varying_with_g_does_not_fold()
    test_an_undeclared_table_is_checked_once_and_a_nonsymmetric_one_takes_the_original_loops()
