# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A scatter through an index array declared ``INJECTIVE`` is distinct along the axis that loads the index: the CPU
axes split shares that axis out as a plain parallel loop and walks the reduced axes in order inside, without atomics
or private copies (Quantum ESPRESSO ``addusxx_g``, ``rhoc[nl[ig]] += aux[na, ig]``)."""

import numpy as np

import dace
from dace import PremiseKind as P
from dace.codegen.cpf import render
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.codegen.cpf.conftest import build_standalone, call_standalone

NNR = dace.symbol("NNR", dtype=dace.int64, positive=True)
NGMS = dace.symbol("NGMS", dtype=dace.int64, positive=True)
NAT = dace.symbol("NAT", dtype=dace.int64, positive=True)
NTYP = dace.symbol("NTYP", dtype=dace.int64, positive=True)
NH = dace.symbol("NH", dtype=dace.int64, positive=True)

FACTS = {"nl": [P.INJECTIVE]}
TWO_TABLES = {"nl": [P.INJECTIVE], "ml": [P.INJECTIVE]}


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


def two_tables(rhoc: dace.float64[NNR], aux: dace.float64[NAT, NGMS], nl: dace.int64[NGMS], ml: dace.int64[NGMS]):
    for ig in range(NGMS):
        for na in range(NAT):
            rhoc[nl[ig]] = rhoc[nl[ig]] + aux[na, ig]
            rhoc[ml[ig]] = rhoc[ml[ig]] + 2 * aux[na, ig]


def shifted(rhoc: dace.float64[NNR], aux: dace.float64[NAT, NGMS], nl: dace.int64[NGMS]):
    for ig in range(NGMS - NAT):
        for na in range(NAT):
            rhoc[nl[ig + na]] = rhoc[nl[ig + na]] + aux[na, ig]


def species_guarded(rhoc: dace.float64[NNR], aux: dace.float64[NAT, NGMS], nl: dace.int64[NGMS], ityp: dace.int64[NAT]):
    for nt in range(NTYP):
        for na in range(NAT):
            if ityp[na] == nt:
                for ig in range(NGMS):
                    rhoc[nl[ig]] = rhoc[nl[ig]] + aux[na, ig]


def species_sums(
    rhoc: dace.complex128[NNR],
    q: dace.complex128[NH, NGMS],
    b: dace.complex128[NAT, NH],
    nl: dace.int64[NGMS],
    ityp: dace.int64[NAT],
    nh_type: dace.int64[NTYP],
    tau: dace.float64[NAT],
):
    phase = np.zeros(NAT, dtype=np.float64)
    for na in range(NAT):
        phase[na] = np.cos(tau[na])
    for nt in range(NTYP):
        for na in range(NAT):
            if ityp[na] != nt:
                continue
            for ig in range(NGMS):
                acc = 0.0 + 0.0j
                for ih in range(nh_type[nt]):
                    acc = acc + q[ih, ig] * b[na, ih]
                rhoc[nl[ig]] = rhoc[nl[ig]] + acc * phase[na]


def species_flagged(
    rhoc: dace.float64[NNR],
    aux: dace.float64[NAT, NGMS],
    nl: dace.int64[NGMS],
    ityp: dace.int64[NAT],
    tvanp: dace.int64[NTYP],
    tau: dace.float64[NAT],
    phase: dace.float64[NAT],
):
    for na in range(NAT):
        phase[na] = np.cos(tau[na])
    for nt in range(NTYP):
        if tvanp[nt]:
            for na in range(NAT):
                if ityp[na] == nt:
                    for ig in range(NGMS):
                        rhoc[nl[ig]] = rhoc[nl[ig]] + aux[na, ig]


def lowered(function, name: str, premises: dict = FACTS) -> tuple[dace.SDFG, str]:
    """The CPU CPF of ``function`` with ``nl`` injective."""
    sdfg = dace.program(premises=premises)(function).to_sdfg(simplify=True)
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


# Reproducer: QE addusxx_g's species/atom/G nest kept a whole-rhoc OpenMP reduction over the atoms although nl is
# injective: the index load sits under the species guard, and the distinct G axis is an inner map of the nest
def test_a_guarded_injective_scatter_in_an_inner_map_is_shared_out_without_a_reduction():
    sdfg, code = lowered(species_guarded, "cpf_injective_scatter_species_guarded")
    lines = class_lines(code)
    assert any(line.startswith("// parallel -- independent") for line in lines), code
    assert "reduction(" not in code and "omp atomic" not in code and "collapse" not in code, code
    nnr, ngms, nat, ntyp = 50, 37, 5, 3
    rng = np.random.default_rng(1)
    nl = rng.permutation(nnr)[:ngms].astype(np.int64)
    ityp = rng.integers(0, ntyp, nat).astype(np.int64)
    aux = rng.random((nat, ngms))
    rhoc = rng.random(nnr)
    expected = rhoc.copy()
    np.add.at(expected, nl, aux.sum(axis=0))
    library = build_standalone(code, sdfg.name, language="c")
    arguments = {"rhoc": rhoc, "aux": aux, "nl": nl, "ityp": ityp, "NNR": nnr, "NGMS": ngms, "NAT": nat, "NTYP": ntyp}
    call_standalone(library, sdfg, arguments)
    assert np.allclose(rhoc, expected)


# Reproducer: QE addusxx_g kept ``reduction(cpf_cadd:rhoc[0:nnr])`` on the shared-out G loop: the species nest sits
# after a producer loop (nl's declared fact did not reach it) and the team ``omp for`` ignored the non-atomic mark
def test_an_injective_scatter_after_a_producer_loop_takes_no_reduction_clause():
    sdfg, code = lowered(species_sums, "cpf_injective_scatter_species_sums")
    assert "reduction(cpf_cadd" not in code and "omp atomic" not in code and "collapse" not in code, code
    nnr, ngms, nat, ntyp, nh = 50, 37, 5, 3, 4
    rng = np.random.default_rng(2)
    nl = rng.permutation(nnr)[:ngms].astype(np.int64)
    ityp = rng.integers(0, ntyp, nat).astype(np.int64)
    nh_type = rng.integers(1, nh + 1, ntyp).astype(np.int64)
    q = rng.random((nh, ngms)) + 1j * rng.random((nh, ngms))
    b = rng.random((nat, nh)) + 1j * rng.random((nat, nh))
    tau = rng.random(nat)
    rhoc = rng.random(nnr) + 1j * rng.random(nnr)
    expected = rhoc.copy()
    for na in range(nat):
        count = nh_type[ityp[na]]
        np.add.at(expected, nl, (b[na, :count] @ q[:count, :]) * np.cos(tau[na]))
    library = build_standalone(code, sdfg.name, language="c")
    arguments = {
        "rhoc": rhoc,
        "q": q,
        "b": b,
        "nl": nl,
        "ityp": ityp,
        "nh_type": nh_type,
        "tau": tau,
        "NNR": nnr,
        "NGMS": ngms,
        "NAT": nat,
        "NTYP": ntyp,
        "NH": nh,
    }
    call_standalone(library, sdfg, arguments)
    assert np.allclose(rhoc, expected)


# Reproducer: the phase loop fused with the species nest along the atoms, which put the G axis inside an atom loop:
# one team per atom, each reading all of ``q`` again (QE addusxx_g, 1.75 times slower)
def test_an_injective_scatter_after_a_producer_loop_keeps_the_index_axis_outermost():
    sdfg, code = lowered(species_sums, "cpf_injective_scatter_index_axis_outermost")
    owners = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and str(node.map.range.size()[0]) == "NGMS"
    ]
    assert len(owners) == 1, code
    entry, state = owners[0]
    assert entry.map.schedule == dace.ScheduleType.CPU_Multicore
    assert state.sdfg is sdfg and state.parent_graph is sdfg and state.entry_node(entry) is None, code


# Reproducer: RangePrivatizeScatterReductions raised KeyError on a caller's map parameter bound into the nest
# (``_loop_it_2 -> _loop_it_0``) when a species flag guards the atom loop
def test_a_flag_guarded_species_scatter_renders_and_matches():
    sdfg, code = lowered(species_flagged, "cpf_injective_scatter_species_flagged")
    nnr, ngms, nat, ntyp = 50, 37, 5, 3
    rng = np.random.default_rng(3)
    nl = rng.permutation(nnr)[:ngms].astype(np.int64)
    ityp = rng.integers(0, ntyp, nat).astype(np.int64)
    tvanp = np.array([1, 0, 1], dtype=np.int64)
    aux = rng.random((nat, ngms))
    rhoc = rng.random(nnr)
    expected = rhoc.copy()
    for na in range(nat):
        if tvanp[ityp[na]]:
            np.add.at(expected, nl, aux[na])
    library = build_standalone(code, sdfg.name, language="c")
    arguments = {
        "rhoc": rhoc,
        "aux": aux,
        "nl": nl,
        "ityp": ityp,
        "tvanp": tvanp,
        "tau": rng.random(nat),
        "phase": np.zeros(nat),
        "NNR": nnr,
        "NGMS": ngms,
        "NAT": nat,
        "NTYP": ntyp,
    }
    call_standalone(library, sdfg, arguments)
    assert np.allclose(rhoc, expected)


def test_an_index_that_moves_with_the_reduced_axis_stays_a_reduction():
    """``nl[ig + na]`` hits one element from ``(ig, na)`` and ``(ig + 1, na - 1)``: no axis is distinct."""
    sdfg, code = lowered(shifted, "cpf_injective_scatter_shifted")
    # A reduction folds into copies per thread; a distinct axis would write rhoc in place
    assert "rhoc_thread_private" in code and "rhoc_range_private" in code, code


# Reproducer: each table is distinct, so ``ig`` was shared out without atomics, but ``nl[3]`` and ``ml[7]`` may be the
# same element: 30 of 30 runs with 8 threads lost updates.
def test_scatters_through_two_injective_tables_stay_atomic():
    sdfg, unused_code = lowered(two_tables, "cpf_injective_scatter_two_tables", TWO_TABLES)
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert "omp parallel" in code
    assert "atomic" in code or "private" in code, code


if __name__ == "__main__":
    test_an_injective_scatter_shares_out_the_axis_that_loads_the_index()
    test_an_injective_scatter_over_disjoint_blocks_shares_out_the_block_axis()
    test_a_guarded_injective_scatter_in_an_inner_map_is_shared_out_without_a_reduction()
    test_an_injective_scatter_after_a_producer_loop_takes_no_reduction_clause()
    test_an_injective_scatter_after_a_producer_loop_keeps_the_index_axis_outermost()
    test_a_flag_guarded_species_scatter_renders_and_matches()
    test_an_index_that_moves_with_the_reduced_axis_stays_a_reduction()
    test_scatters_through_two_injective_tables_stay_atomic()
