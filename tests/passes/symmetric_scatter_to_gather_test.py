# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A neighbour scatter ``out[T[k, e]] += v[e]`` over every slot ``k`` of a table declared ``SYMMETRIC_ADJACENCY``
(each entity lists each neighbour as often as the neighbour lists it, ICON's ``cells%neighbor_idx``) is the gather
``out[e] += v[T[k, e]]``: each entity owns its element, and no atomic or private copy is needed. Without the fact a
hoisted O(n * degree^2) entry check versions the loop; an asymmetric table takes the scatter. A GPU keeps the atomic
scatter, which costs less there than the gather's indirect loads."""

import re

import numpy as np
import pytest

import dace
from dace import PremiseKind as P
from dace import symbolic
from dace.codegen.cpf import render
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target
from tests.codegen.cpf.conftest import build_standalone, call_standalone, render_gpu

NLEV = dace.symbol("NLEV", dtype=dace.int64, positive=True)
DEG = dace.symbol("DEG", dtype=dace.int64, positive=True)
NB = dace.symbol("NB", dtype=dace.int64, positive=True)
NP = dace.symbol("NP", dtype=dace.int64, positive=True)

SYMMETRIC = symbolic.Premise(symbolic.FactKind.SYMMETRIC_ADJACENCY, segments="nbr_blk")


def neighbour_scatter(
    val: dace.float64[NB, NLEV, NP],
    nbr_idx: dace.int64[DEG, NB, NP],
    nbr_blk: dace.int64[DEG, NB, NP],
    out: dace.float64[NB, NLEV, NP],
):
    for jk in range(NLEV):
        for n in range(DEG):
            x0 = nbr_blk[n, :, :].copy()
            x2 = nbr_idx[n, :, :].copy()
            v = val[:, jk, :].copy()
            for b in range(NB):
                for p in range(NP):
                    out[x0[b, p], jk, x2[b, p]] = out[x0[b, p], jk, x2[b, p]] + v[b, p]


def program(declared: bool):
    return dace.program(premises={"nbr_idx": [P.SYMMETRIC_ADJACENCY(block="nbr_blk")]} if declared else {})(
        neighbour_scatter
    )


def render_cpu(declared: bool, name: str):
    sdfg = program(declared).to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, validate=True, validate_all=False, target="cpu")
    finalize_for_target(sdfg, "cpu", validate=True)
    return render(sdfg, language="c")


def ring(nb: int, np_: int, steps: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    count = nb * np_
    flat = (np.arange(count)[None, :] + np.array(steps)[:, None]) % count
    return (flat % np_).reshape(len(steps), nb, np_), (flat // np_).reshape(len(steps), nb, np_)


def run(rendering, idx: np.ndarray, blk: np.ndarray) -> None:
    deg, nb, np_ = idx.shape
    nlev = 3
    rng = np.random.default_rng(0)
    val, out = rng.random((nb, nlev, np_)), rng.random((nb, nlev, np_))
    expected = out.copy()
    for n in range(deg):
        for jk in range(nlev):
            np.add.at(expected, (blk[n], jk, idx[n]), val[:, jk, :])
    arguments = {"val": val, "nbr_idx": idx, "nbr_blk": blk, "out": out, "NLEV": nlev, "DEG": deg, "NB": nb, "NP": np_}
    call_standalone(build_standalone(rendering.code, rendering.sdfg.name, language="c"), rendering.sdfg, arguments)
    np.testing.assert_allclose(out, expected, rtol=1e-12)


def test_a_symmetric_adjacency_fact_needs_a_table_shaped_like_its_blocks():
    sdfg = program(False).to_sdfg(simplify=True)
    sdfg.add_premise("nbr_idx", P.SYMMETRIC_ADJACENCY(block="nbr_blk"))
    assert sdfg.premises("nbr_idx") == (SYMMETRIC,)
    sdfg.add_array("flat", [NB], dace.int64)
    with pytest.raises(symbolic.InconsistentAssumptionsError):
        sdfg.add_premise("flat", P.SYMMETRIC_ADJACENCY)
    with pytest.raises(symbolic.InconsistentAssumptionsError):
        sdfg.add_premise("nbr_idx", P.SYMMETRIC_ADJACENCY(block="val"))


def test_a_declared_symmetric_scatter_is_an_owner_gather_without_atomics():
    rendering = render_cpu(True, "symmetric_gather_declared_cpu")
    code = rendering.code
    assert "#pragma omp atomic" not in code and "asymmetric" not in code, code
    # The entity axes and the level own their element: one collapsed parallel nest, the slot loop inside it.
    assert code.find("#pragma omp parallel for collapse(3)") < code.find("< DEG;"), code
    run(rendering, *ring(4, 6, (1, -1, 12)))


def test_an_undeclared_scatter_is_versioned_on_a_hoisted_symmetry_check():
    rendering = render_cpu(False, "symmetric_gather_guarded_cpu")
    code = rendering.code
    # The count starts at zero before its reduction (a nested zero once became ``count = count + 0``, so the
    # check read an uninitialized count and a symmetric table took the scatter).
    zeroed = re.search(r"nbr_idx_asymmetric_total = (?!nbr_idx_asymmetric_total)[^;]+;", code)
    assert zeroed is not None and zeroed.start() < code.index("reduction(+:nbr_idx_asymmetric_total)"), code
    run(rendering, *ring(4, 6, (1, -1, 12)))
    run(rendering, *ring(4, 6, (1, 2, 3)))  # asymmetric: the scatter runs


def test_a_gpu_keeps_the_atomic_scatter_of_a_declared_symmetric_table():
    code = render_gpu(program(True), "symmetric_gather_declared_gpu").device_code
    assert "cpf_gpu_atomic(out" in code, code


if __name__ == "__main__":
    test_a_symmetric_adjacency_fact_needs_a_table_shaped_like_its_blocks()
    test_a_declared_symmetric_scatter_is_an_owner_gather_without_atomics()
    test_an_undeclared_scatter_is_versioned_on_a_hoisted_symmetry_check()
    test_a_gpu_keeps_the_atomic_scatter_of_a_declared_symmetric_table()
