# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Power-operator lowering in the multi-dim tile vectorizer.

A literal ``0.5`` or ``-0.5`` exponent is a square root or its reciprocal before emission, as in the scalar code.

``**`` is kept as ``**`` through the frontend / tasklet-prep; the tile emitter classifies
each power per operand at emission time:

* a fractional / non-integer or unprovable exponent -> ``std::pow`` (``op="pow"``);
* an integer base with a provable non-negative integer exponent -> ``dace::math::ipow``
  (``op="ipow"``, exact repeated multiply), using the SAME proof
  (:func:`~dace.transformation.passes.relax_integer_powers.exponent_relaxes_to_ipow`) the
  pow->ipow relaxation applies to symbolic size powers.

A float base always stays ``std::pow`` -- NumPy raises a float base with libm ``pow``, so
``ipow`` there would not be bit-exact (it diverges in the low bits, badly for a large
exponent). These tests pin that boundary and the two supporting pieces (the redundant
nonnegativity assumption that lets the proof fire).
"""

import os

os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import numpy as np
import pytest

import dace
from dace.transformation.passes.relax_integer_powers import exponent_relaxes_to_ipow
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, RemainderStrategy
from tests.helpers.premises import nonnegative
from tests.passes.vectorization.helpers.harness import run_vectorization_test

S = dace.symbol("S")


@dace.program
def frac_power(A: dace.float64[S], B: dace.float64[S]):
    for i in dace.map[0:S]:
        B[i] = A[i] ** 1.5


@dace.program
def symbolic_power(A: dace.float64[S], B: dace.float64[S]):
    for i in dace.map[0:S]:
        B[i] = A[i] ** S


@dace.program
def const_power(A: dace.float64[S], B: dace.float64[S]):
    for i in dace.map[0:S]:
        B[i] = A[i] ** 3


@dace.program
def half_powers(A: dace.float64[S], B: dace.float64[S], C: dace.float64[S]):
    for i in dace.map[0:S]:
        B[i] = A[i] ** 0.5
        C[i] = A[i] ** -0.5


# Reproducer (never remove): a vectorized lane raised to 0.5 called std::pow where the scalar code takes the square
# root, 1.25x on the RTX (cloudsc_rain_evaporation, ault job 958857).
def test_a_half_power_is_a_square_root():
    from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

    sdfg = half_powers.to_sdfg(simplify=True)
    sdfg.name = "half_powers_sqrt"
    VectorizeCPUMultiDim(
        VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR, remainder_strategy=RemainderStrategy.SCALAR_POSTAMBLE)
    ).apply_pass(sdfg, {})
    code = sdfg.generate_code()[0].clean_code
    assert "std::pow" not in code and "math::pow" not in code
    A = np.random.default_rng(0).uniform(0.1, 1000.0, (67,))
    B, C = np.zeros_like(A), np.zeros_like(A)
    sdfg(A=A, B=B, C=C, S=67)
    assert np.array_equal(B, np.sqrt(A))
    assert np.array_equal(C, 1.0 / np.sqrt(A))


@pytest.mark.parametrize(
    "prog,name", [(frac_power, "frac_power"), (symbolic_power, "symbolic_power"), (const_power, "const_power")]
)
def test_float_power_is_bit_exact(prog, name, remainder_strategy):
    """A float-base power vectorizes against the unvectorized reference within the harness
    tolerance (both use libm ``pow``; the emitter must NOT pick ``ipow`` for a float base).

    Inputs are kept near ``1.0`` so ``A ** S`` stays moderate: the tile loop's ``pow`` is the
    compiler's VECTORIZED libmvec ``pow``, ~1 ULP off scalar ``pow`` (the same transcendental
    precision gap the ``log`` / ``exp`` kernel tests live with) -- a huge ``A ** 64`` would
    amplify that ULP past ``atol``, which is a libmvec property, not the classification."""
    n = 64
    A = np.random.default_rng(0).uniform(0.9, 1.1, (n,)).astype(np.float64)
    B = np.zeros((n,), np.float64)
    run_vectorization_test(
        dace_func=prog,
        arrays={"A": A, "B": B},
        params={"S": n},
        vector_width=8,
        sdfg_name=name,
        remainder_strategy=remainder_strategy,
    )


def test_float_power_emits_stdpow():
    """The generated tile code for a float-base power calls ``std::pow`` (not ``ipow``)."""
    from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

    sdfg = symbolic_power.to_sdfg(simplify=True)
    sdfg.name = "symbolic_power_stdpow"
    VectorizeCPUMultiDim(
        VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR, remainder_strategy=RemainderStrategy.SCALAR_POSTAMBLE)
    ).apply_pass(sdfg, {})
    code = sdfg.generate_code()[0].clean_code
    assert "std::pow" in code, "float base ** must lower to std::pow"
    assert "dace::math::ipow" not in code, "float base ** must NOT lower to ipow (not bit-exact with numpy)"


def test_exponent_classifier_reuses_relax_proof():
    """``exponent_relaxes_to_ipow`` -- the shared proof the ``**`` classifier and the pow->ipow
    relaxation both use -- accepts a non-negative integer and rejects a fractional / unprovable
    exponent."""
    sdfg = symbolic_power.to_sdfg(simplify=True)
    assert exponent_relaxes_to_ipow(dace.symbolic.pystr_to_symbolic("S"), sdfg.facts()) is True
    assert exponent_relaxes_to_ipow(dace.symbolic.pystr_to_symbolic("3"), sdfg.facts()) is True
    assert exponent_relaxes_to_ipow(dace.symbolic.pystr_to_symbolic("1.5"), sdfg.facts()) is False
    assert exponent_relaxes_to_ipow(dace.symbolic.pystr_to_symbolic("-2"), sdfg.facts()) is False


def test_a_nonnegative_premise_of_a_symbol_is_a_fact():
    """A ``NONNEGATIVE`` premise registers a size symbol the caller declared nonnegative in the SDFG's
    facts, so a size-power proof can conclude ``>= 0``."""
    sdfg = symbolic_power.to_sdfg(simplify=True)
    assert dace.symbolic.Predicate.NONNEGATIVE not in sdfg.symbol_repo.params.predicates.get("S", frozenset())
    nonnegative(sdfg, ["S"])
    assert dace.symbolic.Predicate.NONNEGATIVE in sdfg.symbol_repo.params.predicates["S"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
