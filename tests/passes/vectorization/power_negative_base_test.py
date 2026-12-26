# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``x ** e`` with a negative base must not be lowered through ``exp(e * log(x))``.

``PowerOperatorExpansion._expand_pow`` used to rewrite a non-literal exponent
(the numpy ``power``-ufunc form ``__in1 ** __in2``, where the exponent arrives as
a connector rather than a bare ``ast.Constant``) to ``exp(__in2 * log(__in1))``.
That identity holds only for a POSITIVE base: ``log`` of a negative number is NaN,
so ``np.sin(x) ** 2`` produced NaN on every lane where ``sin(x) < 0`` (npbench
arc_distance). It now keeps ``**`` so the tile binop lowers it to ``std::pow``,
which computes a negative base with an integer exponent correctly and matches
numpy. A LITERAL integer exponent still takes the faster unrolled-multiply path.
"""

import os

os.environ.setdefault("MPI4PY_RC_INITIALIZE", "0")
os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import numpy as np
import pytest

import dace
from dace.libraries.tileops import TileBinop, TileUnop
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA, RemainderStrategy
from dace.transformation.passes.vectorization.tasklet_preprocessing_passes import expand_pow
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")
#: The host's best runnable SIMD ISA (AVX512 / AVX2 / ARM_SVE / ARM_NEON / SCALAR); vectorization
#: enforces arch-native, so a hardcoded AVX-512 would SIGILL-refuse on an AVX2-only or ARM host.
HOST_ISA = detect_host_isa()


# Reproducer: Fix vectorizer power lowering for a negative base with a non-literal exponent (12cb82b6b5)
def test_expand_pow_non_literal_exponent_keeps_pow_not_exp_log():
    """A connector/call exponent stays ``**`` (-> ``std::pow``); no ``exp``/``log``."""
    for src in ("__out = __in1 ** __in2", "__out = pow(__in1, __in2)"):
        out = expand_pow(src)
        assert "log" not in out and "exp" not in out, f"{src!r} -> {out!r} still uses exp/log"
        assert "**" in out, f"{src!r} -> {out!r} dropped the power op"


# Reproducer: Fix vectorizer power lowering for a negative base with a non-literal exponent (12cb82b6b5)
def test_expand_pow_literal_integer_exponent_still_unrolls():
    """A literal integer exponent keeps the fast unrolled-product path (``x*x``)."""
    assert expand_pow("__out = __in1 ** 2") == "__out = __in1 * __in1"
    # A half is a square root, as the scalar code generator writes it.
    assert expand_pow("__out = __in1 ** 0.5") == "__out = sqrt(__in1)"
    # Any other non-integer literal has no cheaper form: it stays ``**`` -> ``std::pow``.
    out = expand_pow("__out = __in1 ** 1.5")
    assert "log" not in out and "exp" not in out and "**" in out, out


@dace.program
def sin_squared(x: dace.float64[N], y: dace.float64[N]):
    y[:] = np.sin(x) ** 2


@pytest.mark.parametrize("isa", [ISA.SCALAR, HOST_ISA])
# Reproducer: Fix vectorizer power lowering for a negative base with a non-literal exponent (12cb82b6b5)
def test_sin_squared_negative_base_vectorizes_without_nan(isa):
    """``np.sin(x) ** 2`` over a range where ``sin(x) < 0`` must vectorize to the
    numpy result, not NaN (the ``exp(2 * log(sin))`` regression)."""
    n = 64  # divisible by 8: no remainder lanes
    x = np.linspace(-3.0, 3.0, n)  # sin(x) < 0 for x < 0
    assert (np.sin(x) < 0).any(), "test must exercise a negative base"
    ref = np.sin(x) ** 2

    sdfg = sin_squared.to_sdfg(simplify=True)
    VectorizeCPUMultiDim(
        VectorizeConfig(widths=(8,), target_isa=isa, remainder_strategy=RemainderStrategy.SCALAR_POSTAMBLE)
    ).apply_pass(sdfg, {})
    sdfg.validate()
    # A literal exponent (2) unrolls to a multiply (TileBinop '*'), never reaching a
    # tile-level 'pow'/'ipow' -- so the structural proof is that BOTH the sin unop and
    # the square binop reached the tile pipeline, not a bare op-name match. If the
    # vectorizer refused, no tile node would exist at all and a scalar std::sin /
    # std::pow fallback (which also has no NaN here) would pass the numeric check alone.
    sin_ops = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TileUnop) and n.op == "sin"]
    square_ops = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, TileBinop) and n.op == "*"]
    assert sin_ops, "np.sin did not reach the tile pipeline as a TileUnop"
    assert square_ops, "the '**2' square did not reach the tile pipeline as a TileBinop"
    y = np.zeros(n)
    sdfg(x=x.copy(), y=y, N=n)
    assert not np.isnan(y).any(), f"{isa}: NaN in output (exp/log negative-base regression)"
    assert np.allclose(y, ref, rtol=1e-9, atol=1e-12), f"{isa}: {y[:5]} != {ref[:5]}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
