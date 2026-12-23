# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow import Vectorization


@dace.program
def tovec(A: dace.float64[20]):
    return A + A


N = dace.symbol("N")


@dace.program
def tovec_sym(x: dace.float32[N], y: dace.float32[N], z: dace.float32[N]):

    @dace.map
    def sum(i: _[0:N]):
        xx << x[i]
        yy << y[i]
        zz << z[i]
        out >> z[i]

        out = xx + yy + zz


@dace.program
def tovec_uneven(A: dace.float64[N + 2]):
    for i in dace.map[1 : N + 1]:
        with dace.tasklet:
            a << A[i]
            b >> A[i]
            b = a + a


def test_vectorization():
    sdfg: dace.SDFG = tovec.to_sdfg()
    assert sdfg.apply_transformations(Vectorization, options={"vector_len": 2}) == 1
    assert "vec<double, 2>" in sdfg.generate_code()[0].code
    A = np.random.rand(20)
    B = sdfg(A=A)
    assert np.allclose(B, A * 2)


def test_vectorization_uneven():
    sdfg: dace.SDFG = tovec_uneven.to_sdfg()

    A = np.ones([22], np.float64)
    result = np.array([1.0] + [2.0] * 20 + [1.0], dtype=np.float64)
    sdfg(A=A, N=20)
    assert np.allclose(A, result)

    sdfg.simplify()
    assert sdfg.apply_transformations(Vectorization, options={"vector_len": 2}) == 1
    assert "vec<double, 2>" in sdfg.generate_code()[0].code

    A = np.ones([22], np.float64)
    sdfg(A=A, N=20)
    assert np.allclose(A, result)


def test_vectorization_postamble():
    sdfg: dace.SDFG = tovec_sym.to_sdfg()
    sdfg.simplify()
    assert sdfg.apply_transformations(Vectorization) == 1
    assert "vec<float, 4>" in sdfg.generate_code()[0].code
    csdfg = sdfg.compile()

    for N in range(24, 29):
        x = np.random.rand(N).astype(np.float32)
        y = np.random.rand(N).astype(np.float32)
        z = np.random.rand(N).astype(np.float32)
        expected = x + y + z

        csdfg(x=x, y=y, z=z, N=N)
        assert np.allclose(z, expected)


def test_propagate_parent():
    sdfg: dace.SDFG = tovec.to_sdfg()
    assert sdfg.apply_transformations(Vectorization, options={"vector_len": 2, "propagate_parent": True}) == 1
    assert "vec<double, 2>" in sdfg.generate_code()[0].code
    A = np.random.rand(20)
    B = sdfg(A=A)
    assert np.allclose(B.reshape(20), A * 2)


def test_vectorization_symbolic_range_uses_int_floor():
    """The vectorized map range must divide with int_floor, never `//`.

    `(dim_to + 1) // vector_len` is a sum numerator: sympy splits it into separately-truncating
    terms once sym2cpp drops the floor, so the trip count is wrong for a symbolic bound.
    """
    sdfg: dace.SDFG = tovec_uneven.to_sdfg()
    # Vectorization matches the simplified shape, and to_sdfg only simplifies when
    # optimizer.automatic_simplification is on -- which the CI matrix also runs OFF. Simplify
    # here, like every sibling test does, so this checks the range expression either way.
    sdfg.simplify()
    # strided_map=False is the branch that divides the range; the strided form never divides.
    assert sdfg.apply_transformations(Vectorization, options={"vector_len": 2, "strided_map": False}) == 1
    ranges = [
        str(r) for state in sdfg.states() for n in state.nodes() if isinstance(n, nodes.MapEntry) for r in n.map.range
    ]
    assert not any("floor" in r.replace("int_floor", "") for r in ranges), ranges


# Reproducer: the maps before and after the vectors ran iterations that a short or an empty range does not have
@pytest.mark.parametrize("strided_map", (True, False))
def test_a_short_or_empty_range_runs_only_its_own_iterations(strided_map):
    """Every element of ``low:high`` is written once, whatever the vector length."""
    sdfg = dace.SDFG(f"short_range_{'strided' if strided_map else 'divided'}")
    sdfg.add_array("a", [N], dace.float32)
    for name in ("low", "high"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_state().add_mapped_tasklet(
        "k",
        {"i": "low:high"},
        {"x": dace.Memlet("a[i]")},
        "y = x + 1.0",
        {"y": dace.Memlet("a[i]")},
        external_edges=True,
    )
    assert sdfg.apply_transformations(Vectorization, options={"vector_len": 4, "strided_map": strided_map}) == 1
    program = sdfg.compile()
    for low, high in ((12, 9), (13, 9), (13, 15), (8, 9), (3, 14), (0, 16)):
        a = np.zeros(24, np.float32)
        program(a=a, N=24, low=low, high=high)
        expected = np.zeros(24, np.float32)
        expected[low:high] = 1.0
        assert np.array_equal(a, expected), (low, high, a)


if __name__ == "__main__":
    test_vectorization()
    test_vectorization_uneven()
    test_vectorization_postamble()
    test_propagate_parent()
    test_vectorization_symbolic_range_uses_int_floor()
    for strided_map in (True, False):
        test_a_short_or_empty_range_runs_only_its_own_iterations(strided_map)
