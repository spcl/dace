# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A cast of a constant is a number: ``max`` and ``min`` compare it."""

import numpy as np
import pytest
import sympy

import dace
from dace import symbolic
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")


# Reproducer: ``ValueError: The argument 'float32(0)' is not comparable.`` (npbench resnet's relu)
@pytest.mark.parametrize("cast", ["float32(0)", "float64(0)", "int32(0)", "uint8(0)", "bool_(1)", "bfloat16(0)"])
def test_an_extremum_takes_a_cast_constant_beside_a_symbol(cast):
    result = symbolic.pystr_to_symbolic(f"max({cast}, x)")
    assert isinstance(result, sympy.Max)
    assert symbolic.pystr_to_symbolic(cast) in result.args, "the cast keeps its type"


@pytest.mark.parametrize(
    "text,value",
    [
        ("max(float32(0), 0.5)", 0.5),
        ("max(int32(3), 2)", 3),
        ("max(int32(2.9999), 2.5)", 2.5),
        ("min(float32(0.1), 0.1)", 0.1),
        ("max(float32(0), float32(3))", 3),
    ],
)
def test_an_extremum_of_constants_compares_the_converted_value(text, value):
    assert float(symbolic.pystr_to_symbolic(text).evalf()) == value


@pytest.mark.parametrize("cast", ["int8(300)", "float16(100000)", "uint8(-1)"])
def test_a_constant_the_type_cannot_hold_has_no_value(cast):
    assert not symbolic.pystr_to_symbolic(cast).evalf().is_Number


@dace.program
def rectified_steps(x: dace.float32[N], out: dace.float32[N]):
    for step in range(3):
        out[:] = np.maximum(out + x, np.float32(0))


def test_a_loop_that_rectifies_canonicalizes():
    sdfg = rectified_steps.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True)
    x = np.linspace(-1, 1, 9, dtype=np.float32)
    out, expected = np.ones(9, dtype=np.float32), np.ones(9, dtype=np.float32)
    for step in range(3):
        expected = np.maximum(expected + x, np.float32(0))
    sdfg(x=x, out=out, N=9)
    np.testing.assert_array_equal(out, expected)


def test_a_cast_of_a_real_constant_keeps_its_type():
    """``float32(0.1) * x`` is a product in single precision: as ``0.100000001490116 * x`` it is one in double."""
    for text in ("float32(0.1)*x", "float32(2.0)*x", "x + float16(0.5)"):
        cast = text[text.index("float") : text.index(")") + 1]
        assert cast in str(symbolic.pystr_to_symbolic(text))
        assert cast in symbolic.symstr(symbolic.pystr_to_symbolic(text), cpp_mode=False)


if __name__ == "__main__":
    for text in ("float32(0)", "float64(0)", "int32(0)", "uint8(0)", "bool_(1)", "bfloat16(0)"):
        test_an_extremum_takes_a_cast_constant_beside_a_symbol(text)
    test_an_extremum_of_constants_compares_the_converted_value("max(float32(0), 0.5)", 0.5)
    test_an_extremum_of_constants_compares_the_converted_value("max(int32(3), 2)", 3)
    test_an_extremum_of_constants_compares_the_converted_value("max(int32(2.9999), 2.5)", 2.5)
    test_an_extremum_of_constants_compares_the_converted_value("min(float32(0.1), 0.1)", 0.1)
    test_an_extremum_of_constants_compares_the_converted_value("max(float32(0), float32(3))", 3)
    for text in ("int8(300)", "float16(100000)", "uint8(-1)"):
        test_a_constant_the_type_cannot_hold_has_no_value(text)
    test_a_loop_that_rectifies_canonicalizes()
    test_a_cast_of_a_real_constant_keeps_its_type()
