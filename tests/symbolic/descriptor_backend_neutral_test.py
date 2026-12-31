# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A data descriptor must classify a symbolic value by the seam head, not by a sympy class."""

import sympy

import dace
from dace import data, symbolic


def test_neutral_heads_agree_with_sympy_on_sympy_values():
    """The seam heads must accept genuine sympy values."""
    expr = sympy.Symbol("N") * 2 + sympy.Symbol("M")
    assert isinstance(expr, symbolic.SymbolicBasic)
    assert isinstance(expr, symbolic.SymbolicExpr)
    assert issubclass(sympy.Basic, symbolic.SymbolicBasic)


def test_descriptor_accepts_and_reports_native_symbols():
    """A shape/stride term the engine built is accepted, and its symbols reported."""
    term = symbolic.pystr_to_symbolic("N * 2 + M")
    assert isinstance(term, symbolic.SymbolicBasic)

    arr = data.Array(dace.float64, (term, 8), transient=True)
    arr.validate()
    assert {str(s) for s in arr.used_symbols(all_symbols=True)} == {"M", "N"}

    strided = data.Array(dace.float64, (16, 16), strides=(term, 1), transient=True)
    assert {str(s) for s in strided.used_symbols(all_symbols=True)} == {"M", "N"}


def test_descriptor_reports_symbols_of_parsed_shape():
    """The same guarantee through the public parse, which is what every frontend actually calls."""
    n, m = symbolic.pystr_to_symbolic("N"), symbolic.pystr_to_symbolic("M")
    arr = data.Array(dace.float64, (n, m * 2), transient=True)
    arr.validate()
    assert {str(s) for s in arr.free_symbols} == {"M", "N"}

    stream = data.Stream(dace.float64, buffer_size=n, transient=True)
    assert {str(s) for s in stream.used_symbols(all_symbols=True)} == {"N"}


if __name__ == "__main__":
    test_neutral_heads_agree_with_sympy_on_sympy_values()
    test_descriptor_accepts_and_reports_native_symbols()
    test_descriptor_reports_symbols_of_parsed_shape()
