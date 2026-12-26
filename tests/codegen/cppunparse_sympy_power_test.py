# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A SymPy expression whose C++ spelling is not Python (``dace::math::ipow``) still converts to C++."""

import ast

import dace
from dace import cpf_lowering, symbolic
from dace.codegen import cppunparse
from dace.symbolic import ipow


def test_an_ipow_of_a_symbol_converts_to_its_cpp_spelling():
    cells = symbolic.symbol("cells_per_dim", dace.int64)
    expr = 4 * ipow(cells, 3)
    text = cppunparse.py2cpp(expr, expr_semicolon=False)
    assert text == symbolic.symstr(expr, cpp_mode=True)
    assert "ipow" in text


def test_fractional_exponent_is_real_in_standalone_dialects():
    # Names no other test declares: symbols compare equal across dtypes, so ``symstr``'s cache would hit
    base = symbolic.symbol("pow_base_f32", dace.float32)
    count = symbolic.symbol("pow_count_i64", dace.int64)
    expected = {
        cpf_lowering.Dialect.STANDALONE: "std::pow(pow_base_f32, (float(pow_count_i64) / float(3)))",
        cpf_lowering.Dialect.STANDALONE_C: "powf(pow_base_f32, (((float)(pow_count_i64)) / ((float)(3))))",
    }
    for dialect, unparsed in expected.items():
        with cpf_lowering.dialect_scope(dialect):
            tree = ast.parse("pow_base_f32**(pow_count_i64/3)", mode="eval").body
            symbols = {"pow_base_f32": dace.float32, "pow_count_i64": dace.int64}
            assert cppunparse.cppunparse(tree, expr_semicolon=False, defined_symbols=symbols) == unparsed
            assert symbolic.symstr(base ** (count / 3), cpp_mode=True) == f"({unparsed})"


def test_negative_power_of_an_integer_is_real():
    # Python's ``int ** -k`` is a float; an integer reciprocal truncates it to zero (the inverse FFT's ``N**(-3)``).
    # A float exponent outside -1.0/0.0/1.0/2.0 stays libm ``pow`` in the standalone dialects, one rounding as in
    # Python (``test_float_literal_power``); it is real there too.
    reciprocal = {
        cpf_lowering.Dialect.RUNTIME: "reciprocal(dace::math::ipow(dace::float64(neg_pow_n), 3))",
        cpf_lowering.Dialect.STANDALONE: "(1 / (ipow(double(neg_pow_n), 3)))",
        cpf_lowering.Dialect.STANDALONE_C: "(1 / (cpf_ipow_float64(((double)(neg_pow_n)), 3)))",
    }
    float_exponent = {
        cpf_lowering.Dialect.RUNTIME: reciprocal[cpf_lowering.Dialect.RUNTIME],
        cpf_lowering.Dialect.STANDALONE: "std::pow(neg_pow_n, -3.0)",
        cpf_lowering.Dialect.STANDALONE_C: "pow(neg_pow_n, -3.0)",
    }
    symbols = {"neg_pow_n": dace.int64}
    for source, expected in (("neg_pow_n ** -3", reciprocal), ("neg_pow_n ** (-3.0)", float_exponent)):
        for dialect, unparsed in expected.items():
            with cpf_lowering.dialect_scope(dialect):
                tree = ast.parse(source, mode="eval").body
                assert cppunparse.cppunparse(tree, expr_semicolon=False, defined_symbols=symbols) == unparsed


if __name__ == "__main__":
    test_an_ipow_of_a_symbol_converts_to_its_cpp_spelling()
    test_fractional_exponent_is_real_in_standalone_dialects()
    test_negative_power_of_an_integer_is_real()
