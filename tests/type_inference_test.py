# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import ast
import unittest
from unittest import mock

import numpy as np
import sympy as sp

from dace import dtypes, symbolic
from dace.config import Config
from dace.sdfg import type_inference


class TestTypeInference(unittest.TestCase):
    def testSimpleAssignment(self):

        config_data_types = Config.get("compiler", "default_data_types")

        # simple assignment tests

        # bool
        code_str = "value=True"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["value"], dtypes.typeclass(bool))

        # int
        code_str = "value = 1"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["value"], dtypes.typeclass(int))

        # float
        code_str = "value = 1.1"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["value"], dtypes.typeclass(float))

        # string: should return a char*
        code_str = "value = 'hello'"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["value"], dtypes.pointer(dtypes.int8))

        # assignment with previous symbols
        prev_symbols = {"char_num": dtypes.typeclass(np.int8)}
        code_str = "value =  char_num"
        inf_symbols = type_inference.infer_types(code_str, prev_symbols)
        self.assertEqual(inf_symbols["value"], dtypes.typeclass(np.int8))

        # aug assignment
        code_str = "value += 1.1"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["value"], dtypes.typeclass(float))

        # annotated assignments
        code_str = "value : int  = 1"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["value"], dtypes.typeclass(int))

        code_str = "value : dace.int32  = 1"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["value"], dtypes.int32)

        code_str = "value : numpy.float64  = 1"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["value"], dtypes.float64)

        code_str = "value : str"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["value"], dtypes.pointer(dtypes.int8))

        # type conversion
        code_str = "value = int(1.1)"
        inf_symbols = type_inference.infer_types(code_str)
        if config_data_types.lower() == "python":
            self.assertEqual(inf_symbols["value"], dtypes.typeclass(np.int64))
        else:
            self.assertEqual(inf_symbols["value"], dtypes.typeclass(np.int32))

        code_str = "value = int32(1.1)"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["value"], dtypes.int32)

        code_str = "value = dace.float64(1.1)"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["value"], dtypes.float64)

        code_str = "value = float(1)"
        inf_symbols = type_inference.infer_types(code_str)
        if config_data_types.lower() == "python":
            self.assertEqual(inf_symbols["value"], dtypes.typeclass(np.float64))
        else:
            self.assertEqual(inf_symbols["value"], dtypes.typeclass(np.float32))

        # C / numpy dtype aliases used as cast constructors (``double``, ``single``,
        # ``short``) name a concrete type but are not attributes of ``dtypes``; a bare
        # cast ``double(N)`` must type as its target, not fall through to ``None`` and
        # get mistyped by its argument (e.g. ``sqrt(double(N))`` truncating on an int N).
        code_str = "value = double(N)"
        inf_symbols = type_inference.infer_types(code_str, {"N": dtypes.int32})
        self.assertEqual(inf_symbols["value"], dtypes.float64)

        code_str = "value = single(N)"
        inf_symbols = type_inference.infer_types(code_str, {"N": dtypes.int32})
        self.assertEqual(inf_symbols["value"], dtypes.float32)

        code_str = "value = short(N)"
        inf_symbols = type_inference.infer_types(code_str, {"N": dtypes.int32})
        self.assertEqual(inf_symbols["value"], dtypes.int16)

        # A non-dtype call (a math function) must NOT be mistaken for a cast: it stays
        # unresolved (``None``) so operand promotion, not a bogus dtype, types the result.
        code_str = "value = sqrt(x)"
        inf_symbols = type_inference.infer_types(code_str, {"x": dtypes.float64})
        self.assertIsNone(inf_symbols["value"])

    def testInferExpr(self):

        code_str = "5 + 3.5"
        inf_type = type_inference.infer_expr_type(code_str)
        self.assertEqual(inf_type, dtypes.typeclass(float))

        prev_symbols = {"n": dtypes.typeclass(int)}
        code_str = "5 + n"
        inf_type = type_inference.infer_expr_type(code_str, prev_symbols)
        self.assertEqual(inf_type, dtypes.typeclass(int))

        # invalid code
        code_str = "a = 5 + 3.5"
        self.assertRaises(TypeError, lambda: type_inference.infer_expr_type(code_str))

        prev_symbols = {"ul": dtypes.typeclass(float)}
        code_str = "min(ul, 0)"
        inf_type = type_inference.infer_expr_type(code_str, prev_symbols)
        self.assertEqual(inf_type, dtypes.typeclass(float))

    def testExpressionAssignment(self):

        code_str = "res = 5 + 3.1"
        symbols = type_inference.infer_types(code_str)
        self.assertEqual(symbols["res"], dtypes.typeclass(float))

        code_str = "res = 5 + 1"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["res"], dtypes.typeclass(int))

        # use already defined symbol
        code_str = "res2 = 1 + res"
        symbols = type_inference.infer_types(code_str, symbols)
        self.assertEqual(symbols["res2"], dtypes.typeclass(float))

        code_str = "res3 = 1 + int(res*res2)"
        symbols = type_inference.infer_types(code_str, symbols)
        self.assertEqual(symbols["res3"], dtypes.typeclass(int))

    def testArrayAccess(self):
        code_str = "tmp = array[i]"
        symbols = type_inference.infer_types(code_str, {"array": dtypes.typeclass(float)})
        self.assertEqual(symbols["tmp"], dtypes.typeclass(float))

    def testMultidimArrayAccess(self):
        code_str = "tmp = 1.0 - array[i, j]"
        symbols = type_inference.infer_types(code_str, {"array": dtypes.typeclass(float)})
        self.assertEqual(symbols["tmp"], dtypes.typeclass(float))

    def testAssignmentIf(self):
        code_str = "res = 5 if x > 10 else 3.1"
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["res"], dtypes.typeclass(float))

    def testIf(self):
        code_str = """if cond1:
    a = 1*2
elif cond2:
    b = 1.2*3.4
else:
    c = True"""
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["a"], dtypes.typeclass(int))
        self.assertEqual(inf_symbols["b"], dtypes.typeclass(float))
        self.assertEqual(inf_symbols["c"], dtypes.typeclass(bool))

    def testFunction(self):
        code_str = """def f():
    x = 2
    y = 7.5
        """
        inf_symbols = type_inference.infer_types(code_str)
        self.assertEqual(inf_symbols["x"], dtypes.typeclass(int))
        self.assertEqual(inf_symbols["y"], dtypes.typeclass(float))

    def testInputAST(self):
        # infer input parameter is an AST

        code_str = """var1 = int(in_x)
var2: int = in_y
var3 = 2.1 if (i>1 and i<10) else 2.1 # A comment
res = var1 + var3 * var2
        """

        # create AST
        tree = ast.parse(code_str)
        defined_symbols = {"in_x": dtypes.typeclass(np.float32), "in_y": dtypes.typeclass(np.float32)}
        inf_symbols = type_inference.infer_types(code_str, defined_symbols)
        self.assertEqual(inf_symbols["var1"], dtypes.typeclass(int))
        self.assertEqual(inf_symbols["var2"], dtypes.typeclass(int))
        self.assertEqual(inf_symbols["var3"], dtypes.typeclass(float))
        self.assertEqual(inf_symbols["res"], dtypes.typeclass(float))

    def testInputList(self):
        # infer input parameter is a list of code_string
        code1 = "var1 = x + 1.1"
        code2 = "var2 = var1 + 2"
        defined_symbols = {"x": dtypes.typeclass(int)}
        inf_symbols = type_inference.infer_types([code1, code2], defined_symbols)
        self.assertEqual(inf_symbols["var1"], dtypes.typeclass(float))
        self.assertEqual(inf_symbols["var2"], dtypes.typeclass(float))

    def testSymbolic(self):
        # Define some sympy symbols to work with
        n = sp.Symbol("n")
        m = sp.Symbol("m")

        defined_symbols = {"n": dtypes.typeclass(np.float64)}
        inf_symbol = type_inference.infer_expr_type(n + 5, defined_symbols)
        self.assertEqual(inf_symbol, dtypes.typeclass(np.float64))

        defined_symbols = {"n": dtypes.typeclass(np.int8)}
        inf_symbol = type_inference.infer_expr_type(n * 5, defined_symbols)
        self.assertEqual(inf_symbol, dtypes.typeclass(int))

        defined_symbols = {"n": dtypes.typeclass(np.int8)}
        inf_symbol = type_inference.infer_expr_type(n * 5.0, defined_symbols)
        self.assertEqual(inf_symbol, dtypes.typeclass(float))

        defined_symbols = {"n": dtypes.typeclass(np.int8)}
        inf_symbol = type_inference.infer_expr_type(n * 5.01, defined_symbols)
        self.assertEqual(inf_symbol, dtypes.typeclass(float))

        defined_symbols = {"n": dtypes.typeclass(np.int8), "m": dtypes.typeclass(np.float32)}
        inf_symbol = type_inference.infer_expr_type(n * m + n, defined_symbols)
        self.assertEqual(inf_symbol, dtypes.typeclass(np.float32))

    def testForLoop(self):
        # for loop
        for_loop_code = """for x in range(6):
            res += 1"""
        inf_symbols = type_inference.infer_types(for_loop_code)
        self.assertEqual(inf_symbols["res"], dtypes.typeclass(int))

        # It is not possible to annotate the type of the variable in the loop guard
        # But it is ok to do so outside of the loop
        # https://stackoverflow.com/questions/41641449/how-do-i-annotate-types-in-a-for-loop/41641489#41641489
        for_loop_code = """i: int
for i in range(5):
    x += i"""
        inf_symbols = type_inference.infer_types(for_loop_code)
        self.assertEqual(inf_symbols["x"], dtypes.typeclass(int))
        self.assertEqual(inf_symbols["i"], dtypes.typeclass(int))

    def testVarious(self):
        # code snippets that contains constructs not directly involved in type inference
        # (borrowed from astunparse tests)

        while_code = """def g():
    while True:
        break
    z = 3
"""
        inf_symbols = type_inference.infer_types(while_code)
        self.assertEqual(inf_symbols["z"], dtypes.typeclass(int))

        raise_from_code = """try:
    1 / 0
except ZeroDivisionError as e:
    raise ArithmeticError from e
"""
        inf_symbols = type_inference.infer_types(raise_from_code)

        try_except_finally_code = """try:
    suite1
except ex1:
    suite2
except ex2:
    suite3
else:
    suite4
finally:
    suite5
"""
        inf_symbols = type_inference.infer_types(try_except_finally_code)

        # function def with arguments
        function_def_return_code = """def f(arg : float):
    res = 5 + arg
    return res
        """
        inf_symbols = type_inference.infer_types(function_def_return_code)
        self.assertEqual(inf_symbols["res"], dtypes.typeclass(float))
        self.assertEqual(inf_symbols["arg"], dtypes.typeclass(float))

    def testDefaultDataTypes(self):
        # check that configuration about defult data types is enforced
        config_data_types = Config.get("compiler", "default_data_types")

        code_str = """value1 = 10
value2=3.14
value3=5000000000"""
        inf_symbols = type_inference.infer_types(code_str)
        if config_data_types.lower() == "python":
            self.assertEqual(inf_symbols["value1"], dtypes.typeclass(np.int64))
            self.assertEqual(inf_symbols["value2"], dtypes.typeclass(np.float64))
        elif config_data_types.lower() == "c":
            self.assertEqual(inf_symbols["value1"], dtypes.typeclass(np.int32))
            self.assertEqual(inf_symbols["value2"], dtypes.typeclass(np.float32))

        # in any case, value3 needs uint64
        self.assertEqual(inf_symbols["value3"], dtypes.typeclass(np.uint64))

    def testCCode(self):
        # tests for situations that could arise from C/C++ tasklet codes

        ###############################################################################################
        # Pointer: this is a situation that could happen in FPGA backend due to OpenCL Keyword Remover:
        # if in a tasklet, there is an assignment in which the right hand side is a connector and the
        # corresponding memlet is dynamic, the OpenCL Keyword Remover, will update the code to be "target = *rhs"
        # In a similar situation the type inference should not consider the leading *
        stmt = ast.parse("value = float_var")
        stmt.body[0].value.id = "*float_var"  # effect of OpenCL Keyword Remover
        prev_symbols = {"float_var": dtypes.typeclass(float)}
        inf_symbols = type_inference.infer_types(stmt, prev_symbols)
        self.assertEqual(inf_symbols["value"], dtypes.typeclass(float))

    def testResultTypeOfBoolPromotion(self):
        # ``bool`` is NumPy's lowest-rank numeric operand: an arithmetic op mixing bool
        # with a numeric promotes to the numeric (``np.bool_(True) * np.int32(3) ==
        # int32(3)``). Regression: ``result_type_of`` used to return ``bool`` for
        # ``bool * int`` (bool is not ``issubdtype(_, integer)``, so it fell through the
        # float-precedence branch), truncating the integer to 0/1 -- the nussinov
        # fp_factor ``c*t + (1-c)*e`` miscompile. Cross-checked against numpy.result_type.
        b = dtypes.typeclass(np.bool_)
        for other in (np.int8, np.int32, np.int64, np.uint8, np.float32, np.float64):
            o = dtypes.typeclass(other)
            self.assertEqual(dtypes.result_type_of(b, o), o, f"bool * {other.__name__}")
            self.assertEqual(dtypes.result_type_of(o, b), o, f"{other.__name__} * bool")
            self.assertEqual(dtypes.result_type_of(b, o).type, np.result_type(np.bool_, other).type)
        # bool * bool stays bool.
        self.assertEqual(dtypes.result_type_of(b, b), b)

    def testComplexParts(self):
        # The real and imaginary parts of complex numbers are real numbers of the same precision
        symbols = {"a": dtypes.complex128, "b": dtypes.complex64, "x": dtypes.float32}
        self.assertEqual(type_inference.infer_expr_type("a.real", symbols), dtypes.float64)
        self.assertEqual(type_inference.infer_expr_type("b.imag", symbols), dtypes.float32)
        self.assertEqual(type_inference.infer_expr_type("a.real * x", symbols), dtypes.float64)
        self.assertEqual(type_inference.infer_expr_type(ast.parse("b.real", mode="eval").body, symbols), dtypes.float32)
        # A type name that is already translated to C++
        call = ast.parse("complex64(x, x)", mode="eval").body
        call.func.id = "dace::complex64"
        self.assertEqual(type_inference.infer_expr_type(call, symbols), dtypes.complex64)
        # An element of a pointer, as code generation names subscripts of connectors
        element = ast.Name(id="p[i + 1]")
        self.assertEqual(
            type_inference.infer_expr_type(element, {"p": dtypes.pointer(dtypes.complex128)}), dtypes.complex128
        )


def test_the_sympy_spellings_of_abs_min_and_max_are_typed():
    """An interstate assignment printed from a symbolic expression spells these as sympy does
    (``Abs(A[i])``), and a symbol whose type is left unknown stops code generation."""
    symbols = {"a": dtypes.float64, "i": dtypes.int64}
    assert type_inference.infer_expr_type("Abs(a[i])", symbols) == dtypes.float64
    assert type_inference.infer_expr_type("Max(i, 3)", symbols) == dtypes.int64
    assert type_inference.infer_expr_type("Min(a[i], 2.0)", symbols) == dtypes.float64


def test_abs_of_a_complex_operand_is_its_real_magnitude():
    """cegterg's lifted ``__inl9_av = Abs(z)`` was declared ``double _Complex``, and C refused ``av > max_val``."""
    cases = [
        (dtypes.complex128, dtypes.float64),
        (dtypes.complex64, dtypes.float32),
        (dtypes.float64, dtypes.float64),
        (dtypes.int32, dtypes.int32),
    ]
    for spelling in ("abs(z)", "Abs(z)"):
        for operand, magnitude in cases:
            assert type_inference.infer_expr_type(spelling, {"z": operand}) == magnitude, (spelling, operand)


def test_the_sympy_spelling_of_round_is_typed():
    """A ``round`` assignment reads back from a saved SDFG as sympy's ``ROUND`` (distribution_search's
    ``round_0_005_p_size = ROUND(__tmp0)``); left untyped, the C rendering of the loaded SDFG crashed."""
    for spelling in ("round(x)", "ROUND(x)"):
        assert type_inference.infer_expr_type(spelling, {"x": dtypes.float64}) == dtypes.typeclass(int), spelling


def test_infinity_and_nan_are_typed_as_float():
    """paged_attention's ``qk_max = -np.inf`` becomes an interstate assignment that sympy spells ``-inf``, and
    typing the name ``inf`` raised ``data type 'inf' not understood`` during simplification."""
    assert type_inference.infer_expr_type("-inf", {}) == dtypes.float64
    assert type_inference.infer_expr_type("nan", {}) == dtypes.float64
    assert type_inference.infer_expr_type("True", {}) == dtypes.bool_


def test_ipow_bound_keeps_the_base_width():
    """examinimd's tile map ``0:4*ipow(cells_per_dim, 3)`` (int64 size) declared its iterate ``int``, and GCC
    rejected the ``omp for`` loop's int64 increment."""
    assert type_inference.infer_expr_type("ipow(N, 3)", {"N": dtypes.int64}) == dtypes.int64
    bound_type = type_inference.infer_iteration_symbol_type(0, "4*ipow(N, 3) - 1", symbols={"N": dtypes.int64})
    assert bound_type == dtypes.int64


# Reproducer: spgemm_hash Triton generation hung typing the bound ``py_floor(2**(Max(0, r) + 5), 512)``
def test_typing_a_bound_does_not_reevaluate_its_integer_division():
    """Typing the literals of a bound rebuilds it: ``py_floor`` over a typed ``512`` sent sympy's ``cancel`` into a
    loop that never ended."""
    bound = "py_floor(2**(Max(0, r) + 5), 512) - 1"
    original = symbolic.split_divisible_terms

    def split_untyped(x, y):
        assert not isinstance(y, symbolic.TypedConstant), "typing a bound re-evaluated an py_floor"
        return original(x, y)

    with mock.patch.object(symbolic, "split_divisible_terms", autospec=True, side_effect=split_untyped):
        bound_type = type_inference.infer_iteration_symbol_type(0, bound, symbols={"r": dtypes.int32})
    assert bound_type == dtypes.int32


# Reproducer: a tasklet of a CUDA Tile C++ kernel that binds a cast raised "Unexpected call expression type Subscript"
def test_a_call_of_a_subscripted_name_has_no_known_type():
    assert type_inference.infer_expr_type("static_cast[double](x)", {"x": dtypes.float32}) is None
    assert type_inference.infer_types("o = lib.cast[double](x) + y", {"y": dtypes.float64})["o"] == dtypes.float64


if __name__ == "__main__":
    test_ipow_bound_keeps_the_base_width()
    test_typing_a_bound_does_not_reevaluate_its_integer_division()
    test_a_call_of_a_subscripted_name_has_no_known_type()
    unittest.main()
