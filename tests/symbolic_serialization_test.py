# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import gzip
import json
import os
import warnings

import numpy as np
import pytest
import sympy
from packaging.version import parse as parse_version
from sympy.core.cache import clear_cache

import dace
from dace import subsets, symbolic
from dace.codegen.common import sym2cpp
from dace.properties import DictProperty, ListProperty, SymbolicProperty
from dace.sdfg.infer_types import infer_connector_types
from dace.sdfg.state import LoopRegion
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.analysis import StatePropagation


def test_symbolic_serialization_roundtrip_preserves_constant_types():
    typed_sym = symbolic.symbol("test_sym", dtype=dace.uint64, nonnegative=True)
    expr = symbolic.SymExpr(
        typed_sym + symbolic.TypedConstant(np.int16(2)), typed_sym + symbolic.TypedConstant(np.int16(4))
    )

    serialized = symbolic.serialize_symbolic(expr)
    restored = symbolic.deserialize_symbolic(serialized)

    assert serialized.startswith("SymExpr(")
    assert "$test_sym" in serialized
    assert isinstance(restored, symbolic.SymExpr)

    restored_sym = next(iter(restored.expr.free_symbols))
    assert isinstance(restored_sym, symbolic.symbol)
    assert restored_sym.name == "test_sym"

    constants = [atom for atom in restored.expr.atoms() if isinstance(atom, symbolic.TypedConstant)]
    assert len(constants) == 1
    assert constants[0].dtype == dace.int16
    assert int(constants[0]) == 2


def test_range_json_roundtrip_uses_symbolic_deserializer():
    sym = symbolic.symbol("N", dtype=dace.uint64, nonnegative=True)
    rng = subsets.Range(
        [
            (
                symbolic.TypedConstant(np.int16(2)),
                sym + symbolic.TypedConstant(np.int16(6)),
                symbolic.TypedConstant(np.int16(2)),
                symbolic.TypedConstant(np.uint8(4)),
            )
        ]
    )

    restored = subsets.Range.from_json(rng.to_json(), {"version": dace.__version__})
    start, end, step = restored.ranges[0]
    tile = restored.tile_sizes[0]

    assert isinstance(start, symbolic.TypedConstant)
    assert start.dtype == dace.int16
    assert int(start) == 2

    restored_sym = next(iter(end.free_symbols))
    assert isinstance(restored_sym, symbolic.symbol)
    assert restored_sym.name == "N"

    assert isinstance(step, symbolic.TypedConstant)
    assert step.dtype == dace.int16
    assert isinstance(tile, symbolic.TypedConstant)
    assert tile.dtype == dace.uint8


def test_symstr_codegen_for_typed_constants():
    expr = symbolic.deserialize_symbolic("2i16 + $N")

    python_expr = symbolic.symstr(expr)
    cpp_expr = symbolic.symstr(expr, cpp_mode=True)

    assert "dace.int16(2)" in python_expr
    assert "int16_t(2)" in cpp_expr


def test_symbol_name_clash_roundtrip():
    expr = symbolic.symbol("sin", dtype=dace.uint64, nonnegative=True) + symbolic.TypedConstant(np.uint64(1))

    serialized = symbolic.serialize_symbolic(expr)
    restored = symbolic.deserialize_symbolic(serialized)

    restored_sym = next(iter(restored.free_symbols))
    assert isinstance(restored_sym, symbolic.symbol)
    assert restored_sym.name == "sin"


def test_suffixless_dtype_constant_roundtrips_via_cast_form():
    """A constant whose dtype has no literal suffix (complex) serializes
    via the parseable ``dace.<dtype>(value)`` form and round-trips.

    The point is the real-valued cast argument (``_cast_symbolic_value`` takes its
    ``sympy.Integer`` branch); ``c64`` vs ``c128`` only picks a suffix string, which
    ``test_typed_constant_canonical_form_roundtrips`` pins for both.
    """
    tc = symbolic.deserialize_symbolic("dace.complex128(5)")
    assert isinstance(tc, symbolic.TypedConstant) and tc.dtype == dace.complex128

    serialized = symbolic.serialize_symbolic(tc)
    restored = symbolic.deserialize_symbolic(serialized)
    assert isinstance(restored, symbolic.TypedConstant)
    assert restored.dtype == dace.complex128 and int(restored.value) == 5
    assert symbolic.serialize_symbolic(restored) == serialized


def test_complex_literal_parses_as_complex128():
    tc = symbolic.deserialize_symbolic("4j")
    assert isinstance(tc, symbolic.TypedConstant) and tc.dtype == dace.complex128
    assert complex(sympy.re(tc.value), sympy.im(tc.value)) == complex(0, 4)


def test_complex_constant_parse_save_roundtrip():
    tc = symbolic.deserialize_symbolic("complex(3.0, 4.2)")
    assert isinstance(tc, symbolic.TypedConstant) and tc.dtype == dace.complex128
    assert complex(sympy.re(tc.value), sympy.im(tc.value)) == complex(3.0, 4.2)

    serialized = symbolic.serialize_symbolic(tc)
    assert serialized == "(3.0 + 4.2j)c128"
    restored = symbolic.deserialize_symbolic(serialized)
    assert restored.dtype == dace.complex128
    assert symbolic.serialize_symbolic(restored) == serialized

    c64 = symbolic.TypedConstant(complex(1, 2), dace.complex64)
    s64 = symbolic.serialize_symbolic(c64)
    assert s64 == "(1.0 + 2.0j)c64"
    r64 = symbolic.deserialize_symbolic(s64)
    assert r64.dtype == dace.complex64 and symbolic.serialize_symbolic(r64) == s64


def test_sym2cpp_emits_uint64_literals():
    expr = symbolic.TypedConstant(np.uint64(1)) + symbolic.symbol("N", dtype=dace.uint64)

    cpp_expr = sym2cpp(expr)

    assert "1ULL" in cpp_expr


def test_sym2cpp_emits_float32_literals():
    expr = symbolic.TypedConstant(np.float32(1.5)) + symbolic.symbol("N", dtype=dace.float32)

    cpp_expr = sym2cpp(expr)

    assert "1.5f" in cpp_expr


@pytest.mark.parametrize("rounding", [sympy.floor, sympy.ceiling])
def test_compound_denominator_rounding(rounding):
    """A compound denominator becomes the typed division, which rounds like ``rounding`` for every operand sign."""
    n, m = symbolic.symbol("N"), symbolic.symbol("M")
    rewritten = symbolic.sympy_intdiv_fix(rounding(n / (m + 1)))
    assert isinstance(rewritten, (symbolic.py_floor, symbolic.int_ceil))
    for value_n, value_m in ((-7, 1), (7, -4), (-7, -4), (8, 1)):
        assert rewritten.subs({n: value_n, m: value_m}) == rounding(sympy.Rational(value_n, value_m + 1))


def test_undefined_symbol_serialization_uses_dollar_prefix():
    undefined = symbolic.UndefinedSymbol()

    serialized = symbolic.serialize_symbolic(undefined)
    restored = symbolic.deserialize_symbolic(serialized)

    assert serialized == "$?"
    assert isinstance(restored, symbolic.UndefinedSymbol)


def test_legacy_typed_symbol_loads_by_name():
    """Legacy symbol declarations load; output keeps declarations in the symbol repository only."""
    sdfg = dace.SDFG("legacy_typed_symbol")
    sdfg.add_symbol("N", dace.int16)
    sdfg.add_array("A", ["N + 1"], dace.float64)
    sdfg.add_state(is_start_block=True)
    saved = sdfg.to_json()
    legacy = "1 + symbol($N, dtype=dace.int16, nonnegative=True)"
    descriptor = saved["attributes"]["_arrays"]["A"]["attributes"]
    descriptor["shape"] = [legacy]
    descriptor["total_size"] = legacy
    del saved["attributes"]["symbol_repo"]
    restored = dace.SDFG.from_json(saved)

    assert restored.symbols == {"N": dace.int16}
    assert restored.arrays["A"].shape == (symbolic.symbol("N") + 1,)
    assert restored.to_json()["attributes"]["_arrays"]["A"]["attributes"]["shape"] == ["1 + $N"]


def test_symbol_identity_is_its_name():
    """Same-named symbols with different declarations are equal and round-trip as one symbol."""
    default = symbolic.symbol("dtype_alias_sym")
    typed = symbolic.symbol("dtype_alias_sym", dtype=dace.int64, positive=True)

    assert default == typed
    assert hash(default) == hash(typed)
    assert typed - default == 0
    assert symbolic.pystr_to_symbolic("dtype_alias_sym") == typed
    assert symbolic.serialize_symbolic(typed + 2) == "2 + $dtype_alias_sym"
    assert symbolic.deserialize_symbolic(symbolic.serialize_symbolic(typed + 2)) == default + 2


def test_rational_addition_roundtrip_preserves_serialization():
    serialized = "-10/3 + 1/3*$i"

    restored = symbolic.deserialize_symbolic(serialized)

    assert symbolic.serialize_symbolic(restored) == serialized


def test_pystr_to_symbolic_preserves_typed_symbols():
    # Prime the parser cache with an equal untyped SymPy expression.
    cache_seed_expr = symbolic.deserialize_symbolic("-1 + $N")
    cache_seed_restored = symbolic.pystr_to_symbolic(cache_seed_expr)
    typed_expr = symbolic.symbol("N", dtype=dace.int16) - 1

    typed_restored = symbolic.pystr_to_symbolic(typed_expr)

    assert cache_seed_restored is cache_seed_expr
    assert symbolic.serialize_symbolic(cache_seed_restored) == "-1 + $N"
    assert typed_restored is typed_expr
    assert symbolic.serialize_symbolic(typed_restored) == "-1 + $N"


def test_pystr_to_symbolic_keeps_basic_unsimplified_by_default():
    # `simplify=False` is not a second case: `pystr_to_symbolic` tests `simplify is not True`.
    expr = sympy.Add(symbolic.symbol("N"), 1, 1, evaluate=False)

    restored = symbolic.pystr_to_symbolic(expr)

    assert restored is expr
    assert len(restored.args) == 3


def test_pystr_to_symbolic_simplifies_basic_when_requested():
    expr = sympy.Add(symbolic.symbol("N"), 1, 1, evaluate=False)

    restored = symbolic.pystr_to_symbolic(expr, simplify=True)

    assert restored == symbolic.symbol("N") + 2
    assert len(restored.args) == 2


def test_range_json_roundtrip_preserves_symbol_minus_one():
    json_range = {
        "type": "Range",
        "ranges": [
            {
                "start": "0",
                "end": "-1 + $N",
                "step": "1",
                "tile": "1",
            }
        ],
    }

    rng = subsets.Range.from_json(json_range, {"version": dace.__version__})

    assert symbolic.serialize_symbolic(rng.ranges[0][0]) == "0"
    assert symbolic.serialize_symbolic(rng.ranges[0][1]) == "-1 + $N"
    assert symbolic.serialize_symbolic(rng.ranges[0][2]) == "1"
    assert symbolic.serialize_symbolic(rng.tile_sizes[0]) == "1"


def test_scalar_memlet_connector_type_after_symbolic_range_roundtrip():
    # Restored symbols have the default dtype
    i = symbolic.symbol("i")
    stencil_i = symbolic.symbol("stencil_i")
    start = 2 * i - 2 * stencil_i + 1
    rng = subsets.Range([(start, start, 1)])
    restored = subsets.Range.from_json(rng.to_json(), {"version": dace.__version__})
    restored.replace({i: stencil_i})

    assert "i" not in restored.free_symbols
    assert restored.ranges[0][0] == 1
    assert restored.ranges[0][1] == 1
    assert restored.num_elements() == 1

    sdfg = dace.SDFG("scalar_memlet_connector_after_symbolic_roundtrip")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_scalar("B", dace.float64)
    state = sdfg.add_state()
    read = state.add_read("A")
    tasklet = state.add_tasklet("use_scalar", {"inp"}, {"out"}, "out = inp")
    write = state.add_write("B")
    state.add_edge(read, None, tasklet, "inp", dace.Memlet(data="A", subset=restored))
    state.add_edge(tasklet, "out", write, None, dace.Memlet("B[0]"))

    infer_connector_types(sdfg)

    assert tasklet.in_connectors["inp"] == dace.float64


def test_list_property_symbolic_type_json_roundtrip_supports_plain_names():
    prop = ListProperty(element_type=sympy.Basic)

    assert prop.to_json(["START"]) == ["$START"]

    restored = prop.from_json(prop.to_json(["START"]), {"version": dace.__version__})

    assert len(restored) == 1
    assert restored[0] == symbolic.symbol("START")


def test_dict_property_symbolic_type_json_roundtrip_supports_plain_names():
    prop = DictProperty(key_type=str, value_type=sympy.Basic)

    assert prop.to_json({"N": "N"}) == {"N": "$N"}

    restored = prop.from_json(prop.to_json({"N": "N"}), {"version": dace.__version__})

    assert restored == {"N": symbolic.symbol("N")}


@pytest.mark.parametrize(
    "expr",
    [
        sympy.Add(
            symbolic.TypedConstant(np.int16(10)),
            sympy.Mul(sympy.S.NegativeOne, symbolic.symbol("i"), evaluate=False),
            evaluate=False,
        ),
        sympy.Mul(symbolic.TypedConstant(np.int16(10)), symbolic.symbol("i"), evaluate=False),
        sympy.Mul(
            symbolic.TypedConstant(np.int16(10)), sympy.Pow(symbolic.symbol("i"), -1, evaluate=False), evaluate=False
        ),
        sympy.Pow(symbolic.TypedConstant(np.int16(10)), symbolic.symbol("i"), evaluate=False),
        sympy.Mod(symbolic.symbol("i"), symbolic.TypedConstant(np.int16(3)), evaluate=False),
    ],
)
def test_typed_binary_operator_roundtrip_preserves_serialization(expr):
    serialized = symbolic.serialize_symbolic(expr)
    restored = symbolic.deserialize_symbolic(serialized)

    assert symbolic.serialize_symbolic(restored) == serialized


# Passes here because this branch folds a symbol's dtype into its sympy identity, so two same-name
# symbols of different dtypes do not share a cache key. On main they do, and this fails.
def test_symbol_dtype_survives_a_sympy_cache_eviction():
    """A symbol's dtype is not part of what SymPy hashes it by, so two same-name symbols of different
    dtypes share one cache key, and whichever built an expression first owns it.

    That alone is symmetric -- both sides of a round-trip read the same wrong symbol and the
    serialization still matches. The eviction below is what makes it observable: the expression the
    caller holds keeps its own symbol, while the cache entry behind that key is rebuilt around the
    other one, and the deserializer is handed that instead of what it asked for.
    """
    expr = sympy.Mod(symbolic.symbol("cache_probe"), symbolic.TypedConstant(np.int16(3)), evaluate=False)
    try:
        # A long enough session evicts this expression from SymPy's bounded cache ...
        clear_cache()
        # ... and the next builder of the same key is the same name at another dtype.
        sympy.Mod(symbolic.symbol("cache_probe", dace.int64), symbolic.TypedConstant(np.int16(3)), evaluate=False)

        serialized = symbolic.serialize_symbolic(expr)
        assert serialized == "Mod($cache_probe, 3i16)"

        # Reads back as Mod(symbol($cache_probe, dtype=dace.int64), 3i16).
        assert symbolic.serialize_symbolic(symbolic.deserialize_symbolic(serialized)) == serialized
    finally:
        clear_cache()


def test_plain_integer_roundtrip_converts_to_sympy_integer():
    restored = symbolic.deserialize_symbolic(symbolic.serialize_symbolic(sympy.Integer(10)))

    assert restored == 10
    assert isinstance(restored, sympy.Integer)


def test_plain_sympy_integer_serializes_without_typed_suffix():
    assert symbolic.serialize_symbolic(sympy.Integer(42)) == "42"


@pytest.mark.parametrize("value", [-7, 2**80])
def test_plain_python_integer_deserialization_uses_sympy_integer(value):
    restored = symbolic.deserialize_symbolic(value)

    assert restored == value
    assert isinstance(restored, sympy.Integer)


def test_untyped_literals_keep_plain_sympy_form():
    """Untyped literals deserialize to plain SymPy numbers (no implicit
    DaCe-typing)."""
    assert symbolic.deserialize_symbolic("5") == sympy.Integer(5)
    assert isinstance(symbolic.deserialize_symbolic("5"), sympy.Integer)
    assert isinstance(symbolic.deserialize_symbolic("5.0"), sympy.Float)


@pytest.mark.parametrize(
    "text,ctype",
    [
        ("double(5)", "double"),  # float64 cast-wrapper form
        ("int(5)", "int"),  # int32 cast-wrapper form
        ("float(5)", "float"),  # float32
        ("int64_t(5)", "int64_t"),  # explicit-suffix dtype as a ctype cast
    ],
)
def test_cpp_ctype_cast_parses_to_typed_constant(text, ctype):
    """``double(5)``/``int(5)`` (the C++ printer's cast fallback) must round-trip
    into a TypedConstant."""
    restored = symbolic.deserialize_symbolic(text)
    assert isinstance(restored, symbolic.TypedConstant), text
    assert restored.dtype.ctype == ctype


# Min and Max resolve through the same `_functions` entries and print through the same generic
# StrPrinter path, so the op is an axis nothing branches on: each is paired with two literals
# rather than swept against all four.
@pytest.mark.parametrize(
    "op,literal",
    [
        ("Min", "5.0"),  # untyped float
        ("Max", "5.0f64"),  # float-valued typed literal
        ("Min", "5f32"),  # integer-valued literal with a float suffix
        ("Max", "7f64"),  # the normalized form test_minmax_with_ctype_cast_int_literal... produces
    ],
)
def test_minmax_with_float_literal_roundtrip(op, literal):
    serialized = f"{op}({literal}, $N)"
    restored = symbolic.deserialize_symbolic(serialized)
    assert symbolic.serialize_symbolic(restored) == serialized


def test_minmax_with_ctype_cast_int_literal_normalizes_then_stable():
    first = symbolic.serialize_symbolic(symbolic.deserialize_symbolic("Max(double(7), 5.0)"))
    assert first == "7f64"
    second = symbolic.serialize_symbolic(symbolic.deserialize_symbolic(first))
    assert first == second


@pytest.mark.parametrize(
    "serialized",
    [
        "5i16",  # integer suffix (width is a table lookup, not a branch)
        "5f32",  # float suffix, integer-valued: `looks_like_float` False
        "5.0f64",  # float suffix, float-valued: `looks_like_float` True
        "(3.0 + 4.0j)c128",
        "(3.0 - 4.0j)c128",  # negative imaginary part: the `op` branch of the printer
        "(-3.0 + 4.0j)c128",  # negative real part: the `-?` of the regex's `re` group
        "(3.0 + 4.0j)c64",  # the c64/c128 suffix branch
        "(4.0j)c128",  # zero real part: the pure-imaginary printer branch / absent `re` group
        "(-4.0j)c128",  # ... and its sign branch
    ],
)
def test_typed_constant_canonical_form_roundtrips(serialized):
    restored = symbolic.deserialize_symbolic(serialized)
    assert isinstance(restored, symbolic.TypedConstant)
    assert symbolic.serialize_symbolic(restored) == serialized


# `dace.complex128(complex(re, im))` is what `_rewrite_typed_complex` hands the AST parser for every
# `(...)c128` literal, so `test_typed_constant_canonical_form_roundtrips` already drives that form
# with both signs; `complex(3.0, 4.2)` unwrapped is driven by
# `test_complex_constant_parse_save_roundtrip`. Only the forms no other test writes stay here.
@pytest.mark.parametrize(
    "input_form,canonical",
    [
        ("4j", "(4.0j)c128"),  # bare Python imaginary literal
        ("-4j", "(-4.0j)c128"),  # ... negated, i.e. `_negate` on a complex TypedConstant
        ("(0.0 + 4.0j)c128", "(4.0j)c128"),  # explicit zero real part collapses
        ("dace.complex64(complex(3.0, 4.0))", "(3.0 + 4.0j)c64"),  # cast wrapper, non-default width
    ],
)
def test_legacy_complex_form_normalizes_to_canonical_suffix(input_form, canonical):
    first = symbolic.serialize_symbolic(symbolic.deserialize_symbolic(input_form))
    assert first == canonical
    second = symbolic.serialize_symbolic(symbolic.deserialize_symbolic(first))
    assert first == second


def _roundtrip(expr):
    """Return (first serialization, serialization after one parse round-trip)."""
    s1 = symbolic.serialize_symbolic(expr)
    # FIX: Use deserialize_symbolic instead of pystr_to_symbolic
    s2 = symbolic.serialize_symbolic(symbolic.deserialize_symbolic(s1))
    return s1, s2


def _ceiling_triangular():
    tN1 = symbolic.symbol("tN1")
    tk1 = symbolic.symbol("tk1", dace.int64)
    return sympy.ceiling(sympy.Rational(1, 2) * (1 + tk1) * tN1 - sympy.Rational(1, 2) * tN1 * tk1)


def _floor_triangular():
    tN2 = symbolic.symbol("tN2")
    tk2 = symbolic.symbol("tk2", dace.int64)
    return sympy.floor(sympy.Rational(1, 2) * (1 + tk2) * tN2 - sympy.Rational(1, 2) * tN2 * tk2)


def _mixed_unevaluated_sum():
    ta1, tb1, tc1 = symbolic.symbol("ta1"), symbolic.symbol("tb1"), symbolic.symbol("tc1")
    return sympy.Rational(1, 2) * (ta1 + tb1) * tc1 - sympy.Rational(1, 2) * tc1 * tb1 + ta1 * (tb1 + 1)


def _nested_ceiling():
    tN1 = symbolic.symbol("tN3")
    tk1 = symbolic.symbol("tk3", dace.int64)
    inner = sympy.ceiling((tN1 - 1) * (1 + tk1) - tN1 * tk1)
    return sympy.ceiling(sympy.Rational(1, 2) * inner + tN1)


def _stencil_bound_min():
    tN5, tb2 = symbolic.symbol("tN4"), symbolic.symbol("tb2")
    return sympy.Min(tN5 - 1, tb2 + 31) + 1


def _max_of_integers():
    ta3 = symbolic.symbol("t_out_range_0", integer=True)
    tb3 = symbolic.symbol("t_out_range_1", integer=True)
    return sympy.Max(ta3, tb3)


def _mul_with_transcendental_coeff():
    # An `is_number` factor (pi) must print as its own factor, not fold into the numeric
    # coefficient -- folding it makes the Mul printer recurse forever.
    return 3 * sympy.pi * symbolic.symbol("ttrc")


def _mul_with_imaginary_unit():
    # Exercises both the Mul printer (I is `is_number`) and `I` deserialization.
    return 2 * sympy.I * symbolic.symbol("timg")


def _mul_with_sqrt_coeff():
    # sqrt(2) must deserialize back to the real Pow (not an undefined ``sqrt`` function),
    # otherwise its sort key flips against the symbol on the round-trip.
    return 3 * sympy.sqrt(2) * symbolic.symbol("tsqrt")


def _sum_with_symbolic_limits():
    size, index = symbolic.symbol("size", dace.int64), symbolic.symbol("index")
    return sympy.Sum(sympy.ceiling(2 ** (size - index - 1)), (index, 0, size - 1))


def _nested_sum():
    size, row, column = (symbolic.symbol(name, dace.int64) for name in ("size", "row", "column"))
    return 2 * sympy.Sum(sympy.ceiling(size / (row + column)), (row, 1, column), (column, 1, size)) + 1


def _product_with_symbolic_limits():
    size, index = symbolic.symbol("size", dace.int64), symbolic.symbol("index")
    return sympy.Product(index**2 + 1, (index, 1, size))


def _piecewise_geometric_sum():
    base = symbolic.symbol("base", dace.int64, positive=True)
    size, index = symbolic.symbol("size", dace.int64, positive=True), symbolic.symbol("index")
    result = sympy.Sum(base ** (size - index - 1), (index, 0, size - 1)).doit()
    assert result.has(sympy.Piecewise)
    return result


def _piecewise_with_logical_conditions():
    first, second, third = (symbolic.symbol(name) for name in ("first", "second", "third"))
    return sympy.Piecewise(
        (first, sympy.And(first > 0, second > 0, third > 0)),
        (second, sympy.Or(first > 1, sympy.And(second > 1, third > 1))),
        (third, True),
    )


CEILING_AND_SIMILAR = {
    "ceiling_triangular": _ceiling_triangular,
    "floor_triangular": _floor_triangular,
    "mixed_unevaluated_sum": _mixed_unevaluated_sum,
    "nested_ceiling": _nested_ceiling,
    "stencil_bound_min": _stencil_bound_min,
    "max_of_integers": _max_of_integers,
    "mul_with_transcendental_coeff": _mul_with_transcendental_coeff,
    "mul_with_imaginary_unit": _mul_with_imaginary_unit,
    "mul_with_sqrt_coeff": _mul_with_sqrt_coeff,
    "sum_with_symbolic_limits": _sum_with_symbolic_limits,
    "nested_sum": _nested_sum,
    "product_with_symbolic_limits": _product_with_symbolic_limits,
    "piecewise_geometric_sum": _piecewise_geometric_sum,
    "piecewise_with_logical_conditions": _piecewise_with_logical_conditions,
}


@pytest.mark.parametrize("cast", ("int", "float", "double"))
@pytest.mark.parametrize("argument", ("n", "0.5*n", "n + 1"))
def test_casts_of_symbolic_expressions_are_kept(cast: str, argument: str):
    """A cast of an expression with symbols is neither replaced by another function nor removed."""
    expression = symbolic.pystr_to_symbolic(f"{cast}({argument}) + 1")
    serialized = symbolic.serialize_symbolic(expression)
    restored = symbolic.deserialize_symbolic(serialized)
    assert restored == expression
    assert symbolic.serialize_symbolic(restored) == serialized
    assert symbolic.symstr(restored, cpp_mode=True) == symbolic.symstr(expression, cpp_mode=True)


def test_cast_of_floating_point_symbol_is_kept():
    """Without the cast, the expression would have another value."""
    symbol = symbolic.symbol("x", dace.float64)
    expression = symbolic.pystr_to_symbolic("int(x)", symbol_map={"x": symbol})
    restored = symbolic.deserialize_symbolic(symbolic.serialize_symbolic(expression))
    assert restored.func.__name__ == "int"
    (argument,) = restored.args
    # The SDFG stores the type of the symbol
    assert argument == symbol


@pytest.mark.parametrize("build", CEILING_AND_SIMILAR.values(), ids=list(CEILING_AND_SIMILAR))
def test_serialization_is_fixed_point(build):
    """serialize -> parse -> serialize must be byte-identical (and idempotent)."""
    expr = build()
    s1, s2 = _roundtrip(expr)
    assert s2 == s1, f"round-trip changed the serialization:\n  first: {s1!r}\n  again: {s2!r}"
    # A second pass must not drift either.
    # FIX: Use deserialize_symbolic instead of pystr_to_symbolic
    s3 = symbolic.serialize_symbolic(symbolic.deserialize_symbolic(s2))
    assert s3 == s1


#: A free symbol name can only be lost to the `$` escape or to an identifier the parser resolves to
#: something that is not a symbol -- not to the arithmetic shape wrapped around it. These four cover
#: the typed `symbol($x, dtype=...)` form, the bare `$x` form, and a symbol standing next to each of
#: the two resolved constants (`pi`, `I`). Every entry of `CEILING_AND_SIMILAR` still runs above.
NAME_PRESERVING_SHAPES = (
    "ceiling_triangular",
    "max_of_integers",
    "mul_with_transcendental_coeff",
    "mul_with_imaginary_unit",
)


@pytest.mark.parametrize("name", NAME_PRESERVING_SHAPES)
def test_roundtrip_preserves_free_symbol_names(name):
    expr = CEILING_AND_SIMILAR[name]()
    # FIX: Use deserialize_symbolic instead of pystr_to_symbolic
    reparsed = symbolic.deserialize_symbolic(symbolic.serialize_symbolic(expr))
    assert {s.name for s in reparsed.free_symbols} == {s.name for s in expr.free_symbols}


def test_standalone_fraction_deserializes_without_stray_identity():
    """A numeric quotient must fold to a reduced Number, not ``Mul(1, 1/3)``."""
    reparsed = symbolic.deserialize_symbolic("1/3")
    assert not isinstance(reparsed, sympy.Mul)
    assert reparsed == sympy.Rational(1, 3)


def test_imaginary_unit_roundtrips():
    """The serializer emits ``I`` for ``sympy.I``; it must deserialize back to it."""
    assert symbolic.deserialize_symbolic("I") is sympy.I
    expr = 3 + 4 * sympy.I
    assert symbolic.deserialize_symbolic(symbolic.serialize_symbolic(expr)) == expr


def test_sqrt_deserializes_to_real_sqrt():
    """``sqrt(2)`` must parse to the real Pow, not an opaque ``Function('sqrt')``."""
    reparsed = symbolic.deserialize_symbolic("sqrt(2)")
    assert not isinstance(reparsed, sympy.core.function.AppliedUndef)
    assert reparsed == sympy.sqrt(2)


def test_add_order_independent_of_arg_order():
    """Pinpoints the printer: term order must not depend on Add arg order."""
    N = symbolic.symbol("N")
    k = symbolic.symbol("k", dace.int64)
    t1 = sympy.Rational(1, 2) * (1 + k) * N
    t2 = -sympy.Rational(1, 2) * N * k
    assert symbolic.serialize_symbolic(sympy.Add(t1, t2, evaluate=False)) == symbolic.serialize_symbolic(
        sympy.Add(t2, t1, evaluate=False)
    )


def test_reparsed_symbols_carry_no_extra_assumptions():
    """A reparsed symbol is only assumed real."""
    expr = _max_of_integers()
    reparsed = symbolic.deserialize_symbolic(symbolic.serialize_symbolic(expr))
    assert sympy.srepr(reparsed) == sympy.srepr(expr)
    assert all(s.assumptions0 == symbolic.symbol(s.name).assumptions0 for s in reparsed.free_symbols)


def test_sdfg_json_roundtrip_is_fixed_point():
    """Faithful reproduction of the original `test.sdfg` vs `test2.sdfg` mismatch.

    A symbolic array shape serializes through the same SymbolicProperty path as
    memlet volumes / num_accesses. If `add_array` rejects the ceiling shape on
    your branch, attach `volume` to a Memlet's `volume` instead and round-trip
    that Memlet's `to_json` / `from_json`.
    """
    N = symbolic.symbol("N", dace.int64)
    k = symbolic.symbol("k", dace.int64)
    volume = sympy.ceiling(sympy.Rational(1, 2) * (1 + k) * N - sympy.Rational(1, 2) * N * k)

    sdfg = dace.SDFG("roundtrip_determinism")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("A", [volume], dace.float64)

    j1 = sdfg.to_json()
    j2 = dace.SDFG.from_json(j1).to_json()
    assert json.dumps(j1, sort_keys=True) == json.dumps(j2, sort_keys=True)


def test_a_float_symbolic_property_keeps_its_value_through_a_load():
    """Loading sets every property again, and setting one used to re-parse it through ``str``.

    ``str`` prints a 53-bit ``Float`` at 15 significant digits, so a value needing 17 came back as a
    DIFFERENT double: the FFT node's ``factor`` of 1/21 loaded as 0.0476190476190476. The value is
    checked, not only the JSON, because the wire text is written through ``float()`` and would have
    hidden the rounding until the loaded SDFG was saved again.
    """
    sdfg = dace.SDFG("float_property_roundtrip")
    sdfg.add_array("A", [21], dace.float64)
    state = sdfg.add_state()
    edge = state.add_edge(state.add_read("A"), None, state.add_write("A"), None, dace.Memlet("A[0:21]"))
    edge.data.volume = 1 / 21

    j1 = sdfg.to_json()
    loaded = dace.SDFG.from_json(j1)
    (loaded_edge,) = list(loaded.states())[0].edges()

    assert float(loaded_edge.data.volume) == 1 / 21
    assert json.dumps(j1, sort_keys=True) == json.dumps(loaded.to_json(), sort_keys=True)


def test_stale_version_stamp_with_dollar_escape_still_deserializes():
    """A `$name` escape can only come from a writer at/after the wire version that introduced it
    (see `DaceSympySerializer._print_Symbol`): a DaCe symbol name is a valid Python identifier, so
    no older writer could ever emit one. A file stamped below that wire version but carrying the
    escape anyway has a lying stamp, and the old-format branch must still parse it correctly
    instead of raising a SympifyError and falling back to a `SerializableObject` placeholder.
    """
    json_range = {
        "type": "Range",
        "ranges": [{"start": "0", "end": "-1 + $klon", "step": "1", "tile": "1"}],
    }
    restored = subsets.Range.from_json(json_range, {"version": "2.0.0a3"})
    assert isinstance(restored, subsets.Range)
    _, end, _ = restored.ranges[0]
    (end_sym,) = end.free_symbols
    assert isinstance(end_sym, symbolic.symbol)
    assert end_sym.name == "klon"


def test_stale_version_stamp_numeric_values_still_deserialize():
    """Companion to the `$`-escape regression: a symbolic property on the sub-2.0.0a4 branch also
    receives plain JSON numbers (not just strings) for e.g. a Memlet volume or a loop's `executions`.
    The `$`-escape sniff must stay a no-op for those instead of calling a string-only regex on them.
    """
    prop = SymbolicProperty(default=0)
    stale_context = {"version": "2.0.0a3"}
    assert prop.from_json(5, context=stale_context) == 5
    assert float(prop.from_json(2.5, context=stale_context)) == 2.5


_CLOUDSC = os.path.join(os.path.dirname(__file__), "sdfg", "data", "sdfg_reconstruction", "cloudsc_simplified.sdfgz")


@pytest.mark.skipif(not os.path.exists(_CLOUDSC), reason="CloudSC fixture not present")
def test_cloudsc_fixture_deserializes_to_real_sdfg_despite_stale_version_stamp():
    """Regression test for the actual fixture: it is stamped `dace_version=2.0.0a3` (below the
    typed-wire cutoff) yet its shape/stride expressions already carry `$name` escapes -- the
    combination that used to warn `Failed to deserialize element` 8000+ times and then hand back a
    `SerializableObject` in place of a `ControlFlowBlock`.
    """
    with gzip.open(_CLOUDSC, "rt") as f:
        stamp = json.loads(f.read())["dace_version"]
    assert parse_version(stamp) < parse_version("2.0.0a4"), (
        "fixture must still carry a stale stamp for this regression to be meaningful"
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg = dace.SDFG.from_file(_CLOUDSC)

    assert isinstance(sdfg, dace.SDFG)
    for node, _ in sdfg.all_nodes_recursive():
        assert not isinstance(node, dace.serialize.SerializableObject)


def test_typed_symbol_survives_a_poisoned_sympy_cache():
    """A same-name symbol of another dtype must not be handed back by SymPy's global ``@cacheit`` LRUs."""
    sympy.Mod(symbolic.symbol("cached_i", dace.int64), symbolic.TypedConstant(np.int16(3)))
    expr = sympy.Mod(symbolic.symbol("cached_i"), symbolic.TypedConstant(np.int16(3)), evaluate=False)

    assert symbolic.serialize_symbolic(expr) == "Mod($cached_i, 3i16)"


@pytest.mark.parametrize(
    "build",
    [
        _sum_with_symbolic_limits,
        _product_with_symbolic_limits,
        _piecewise_with_logical_conditions,
    ],
)
def test_tuple_arguments_roundtrip_to_equal_expression(build):
    """The limits of a sum or product and the branches of a piecewise expression must keep their SymPy types."""
    expr = build()
    restored = symbolic.deserialize_symbolic(symbolic.serialize_symbolic(expr))
    assert type(restored) is type(expr)
    assert restored == expr
    replacements = dict.fromkeys(expr.free_symbols, 3)
    assert restored.subs(replacements).doit() == expr.subs(replacements).doit()


def test_state_propagation_of_power_loop_json_roundtrip():
    """
    The number of executions of a loop whose range is a power of an outer iterator is a sum with no closed form.

    The propagation pass is applied directly, so that the test does not depend on when DaCe chooses to run it.
    """
    base = dace.symbol("base", dtype=dace.int64, integer=True, positive=True)
    size = dace.symbol("size", dtype=dace.int64, integer=True, positive=True)

    @dace.program
    def power_loop(values: dace.float64[20]):
        for row in range(size):
            for column in range(base ** (size - row - 1)):
                values[row] += column

    def inner_loop_executions(sdfg: dace.SDFG) -> sympy.Basic:
        (inner_loop,) = [
            region
            for region in sdfg.all_control_flow_regions()
            if isinstance(region, LoopRegion) and isinstance(region.parent_graph, LoopRegion)
        ]
        return inner_loop.start_block.executions

    sdfg = power_loop.to_sdfg(simplify=True)
    Pipeline([StatePropagation()]).apply_pass(sdfg, {})
    assert inner_loop_executions(sdfg).has(sympy.Sum)

    before = sdfg.to_json()
    restored_sdfg = dace.SDFG.from_json(before)
    assert json.dumps(before, sort_keys=True) == json.dumps(restored_sdfg.to_json(), sort_keys=True)

    # Match symbols by name: SDFG serialization gives them the data types that the SDFG declares
    executions = inner_loop_executions(restored_sdfg)
    assert executions.has(sympy.Sum)
    values = {"base": 2, "size": 4}
    concrete_executions = executions.subs({symbol: values[symbol.name] for symbol in executions.free_symbols})
    assert concrete_executions.doit() == 2**3 + 2**2 + 2**1 + 2**0


def test_operator_derived_int_floor_roundtrip_preserves_integerness():
    """The ``__int_floor`` class older SDFG files store must survive
    ``serialize_symbolic`` -> ``deserialize_symbolic`` with its ``is_integer``
    assumption intact, so downstream simplifications and type inferences that
    rely on the floor being an integer are not silently lost."""
    expr = symbolic.deserialize_symbolic("__int_floor($upper_i, 2)")
    assert expr.func.__name__ == "__int_floor"
    assert expr.is_integer is True

    restored = symbolic.deserialize_symbolic(symbolic.serialize_symbolic(expr))

    assert restored.func is expr.func
    assert restored.is_integer is True


@pytest.mark.parametrize("expr_str", ["a & b", "a | b", "a ^ b", "~a", "a << b", "a >> b"])
def test_operator_derived_function_roundtrip_preserves_class_identity(expr_str):
    """Every ``__``-prefixed operator-derived class must round-trip through
    serialization to the same class (not an opaque ``sympy.Function``),
    so the printer's ``name.startswith('__')`` check still recognizes them
    as operators."""
    expr = symbolic.pystr_to_symbolic(expr_str)
    assert type(expr).__name__.startswith("__")

    restored = symbolic.deserialize_symbolic(symbolic.serialize_symbolic(expr))

    assert type(restored) is type(expr)


@pytest.mark.parametrize("cast_name", ["int64", "uint16", "bool_", "float32"])
def test_typecast_roundtrip_preserves_class_identity(cast_name):
    """A ``dace.<type>(x)`` cast deserializes to its cast class, not an opaque ``sympy.Function`` of unknown kind."""
    expr = symbolic.pystr_to_symbolic(f"{cast_name}(a)")

    restored = symbolic.deserialize_symbolic(symbolic.serialize_symbolic(expr))

    assert type(restored) is type(expr)
    assert type(expr).__name__ == cast_name
    assert restored.is_integer is expr.is_integer


def test_ceiling_of_roundtripped_floor_division_simplifies():
    """The symbolic expression: ``ceiling(py_floor(a, b) - c)`` must collapse
    back to ``py_floor(a, b) - c`` after a serialize/deserialize round-trip:
    the round-tripped ``py_floor`` is still integer, and ``c`` is an integer
    by the facts the expression is simplified under."""
    # ``symbol // 2`` is SymPy's ``floor`` (only ``SymExpr`` defines ``__floordiv__``), which is
    # integer on its own; the operator class only appears when the expression is parsed.
    expr = symbolic.pystr_to_symbolic("upper_i // 2 - lower_i")
    assert any(type(f) is symbolic.py_floor for f in expr.atoms(sympy.Function))

    restored = symbolic.deserialize_symbolic(symbolic.serialize_symbolic(expr))
    integers = symbolic.Facts((), frozenset({"upper_i", "lower_i"}))

    assert symbolic.simplify(sympy.ceiling(restored), integers) == restored


def test_stored_ceiling_in_map_bound_lowers_to_an_integer_expression():
    """A stored ``ceiling`` must not reach the loop bound as a call.

    An SDFG saved before the operator classes round-tripped carries ``ceiling(__int_floor(...))``
    where the live expression had folded it. ``ceil`` breaks OpenMP's canonical loop form by
    returning ``double``, and the runtime's ``ceiling`` has no overload for 64-bit integers.
    """
    sdfg = dace.SDFG("stored_ceiling")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [dace.symbol("N", dace.int64)], dace.float64)
    state = sdfg.add_state()
    end = symbolic.deserialize_symbolic("ceiling(__int_floor($N, 2)) - 1")
    assert end.atoms(sympy.ceiling)
    me, mx = state.add_map("m", {"i": subsets.Range([(0, end, 1)])})
    tasklet = state.add_tasklet("t", {}, {"o"}, "o = 1.0")
    state.add_edge(me, None, tasklet, None, dace.Memlet())
    state.add_edge(tasklet, "o", mx, None, dace.Memlet("A[i]"))
    state.add_edge(mx, None, state.add_write("A"), None, dace.Memlet("A[0:N]"))

    code = sdfg.generate_code()[0].clean_code
    loops = [line.strip() for line in code.splitlines() if "for (int64_t i" in line]
    assert loops
    assert all("ceil" not in line for line in loops), loops


def unevaluated_execution_count() -> sympy.Sum:
    # The shape StatePropagation leaves on a skewed inner loop: ``doit`` cannot sum over a Min bound.
    n = symbolic.symbol("N", dtype=dace.int64)
    it = symbolic.symbol("it", dtype=dace.int64)
    return sympy.Sum(sympy.Min(n - 1, it + 64) - it, (it, 0, n - 1))


def filled_sdfg_counting_executions_as_a_sum(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_array("A", [dace.symbol("N", dace.int64)], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet("fill", {"i": "0:N"}, {}, "o = i", {"o": dace.Memlet("A[i]")}, external_edges=True)
    state.executions = unevaluated_execution_count()
    return sdfg


def test_a_state_counting_its_executions_as_an_unevaluated_sum_survives_json():
    sdfg = filled_sdfg_counting_executions_as_a_sum("sum_executions_json")
    expected = unevaluated_execution_count()

    restored = dace.SDFG.from_json(sdfg.to_json()).start_block.executions

    assert isinstance(restored, sympy.Sum)
    assert restored == expected
    assert restored.limits == expected.limits
    assert symbolic.serialize_symbolic(restored) == symbolic.serialize_symbolic(expected)


def test_an_sdfg_whose_state_executions_is_an_unevaluated_sum_compiles_under_the_serialization_check():
    sdfg = filled_sdfg_counting_executions_as_a_sum("sum_executions_compile")
    values = np.zeros(8)

    with dace.config.set_temporary("testing", "serialization", value=True):
        sdfg(A=values, N=8)

    assert np.array_equal(values, np.arange(8, dtype=np.float64))


def test_a_loaded_sum_or_product_equals_the_one_built_in_memory():
    """sympy compares an Add or a Mul by its argument tuple, so a loaded ``klon*(klev + 1)`` whose factors come
    back in another order is unequal to the same product built in memory, and a loaded container no longer
    matches the nested SDFG connector that describes it."""
    klon, klev, n = dace.symbol("klon"), dace.symbol("klev"), dace.symbol("n")
    for built in (klon * (klev + 1), 2 * klon * (klev + 1) - 3, 3 * n**2 + klon * (n + 1) * (klev - 2)):
        loaded = symbolic.deserialize_symbolic(symbolic.serialize_symbolic(built))
        assert loaded == built
        assert loaded.args == built.args

    sdfg = dace.SDFG("loaded_strides")
    sdfg.add_array("a", [5, klev + 1, klon], dace.float64)
    loaded = dace.SDFG.from_json(sdfg.to_json()).arrays["a"]
    assert loaded.strides == sdfg.arrays["a"].strides
    assert loaded.is_equivalent(sdfg.arrays["a"])


if __name__ == "__main__":
    pytest.main([__file__])
