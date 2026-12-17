# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Round-trip tests for symbolic expressions through ``pystr_to_symbolic`` and ``symstr``
(and through interstate-edge serialization), covering subscripts, operators, infinities,
NaN, booleans and float precision."""

import numpy
import sympy

import dace
from dace import subsets, symbolic
from dace.frontend.python import astutils
from dace.frontend.python.newast import _subset_has_indirection
from dace.symbolic import arrays, bitwise_or, free_symbols_and_functions, pystr_to_symbolic, symstr
from dace.transformation.passes import contract_facts


def _roundtrip(s, cpp_mode=False):
    return symstr(pystr_to_symbolic(s), cpp_mode=cpp_mode)


def _idempotent(s):
    once = symstr(pystr_to_symbolic(s))
    return once == symstr(pystr_to_symbolic(once))


def test_operator_roundtrip_renders_operator():
    # The Python operators round-trip back to operators, not to ``func(a, b)``.
    cases = {"~C": "~", "a & b": "&", "a | b": "|", "a ^ b": "^", "a << b": "<<", "a >> b": ">>"}
    for expr, op in cases.items():
        out = _roundtrip(expr)
        assert op in out
        assert "bitwise" not in out and "shift" not in out
        assert _idempotent(expr)


def test_ternary_roundtrip():
    assert _roundtrip("b if c else d") == "(((b) if (c) else (d)))"
    assert _idempotent("b if c else d")


def test_floordiv_roundtrip():
    # ``//`` in an SDFG string is C's truncating ``int_floor``: it round-trips to ``//`` in Python and lowers to ``/`` in
    # C++; an explicit int_floor(a, b) keeps its function spelling in Python. Python's floored ``//`` is ``py_floor``,
    # which keeps its function spelling in both.
    assert _roundtrip("a // b") == "(((a) // (b)))"
    assert _roundtrip("a // b", cpp_mode=True) == "(((a) / (b)))"
    assert _roundtrip("4 // b", cpp_mode=True) == "(((4) / (b)))"
    assert _idempotent("a // b")
    assert _roundtrip("int_floor(a, b)") == "(int_floor(a, b))"
    assert _roundtrip("int_floor(a, b)", cpp_mode=True) == "(((a) / (b)))"
    assert _roundtrip("py_floor(a, b)") == "(py_floor(a, b))"
    assert _roundtrip("py_floor(a, b)", cpp_mode=True) == "(py_floor(a, b))"


def test_cpp_lowering():
    # The operators must lower to the identical C++ operators.
    assert _roundtrip("a << b", cpp_mode=True) == "(((a) << (b)))"
    assert _roundtrip("a >> b", cpp_mode=True) == "(((a) >> (b)))"
    assert _roundtrip("a & b", cpp_mode=True) == "(((a) & (b)))"
    assert _roundtrip("a | b", cpp_mode=True) == "(((a) | (b)))"
    assert _roundtrip("~c", cpp_mode=True) == "((~(c)))"
    assert _roundtrip("b if c else d", cpp_mode=True) == "(((c) ? (b) : (d)))"


def test_operator_uses_internal_variant():
    # ``|`` parses to the ``__``-prefixed internal variant (still an instance of the
    # bare class) so it round-trips to the operator.
    op = pystr_to_symbolic("a | b")
    assert str(op.func) == "__bitwise_or"
    assert isinstance(op, bitwise_or)


def test_head_isinstance_is_backend_independent():
    # A DaCe head class states a DaCe contract ("this is an ITE"), not a sympy implementation
    # detail, so `isinstance` against it must answer the same whichever engine built the value.
    # Getting this wrong is silent: a pass asking `isinstance(x, Subscript)` just takes its
    # not-a-subscript branch, so the map-range array bound went un-hoisted rather than erroring.
    import dace.symbolic as symbolic_module

    internal_or = symbolic_module.__dict__["__bitwise_or"]
    internal_floor = symbolic_module.__dict__["__int_floor"]
    # Structural heads: the engine may hold `py_floor` as a division node rather than a named call.
    assert isinstance(pystr_to_symbolic("py_floor(a, 8)"), symbolic.py_floor)
    assert isinstance(pystr_to_symbolic("int_ceil(a, 8)"), symbolic.int_ceil)
    assert isinstance(pystr_to_symbolic("ITE(c, a, b)"), symbolic.ITE)
    # The operator spelling is an instance of BOTH; the function spelling only of the bare class.
    assert isinstance(pystr_to_symbolic("a | b"), internal_or)
    assert isinstance(pystr_to_symbolic("a | b"), bitwise_or)
    assert not isinstance(pystr_to_symbolic("bitwise_or(a, b)"), internal_or)
    assert isinstance(pystr_to_symbolic("a // 8"), internal_floor)
    # Negatives stay negative -- the protocol widens what counts, it does not answer True broadly.
    assert not isinstance(pystr_to_symbolic("a + b"), symbolic.ITE)
    assert not isinstance(pystr_to_symbolic("a"), bitwise_or)
    assert not isinstance(3, symbolic.ITE)


def test_an_ite_unparses_without_recursing():
    # ``astutils.unparse`` prints a sympy expression with sympy's Python code printer, which looks a
    # printer method up by CLASS NAME: DaCe's ``ITE`` finds sympy's own ``_print_ITE``, whose body
    # is "rewrite to a Piecewise and print that". DaCe's head does not rewrite, so the printer got
    # the same expression back and recursed until the stack ended -- a hang-shaped crash on an
    # interstate condition written as a conditional expression.
    expr = pystr_to_symbolic("ITE(N > 5, N == 0, N == 1)")
    assert isinstance(expr, symbolic.ITE)
    printed = astutils.unparse(expr)
    assert "ITE" in printed and "Piecewise" not in printed
    assert pystr_to_symbolic(printed) == expr


def test_explicit_bitwise_function_prints_as_operator():
    # An explicit ``bitwise_or(a, b)`` prints as the operator in Python too: the backend emits final
    # text with no rewrite pass, so a call would name a function no scope defines. Re-parsing the
    # operator gives the ``__`` variant, which subclasses the bare class. C++ keeps lowering to
    # the operator.
    assert symstr(pystr_to_symbolic("bitwise_or(a, b)")) == "(((a) | (b)))"
    assert symstr(pystr_to_symbolic("bitwise_or(a, b)"), cpp_mode=True) == "(((a) | (b)))"


def test_logical_shift_roundtrip():
    # Logical (zero-fill) shifts have no plain C++ operator: unlike ``<<`` / ``>>``
    # (which sign-extend a signed operand on the right shift) they lower to the
    # ``dace::logical_left_shift`` / ``dace::logical_right_shift`` runtime helpers
    # (dace/math.h), so the function spelling is kept in BOTH Python and C++ mode
    # -- it must not collapse to an operator or to ``x * 2**y``.
    assert _roundtrip("logical_left_shift(a, b)") == "(logical_left_shift(a, b))"
    assert _roundtrip("logical_left_shift(a, b)", cpp_mode=True) == "(logical_left_shift(a, b))"
    assert _roundtrip("logical_right_shift(a, b)") == "(logical_right_shift(a, b))"
    assert _roundtrip("logical_right_shift(a, b)", cpp_mode=True) == "(logical_right_shift(a, b))"


def test_subscript_roundtrip():
    assert _roundtrip("A[i]") == "(A[i])"
    assert _roundtrip("sizes[i, j]") == "(sizes[i, j])"
    assert _idempotent("A[i]") and _idempotent("sizes[i, j]")


def test_subscript_free_symbols_excludes_container():
    # Only the indices are free symbols; the container is a data access.
    assert {str(s) for s in pystr_to_symbolic("A[i]").free_symbols} == {"i"}
    assert {str(s) for s in pystr_to_symbolic("A[i, j]").free_symbols} == {"i", "j"}
    # Regression guard: a numeric-indexed access must not leak the container as a symbol
    # (otherwise it gets mapped to its data descriptor and ``sympify`` raises).
    assert pystr_to_symbolic("num[0]").free_symbols == set()


def test_arrays_helper():
    assert arrays("A[i] + sin(x)") == {"A"}
    assert arrays("a[i, j, k]") == {"a"}
    assert arrays("A[B[i]]") == {"A", "B"}
    assert arrays("a + b") == set()


def test_array_rename_through_subscript():
    # replace / replace_dict / subs must rename an array referenced via Subscript -- the
    # GPU offloading pass relies on this (e.g. A_row -> gpu_A_row).
    e = dace.InterstateEdge(assignments={"x": "A_row[i + 1] - A_row[i]"})
    e.replace("A_row", "gpu_A_row")
    assert arrays(e.assignments["x"]) == {"gpu_A_row"}

    e2 = dace.InterstateEdge(assignments={"x": "A_row[i]"})
    e2.replace_dict({"A_row": "gpu_A_row"})
    assert e2.assignments["x"] == "gpu_A_row[i]"

    renamed = pystr_to_symbolic("A_row[i]").subs(symbolic.symbol("A_row"), symbolic.symbol("gpu_A_row"))
    assert arrays(renamed) == {"gpu_A_row"}


def test_struct_member_subscript():
    # A struct-member array access (``a.b[i]``, nested ``A.B.C[0]``): only the indices
    # are free symbols, the full member path is reported by ``arrays``, and the struct
    # root must NOT leak into ``Range.free_symbols`` (which previously caused
    # ``SympifyError`` when parsing map ranges).
    e = pystr_to_symbolic("a.b[i]")
    assert {str(s) for s in e.free_symbols} == {"i"}
    assert arrays("a.b[i]") == {"a.b"}
    assert {str(s) for s in subsets.Range([(0, e - 1, 1)]).free_symbols} == {"i"}

    # A is a struct, B a member struct, C a member array.
    assert pystr_to_symbolic("A.B.C[0]").free_symbols == set()
    assert arrays("A.B.C[0]") == {"A.B.C"}
    assert {str(s) for s in pystr_to_symbolic("A.B.C[i]").free_symbols} == {"i"}
    assert {str(s) for s in subsets.Range([(0, pystr_to_symbolic("A.B.C[i]"), 1)]).free_symbols} == {"i"}


def test_free_symbols_and_functions_excludes_arrays():
    # Clean split: ``arrays`` reports the container, ``free_symbols_and_functions`` does not.
    assert free_symbols_and_functions("A[i] + sin(x)") == {"i", "x"}


def test_scalar_versus_array_needs_descriptors():
    # A subscripted access is unambiguously a container; a bare name (possibly a rank-0
    # scalar) is indistinguishable from a symbol, so ``arrays`` reports only the former.
    # Consumers recover scalars by intersecting ``free_symbols_and_functions`` with the
    # SDFG's data descriptors.
    assert arrays("A[i]") == {"A"}
    assert arrays("s") == set()  # ``s`` could be a scalar or a symbol; not decidable here
    descriptors = {"A", "s"}  # both are data containers in this hypothetical SDFG
    referenced = (free_symbols_and_functions("A[i] + s") | arrays("A[i] + s")) & descriptors
    assert referenced == {"A", "s"}  # arrays() -> A; fsf & descriptors -> s


def test_scalar_to_symbol_promotion_moves_scalar_out_of_scalars():
    # A scalar read on an interstate edge is reported by scalars(); after scalar->symbol
    # promotion it is a symbol instead, so scalars() no longer reports it (expression unchanged).
    from dace.transformation.passes import scalar_to_symbol

    sdfg = dace.SDFG("promote_scalar")
    sdfg.add_scalar("s", dace.int32, transient=True)
    sdfg.add_array("A", [20], dace.int32)
    init = sdfg.add_state("init", is_start_block=True)
    init.add_edge(init.add_tasklet("set", {}, {"o"}, "o = 7"), "o", init.add_access("s"), None, dace.Memlet("s[0]"))
    body = sdfg.add_state("body")
    sdfg.add_edge(init, body, dace.InterstateEdge(assignments={"i": "s"}))
    body.add_edge(body.add_tasklet("use", {}, {"o"}, "o = i"), "o", body.add_access("A"), None, dace.Memlet("A[0]"))
    sdfg.add_symbol("i", dace.int32)

    assign = sdfg.edges()[0].data.assignments["i"]
    assert symbolic.scalars(assign, sdfg.arrays) == {"s"}  # 's' is a scalar read on the edge
    assert "s" not in sdfg.symbols

    scalar_to_symbol.ScalarToSymbolPromotion().apply_pass(sdfg, {})

    assert sdfg.edges()[0].data.assignments["i"] == "s"  # expression unchanged
    assert symbolic.scalars("s", sdfg.arrays) == set()  # no longer a scalar descriptor
    assert "s" in sdfg.symbols  # now a symbol


def test_contains_sympy_functions_subscript():
    assert symbolic.contains_sympy_functions(pystr_to_symbolic("A[i]")) is True
    assert symbolic.contains_sympy_functions(pystr_to_symbolic("a + b")) is False
    assert symbolic.contains_sympy_functions(pystr_to_symbolic("a | b")) is False


def test_float_precision_preserved():
    # Floats print at the shortest round-tripping precision.
    assert _roundtrip("3.14") == "3.14"
    assert _roundtrip("0.1") == "0.1"
    # A near-max double (Fortran ``HUGE``) stays finite and at full precision.
    for huge in ("1.79769313486232e+308", "1.7976931348623157e+308", "-1.7976931348623157e+308"):
        assert _roundtrip(huge) == huge
        assert pystr_to_symbolic(huge) not in (sympy.oo, -sympy.oo)


def test_integer_valued_float_not_collapsed():
    # An integer-valued float (e.g. the ``1.0`` clamp in ``min(x, 1.0)``) keeps its
    # ``.0`` and never collapses to an int: collapsing would mix int and float in a
    # Min/Max and silently truncate the result after a serialization round-trip.
    for src in ("0.0", "1.0", "2.0", "5.0", "100.0"):
        assert _roundtrip(src) == src
    # Genuine integers are left untouched.
    for src in ("0", "1", "2", "42"):
        assert _roundtrip(src) == src
    # ``sympy_numeric_fix`` preserves a Python/numpy float as a sympy Float (the int
    # collapse only ever applied to non-float inputs).
    assert isinstance(symbolic.sympy_numeric_fix(1.0), sympy.Float)
    assert isinstance(symbolic.sympy_numeric_fix(2.0), sympy.Float)
    assert isinstance(symbolic.sympy_numeric_fix(1), int)
    # Inside a Min the float clamp survives the parse -> print round-trip.
    assert _idempotent("Min(x, 1.0)")
    assert "1.0" in _roundtrip("Min(x, 1.0)")


def test_integer_valued_float_stays_float():
    # ``min(x, 1.0)`` must not become a mixed int/double ``Min(x, 1)``
    assert symstr(1.0) == "1.0"
    assert symstr(numpy.float64(2.0)) == "2.0"
    assert symstr(sympy.Min(sympy.Symbol("x"), 1.0), cpp_mode=True) == "(Min(1.0, x))"


def test_float_printed_at_round_trip_precision():
    value = 0.1 + 0.2
    assert float(symstr(sympy.Float(value))) == value
    assert float(symstr(sympy.Float(value), cpp_mode=True)) == value


def test_symbolic_property_keeps_float_precision():
    value = 0.1 + 0.2
    memlet = dace.Memlet("A[0]")
    memlet.volume = sympy.Float(value)
    assert float(memlet.volume) == value


def test_infinity_roundtrip():
    assert pystr_to_symbolic("inf") == sympy.oo
    assert pystr_to_symbolic("-inf") == -sympy.oo
    assert _roundtrip("inf") == "inf"
    assert _roundtrip("-inf") == "-inf"
    # Infinity inside an expression resolves to ``oo`` (and ``a - inf`` to ``-oo``).
    assert pystr_to_symbolic("a + inf").has(sympy.oo)
    assert pystr_to_symbolic("a - inf").has(-sympy.oo)


def test_infinity_cpp_lowering():
    assert _roundtrip("inf", cpp_mode=True) == "INFINITY"
    assert _roundtrip("-inf", cpp_mode=True) == "-INFINITY"


def test_fractional_power_cpp_lowering():
    # ``1/2`` and ``1/3`` are integer division in C++: ``pow(M, 1/2)`` would be ``pow(M, 0)``
    assert symstr(pystr_to_symbolic("sqrt(M)"), cpp_mode=True) == "(dace::math::sqrt(M))"
    assert symstr(pystr_to_symbolic("M**(1/3)"), cpp_mode=True) == "(dace::math::rational_pow(M, 1, 3))"
    assert symstr(pystr_to_symbolic("M**(-2/3)"), cpp_mode=True) == "(dace::math::rational_pow(M, -2, 3))"


def test_symbolic_fractional_power_cpp_lowering():
    # ``N/3`` in the exponent is integer division in C++ as well
    assert symstr(pystr_to_symbolic("M**(N/3)"), cpp_mode=True) == "(dace::math::rational_pow(M, N, 3))"
    assert symstr(pystr_to_symbolic("M**(2*N/3)"), cpp_mode=True) == "(dace::math::rational_pow(M, 2*N, 3))"
    assert symstr(pystr_to_symbolic("M**(1/N)"), cpp_mode=True) == "(dace::math::rational_pow(M, 1, N))"


def test_equal_quotient_outside_an_exponent_stays_floored():
    expr = pystr_to_symbolic("M**(N/3) + N/3")
    assert symstr(expr) == "((M) ** (N/3) + py_floor(N, 3))"
    assert symstr(expr, cpp_mode=True) == "(dace::math::rational_pow(M, N, 3) + py_floor(N, 3))"


def test_interstate_fractional_power_is_a_real_power():
    # Interstate assignments lower through ``cppunparse``, not ``symstr``
    sdfg = dace.SDFG("interstate_fractional_power")
    for name in "MN":
        sdfg.add_symbol(name, dace.int64)
    for name in "rstu":
        sdfg.add_symbol(name, dace.float64)
    sdfg.add_array("out", [4], dace.float64)
    first, second = sdfg.add_state(), sdfg.add_state()
    assignments = {"r": "M**(1/3)", "s": "M**(N/3)", "t": "M**(-2/3)", "u": "M**-(N/3)"}
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments=assignments))
    tasklet = second.add_tasklet("w", {}, {"a": None, "b": None, "c": None, "d": None}, "a = r; b = s; c = t; d = u")
    out = second.add_access("out")
    for i, conn in enumerate("abcd"):
        second.add_edge(tasklet, conn, out, None, dace.Memlet(f"out[{i}]"))

    code = sdfg.generate_code()[0].clean_code
    for lowered in (
        "rational_pow(M, 1, 3)",
        "rational_pow(M, N, 3)",
        "rational_pow(M, -2, 3)",
        "rational_pow(M, -(N), 3)",
    ):
        assert f"dace::math::{lowered}" in code

    result = numpy.zeros(4)
    sdfg(out=result, M=27, N=2)
    assert numpy.allclose(result, [3.0, 9.0, 1 / 9, 1 / 9])


def test_nan_roundtrip():
    assert pystr_to_symbolic("nan") is sympy.nan
    assert _roundtrip("nan") == "nan"
    assert _roundtrip("nan", cpp_mode=True) == "NAN"


def test_boolean_preserved_and_distinct_from_int():
    # Booleans round-trip as booleans and stay distinct from the integers 1/0.
    assert _roundtrip("True") == "True"
    assert _roundtrip("False") == "False"
    assert _roundtrip("1") == "1"
    assert _roundtrip("0") == "0"
    parsed = pystr_to_symbolic("True")
    assert isinstance(parsed, symbolic.SymbolicBoolean) and bool(parsed) is True
    assert parsed != pystr_to_symbolic("1")
    assert _roundtrip("True", cpp_mode=True) == "true"


def test_map_range_array_bound_is_hoisted():
    # An array access in a map-range bound must be hoisted to a dynamic-map-input symbol:
    # the range then carries a symbol (not a raw Subscript) and the array is wired as a
    # read. Without this, GPU offloading can't see the array and loop_to_map refuses it.
    N = dace.symbol("N")

    @dace.program
    def maprange(ptr: dace.uint32[N + 1], data: dace.float32[64], out: dace.float32[N]):
        for i in dace.map[0:N]:

            @dace.map(_[ptr[i] : ptr[i + 1]])
            def inner(j):
                d << data[j]
                o >> out(1, lambda x, y: x + y)[i]
                o = d

    sdfg = maprange.to_sdfg()
    inner = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry) and n.map.params == ["j"]]
    assert inner
    for me in inner:
        assert "ptr[" not in str(me.map.range)  # bound hoisted to a symbol, not a raw Subscript
        assert me.map.range.free_symbols  # the range is symbolic


def test_subset_indirection_detects_index_subscript():
    # An index-position array access (a gather, ``data[A_col[j]]``) is indirection;
    # a plain index (``data[j]``) is not. With the head excluded from a Subscript's
    # free_symbols, this detection depends on contains_sympy_functions being
    # Subscript-aware.
    gather = subsets.Range.from_indices([pystr_to_symbolic("A_col[j]")])
    plain = subsets.Range.from_indices([pystr_to_symbolic("j")])
    assert _subset_has_indirection(gather)
    assert not _subset_has_indirection(plain)
    assert pystr_to_symbolic("A_col[j]").free_symbols == {symbolic.symbol("j")}


def test_subset_indirection_detects_nested_and_multidim_subscript():
    # Nested gathers (``data[A[B[j]]]``) and a per-dimension gather (``data[i, A[j]]``)
    # are both indirection; a fully plain multi-dim subset is not.
    assert _subset_has_indirection(subsets.Range.from_indices([pystr_to_symbolic("A[B[j]]")]))
    assert _subset_has_indirection(subsets.Range.from_indices([pystr_to_symbolic("i"), pystr_to_symbolic("A[j]")]))
    assert not _subset_has_indirection(subsets.Range.from_indices([pystr_to_symbolic("i"), pystr_to_symbolic("j")]))


def test_interstate_edge_assignment_roundtrip():
    # Assignments survive save -> load -> save unchanged (idempotent serialization).
    sdfg = dace.SDFG("iedge_roundtrip")
    s0 = sdfg.add_state("s0", is_start_block=True)
    s1 = sdfg.add_state("s1")
    sdfg.add_edge(
        s0,
        s1,
        dace.InterstateEdge(
            assignments={
                "p": "a | b",
                "q": "True",
                "r": "1",
                "s": "1.79769313486232e+308",
            }
        ),
    )

    reloaded = dace.SDFG.from_json(sdfg.to_json())
    twice = dace.SDFG.from_json(reloaded.to_json())
    assert reloaded.edges()[0].data.assignments == twice.edges()[0].data.assignments

    assigns = reloaded.edges()[0].data.assignments
    assert "|" in assigns["p"] and "bitwise_or" not in assigns["p"]
    assert assigns["q"] == "True"  # boolean preserved, not collapsed to '1'
    assert assigns["r"] == "1"
    assert assigns["s"] == "1.79769313486232e+308"  # finite, full precision


def test_symbolic_expression_serialization_preserves_integerness():
    sdfg = dace.SDFG("roundtrip")

    sdfg.add_symbol("__out_IDim_range_0", dace.int32)
    sdfg.add_symbol("__out_IDim_range_1", dace.int32)

    expr = symbolic.pystr_to_symbolic("max(0, -__out_IDim_range_0 + __out_IDim_range_1)")

    sdfg.add_array(
        "A",
        shape=[expr],
        dtype=dace.float64,
    )

    reloaded = dace.SDFG.from_json(sdfg.to_json())

    original = sdfg.arrays["A"].shape[0]
    restored = reloaded.arrays["A"].shape[0]

    assert symbolic.structural_repr(original) == symbolic.structural_repr(restored)
    assert original == restored
    assert original.is_integer == restored.is_integer


def test_symbolic_roundtrip_preserves_integerness():
    expr = symbolic.pystr_to_symbolic("max(0, -__out_IDim_range_0 + __out_IDim_range_1)")

    rt = symbolic.pystr_to_symbolic(symbolic.symstr(expr))

    assert expr.is_integer == rt.is_integer

    for s1, s2 in zip(
        sorted(expr.free_symbols, key=str),
        sorted(rt.free_symbols, key=str),
    ):
        assert s1.is_integer == s2.is_integer


def test_max_roundtrip_is_lossless():
    expr = symbolic.pystr_to_symbolic("max(0, -__out_IDim_range_0 + __out_IDim_range_1)")

    rt = symbolic.pystr_to_symbolic(symbolic.symstr(expr))

    assert rt == expr


def test_integer_power_in_a_denominator_stays_one_operand():
    expr = pystr_to_symbolic("x / N**2")
    assert symstr(expr, cpp_mode=True) == "(x/((N) * (N)))"
    assert eval(symstr(expr), {"x": 36.0, "N": 3.0}) == 4.0


def test_power_of_two_shift_precedence():
    # A bare ``1 << e`` miscompiled inside a larger expression: ``2**B + 1`` printed as
    # ``1 << B + 1`` == ``1 << (B + 1)`` (17 -> 32 with B=4), ``(2**B) - 1`` as
    # ``1 << B - 1`` (15 -> 8), ``2**B + 2**C`` as ``1 << B + 1 << C`` (24 -> 256).
    # With an unproven exponent the printer falls back to ``(2) ** (B)``; where the
    # exponent is provably nonnegative the shift carries its own parentheses.
    for src, values, expected in [
        ("2**B + 1", {"B": 4}, 17),
        ("(2**B) - 1", {"B": 4}, 15),
        ("2**B + 2**C", {"B": 4, "C": 3}, 24),
    ]:
        expr = pystr_to_symbolic(src)
        printed = symstr(expr)
        assert pystr_to_symbolic(printed) == expr
        assert eval(printed, dict(values)) == expected
        assert symstr(pystr_to_symbolic(printed)) == printed

    # Provably nonnegative exponents keep the shift, parenthesized as one operand.
    B = symbolic.symbol("B")
    C = symbolic.symbol("C")
    with symbolic.printing_facts(lambda: contract_facts.contract_facts(B, C)):
        for expr, values, expected in [
            (2**B + 1, {"B": 4}, 17),
            ((2**B) - 1, {"B": 4}, 15),
            (2**B + 2**C, {"B": 4, "C": 3}, 24),
        ]:
            printed = symstr(expr)
            assert "((1 << " in printed
            assert eval(printed, dict(values)) == expected
            # The reparsed shift evaluates the same (Pow lowers to left_shift).
            assert eval(symstr(pystr_to_symbolic(printed)), dict(values)) == expected


def test_power_of_two_negative_exponent_falls_back_to_pow():
    # ``2**-B`` is a float (1/16 with B=4): ``1 << -B`` traps with ValueError.
    expr = pystr_to_symbolic("2**-B")
    printed = symstr(expr)
    assert "<<" not in printed
    assert "**" in printed
    assert pystr_to_symbolic(printed) == expr
    assert eval(printed, {"B": 4}) == 2**-4


if __name__ == "__main__":
    test_operator_roundtrip_renders_operator()
    test_ternary_roundtrip()
    test_floordiv_roundtrip()
    test_cpp_lowering()
    test_operator_uses_internal_variant()
    test_explicit_bitwise_function_prints_as_operator()
    test_subscript_roundtrip()
    test_subscript_free_symbols_excludes_container()
    test_arrays_helper()
    test_array_rename_through_subscript()
    test_struct_member_subscript()
    test_free_symbols_and_functions_excludes_arrays()
    test_scalar_versus_array_needs_descriptors()
    test_scalar_to_symbol_promotion_moves_scalar_out_of_scalars()
    test_contains_sympy_functions_subscript()
    test_float_precision_preserved()
    test_integer_valued_float_stays_float()
    test_float_printed_at_round_trip_precision()
    test_symbolic_property_keeps_float_precision()
    test_infinity_roundtrip()
    test_infinity_cpp_lowering()
    test_fractional_power_cpp_lowering()
    test_symbolic_fractional_power_cpp_lowering()
    test_equal_quotient_outside_an_exponent_stays_floored()
    test_interstate_fractional_power_is_a_real_power()
    test_nan_roundtrip()
    test_boolean_preserved_and_distinct_from_int()
    test_map_range_array_bound_is_hoisted()
    test_subset_indirection_detects_index_subscript()
    test_subset_indirection_detects_nested_and_multidim_subscript()
    test_interstate_edge_assignment_roundtrip()
    test_symbolic_expression_serialization_preserves_integerness()
    test_symbolic_roundtrip_preserves_integerness()
    test_max_roundtrip_is_lossless()
    test_integer_power_in_a_denominator_stays_one_operand()
    test_power_of_two_shift_precedence()
    test_power_of_two_negative_exponent_falls_back_to_pow()
