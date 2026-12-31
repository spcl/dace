# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ReturnsToOutputBuffers``: return containers become output buffers; Python callers still get the values back."""

import copy

import numpy as np

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.returns_to_output_buffers import ReturnsToOutputBuffers

N = dace.symbol("N")


@dace.program
def returns_its_argument(a: dace.float64[N], b: dace.float64[N]):
    b[:] = a * 2.0
    return b


@dace.program
def returns_argument_and_expression(a: dace.float64[N], b: dace.float64[N]):
    b[:] = a * 2.0
    return b, a + 1.0


@dace.program
def doubles_or_increments(x: dace.float64[N]):
    if x[0] > 0:
        return x * 2.0
    return x + 1.0


@dace.program
def calls_a_two_return_callee(a: dace.float64[N], b: dace.float64[N]):
    b[:] = doubles_or_increments(a)


@dace.program
def returns_a_two_return_callee(a: dace.float64[N]):
    return doubles_or_increments(a)


def canonical(program: dace.frontend.python.parser.DaceProgram) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    return dace.SDFG.from_json(sdfg.to_json())


def return_names(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    found = [(sd.name, name) for sd in sdfg.all_sdfgs_recursive() for name in sd.arrays]
    found += [(s.sdfg.name, n.data) for n, s in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.AccessNode)]
    return sorted(entry for entry in dict.fromkeys(found) if entry[1].startswith("__return"))


# Reproducer: buffer_name still called the SDFG method 729b5a7949 moved to sdfg.utils (AttributeError on every return).
def test_a_returned_argument_is_handed_back_by_value():
    sdfg = canonical(returns_its_argument)
    a, b = np.arange(7.0), np.zeros(7)
    result = sdfg(a=a, b=b, N=7)
    np.testing.assert_array_equal(b, 2.0 * a)
    np.testing.assert_array_equal(result, b)


def test_a_returned_expression_is_handed_back_beside_an_argument():
    sdfg = canonical(returns_argument_and_expression)
    a, b = np.arange(7.0), np.zeros(7)
    first, second = sdfg(a=a, b=b, N=7)
    np.testing.assert_array_equal(b, 2.0 * a)
    np.testing.assert_array_equal(first, b)
    np.testing.assert_array_equal(second, a + 1.0)


def test_a_callee_return_that_survives_inlining_is_an_ordinary_output():
    sdfg = canonical(calls_a_two_return_callee)
    callees = [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG)]
    assert callees, "the callee was inlined; the test is vacuous"
    assert return_names(sdfg), "the callee keeps no return container; the test is vacuous"
    prepared = copy.deepcopy(sdfg)
    ReturnsToOutputBuffers().apply_pass(prepared, {})
    assert return_names(prepared) == []
    prepared.validate()
    a, b = np.arange(1.0, 8.0), np.zeros(7)
    sdfg(a=a, b=b, N=7)
    np.testing.assert_array_equal(b, 2.0 * a)


def test_the_entry_keeps_its_return_names_unless_asked():
    sdfg = returns_a_two_return_callee.to_sdfg(simplify=False)
    nested = [(owner, name) for owner, name in return_names(sdfg) if owner != sdfg.name]
    assert nested, "the callee keeps no return container; the test is vacuous"
    entry = copy.deepcopy(sdfg)
    ReturnsToOutputBuffers().apply_pass(sdfg, {})
    assert return_names(sdfg) == [(sdfg.name, "__return")]
    ReturnsToOutputBuffers(entry=True).apply_pass(entry, {})
    assert return_names(entry) == []
    assert "result" in entry.arglist()
    entry.validate()


def test_a_program_returning_a_callee_value_returns_it_from_python():
    sdfg = returns_a_two_return_callee.to_sdfg(simplify=False)
    a = np.arange(1.0, 8.0)
    np.testing.assert_array_equal(sdfg(a=a, N=7), 2.0 * a)
    np.testing.assert_array_equal(sdfg(a=-a, N=7), 1.0 - a)


if __name__ == "__main__":
    test_a_returned_argument_is_handed_back_by_value()
    test_a_returned_expression_is_handed_back_beside_an_argument()
    test_a_callee_return_that_survives_inlining_is_an_ordinary_output()
    test_the_entry_keeps_its_return_names_unless_asked()
    test_a_program_returning_a_callee_value_returns_it_from_python()
