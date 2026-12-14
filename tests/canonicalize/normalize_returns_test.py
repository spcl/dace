# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""``NormalizeReturnedArguments``: ``return b`` of an argument hands back ``b``; a returned expression stays a slot."""

import numpy as np

import dace
from dace.transformation.passes.canonicalize.pipeline import canonicalize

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


def canonical(program: dace.frontend.python.parser.DaceProgram) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu", validate=True)
    # The alias is what the Python call path reads, so it must survive the saved form
    return dace.SDFG.from_json(sdfg.to_json())


def maps_and_slots(sdfg: dace.SDFG) -> tuple[int, list[str]]:
    maps = sum(1 for node, parent in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry))
    slots = sorted(name for name in sdfg.arrays if name.startswith("__return"))
    return maps, slots


def test_a_returned_argument_has_no_slot_and_is_handed_back():
    sdfg = canonical(returns_its_argument)
    assert sdfg.returned_arguments == {"__return": "b"}
    assert maps_and_slots(sdfg) == (1, [])
    assert "__return" not in sdfg.arrays, "the handed-back slot keeps no descriptor"
    assert not [n for s in sdfg.states() for n in s.data_nodes() if n.data == "__return"], (
        "the handed-back slot keeps no access node"
    )
    a, b = np.arange(7.0), np.zeros(7)
    result = sdfg(a=a, b=b, N=7)
    assert result is b
    np.testing.assert_array_equal(b, 2.0 * a)


def test_a_returned_expression_keeps_its_slot_beside_an_argument():
    sdfg = canonical(returns_argument_and_expression)
    assert sdfg.returned_arguments == {"__return_0": "b"}
    assert maps_and_slots(sdfg) == (1, ["__return_1"])
    assert "__return_0" not in sdfg.arrays, "the handed-back slot keeps no descriptor"
    assert not [n for s in sdfg.states() for n in s.data_nodes() if n.data == "__return_0"], (
        "the handed-back slot keeps no access node"
    )
    assert "b" in sdfg.arrays and "__return_1" in sdfg.arrays, "argument and expression slot stay distinct"
    a, b = np.arange(7.0), np.zeros(7)
    first, second = sdfg(a=a, b=b, N=7)
    assert first is b
    np.testing.assert_array_equal(b, 2.0 * a)
    np.testing.assert_array_equal(second, a + 1.0)


def test_a_callee_return_that_survives_inlining_is_an_ordinary_output():
    sdfg = canonical(calls_a_two_return_callee)
    callees = [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG)]
    assert callees, "the callee was inlined; the test is vacuous"
    assert not [name for sd in sdfg.all_sdfgs_recursive() for name in sd.arrays if name.startswith("__return")]
    assert not [
        n.data
        for sd in sdfg.all_sdfgs_recursive()
        for s in sd.states()
        for n in s.data_nodes()
        if n.data.startswith("__return")
    ], "no surviving return slot keeps an access node"
    a, b = np.arange(1.0, 8.0), np.zeros(7)
    sdfg(a=a, b=b, N=7)
    np.testing.assert_array_equal(b, 2.0 * a)


if __name__ == "__main__":
    test_a_returned_argument_has_no_slot_and_is_handed_back()
    test_a_returned_expression_keeps_its_slot_beside_an_argument()
    test_a_callee_return_that_survives_inlining_is_an_ordinary_output()
