# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests the two representations of calls to other programs: function call regions and nested SDFGs.
"""

import numpy as np
import pytest

import dace
from dace.sdfg.state import FunctionCallRegion


@dace.program
def scale(x, factor):
    return x * factor


@dace.program
def store(x, y):
    y[:] = x + 1


@dace.program
def pair(x):
    return x + 1, x * 2


def calls(a):
    b = scale(a, 3)
    c = np.zeros_like(a)
    store(b, c)
    d, e = pair(c)
    store(d[1:3], e[2:4])
    return c + d * e


def _python_result(a: np.ndarray) -> np.ndarray:
    c = a * 3 + 1
    d, e = c + 1, c * 2
    e[2:4] = d[1:3] + 1
    return c + d * e


def _count(sdfg: dace.SDFG) -> tuple[int, int]:
    """Returns the number of function call regions and nested SDFGs."""
    regions = sum(isinstance(region, FunctionCallRegion) for region in sdfg.all_control_flow_regions(recursive=True))
    return regions, sum(isinstance(node, dace.nodes.NestedSDFG) for node, _ in sdfg.all_nodes_recursive())


@pytest.mark.parametrize("simplify", [False, True])
@pytest.mark.parametrize("use_regions", [False, True])
def test_representation_of_calls(use_regions, simplify):
    a = np.arange(6.0)
    program = dace.program(calls)
    with (
        dace.config.set_temporary("frontend", "function_call_regions", value=use_regions),
        dace.config.set_temporary("optimizer", "automatic_simplification", value=simplify),
    ):
        assert _count(program.to_sdfg(a, simplify=False)) == ((4, 0) if use_regions else (0, 4))
        assert not program.to_sdfg(a, simplify=False).callback_mapping
        assert np.allclose(program(a), _python_result(a))


def test_program_without_inlining():
    """The order of the write in the program and the write in the nested SDFG must not change."""

    @dace.program(inline=False)
    def separate(x, y):
        y[:] = x + 1

    @dace.program
    def caller(a):
        b = scale(a, 3)
        c = np.zeros_like(a)
        separate(b, c)
        return c

    a = np.arange(6.0)
    sdfg = caller.to_sdfg(a, simplify=False)
    assert _count(sdfg) == (1, 1)
    # Both writes are in different states
    assert all(sum(node.data == "__return" for node in state.data_nodes()) <= 1 for state in sdfg.states())
    assert np.allclose(sdfg(a=a), a * 3 + 1)


@dace.program(inline=False)
def several_results(x, y):
    y[:] = y + x * 3
    return x + 1, x * 2


@pytest.mark.parametrize("simplify", [False, True])
def test_results_of_nested_sdfg(simplify):
    """The caller can ignore the results, or use some of them."""

    @dace.program
    def uses_results(a):
        total = np.zeros_like(a)
        several_results(a, total)
        first, second = several_results(a, total)
        results = several_results(first, total)
        return total + second * results[1]

    a = np.arange(4.0)
    with dace.config.set_temporary("optimizer", "automatic_simplification", value=simplify):
        sdfg = uses_results.to_sdfg(a)
        sdfg.validate()
        assert not sdfg.callback_mapping
        assert np.allclose(uses_results(a), a * 6 + (a + 1) * 3 + a * 2 * (a + 1) * 2)


@pytest.mark.parametrize("simplify", [False, True])
def test_result_containers_as_arguments(simplify):
    """The caller passes the arrays that a called SDFG writes its results to, or only some of them."""

    @dace.program
    def two_results(x: dace.float64[4]):
        return x + 1, x * 2

    called = two_results.to_sdfg(simplify=False)

    @dace.program
    def passes_results(a: dace.float64[4]):
        first, second, other = np.zeros(4), np.zeros(4), np.zeros(4)
        called(x=a, __return_0=first, __return_1=second)
        results = called(x=first, __return_1=other)
        return second + 10 * other + 100 * results[0] + 1000 * results[1]

    a = np.arange(4.0)
    with dace.config.set_temporary("optimizer", "automatic_simplification", value=simplify):
        result = passes_results(a)
    assert np.allclose(result, a * 2 + 10 * (a + 1) * 2 + 100 * (a + 2) + 1000 * (a + 1) * 2)


class Inner:
    def __init__(self, weights: np.ndarray):
        self.weights = weights

    @dace.method
    def run(self, x, y):
        y[:] = x * self.weights


class SDFGObject:
    """An object that creates an SDFG and has global arrays, such as the programs of other frameworks."""

    def __init__(self, program: dace.frontend.python.parser.DaceProgram):
        self.program = program

    def __sdfg__(self, *args, **kwargs) -> dace.SDFG:
        return self.program.to_sdfg(*args, simplify=False, save=False, **kwargs)

    def __sdfg_closure__(self, reevaluate: dict[str, str] | None = None) -> dict[str, np.ndarray]:
        return self.program.__sdfg_closure__(reevaluate)

    def __sdfg_signature__(self) -> tuple[list[str], list[str]]:
        return self.program.__sdfg_signature__()

    def closure_resolver(self, *args, **kwargs):
        return self.program.closure_resolver(*args, **kwargs)


class Outer:
    def __init__(self, area: np.ndarray, other: np.ndarray):
        self.area = area
        self.first, self.second = SDFGObject(Inner(area).run), SDFGObject(Inner(other).run)

    @dace.method
    def run(self, a, b):
        a[:] = a + self.area
        self.first(a, b)
        a[:] = b
        self.second(a, b)


@pytest.mark.parametrize("simplify", [False, True])
def test_global_arrays_of_objects(simplify):
    """The caller uses an array with another name than the called object, whose arrays all have the same name."""
    area, other = np.arange(4.0) + 1, np.arange(4.0) + 10
    a, b = np.ones(4), np.zeros(4)
    with dace.config.set_temporary("optimizer", "automatic_simplification", value=simplify):
        Outer(area, other).run(a, b)
    assert np.allclose(a, (1 + area) * area)
    assert np.allclose(b, (1 + area) * area * other)


if __name__ == "__main__":
    for use_regions in (False, True):
        for simplify in (False, True):
            test_representation_of_calls(use_regions, simplify)
    test_program_without_inlining()
    test_results_of_nested_sdfg(False)
    test_results_of_nested_sdfg(True)
    test_result_containers_as_arguments(False)
    test_result_containers_as_arguments(True)
    test_global_arrays_of_objects(False)
    test_global_arrays_of_objects(True)
