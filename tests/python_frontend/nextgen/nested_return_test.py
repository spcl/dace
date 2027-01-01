# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests for ``return`` statements in a loop of a function that is called through other functions.

A call is a nested SDFG if the function is not inlined. If simplification inlined a nested SDFG that has a return itself, it
would replace the loops in all SDFGs within by states, in which the returns are lost.
"""

import itertools
from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace.sdfg import nodes

CALLS: list[int] = []


def record_call() -> None:
    CALLS.append(1)


def opaque() -> None:
    """Becomes a callback, as the frontend cannot follow the call."""
    eval("record_call()", globals())


def for_loop(A):
    for i in range(3):
        opaque()
        if A[0] > 3:
            return
        A += 1


def while_loop(A):
    i = 0
    while i < 3:
        opaque()
        if A[0] > 3:
            return
        A += 1
        i += 1


def for_loop_with_value(A):
    for i in range(3):
        opaque()
        if A[0] > 3:
            return A[1] * 2
        A += 1
    return A[2] - 1


def while_loop_with_value(A):
    i = 0
    while i < 3:
        opaque()
        if A[0] > 3:
            return A[1] * 2
        A += 1
        i += 1
    return A[2] - 1


LOOPS = {
    ("for", False): for_loop,
    ("while", False): while_loop,
    ("for", True): for_loop_with_value,
    ("while", True): while_loop_with_value,
}


def call_through(function: Callable, levels: int, with_value: bool) -> Callable:
    """Returns a function that reaches ``function`` through the given number of calls."""
    for _ in range(levels):
        function = _caller_with_value(function) if with_value else _caller(function)
    return function


def _caller(function: Callable) -> Callable:
    def caller(A):
        function(A)

    return caller


def _caller_with_value(function: Callable) -> Callable:
    def caller(A):
        return function(A) + 1

    return caller


def named(function: Callable, name: str) -> Callable:
    """Names a function after its test, as tests that run at the same time must not build programs of the same name."""
    function.__name__ = name
    return function


def compare(function: Callable, program: Callable | None = None) -> None:
    """
    Compares results and the number of callbacks with Python. The loop returns in the first iteration, in the last, and
    not at all.
    """
    program = program or dace.program(function)
    for value in (5.0, 2.0, 0.0):
        outcomes = []
        for run in (function, program):
            CALLS.clear()
            A = np.arange(4.0) + value
            result = run(A)
            outcomes.append((A.tolist(), None if result is None else float(np.asarray(result).item()), len(CALLS)))
        assert outcomes[1] == outcomes[0], f"Different result for {value}"


@pytest.mark.parametrize("regions", (False, True), ids=("nested_sdfgs", "regions"))
@pytest.mark.parametrize("with_value", (False, True), ids=("no_value", "value"))
@pytest.mark.parametrize("loop", ("for", "while"))
@pytest.mark.parametrize("levels", (1, 2, 3))
def test_return_in_loop(levels: int, loop: str, with_value: bool, regions: bool):
    name = (
        f"return_in_{loop}_loop_{levels}_{'value' if with_value else 'no_value'}_{'regions' if regions else 'nested'}"
    )
    with dace.config.set_temporary("frontend", "function_call_regions", value=regions):
        compare(named(call_through(LOOPS[loop, with_value], levels, with_value), name))


@pytest.mark.parametrize("loop", ("for", "while"))
def test_functions_without_inlining(loop: str):
    """Functions with ``inline=False`` are nested SDFGs with any configuration."""
    inner = dace.program(inline=False)(LOOPS[loop, False])

    @dace.program(inline=False)
    def middle(A):
        inner(A)

    def program(A: dace.float64[4]):
        middle(A)

    compare(call_through(LOOPS[loop, False], 2, False), dace.program(named(program, f"without_inlining_{loop}_loop")))


def add_until_limit(A):
    for i in range(3):
        if A[0] > 3:
            return
        A += 1


def return_early(A):
    if A[1] > 100:
        return
    add_until_limit(A)


@pytest.mark.parametrize("regions", (False, True), ids=("nested_sdfgs", "regions"))
def test_conditional_return_between_calls(regions: bool):
    """Does not depend on callbacks: any return in the function that contains the call has the same effect."""

    def program(A):
        return_early(A)

    with dace.config.set_temporary("frontend", "function_call_regions", value=regions):
        compare(named(program, f"conditional_return_{'regions' if regions else 'nested'}"))


@pytest.mark.parametrize("function", (add_until_limit, return_early), ids=("one_level", "two_levels"))
def test_return_in_loop_called_in_map(function: Callable):
    """A nested SDFG in a map scope cannot be in a state of its own."""

    def program(A):
        for i in dace.map[0:2]:
            function(A[2 * i : 2 * i + 2])

    with dace.config.set_temporary("frontend", "function_call_regions", value=False):
        A = np.array([2.0, 5.0, 0.0, 1.0])
        dace.program(named(program, f"{function.__name__}_in_map"))(A)
        assert A.tolist() == [4.0, 7.0, 3.0, 4.0]


def test_function_without_return_is_inlined():
    """Only the function with the loop remains a nested SDFG if the functions around it do not return early."""
    with dace.config.set_temporary("frontend", "function_call_regions", value=False):
        function = named(call_through(add_until_limit, 3, False), "callers_without_return")
        sdfg = dace.program(function).to_sdfg(np.zeros(4), simplify=True)
        nested = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.NestedSDFG)]
        assert len(nested) == 1
        compare(function)


if __name__ == "__main__":
    for arguments in itertools.product((1, 2, 3), ("for", "while"), (False, True), (False, True)):
        test_return_in_loop(*arguments)
    test_functions_without_inlining("for")
    test_functions_without_inlining("while")
    test_conditional_return_between_calls(False)
    test_conditional_return_between_calls(True)
    test_return_in_loop_called_in_map(add_until_limit)
    test_return_in_loop_called_in_map(return_early)
    test_function_without_return_is_inlined()
