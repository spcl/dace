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
        # A program with several return values always becomes a region
        assert _count(program.to_sdfg(a, simplify=False)) == ((4, 0) if use_regions else (1, 3))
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


if __name__ == "__main__":
    for use_regions in (False, True):
        for simplify in (False, True):
            test_representation_of_calls(use_regions, simplify)
    test_program_without_inlining()
