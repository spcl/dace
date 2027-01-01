# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of the pass that minimizes the number of states. The program is run before and after.
"""

import numpy

import dace
from dace import SDFG
from dace.sdfg.state import FunctionCallRegion
from dace.transformation.interstate import StateFusion
from dace.transformation.passes.minimize_states import MinimizeStates
from dace.transformation.safe.composition import checking_direct_changes

N = dace.symbol("N")


@dace.program
def sample_program(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):
    scaled = A * 2.0
    shifted = scaled + B
    C[:] = shifted - A
    B[:] = scaled


def run_sample(sdfg: SDFG) -> None:
    sdfg.validate()
    generator = numpy.random.default_rng(21)
    A, B = generator.random(12), generator.random(12)
    C = numpy.zeros(12)
    expected = A * 2.0 + B - A
    sdfg(A=A, B=B, C=C, N=12)
    assert numpy.allclose(C, expected)
    assert numpy.allclose(B, A * 2.0)


def test_minimize_states_pass():
    sdfg = sample_program.to_sdfg(simplify=False)
    sdfg.name = "minimize_states_pass"
    run_sample(sdfg)
    states_before = len(list(sdfg.states()))
    removed = MinimizeStates().apply_pass(sdfg, {})
    # The last statement overwrites B, which an earlier one reads: the two keep their order in two states
    assert removed == states_before - 2
    assert len(list(sdfg.states())) == 2
    run_sample(sdfg)
    # Nothing is left to move
    assert MinimizeStates().apply_pass(sdfg, {}) is None


def test_minimize_states_pass_matches_state_fusion():
    """On this program the pass leaves as many states as fusing states until none can be fused."""
    sdfg = sample_program.to_sdfg(simplify=False)
    sdfg.name = "minimize_states_pass_comparison"
    fused = sample_program.to_sdfg(simplify=False)
    fused.apply_transformations_repeated(StateFusion)
    MinimizeStates().apply_pass(sdfg, {})
    assert len(list(sdfg.states())) == len(list(fused.states()))


def test_minimize_states_pass_in_nested_sdfg():
    @dace.program
    def inner(A: dace.float64[N], B: dace.float64[N]):
        doubled = A * 2.0
        B[:] = doubled + 1.0

    @dace.program
    def outer(A: dace.float64[N], B: dace.float64[N]):
        inner(A, B)

    sdfg = outer.to_sdfg(simplify=False)
    sdfg.name = "minimize_states_pass_nested"
    nested_states = sum(len(list(nested.states())) for nested in sdfg.all_sdfgs_recursive() if nested is not sdfg)
    assert nested_states > 1
    assert MinimizeStates().apply_pass(sdfg, {}) > 0
    assert (
        sum(len(list(nested.states())) for nested in sdfg.all_sdfgs_recursive() if nested is not sdfg) < nested_states
    )
    sdfg.validate()
    A = numpy.random.default_rng(2).random(7)
    B = numpy.zeros(7)
    sdfg(A=A, B=B, N=7)
    assert numpy.allclose(B, A * 2.0 + 1.0)


@dace.program
def doubled(values: dace.float64[N]):
    return values * 2.0


@dace.program
def calling_program(A: dace.float64[N], B: dace.float64[N]):
    twice = doubled(A)
    B[:] = twice + 1.0


def test_minimize_states_pass_dissolves_regions_on_request():
    """The states of a function call only join the states around the call if the region of the call is dissolved."""

    def function_call_regions(sdfg: SDFG) -> int:
        return sum(
            isinstance(region, FunctionCallRegion)
            for nested in sdfg.all_sdfgs_recursive()
            for region in nested.all_control_flow_regions()
        )

    def run(sdfg: SDFG) -> None:
        sdfg.validate()
        A = numpy.random.default_rng(3).random(7)
        B = numpy.zeros(7)
        sdfg(A=A, B=B, N=7)
        assert numpy.allclose(B, A * 2.0 + 1.0)

    kept = calling_program.to_sdfg(simplify=False)
    kept.name = "minimize_states_keeps_regions"
    assert function_call_regions(kept) > 0
    MinimizeStates().apply_pass(kept, {})
    assert function_call_regions(kept) > 0
    run(kept)

    dissolved = calling_program.to_sdfg(simplify=False)
    dissolved.name = "minimize_states_dissolves_regions"
    minimize = MinimizeStates()
    minimize.dissolve_regions = True
    with checking_direct_changes() as direct_changes:
        assert minimize.apply_pass(dissolved, {}) is not None
    assert direct_changes == []
    assert function_call_regions(dissolved) == 0
    assert len(list(dissolved.states())) < len(list(kept.states()))
    run(dissolved)


if __name__ == "__main__":
    test_minimize_states_pass()
    test_minimize_states_pass_matches_state_fusion()
    test_minimize_states_pass_in_nested_sdfg()
    test_minimize_states_pass_dissolves_regions_on_request()
