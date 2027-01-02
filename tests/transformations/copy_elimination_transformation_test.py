# Copyright 2019-2027 ETH Zurich and the DaCe authors. All rights reserved.
"""
Tests of the transformation that eliminates containers which only hold a copy, or are a view, of other data. The
program is run before and after.
"""

import numpy

import dace
from dace import SDFG, Memlet, SDFGState, data, serialize
from dace.sdfg import nodes
from dace.transformation import safe
from dace.transformation.dataflow import CopyElimination
from dace.transformation.passes.minimize_states import MinimizeStates
from dace.transformation.refusal import Refusal

N = dace.symbol("N")


def make_program(name: str) -> tuple[SDFG, SDFGState]:
    """
    Builds an SDFG that copies a region of ``A`` into the transient ``window``, computes the transient ``result``
    from it and copies ``result`` into a region of ``B``: ``B[1:N + 1] = 3 * A[2:N + 2] + i``.
    """
    sdfg = SDFG(name)
    sdfg.add_array("A", [N + 4], dace.float64)
    sdfg.add_array("B", [N + 2], dace.float64)
    sdfg.add_transient("window", [N], dace.float64)
    sdfg.add_transient("result", [N], dace.float64)
    state = sdfg.add_state("compute", is_start_block=True)
    window = state.add_access("window")
    result = state.add_access("result")
    state.add_edge(state.add_read("A"), None, window, None, Memlet("A[2:N + 2]"))
    state.add_mapped_tasklet(
        "scale",
        {"i": "0:N"},
        {"value": Memlet("window[i]")},
        "scaled = 3 * value + i",
        {"scaled": Memlet("result[i]")},
        input_nodes={"window": window},
        output_nodes={"result": result},
        external_edges=True,
    )
    state.add_edge(result, None, state.add_write("B"), None, Memlet("B[1:N + 1]"))
    sdfg.validate()
    return sdfg, state


def check_result(sdfg: SDFG) -> None:
    sdfg.validate()
    A = numpy.random.default_rng(8).random(9)
    B = numpy.full(7, -1.0)
    sdfg(A=A, B=B, N=5)
    expected = numpy.full(7, -1.0)
    expected[1:6] = 3 * A[2:7] + numpy.arange(5)
    assert numpy.allclose(B, expected)


def transients(sdfg: SDFG) -> list[str]:
    return sorted(name for name, descriptor in sdfg.arrays.items() if descriptor.transient)


def test_copy_into_and_out_of_transients():
    """A transient that is copied from a region and one that is copied into a region both give way to the region."""
    sdfg, state = make_program("copy_elimination_both_directions")
    check_result(sdfg)
    with safe.checking_direct_changes() as direct_changes:
        assert sdfg.apply_transformations_repeated(CopyElimination) == 2
    assert direct_changes == []
    assert transients(sdfg) == []
    memlets = sorted(
        str(edge.data)
        for edge in state.edges()
        if isinstance(edge.src, nodes.Tasklet) or isinstance(edge.dst, nodes.Tasklet)
    )
    assert memlets == ["A[i + 2]", "B[i + 1]"]
    check_result(sdfg)


def test_refusal_names_the_reason():
    sdfg, state = make_program("copy_elimination_refusal")
    # The transient is also read in another state: it does not only hold a copy for this state
    sdfg.add_array("C", [N], dace.float64)
    after = sdfg.add_state_after(state, "read_again")
    after.add_edge(after.add_read("window"), None, after.add_write("C"), None, Memlet("window[0:N]"))
    sdfg.validate()
    window = next(node for node in state.data_nodes() if node.data == "window")
    source = next(edge.src for edge in state.in_edges(window))
    before = serialize.dumps(sdfg.to_json())
    refusal = CopyElimination.can_be_applied_to(sdfg, in_array=source, out_array=window)
    assert isinstance(refusal, Refusal)
    assert "Neither container can be eliminated" in str(refusal) and "window" in str(refusal)
    assert serialize.dumps(sdfg.to_json()) == before


@dace.program
def sample_program(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]):
    scaled = A * 2.0
    shifted = scaled + B
    C[:] = shifted - A
    B[:] = scaled


def test_program_of_the_frontend():
    """On a program as the frontend builds it, views and copies go, and the results stay."""
    sdfg = sample_program.to_sdfg(simplify=False)
    sdfg.name = "copy_elimination_frontend"
    MinimizeStates().apply_pass(sdfg, {})
    containers_before = len(sdfg.arrays)
    applied = sdfg.apply_transformations_repeated(CopyElimination)
    assert applied > 0 and len(sdfg.arrays) == containers_before - applied
    assert not any(isinstance(descriptor, data.View) for descriptor in sdfg.arrays.values())
    sdfg.validate()
    generator = numpy.random.default_rng(21)
    A, B = generator.random(12), generator.random(12)
    C = numpy.zeros(12)
    expected = A * 2.0 + B - A
    sdfg(A=A, B=B, C=C, N=12)
    assert numpy.allclose(C, expected)
    assert numpy.allclose(B, A * 2.0)


if __name__ == "__main__":
    test_copy_into_and_out_of_transients()
    test_refusal_names_the_reason()
    test_program_of_the_frontend()
