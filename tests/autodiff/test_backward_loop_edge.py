# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests automatic differentiation of edges entering loop regions."""

import pytest

import dace
from dace.autodiff.backward_pass_generator import BackwardPassGenerator
from dace.sdfg.state import LoopRegion


@pytest.mark.autodiff
def test_backward_edge_for_loop_entry():
    forward = dace.SDFG("forward")
    entry = forward.add_state("entry")
    loop = LoopRegion("loop", "i < 2", "i", "i = 0", "i += 1")
    forward.add_node(loop)
    forward_edge = forward.add_edge(entry, loop, dace.InterstateEdge())

    backward = dace.SDFG("backward")
    reversed_loop = LoopRegion("reversed_loop", "i >= 0", "i", "i = 1", "i -= 1")
    backward.add_node(reversed_loop)
    reversed_entry = backward.add_state("reversed_entry")
    backward_edge = backward.add_edge(reversed_loop, reversed_entry, dace.InterstateEdge())

    generator = BackwardPassGenerator(sdfg=forward, backward_sdfg=backward, given_gradients=[], required_gradients=[])
    generator.reversed_states_map[entry] = reversed_entry
    generator.reversed_loops_map[loop] = reversed_loop

    assert generator._get_backward_state_edge(forward_edge) is backward_edge


if __name__ == "__main__":
    test_backward_edge_for_loop_entry()
