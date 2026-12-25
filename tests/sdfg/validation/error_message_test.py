# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests that validation errors can be formatted for every kind of control flow block."""

import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.sdfg.validation import (
    InvalidSDFGEdgeError,
    InvalidSDFGError,
    InvalidSDFGInterstateEdgeError,
    InvalidSDFGNodeError,
)


def _sdfg_with_conditional_block():
    sdfg = dace.SDFG("error_message")
    start = sdfg.add_state("start", is_start_block=True)
    cond = ConditionalBlock("cond")
    sdfg.add_node(cond)
    branch = ControlFlowRegion("branch", sdfg=sdfg)
    branch.add_state("inner", is_start_block=True)
    cond.add_branch(CodeBlock("True"), branch)
    sdfg.add_edge(start, cond, dace.InterstateEdge())
    return sdfg, sdfg.node_id(cond)


def test_error_on_conditional_block():
    sdfg, block_id = _sdfg_with_conditional_block()
    assert "at state cond" in str(InvalidSDFGError("message", sdfg, block_id))


def test_node_error_on_conditional_block():
    sdfg, block_id = _sdfg_with_conditional_block()
    assert "at state cond" in str(InvalidSDFGNodeError("message", sdfg, block_id, 0))


def test_edge_error_on_conditional_block():
    sdfg, block_id = _sdfg_with_conditional_block()
    assert "at state cond" in str(InvalidSDFGEdgeError("message", sdfg, block_id, 0))


def test_gap_in_tuple_return_names_is_a_validation_error():
    """Validation reports ``__return_0`` and ``__return_2`` as an invalid SDFG, not as a ``TypeError`` from a
    constructor call missing the SDFG."""
    sdfg = dace.SDFG("gapped_returns")
    sdfg.add_array("__return_0", [1], dace.float64)
    sdfg.add_array("__return_2", [1], dace.float64)
    sdfg.add_state("s", is_start_block=True)
    with pytest.raises(InvalidSDFGError, match="not consecutively named"):
        sdfg.validate()


# Reproducer: an invalid interstate edge in a loop body was looked up among the SDFG's edges (IndexError).
def test_invalid_interstate_edge_in_a_loop_body_names_that_edge():
    sdfg = dace.SDFG("loop_edge_error")
    start = sdfg.add_state("start", is_start_block=True)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge())
    first = loop.add_state("first", is_start_block=True)
    second = loop.add_state("second")
    third = loop.add_state("third")
    loop.add_edge(first, second, dace.InterstateEdge())
    loop.add_edge(second, third, dace.InterstateEdge("undefined_flag > 0"))

    with pytest.raises(InvalidSDFGInterstateEdgeError) as error:
        sdfg.validate()

    assert "at edge second -> third" in str(error.value)


# Reproducer: an interstate assignment to a container in a loop body passed validation unchecked.
def test_assignment_to_a_container_in_a_loop_body_is_invalid():
    sdfg = dace.SDFG("loop_container_assignment")
    sdfg.add_scalar("flag", dace.int32)
    start = sdfg.add_state("start", is_start_block=True)
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(start, loop, dace.InterstateEdge())
    first = loop.add_state("first", is_start_block=True)
    loop.add_edge(first, loop.add_state("second"), dace.InterstateEdge(assignments={"flag": "1"}))

    with pytest.raises(InvalidSDFGInterstateEdgeError, match="Assignment to a scalar or an array") as error:
        sdfg.validate()

    assert "at edge first -> second" in str(error.value)


if __name__ == "__main__":
    test_error_on_conditional_block()
    test_node_error_on_conditional_block()
    test_edge_error_on_conditional_block()
    test_gap_in_tuple_return_names_is_a_validation_error()
    test_invalid_interstate_edge_in_a_loop_body_names_that_edge()
    test_assignment_to_a_container_in_a_loop_body_is_invalid()
