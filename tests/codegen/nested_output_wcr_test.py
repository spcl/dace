# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A write-conflict resolution on the edge leaving a nested SDFG is resolved at the writes inside it."""

import numpy as np
import pytest

import dace
from dace.codegen.exceptions import CodegenError
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR

ADD = "lambda a, b: a + b"


def accumulate_two(inner_wcr: str | None, through_map: bool, body_code: str | None = None) -> dace.SDFG:
    """``A[0]`` receives 2.0 from a nested SDFG, over an edge that sums, once or in each of three map iterations.
    With ``body_code``, a C++ tasklet in the body writes the target through a pointer."""
    body = dace.SDFG("body")
    body.add_array("o", [1], dace.float64)
    state = body.add_state()
    if body_code is None:
        tasklet = state.add_tasklet("two", {}, {"v"}, "v = 2.0")
    else:
        outputs = {"v": dace.pointer(dace.float64)}
        tasklet = state.add_tasklet("two", {}, outputs, body_code, language=dace.Language.CPP)
    state.add_edge(tasklet, "v", state.add_write("o"), None, dace.Memlet("o[0]", wcr=inner_wcr))

    sdfg = dace.SDFG(f"nested_output_wcr_{int(inner_wcr is not None)}_{int(through_map)}_{int(body_code is not None)}")
    sdfg.add_array("A", [1], dace.float64)
    state = sdfg.add_state()
    node = state.add_nested_sdfg(body, {}, {"o"})
    exits = []
    if through_map:
        entry, exit_node = state.add_map("thrice", {"i": "0:3"})
        state.add_nedge(entry, node, dace.Memlet())
        exits = [exit_node]
    state.add_memlet_path(node, *exits, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[0]", wcr=ADD))
    sdfg.validate()
    return sdfg


def run_on_ten(sdfg: dace.SDFG) -> float:
    value = np.array([10.0])
    sdfg(A=value)
    return value[0]


# Reproducer (never remove): a WCR only on a nested SDFG's output edge was dropped, the body overwrote the target
@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
@pytest.mark.parametrize("through_map", [False, True])
def test_a_resolution_on_the_output_edge_alone_is_refused_by_code_generation(through_map, implementation):
    sdfg = accumulate_two(None, through_map)
    with dace.config.set_temporary("compiler", "cpu", "implementation", value=implementation):
        with pytest.raises(CodegenError, match="Put the resolution on the memlet of the write inside"):
            sdfg.generate_code()


@pytest.mark.parametrize("through_map, expected", [(False, 12.0), (True, 16.0)])
def test_a_resolution_on_the_write_and_on_the_output_edge_accumulates(through_map, expected):
    assert run_on_ten(accumulate_two(ADD, through_map)) == expected


def test_a_resolution_moved_off_the_nested_sdfg_edge_accumulates():
    sdfg = accumulate_two(None, through_map=True)
    NormalizeWCR().source_from_access_nodes(sdfg)
    assert run_on_ten(sdfg) == 16.0


def test_a_cpp_tasklet_that_updates_the_target_itself_is_accepted():
    assert run_on_ten(accumulate_two(None, through_map=False, body_code="v[0] += 2.0;")) == 12.0


def test_a_body_that_reads_the_target_and_adds_to_it_is_accepted():
    sdfg = accumulate_two(None, through_map=False)
    state = sdfg.start_state
    (node,) = [n for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG)]
    body = node.sdfg.start_state
    (tasklet,) = [n for n in body.nodes() if isinstance(n, dace.nodes.Tasklet)]
    tasklet.code.as_string = "v = old + 2.0"
    tasklet.add_in_connector("old")
    body.add_edge(body.add_read("o"), None, tasklet, "old", dace.Memlet("o[0]"))
    node.add_in_connector("o", force=True)
    state.add_edge(state.add_read("A"), None, node, "o", dace.Memlet("A[0]"))
    assert run_on_ten(sdfg) == 12.0


if __name__ == "__main__":
    for implementation in ("legacy", "experimental_readable"):
        test_a_resolution_on_the_output_edge_alone_is_refused_by_code_generation(False, implementation)
        test_a_resolution_on_the_output_edge_alone_is_refused_by_code_generation(True, implementation)
    test_a_resolution_on_the_write_and_on_the_output_edge_accumulates(False, 12.0)
    test_a_resolution_on_the_write_and_on_the_output_edge_accumulates(True, 16.0)
    test_a_resolution_moved_off_the_nested_sdfg_edge_accumulates()
    test_a_cpp_tasklet_that_updates_the_target_itself_is_accepted()
    test_a_body_that_reads_the_target_and_adds_to_it_is_accepted()
