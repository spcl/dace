# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Several terms one map iteration reduces into one element are combined before the one reduction."""

import numpy as np
import pytest

import dace
from dace import Memlet
from dace.sdfg import nodes
from dace.transformation.passes.canonicalize.forward_to_element import JoinReductionTerms

SUM = "lambda x, y: x + y"


def three_terms(wcrs: tuple[str, str, str], subsets: tuple[str, str, str] = ("i", "i", "i")) -> dace.SDFG:
    """``out[s] op= a[i]``, ``b[i]`` and ``c[i]`` in one map body, all through one exit connector."""
    sdfg = dace.SDFG("three_terms")
    for name in ("a", "b", "c", "out"):
        sdfg.add_array(name, [9], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("terms", dict(i="0:8"))
    exit_node.add_in_connector("IN_out")
    exit_node.add_out_connector("OUT_out")
    for name, wcr, subset in zip("abc", wcrs, subsets):
        tasklet = state.add_tasklet(f"term_{name}", {"v"}, {"w"}, "w = v")
        state.add_memlet_path(state.add_read(name), entry, tasklet, dst_conn="v", memlet=Memlet(f"{name}[i]"))
        state.add_edge(tasklet, "w", exit_node, "IN_out", Memlet(f"out[{subset}]", wcr=wcr))
    state.add_edge(exit_node, "OUT_out", state.add_write("out"), None, Memlet("out[0:9]", wcr=wcrs[0]))
    sdfg.validate()
    return sdfg


def reductions_into_exit(sdfg: dace.SDFG) -> int:
    ((entry, state),) = ((n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    return len(state.in_edges(state.exit_node(entry)))


@pytest.mark.parametrize(
    ("wcr", "combine"),
    [
        (SUM, np.add),
        ("lambda x, y: x * y", np.multiply),
        ("lambda x, y: min(x, y)", np.minimum),
        ("lambda x, y: max(x, y)", np.maximum),
    ],
)
def test_terms_of_one_operator_reach_the_element_in_one_update(wcr: str, combine: np.ufunc):
    """One edge reduces into ``out[i]``, with the value the three gave."""
    sdfg = three_terms((wcr, wcr, wcr))
    assert JoinReductionTerms().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert reductions_into_exit(sdfg) == 1
    rng = np.random.default_rng(0)
    a, b, c, out = (rng.random(9) for _ in range(4))
    expected = out.copy()
    expected[:8] = combine(combine(combine(out[:8], a[:8]), b[:8]), c[:8])
    sdfg(a=a, b=b, c=c, out=out)
    np.testing.assert_allclose(out, expected, rtol=1e-14)


@pytest.mark.parametrize(
    ("wcrs", "subsets"),
    [
        ((SUM, "lambda x, y: x * y", "lambda x, y: max(x, y)"), ("i", "i", "i")),
        ((SUM, SUM, SUM), ("i", "i + 1", "0")),
        (("lambda x, y: y",) * 3, ("i", "i", "i")),
    ],
)
def test_terms_of_other_operators_or_elements_stay_apart(wcrs, subsets):
    """Different operators, different elements and an exchange keep their own updates."""
    assert JoinReductionTerms().apply_pass(three_terms(wcrs, subsets), {}) is None


def test_terms_stay_apart_when_the_map_reads_the_element():
    """A read of ``out[i]`` beside the reductions keeps them as they are."""
    sdfg = three_terms((SUM, SUM, SUM))
    (state,) = sdfg.states()
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    sdfg.add_array("seen", [8], dace.float64)
    reader = state.add_tasklet("read_out", {"v"}, {"w"}, "w = v")
    state.add_memlet_path(state.add_read("out"), entry, reader, dst_conn="v", memlet=Memlet("out[i]"))
    exit_node = state.exit_node(entry)
    state.add_memlet_path(reader, exit_node, state.add_write("seen"), src_conn="w", memlet=Memlet("seen[i]"))
    assert JoinReductionTerms().apply_pass(sdfg, {}) is None


if __name__ == "__main__":
    test_terms_of_one_operator_reach_the_element_in_one_update(SUM, np.add)
    test_terms_of_one_operator_reach_the_element_in_one_update("lambda x, y: x * y", np.multiply)
    test_terms_of_one_operator_reach_the_element_in_one_update("lambda x, y: min(x, y)", np.minimum)
    test_terms_of_one_operator_reach_the_element_in_one_update("lambda x, y: max(x, y)", np.maximum)
    test_terms_of_other_operators_or_elements_stay_apart(
        (SUM, "lambda x, y: x * y", "lambda x, y: max(x, y)"), ("i", "i", "i")
    )
    test_terms_of_other_operators_or_elements_stay_apart((SUM, SUM, SUM), ("i", "i + 1", "0"))
    test_terms_of_other_operators_or_elements_stay_apart(("lambda x, y: y",) * 3, ("i", "i", "i"))
    test_terms_stay_apart_when_the_map_reads_the_element()
