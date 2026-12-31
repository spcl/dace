# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A guard no map parameter reaches sits above the map in canonical form: one clean map per branch."""

import warnings

import numpy as np

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.canonicalize.guards import NormalizeGuards
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
K = dace.symbol("K")


@dace.program
def switched_by_symbol(out_a: dace.float64[N], out_b: dace.float64[N], src: dace.float64[N]):
    for i in range(N):
        if K > 0:
            out_a[i] = src[i] * 2.0
        else:
            out_b[i] = src[i] + 1.0


@dace.program
def switched_by_element(out_a: dace.float64[N], out_b: dace.float64[N], src: dace.float64[N]):
    for i in range(N):
        if src[i] > 3.0:
            out_a[i] = src[i] * 2.0
        else:
            out_b[i] = src[i] + 1.0


def counts(sdfg: dace.SDFG) -> tuple[int, int, int]:
    blocks = list(sdfg.all_control_flow_blocks(recursive=True))
    found = [n for n, parent in sdfg.all_nodes_recursive()]
    return (
        sum(isinstance(b, ConditionalBlock) for b in blocks),
        sum(isinstance(n, dace.nodes.MapEntry) for n in found),
        sum(isinstance(n, dace.nodes.NestedSDFG) for n in found),
    )


def test_a_guard_on_a_symbol_goes_above_the_map():
    """Reproducer (sweep r4): ``if K > 0`` stayed in the map body as a nested SDFG, though no iteration changes it."""
    sdfg = switched_by_symbol.to_sdfg()
    canonicalize(sdfg)
    assert counts(sdfg) == (1, 2, 0)
    top = [b for b in sdfg.nodes() if isinstance(b, ConditionalBlock)]
    assert len(top) == 1
    src = np.arange(7.0)
    for k, expected_a, expected_b in ((1, 2.0 * src, np.zeros(7)), (0, np.zeros(7), src + 1.0)):
        out_a, out_b = np.zeros(7), np.zeros(7)
        sdfg(out_a=out_a, out_b=out_b, src=src, N=7, K=k)
        assert np.allclose(out_a, expected_a) and np.allclose(out_b, expected_b)


def test_a_guard_on_the_element_stays_in_the_map():
    sdfg = switched_by_element.to_sdfg()
    canonicalize(sdfg)
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.nodes())
    src = np.arange(7.0)
    out_a, out_b = np.zeros(7), np.zeros(7)
    sdfg(out_a=out_a, out_b=out_b, src=src, N=7)
    assert np.allclose(out_a, np.where(src > 3.0, 2.0 * src, 0.0))
    assert np.allclose(out_b, np.where(src > 3.0, 0.0, src + 1.0))


def test_a_hoisted_guard_leaves_no_mapping_of_its_symbol_in_the_body():
    """Reproducer (never remove): the body kept mapping the symbol of the guard hoisted out of it, which validation
    warns about (icon_velocity_tendencies, ``lvn_only``)."""
    body = dace.SDFG("body")
    for name in ("K", "N", "i"):
        body.add_symbol(name, dace.int64)
    body.add_array("a", [N], dace.float64)
    guard = ConditionalBlock("guard")
    body.add_node(guard, is_start_block=True)
    for condition, value in ((CodeBlock("K > 0"), "1.0"), (None, "2.0")):
        branch = ControlFlowRegion(f"branch_{value[0]}", sdfg=body)
        state = branch.add_state(is_start_block=True)
        tasklet = state.add_tasklet("store", {}, {"o"}, f"o = {value}")
        state.add_edge(tasklet, "o", state.add_write("a"), None, dace.Memlet("a[i]"))
        guard.add_branch(condition, branch)
    sdfg = dace.SDFG("hoisted_guard")
    for name in ("K", "N"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("cells", {"i": "0:N"})
    nested = state.add_nested_sdfg(body, {}, {"a"}, {"K": "K", "N": "N", "i": "i"})
    state.add_nedge(entry, nested, dace.Memlet())
    state.add_memlet_path(nested, exit_node, state.add_write("a"), src_conn="a", memlet=dace.Memlet("a[0:N]"))

    assert NormalizeGuards().hoist_guards(sdfg) == 1

    bodies = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.NestedSDFG)]
    assert len(bodies) == 2
    assert all(set(node.symbol_mapping) == {"N", "i"} for node in bodies)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sdfg.validate()


if __name__ == "__main__":
    test_a_guard_on_a_symbol_goes_above_the_map()
    test_a_guard_on_the_element_stays_in_the_map()
    test_a_hoisted_guard_leaves_no_mapping_of_its_symbol_in_the_body()
