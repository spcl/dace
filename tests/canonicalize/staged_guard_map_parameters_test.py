# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A staged guard blocks the equal-guard unswitch only when its staged test depends on the map parameter."""

import dace
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.canonicalize.guards import hoist_map_invariant_guards, staged_guard


def staged_guard_nest(name: str, test_index: str, unrelated_stage: bool = False) -> dace.SDFG:
    """``t = g[test_index]; if t > 0: y[i] *= 2``, optionally staging an unrelated ``junk = g[i]``."""
    inner = dace.SDFG(name)
    inner.add_array("g", [4], dace.float64)
    inner.add_array("y", [4], dace.float64)
    inner.add_scalar("t", dace.float64, transient=True)
    inner.add_symbol("i", dace.int64)
    stage = inner.add_state("stage", is_start_block=True)
    stage.add_nedge(stage.add_read("g"), stage.add_write("t"), dace.Memlet(f"g[{test_index}]"))
    if unrelated_stage:
        inner.add_scalar("junk", dace.float64, transient=True)
        stage.add_nedge(stage.add_read("g"), stage.add_write("junk"), dace.Memlet("g[i]"))
    branch = ControlFlowRegion("taken")
    state = branch.add_state(is_start_block=True)
    tasklet = state.add_tasklet("double", {"q": None}, {"o": None}, "o = q * 2")
    state.add_edge(state.add_read("y"), None, tasklet, "q", dace.Memlet("y[i]"))
    state.add_edge(tasklet, "o", state.add_write("y"), None, dace.Memlet("y[i]"))
    guard = ConditionalBlock("guard")
    guard.add_branch(dace.properties.CodeBlock("t > 0"), branch)
    inner.add_node(guard)
    inner.add_edge(stage, guard, dace.InterstateEdge())
    return inner


def reverse_chain_staged_guard_nest(name: str) -> dace.SDFG:
    """``s_t = s_b`` on an earlier edge than ``s_b = i``: the staged test depends on ``i`` through a reverse-ordered chain."""
    inner = dace.SDFG(name)
    inner.add_array("g", [4], dace.float64)
    inner.add_array("y", [4], dace.float64)
    inner.add_scalar("tmp", dace.float64, transient=True)
    for symbol in ("i", "s_b", "s_t"):
        inner.add_symbol(symbol, dace.int64)
    stage = inner.add_state("stage", is_start_block=True)
    stage.add_nedge(stage.add_read("g"), stage.add_write("tmp"), dace.Memlet("g[0]"))
    mid = inner.add_state("mid")
    guard = ConditionalBlock("guard")
    inner.add_node(guard)
    inner.add_edge(stage, mid, dace.InterstateEdge(assignments={"s_t": "s_b"}))
    inner.add_edge(mid, guard, dace.InterstateEdge(assignments={"s_b": "i"}))
    branch = ControlFlowRegion("taken")
    state = branch.add_state(is_start_block=True)
    tasklet = state.add_tasklet("double", {"q": None}, {"o": None}, "o = q * 2")
    state.add_edge(state.add_read("y"), None, tasklet, "q", dace.Memlet("y[i]"))
    state.add_edge(tasklet, "o", state.add_write("y"), None, dace.Memlet("y[i]"))
    guard.add_branch(dace.properties.CodeBlock("s_t > 0"), branch)
    return inner


def map_scope_staged_guard_nest(name: str) -> dace.SDFG:
    """``t`` staged from ``g[i]`` through a map scope in the prelude: unanalyzed staging dataflow must fail closed."""
    inner = dace.SDFG(name)
    inner.add_array("g", [4], dace.float64)
    inner.add_array("y", [4], dace.float64)
    inner.add_scalar("t", dace.float64, transient=True)
    inner.add_symbol("i", dace.int64)
    stage = inner.add_state("stage", is_start_block=True)
    stage_entry, stage_exit = stage.add_map("stage_map", {"j": "0:1"})
    load = stage.add_tasklet("load", {"q": None}, {"o": None}, "o = q")
    stage.add_memlet_path(stage.add_read("g"), stage_entry, load, dst_conn="q", memlet=dace.Memlet("g[i]"))
    stage.add_memlet_path(load, stage_exit, stage.add_write("t"), src_conn="o", memlet=dace.Memlet("t[0]"))
    branch = ControlFlowRegion("taken")
    state = branch.add_state(is_start_block=True)
    tasklet = state.add_tasklet("double", {"q": None}, {"o": None}, "o = q * 2")
    state.add_edge(state.add_read("y"), None, tasklet, "q", dace.Memlet("y[i]"))
    state.add_edge(tasklet, "o", state.add_write("y"), None, dace.Memlet("y[i]"))
    guard = ConditionalBlock("guard")
    guard.add_branch(dace.properties.CodeBlock("t > 0"), branch)
    inner.add_node(guard)
    inner.add_edge(stage, guard, dace.InterstateEdge())
    return inner


def invariant_guard_nest(name: str) -> dace.SDFG:
    """``if c > 0: z[i] += 1``."""
    inner = dace.SDFG(name)
    inner.add_array("z", [4], dace.float64)
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("c", dace.int64)
    branch = ControlFlowRegion("taken")
    state = branch.add_state(is_start_block=True)
    tasklet = state.add_tasklet("inc", {"q": None}, {"o": None}, "o = q + 1")
    state.add_edge(state.add_read("z"), None, tasklet, "q", dace.Memlet("z[i]"))
    state.add_edge(tasklet, "o", state.add_write("z"), None, dace.Memlet("z[i]"))
    guard = ConditionalBlock("guard")
    guard.add_branch(dace.properties.CodeBlock("c > 0"), branch)
    inner.add_node(guard, is_start_block=True)
    return inner


def beside_invariant(staged_name: str, staged: dace.SDFG):
    """Map over ``i`` holding ``staged`` and an invariant ``c > 0`` guard."""
    sdfg = dace.SDFG(staged_name)
    for name in ("g", "b", "d"):
        sdfg.add_array(name, [4], dace.float64)
    sdfg.add_symbol("c", dace.int64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    staged_ns = state.add_nested_sdfg(staged, {"g", "y"}, {"y"}, symbol_mapping={"i": "i"})
    state.add_memlet_path(state.add_read("g"), entry, staged_ns, dst_conn="g", memlet=dace.Memlet("g[0:4]"))
    state.add_memlet_path(state.add_read("b"), entry, staged_ns, dst_conn="y", memlet=dace.Memlet("b[0:4]"))
    state.add_memlet_path(staged_ns, exit_node, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[0:4]"))
    invariant = state.add_nested_sdfg(
        invariant_guard_nest("invariant"), {"z"}, {"z"}, symbol_mapping={"i": "i", "c": "c"}
    )
    state.add_memlet_path(state.add_read("d"), entry, invariant, dst_conn="z", memlet=dace.Memlet("d[0:4]"))
    state.add_memlet_path(invariant, exit_node, state.add_write("d"), src_conn="z", memlet=dace.Memlet("d[0:4]"))
    sdfg.validate()
    return sdfg


def test_independent_staged_test_does_not_block_unswitch():
    """``t = g[0]`` (and an unrelated ``junk = g[i]``) leave the invariant guard free to unswitch."""
    staged = staged_guard_nest("staged", "0", unrelated_stage=True)
    assert not staged_guard(staged, {"i"}, {"i": "i"})
    sdfg = beside_invariant("independent_staged_test", staged)
    assert hoist_map_invariant_guards(sdfg) is not None
    sdfg.validate()


def test_map_parameter_dependent_staged_test_blocks_unswitch():
    """``t = g[i]`` depends on the map parameter ``i``: the unswitch must still refuse."""
    staged = staged_guard_nest("staged", "i")
    assert staged_guard(staged, {"i"}, {"i": "i"})
    sdfg = beside_invariant("dependent_staged_test", staged)
    assert hoist_map_invariant_guards(sdfg) is None
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.nodes())
    assert sum(isinstance(n, nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive()) == 1
    sdfg.validate()


def test_reverse_ordered_interstate_stage_chain_stays_refused():
    """``s_t = s_b`` before ``s_b = i`` still taints ``s_t``: the unswitch must refuse, not miss the second hop."""
    staged = reverse_chain_staged_guard_nest("staged")
    order = [(lhs, rhs) for edge in staged.all_interstate_edges() for lhs, rhs in edge.data.assignments.items()]
    assert order == [("s_t", "s_b"), ("s_b", "i")]
    assert staged_guard(staged, {"i"}, {"i": "i"})
    sdfg = beside_invariant("reverse_chain_staged_test", staged)
    assert hoist_map_invariant_guards(sdfg) is None
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.nodes())
    assert sum(isinstance(n, nodes.MapEntry) for n, _ in sdfg.all_nodes_recursive()) == 1
    sdfg.validate()


def test_unanalyzed_prelude_dataflow_fails_closed():
    """A map scope in the prelude is unsupported staging dataflow: the unswitch must refuse, not assume independence."""
    staged = map_scope_staged_guard_nest("staged")
    assert any(isinstance(n, nodes.MapEntry) for state in staged.states() for n in state.nodes())
    assert staged_guard(staged, {"i"}, {"i": "i"})
    sdfg = beside_invariant("unanalyzed_staging", staged)
    assert hoist_map_invariant_guards(sdfg) is None
    assert not any(isinstance(b, ConditionalBlock) for b in sdfg.nodes())
    assert sum(isinstance(n, nodes.MapEntry) for state in sdfg.states() for n in state.nodes()) == 1
    sdfg.validate()


if __name__ == "__main__":
    test_independent_staged_test_does_not_block_unswitch()
    test_map_parameter_dependent_staged_test_blocks_unswitch()
    test_reverse_ordered_interstate_stage_chain_stays_refused()
    test_unanalyzed_prelude_dataflow_fails_closed()
