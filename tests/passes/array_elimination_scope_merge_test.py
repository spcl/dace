# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A write that ends inside a map is a sink of that scope: ArrayElimination keeps it apart from the sinks of other
scopes, and the GPU code generators find the map's exit through its entry rather than the scope's first sink.

Reproducer: npbench vadv. MapFusionVertical left the transient ``dcol`` written inside the ``k`` map with no reader.
ArrayElimination merged it with the top-level ``dcol`` sink, routing an edge from an inner map exit past two scope exits,
and the GPU code generator asserted that the scope's first sink is its exit.
"""

import dace
from dace.sdfg import nodes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.array_elimination import ArrayElimination

N = dace.symbol("N")


def kernel_with_an_in_scope_sink(gpu: bool) -> dace.SDFG:
    """``tmp[i] = a[i]``, written by a nested map, ends inside the outer map and ``b[i] = a[i] + 1`` leaves it; on the host ``tmp[0] = 0`` is also
    written outside the map, a second sink of ``tmp`` in another scope."""
    sdfg = dace.SDFG("in_scope_sink_gpu" if gpu else "in_scope_sink")
    storage = dace.StorageType.GPU_Global if gpu else dace.StorageType.Default
    sdfg.add_array("a", [N], dace.float64, storage=storage)
    sdfg.add_array("b", [N], dace.float64, storage=storage)
    # On the GPU ``tmp`` is an output, so code generation keeps its in-scope write
    sdfg.add_array("tmp", [N], dace.float64, storage=storage, transient=not gpu)
    state = sdfg.add_state()
    schedule = dace.ScheduleType.GPU_Device if gpu else dace.ScheduleType.Default
    # The in-scope sink is added before the exit, so it is the scope view's first sink
    the_map = nodes.Map("m", ["i"], dace.subsets.Range.from_string("0:N"), schedule=schedule)
    entry = nodes.MapEntry(the_map)
    state.add_node(entry)
    a = state.add_read("a")
    stash = state.add_tasklet("stash", {"x"}, {"y"}, "y = x")
    inner = state.add_access("tmp")
    exit_ = nodes.MapExit(the_map)
    state.add_node(exit_)
    # As in vadv, a nested map's exit writes the in-scope sink
    inner_entry, inner_exit = state.add_map("stash_map", {"j": "0:1"}, schedule=dace.ScheduleType.Default)
    state.add_memlet_path(a, entry, inner_entry, stash, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(stash, inner_exit, inner, src_conn="y", memlet=dace.Memlet("tmp[i]"))
    bump = state.add_tasklet("bump", {"x"}, {"y"}, "y = x + 1")
    state.add_memlet_path(a, entry, bump, dst_conn="x", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(bump, exit_, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[i]"))
    if not gpu:
        zero = state.add_tasklet("zero", {}, {"y"}, "y = 0")
        state.add_edge(zero, "y", state.add_write("tmp"), None, dace.Memlet("tmp[0]"))
    return sdfg


def test_sinks_of_different_scopes_stay_apart():
    sdfg = kernel_with_an_in_scope_sink(gpu=False)
    state = sdfg.start_state
    ppl.Pipeline([ArrayElimination()]).apply_pass(sdfg, {})
    scope = state.scope_dict()
    for edge in state.edges():
        if isinstance(edge.src, nodes.MapExit):
            assert scope[edge.dst] is scope[state.entry_node(edge.src)], f"{edge.src} -> {edge.dst} crosses a scope"
    tmp_scopes = [scope[n] for n in state.data_nodes() if n.data == "tmp"]
    assert len(tmp_scopes) == 2 and tmp_scopes.count(None) == 1, tmp_scopes


def test_a_gpu_kernel_with_an_in_scope_sink_generates():
    sdfg = kernel_with_an_in_scope_sink(gpu=True)
    sdfg.validate()
    state = sdfg.start_state
    entry = next(n for n in state.nodes() if isinstance(n, nodes.MapEntry))
    # The case the code generators met: the scope view's first sink is not the map's exit
    assert not isinstance(state.scope_subgraph(entry).sink_nodes()[0], nodes.MapExit)
    assert sdfg.generate_code()


if __name__ == "__main__":
    test_sinks_of_different_scopes_stay_apart()
    test_a_gpu_kernel_with_an_in_scope_sink_generates()
