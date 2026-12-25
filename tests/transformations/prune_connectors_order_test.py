# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A container that a nested SDFG passes through unused still orders what comes after it. ``PruneConnectors`` removes
the data path and has to leave that order."""

import networkx as nx
import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.transformation.dataflow import PruneConnectors

N = 8


def filled_mask(name: str) -> tuple[dace.SDFG, dace.SDFGState, nodes.AccessNode]:
    """A state that fills ``mask`` with False, and the access node it is in then."""
    sdfg = dace.SDFG(name)
    sdfg.add_transient("mask", [N], dace.bool_)
    sdfg.add_array("clip", [N], dace.bool_)
    sdfg.add_array("out", [N], dace.bool_)
    sdfg.add_array("x", [N], dace.float64)
    state = sdfg.add_state("main", is_start_block=True)
    filled = state.add_access("mask")
    state.add_mapped_tasklet(
        "fill",
        {"i": f"0:{N}"},
        {},
        "o = False",
        {"o": dace.Memlet("mask[i]")},
        output_nodes={"mask": filled},
        external_edges=True,
    )
    after = sdfg.add_state_after(state, "use")
    after.add_mapped_tasklet(
        "copy",
        {"i": f"0:{N}"},
        {"a": dace.Memlet("mask[i]")},
        "o = a",
        {"o": dace.Memlet("out[i]")},
        external_edges=True,
    )
    return sdfg, state, filled


def body(writes_mask: bool) -> dace.SDFG:
    """``x[k] = 1``, and ``mask[k] = True`` if ``writes_mask``; ``mask`` is never read."""
    inner = dace.SDFG("inner")
    inner.add_array("mask", [N], dace.bool_)
    inner.add_array("x", [N], dace.float64)
    inner.add_symbol("k", dace.int64)
    state = inner.add_state()
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    state.add_edge(tasklet, "o", state.add_write("x"), None, dace.Memlet("x[k]"))
    if writes_mask:
        tasklet = state.add_tasklet("mark", {}, {"o"}, "o = True")
        state.add_edge(tasklet, "o", state.add_write("mask"), None, dace.Memlet("mask[k]"))
    return inner


def add_pass_through(state: dace.SDFGState, filled: nodes.AccessNode, writes_mask: bool) -> nodes.AccessNode:
    """A map over a third of the elements around :func:`body`; returns the access node of ``mask`` behind it."""
    nested = state.add_nested_sdfg(
        body(writes_mask), {"mask": None}, {"mask": None, "x": None}, symbol_mapping={"k": "k"}
    )
    entry, exit_ = state.add_map("mid", {"k": "0:3"})
    behind = state.add_access("mask")
    state.add_memlet_path(filled, entry, nested, dst_conn="mask", memlet=dace.Memlet(f"mask[0:{N}]"))
    state.add_memlet_path(nested, exit_, behind, src_conn="mask", memlet=dace.Memlet(f"mask[0:{N}]"))
    state.add_memlet_path(nested, exit_, state.add_write("x"), src_conn="x", memlet=dace.Memlet(f"x[0:{N}]"))
    return behind


def has_path(state: dace.SDFGState, source: str, target: str) -> bool:
    """Whether the map ``target`` runs after the map ``source``."""
    graph = nx.DiGraph([(e.src, e.dst) for e in state.edges()])
    (exit_,) = [n for n in state.nodes() if isinstance(n, nodes.MapExit) and n.map.label.startswith(source)]
    (entry,) = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.label.startswith(target)]
    return nx.has_path(graph, exit_, entry)


def run(sdfg: dace.SDFG) -> np.ndarray:
    clip, out = np.zeros(N, np.bool_), np.zeros(N, np.bool_)
    clip[5] = True
    sdfg(clip=clip, out=out, x=np.zeros(N))
    return out


# Reproducer: ICON velocity tendencies, where the fill of levelmask ran after the fold into it and no level was marked
@pytest.mark.parametrize("ordering_only", [True, False], ids=["empty_memlet", "data"])
def test_a_fold_stays_behind_the_fill_before_a_pruned_pass_through(ordering_only: bool):
    sdfg, state, filled = filled_mask(f"pruned_pass_through_{int(ordering_only)}")
    behind = add_pass_through(state, filled, writes_mask=False)
    entry, exit_ = state.add_map("fold", {"i": f"0:{N}"})
    if ordering_only:
        tasklet = state.add_tasklet("mark", {"c"}, {"o"}, "if c: o = True")
        state.add_nedge(behind, entry, dace.Memlet())
        written = dace.Memlet("mask[i]", wcr="lambda a, b: a or b", dynamic=True)
    else:
        tasklet = state.add_tasklet("mark", {"c", "m"}, {"o"}, "o = m or c")
        state.add_memlet_path(behind, entry, tasklet, dst_conn="m", memlet=dace.Memlet("mask[i]"))
        written = dace.Memlet("mask[i]")
    state.add_memlet_path(state.add_read("clip"), entry, tasklet, dst_conn="c", memlet=dace.Memlet("clip[i]"))
    state.add_memlet_path(tasklet, exit_, state.add_write("mask"), src_conn="o", memlet=written)
    sdfg.validate()
    assert has_path(state, "fill", "fold")

    assert sdfg.apply_transformations_repeated(PruneConnectors) == 1

    sdfg.validate()
    assert has_path(state, "fill", "fold")
    assert run(sdfg).tolist() == [i == 5 for i in range(N)]


def test_a_write_stays_behind_the_fill_when_its_input_is_pruned():
    """The body overwrites some elements of the filled container and never reads it: only the input goes."""
    sdfg, state, filled = filled_mask("pruned_input_before_write")
    add_pass_through(state, filled, writes_mask=True)
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(PruneConnectors) == 1

    sdfg.validate()
    (nested,) = [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]
    assert not nested.in_connectors
    assert has_path(state, "fill", "mid")
    assert run(sdfg).tolist() == [i < 3 for i in range(N)]


def test_no_order_is_left_where_nothing_follows():
    """Nothing accesses the container behind the map: map and fill stay independent."""
    sdfg, state, filled = filled_mask("pruned_dead_end")
    add_pass_through(state, filled, writes_mask=False)
    sdfg.validate()

    assert sdfg.apply_transformations_repeated(PruneConnectors) == 1

    sdfg.validate()
    assert not has_path(state, "fill", "mid")
    assert not run(sdfg).any()


if __name__ == "__main__":
    test_a_fold_stays_behind_the_fill_before_a_pruned_pass_through(True)
    test_a_fold_stays_behind_the_fill_before_a_pruned_pass_through(False)
    test_a_write_stays_behind_the_fill_when_its_input_is_pruned()
    test_no_order_is_left_where_nothing_follows()
