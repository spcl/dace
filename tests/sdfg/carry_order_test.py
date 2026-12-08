# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A pass that replaces a node keeps the order the node carried: ``SDFGState.ordering_neighbors`` reads it (empty edges
and tokens) and ``SDFGState.carry_order`` gives it to the replacements."""

import numpy as np
import pytest

import dace
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.transformation.passes.split_tasklets import SplitTasklets


def ordered_middle(code: str, outputs: dict[str, str]) -> dace.SDFG:
    """``first`` writes ``F``; ``middle`` (``code``, reading ``A``) writes each output connector to its array; ``last``
    writes ``L``. ``middle`` runs after ``first`` and before ``last`` by tokens alone."""
    sdfg = dace.SDFG("ordered_middle")
    for name in ("A", "F", "L", *outputs.values()):
        sdfg.add_array(name, [1], dace.float64)
    state = sdfg.add_state()
    first = state.add_tasklet("first", {}, {"o"}, "o = 1.0")
    middle = state.add_tasklet("middle", {"a"}, set(outputs), code)
    last = state.add_tasklet("last", {}, {"o"}, "o = 2.0")
    state.add_edge(first, "o", state.add_write("F"), None, Memlet("F[0]"))
    state.add_edge(state.add_read("A"), None, middle, "a", Memlet("A[0]"))
    for conn, name in outputs.items():
        state.add_edge(middle, conn, state.add_write(name), None, Memlet(f"{name}[0]"))
    state.add_edge(last, "o", state.add_write("L"), None, Memlet("L[0]"))
    state.add_dependency(first, middle)
    state.add_dependency(middle, last)
    sdfg.validate()
    return sdfg


def reaches(state: dace.SDFGState, src: nodes.Node, dst: nodes.Node) -> bool:
    seen, stack = {src}, [src]
    while stack:
        for edge in state.out_edges(stack.pop()):
            if edge.dst is dst:
                return True
            if edge.dst not in seen:
                seen.add(edge.dst)
                stack.append(edge.dst)
    return False


def test_ordering_neighbors_resolve_tokens_and_empty_edges():
    sdfg = ordered_middle("x = a", {"x": "X"})
    state = sdfg.start_state
    by_label = {n.label: n for n in state.nodes() if isinstance(n, nodes.Tasklet)}
    entry = state.add_tasklet("entry", {}, {}, "")
    state.add_nedge(entry, by_label["middle"], Memlet())
    before, after = state.ordering_neighbors(by_label["middle"])
    assert before == [by_label["first"], entry] and after == [by_label["last"]]

    # A replacement takes the data edges and the order over
    middle = by_label["middle"]
    reads = [(e.src, e.data) for e in state.in_edges(middle) if e.dst_conn == "a"]
    writes = [(e.dst, e.data) for e in state.out_edges(middle) if e.src_conn == "x"]
    state.detach_node(middle)
    other = state.add_tasklet("other", {"a"}, {"x"}, "x = a")
    for src, memlet in reads:
        state.add_edge(src, None, other, "a", memlet)
    for dst, memlet in writes:
        state.add_edge(other, "x", dst, None, memlet)
    state.carry_order(before, after, [other], [other])
    assert all(reaches(state, b, other) for b in before) and reaches(state, other, by_label["last"])
    sdfg.validate()


# Reproducer (never remove): SplitTasklets detached a tasklet, which deleted its tokens, and re-added only empty
# ordering edges without connectors, so a split tasklet lost the order its tokens carried (12-08, owner review of #2812)
@pytest.mark.parametrize("operations", [False, True])
def test_split_tasklets_keep_the_order_their_tokens_carried(operations: bool):
    if operations:
        sdfg = ordered_middle("x = a * 3.0 + 1.0", {"x": "X"})
        split = SplitTasklets(split_multi_output=False, split_operations=True)
    else:
        sdfg = ordered_middle("x = a + 1.0\ny = a * 2.0", {"x": "X", "y": "Y"})
        split = SplitTasklets(split_multi_output=True, split_operations=False)
    split.apply_pass(sdfg, {})
    sdfg.validate()

    state = sdfg.start_state
    tasklets = [n for n in state.nodes() if isinstance(n, nodes.Tasklet)]
    first = next(t for t in tasklets if t.label == "first")
    last = next(t for t in tasklets if t.label == "last")
    pieces = [t for t in tasklets if t not in (first, last)]
    assert len(pieces) >= 2, [t.label for t in tasklets]
    assert all(reaches(state, first, piece) and reaches(state, piece, last) for piece in pieces)

    arrays = {name: np.zeros(1) for name in sdfg.arrays if not isinstance(sdfg.arrays[name], dace.data.NonMaterial)}
    arrays["A"][0] = 2.0
    sdfg(**arrays)
    assert arrays["F"][0] == 1.0 and arrays["L"][0] == 2.0
    assert arrays["X"][0] == (7.0 if operations else 3.0)
    if not operations:
        assert arrays["Y"][0] == 4.0


if __name__ == "__main__":
    test_ordering_neighbors_resolve_tokens_and_empty_edges()
    test_split_tasklets_keep_the_order_their_tokens_carried(False)
    test_split_tasklets_keep_the_order_their_tokens_carried(True)
