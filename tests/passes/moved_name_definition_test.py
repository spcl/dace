# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``MustDefinition`` over subsets: a write of ``buf[0:m]`` covers a read of ``buf[0:m]`` only while ``m`` keeps its
value."""

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import BreakBlock, ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.buffer_expansion import BufferExpansion

ROWS, COLUMNS = 16, 40
MOVED = ["edge", "branch", "inner", "counter", "swept"]


def copied(region, label: str, source: str, target: str, start: bool = False) -> dace.SDFGState:
    """A state of ``region`` that copies ``source`` to ``target`` for ``k`` in ``0:m``."""
    state = region.add_state(label, is_start_block=start)
    inputs, outputs = {"x": dace.Memlet(source)}, {"y": dace.Memlet(target)}
    state.add_mapped_tasklet(label, {"k": "0:m"}, inputs, "y = x", outputs, external_edges=True)
    return state


def loop_that_moves_a_name(kind: str) -> tuple[dace.SDFG, LoopRegion]:
    """``m = P[i]; buf[0:m] = A[i, 0:m]; B[i, 0:m] = buf[0:m]`` over ``i``, with ``m`` moved to ``Q[i]`` between the two:
    on an ``edge``, in a ``branch``, by an ``inner`` loop around the read, as the ``counter`` of a loop, or in the body
    of the loop that stores (``swept``). ``plain`` does not move it."""
    sdfg = dace.SDFG(f"definition_{kind}")
    for name in ("P", "Q"):
        sdfg.add_array(name, [ROWS], dace.int64)
    for name in ("A", "B"):
        sdfg.add_array(name, [ROWS, COLUMNS], dace.float64)
    sdfg.add_transient("buf", [COLUMNS], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    ones = {"o": dace.Memlet("buf[k]")}
    fill.add_mapped_tasklet("ones", {"k": f"0:{COLUMNS}"}, {}, "o = 1.0", ones, external_edges=True)
    loop = LoopRegion("rows", f"i < {ROWS}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(fill, loop, dace.InterstateEdge())
    first = loop.add_state("first", is_start_block=True)
    moved = dace.InterstateEdge(assignments={"m": "Q[i]"})
    if kind == "swept":
        store = LoopRegion("store", "j < m", "j", "j = 0", "j = j + 1")
        loop.add_node(store)
        element = store.add_state("element", is_start_block=True)
        element.add_nedge(element.add_read("A"), element.add_write("buf"), dace.Memlet("A[i, j] -> [j]"))
        store.add_edge(element, store.add_state("after"), moved)
    else:
        store = copied(loop, "store", "A[i, k]", "buf[k]")
    loop.add_edge(first, store, dace.InterstateEdge(assignments={"m": "P[i]"}))
    if kind == "inner":
        twice = LoopRegion("twice", "j < 2", "j", "j = 0", "j = j + 1")
        loop.add_node(twice)
        loop.add_edge(store, twice, dace.InterstateEdge())
        ahead = twice.add_state("ahead", is_start_block=True)
        twice.add_edge(ahead, copied(twice, "read", "buf[k]", "B[i, k]"), moved)
        propagate_memlets_sdfg(sdfg)
        return sdfg, loop
    read = copied(loop, "read", "buf[k]", "B[i, k]")
    if kind == "branch":
        block, body = ConditionalBlock("even"), ControlFlowRegion("even_body", sdfg=sdfg)
        loop.add_node(block)
        block.add_branch(CodeBlock("i % 2 == 0"), body)
        body.add_edge(body.add_state("a", is_start_block=True), body.add_state("b"), moved)
        between = block
    elif kind == "counter":
        between = LoopRegion("counts", "m < Q[i]", "m", "m = 0", "m = m + 1")
        loop.add_node(between)
        last = between.add_state("last", is_start_block=True)
        last.add_nedge(last.add_read("A"), last.add_write("B"), dace.Memlet(f"A[i, m] -> [i, {COLUMNS - 1}]"))
    else:
        loop.add_edge(store, read, moved if kind == "edge" else dace.InterstateEdge())
        propagate_memlets_sdfg(sdfg)
        return sdfg, loop
    loop.add_edge(store, between, dace.InterstateEdge())
    loop.add_edge(between, read, dace.InterstateEdge())
    propagate_memlets_sdfg(sdfg)
    return sdfg, loop


def values(sdfg: dace.SDFG) -> np.ndarray:
    rng = np.random.default_rng(0)
    p, q = rng.integers(1, COLUMNS // 2, ROWS), rng.integers(COLUMNS // 2, COLUMNS, ROWS)
    a, b = rng.random((ROWS, COLUMNS)), np.zeros((ROWS, COLUMNS))
    sdfg(A=a, B=b, P=p, Q=q)
    return b


@pytest.mark.parametrize("kind", ["plain", *MOVED])
def test_a_write_covers_a_read_only_while_its_names_keep_their_values(kind):
    sdfg, loop = loop_that_moves_a_name(kind)
    sdfg.validate()
    assert BufferExpansion.defined_before_read(loop, "buf") == (kind == "plain")


def test_a_branch_that_leaves_the_loop_is_analyzed():
    """``if Q[i] == 0: break`` between the store and the read: the analysis asked the jump for its regions and raised
    (qe_cegterg's convergence loop). A jump counts as a read of the whole buffer, which ``buf[0:m]`` does not cover, so
    the buffer stays shared."""
    sdfg, loop = loop_that_moves_a_name("plain")
    store, read = (next(block for block in loop.nodes() if block.label == label) for label in ("store", "read"))
    loop.remove_edge(loop.edges_between(store, read)[0])
    block, body = ConditionalBlock("done"), ControlFlowRegion("done_body", sdfg=sdfg)
    loop.add_node(block)
    block.add_branch(CodeBlock("Q[i] == 0"), body)
    body.add_node(BreakBlock("leave", sdfg, body), is_start_block=True)
    loop.add_edge(store, block, dace.InterstateEdge())
    loop.add_edge(block, read, dace.InterstateEdge())
    sdfg.validate()
    assert not BufferExpansion.defined_before_read(loop, "buf")
