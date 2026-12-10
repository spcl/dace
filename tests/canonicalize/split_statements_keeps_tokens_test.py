# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Splitting a loop's statements prunes each copy of the loop to its own group without losing the other copies' tokens.

Reproducer of the CI ``'NoneType' object has no attribute 'arrays'`` (qe_vexx, CloudSC normalize_statements): the copies
were pruned before they joined the SDFG, and a node removal reads the SDFG's descriptors to find its tokens. Pruned in
the SDFG, a copy that drops a shared ``__dep`` token must leave its descriptor to the copy that keeps it.
"""

import numpy as np

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.loop_distribution import (
    split_statements_in_order,
)


def loop_of_two_statements() -> tuple[dace.SDFG, LoopRegion, list[list[int]]]:
    """``for i: A[i] = 1; B[i] = 2 (ordered after A by a token) | C[i] = 3``, and the two node groups."""
    sdfg = dace.SDFG("split_statements_keeps_tokens")
    for name in "ABC":
        sdfg.add_array(name, [8], dace.float64)
    loop = LoopRegion("loop", "i < 8", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    writers = {}
    for name, value in (("A", 1.0), ("B", 2.0), ("C", 3.0)):
        tasklet = body.add_tasklet(f"set_{name}", {}, {"o": None}, f"o = {value}")
        body.add_edge(tasklet, "o", body.add_write(name), None, dace.Memlet(f"{name}[i]"))
        writers[name] = tasklet
    token = body.add_dependency(writers["A"], writers["B"])
    nodes = list(body.nodes())
    second = [nodes.index(writers["C"]), nodes.index(body.out_edges(writers["C"])[0].dst)]
    first = [k for k in range(len(nodes)) if k not in second]
    assert nodes.index(token) in first
    return sdfg, loop, [first, second]


# Reproducer (never remove): split_statements pruned its loop copies outside the SDFG ('NoneType' has no 'arrays'), and a
# copy dropping a shared token removed its descriptor; CI qe_vexx and CloudSC normalize_statements (fix 95be349331)
def test_split_statements_keeps_the_token_of_the_copy_that_keeps_it():
    sdfg, loop, groups = loop_of_two_statements()
    split_statements_in_order(loop, groups)

    tokens = [n.data for st in sdfg.states() for n in st.data_nodes() if n.data.startswith("__dep_")]
    assert len(tokens) == 1 and tokens[0] in sdfg.arrays
    sdfg.validate()

    arrays = {name: np.zeros(8) for name in "ABC"}
    sdfg(**arrays)
    for name, value in (("A", 1.0), ("B", 2.0), ("C", 3.0)):
        assert np.all(arrays[name] == value), name


if __name__ == "__main__":
    test_split_statements_keeps_the_token_of_the_copy_that_keeps_it()
