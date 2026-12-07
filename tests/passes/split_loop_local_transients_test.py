# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""SplitLoopLocalTransients derives the SDFG facts once, not once per access of every loop and array.

Each coverage proof used to call ``sdfg.facts()``, which walks the SDFG, so canonicalization of an SDFG with
thousands of states stalled for tens of minutes in this pass.
"""

import dace
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.split_loop_local_transients import SplitLoopLocalTransients

LOOPS = 3


def shared_scratch() -> SDFG:
    """``LOOPS`` loops, each overwriting the whole transient ``t`` first and then copying it into ``out``."""
    sdfg = SDFG("shared_scratch")
    sdfg.add_array("src", [4], dace.float64)
    sdfg.add_array("out", [4], dace.float64)
    sdfg.add_transient("t", [4], dace.float64)
    for k in range(LOOPS):
        loop = LoopRegion(f"loop{k}", f"i{k} < 2", f"i{k}", f"i{k} = 0", f"i{k} = i{k} + 1")
        sdfg.add_node(loop, is_start_block=k == 0)
        if k:
            sdfg.add_edge(sdfg.nodes()[-2], loop, dace.InterstateEdge())
        state = loop.add_state("body", is_start_block=True)
        state.add_nedge(state.add_read("src"), state.add_access("t"), dace.Memlet("src[0:4]"))
        state.add_nedge(state.nodes()[-1], state.add_write("out"), dace.Memlet("t[0:4]"))
    return sdfg


def test_facts_derived_once() -> None:
    sdfg = shared_scratch()
    derived = [0]
    original = SDFG.derive_facts

    def counting(self: SDFG, assigned=None):
        derived[0] += 1
        return original(self, assigned)

    SDFG.derive_facts = counting
    try:
        SplitLoopLocalTransients().apply_pass(sdfg, {})
    finally:
        SDFG.derive_facts = original
    assert derived[0] == 1, derived[0]


if __name__ == "__main__":
    test_facts_derived_once()
