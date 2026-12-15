# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A transient allocated under a loop-variant condition and freed at the end of the loop body is freed once."""

import re

import numpy as np

import dace
from dace import InterstateEdge
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion

N = dace.symbol("N")


def build() -> dace.SDFG:
    """``DO k``: ``IF (flags(k))`` sizes, allocates, fills, and copies out ``buf``; the free resets ``buf = nullptr``."""
    sdfg = dace.SDFG("allocated_in_a_loop_variant_if")
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_array("flags", [2], dace.int32)
    sdfg.add_symbol("d0", dace.int64)
    sdfg.add_transient("buf", ["d0"], dace.float64)
    init = sdfg.add_state("init", is_start_block=True)
    loop = LoopRegion("loop", "k < 2", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, InterstateEdge(assignments={"d0": "0"}))
    start = loop.add_state("start", is_start_block=True)
    cond = ConditionalBlock("if_body")
    loop.add_node(cond)
    loop.add_edge(start, cond, InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg)
    cond.add_branch(CodeBlock("flags[k] != 0"), arm)
    first = arm.add_state("start_arm", is_start_block=True)
    fill = arm.add_state("fill")
    arm.add_edge(first, fill, InterstateEdge(assignments={"d0": "N"}))
    fill.add_mapped_tasklet("fill", {"i": "0:d0"}, {}, "o = i + k", {"o": dace.Memlet("buf[i]")}, external_edges=True)
    cp = arm.add_state_after(fill, "cp")
    cp.add_mapped_tasklet(
        "cp",
        {"i": "0:N"},
        {"x": dace.Memlet("buf[i]")},
        "o = x",
        {"o": dace.Memlet("out[i]")},
        external_edges=True,
    )
    return sdfg


# Reproducer: the free at the end of the loop body left the pointer dangling, so an iteration that skipped the
# allocation freed the previous iteration's buffer again (valgrind: "Invalid free()")
def test_a_free_past_a_skipped_allocation_frees_nothing():
    sdfg = build()
    code = sdfg.generate_code()[0].clean_code
    assert re.search(r"delete_array\(buf, 64\);\s*buf = nullptr;", code), code
    for flags, expected in (((1, 0), np.arange(5)), ((0, 1), np.arange(5) + 1), ((1, 1), np.arange(5) + 1)):
        out = np.zeros(5)
        sdfg(out=out, flags=np.array(flags, dtype=np.int32), N=5)
        assert np.allclose(out, expected), flags


def test_gpu_declared_transient_pointer_is_initialized_to_nullptr():
    """A ``GPU_Global`` or ``CPU_Pinned`` transient declared separately from its allocation initializes to ``nullptr``
    so a free past a skipped branch allocation never frees an uninitialized pointer."""
    for storage, schedule in (
        (dace.StorageType.GPU_Global, dace.ScheduleType.GPU_Device),
        (dace.StorageType.CPU_Pinned, dace.ScheduleType.Sequential),
    ):
        sdfg = build()
        sdfg.arrays["buf"].storage = storage
        if storage == dace.StorageType.GPU_Global:
            sdfg.arrays["out"].storage = storage
        for node, _ in sdfg.all_nodes_recursive():
            if isinstance(node, dace.nodes.MapEntry):
                node.map.schedule = schedule
        code = sdfg.generate_code()[0].clean_code
        assert re.search(r"double \*\s*buf = nullptr;", code), (storage, code)


if __name__ == "__main__":
    test_a_free_past_a_skipped_allocation_frees_nothing()
    test_gpu_declared_transient_pointer_is_initialized_to_nullptr()
