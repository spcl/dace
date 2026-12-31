# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A conditional without an ``else`` whose only arm is a pinned sequential fallback copies only inside that arm.

``__populate_open_node_sets`` places a conditional for its one real arm, since the fall-through arm added for the
missing ``else`` uses nothing. When that arm is a fallback loop, which is host code, the conditional took the arm's
host use as its entry location: the device-to-host copy went before the conditional and the copy back after it, so
every execution paid both, the arm taken or not. qe_vexx_k's ``if okvan and tqr`` scatter into ``rhoc`` moved 1.77 MB
to the host and back once per band pair this way, about 0.9 GB per call at the configuration that never takes it.

The copies belong to the arm (:func:`in_sequential_specialization_arm`), and a block nested in the arm, such as a
conditional in the fallback loop's body, still takes its location from what it contains, or the loop copies once per
iteration (the first version of the fix did).
"""

import numpy as np
import pytest

import dace
from dace import InterstateEdge, Memlet
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.loop_specialization import SPECIALIZATION_FALLBACK_PIN
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator

N = dace.symbol("N")


def one_armed_fallback(
    nested_conditional: bool = False, condition: str = "flag != 0", kernel_arm: bool = False
) -> dace.SDFG:
    """``C = 2 * A`` in a kernel; ``if flag != 0`` a pinned loop ``C[idx[j]] += A[j]``; ``out = C + 1`` in a kernel.

    With ``nested_conditional``, the loop's body is itself an ``if`` (``j >= 0``, always taken), as canonicalization
    leaves qe_vexx_k's scatter. With ``kernel_arm``, a kernel adds ``A`` where ``condition`` holds, and the loop runs
    where it does not."""
    sdfg = dace.SDFG("one_armed_fallback")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("idx", [N], dace.int64)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_array("table", [4], dace.int64)
    sdfg.add_symbol("flag", dace.int32)
    sdfg.add_transient("C", [N], dace.float64)
    write = sdfg.add_state("write_C", is_start_block=True)
    write.add_mapped_tasklet(
        "double", {"i": "0:N"}, {"a": Memlet("A[i]")}, "c = 2 * a", {"c": Memlet("C[i]")}, external_edges=True
    )
    guard = ConditionalBlock("only_when_flag")
    sdfg.add_node(guard)
    sdfg.add_edge(write, guard, InterstateEdge())
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    if kernel_arm:
        kernel = ControlFlowRegion("kernel_arm", sdfg=sdfg)
        guard.add_branch(CodeBlock(condition), kernel)
        kernel.add_state("add_A", is_start_block=True).add_mapped_tasklet(
            "add",
            {"i": "0:N"},
            {"a": Memlet("A[i]"), "b": Memlet("C[i]")},
            "c = a + b",
            {"c": Memlet("C[i]")},
            external_edges=True,
        )
    guard.add_branch(None if kernel_arm else CodeBlock(condition), arm)
    loop = LoopRegion("scatter", "j < N", "j", "j = 0", "j = j + 1")
    loop.pinned_by = SPECIALIZATION_FALLBACK_PIN
    arm.add_node(loop, is_start_block=True)
    if nested_conditional:
        inner = ConditionalBlock("inner")
        loop.add_node(inner, is_start_block=True)
        body_region = ControlFlowRegion("inner_arm", sdfg=sdfg)
        inner.add_branch(CodeBlock("j >= 0"), body_region)
        body = body_region.add_state("body", is_start_block=True)
    else:
        body = loop.add_state("body", is_start_block=True)
    scatter = body.add_tasklet(
        "scatter",
        {"a": None, "k": None, "c_in": None},
        {"c_out": None},
        "c_out[k] = c_in[k] + a",
    )
    body.add_edge(body.add_read("A"), None, scatter, "a", Memlet("A[j]"))
    body.add_edge(body.add_read("idx"), None, scatter, "k", Memlet("idx[j]"))
    body.add_edge(body.add_read("C"), None, scatter, "c_in", Memlet("C[0:N]"))
    body.add_edge(scatter, "c_out", body.add_write("C"), None, Memlet("C[0:N]"))
    read = sdfg.add_state("read_C")
    sdfg.add_edge(guard, read, InterstateEdge())
    read.add_mapped_tasklet(
        "plus_one", {"i": "0:N"}, {"c": Memlet("C[i]")}, "o = c + 1", {"o": Memlet("out[i]")}, external_edges=True
    )
    return sdfg


def offloaded(nested_conditional: bool = False, **options) -> dace.SDFG:
    sdfg = one_armed_fallback(nested_conditional, **options)
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


def enclosing(block: ControlFlowBlock) -> list[ControlFlowRegion]:
    """The control-flow regions around ``block``, innermost first."""
    found: list[ControlFlowRegion] = []
    region = block.parent_graph
    while region is not None and not isinstance(region, dace.SDFG):
        found.append(region)
        region = region.parent_graph
    return found


def copies_of(sdfg: dace.SDFG, prefix: str) -> list[tuple[str, bool, bool]]:
    """``(state, inside the arm, inside the fallback loop)`` for every copy between two access nodes of ``prefix``."""
    return [
        (state.label, "arm" in regions, "scatter" in regions)
        for state in sdfg.states()
        for regions in [{region.label for region in enclosing(state)}]
        for src in state.data_nodes()
        if src.data.startswith(prefix)
        for dst in state.successors(src)
        if isinstance(dst, dace.nodes.AccessNode) and dst.data.startswith(prefix)
    ]


@pytest.mark.parametrize("nested_conditional", [False, True])
def test_the_fallback_arm_copies_only_inside_itself(nested_conditional: bool) -> None:
    """``C`` crosses to the host and back inside the arm, once: none at the top level, none per iteration."""
    copies = copies_of(offloaded(nested_conditional), "C")
    assert copies, "the host loop reads C, so the arm must copy it"
    assert all(inside_arm for name, inside_arm, in_loop in copies), copies
    assert not any(in_loop for name, inside_arm, in_loop in copies), copies


@pytest.mark.parametrize("kernel_arm", [False, True])
def test_a_check_that_reads_an_array_leaves_the_copies_in_the_arm(kernel_arm: bool) -> None:
    """ICON's cell loop: the check compares elements of index tables, which the host reads ahead of either arm."""
    copies = copies_of(offloaded(condition="table[0] <= table[1]", kernel_arm=kernel_arm), "C")
    assert copies and all(inside_arm and not in_loop for name, inside_arm, in_loop in copies), copies


@pytest.mark.gpu
@pytest.mark.parametrize("flag", [0, 1])
@pytest.mark.parametrize("nested_conditional", [False, True])
def test_the_one_armed_fallback_computes_what_numpy_computes(flag: int, nested_conditional: bool) -> None:
    """The arm taken and not taken give NumPy's result."""
    n = 16
    sdfg = offloaded(nested_conditional)
    for node, _parent in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device:
            node.map.schedule = node.map.schedule.replace(block_size=(128, 1, 1))
    A = np.arange(1, n + 1, dtype=np.float64)
    idx = (np.arange(n, dtype=np.int64) * 5) % n
    out = np.zeros(n)
    sdfg(A=A, idx=idx, out=out, table=np.zeros(4, np.int64), N=n, flag=flag)
    C = 2 * A
    if flag:
        np.add.at(C, idx, A)
    np.testing.assert_array_equal(out, C + 1)


if __name__ == "__main__":
    test_the_fallback_arm_copies_only_inside_itself(False)
    test_the_fallback_arm_copies_only_inside_itself(True)
    test_the_one_armed_fallback_computes_what_numpy_computes(0, False)
    test_the_one_armed_fallback_computes_what_numpy_computes(0, True)
    test_the_one_armed_fallback_computes_what_numpy_computes(1, False)
    test_the_one_armed_fallback_computes_what_numpy_computes(1, True)
