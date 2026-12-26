# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A guarded accumulation into an element that several map iterations update keeps its conflict resolution."""

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

SIZE = 9
CASES = [
    (target, wcr, dtype)
    for target in ("i", "j", "0")
    for wcr, dtype in (
        ("lambda x, y: x + y", dace.float64),
        ("lambda x, y: x or y", dace.bool_),
        ("lambda x, y: max(x, y)", dace.float64),
    )
]


def guarded_accumulation(target: str, wcr: str, dtype: dace.typeclass) -> dace.SDFG:
    """``for i, j in map(0:N, 0:N): if C[i, j] > 0: A[target] = wcr(A[target], 1)``."""
    body = dace.SDFG("body")
    for name in ("i", "j"):
        body.add_symbol(name, dace.int64)
    body.add_symbol("guard", dace.float64)
    sdfg = dace.SDFG("guarded_accumulation")
    for owner in (body, sdfg):
        owner.add_array("C", ["N", "N"], dace.float64)
        owner.add_array("A", ["N"], dtype)
    block = ConditionalBlock("positive")
    head = body.add_state(is_start_block=True)
    body.add_node(block)
    body.add_edge(head, block, dace.InterstateEdge(assignments={"guard": "C[i, j]"}))
    arm = ControlFlowRegion("then", sdfg=body)
    block.add_branch(CodeBlock("guard > 0"), arm)
    write = arm.add_state(is_start_block=True)
    value = write.add_tasklet("one", {}, {"_o"}, "_o = 1")
    write.add_edge(value, "_o", write.add_write("A"), None, dace.Memlet(f"A[{target}]", wcr=wcr))
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": "0:N", "j": "0:N"})
    nest = state.add_nested_sdfg(body, {"C"}, {"A"}, symbol_mapping={name: name for name in "ijN"})
    state.add_memlet_path(state.add_read("C"), entry, nest, dst_conn="C", memlet=dace.Memlet("C[i, j]"))
    written = dace.Memlet(f"A[{target}]", wcr=wcr)
    state.add_memlet_path(nest, exit_, state.add_write("A"), src_conn="A", memlet=written)
    return sdfg


# Reproducer: the select of old and new value is no atomic update, so iterations lost each other's (ICON levelmask)
@pytest.mark.parametrize("target, wcr, dtype", CASES)
def test_a_guarded_accumulation_loses_no_update(target, wcr, dtype):
    sdfg = guarded_accumulation(target, wcr, dtype)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    guard = np.random.default_rng(0).random((SIZE, SIZE)) - 0.5
    counts = {"i": (guard > 0).sum(axis=1), "j": (guard > 0).sum(axis=0), "0": (guard > 0).sum() * np.eye(SIZE)[0]}
    expected = counts[target] if "+" in wcr else counts[target] > 0
    result = np.zeros(SIZE, dtype=dtype.type)
    sdfg(C=guard, A=result, N=SIZE)
    np.testing.assert_array_equal(result, expected)
    assert any(edge.data.wcr for state in sdfg.states() for edge in state.edges())


if __name__ == "__main__":
    for case in CASES:
        test_a_guarded_accumulation_loses_no_update(*case)
