# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A guarded store into an element that several map iterations share is not turned into a select of old and new value."""

import numpy as np
import pytest

import dace
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.cpu_specialization.if_convert_map_bodies import IfConvertParallelMapBodies
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

SIZE = 9


def guarded_store(target: str, inputs: set[str], copied: bool = False) -> dace.SDFG:
    """``for i, j in map(0:N, 0:N): if C[i, j] > 0: A[target] = 1``; ``copied``: ``A[0] = C[i, j]``, a copy whose memlet
    names its source alone."""
    body = dace.SDFG("body")
    for name in ("i", "j"):
        body.add_symbol(name, dace.int64)
    body.add_symbol("guard", dace.float64)
    sdfg = dace.SDFG("guarded_store")
    for owner in (body, sdfg):
        owner.add_array("C", [SIZE, SIZE], dace.float64)
        owner.add_array("A", [1 if copied else SIZE], dace.float64)
    block = ConditionalBlock("positive")
    head = body.add_state(is_start_block=True)
    body.add_node(block)
    body.add_edge(head, block, dace.InterstateEdge(assignments={"guard": "C[i, j]"}))
    arm = ControlFlowRegion("then", sdfg=body)
    block.add_branch(CodeBlock("guard > 0"), arm)
    write = arm.add_state(is_start_block=True)
    if copied:
        write.add_nedge(write.add_read("C"), write.add_write("A"), dace.Memlet("C[i, j]"))
    else:
        value = write.add_tasklet("one", {}, {"_o"}, "_o = 1.0")
        write.add_edge(value, "_o", write.add_write("A"), None, dace.Memlet(f"A[{target}]"))
    state = sdfg.add_state()
    entry, exit_ = state.add_map("m", {"i": f"0:{SIZE}", "j": f"0:{SIZE}"}, schedule=dace.ScheduleType.CPU_Multicore)
    nest = state.add_nested_sdfg(body, inputs, {"A"}, symbol_mapping={name: name for name in "ij"})
    for name in sorted(inputs):
        whole = dace.Memlet.from_array(name, sdfg.arrays[name])
        state.add_memlet_path(state.add_read(name), entry, nest, dst_conn=name, memlet=whole)
    whole = dace.Memlet.from_array("A", sdfg.arrays["A"])
    state.add_memlet_path(nest, exit_, state.add_write("A"), src_conn="A", memlet=whole)
    return sdfg


def keeps_the_branch(sdfg: dace.SDFG) -> bool:
    return any(isinstance(b, ConditionalBlock) for b in sdfg.all_control_flow_blocks(recursive=True))


def check(sdfg: dace.SDFG, target: str) -> None:
    guard = np.random.default_rng(0).random((SIZE, SIZE)) - 0.8
    hit = {"i": (guard > 0).any(axis=1), "j": (guard > 0).any(axis=0), "0": (guard > 0).any() * np.eye(SIZE)[0] > 0}
    result = np.full(SIZE, 7.0)
    sdfg(C=guard, A=result)
    np.testing.assert_array_equal(result, np.where(hit[target], 1.0, 7.0))


# Reproducer: sptrsv_level stores ``diag`` under ``col == row``; the select stored the old value over it
@pytest.mark.parametrize("target", ("i", "j", "0"))
def test_the_vectorizer_keeps_a_shared_store_guarded(target):
    sdfg = guarded_store(target, {"C"})
    VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    assert keeps_the_branch(sdfg)
    check(sdfg, target)


def test_if_conversion_keeps_a_shared_store_guarded():
    sdfg = guarded_store("0", {"C", "A"})
    IfConvertParallelMapBodies().apply_pass(sdfg, {})
    assert keeps_the_branch(sdfg)
    check(sdfg, "0")


# Reproducer: such a copy has no destination subset, and icon_velocity_tendencies stopped with an AttributeError
@pytest.mark.parametrize("vectorized", (True, False))
def test_a_guarded_copy_into_a_shared_element_keeps_its_guard(vectorized):
    sdfg = guarded_store("0", {"C", "A"}, copied=True)
    if vectorized:
        VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    else:
        IfConvertParallelMapBodies().apply_pass(sdfg, {})
    assert keeps_the_branch(sdfg)
    guard, result = np.full((SIZE, SIZE), -1.0), np.array([7.0])
    guard[4, 5] = 3.0
    sdfg(C=guard, A=result)
    np.testing.assert_array_equal(result, [3.0])


@dace.program
def guarded_scatter(out: dace.float64[5], idx: dace.int64[24], v: dace.float64[24]):
    for i in dace.map[0:24]:
        if v[i] > 0:
            out[idx[i]] = v[i]


def test_a_guarded_scatter_stores_only_where_the_guard_holds():
    """Lanes of one tile share an element, one with the guard and others without: a select stores the old value over
    the new one, a masked scatter does not."""
    sdfg = guarded_scatter.to_sdfg(simplify=True)
    VectorizeCPUMultiDim(VectorizeConfig(widths=(8,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})
    idx = np.arange(24, dtype=np.int64) // 8 % 5
    v = np.where(np.arange(24) % 8 == 2, np.arange(24) + 1.0, -1.0)
    out = np.zeros(5)
    sdfg(out=out, idx=idx, v=v)
    np.testing.assert_array_equal(out, [3.0, 11.0, 19.0, 0.0, 0.0])


if __name__ == "__main__":
    for case in ("i", "j", "0"):
        test_the_vectorizer_keeps_a_shared_store_guarded(case)
    test_if_conversion_keeps_a_shared_store_guarded()
    for case in (True, False):
        test_a_guarded_copy_into_a_shared_element_keeps_its_guard(case)
    test_a_guarded_scatter_stores_only_where_the_guard_holds()
