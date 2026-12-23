# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The main passes compute the same values whether a copy's memlet names its source or its destination."""

import numpy as np
import pytest

import dace
from dace import Memlet
from dace.properties import CodeBlock
from dace.sdfg import SDFG, SDFGState
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import MapFusionVertical
from dace.transformation.interstate import LoopToMap, StateFusionExtended
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator
from dace.transformation.passes.scalar_fission import PrivatizeScalarsAndArrays
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import ISA
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = 16


def copy(state: SDFGState, src, dst, src_subset: str, dst_subset: str, names: str):
    """``src[src_subset] -> dst[dst_subset]``, the memlet named after ``names``."""
    named, here, there = (src, src_subset, dst_subset) if names == "source" else (dst, dst_subset, src_subset)
    state.add_edge(src, None, dst, None, Memlet(data=named.data, subset=here, other_subset=there))


def loop_over(sdfg: SDFG, label: str, after=None) -> SDFGState:
    loop = LoopRegion(label, f"i < {N}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=after is None)
    if after is not None:
        sdfg.add_edge(after, loop, dace.InterstateEdge())
    return loop.add_state(f"{label}_body", is_start_block=True)


def two_loops(names: str) -> SDFG:
    """``b[i, 1] = a[i]``, then ``c[N - 1 - i] = b[i, 1]``: the ranks of the ends differ."""
    sdfg = SDFG(f"two_loops_{names}")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_transient("b", [N, 2], dace.float64)
    sdfg.add_array("c", [N], dace.float64)
    first = loop_over(sdfg, "first")
    copy(first, first.add_read("a"), first.add_write("b"), "i", "i, 1", names)
    second = loop_over(sdfg, "second", after=first.parent_graph)
    copy(second, second.add_read("b"), second.add_write("c"), "i, 1", f"{N - 1} - i", names)
    return sdfg


def staged(names: str) -> SDFG:
    """``c[N - 1 - i] = 2 * a[i]`` through a scalar staged by a copy."""
    sdfg = SDFG(f"staged_{names}")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("c", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    sdfg.add_transient("u", [1], dace.float64)
    state = loop_over(sdfg, "body")
    t, u = state.add_access("t"), state.add_access("u")
    copy(state, state.add_read("a"), t, "i", "0", names)
    tasklet = state.add_tasklet("double", {"v"}, {"o"}, "o = 2 * v")
    state.add_edge(t, None, tasklet, "v", Memlet("t[0]"))
    state.add_edge(tasklet, "o", u, None, Memlet("u[0]"))
    copy(state, u, state.add_write("c"), "0", f"{N - 1} - i", names)
    return sdfg


PROGRAMS = {two_loops: 1.0, staged: 2.0}


def parallelize(sdfg: SDFG) -> None:
    sdfg.apply_transformations_repeated(LoopToMap)


def state_fusion(sdfg: SDFG) -> None:
    parallelize(sdfg)
    sdfg.apply_transformations_repeated(StateFusionExtended)


def map_fusion(sdfg: SDFG) -> None:
    state_fusion(sdfg)
    sdfg.apply_transformations_repeated(MapFusionVertical)


def propagation(sdfg: SDFG) -> None:
    parallelize(sdfg)
    propagate_memlets_sdfg(sdfg)


def privatization(sdfg: SDFG) -> None:
    ppl.Pipeline([PrivatizeScalarsAndArrays()]).apply_pass(sdfg, {})
    parallelize(sdfg)


def canonical(sdfg: SDFG) -> None:
    canonicalize(sdfg, target="cpu")


def vectorized(sdfg: SDFG) -> None:
    canonicalize(sdfg, target="cpu")
    VectorizeCPUMultiDim(VectorizeConfig(widths=(4,), target_isa=ISA.SCALAR)).apply_pass(sdfg, {})


PASSES = [parallelize, state_fusion, map_fusion, propagation, privatization, canonical, vectorized]


@pytest.mark.parametrize("names", ("source", "destination"))
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda p: p.__name__)
@pytest.mark.parametrize("transform", PASSES, ids=lambda p: p.__name__)
def test_values_after_pass(transform, program, names):
    sdfg = program(names)
    transform(sdfg)
    sdfg.validate()
    a = np.arange(1.0, N + 1)
    c = np.zeros(N)
    sdfg(a=a, c=c)

    np.testing.assert_array_equal(c, PROGRAMS[program] * a[::-1])


def guarded_self_copy() -> SDFG:
    """``if flag >= 2: a[0, j] = a[3, j]`` in a map body: both ends of the copy name ``a``."""
    sdfg = SDFG("guarded_self_copy")
    sdfg.add_symbol("flag", dace.int64)
    sdfg.add_array("a", [4, N], dace.float64)
    body = SDFG("body")
    body.add_symbol("flag", dace.int64)
    body.add_symbol("j", dace.int64)
    body.add_array("a", [4, N], dace.float64)
    guard = ConditionalBlock("guard", sdfg=body, parent=body)
    then = ControlFlowRegion("then", sdfg=body)
    moved = then.add_state("move", is_start_block=True)
    moved.add_nedge(moved.add_read("a"), moved.add_write("a"), Memlet(data="a", subset="3, j", other_subset="0, j"))
    guard.add_branch(CodeBlock("flag >= 2"), then)
    body.add_node(guard, is_start_block=True)
    state = sdfg.add_state()
    entry, exit = state.add_map("columns", {"j": f"0:{N}"})
    nest = state.add_nested_sdfg(body, {"a"}, {"a"}, symbol_mapping={"flag": "flag", "j": "j"})
    state.add_memlet_path(state.add_read("a"), entry, nest, dst_conn="a", memlet=Memlet(f"a[0:4, 0:{N}]"))
    state.add_memlet_path(nest, exit, state.add_write("a"), src_conn="a", memlet=Memlet(f"a[0:4, 0:{N}]"))
    return sdfg


@pytest.mark.parametrize("transform", PASSES, ids=lambda p: p.__name__)
def test_values_of_an_if_converted_self_copy(transform):
    sdfg = guarded_self_copy()
    transform(sdfg)
    sdfg.validate()
    a = np.arange(4.0 * N).reshape(4, N).copy()
    expected = a.copy()
    expected[0] = expected[3]
    sdfg(a=a, flag=2)

    np.testing.assert_array_equal(a, expected)


@pytest.mark.parametrize("names", ("source", "destination"))
@pytest.mark.parametrize("program", PROGRAMS, ids=lambda p: p.__name__)
def test_offload_emits_code(program, names):
    """Values need a GPU, the generated code needs none."""
    sdfg = program(names)
    canonicalize(sdfg, target="gpu")
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert sdfg.generate_code()


if __name__ == "__main__":
    for transform in PASSES:
        test_values_of_an_if_converted_self_copy(transform)
    for program in PROGRAMS:
        for names in ("source", "destination"):
            for transform in PASSES:
                test_values_after_pass(transform, program, names)
            test_offload_emits_code(program, names)
