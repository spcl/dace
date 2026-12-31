# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A write-conflict-resolving copy adds into its target, whichever container its memlet names."""

import numpy as np
import pytest

import dace
from dace.sdfg import dealias

ADD = "lambda a, b: a + b"
N = 1000


def resolving_copy(side: str, source: str, target: str, subset: str, other: str | None) -> dace.Memlet:
    """The memlet of a copy of ``source[other]`` into ``target[subset]``, described on ``side``."""
    if side == "target":
        return dace.Memlet(data=target, subset=subset, other_subset=other, wcr=ADD)
    return dace.Memlet(data=source, subset=other or subset, other_subset=subset if other else None, wcr=ADD)


def sum_through_exit(side: str, indexed: bool, gpu: bool) -> dace.SDFG:
    """``R[0]`` sums ``N`` ones, each held in a transient and copied out of the map. ``indexed`` gives each iteration
    its own element of the transient, so only the target shows that the iterations meet."""
    sdfg = dace.SDFG(f"wcr_exit_{side}_{int(indexed)}_{int(gpu)}")
    sdfg.add_array("A", [N], dace.int32)
    sdfg.add_array("R", [1], dace.int32)
    sdfg.add_transient("p", [N if indexed else 1], dace.int32)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("each", {"i": f"0:{N}"})
    tasklet = state.add_tasklet("take", {"v"}, {"o"}, "o = v")
    local = state.add_access("p")
    at = "i" if indexed else "0"
    state.add_memlet_path(state.add_read("A"), entry, tasklet, dst_conn="v", memlet=dace.Memlet("A[i]"))
    state.add_edge(tasklet, "o", local, None, dace.Memlet(f"p[{at}]"))
    state.add_memlet_path(local, exit_node, state.add_write("R"), memlet=resolving_copy(side, "p", "R", "0", at))
    return sdfg


def sum_in_body(side: str, width: int, consume_pes: int = 0) -> dace.SDFG:
    """``R`` sums ``N`` ones in each element. A nested SDFG in a map or consume scope copies ``width`` values from a
    transient into its output, both ends in the same scope."""
    body = dace.SDFG("body")
    body.add_array("x", [1], dace.int32)
    body.add_array("y", [width], dace.int32)
    body.add_transient("p", [width], dace.int32)
    state = body.add_state()
    local = state.add_access("p")
    outputs = [f"o{j}" for j in range(width)]
    tasklet = state.add_tasklet("take", {"v"}, set(outputs), "; ".join(f"{o} = v" for o in outputs))
    state.add_edge(state.add_read("x"), None, tasklet, "v", dace.Memlet("x[0]"))
    for j, output in enumerate(outputs):
        state.add_edge(tasklet, output, local, None, dace.Memlet(f"p[{j}]"))
    whole = f"0:{width}"
    # The source side is left unnamed: it is the whole transient
    state.add_edge(local, None, state.add_write("y"), None, resolving_copy(side, "p", "y", whole, None))

    sdfg = dace.SDFG(f"wcr_body_{side}_{width}_{consume_pes}")
    sdfg.add_array("R", [width], dace.int32)
    state = sdfg.add_state()
    if consume_pes:
        sdfg.add_stream("S", dace.int32, transient=True)
        state.add_mapped_tasklet("fill", {"k": f"0:{N}"}, {}, "o = 1", {"o": dace.Memlet("S[0]")}, external_edges=True)
        stream = state.sink_nodes()[0]
        entry, exit_node = state.add_consume("consume", ("q", str(consume_pes)))
        node = state.add_nested_sdfg(body, {"x"}, {"y"})
        state.add_edge(stream, None, entry, "IN_stream", dace.Memlet("S[0]"))
        state.add_edge(entry, "OUT_stream", node, "x", dace.Memlet("S[0]"))
    else:
        sdfg.add_array("A", [N], dace.int32)
        entry, exit_node = state.add_map("each", {"i": f"0:{N}"})
        node = state.add_nested_sdfg(body, {"x"}, {"y"})
        state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(
        node, exit_node, state.add_write("R"), src_conn="y", memlet=dace.Memlet(f"R[{whole}]", wcr=ADD)
    )
    dealias.convert_legacy_nested_sdfgs(sdfg)
    return sdfg


def run(sdfg: dace.SDFG, width: int = 1) -> list[int]:
    result = np.zeros(width, np.int32)
    arguments = {"A": np.ones(N, np.int32)} if "A" in sdfg.arrays else {}
    sdfg(R=result, **arguments)
    return result.tolist()


# Reproducer (never remove): a memlet naming the source of a resolving copy added into the source
@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
@pytest.mark.parametrize("consume_pes", [0, 4])
@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("side", ["source", "target"])
def test_a_copy_in_a_parallel_body_adds_into_its_target(side, width, consume_pes, implementation):
    with dace.config.set_temporary("compiler", "cpu", "implementation", value=implementation):
        assert run(sum_in_body(side, width, consume_pes), width) == [N] * width


@pytest.mark.parametrize("implementation", ["legacy", "experimental_readable"])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("side", ["source", "target"])
def test_a_copy_through_a_map_exit_adds_into_its_target(side, indexed, implementation):
    with dace.config.set_temporary("compiler", "cpu", "implementation", value=implementation):
        assert run(sum_through_exit(side, indexed, gpu=False)) == [N]


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", ["legacy", "experimental"])
@pytest.mark.parametrize("program", ["body", "exit", "indexed_exit"])
@pytest.mark.parametrize("side", ["source", "target"])
def test_a_copy_in_a_kernel_adds_into_its_target(side, program, implementation):
    if program == "body":
        sdfg = sum_in_body(side, 1)
    else:
        sdfg = sum_through_exit(side, program == "indexed_exit", gpu=True)
    sdfg.apply_gpu_transformations()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        assert run(sdfg) == [N]


if __name__ == "__main__":
    for implementation in ("legacy", "experimental_readable"):
        for side in ("source", "target"):
            for width in (1, 4):
                for consume_pes in (0, 4):
                    test_a_copy_in_a_parallel_body_adds_into_its_target(side, width, consume_pes, implementation)
            for indexed in (False, True):
                test_a_copy_through_a_map_exit_adds_into_its_target(side, indexed, implementation)
