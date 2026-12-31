# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for ``privatize_transients``, the inverse of ``lift_transients``."""

import copy

import numpy as np
import pytest

import dace
from dace.sdfg import SDFG, nodes
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion
from dace.transformation.passes.lift_transients import lift_transients
from dace.transformation.passes.privatize_transients import (
    PrivatizeTransients,
    control_flow_read,
    privatize_refusal,
    privatize_transient,
)

N, K = 6, 4


def fortran_strides(shape):
    strides = [1]
    for dim in shape[:-1]:
        strides.append(strides[-1] * dim)
    return strides


def scratch_body() -> SDFG:
    """``t[k] = 2 * a[k] + 1``, then ``b[k] = t[k] + t[N - 1 - k]``: every read of ``t`` follows its write."""
    inner = SDFG("scratch_body")
    inner.add_array("a", [N], dace.float64)
    inner.add_array("b", [N], dace.float64)
    inner.add_transient("t", [N], dace.float64)
    fill = inner.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet(
        "fill",
        {"k": f"0:{N}"},
        {"x": dace.Memlet("a[k]")},
        "y = 2 * x + 1",
        {"y": dace.Memlet("t[k]")},
        external_edges=True,
    )
    use = inner.add_state_after(fill, "use")
    use.add_mapped_tasklet(
        "use",
        {"k": f"0:{N}"},
        {"lo": dace.Memlet("t[k]"), "hi": dace.Memlet(f"t[{N - 1} - k]")},
        "y = lo + hi",
        {"y": dace.Memlet("b[k]")},
        external_edges=True,
    )
    return inner


def program_with_body_in_map(name: str, inner: SDFG) -> SDFG:
    """``inner`` called once per column ``jb`` of ``A`` and ``B``."""
    top = SDFG(name)
    top.add_array("A", [N, K], dace.float64, strides=fortran_strides((N, K)))
    top.add_array("B", [N, K], dace.float64, strides=fortran_strides((N, K)))
    state = top.add_state()
    entry, exit_ = state.add_map("outer", {"jb": f"0:{K}"}, schedule=dace.ScheduleType.Sequential)
    node = state.add_nested_sdfg(inner, {"a": None}, {"b": None})
    state.add_memlet_path(state.add_read("A"), entry, node, dst_conn="a", memlet=dace.Memlet(f"A[0:{N}, jb]"))
    state.add_memlet_path(node, exit_, state.add_write("B"), src_conn="b", memlet=dace.Memlet(f"B[0:{N}, jb]"))
    convert_legacy_nested_sdfgs(top)
    return top


def lifted_program(name: str) -> SDFG:
    top = program_with_body_in_map(name, scratch_body())
    lift_transients(top)
    return top


def nested(sdfg: SDFG) -> SDFG:
    return next(n.sdfg for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))


def t_memlets(sdfg: SDFG) -> list[str]:
    return sorted(str(e.data) for state in sdfg.states() for e in state.edges() if "t" in str(e.data))


def run(sdfg: SDFG) -> np.ndarray:
    a = np.asfortranarray(np.random.default_rng(7).random((N, K)))
    b = np.zeros((N, K), order="F")
    sdfg(A=a, B=b)
    return b


def test_privatize_inverts_lift():
    original = program_with_body_in_map("privatize_inverts_lift", scratch_body())
    sut = copy.deepcopy(original)
    sut.name = "privatize_inverts_lift_transformed"
    lift_transients(sut)
    assert tuple(sut.arrays["t"].shape) == (N, K)

    privatize_transient(sut, "t")

    sut.validate()
    assert "t" not in sut.arrays
    inner, inner_original = nested(sut), nested(original)
    assert inner.arrays["t"].transient
    assert tuple(inner.arrays["t"].shape) == tuple(inner_original.arrays["t"].shape)
    assert tuple(inner.arrays["t"].strides) == tuple(inner_original.arrays["t"].strides)
    assert t_memlets(inner) == t_memlets(inner_original)
    assert "t" not in nested_connectors(sut)
    assert np.array_equal(run(sut), run(original))


def nested_connectors(sdfg: SDFG) -> list[str]:
    node = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))
    return list(node.in_connectors) + list(node.out_connectors)


def test_privatize_refusal_is_none_when_legal():
    sut = lifted_program("privatize_refusal_legal")

    assert privatize_refusal(sut, "t") is None


def test_privatize_pass_reports_privatized():
    sut = lifted_program("privatize_pass")

    report = PrivatizeTransients().apply_pass(sut, {})

    assert report is not None
    assert report.privatized == ["t"]
    assert report.refused == {}
    assert nested(sut).arrays["t"].transient


def test_privatize_refuses_cross_iteration_use():
    """Every map iteration reads and writes the same root ``t``: privatizing would split one value per iteration."""
    sut = program_with_body_in_map("privatize_cross_iteration", scratch_body())
    inner = nested(sut)
    inner.arrays["t"].transient = False
    sut.add_transient("t", [N], dace.float64)
    state = sut.start_state
    node = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
    exit_ = state.exit_node(state.entry_node(node))
    node.add_out_connector("t")
    state.add_memlet_path(node, exit_, state.add_write("t"), src_conn="t", memlet=dace.Memlet(f"t[0:{N}]"))

    reason = privatize_refusal(sut, "t")

    assert reason is not None and "crosses iterations" in reason
    with pytest.raises(ValueError, match="crosses iterations"):
        privatize_transient(sut, "t")
    assert "t" in sut.arrays


def test_privatize_refuses_read_before_write():
    """The body reads ``t`` before writing it, so the value comes from the previous call."""
    inner = scratch_body()
    inner.remove_node(inner.start_block)
    carried = inner.add_state_after(inner.start_block, "refill")
    carried.add_mapped_tasklet(
        "refill",
        {"k": f"0:{N}"},
        {"x": dace.Memlet("a[k]")},
        "y = x",
        {"y": dace.Memlet("t[k]")},
        external_edges=True,
    )
    sut = program_with_body_in_map("privatize_read_before_write", inner)
    lift_transients(sut)

    reason = privatize_refusal(sut, "t")

    assert reason is not None and "before writing it" in reason
    assert "t" in sut.arrays


# Reproducer (never remove): a scalar a branch condition reads was not counted as read by control flow.
def test_control_flow_read_sees_a_scalar_in_a_condition():
    sdfg = dace.SDFG("condition_reads_scalar")
    sdfg.add_scalar("t", dace.float64, transient=True)
    check = ConditionalBlock("check")
    sdfg.add_node(check, is_start_block=True)
    branch = ControlFlowRegion("then", sdfg=sdfg)
    check.add_branch(dace.properties.CodeBlock("t > 0"), branch)
    branch.add_state("nothing", is_start_block=True)
    assert control_flow_read(sdfg, "t") is not None


if __name__ == "__main__":
    test_privatize_inverts_lift()
    test_privatize_refusal_is_none_when_legal()
    test_privatize_pass_reports_privatized()
    test_privatize_refuses_cross_iteration_use()
    test_privatize_refuses_read_before_write()
    test_control_flow_read_sees_a_scalar_in_a_condition()
