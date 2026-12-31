# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests autodiff edge-condition propagation across LoopRegions inside conditionals and state -> LoopRegion edges."""

import numpy as np
import pytest

import dace
from dace.autodiff import add_backward_pass
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion

N = 5


def _add_square_loop(parent: ControlFlowRegion, label: str, in_name: str, out_name: str) -> LoopRegion:
    loop = LoopRegion(label, f"i < {N}", "i", "i = 0", "i = i + 1")
    parent.add_node(loop, is_start_block=True)
    body = loop.add_state(f"{label}_body", is_start_block=True)
    xr = body.add_read(in_name)
    yw = body.add_write(out_name)
    t = body.add_tasklet(f"{label}_sq", {"a"}, {"b"}, "b = a * a")
    body.add_edge(xr, None, t, "a", dace.Memlet(f"{in_name}[i]"))
    body.add_edge(t, "b", yw, None, dace.Memlet(f"{out_name}[i]"))
    return loop


def _add_scale_loop(parent: ControlFlowRegion, label: str, in_name: str, out_name: str, factor: float) -> LoopRegion:
    loop = LoopRegion(label, f"i < {N}", "i", "i = 0", "i = i + 1")
    parent.add_node(loop, is_start_block=True)
    body = loop.add_state(f"{label}_body", is_start_block=True)
    xr = body.add_read(in_name)
    yw = body.add_write(out_name)
    t = body.add_tasklet(f"{label}_scale", {"a"}, {"b"}, f"b = {factor} * a")
    body.add_edge(xr, None, t, "a", dace.Memlet(f"{in_name}[i]"))
    body.add_edge(t, "b", yw, None, dace.Memlet(f"{out_name}[i]"))
    return loop


@pytest.mark.autodiff
@pytest.mark.parametrize("simplify", [False, True])
def test_conditional_with_loop(simplify):
    """Reversed conditional whose body contains a LoopRegion gets non-overlapping conditions and simplifies cleanly."""
    sdfg = dace.SDFG(f"conditional_with_loop_{int(simplify)}")
    sdfg.add_symbol("c", dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    init_s = sdfg.add_state("init", is_start_block=True)
    init_s.add_mapped_tasklet(
        "zero_y", dict(i=f"0:{N}"), {}, "out = 0.0", dict(out=dace.Memlet("y[i]")), external_edges=True
    )

    cond = ConditionalBlock("if_c")
    sdfg.add_node(cond)
    sdfg.add_edge(init_s, cond, dace.InterstateEdge())

    then_branch = ControlFlowRegion("then_branch", sdfg=sdfg)
    _add_square_loop(then_branch, "loop_i", "x", "y")
    cond.add_branch(CodeBlock("c > 0"), then_branch)

    sum_s = sdfg.add_state_after(cond, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{N}"),
        dict(y_in=dace.Memlet("y[i]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=simplify)
    sdfg.validate()

    rng = np.random.default_rng(0)
    x = rng.random(N)

    for c_val in (1, -1):
        y = np.zeros(N)
        loss = np.zeros(1)
        gradient_x = np.zeros(N)
        gradient_loss = np.ones(1)
        sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss, c=c_val)

        if c_val > 0:
            assert np.allclose(loss, np.sum(x * x))
            assert np.allclose(gradient_x, 2.0 * x)
        else:
            assert np.allclose(loss, 0.0)
            assert np.allclose(gradient_x, 0.0)


@pytest.mark.autodiff
@pytest.mark.parametrize("simplify", [False, True])
def test_if_else_both_branches_with_loops(simplify):
    """If/else conditional with LoopRegions in both branches differentiates and simplifies cleanly."""
    sdfg = dace.SDFG(f"if_else_loops_{int(simplify)}")
    sdfg.add_symbol("c", dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    cond = ConditionalBlock("if_c")
    sdfg.add_node(cond, is_start_block=True)

    then_branch = ControlFlowRegion("then_branch", sdfg=sdfg)
    _add_square_loop(then_branch, "loop_then", "x", "y")
    cond.add_branch(CodeBlock("c > 0"), then_branch)

    else_branch = ControlFlowRegion("else_branch", sdfg=sdfg)
    _add_scale_loop(else_branch, "loop_else", "x", "y", 3.0)
    cond.add_branch(None, else_branch)

    sum_s = sdfg.add_state_after(cond, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{N}"),
        dict(y_in=dace.Memlet("y[i]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=simplify)
    sdfg.validate()

    rng = np.random.default_rng(1)
    x = rng.random(N)

    for c_val in (1, -1):
        y = np.zeros(N)
        loss = np.zeros(1)
        gradient_x = np.zeros(N)
        gradient_loss = np.ones(1)
        sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss, c=c_val)

        if c_val > 0:
            assert np.allclose(loss, np.sum(x * x))
            assert np.allclose(gradient_x, 2.0 * x)
        else:
            assert np.allclose(loss, np.sum(3.0 * x))
            assert np.allclose(gradient_x, np.full(N, 3.0))


@pytest.mark.autodiff
def test_sequential_conditionals_with_loops():
    """Sequential conditionals with loops collapse merge path conditions cleanly without condition blowup."""
    sdfg = dace.SDFG("seq_cond_loops")
    sdfg.add_symbol("c1", dace.int32)
    sdfg.add_symbol("c2", dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("z", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    init_s = sdfg.add_state("init", is_start_block=True)
    init_s.add_mapped_tasklet(
        "zero_yz",
        dict(i=f"0:{N}"),
        {},
        "oy = 0.0\noz = 0.0",
        dict(oy=dace.Memlet("y[i]"), oz=dace.Memlet("z[i]")),
        external_edges=True,
    )

    cond1 = ConditionalBlock("if_c1")
    sdfg.add_node(cond1)
    sdfg.add_edge(init_s, cond1, dace.InterstateEdge())
    b1 = ControlFlowRegion("b1", sdfg=sdfg)
    _add_square_loop(b1, "loop1", "x", "y")
    cond1.add_branch(CodeBlock("c1 > 0"), b1)

    cond2 = ConditionalBlock("if_c2")
    sdfg.add_node(cond2)
    sdfg.add_edge(cond1, cond2, dace.InterstateEdge())
    b2 = ControlFlowRegion("b2", sdfg=sdfg)
    _add_scale_loop(b2, "loop2", "x", "z", 3.0)
    cond2.add_branch(CodeBlock("c2 > 0"), b2)

    sum_s = sdfg.add_state_after(cond2, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{N}"),
        dict(yi=dace.Memlet("y[i]"), zi=dace.Memlet("z[i]")),
        "l_out = yi + zi",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=True)
    sdfg.validate()

    rng = np.random.default_rng(2)
    x = rng.random(N)

    for c1, c2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        y = np.zeros(N)
        z = np.zeros(N)
        loss = np.zeros(1)
        gradient_x = np.zeros(N)
        gradient_loss = np.ones(1)
        sdfg(x=x, y=y, z=z, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss, c1=c1, c2=c2)

        expected_loss = (np.sum(x * x) if c1 > 0 else 0.0) + (np.sum(3.0 * x) if c2 > 0 else 0.0)
        expected_grad = (2.0 * x if c1 > 0 else np.zeros(N)) + (np.full(N, 3.0) if c2 > 0 else np.zeros(N))
        assert np.allclose(loss, expected_loss)
        assert np.allclose(gradient_x, expected_grad)


@pytest.mark.autodiff
def test_nested_conditionals_with_loop():
    """Nested conditionals containing a LoopRegion propagate path conditions across both levels."""
    sdfg = dace.SDFG("nested_cond_loop")
    sdfg.add_symbol("c1", dace.int32)
    sdfg.add_symbol("c2", dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    init_s = sdfg.add_state("init", is_start_block=True)
    init_s.add_mapped_tasklet(
        "zero_y", dict(i=f"0:{N}"), {}, "out = 0.0", dict(out=dace.Memlet("y[i]")), external_edges=True
    )

    outer_cond = ConditionalBlock("if_c1")
    sdfg.add_node(outer_cond)
    sdfg.add_edge(init_s, outer_cond, dace.InterstateEdge())

    outer_branch = ControlFlowRegion("outer_branch", sdfg=sdfg)
    inner_cond = ConditionalBlock("if_c2")
    outer_branch.add_node(inner_cond, is_start_block=True)
    inner_branch = ControlFlowRegion("inner_branch", sdfg=sdfg)
    _add_square_loop(inner_branch, "loop_i", "x", "y")
    inner_cond.add_branch(CodeBlock("c2 > 0"), inner_branch)
    outer_cond.add_branch(CodeBlock("c1 > 0"), outer_branch)

    sum_s = sdfg.add_state_after(outer_cond, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{N}"),
        dict(y_in=dace.Memlet("y[i]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=True)
    sdfg.validate()

    rng = np.random.default_rng(3)
    x = rng.random(N)

    for c1, c2 in ((1, 1), (1, -1), (-1, 1)):
        y = np.zeros(N)
        loss = np.zeros(1)
        gradient_x = np.zeros(N)
        gradient_loss = np.ones(1)
        sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss, c1=c1, c2=c2)

        if c1 > 0 and c2 > 0:
            assert np.allclose(loss, np.sum(x * x))
            assert np.allclose(gradient_x, 2.0 * x)
        else:
            assert np.allclose(loss, 0.0)
            assert np.allclose(gradient_x, 0.0)


@pytest.mark.autodiff
def test_backward_edge_into_loop_region():
    """Merging two state -> LoopRegion edges resolves backward edges via reversed_loops_map (fixes typo #8)."""
    sdfg = dace.SDFG("state_to_loop_merge")
    sdfg.add_symbol("c", dace.int32)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("tmp", [N], dace.float64, transient=True)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    guard = sdfg.add_state("guard", is_start_block=True)
    guard.add_mapped_tasklet(
        "copy_x",
        dict(i=f"0:{N}"),
        dict(a=dace.Memlet("x[i]")),
        "b = a",
        dict(b=dace.Memlet("tmp[i]")),
        external_edges=True,
    )

    scale_state = sdfg.add_state("scale_tmp")
    scale_state.add_mapped_tasklet(
        "double_x",
        dict(i=f"0:{N}"),
        dict(a=dace.Memlet("x[i]")),
        "b = 2.0 * a",
        dict(b=dace.Memlet("tmp[i]")),
        external_edges=True,
    )

    loop = LoopRegion("loop_i", f"i < {N}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop)
    body = loop.add_state("body", is_start_block=True)
    tr = body.add_read("tmp")
    yw = body.add_write("y")
    sq = body.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    body.add_edge(tr, None, sq, "a", dace.Memlet("tmp[i]"))
    body.add_edge(sq, "b", yw, None, dace.Memlet("y[i]"))

    sdfg.add_edge(guard, scale_state, dace.InterstateEdge(condition="c > 0"))
    sdfg.add_edge(scale_state, loop, dace.InterstateEdge())
    sdfg.add_edge(guard, loop, dace.InterstateEdge(condition="not (c > 0)"))

    sum_s = sdfg.add_state_after(loop, "sum_state")
    sum_s.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{N}"),
        dict(y_in=dace.Memlet("y[i]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=True)
    sdfg.validate()

    rng = np.random.default_rng(4)
    x = rng.random(N)

    for c_val in (1, -1):
        y = np.zeros(N)
        loss = np.zeros(1)
        gradient_x = np.zeros(N)
        gradient_loss = np.ones(1)
        sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss, c=c_val)

        if c_val > 0:
            # y = (2x)^2 = 4x^2 -> dy/dx = 8x
            assert np.allclose(loss, np.sum(4.0 * x * x))
            assert np.allclose(gradient_x, 8.0 * x)
        else:
            # y = x^2 -> dy/dx = 2x
            assert np.allclose(loss, np.sum(x * x))
            assert np.allclose(gradient_x, 2.0 * x)


if __name__ == "__main__":
    test_conditional_with_loop(False)
    test_conditional_with_loop(True)
    test_if_else_both_branches_with_loops(True)
    test_sequential_conditionals_with_loops()
    test_nested_conditionals_with_loop()
    test_backward_edge_into_loop_region()
