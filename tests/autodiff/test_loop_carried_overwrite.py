# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests detection and storing of loop-carried overwrites across nested loops in autodiff."""

import numpy as np
import pytest

import dace
from dace.autodiff import add_backward_pass
from dace.autodiff import utils as ad_utils
from dace.sdfg.state import LoopRegion

M = 3
N = 5


@pytest.mark.autodiff
def test_state_within_loop_returns_outermost():
    sdfg = dace.SDFG("nested_loops_helper")
    top_state = sdfg.add_state("top", is_start_block=True)
    outer = LoopRegion("outer", "i < 3", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer)
    sdfg.add_edge(top_state, outer, dace.InterstateEdge())
    outer_state = outer.add_state("outer_state", is_start_block=True)
    inner = LoopRegion("inner", "j < 4", "j", "j = 0", "j = j + 1")
    outer.add_node(inner)
    outer.add_edge(outer_state, inner, dace.InterstateEdge())
    inner_state = inner.add_state("inner_state", is_start_block=True)

    assert ad_utils.state_within_loop(top_state) == (False, None)
    assert ad_utils.state_within_loop(outer_state) == (True, outer)
    assert ad_utils.state_within_loop(inner_state) == (True, outer)


@pytest.mark.autodiff
@pytest.mark.parametrize("add_read_loop_first", [False, True])
def test_sibling_inner_loop_overwrite(add_read_loop_first):
    """Buffer filled in one inner loop and read in a sibling inner loop is stored across outer iterations."""
    sdfg = dace.SDFG(f"loop_carried_overwrite_{int(add_read_loop_first)}")
    sdfg.add_array("x", [M, N], dace.float64)
    sdfg.add_array("tmp", [N], dace.float64, transient=True)
    sdfg.add_array("y", [M, N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    outer = LoopRegion("outer_i", f"i < {M}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)

    loop_j = LoopRegion("inner_j", f"j < {N}", "j", "j = 0", "j = j + 1")
    loop_k = LoopRegion("inner_k", f"k < {N}", "k", "k = 0", "k = k + 1")

    if add_read_loop_first:
        # Insert read loop before write loop so all_nodes_recursive() visits the read node first.
        outer.add_node(loop_k)
        outer.add_node(loop_j, is_start_block=True)
    else:
        outer.add_node(loop_j, is_start_block=True)
        outer.add_node(loop_k)
    outer.add_edge(loop_j, loop_k, dace.InterstateEdge())

    body_j = loop_j.add_state("fill_tmp", is_start_block=True)
    x_r = body_j.add_read("x")
    tmp_w = body_j.add_write("tmp")
    copy_t = body_j.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    body_j.add_edge(x_r, None, copy_t, "a", dace.Memlet("x[i, j]"))
    body_j.add_edge(copy_t, "b", tmp_w, None, dace.Memlet("tmp[j]"))

    body_k = loop_k.add_state("use_tmp", is_start_block=True)
    tmp_r = body_k.add_read("tmp")
    y_w = body_k.add_write("y")
    sq_t = body_k.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    body_k.add_edge(tmp_r, None, sq_t, "a", dace.Memlet("tmp[k]"))
    body_k.add_edge(sq_t, "b", y_w, None, dace.Memlet("y[i, k]"))

    sum_state = sdfg.add_state_after(outer, "sum_state")
    sum_state.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{M}", k=f"0:{N}"),
        dict(y_in=dace.Memlet("y[i, k]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=False)
    sdfg.validate()

    rng = np.random.default_rng(42)
    x = rng.random((M, N))
    y = np.zeros((M, N))
    loss = np.zeros(1)
    gradient_x = np.zeros((M, N))
    gradient_loss = np.ones(1)

    sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    assert np.allclose(loss, np.sum(x * x))
    assert np.allclose(gradient_x, 2.0 * x)


@pytest.mark.autodiff
def test_outer_state_write_inner_loop_read_overwrite():
    """Buffer filled in an outer-loop state and consumed in an inner loop is stored across outer iterations."""
    sdfg = dace.SDFG("outer_state_inner_loop_overwrite")
    sdfg.add_array("x", [M, N], dace.float64)
    sdfg.add_array("tmp", [N], dace.float64, transient=True)
    sdfg.add_array("y", [M, N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    outer = LoopRegion("outer_i", f"i < {M}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(outer, is_start_block=True)

    fill_state = outer.add_state("fill_tmp", is_start_block=True)
    fill_state.add_mapped_tasklet(
        "fill",
        dict(j=f"0:{N}"),
        dict(a=dace.Memlet("x[i, j]")),
        "b = a",
        dict(b=dace.Memlet("tmp[j]")),
        external_edges=True,
    )

    loop_k = LoopRegion("inner_k", f"k < {N}", "k", "k = 0", "k = k + 1")
    outer.add_node(loop_k)
    outer.add_edge(fill_state, loop_k, dace.InterstateEdge())

    body_k = loop_k.add_state("use_tmp", is_start_block=True)
    tmp_r = body_k.add_read("tmp")
    y_w = body_k.add_write("y")
    sq_t = body_k.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    body_k.add_edge(tmp_r, None, sq_t, "a", dace.Memlet("tmp[k]"))
    body_k.add_edge(sq_t, "b", y_w, None, dace.Memlet("y[i, k]"))

    sum_state = sdfg.add_state_after(outer, "sum_state")
    sum_state.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{M}", k=f"0:{N}"),
        dict(y_in=dace.Memlet("y[i, k]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=False)
    sdfg.validate()

    rng = np.random.default_rng(7)
    x = rng.random((M, N))
    y = np.zeros((M, N))
    loss = np.zeros(1)
    gradient_x = np.zeros((M, N))
    gradient_loss = np.ones(1)

    sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    assert np.allclose(loss, np.sum(x * x))
    assert np.allclose(gradient_x, 2.0 * x)


if __name__ == "__main__":
    test_state_within_loop_returns_outermost()
    test_sibling_inner_loop_overwrite(False)
    test_sibling_inner_loop_overwrite(True)
    test_outer_state_write_inner_loop_read_overwrite()
