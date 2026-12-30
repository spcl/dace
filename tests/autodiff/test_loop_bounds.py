# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests symbolic loop bound extraction and loop reversal in autodiff."""

import numpy as np
import pytest

import dace
from dace import symbolic
from dace.autodiff import AutoDiffException, add_backward_pass
from dace.autodiff import utils as ad_utils
from dace.autodiff.backward_pass_generator import BackwardPassGenerator
from dace.sdfg.state import LoopRegion

N = 5


@pytest.mark.autodiff
@pytest.mark.parametrize(
    "init_expr,cond_expr,update_expr,expected_start,expected_end",
    [
        ("i = 0", "i < 5", "i = i + 1", "0", "5"),
        ("i = 0", "i <= 4", "i = i + 1", "0", "5"),
        ("i = 0", "(i <= 4)", "i = i + 1", "0", "5"),
        ("i = max(0, s)", "i < 5", "i = i + 1", "Max(0, s)", "5"),
        ("i = max(3, nrdmax - 2)", "i <= min(N - 1, k)", "i = i + 1", "Max(3, nrdmax - 2)", "Min(k, N - 1) + 1"),
        ("i = 5", "i >= 0", "i = i - 1", "5", "-1"),
        ("i = 5", "i > 0", "i = i - 1", "5", "0"),
        # The integer division in a loop header truncates, as in the generated code
        ("i = 0", "i <= floor(N / 2)", "i += 1", "0", "int_floor(N - CMod(N, 2), 2) + 1"),
        ("i = N - 1", "i >= 0", "i -= 1", "N - 1", "-1"),
    ],
)
def test_extract_loop_region_info(init_expr, cond_expr, update_expr, expected_start, expected_end):
    sdfg = dace.SDFG("loop_bounds")
    for name in ("N", "s", "k", "nrdmax"):
        sdfg.add_symbol(name, dace.int32)
    loop = LoopRegion("loop", cond_expr, "i", init_expr, update_expr)
    sdfg.add_node(loop, is_start_block=True)
    start, end = ad_utils.extract_loop_region_info(loop)
    assert symbolic.pystr_to_symbolic(start) == symbolic.pystr_to_symbolic(expected_start)
    assert symbolic.pystr_to_symbolic(end) == symbolic.pystr_to_symbolic(expected_end)


@pytest.mark.autodiff
def test_get_stride_sign():
    assert ad_utils.get_stride_sign(LoopRegion("l", "i < 5", "i", "i = 0", "i = i + 1")) == 1
    assert ad_utils.get_stride_sign(LoopRegion("l", "i < 5", "i", "i = 0", "i += 2")) == 1
    assert ad_utils.get_stride_sign(LoopRegion("l", "i >= 0", "i", "i = 5", "i = i - 1")) == -1
    assert ad_utils.get_stride_sign(LoopRegion("l", "i >= 0", "i", "i = 5", "i -= 1")) == -1
    assert ad_utils.get_stride_sign(LoopRegion("l", "i >= 0", "i", "i = 5", "i = i + (-1)")) == -1

    while_loop = LoopRegion("w", "i < 5", "i", "i = 0", None)
    with pytest.raises(AutoDiffException):
        ad_utils.get_stride_sign(while_loop)


def _build_loop_square_sum_sdfg(name: str, init_expr: str, cond_expr: str, update_expr: str, symbols=None) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for sym_name, sym_dtype in (symbols or {}).items():
        sdfg.add_symbol(sym_name, sym_dtype)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    loop = LoopRegion("loop", cond_expr, "i", init_expr, update_expr)
    sdfg.add_node(loop, is_start_block=True)

    body = loop.add_state("body", is_start_block=True)
    x_read = body.add_read("x")
    y_write = body.add_write("y")
    t = body.add_tasklet("sq", {"a"}, {"b"}, "b = a * a")
    body.add_edge(x_read, None, t, "a", dace.Memlet("x[i]"))
    body.add_edge(t, "b", y_write, None, dace.Memlet("y[i]"))

    sum_state = sdfg.add_state_after(loop, "sum_state")
    sum_state.add_mapped_tasklet(
        "sum",
        dict(j=f"0:{N}"),
        dict(y_in=dace.Memlet("y[j]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


@pytest.mark.autodiff
def test_loop_inclusive_upper_bound():
    """Loop with inclusive upper bound (i <= N - 1) differentiates correctly."""
    sdfg = _build_loop_square_sum_sdfg("loop_le", "i = 0", f"i <= {N - 1}", "i = i + 1")
    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=False)
    sdfg.validate()

    rng = np.random.default_rng(0)
    x = rng.random(N)
    y = np.zeros(N)
    loss = np.zeros(1)
    gradient_x = np.zeros(N)
    gradient_loss = np.ones(1)

    sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    assert np.allclose(loss, np.sum(x * x))
    assert np.allclose(gradient_x, 2.0 * x)


@pytest.mark.autodiff
def test_loop_inclusive_decreasing():
    """Decreasing loop with inclusive lower bound (i >= 0) differentiates correctly."""
    sdfg = _build_loop_square_sum_sdfg("loop_ge", f"i = {N - 1}", "i >= 0", "i = i - 1")
    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=False)
    sdfg.validate()

    rng = np.random.default_rng(1)
    x = rng.random(N)
    y = np.zeros(N)
    loss = np.zeros(1)
    gradient_x = np.zeros(N)
    gradient_loss = np.ones(1)

    sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    assert np.allclose(loss, np.sum(x * x))
    assert np.allclose(gradient_x, 2.0 * x)


@pytest.mark.autodiff
@pytest.mark.parametrize("s_val", [2, -3])
def test_loop_start_function(s_val):
    """Loop whose initialization uses a function call (i = max(0, s)) differentiates correctly."""
    sdfg = _build_loop_square_sum_sdfg(
        f"loop_start_fn_{max(0, s_val)}",
        "i = max(0, s)",
        f"i <= {N - 1}",
        "i = i + 1",
        symbols={"s": dace.int32},
    )
    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=False)
    sdfg.validate()

    rng = np.random.default_rng(2)
    x = rng.random(N)
    y = np.zeros(N)
    loss = np.zeros(1)
    gradient_x = np.zeros(N)
    gradient_loss = np.ones(1)

    sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss, s=s_val)

    start = max(0, s_val)
    expected_grad = np.zeros(N)
    expected_grad[start:] = 2.0 * x[start:]
    assert np.allclose(loss, np.sum(x[start:] * x[start:]))
    assert np.allclose(gradient_x, expected_grad)


@pytest.mark.autodiff
def test_fill_interstate_edge_conditions_loop_start_state():
    """Connecting a reversed loop start state uses ad_utils.extract_loop_region_info (not missing method)."""
    sdfg = _build_loop_square_sum_sdfg("loop_missing_method", "i = 0", f"i <= {N - 1}", "i = i + 1")
    loop = next(n for n in sdfg.nodes() if isinstance(n, LoopRegion))
    loop_start_state = loop.start_block

    gen = BackwardPassGenerator(sdfg=sdfg, given_gradients=["loss"], required_gradients=["x"], backward_sdfg=sdfg)
    rev_loop = gen._match_loop_region(loop)
    sdfg.add_node(rev_loop)
    rev_start = rev_loop.add_state("body_reversed", is_start_block=True)
    leftover = rev_loop.add_state("body_loop_reversed")

    gen.reversed_loops_map[loop] = rev_loop
    gen.reversed_states_map[loop_start_state] = rev_start
    gen.reversed_loop_states_map[loop_start_state] = leftover

    gen._fill_interstate_edge_conditions()

    assert rev_loop.start_block not in (rev_start, leftover)
    out_conditions = {e.data.condition.as_string for e in rev_loop.out_edges(rev_loop.start_block)}
    assert out_conditions == {"(i == 4)", "(not (i == 4))"}


if __name__ == "__main__":
    test_loop_inclusive_upper_bound()
    test_loop_inclusive_decreasing()
    test_loop_start_function(2)
    test_fill_interstate_edge_conditions_loop_start_state()
