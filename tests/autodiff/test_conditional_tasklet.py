# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
import pytest

import dace
from dace.autodiff import AutoDiffException, add_backward_pass
from dace.autodiff.backward_pass_generator import BackwardPassGenerator
from dace.sdfg import nodes

N = 8


def _make_generator() -> BackwardPassGenerator:
    sdfg = dace.SDFG("dummy")
    sdfg.add_array("A", [1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "t",
        dict(i="0:1"),
        dict(a=dace.Memlet("A[i]")),
        "b = a",
        dict(b=dace.Memlet("B[i]")),
        external_edges=True,
    )
    return BackwardPassGenerator(sdfg=sdfg, given_gradients=["B"], required_gradients=["A"], backward_sdfg=sdfg)


@pytest.mark.autodiff
@pytest.mark.parametrize(
    "code,expected",
    [
        ("y_out = difcoef_in * x_in", False),
        ("diff_out = shift_in + 1.0", False),
        ("# if positive, double\ny_out = 2.0 * x_in", False),
        ("", False),
        ("if cond:\n    y_out = 0.0", True),
        ("y_out = (0.0 if cond else x_in)", True),
        ("if c1:\n    y_out = a_in\nelif c2:\n    y_out = b_in", True),
    ],
)
def test_conditional_tasklet_detection(code, expected):
    gen = _make_generator()
    tasklet = nodes.Tasklet("t", code=code)
    assert gen._conditional_tasklet(tasklet) is expected


@pytest.mark.autodiff
def test_conditional_tasklet_rejects_cpp():
    gen = _make_generator()
    tasklet = nodes.Tasklet("t", code="if (c) y_out = x_in;", language=dace.dtypes.Language.CPP)
    with pytest.raises(AutoDiffException, match="Python tasklets"):
        gen._conditional_tasklet(tasklet)


@pytest.mark.autodiff
def test_conditional_tasklet_rejects_non_tasklet():
    gen = _make_generator()
    with pytest.raises(AutoDiffException):
        gen._conditional_tasklet(nodes.AccessNode("A"))


@pytest.mark.autodiff
def test_tasklet_connector_with_if_substring():
    """Tasklets whose identifiers contain 'if' (e.g. 'difcoef') must not be treated as conditionals."""
    sdfg = dace.SDFG("if_substring")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("difcoef", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    s1 = sdfg.add_state("mul_state")
    s1.add_mapped_tasklet(
        "mul",
        dict(i=f"0:{N}"),
        dict(x_in=dace.Memlet("x[i]"), difcoef_in=dace.Memlet("difcoef[i]")),
        "y_out = difcoef_in * x_in",
        dict(y_out=dace.Memlet("y[i]")),
        external_edges=True,
    )

    s2 = sdfg.add_state_after(s1, "sum_state")
    s2.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{N}"),
        dict(y_in=dace.Memlet("y[i]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda a, b: a + b")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x", "difcoef"], outputs=["loss"], simplify=False)
    sdfg.validate()

    rng = np.random.default_rng(0)
    x = rng.random(N)
    difcoef = rng.random(N)
    y = np.zeros(N)
    loss = np.zeros(1)
    gradient_x = np.zeros(N)
    gradient_difcoef = np.zeros(N)
    gradient_loss = np.ones(1)

    sdfg(
        x=x,
        difcoef=difcoef,
        y=y,
        loss=loss,
        gradient_x=gradient_x,
        gradient_difcoef=gradient_difcoef,
        gradient_loss=gradient_loss,
    )

    assert np.allclose(loss, np.sum(difcoef * x))
    assert np.allclose(gradient_x, difcoef)
    assert np.allclose(gradient_difcoef, x)


@pytest.mark.autodiff
def test_conditional_expression_tasklet_gradient():
    """Real conditional tasklets (ternary if/else) remain detected and differentiated correctly."""
    sdfg = dace.SDFG("cond_expr_tasklet")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("mask", [N], dace.bool)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    s1 = sdfg.add_state("cond_state")
    s1.add_mapped_tasklet(
        "clip",
        dict(i=f"0:{N}"),
        dict(x_in=dace.Memlet("x[i]"), cond=dace.Memlet("mask[i]")),
        "y_out = (0.0 if cond else 3.0 * x_in)",
        dict(y_out=dace.Memlet("y[i]")),
        external_edges=True,
    )

    s2 = sdfg.add_state_after(s1, "sum_state")
    s2.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{N}"),
        dict(y_in=dace.Memlet("y[i]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda a, b: a + b")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=False)
    sdfg.validate()

    rng = np.random.default_rng(1)
    x = rng.random(N)
    mask = np.array([i % 2 == 0 for i in range(N)], dtype=bool)
    y = np.zeros(N)
    loss = np.zeros(1)
    gradient_x = np.zeros(N)
    gradient_loss = np.ones(1)

    sdfg(x=x, mask=mask, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    expected_y = np.where(mask, 0.0, 3.0 * x)
    expected_grad_x = np.where(mask, 0.0, 3.0)
    assert np.allclose(loss, np.sum(expected_y))
    assert np.allclose(gradient_x, expected_grad_x)


if __name__ == "__main__":
    test_tasklet_connector_with_if_substring()
    test_conditional_expression_tasklet_gradient()
