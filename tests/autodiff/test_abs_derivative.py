# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
import pytest
import sympy as sp

import dace
from dace.autodiff import AutoDiffException, add_backward_pass
from dace.autodiff import utils as ad_utils

N = 6


@pytest.mark.autodiff
@pytest.mark.parametrize("dtype", [dace.float16, dace.float32, dace.float64])
def test_connector_symbol_float_is_real(dtype):
    sym = ad_utils.connector_symbol("x", dtype)
    assert sym.declaration.dtype == dtype
    assert sym.is_real is True
    assert sym.is_integer is None
    assert sp.Abs(sym).diff(sym) == sp.sign(sym)


@pytest.mark.autodiff
@pytest.mark.parametrize("dtype", [dace.complex64, dace.complex128])
def test_connector_symbol_complex_is_not_real(dtype):
    sym = ad_utils.connector_symbol("z", dtype)
    assert sym.is_real is None


@pytest.mark.autodiff
@pytest.mark.parametrize("dtype", [None, dace.dtypes.typeclass(None)])
def test_connector_symbol_unknown_dtype(dtype):
    """Every DaCe symbol is real. That it is an integer needs a declaration."""
    sym = ad_utils.connector_symbol("u", dtype)
    assert sym.is_real is True
    assert sym.is_integer is None


@pytest.mark.autodiff
@pytest.mark.parametrize("dtype,np_dtype", [(dace.float64, np.float64), (dace.float32, np.float32)])
def test_abs_derivative_api(dtype, np_dtype):
    """Differentiating abs(a) in an API-built tasklet (void connector) produces sign(a)."""
    sdfg = dace.SDFG(f"abs_derivative_{dtype.to_string()}")
    sdfg.add_array("x", [N], dtype)
    sdfg.add_array("y", [N], dtype)
    sdfg.add_array("loss", [1], dtype)

    s1 = sdfg.add_state("abs_state")
    s1.add_mapped_tasklet(
        "abs_tasklet",
        dict(i=f"0:{N}"),
        dict(a=dace.Memlet("x[i]")),
        "b = abs(a)",
        dict(b=dace.Memlet("y[i]")),
        external_edges=True,
    )

    s2 = sdfg.add_state_after(s1, "sum_state")
    s2.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{N}"),
        dict(y_in=dace.Memlet("y[i]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=False)
    sdfg.validate()

    x = np.array([-3.0, -0.5, 0.0, 0.5, 2.0, -1.25], dtype=np_dtype)
    y = np.zeros(N, dtype=np_dtype)
    loss = np.zeros(1, dtype=np_dtype)
    gradient_x = np.zeros(N, dtype=np_dtype)
    gradient_loss = np.ones(1, dtype=np_dtype)

    sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    assert np.allclose(loss, np.sum(np.abs(x)))
    assert np.allclose(gradient_x, np.sign(x))


@pytest.mark.autodiff
def test_abs_derivative_frontend():
    """Differentiating abs(x) through the Python frontend produces sign(x)."""

    @dace.program
    def abs_sum(x: dace.float64[N], y: dace.float64[N], loss: dace.float64[1]):
        @dace.map(_[0:N])
        def abs_map(i):
            a << x[i]
            b >> y[i]
            b = abs(a)

        @dace.map(_[0:N])
        def sum_map(i):
            v << y[i]
            l >> loss(1, lambda u, w: u + w)[0]
            l = v

    sdfg = abs_sum.to_sdfg(simplify=True)
    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=True)

    x = np.array([-2.5, -0.25, 0.0, 1.0, 4.0, -0.1], dtype=np.float64)
    y = np.zeros(N, dtype=np.float64)
    loss = np.zeros(1, dtype=np.float64)
    gradient_x = np.zeros(N, dtype=np.float64)
    gradient_loss = np.ones(1, dtype=np.float64)

    sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    assert np.allclose(loss, np.sum(np.abs(x)))
    assert np.allclose(gradient_x, np.sign(x))


@pytest.mark.autodiff
def test_max_derivative_heaviside():
    """Differentiating max(a, 0.0) produces heaviside(a)."""
    sdfg = dace.SDFG("max_derivative")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    s1 = sdfg.add_state("relu_state")
    s1.add_mapped_tasklet(
        "relu",
        dict(i=f"0:{N}"),
        dict(a=dace.Memlet("x[i]")),
        "b = max(a, 0.0)",
        dict(b=dace.Memlet("y[i]")),
        external_edges=True,
    )

    s2 = sdfg.add_state_after(s1, "sum_state")
    s2.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{N}"),
        dict(y_in=dace.Memlet("y[i]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=False)
    sdfg.validate()

    x = np.array([-3.0, -0.5, 0.0, 0.5, 2.0, -1.25], dtype=np.float64)
    y = np.zeros(N, dtype=np.float64)
    loss = np.zeros(1, dtype=np.float64)
    gradient_x = np.zeros(N, dtype=np.float64)
    gradient_loss = np.ones(1, dtype=np.float64)

    sdfg(x=x, y=y, loss=loss, gradient_x=gradient_x, gradient_loss=gradient_loss)

    assert np.allclose(loss, np.sum(np.maximum(x, 0.0)))
    assert np.allclose(gradient_x, (x > 0.0).astype(np.float64))


@pytest.mark.autodiff
def test_non_differentiable_mul_raises_autodiff_exception():
    """Expressions whose derivative is a compound expr containing sp.Derivative raise AutoDiffException, not AttributeError."""
    sdfg = dace.SDFG("non_diff_mul")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("loss", [1], dace.float64)

    s1 = sdfg.add_state("floor_state")
    s1.add_mapped_tasklet(
        "floor_tasklet",
        dict(i=f"0:{N}"),
        dict(a=dace.Memlet("x[i]")),
        "b = 2.0 * floor(a)",
        dict(b=dace.Memlet("y[i]")),
        external_edges=True,
    )

    s2 = sdfg.add_state_after(s1, "sum_state")
    s2.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{N}"),
        dict(y_in=dace.Memlet("y[i]")),
        "l_out = y_in",
        dict(l_out=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
    )
    sdfg.validate()

    with pytest.raises(AutoDiffException, match="Unable to symbolically differentiate expression"):
        add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"], simplify=False)


# Reproducer (never remove): a complex connector got a DaCe symbol, which only stands for a real scalar and raised
@pytest.mark.autodiff
def test_product_of_complex_values():
    """The gradient of a complex product is the other factor."""
    sdfg = dace.SDFG("complex_product_derivative")
    for name in ("x", "w", "y"):
        sdfg.add_array(name, [N], dace.complex128)
    sdfg.add_array("loss", [1], dace.complex128)
    state = sdfg.add_state()
    y = state.add_access("y")
    state.add_mapped_tasklet(
        "product",
        dict(i=f"0:{N}"),
        dict(a=dace.Memlet("x[i]"), b=dace.Memlet("w[i]")),
        "c = a * b",
        dict(c=dace.Memlet("y[i]")),
        external_edges=True,
        output_nodes={"y": y},
    )
    state.add_mapped_tasklet(
        "sum",
        dict(i=f"0:{N}"),
        dict(a=dace.Memlet("y[i]")),
        "c = a",
        dict(c=dace.Memlet("loss[0]", wcr="lambda u, v: u + v")),
        external_edges=True,
        input_nodes={"y": y},
    )

    add_backward_pass(sdfg=sdfg, inputs=["x"], outputs=["loss"])

    x = np.arange(N) + 1j
    w = 2.0 - 1j * np.arange(N)
    gradient_x = np.zeros(N, dtype=np.complex128)
    sdfg(
        x=x,
        w=w,
        y=np.zeros(N, dtype=np.complex128),
        loss=np.zeros(1, dtype=np.complex128),
        gradient_x=gradient_x,
        gradient_loss=np.ones(1, dtype=np.complex128),
    )
    assert np.allclose(gradient_x, w)


if __name__ == "__main__":
    test_abs_derivative_api(dace.float64, np.float64)
    test_abs_derivative_frontend()
    test_max_derivative_heaviside()
    test_non_differentiable_mul_raises_autodiff_exception()
    test_product_of_complex_values()
