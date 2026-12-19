# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""A name rebound to a container of another type or shape rebinds, as in Python: ``U = U * sign`` with a float64
``sign`` makes a float32 ``U`` float64 (ls3df_rayleigh_ritz_rotation, ls3df_scf and lulesh at float32 were refused
with "Cannot reassign value to variable"). A name bound before a loop and rebound inside it would leave the next
iteration reading the old binding, so that rebinding stays refused."""

import numpy as np
import pytest

import dace
from dace.frontend.python.common import DaceSyntaxError

N = dace.symbol("N", dtype=dace.int64, positive=True)


@dace.program
def rebind_to_float64(x: dace.float32[N], out: dace.float64[N]):
    u = x * 2.0
    sign = np.where(u < 0.0, -1.0, 1.0)
    u = u * sign
    out[:] = u + 1.0


@dace.program
def rebind_to_another_shape(x: dace.float64[N], out: dace.float64[N]):
    u = x[:2] + 1.0
    u = x * 3.0
    out[:] = u


@dace.program
def rebind_across_a_loop(x: dace.float32[N], out: dace.float64[N]):
    u = x * 2.0
    for it in range(3):
        sign = np.where(u < 0.0, -1.0, 1.0)
        u = u * sign
    out[:] = u


def test_a_rebound_name_takes_the_new_type():
    rng = np.random.default_rng(0)
    x = (rng.random(6) - 0.5).astype(np.float32)
    out = np.zeros(6)
    rebind_to_float64(x=x, out=out, N=6)
    u = x * 2.0
    u = u * np.where(u < 0.0, -1.0, 1.0)
    assert u.dtype == np.float64
    assert np.allclose(out, u + 1.0)


def test_a_rebound_name_takes_the_new_shape():
    x = np.arange(5, dtype=np.float64)
    out = np.zeros(5)
    rebind_to_another_shape(x=x, out=out, N=5)
    assert np.allclose(out, x * 3.0)


def test_a_name_bound_before_a_loop_is_not_rebound_inside_it():
    with pytest.raises(DaceSyntaxError, match="Cannot reassign"):
        rebind_across_a_loop.to_sdfg(simplify=False)


if __name__ == "__main__":
    test_a_rebound_name_takes_the_new_type()
    test_a_rebound_name_takes_the_new_shape()
    test_a_name_bound_before_a_loop_is_not_rebound_inside_it()
