#!/usr/bin/env python3
# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
import pytest
import scipy

import dace
from dace.libraries import blas
from dace.libraries.standard.memory import aligned_ndarray
from dace.memlet import Memlet
from dace.transformation.auto.auto_optimize import set_fast_implementations


def run_test(configs, target):

    n = int(1 << 13)

    for i, config in enumerate(configs):
        a, veclen, dtype = config

        x = aligned_ndarray(np.random.uniform(0, 100, n).astype(dtype.type), alignment=256)
        y = aligned_ndarray(np.random.uniform(0, 100, n).astype(dtype.type), alignment=256)
        y_ref = y.copy()

        a = dtype(a)

        ref_result = reference_result(x, y_ref, a)

        sdfg = pure_graph(veclen, dtype, "pure", i)
        program = sdfg.compile()

        with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
            program(x=x, y=y, a=a, n=np.int32(n))
            ref_norm = np.linalg.norm(y - ref_result) / n

        if ref_norm >= 1e-5:
            raise ValueError(f"Failed validation for target {target}.")

    return sdfg


def reference_result(x_in, y_in, alpha):
    return scipy.linalg.blas.saxpy(x_in, y_in, a=alpha)


def pure_graph(veclen, dtype, implementation, test_case):

    n = dace.symbol("n")
    a = dace.symbol("a")

    sdfg_name = f"axpy_test_{implementation}_{test_case}_w{veclen}"

    sdfg = dace.SDFG(sdfg_name)
    test_state = sdfg.add_state("test_state")

    vtype = dace.vector(dtype, veclen)

    sdfg.add_symbol(a.name, dtype)
    sdfg.add_symbol(n)

    sdfg.add_array("x", shape=[n / veclen], dtype=vtype)
    sdfg.add_array("y", shape=[n / veclen], dtype=vtype)

    x_in = test_state.add_read("x")
    y_in = test_state.add_read("y")
    y_out = test_state.add_write("y")

    axpy_node = blas.axpy.Axpy("axpy", a)
    axpy_node.implementation = implementation

    test_state.add_memlet_path(x_in, axpy_node, dst_conn="_x", memlet=Memlet(f"x[0:n/{veclen}]"))
    test_state.add_memlet_path(y_in, axpy_node, dst_conn="_y", memlet=Memlet(f"y[0:n/{veclen}]"))
    test_state.add_memlet_path(axpy_node, y_out, src_conn="_res", memlet=Memlet(f"y[0:n/{veclen}]"))

    sdfg.expand_library_nodes()

    return sdfg


def test_validate_accepts_reparsed_symbol_instances():
    """Same-named ``n`` reaching Axpy.validate at two dtypes (a shape's dace.int32
    instance vs another array's dace.int64 instance) must compare equal by name --
    and a genuine size mismatch must still be rejected."""
    N32 = dace.symbol("N", dace.int32)
    N64 = dace.symbol("N", dace.int64)
    sdfg = dace.SDFG("axpy_validate_symbol_identity")
    sdfg.add_array("x", [N32], dace.float64)
    sdfg.add_array("y", [N64], dace.float64)
    sdfg.add_array("res", [N32], dace.float64)
    state = sdfg.add_state()
    node = blas.axpy.Axpy("axpy")
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_x", Memlet.from_array("x", sdfg.arrays["x"]))
    state.add_edge(state.add_read("y"), None, node, "_y", Memlet.from_array("y", sdfg.arrays["y"]))
    state.add_edge(node, "_res", state.add_write("res"), None, Memlet.from_array("res", sdfg.arrays["res"]))
    node.validate(sdfg, state)  # must not raise

    sdfg.arrays["y"].shape = (dace.symbol("P", dace.int32),)
    y_edge = next(e for e in state.in_edges(node) if e.dst_conn == "_y")
    y_edge.data = Memlet.from_array("y", sdfg.arrays["y"])
    with pytest.raises(ValueError):
        node.validate(sdfg, state)


def test_pure():
    configs = [(0.5, 1, dace.float32), (1.0, 4, dace.float64)]
    run_test(configs, "pure")


def test_a_zero_scale_stays_zero():
    """``a=0`` is a value, not a request for the default symbol ``a``."""
    assert blas.Axpy("axpy", a=0).a == 0


def axpy_sdfg(implementation: str, dtype: dace.typeclass, n: int) -> dace.SDFG:
    sdfg = dace.SDFG(f"axpy_{dtype.to_string()}_{n}_" + str(implementation).lower())
    for name in ("x", "y", "res"):
        sdfg.add_array(name, [n], dtype)
    state = sdfg.add_state()
    node = blas.axpy.Axpy("axpy", a=2, n=n)
    node.implementation = implementation
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_x", Memlet("x"))
    state.add_edge(state.add_read("y"), None, node, "_y", Memlet("y"))
    state.add_edge(node, "_res", state.add_write("res"), None, Memlet("res"))
    return sdfg


def test_an_integer_axpy_through_openblas_is_refused():
    sdfg = axpy_sdfg("OpenBLAS", dace.int32, 8)
    with pytest.raises(NotImplementedError, match="OpenBLAS has no \\?axpy for int"):
        sdfg.expand_library_nodes()


def test_an_integer_axpy_through_pure_computes_its_value():
    sdfg = axpy_sdfg("pure", dace.int32, 8)
    x = np.arange(8, dtype=np.int32)
    y = np.ones(8, dtype=np.int32)
    res = np.zeros(8, dtype=np.int32)
    sdfg(x=x, y=y, res=res)
    assert np.array_equal(res, 2 * x + y)


def test_an_integer_axpy_through_cublas_is_refused():
    sdfg = axpy_sdfg("cuBLAS", dace.int32, 8)
    with pytest.raises(NotImplementedError, match="cuBLAS has no \\?axpy for int"):
        sdfg.expand_library_nodes()


@pytest.mark.parametrize("device", [dace.DeviceType.CPU, dace.DeviceType.GPU])
def test_the_chooser_picks_pure_for_an_integer_axpy(device):
    sdfg = axpy_sdfg(None, dace.int32, 8)
    node = next(n for n in sdfg.start_state.nodes() if isinstance(n, blas.axpy.Axpy))
    set_fast_implementations(sdfg, device)
    assert node.implementation == "pure"


def test_openblas_refuses_a_length_one_axpy():
    sdfg = axpy_sdfg("OpenBLAS", dace.float64, 1)
    with pytest.raises(NotImplementedError, match="one-element operand is a scalar"):
        sdfg.expand_library_nodes()


def test_a_length_one_axpy_computes_its_value_with_the_pure_expansion():
    sdfg = axpy_sdfg("pure", dace.float64, 1)
    x, y, res = np.array([3.0]), np.array([4.0]), np.zeros(1)
    sdfg(x=x, y=y, res=res)
    assert res[0] == 10.0


if __name__ == "__main__":
    test_pure()
    test_a_zero_scale_stays_zero()
    test_an_integer_axpy_through_openblas_is_refused()
    test_an_integer_axpy_through_pure_computes_its_value()
    test_an_integer_axpy_through_cublas_is_refused()
    test_the_chooser_picks_pure_for_an_integer_axpy(dace.DeviceType.CPU)
    test_the_chooser_picks_pure_for_an_integer_axpy(dace.DeviceType.GPU)
    test_openblas_refuses_a_length_one_axpy()
    test_a_length_one_axpy_computes_its_value_with_the_pure_expansion()
