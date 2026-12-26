# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
import warnings

import numpy as np
import pytest

import dace
from dace.libraries import blas
from dace.libraries.blas.nodes.dot import Dot, ExpandDotPure
from dace.memlet import Memlet
from dace.transformation.auto.auto_optimize import set_fast_implementations

###############################################################################


def make_sdfg(implementation, dtype, storage=dace.StorageType.Default):

    n = dace.symbol("n")

    suffix = "_device" if storage != dace.StorageType.Default else ""
    transient = storage != dace.StorageType.Default

    sdfg = dace.SDFG(f"dot_product_{implementation}_{dtype}")
    state = sdfg.add_state("dataflow")

    sdfg.add_array("x" + suffix, [n], dtype, storage=storage, transient=transient)
    sdfg.add_array("y" + suffix, [n], dtype, storage=storage, transient=transient)
    sdfg.add_array("result" + suffix, [1], dtype, storage=storage, transient=transient)

    x = state.add_read("x" + suffix)
    y = state.add_read("y" + suffix)
    result = state.add_write("result" + suffix)

    dot_node = blas.nodes.dot.Dot("dot")
    dot_node.implementation = implementation

    state.add_memlet_path(x, dot_node, dst_conn="_x", memlet=Memlet.simple(x, "0:n", num_accesses=n))
    state.add_memlet_path(y, dot_node, dst_conn="_y", memlet=Memlet.simple(y, "0:n", num_accesses=n))
    state.add_memlet_path(dot_node, result, src_conn="_result", memlet=Memlet.simple(result, "0", num_accesses=1))

    if storage != dace.StorageType.Default:
        sdfg.add_array("x", [n], dtype)
        sdfg.add_array("y", [n], dtype)
        sdfg.add_array("result", [1], dtype)

        init_state = sdfg.add_state("copy_to_device")
        sdfg.add_edge(init_state, state, dace.InterstateEdge())

        x_host = init_state.add_read("x")
        y_host = init_state.add_read("y")
        x_device = init_state.add_write("x" + suffix)
        y_device = init_state.add_write("y" + suffix)
        init_state.add_memlet_path(x_host, x_device, memlet=Memlet.simple(x_host, "0:n", num_accesses=n))
        init_state.add_memlet_path(y_host, y_device, memlet=Memlet.simple(y_host, "0:n", num_accesses=n))

        finalize_state = sdfg.add_state("copy_to_host")
        sdfg.add_edge(state, finalize_state, dace.InterstateEdge())

        result_device = finalize_state.add_write("result" + suffix)
        result_host = finalize_state.add_read("result")
        finalize_state.add_memlet_path(
            result_device, result_host, memlet=Memlet.simple(result_device, "0", num_accesses=1)
        )

    return sdfg


###############################################################################


@pytest.mark.parametrize(
    "implementation, dtype",
    [
        pytest.param("pure", dace.float32),
        pytest.param("pure", dace.float64),
        pytest.param("MKL", dace.float32, marks=pytest.mark.mkl),
        pytest.param("MKL", dace.float64, marks=pytest.mark.mkl),
        pytest.param("cuBLAS", dace.float32, marks=pytest.mark.gpu),
        pytest.param("cuBLAS", dace.float64, marks=pytest.mark.gpu),
        pytest.param("hipBLAS", dace.float32, marks=[pytest.mark.gpu, pytest.mark.hip]),
        pytest.param("hipBLAS", dace.float64, marks=[pytest.mark.gpu, pytest.mark.hip]),
    ],
)
def test_dot(implementation, dtype):
    storage = dace.StorageType.GPU_Global if implementation in ("cuBLAS", "hipBLAS") else dace.StorageType.Default
    sdfg = make_sdfg(implementation, dtype, storage=storage)
    np_dtype = getattr(np, dtype.to_string())

    dot = sdfg.compile()

    size = 32

    x = np.ndarray(size, dtype=np_dtype)
    y = np.ndarray(size, dtype=np_dtype)
    result = np.ndarray(1, dtype=np_dtype)

    x[:] = 2.5
    y[:] = 2
    result[0] = 0

    dot(x=x, y=y, result=result, n=size)

    ref = np.dot(x, y)

    diff = abs(result[0] - ref)
    assert diff < 1e-6 * ref


def test_dot_into_one_element_of_an_array():
    """The expansion happens at code generation, after the out connector was typed as a scalar for its
    one-element memlet; the result must still land in that element."""
    sdfg = dace.SDFG("dot_into_element")
    sdfg.add_array("x", [5], dace.float64)
    sdfg.add_array("y", [5], dace.float64)
    sdfg.add_array("res", [7], dace.float64)
    state = sdfg.add_state()
    dot = blas.nodes.dot.Dot("dot")
    dot.implementation = "pure"
    state.add_node(dot)
    state.add_edge(state.add_read("x"), None, dot, "_x", Memlet("x[0:5]"))
    state.add_edge(state.add_read("y"), None, dot, "_y", Memlet("y[0:5]"))
    state.add_edge(dot, "_result", state.add_write("res"), None, Memlet("res[3]"))

    x = np.ones(5)
    y = np.arange(5.0)
    res = np.zeros(7)
    sdfg(x=x, y=y, res=res)
    assert np.array_equal(res, [0, 0, 0, 10, 0, 0, 0])


###############################################################################


def test_openblas_dot_with_a_wider_accumulator_raises():
    """``cblas_?dot`` accumulates in the operand type, so a wider accumulator is refused rather than expanded pure."""
    sdfg = make_sdfg("OpenBLAS", dace.float32)
    dot_node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, blas.nodes.dot.Dot))
    dot_node.accumulator_type = dace.float64
    with pytest.raises(NotImplementedError, match="no mixed-precision dot"):
        sdfg.expand_library_nodes()


def test_pure_dot_with_a_wider_accumulator_computes_its_value():
    sdfg = make_sdfg("pure", dace.float32)
    dot_node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, blas.nodes.dot.Dot))
    dot_node.accumulator_type = dace.float64
    sdfg.expand_library_nodes()
    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert "cblas_sdot" not in code
    x = np.arange(8, dtype=np.float32)
    y = np.ones(8, dtype=np.float32)
    result = np.zeros(1, dtype=np.float32)
    sdfg(x=x, y=y, result=result, n=8)
    assert result[0] == 28


def test_the_chooser_skips_openblas_dot_for_a_wider_accumulator():
    sdfg = make_sdfg(None, dace.float32)
    dot_node = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, blas.nodes.dot.Dot))
    dot_node.accumulator_type = dace.float64
    set_fast_implementations(sdfg, dace.DeviceType.CPU, find_fast_library_fn=lambda device: ["OpenBLAS"])
    assert dot_node.implementation == "pure"


@pytest.mark.parametrize("implementation", ["OpenBLAS", "pure"])
def test_a_length_one_dot_computes_its_value(implementation):
    """A one-element operand is a scalar to the codegen but a buffer to ``cblas_?dot``."""
    sdfg = make_sdfg(implementation, dace.float64)
    x = np.array([3.0])
    y = np.array([4.0])
    result = np.zeros(1)
    sdfg(x=x, y=y, result=result, n=1)
    assert result[0] == 12.0


def _provenance_dot_sdfg():
    M = dace.symbol("M", dace.int64)
    sdfg = dace.SDFG("dot_symbol_provenance_parent")
    sdfg.add_symbol("M", dace.int64, predicates=frozenset({dace.symbolic.Predicate.NONNEGATIVE}))
    sdfg.add_array("x", ["M"], dace.float64)
    sdfg.add_array("y", ["M"], dace.float64)
    sdfg.add_array("result", [1], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    node = Dot("dot")
    node.implementation = "pure"
    state.add_node(node)
    state.add_edge(state.add_read("x"), None, node, "_x", Memlet("x[0:M]"))
    state.add_edge(state.add_read("y"), None, node, "_y", Memlet("y[0:M]"))
    state.add_edge(node, "_result", state.add_write("result"), None, Memlet("result[0]"))
    return sdfg, state, node


def test_dot_pure_keeps_symbol_provenance():
    sdfg, state, node = _provenance_dot_sdfg()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nested = ExpandDotPure.expansion(node, state, sdfg)
    assert nested.symbols["M"] == dace.int64
    assert dace.symbolic.Predicate.NONNEGATIVE in nested.symbol_repo.params.predicates.get("M", frozenset())
    assert tuple(nested.arrays["_x"].shape) == (dace.symbol("M", dace.int64),)
    assert "M" in sdfg.symbols and sdfg.symbols["M"] == dace.int64
    nested.validate()


def test_dot_pure_scoped_length_uses_scope_dtype():
    sdfg = dace.SDFG("dot_scope_provenance_parent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("x", ["N"], dace.float64)
    sdfg.add_array("y", ["N"], dace.float64)
    sdfg.add_array("r", ["N"], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    me, mx = state.add_map("m", {"i": "0:N"})
    node = Dot("dot")
    node.implementation = "pure"
    state.add_node(node)
    state.add_memlet_path(state.add_read("x"), me, node, dst_conn="_x", memlet=Memlet("x[0:i]"))
    state.add_memlet_path(state.add_read("y"), me, node, dst_conn="_y", memlet=Memlet("y[0:i]"))
    state.add_memlet_path(node, mx, state.add_write("r"), src_conn="_result", memlet=Memlet("r[i]"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nested = ExpandDotPure.expansion(node, state, sdfg)
    assert nested.symbols["i"] == dace.int64
    assert not nested.symbol_repo.params.predicates.get("i", frozenset())
    assert "i" not in sdfg.symbols
    nested.validate()


if __name__ == "__main__":
    test_dot("pure", dace.float32)
    test_dot("pure", dace.float64)
    test_dot("MKL", dace.float32)
    test_dot("MKL", dace.float64)
    test_dot("cuBLAS", dace.float32)
    test_dot("cuBLAS", dace.float64)
    test_dot_into_one_element_of_an_array()
    test_openblas_dot_with_a_wider_accumulator_raises()
    test_pure_dot_with_a_wider_accumulator_computes_its_value()
    test_the_chooser_skips_openblas_dot_for_a_wider_accumulator()
    test_a_length_one_dot_computes_its_value("OpenBLAS")
    test_a_length_one_dot_computes_its_value("pure")
    test_dot_pure_keeps_symbol_provenance()
    test_dot_pure_scoped_length_uses_scope_dtype()
