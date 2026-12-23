# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Products and transpositions of element types without BLAS routines, which use the native implementation instead.
"""

import numpy as np
import pytest

import dace
from dace.libraries.blas import blas_helpers
from dace.libraries.blas.environments import openblas
from dace.libraries.blas.nodes import MatMul
from dace.libraries.linalg.nodes import Transpose

ELEMENT_TYPES = [
    (dace.int64, dace.int64),
    (dace.float64, dace.int32),
    (dace.float32, dace.float64),
    (dace.complex128, dace.float64),
    (dace.float64, dace.complex128),
]
SHAPES = [((5, 6), (6, 4)), ((3, 5, 6), (3, 6, 4)), ((5, 6), (6,)), ((6,), (6, 5)), ((6,), (6,))]


def _values(shape: tuple[int, ...], element_type: dace.typeclass) -> np.ndarray:
    generator = np.random.default_rng(0)
    values = generator.integers(-9, 9, shape)
    if element_type.is_complex():
        values = values + 1j * generator.integers(-9, 9, shape)
    return values.astype(element_type.type)


def _expand_with_openblas(sdfg: dace.SDFG) -> None:
    """Expands matrix products to a specific product first, and all others with OpenBLAS."""
    if not openblas.OpenBLAS.is_installed():
        pytest.skip("OpenBLAS is not installed")
    with dace.config.set_temporary("library", "blas", "default_implementation", value="OpenBLAS"):
        with dace.config.set_temporary("library", "linalg", "default_implementation", value="OpenBLAS"):
            sdfg.expand_library_nodes()


@pytest.mark.parametrize("left_shape,right_shape", SHAPES)
@pytest.mark.parametrize("left_type,right_type", ELEMENT_TYPES)
def test_product(left_shape, right_shape, left_type, right_type):
    left, right = _values(left_shape, left_type), _values(right_shape, right_type)
    expected = np.atleast_1d(left @ right)
    name = f"product_{left_type.to_string()}_{right_type.to_string()}_{len(left_shape)}_{len(right_shape)}"
    sdfg = dace.SDFG(name)
    sdfg.add_array("left", left_shape, left_type)
    sdfg.add_array("right", right_shape, right_type)
    sdfg.add_array("result", expected.shape, dace.dtypes.dtype_to_typeclass(expected.dtype.type))
    state = sdfg.add_state()
    product = MatMul("product")
    state.add_edge(state.add_read("left"), None, product, "_a", sdfg.make_array_memlet("left"))
    state.add_edge(state.add_read("right"), None, product, "_b", sdfg.make_array_memlet("right"))
    state.add_edge(product, "_c", state.add_write("result"), None, sdfg.make_array_memlet("result"))
    _expand_with_openblas(sdfg)

    result = np.zeros_like(expected)
    sdfg(left=left, right=right, result=result)
    assert np.allclose(result, expected)


@pytest.mark.parametrize("element_type", [dace.int64, dace.int8, dace.bool_])
def test_transpose(element_type):
    values = _values((5, 7), element_type)
    sdfg = dace.SDFG(f"transpose_{element_type.to_string()}")
    sdfg.add_array("values", (5, 7), element_type)
    sdfg.add_array("result", (7, 5), element_type)
    state = sdfg.add_state()
    transpose = Transpose("transpose", dtype=element_type)
    state.add_edge(state.add_read("values"), None, transpose, "_inp", sdfg.make_array_memlet("values"))
    state.add_edge(transpose, "_out", state.add_write("result"), None, sdfg.make_array_memlet("result"))
    _expand_with_openblas(sdfg)

    result = np.zeros((7, 5), element_type.type)
    sdfg(values=values, result=result)
    assert np.array_equal(result, values.T)


def test_share_blas_type():
    def share(*element_types: dace.typeclass, allow_half: bool = False) -> bool:
        return blas_helpers.share_blas_type(*map(dace.data.Scalar, element_types), allow_half=allow_half)

    assert share(dace.float32, dace.float32)
    assert share(dace.float64, dace.vector(dace.float64, 4))
    assert not share(dace.float32, dace.float64)
    assert not share(dace.int64, dace.int64)
    assert not share(dace.float16, dace.float16)
    assert share(dace.float16, dace.float16, allow_half=True)


if __name__ == "__main__":
    for left_type, right_type in ELEMENT_TYPES:
        for left_shape, right_shape in SHAPES:
            test_product(left_shape, right_shape, left_type, right_type)
    test_transpose(dace.int64)
    test_transpose(dace.int8)
    test_transpose(dace.bool_)
    test_share_blas_type()
