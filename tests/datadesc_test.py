# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
import numpy as np
import pytest

import dace


def test_strides():
    desc = dace.float64[1, 2, 3]
    assert desc.strides == (6, 3, 1)
    assert desc.total_size == 6
    perm_strides, perm_size = desc.strides_from_layout(0, 1, 2)
    assert perm_size == desc.total_size
    assert perm_strides == (1, 1, 2)
    desc.set_strides_from_layout(0, 2, 1)
    assert desc.strides == (1, 3, 1)
    assert desc.total_size == 6


def test_strides_alignment():
    desc = dace.float64[2, 3, 4]
    assert desc.strides == (12, 4, 1)
    assert desc.total_size == 24
    perm_strides, perm_size = desc.strides_from_layout(0, 1, 2)
    assert perm_size == desc.total_size
    assert perm_strides == (1, 2, 6)
    perm_strides, perm_size = desc.strides_from_layout(1, 0, 2, alignment=4)
    assert perm_size == 64
    assert perm_strides == (4, 1, 16)
    perm_strides, perm_size = desc.strides_from_layout(1, 0, 2, alignment=4, only_first_aligned=True)
    assert perm_size == 32
    assert perm_strides == (4, 1, 8)


def test_numpy_integral_properties():
    desc = dace.data.Array(dace.float64, (np.int32(10),), strides=(np.int64(2),), offset=(np.int16(1),))
    assert desc.shape == (10,)
    assert desc.strides == (2,)
    assert desc.offset == (1,)


@dace.program
def numpy_integral_shape_program(A: dace.float64[np.int32(10)]):
    A += 1


def test_numpy_integral_shape_program():
    A = np.ones((10,))
    numpy_integral_shape_program(A)
    np.testing.assert_equal(A, 2)


def test_strides_alignment_symbolic_uses_int_ceil():
    """Aligned padding of a SYMBOLIC dimension must use int_ceil, never `//`.

    `(N + a - 1) // a` builds sympy `floor(...)`; sym2cpp prints the argument WITHOUT the floor, so
    each term truncates on its own and the padded size collapses (N=1, a=8 emits 0 instead of 8).
    """
    from dace.codegen.targets.cpp import sym2cpp

    N = dace.symbol("N")
    desc = dace.data.Array(dace.float32, [N])
    _, total_size = desc.strides_from_layout(0, alignment=8)
    assert "floor" not in str(total_size).replace("int_ceil", ""), total_size
    assert "int_ceil" in sym2cpp(total_size), sym2cpp(total_size)
    # alignment=1 is no padding: int_ceil(N, 1) must fold back to N, or every unaligned
    # symbolic descriptor carries an int_ceil.
    assert dace.data.Array(dace.float32, [N, N]).strides_from_layout(0, 1)[1] == N * N


def test_num_elements():
    assert dace.float64[2, 3].num_elements() == 6
    assert dace.data.Scalar(dace.float64).num_elements() == 1
    assert dace.data.Stream(dace.int32, 4, shape=(5,)).num_elements() == 5

    # Padding makes the allocation larger than the number of elements
    padded = dace.data.Array(dace.float64, [4, 10], strides=[12, 1], start_offset=3, total_size=63)
    assert padded.total_size == 63
    assert padded.num_elements() == 40

    N = dace.symbol("N")
    assert dace.data.Array(dace.float64, [N, 3]).num_elements() == 3 * N


def test_total_size_in_bytes():
    padded = dace.data.Array(dace.float64, [4, 10], strides=[12, 1], start_offset=3, total_size=63)
    assert padded.total_size_in_bytes == 63 * 8
    assert dace.data.Scalar(dace.int32).total_size_in_bytes == 4

    N = dace.symbol("N")
    assert dace.data.Array(dace.float32, [N, 3]).total_size_in_bytes == 12 * N


def test_flat_view():
    """Merged dimensions are indexed with one index, and the others keep their strides."""
    M, N, K = (dace.symbol(name) for name in "MNK")
    desc = dace.data.Array(dace.float64, [M, N, K])
    assert desc.flat_dimensions([{0, 1}]) == [{0: N, 1: 1}, {2: 1}]
    view = desc.create_flat_view([{0, 1}])
    assert isinstance(view, dace.data.ArrayView)
    assert view.shape == (M * N, K) and view.strides == (K, 1) and view.total_size == M * N * K
    assert desc.create_flat_view([{0, 1, 2}]).shape == (M * N * K,)

    # A Fortran-ordered array with padding after the first two dimensions
    desc = dace.data.Array(dace.float64, [4, 5, 6], strides=[1, 4, 23], total_size=138)
    assert desc.flat_dimensions([{0, 1}]) == [{0: 1, 1: 4}, {2: 1}]
    view = desc.create_flat_view([{0, 1}])
    assert view.shape == (20, 6) and view.strides == (1, 23) and view.total_size == 138

    container = dace.data.ContainerArray(dace.data.Array(dace.float64, [K]), [M, N])
    view = container.create_flat_view([{0, 1}])
    assert isinstance(view, dace.data.ContainerView) and view.shape == (M * N,)


def test_flat_view_refused():
    # Strides that are not multiples of each other
    desc = dace.data.Array(dace.float64, [4, 5, 6], strides=[1, 4, 23], total_size=138)
    with pytest.raises(ValueError, match="multiples"):
        desc.create_flat_view([{1, 2}])
    desc = dace.data.Array(dace.float64, [4, 5], offset=[1, 0], total_size=25)
    with pytest.raises(ValueError, match="offset"):
        desc.create_flat_view([{0, 1}])


if __name__ == "__main__":
    test_flat_view()
    test_flat_view_refused()
    test_strides()
    test_strides_alignment()
    test_numpy_integral_properties()
    test_numpy_integral_shape_program()
    test_strides_alignment_symbolic_uses_int_ceil()
    test_num_elements()
    test_total_size_in_bytes()
