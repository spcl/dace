# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""BatchedMatMul and Gemm of boxes inside larger arrays, against NumPy: the library calls walk the arrays' strides, not
the extents of the boxes. Also one matrix for a whole batch, which has stride 0."""

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes.batched_matmul import BatchedMatMul
from dace.libraries.blas.nodes.gemm import Gemm

B, H, M, K, N = 2, 3, 20, 18, 19
MATRIX = (slice(None), slice(None))
OUTER = (slice(1, 1 + B), *MATRIX)
ROWS = (slice(None), slice(1, 1 + M), slice(None))
HALO = (slice(None), slice(1, 1 + H), slice(1, 1 + M), slice(None))

#: Shapes of a, b and c, the box of each that the product takes, and whether a and b are transposed.
CASES = {
    "outer": ((B + 2, M, K), OUTER, (B + 2, K, N), OUTER, (B + 2, M, N), OUTER, False, False),
    "rows": ((B, M + 2, K), ROWS, (K, N), MATRIX, (B, M, N), ..., False, False),
    "halo": ((B, H + 2, M + 2, K), HALO, (K, N), MATRIX, (B, H, M, N), ..., False, False),
    "halo_right": ((M, K), MATRIX, (B, H + 2, K + 2, N), (*HALO[:2], slice(1, 1 + K), slice(None)), (B, H, M, N), ...,
                   False, False),
    "unit_batch": ((B, H, M, K), ..., (1, 1, K, N), ..., (B, H, M, N), ..., False, False),
    "unit_batch_left": ((1, M, K), ..., (B, K, N), ..., (B, M, N), ..., False, False),
    "transposed_a": ((B, K, M), ..., (K, N), MATRIX, (B, M, N), ..., True, False),
    "transposed_rows": ((B, K + 2, M), (slice(None), slice(1, 1 + K), slice(None)), (B, N + 1, K),
                        (slice(None), slice(1, 1 + N), slice(None)), (B, M, N), ..., True, True),
    "transposed_halo": ((B, H + 2, K + 2, M), (*HALO[:2], slice(1, 1 + K), slice(None)), (K, N), MATRIX, (B, H, M, N),
                        ..., True, False),
    "output_outer": ((B, M, K), ..., (K, N), MATRIX, (B + 2, M, N), OUTER, False, False),
    "output_rows": ((B, M, K), ..., (K, N), MATRIX, (B, M + 2, N), ROWS, False, False),
    "output_columns": ((B, M, K), ..., (K, N), MATRIX, (B, M, N + 2), (*MATRIX, slice(1, 1 + N)), False, False),
}  # fmt: skip
OUTPUT_HALO = ((B, H, M, K), ..., (K, N), MATRIX, (B, H + 2, M + 2, N), HALO, False, False)
MATRIX_CASES = {
    "matrix_box": ((M + 2, K + 3), (slice(1, 1 + M), slice(2, 2 + K)), (K + 1, N + 2), (slice(1, 1 + K), slice(1, 1 + N)),
                   (M + 1, N + 3), (slice(1, 1 + M), slice(2, 2 + N)), False, False),
    "matrix_box_transposed": ((K + 2, M + 3), (slice(1, 1 + K), slice(2, 2 + M)), (N + 1, K + 2),
                              (slice(1, 1 + N), slice(1, 1 + K)), (M + 1, N + 3), (slice(1, 1 + M), slice(2, 2 + N)),
                              True, True),
}  # fmt: skip


def product_sdfg(name: str, case: tuple, node_type: type, implementation: str, storage=dace.StorageType.Default):
    """``c[box] = a[box] @ b[box]`` in one library node."""
    *operands, trans_a, trans_b = case
    sdfg = dace.SDFG(f"product_{name}_{implementation}_{storage.name}")
    state = sdfg.add_state()
    node = node_type("product")
    node.transA, node.transB = trans_a, trans_b
    node.implementation = implementation
    for array, shape, box in zip("abc", operands[::2], operands[1::2]):
        sdfg.add_array(array, shape, dace.float64, storage=storage)
        whole = (slice(None),) * len(shape) if box is ... else box
        subset = dace.subsets.Range([(b, e - 1, s) for b, e, s in (d.indices(n) for d, n in zip(whole, shape))])
        if array == "c":
            state.add_edge(node, "_c", state.add_write(array), None, dace.Memlet(data=array, subset=subset))
        else:
            state.add_edge(state.add_read(array), None, node, f"_{array}", dace.Memlet(data=array, subset=subset))
    return sdfg


def check(sdfg: dace.SDFG, case: tuple, to_device=np.asarray, to_host=np.asarray):
    """The box of ``c`` is NumPy's product, and nothing around it changed."""
    a_shape, a_box, b_shape, b_box, c_shape, c_box, trans_a, trans_b = case
    rng = np.random.default_rng(0)
    a, b, expected = rng.random(a_shape), rng.random(b_shape), rng.random(c_shape)
    c = to_device(expected.copy())
    sdfg(a=to_device(a), b=to_device(b), c=c)
    left, right = a[a_box], b[b_box]
    left = np.swapaxes(left, -1, -2) if trans_a else left
    right = np.swapaxes(right, -1, -2) if trans_b else right
    expected[c_box] = left @ right
    assert np.allclose(to_host(c), expected)


@pytest.mark.parametrize("implementation", ["pure", "OpenBLAS"])
@pytest.mark.parametrize("name", CASES)
def test_batched_boxes(name: str, implementation: str):
    check(product_sdfg(name, CASES[name], BatchedMatMul, implementation), CASES[name])


@pytest.mark.parametrize("implementation", ["pure", "OpenBLAS"])
@pytest.mark.parametrize("name", MATRIX_CASES)
def test_matrix_boxes(name: str, implementation: str):
    check(product_sdfg(name, MATRIX_CASES[name], Gemm, implementation), MATRIX_CASES[name])


@pytest.mark.gpu
@pytest.mark.parametrize("storage", [dace.StorageType.GPU_Global, dace.StorageType.Default], ids=["device", "staged"])
def test_boxes_on_the_gpu(storage: dace.StorageType):
    """Device operands go to the call as they are, host operands are staged box by box."""
    import cupy

    moves = {"to_device": cupy.asarray, "to_host": cupy.asnumpy} if storage == dace.StorageType.GPU_Global else {}
    for name, case in CASES.items():
        check(product_sdfg(name, case, BatchedMatMul, "cuBLAS", storage), case, **moves)
    for name, case in MATRIX_CASES.items():
        check(product_sdfg(name, case, Gemm, "cuBLAS", storage), case, **moves)


@pytest.mark.parametrize("implementation", ["MKL", "LIBXSMM", "OpenBLAS", "cuBLAS"])
def test_the_call_steps_by_the_stride_of_the_array(implementation: str):
    """For the libraries a machine may lack: the generated call advances ``a`` by its two halo rows more."""
    storage = dace.StorageType.GPU_Global if implementation == "cuBLAS" else dace.StorageType.Default
    sdfg = product_sdfg("code", CASES["rows"], BatchedMatMul, implementation, storage)
    sdfg.expand_library_nodes()
    code = "".join(n.code.as_string for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet))
    assert str((M + 2) * K) in code
    assert str(M * K) not in code


@pytest.mark.parametrize("implementation", ["MKL", "LIBXSMM", "OpenBLAS", "cuBLAS"])
def test_an_output_box_in_two_batch_dimensions_is_refused(implementation: str):
    """The call writes in place, so no copy can hide that one stride does not reach every matrix."""
    sdfg = product_sdfg("refused", OUTPUT_HALO, BatchedMatMul, implementation)
    with pytest.raises(NotImplementedError, match="output matrices"):
        sdfg.expand_library_nodes()


def test_an_output_box_in_two_batch_dimensions_on_pure():
    check(product_sdfg("output_halo", OUTPUT_HALO, BatchedMatMul, "pure"), OUTPUT_HALO)


if __name__ == "__main__":
    for blas in ("pure", "OpenBLAS"):
        for case_name in CASES:
            test_batched_boxes(case_name, blas)
        for case_name in MATRIX_CASES:
            test_matrix_boxes(case_name, blas)
    for library in ("MKL", "LIBXSMM", "OpenBLAS", "cuBLAS"):
        test_the_call_steps_by_the_stride_of_the_array(library)
        test_an_output_box_in_two_batch_dimensions_is_refused(library)
    test_an_output_box_in_two_batch_dimensions_on_pure()
