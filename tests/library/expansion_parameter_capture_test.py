# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A library node expands in a map whose parameter has the name the expansion would pick for its own.

The strides of the operands name the parameter of the map around the node. An expansion that reuses the name reads its
own parameter there, and addresses the wrong elements.
"""

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes import Axpy, BatchedMatMul, Dot, Einsum, Gemm, Gemv, Ger, Scal, Symm, Symv, Syr2k, Syrk
from dace.libraries.fft.nodes import FFT
from dace.libraries.linalg.nodes import TensorDot, Transpose
from dace.libraries.sort.nodes.sort import Sort
from dace.libraries.sparse.nodes import CSRMM, CSRMV
from dace.libraries.standard.nodes import Reduce
from dace.libraries.standard.nodes.argminmax import ArgMin
from dace.libraries.standard.nodes.broadcast import Broadcast
from dace.libraries.standard.nodes.mask_reduction import CountLibraryNode
from dace.libraries.standard.nodes.merge_node import MergeLibraryNode
from dace.libraries.standard.nodes.norm2 import Norm2
from dace.libraries.standard.nodes.scan import Scan

ROWS, COLS = 3, 4
SUM = "lambda a, b: a + b"
#: A 3x3 matrix in CSR form
CSR = np.array([[0.0, 2.0, 0.0], [3.0, 0.0, 4.0], [0.0, 0.0, 5.0]])
CSR_ARRAYS = {
    "_a_vals": np.array([2.0, 3.0, 4.0, 5.0]),
    "_a_cols": np.array([1, 0, 2, 2], dtype=np.int32),
    "_a_rows": np.array([0, 1, 3, 4], dtype=np.int32),
}


def multiplied(name: str) -> Gemm:
    return Gemm(name, cin=False, alpha=2)


def hadamard(name: str) -> Einsum:
    node = Einsum(name, inputs={"_in0", "_in1"}, outputs={"_result"})
    node.einsum_str = "ij,ij->ij"
    return node


def symmetric(a: np.ndarray) -> np.ndarray:
    """The symmetric matrix whose lower triangle is that of ``a``."""
    return np.tril(a) + np.tril(a, -1).T


def lower_updated(update: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``update`` in the lower triangle, ``c`` above it."""
    return np.tril(update) + np.triu(c, 1)


#: The node, its implementation, the names its maps or loops would take, the shape of each strided operand, the output
#: with its shape, and the result
CASES = {
    "axpy": (
        lambda n: Axpy(n, a=2, n=4),
        "pure",
        ["i"],
        {"_x": (4,), "_y": (4,)},
        ("_res", (4,)),
        lambda x, y: 2 * x + y,
    ),
    "scal": (lambda n: Scal(n, a=3), "pure", ["__i"], {"_x": (4,)}, ("_res", (4,)), lambda x: 3 * x),
    "dot": (Dot, "pure", ["__i"], {"_x": (4,), "_y": (4,)}, ("_result", ()), lambda x, y: x @ y),
    "ger": (
        lambda n: Ger(n, alpha=2),
        "pure",
        ["_i", "_j"],
        {"_A": (ROWS, COLS), "_x": (ROWS,), "_y": (COLS,)},
        ("_res", (ROWS, COLS)),
        lambda a, x, y: a + 2 * np.outer(x, y),
    ),
    "gemv": (Gemv, "pure", ["__i0", "__i1"], {"_A": (ROWS, COLS), "_x": (COLS,)}, ("_y", (ROWS,)), lambda a, x: a @ x),
    "gemm": (
        multiplied,
        "pure",
        ["__i0", "__i1", "__i2"],
        {"_a": (ROWS, COLS), "_b": (COLS, 2)},
        ("_c", (ROWS, 2)),
        lambda a, b: 2 * a @ b,
    ),
    "csrmm": (CSRMM, "pure", ["i", "j", "k"], {"_b": (3, 2)}, ("_c", (3, 2)), lambda b: CSR @ b),
    "reduce": (
        lambda n: Reduce(n, SUM, axes=[0, 2], identity=0),
        "CPU",
        ["_o0", "_i0"],
        {"_in": (ROWS, 2, COLS)},
        ("_out", (2,)),
        lambda x: x.sum(axis=(0, 2)),
    ),
    "transpose": (
        lambda n: Transpose(n, dtype=dace.float64),
        "pure",
        ["__i0", "__i1"],
        {"_inp": (ROWS, COLS)},
        ("_out", (COLS, ROWS)),
        np.transpose,
    ),
    "broadcast": (
        lambda n: Broadcast(n, dim=None),
        "pure",
        ["__i0", "__i1", "__i2"],
        {"_src": (4,)},
        ("_dst", (3, 4)),
        lambda x: np.stack([x] * 3),
    ),
    "norm2": (Norm2, "pure", ["__i0", "__i1"], {"_x": (ROWS, COLS)}, ("_out", ()), lambda x: np.linalg.norm(x)),
    "argmin": (ArgMin, "pure", ["__i0"], {"_x": (4,)}, ("_idx", ()), lambda x: np.argmin(x) + 1),
    "count": (
        CountLibraryNode,
        "pure",
        ["__i0", "__i1"],
        {"_cnt_in": (ROWS, COLS)},
        ("_cnt_out", ()),
        lambda x: np.sum(x != 0),
    ),
    "symm": (
        Symm,
        "pure",
        ["__i", "__j", "__k"],
        {"_A": (3, 3), "_B": (3, 2), "_Cin": (3, 2)},
        ("_Cout", (3, 2)),
        lambda a, b, c: symmetric(a) @ b,
    ),
    "symv": (
        Symv,
        "pure",
        ["__i", "__j"],
        {"_A": (3, 3), "_x": (3,), "_yin": (3,)},
        ("_yout", (3,)),
        lambda a, x, y: symmetric(a) @ x,
    ),
    "syrk": (
        Syrk,
        "pure",
        ["__i", "__j", "__k"],
        {"_A": (3, 2), "_Cin": (3, 3)},
        ("_Cout", (3, 3)),
        lambda a, c: lower_updated(a @ a.T, c),
    ),
    "syr2k": (
        Syr2k,
        "pure",
        ["__i", "__j", "__k"],
        {"_A": (3, 2), "_B": (3, 2), "_Cin": (3, 3)},
        ("_Cout", (3, 3)),
        lambda a, b, c: lower_updated(a @ b.T + b @ a.T, c),
    ),
    "batched_matmul": (
        BatchedMatMul,
        "pure",
        ["__i0", "__im", "__in", "__ik"],
        {"_a": (2, 3, 4), "_b": (2, 4, 5)},
        ("_c", (2, 3, 5)),
        lambda a, b: a @ b,
    ),
    "einsum": (
        hadamard,
        "specialize",
        ["__einsum_i", "__einsum_j"],
        {"_in0": (ROWS, COLS), "_in1": (ROWS, COLS)},
        ("_result", (ROWS, COLS)),
        np.multiply,
    ),
    "tensordot": (
        lambda n: TensorDot(n, left_axes=[2], right_axes=[0]),
        "pure",
        ["__oi0", "__oi2", "__ii0"],
        {"_left_tensor": (2, 3, 4), "_right_tensor": (4, 5)},
        ("_out_tensor", (2, 3, 5)),
        lambda a, b: np.tensordot(a, b, ([2], [0])),
    ),
    "merge": (
        MergeLibraryNode,
        "pure",
        ["__i0", "__i1"],
        {"_mrg_t": (ROWS, COLS), "_mrg_f": (ROWS, COLS), "_mrg_mask": (ROWS, COLS)},
        ("_mrg_out", (ROWS, COLS)),
        lambda t, f, mask: np.where(mask, t, f),
    ),
    "csrmv": (CSRMV, "pure", ["i", "j"], {"_b": (3,)}, ("_c", (3,)), lambda b: CSR @ b),
    "sort": (
        lambda n: Sort(n, axis=1),
        "CPU",
        ["__s0", "__k"],
        {"_keys_in": (ROWS, COLS)},
        ("_out", (ROWS, COLS)),
        lambda x: np.sort(x, axis=1),
    ),
    "scan": (Scan, "pure", ["scan_k"], {"_scan_in": (4,)}, ("_scan_out", (4,)), np.cumsum),
    "fft": (FFT, "pure", ["__c0", "__c1"], {"_inp": (ROWS, COLS)}, ("_out", (ROWS, COLS)), np.fft.fft2),
}


#: The nodes whose result has the rank of its container, so it takes no slice of a larger one
SAME_RANK = ("batched_matmul", "fft", "sort", "tensordot")


@pytest.mark.parametrize("case, param", [(case, param) for case, spec in CASES.items() for param in spec[2]])
def test_an_expansion_does_not_capture_the_parameter_of_the_map_around_it(case, param):
    make, implementation, params, operands, (out, out_shape), result = CASES[case]
    assert param in params
    stride = dace.symbolic.pystr_to_symbolic(f"{param} + 1")
    node = make(case)
    node.implementation = implementation
    outer = dace.SDFG(f"{case}_in_a_map_over_{param}")
    inner = dace.SDFG("body")
    inner.add_symbol(param, dace.int64)
    body, state = inner.add_state(), outer.add_state()
    data = {name: np.random.default_rng(len(name)).random(2 * int(np.prod(shape))) for name, shape in operands.items()}
    data.update(CSR_ARRAYS if case in ("csrmm", "csrmv") else {})
    if case == "argmin":
        # The least element is the second one of the first part, which no other stride reads there
        data["_x"] = np.array([5.0, 1.0, 9.0, 3.0, 8.0, 7.0, 2.0, 6.0])
    if case == "merge":
        data["_mrg_mask"] = np.round(data["_mrg_mask"])
    outputs = np.zeros(
        (2, *out_shape), {"argmin": np.int64, "count": np.int64, "fft": np.complex128}.get(case, np.float64)
    )
    for name, array in {**data, "result": outputs}.items():
        for sdfg in (outer, inner):
            sdfg.add_array(name, array.shape, dace.dtypes.dtype_to_typeclass(array.dtype.type))
    for name in data:
        source = body.add_read(name)
        if name in operands:
            # Every (param + 1)-th element of the container: a view, as only a view has strides of its own
            shape = operands[name]
            strides = [int(np.prod(shape[d + 1 :])) * stride for d in range(len(shape))]
            inner.add_view(f"{name}_every", shape, dace.float64, strides=strides)
            view = body.add_access(f"{name}_every")
            body.add_edge(source, None, view, "views", dace.Memlet.from_array(name, inner.arrays[name]))
            source = view
        memlet = dace.Memlet.from_array(source.data, inner.arrays[source.data])
        body.add_edge(source, None, node, name, memlet)
    window = ", ".join([param, *(f"0:{size}" for size in out_shape)])
    if case in SAME_RANK:
        inner.add_transient("one_result", out_shape, inner.arrays["result"].dtype)
        whole = body.add_access("one_result")
        body.add_edge(node, out, whole, None, dace.Memlet.from_array("one_result", inner.arrays["one_result"]))
        body.add_nedge(whole, body.add_write("result"), dace.Memlet(f"result[{window}]"))
    else:
        body.add_edge(node, out, body.add_write("result"), None, dace.Memlet(f"result[{window}]"))
    entry, exit_ = state.add_map("around", {param: "0:2"}, schedule=dace.ScheduleType.Sequential)
    nested = state.add_nested_sdfg(inner, set(data), {"result"}, {param: param})
    for name in data:
        memlet = dace.Memlet.from_array(name, outer.arrays[name])
        state.add_memlet_path(state.add_read(name), entry, nested, dst_conn=name, memlet=memlet)
    memlet = dace.Memlet.from_array("result", outer.arrays["result"])
    state.add_memlet_path(nested, exit_, state.add_write("result"), src_conn="result", memlet=memlet)
    outer(**data, result=outputs)
    for p in range(2):
        # The operands are dense, so the elements (p + 1) apart in memory fill the shape in order
        views = [data[name][:: p + 1][: np.prod(shape)].reshape(shape) for name, shape in operands.items()]
        assert np.allclose(outputs[p], result(*views)), p


if __name__ == "__main__":
    for case, spec in CASES.items():
        for param in spec[2]:
            test_an_expansion_does_not_capture_the_parameter_of_the_map_around_it(case, param)
