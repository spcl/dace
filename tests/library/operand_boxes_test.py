# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Library nodes over operands that are parts of larger arrays, against NumPy: a box with a margin, every second element,
and a box behind or in front of an indexed dimension. An expansion that reads a stride off the operand's extents, or
forgets the step of its memlet, reads and writes the wrong elements without an error."""

import numpy as np
import pytest

import dace
from dace.libraries.blas import Axpy
from dace.libraries.blas.nodes.einsum import Einsum
from dace.libraries.linalg.nodes.cholesky import Cholesky
from dace.libraries.linalg.nodes.triangular_solve import TriangularSolve
from dace.libraries.standard.nodes.copy.node import CopyLibraryNode
from dace.libraries.standard.nodes.reduce import Reduce
from dace.libraries.standard.nodes.scan import Scan

L, M, K, N = 3, 5, 4, 6
RNG = np.random.default_rng(0)
POSITIVE = np.cov(RNG.random((N, 3 * N))) + np.eye(N)
UNTOUCHED = -7.0

#: How an operand lies in its array: the array's shape for a given operand shape, and the operand's index.
PLACES = {
    "whole": lambda shape: (shape, tuple(slice(0, n, 1) for n in shape)),
    "box": lambda shape: ([n + 3 for n in shape], tuple(slice(1, n + 1, 1) for n in shape)),
    "stepped": lambda shape: ([2 * n + 1 for n in shape], tuple(slice(1, 2 * n, 2) for n in shape)),
    "behind_index": lambda shape: ([3, *(n + 1 for n in shape)], (1, *(slice(1, n + 1, 1) for n in shape))),
    "before_index": lambda shape: ([*(n + 1 for n in shape), 3], (*(slice(0, n, 1) for n in shape), 1)),
}
#: The places of the inputs and of the output, one of them moved at a time.
MOVED = [("whole", "whole"), *((p, "whole") for p in PLACES if p != "whole"), *(("whole", p) for p in PLACES if p != "whole")]  # fmt: skip


def einsum_node(subscripts: str) -> Einsum:
    node = Einsum("einsum")
    node.einsum_str = subscripts
    for connector in "ab":
        node.add_in_connector(connector)
    node.add_out_connector("o")
    return node


#: Per node: its factory, its inputs, its output connector, and the output from the inputs.
NODES = {
    "axpy": (lambda: Axpy("axpy", a=2, n=N), {"_x": RNG.random(N), "_y": RNG.random(N)}, "_res", lambda x, y: 2 * x + y),
    "einsum_batched": (lambda: einsum_node("bij,bjk->bik"), {"a": RNG.random((L, M, K)), "b": RNG.random((L, K, N))}, "o",
                       np.matmul),
    "einsum_matrix": (lambda: einsum_node("aij,jl->ail"), {"a": RNG.random((L, M, K)), "b": RNG.random((K, N))}, "o",
                      lambda a, b: np.einsum("aij,jl->ail", a, b)),
    "einsum_permuted": (lambda: einsum_node("abc,cda->bd"), {"a": RNG.random((L, M, K)), "b": RNG.random((K, N, L))}, "o",
                        lambda a, b: np.einsum("abc,cda->bd", a, b)),
    "reduce": (lambda: Reduce("reduce", wcr="lambda a, b: a + b", axes=[1], identity=0), {"_in": RNG.random((L, M, K))},
               "_out", lambda a: a.sum(axis=1)),
    "scan": (lambda: Scan("scan"), {"_scan_in": RNG.random(N)}, "_scan_out", np.cumsum),
    "cholesky": (lambda: Cholesky("cholesky"), {"_a": POSITIVE}, "_b", np.linalg.cholesky),
    "triangular_solve": (lambda: TriangularSolve("trsm", lower=True), {"_a": np.tril(POSITIVE), "_b": RNG.random((N, M))},
                         "_x", np.linalg.solve),
    "copy": (lambda: CopyLibraryNode("copy"), {CopyLibraryNode.INPUT_CONNECTOR_NAME: RNG.random((L, M, K))}, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, lambda a: a),
}  # fmt: skip


def subset_of(index: tuple) -> str:
    return ", ".join(str(i) if isinstance(i, int) else f"{i.start}:{i.stop}:{i.step}" for i in index)


def check(name: str, implementation: str, moved: list[tuple[str, str]], storage=dace.StorageType.Default):
    """One program with a state per placement: every output is NumPy's, and nothing around it is written."""
    make, inputs, output, reference = NODES[name]
    expected = reference(*inputs.values())
    sdfg = dace.SDFG(f"boxes_{name}_{implementation}_{storage.name}".replace("-", "_"))
    state, arrays, outputs = None, {}, []
    for number, (read_place, write_place) in enumerate(moved):
        state = sdfg.add_state(f"case{number}") if state is None else sdfg.add_state_after(state, f"case{number}")
        node = make()
        node.implementation = implementation
        for connector, value in [*inputs.items(), (output, None)]:
            operand = expected if value is None else value
            shape, index = PLACES[write_place if value is None else read_place](operand.shape)
            array = np.full(shape, UNTOUCHED) if value is None else RNG.uniform(5, 90, shape)
            data = f"case{number}_{connector.strip('_')}"
            sdfg.add_array(data, shape, dace.float64, storage=storage)
            arrays[data] = array
            memlet = dace.Memlet(f"{data}[{subset_of(index)}]")
            if value is None:
                state.add_edge(node, connector, state.add_write(data), None, memlet)
                wanted = array.copy()
                wanted[index] = expected
                outputs.append((data, wanted, (read_place, write_place)))
            else:
                array[index] = value
                state.add_edge(state.add_read(data), None, node, connector, memlet)
    if storage == dace.StorageType.GPU_Global:
        import cupy

        arrays = {data: cupy.asarray(array) for data, array in arrays.items()}
    sdfg(**arrays)
    host = (lambda array: array.get()) if storage == dace.StorageType.GPU_Global else np.asarray
    wrong = [places for data, wanted, places in outputs if not np.allclose(host(arrays[data]), wanted)]
    assert not wrong, f"wrong with the operands at (inputs, output) {wrong}"


@pytest.mark.parametrize(
    "name, implementation",
    [
        ("axpy", "pure"),
        ("axpy", "OpenBLAS"),
        ("einsum_batched", "specialize"),
        ("einsum_matrix", "specialize"),
        ("einsum_permuted", "specialize"),
        ("scan", "Auto"),
        ("scan", "pure"),
        ("cholesky", "pure"),
        ("triangular_solve", "pure"),
        ("copy", "Auto"),
    ],
)
def test_every_placement(name: str, implementation: str):
    check(name, implementation, MOVED)


@pytest.mark.parametrize("implementation", ["pure", "pure-seq", "CPU", "Auto"])
def test_reduce(implementation: str):
    """The axes of a Reduce count the dimensions of its memlet, so no index stands before them here."""
    check("reduce", implementation, [places for places in MOVED if places[0] != "behind_index"])


@pytest.mark.parametrize(
    "name, implementation, read_place, write_place",
    [
        ("scan", "CPU", "stepped", "whole"),
        ("scan", "CPU", "whole", "stepped"),
        ("scan", "CUDA", "stepped", "whole"),
        ("scan", "CUDA", "whole", "before_index"),
        ("cholesky", "OpenBLAS", "whole", "stepped"),
    ],
)
def test_a_call_that_needs_contiguous_elements_is_refused(name, implementation, read_place, write_place):
    with pytest.raises((NotImplementedError, ValueError), match="contiguous"):
        check(name, implementation, [(read_place, write_place)])


def copy_between_orders(implementation: str, a_strides: tuple[int, ...], b_strides: tuple[int, ...]) -> dace.SDFG:
    """``b[:] = a`` for two packed arrays of the same shape ``(L, M, K)`` and the given strides."""
    sdfg = dace.SDFG(f"copy_{implementation}_{'_'.join(map(str, (*a_strides, *b_strides)))}")
    state = sdfg.add_state()
    node = CopyLibraryNode("copy")
    node.implementation = implementation
    for data, strides in (("a", a_strides), ("b", b_strides)):
        sdfg.add_array(data, (L, M, K), dace.float64, strides=strides, total_size=L * M * K)
    whole = f"0:{L}, 0:{M}, 0:{K}"
    state.add_edge(state.add_read("a"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"a[{whole}]"))
    state.add_edge(node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("b"), None, dace.Memlet(f"b[{whole}]"))
    return sdfg


ROW_MAJOR, COLUMN_MAJOR, PERMUTED = (M * K, K, 1), (1, L, L * M), (K, L * K, 1)


@pytest.mark.parametrize("a_strides, b_strides", [(ROW_MAJOR, COLUMN_MAJOR), (COLUMN_MAJOR, PERMUTED)])
def test_a_copy_between_storage_orders_moves_every_element(a_strides, b_strides):
    """The second pair has no row-major side: each is packed, in an order of its own."""
    with pytest.raises(ValueError, match="order"):
        copy_between_orders("MemcpyCPU", a_strides, b_strides).expand_library_nodes()

    a, b = RNG.random(L * M * K), np.zeros(L * M * K)
    copy_between_orders("Auto", a_strides, b_strides)(a=a, b=b)
    index = np.indices((L, M, K))
    assert np.array_equal(b[np.tensordot(b_strides, index, 1)], a[np.tensordot(a_strides, index, 1)])


@pytest.mark.gpu
@pytest.mark.parametrize(
    "name, implementation",
    [
        ("axpy", "cuBLAS"),
        ("einsum_batched", "specialize"),
        ("einsum_permuted", "specialize"),
        ("cholesky", "cuSolverDn"),
        ("copy", "Auto"),
    ],
)
def test_every_placement_on_the_gpu(name: str, implementation: str):
    check(name, implementation, MOVED, dace.StorageType.GPU_Global)


if __name__ == "__main__":
    for blas in ("pure", "OpenBLAS"):
        test_every_placement("axpy", blas)
    for product in ("einsum_batched", "einsum_matrix", "einsum_permuted"):
        test_every_placement(product, "specialize")
    for node_name, lowering in (("scan", "Auto"), ("cholesky", "pure"), ("triangular_solve", "pure"), ("copy", "Auto")):
        test_every_placement(node_name, lowering)
    for lowering in ("pure", "pure-seq", "CPU", "Auto"):
        test_reduce(lowering)
    test_a_copy_between_storage_orders_moves_every_element(ROW_MAJOR, COLUMN_MAJOR)
    test_a_copy_between_storage_orders_moves_every_element(COLUMN_MAJOR, PERMUTED)
