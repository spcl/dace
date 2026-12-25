# Copyright 2019-2021 ETH Zurich and the DaCe authors. All rights reserved.
import warnings

import numpy as np
import pytest

import dace
from dace import data, nodes
from dace.sdfg import utils as sdutil
from dace.transformation.dataflow import RedundantReadSlice, RedundantWriteSlice


def _count_views(sdfg: dace.SDFG) -> int:
    num = 0
    for n, _ in sdfg.all_nodes_recursive():
        if isinstance(n, nodes.AccessNode) and isinstance(sdfg.arrays[n.data], data.View):
            num += 1
    return num


@dace.program
def jacobi1d_half(TMAX: dace.int32, A: dace.float32[12], B: dace.float32[12]):
    for _ in range(TMAX):
        B[1:-1] = 0.3333 * (A[:-2] + A[1:-1] + A[2:])


def test_read_slice():
    sdfg = jacobi1d_half.to_sdfg(simplify=False)
    num_views_before = _count_views(sdfg)
    if num_views_before != 3:
        warnings.warn(
            "Incorrect number of Views detected. Please ensure that the test is compatible with this DaCe version."
        )
    sdfg.apply_transformations_repeated(RedundantReadSlice)
    num_views_after = _count_views(sdfg)
    assert num_views_after == 0


@dace.program
def jacobi1d_half2(TMAX: dace.int32, A: dace.float32[12, 12, 12], B: dace.float32[12]):
    for _ in range(TMAX):
        B[1:-1] = 0.3333 * (A[:-2, 3, 4] + A[5, 1:-1, 6] + A[7, 8, 2:])


def test_read_slice2():
    sdfg = jacobi1d_half2.to_sdfg(simplify=False)
    num_views_before = _count_views(sdfg)
    if num_views_before != 3:
        warnings.warn(
            "Incorrect number of Views detected. Please ensure that the test is compatible with this DaCe version."
        )
    sdfg.apply_transformations_repeated(RedundantReadSlice)
    num_views_after = _count_views(sdfg)
    assert num_views_after == 0


def _check_write_slices(shape: tuple[int, ...], indices: list[tuple[int | slice, ...]]) -> None:
    """Checks that writing to slices with six elements through views becomes writing to the array itself."""
    sdfg = dace.SDFG(f"write_{len(indices)}_slices")
    sdfg.add_array("A", shape, dace.float32)
    state = sdfg.add_state()
    expected = np.zeros(shape, np.float32)
    for i, index in enumerate(indices):
        expected[index] = 3
        subset = dace.subsets.Range([(e.start, e.stop - 1, 1) if isinstance(e, slice) else (e, e, 1) for e in index])
        strides = [stride for stride, e in zip(sdfg.arrays["A"].strides, index) if isinstance(e, slice)]
        sdfg.add_view(f"B{i}", [6], dace.float32, strides=strides)
        view = state.add_access(f"B{i}")
        memlet = dace.Memlet(f"B{i}[j]")
        state.add_mapped_tasklet(
            f"write{i}", {"j": "0:6"}, {}, "b = 3", {"b": memlet}, output_nodes={f"B{i}": view}, external_edges=True
        )
        state.add_edge(view, "views", state.add_write("A"), None, dace.Memlet(data="A", subset=subset))

    assert sdfg.apply_transformations_repeated(RedundantWriteSlice) == len(indices)
    assert _count_views(sdfg) == 0
    a = np.zeros(shape, np.float32)
    sdfg(A=a)
    assert np.array_equal(a, expected)


@dace.program
def write_slice(A: dace.float32[10]):
    B = A[2:8]
    B[:] = np.pi


def test_write_slice():
    assert _count_views(write_slice.to_sdfg(simplify=True)) == 0
    _check_write_slices((10,), [np.s_[2:8,]])


@dace.program
def write_slice2(A: dace.float32[10, 10, 10]):
    B1 = A[2:8, 3, 4]
    B2 = A[5, 2:8, 6]
    B3 = A[7, 8, 2:8]
    B1[:] = np.pi
    B2[:] = np.pi
    B3[:] = np.pi


def test_write_slice2():
    assert _count_views(write_slice2.to_sdfg(simplify=True)) == 0
    _check_write_slices((10, 10, 10), [np.s_[2:8, 3, 4], np.s_[5, 2:8, 6], np.s_[7, 8, 2:8]])


@pytest.mark.parametrize("with_subset", (False, True))
def test_view_slice_detect_simple(with_subset):
    adesc = dace.float64[1, 1]
    vdesc = dace.data.View.view(dace.float64[1])

    if with_subset:
        subset = dace.Memlet("A[0, 0]").subset
    else:
        subset = None

    mapping, unsqueezed, squeezed = sdutil.map_view_to_array(vdesc, adesc, subset)
    assert mapping == {0: 0}
    assert len(unsqueezed) == 0
    assert tuple(squeezed) == (1,)


@pytest.mark.parametrize("with_subset", (False, True))
def test_view_slice_detect_complex(with_subset):
    M = dace.symbol("M")
    N = dace.symbol("N")
    K = dace.symbol("K")

    adesc = dace.float64[2, 2, 1, 1, N]
    adesc.strides = [5 * M * N * K, M * N * K, M * N, 1, N]
    vdesc = dace.data.View.view(
        dace.data.Array(dace.float64, [2, 1, 2, 1, N, 1], strides=[5 * M * N * K, M * N * K, M * N * K, M * N, N, N])
    )

    if with_subset:
        subset = dace.Memlet("A[0:2, 3:5, i, j, 0:M]").subset
    else:
        subset = None

    mapping, unsqueezed, squeezed = sdutil.map_view_to_array(vdesc, adesc, subset)
    assert mapping == {0: 0, 2: 1, 3: 2, 4: 4}
    assert tuple(unsqueezed) == (1, 5)
    assert tuple(squeezed) == (3,)


def test_view_slice_detect_nonslice():
    # Constant values
    assert (
        sdutil.map_view_to_array(dace.float64[60], dace.float64[30, 2], dace.subsets.Range([(0, 29, 1), (0, 0, 1)]))
        is None
    )

    # Symbolic values
    M, N, K = (dace.symbol(s) for s in "MNK")
    assert (
        sdutil.map_view_to_array(
            dace.float64[M * N], dace.float64[M, N], dace.subsets.Range([(0, M - 1, 1), (0, N - 1, 1)])
        )
        is None
    )
    assert (
        sdutil.map_view_to_array(
            dace.float64[K], dace.float64[M, N], dace.subsets.Range([(0, M - 1, 1), (0, N - 1, 1)])
        )
        is None
    )

    # A[2, 0:K] -> V[0:K]
    mapping, unsq, sq = sdutil.map_view_to_array(
        dace.float64[K], dace.float64[M, N], dace.subsets.Range([(2, 2, 1), (0, K - 1, 1)])
    )
    assert mapping == {0: 1}
    assert len(unsq) == 0
    assert tuple(sq) == (0,)


def test_strided_slice_of_a_slice_keeps_its_step():
    """A strided slice of a slice must keep its step when the intermediate view is removed.

    ``RemoveSliceView`` composed the two subsets from the inner one's offset and SIZE. That drops
    its step and re-derives the end as ``offset + size - 1``, so ``image[0:N, 0:N][:, 0:2*h:2]``
    folded into ``image[0:N, 0:h]`` -- the first half of every row instead of its even columns, an
    access of the right shape over the wrong elements.
    """
    N = dace.symbol("N", dtype=dace.int64)
    H = dace.symbol("H", dtype=dace.int64)

    @dace.program
    def even_columns_of_a_block(image: dace.float64[N, N], out: dace.float64[N, H]):
        block = image[0:N, 0:N]
        out[:] = block[:, 0 : 2 * H : 2]

    sdfg = even_columns_of_a_block.to_sdfg(simplify=True)
    reads = [
        e.data.subset
        for st in sdfg.states()
        for e in st.edges()
        if e.data is not None and e.data.data == "image" and e.data.subset is not None
    ]
    assert reads, "expected at least one read of the viewed array"
    assert any(r.ranges[1][2] == 2 for r in reads), f"the composed read must keep step 2, got {[str(r) for r in reads]}"


def _add_transposed_view(sdfg: dace.SDFG, name: str, viewed: str) -> None:
    desc = sdfg.arrays[viewed]
    sdfg.add_view(name, desc.shape[::-1], desc.dtype, strides=desc.strides[::-1])


def test_copy_of_transposed_view():
    """Without the view, the copy would not change the order of the dimensions."""
    sdfg = dace.SDFG("copy_of_transposed_view")
    sdfg.add_array("A", [3, 3], dace.float64)
    sdfg.add_array("B", [3, 3], dace.float64)
    _add_transposed_view(sdfg, "transposed", "A")
    state = sdfg.add_state()
    view = state.add_access("transposed")
    state.add_edge(state.add_read("A"), None, view, "views", dace.Memlet("A[0:3, 0:3]"))
    state.add_nedge(view, state.add_write("B"), dace.Memlet("transposed[0:3, 0:3]"))
    sdfg.simplify(validate_all=True)

    A, B = np.random.rand(3, 3), np.zeros((3, 3))
    sdfg(A=A, B=B)
    assert np.array_equal(B, A.T)


def test_write_through_two_transposed_views():
    """The element of a view of a view has another index in the view behind it."""
    sdfg = dace.SDFG("write_through_two_transposed_views")
    sdfg.add_array("A", [3, 4], dace.float64)
    _add_transposed_view(sdfg, "transposed", "A")
    _add_transposed_view(sdfg, "original", "transposed")
    state = sdfg.add_state()
    tasklet = state.add_tasklet("assign", {}, {"out"}, "out = 5")
    original, transposed = state.add_access("original"), state.add_access("transposed")
    state.add_edge(tasklet, "out", original, None, dace.Memlet("original[0, 3]"))
    state.add_edge(original, "views", transposed, None, dace.Memlet("transposed[0:4, 0:3]"))
    state.add_edge(transposed, "views", state.add_write("A"), None, dace.Memlet("A[0:3, 0:4]"))
    sdfg.simplify(validate_all=True)

    A = np.zeros((3, 4))
    sdfg(A=A)
    assert A[0, 3] == 5 and np.count_nonzero(A) == 1


def test_view_of_nested_sdfg_with_symbolic_sizes():
    """
    A view without the last dimension of an array is needed if a nested SDFG uses it, also if the nested SDFG gives its
    sizes by symbols.
    """
    nested = dace.SDFG("nested")
    for symbol in ("index", "rows", "columns"):
        nested.add_symbol(symbol, dace.int64)
    nested.add_array("matrix", ("rows", "columns"), dace.float64, strides=(5, 1))
    state = nested.add_state()
    tasklet = state.add_tasklet("double", {"inp"}, {"out"}, "out = inp * 2")
    state.add_edge(state.add_read("matrix"), None, tasklet, "inp", dace.Memlet("matrix[index, 2]"))
    state.add_edge(tasklet, "out", state.add_write("matrix"), None, dace.Memlet("matrix[index, 2]"))

    sdfg = dace.SDFG("view_of_nested_sdfg_with_symbolic_sizes")
    sdfg.add_array("A", (4, 5, 1), dace.float64)
    sdfg.add_view("matrix", (4, 5), dace.float64)
    state = sdfg.add_state()
    read, write = state.add_access("matrix"), state.add_access("matrix")
    state.add_edge(state.add_read("A"), None, read, "views", dace.Memlet("A[0:4, 0:5, 0]"))
    state.add_edge(write, "views", state.add_write("A"), None, dace.Memlet("A[0:4, 0:5, 0]"))
    node = state.add_nested_sdfg(nested, {"matrix"}, {"matrix"}, {"index": "index", "rows": "4", "columns": "5"})
    entry, exit_ = state.add_map("rows", {"index": "0:4"})
    state.add_memlet_path(read, entry, node, dst_conn="matrix", memlet=dace.Memlet("matrix[0:4, 0:5]"))
    state.add_memlet_path(node, exit_, write, src_conn="matrix", memlet=dace.Memlet("matrix[0:4, 0:5]"))
    sdfg.validate()

    sdfg.simplify()
    sdfg.validate()
    A = np.arange(20, dtype=np.float64).reshape(4, 5, 1).copy()
    expected = A.copy()
    expected[:, 2] *= 2
    sdfg(A=A)
    assert np.allclose(A, expected)


if __name__ == "__main__":
    test_copy_of_transposed_view()
    test_write_through_two_transposed_views()
    test_read_slice()
    test_read_slice2()
    test_write_slice()
    test_write_slice2()
    test_view_slice_detect_simple(False)
    test_view_slice_detect_simple(True)
    test_view_slice_detect_complex(False)
    test_view_slice_detect_complex(True)
    test_view_slice_detect_nonslice()
    test_strided_slice_of_a_slice_keeps_its_step()
    test_view_of_nested_sdfg_with_symbolic_sizes()
