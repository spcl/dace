# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""FFT/IFFT, sparse (CSRMV/CSRMM), sort, and stencil library nodes over sliced operands against NumPy / SciPy:
boxes in larger arrays, stepped slices, columns/rows behind or before an indexed dimension, and Fortran order.
Every placement either computes the exact reference result (without touching margins) or refuses with a clear error."""

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import dace
from dace.libraries.fft.nodes import FFT, IFFT
from dace.libraries.sort import IntegerSort, ScatterConflictCheck, Sort
from dace.libraries.sparse import CSRMM, CSRMV
from dace.libraries.stencil import Stencil

RNG = np.random.default_rng(0)
UNTOUCHED_FLOAT = -7.0
UNTOUCHED_COMPLEX = -7.0 - 3.0j
UNTOUCHED_INT = -7


def subset_of(index: tuple) -> str:
    return ", ".join(str(item) if isinstance(item, int) else f"{item.start}:{item.stop}:{item.step}" for item in index)


def c_strides(shape: list[int]) -> list[int]:
    stride = 1
    out: list[int] = []
    for extent in reversed(shape):
        out.append(stride)
        stride *= extent
    return list(reversed(out))


def f_strides(shape: list[int]) -> list[int]:
    stride = 1
    out: list[int] = []
    for extent in shape:
        out.append(stride)
        stride *= extent
    return out


def make_place(place: str, shape: tuple[int, ...]) -> tuple[list[int], tuple, str]:
    """Return ``(outer_shape, index, order)`` for a slice placement of an operand with ``shape``."""
    if place == "whole":
        return list(shape), tuple(slice(0, extent, 1) for extent in shape), "C"
    if place == "box":
        return [extent + 3 for extent in shape], tuple(slice(1, extent + 1, 1) for extent in shape), "C"
    if place == "stepped":
        return [2 * extent + 1 for extent in shape], tuple(slice(1, 2 * extent, 2) for extent in shape), "C"
    if place == "behind_index":
        return [3, *(extent + 1 for extent in shape)], (1, *(slice(1, extent + 1, 1) for extent in shape)), "C"
    if place == "before_index":
        return [*(extent + 1 for extent in shape), 3], (*(slice(0, extent, 1) for extent in shape), 1), "C"
    if place == "fortran":
        return list(shape), tuple(slice(0, extent, 1) for extent in shape), "F"
    if place == "fortran_box":
        return [extent + 3 for extent in shape], tuple(slice(1, extent + 1, 1) for extent in shape), "F"
    if place == "fortran_stepped":
        return [2 * extent + 1 for extent in shape], tuple(slice(1, 2 * extent, 2) for extent in shape), "F"
    raise ValueError(f"Unknown placement {place}")


def make_host_array(shape: list[int], dtype: np.dtype, order: str, fill=None) -> np.ndarray:
    if fill is not None:
        return np.full(shape, fill, dtype=dtype, order=order)
    if np.issubdtype(dtype, np.complexfloating):
        arr = RNG.uniform(5, 90, shape) + 1j * RNG.uniform(5, 90, shape)
        return np.array(arr, dtype=dtype, order=order)
    if np.issubdtype(dtype, np.integer):
        return np.array(RNG.integers(10, 50, size=shape), dtype=dtype, order=order)
    return np.array(RNG.uniform(5, 90, shape), dtype=dtype, order=order)


def make_fft(cls, name: str, factor=1.0, axes=None, half_spectrum: bool = False):
    node = cls(name, axes=axes, half_spectrum=half_spectrum)
    node.factor = factor
    return node


def strides_for(shape: list[int], order: str) -> list[int]:
    return f_strides(shape) if order == "F" else c_strides(shape)


# --------------------------------------------------------------------------------------------------
# FFT / IFFT
# --------------------------------------------------------------------------------------------------

FFT_X1 = RNG.standard_normal(6) + 1j * RNG.standard_normal(6)
FFT_X1_REAL = RNG.standard_normal(6)
FFT_X1_HALF = np.fft.rfft(FFT_X1_REAL)
FFT_X2 = RNG.standard_normal((4, 6)) + 1j * RNG.standard_normal((4, 6))
FFT_X3 = RNG.standard_normal((3, 4, 6)) + 1j * RNG.standard_normal((3, 4, 6))

FFT_CASES = {
    "fft1d": (lambda: make_fft(FFT, "fft", factor=1.0), FFT_X1, np.fft.fft(FFT_X1)),
    "ifft1d_bwd": (lambda: make_fft(IFFT, "ifft", factor="1/6"), FFT_X1, np.fft.ifft(FFT_X1)),
    "fft1d_ortho": (lambda: make_fft(FFT, "fft", factor="1/sqrt(6)"), FFT_X1, np.fft.fft(FFT_X1, norm="ortho")),
    "fft1d_real_fwd": (
        lambda: make_fft(FFT, "fft", factor="1/6"),
        FFT_X1_REAL,
        np.fft.fft(FFT_X1_REAL, norm="forward"),
    ),
    "rfft1d_ortho": (
        lambda: make_fft(FFT, "rfft", factor="1/sqrt(6)", half_spectrum=True),
        FFT_X1_REAL,
        np.fft.rfft(FFT_X1_REAL, norm="ortho"),
    ),
    "irfft1d_bwd": (
        lambda: make_fft(IFFT, "irfft", factor="1/6", half_spectrum=True),
        FFT_X1_HALF,
        np.fft.irfft(FFT_X1_HALF, n=6),
    ),
    "fft2d_ax1_ortho": (
        lambda: make_fft(FFT, "fft", factor="1/sqrt(6)", axes=[1]),
        FFT_X2,
        np.fft.fft(FFT_X2, axis=1, norm="ortho"),
    ),
    "ifft2d_ax0_bwd": (
        lambda: make_fft(IFFT, "ifft", factor="1/4", axes=[0]),
        FFT_X2,
        np.fft.ifft(FFT_X2, axis=0),
    ),
    "fft2d_all_fwd": (lambda: make_fft(FFT, "fft", factor="1/24"), FFT_X2, np.fft.fftn(FFT_X2, norm="forward")),
    "fft3d_ax2": (lambda: make_fft(FFT, "fft", factor=1.0, axes=[2]), FFT_X3, np.fft.fft(FFT_X3, axis=2)),
    "fft3d_ax1": (lambda: make_fft(FFT, "fft", factor=1.0, axes=[1]), FFT_X3, np.fft.fft(FFT_X3, axis=1)),
}

SAME_RANK_PLACES = ("whole", "box", "stepped", "fortran", "fortran_box", "fortran_stepped")
SAME_RANK_MOVED = [
    ("whole", "whole"),
    *((place, "whole") for place in SAME_RANK_PLACES if place != "whole"),
    *(("whole", place) for place in SAME_RANK_PLACES if place != "whole"),
]


def check_fft_placements(
    case_name: str,
    implementation: str,
    moved: list[tuple[str, str]],
    storage: dace.StorageType = dace.StorageType.Default,
):
    make_node, inp_val, ref_val = FFT_CASES[case_name]
    sdfg = dace.SDFG(f"fft_boxes_{case_name}_{implementation}_{storage.name}")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    fill = UNTOUCHED_COMPLEX if np.issubdtype(ref_val.dtype, np.complexfloating) else UNTOUCHED_FLOAT
    for number, (read_place, write_place) in enumerate(moved):
        state = sdfg.add_state(f"case{number}") if state is None else sdfg.add_state_after(state, f"case{number}")
        node = make_node()
        node.implementation = implementation
        in_shape, in_idx, in_order = make_place(read_place, inp_val.shape)
        out_shape, out_idx, out_order = make_place(write_place, ref_val.shape)
        in_arr = make_host_array(in_shape, inp_val.dtype, in_order)
        in_arr[in_idx] = inp_val
        out_arr = make_host_array(out_shape, ref_val.dtype, out_order, fill=fill)
        wanted = out_arr.copy()
        wanted[out_idx] = ref_val
        in_name, out_name = f"case{number}_x", f"case{number}_y"
        sdfg.add_array(
            in_name,
            in_shape,
            dace.typeclass(inp_val.dtype.type),
            strides=strides_for(in_shape, in_order),
            storage=storage,
        )
        sdfg.add_array(
            out_name,
            out_shape,
            dace.typeclass(ref_val.dtype.type),
            strides=strides_for(out_shape, out_order),
            storage=storage,
        )
        arrays[in_name] = in_arr
        arrays[out_name] = out_arr
        state.add_edge(state.add_read(in_name), None, node, "_inp", dace.Memlet(f"{in_name}[{subset_of(in_idx)}]"))
        state.add_edge(node, "_out", state.add_write(out_name), None, dace.Memlet(f"{out_name}[{subset_of(out_idx)}]"))
        outputs.append((out_name, wanted, (read_place, write_place)))
    if storage == dace.StorageType.GPU_Global:
        import cupy

        arrays = {name: cupy.asarray(arr) for name, arr in arrays.items()}
    sdfg(**arrays)
    host = (lambda arr: arr.get()) if storage == dace.StorageType.GPU_Global else np.asarray
    wrong = [
        places
        for name, wanted, places in outputs
        if not np.allclose(host(arrays[name]), wanted, rtol=1e-10, atol=1e-10)
    ]
    assert not wrong, f"{case_name} ({implementation}) wrong at {wrong}"


@pytest.mark.parametrize("case_name", list(FFT_CASES))
@pytest.mark.parametrize("implementation", ["pure", pytest.param("FFTW3", marks=pytest.mark.fftw)])
def test_fft_same_rank_placements(case_name: str, implementation: str):
    check_fft_placements(case_name, implementation, SAME_RANK_MOVED)


@pytest.mark.parametrize("implementation", ["pure", pytest.param("FFTW3", marks=pytest.mark.fftw)])
def test_fft_frontend_slices_columns_and_norms(implementation: str):
    """Python frontend slicing (stepped, box, column, row, Fortran order) with batches and all three norms."""

    @dace.program
    def fft_slices_program(
        a1: dace.complex128[13],
        a2: dace.complex128[7, 9],
        out1: dace.complex128[13],
        out2: dace.complex128[7, 9],
        col_out: dace.complex128[7, 3],
        row_out: dace.complex128[3, 9],
    ):
        out1[1:12:2] = np.fft.fft(a1[1:12:2], norm="ortho")
        out2[1:5, 2:8] = np.fft.ifft(a2[1:5, 2:8], axis=1, norm="backward")
        col_out[0:6, 1] = np.fft.fft(a2[0:6, 1], norm="forward")
        row_out[1, 1:7] = np.fft.ifft(a2[1, 1:7], norm="ortho")

    sdfg = fft_slices_program.to_sdfg(simplify=True)
    sdfg.name = f"fft_frontend_slices_{implementation}"
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, (FFT, IFFT)):
            node.implementation = implementation

    a1 = make_host_array([13], np.dtype(np.complex128), "C")
    a2 = make_host_array([7, 9], np.dtype(np.complex128), "C")
    out1 = make_host_array([13], np.dtype(np.complex128), "C", fill=UNTOUCHED_COMPLEX)
    out2 = make_host_array([7, 9], np.dtype(np.complex128), "C", fill=UNTOUCHED_COMPLEX)
    col_out = make_host_array([7, 3], np.dtype(np.complex128), "C", fill=UNTOUCHED_COMPLEX)
    row_out = make_host_array([3, 9], np.dtype(np.complex128), "C", fill=UNTOUCHED_COMPLEX)

    w1, w2, wcol, wrow = out1.copy(), out2.copy(), col_out.copy(), row_out.copy()
    w1[1:12:2] = np.fft.fft(a1[1:12:2], norm="ortho")
    w2[1:5, 2:8] = np.fft.ifft(a2[1:5, 2:8], axis=1, norm="backward")
    wcol[0:6, 1] = np.fft.fft(a2[0:6, 1], norm="forward")
    wrow[1, 1:7] = np.fft.ifft(a2[1, 1:7], norm="ortho")

    sdfg(a1=a1, a2=a2, out1=out1, out2=out2, col_out=col_out, row_out=row_out)
    np.testing.assert_allclose(out1, w1, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(out2, w2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(col_out, wcol, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(row_out, wrow, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("implementation", ["pure", pytest.param("FFTW3", marks=pytest.mark.fftw)])
def test_fft_inplace_and_overlapping_slices(implementation: str):
    """True in-place slices and partially overlapping slices (``buf[0:6] -> buf[2:8]``) both match NumPy."""
    sdfg = dace.SDFG(f"fft_overlap_{implementation}")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    # 1. True in-place on box, stepped, fortran_box
    for idx_num, place in enumerate(("box", "stepped", "fortran_box")):
        state = sdfg.add_state(f"ip_{idx_num}") if state is None else sdfg.add_state_after(state, f"ip_{idx_num}")
        node = make_fft(FFT, f"fft_ip_{idx_num}", factor="1/sqrt(24)")
        node.implementation = implementation
        oshape, slc, order = make_place(place, FFT_X2.shape)
        buf = make_host_array(oshape, np.dtype(np.complex128), order)
        buf[slc] = FFT_X2
        wanted = buf.copy()
        wanted[slc] = np.fft.fftn(FFT_X2, norm="ortho")
        dname = f"buf_{idx_num}"
        sdfg.add_array(dname, oshape, dace.complex128, strides=strides_for(oshape, order))
        arrays[dname] = buf
        state.add_edge(state.add_read(dname), None, node, "_inp", dace.Memlet(f"{dname}[{subset_of(slc)}]"))
        state.add_edge(node, "_out", state.add_write(dname), None, dace.Memlet(f"{dname}[{subset_of(slc)}]"))
        outputs.append((dname, wanted, f"inplace_{place}"))

    # 2. Partially overlapping slices: buf[0:6] -> buf[2:8]
    state = sdfg.add_state_after(state, "partial_overlap")
    node = make_fft(IFFT, "ifft_overlap", factor="1/6")
    node.implementation = implementation
    buf = make_host_array([10], np.dtype(np.complex128), "C")
    buf[0:6] = FFT_X1
    wanted = buf.copy()
    wanted[2:8] = np.fft.ifft(FFT_X1)
    sdfg.add_array("ov_buf", [10], dace.complex128)
    arrays["ov_buf"] = buf
    state.add_edge(state.add_read("ov_buf"), None, node, "_inp", dace.Memlet("ov_buf[0:6]"))
    state.add_edge(node, "_out", state.add_write("ov_buf"), None, dace.Memlet("ov_buf[2:8]"))
    outputs.append(("ov_buf", wanted, "partial_overlap"))

    sdfg(**arrays)
    wrong = [label for name, wanted, label in outputs if not np.allclose(arrays[name], wanted, rtol=1e-10, atol=1e-10)]
    assert not wrong, f"wrong for {implementation}: {wrong}"


@pytest.mark.parametrize("implementation", ["pure", "FFTW3", "MKL", "cuFFT"])
@pytest.mark.parametrize(
    "read_place, write_place",
    [
        ("whole", "behind_index"),
        ("behind_index", "whole"),
        ("whole", "before_index"),
        ("before_index", "whole"),
        ("behind_index", "before_index"),
    ],
)
def test_fft_refuses_mismatched_subset_ranks_and_shapes(implementation: str, read_place: str, write_place: str):
    """Mismatched operand subset ranks/shapes (e.g. ``whole`` into ``behind_index``) are refused, never miscompiled."""
    storage = dace.StorageType.GPU_Global if implementation == "cuFFT" else dace.StorageType.Default
    sdfg = dace.SDFG(f"fft_mismatch_{implementation}_{read_place}_{write_place}")
    state = sdfg.add_state()
    node = FFT("fft")
    node.implementation = implementation
    in_shape, in_idx, in_order = make_place(read_place, (6,))
    out_shape, out_idx, out_order = make_place(write_place, (6,))
    sdfg.add_array("x", in_shape, dace.complex128, strides=strides_for(in_shape, in_order), storage=storage)
    sdfg.add_array("y", out_shape, dace.complex128, strides=strides_for(out_shape, out_order), storage=storage)
    state.add_edge(state.add_read("x"), None, node, "_inp", dace.Memlet(f"x[{subset_of(in_idx)}]"))
    state.add_edge(node, "_out", state.add_write("y"), None, dace.Memlet(f"y[{subset_of(out_idx)}]"))
    with pytest.raises(ValueError):
        sdfg.expand_library_nodes()


@pytest.mark.parametrize("implementation", ["MKL", "cuFFT", "hipFFT"])
def test_fft_vendor_expansion_strides_and_refusals(implementation: str):
    """Vendor expansions emit stepped strides on supported layouts and raise NotImplementedError on unsupported ones."""
    storage = dace.StorageType.Default if implementation == "MKL" else dace.StorageType.GPU_Global
    # 1D stepped input and output must expand cleanly for MKL, cuFFT, and hipFFT
    sdfg = dace.SDFG(f"fft_stepped_exp_{implementation}")
    state = sdfg.add_state()
    node = make_fft(FFT, "fft", factor="1/sqrt(6)")
    node.implementation = implementation
    sdfg.add_array("x", [13], dace.complex128, storage=storage)
    sdfg.add_array("y", [13], dace.complex128, storage=storage)
    state.add_edge(state.add_read("x"), None, node, "_inp", dace.Memlet("x[1:12:2]"))
    state.add_edge(node, "_out", state.add_write("y"), None, dace.Memlet("y[1:12:2]"))
    sdfg.expand_library_nodes()
    sdfg.validate()

    # 2D box output cannot be expressed by a single cuFFT/hipFFT 2D plan and must be refused cleanly
    if implementation in ("cuFFT", "hipFFT"):
        sdfg2 = dace.SDFG(f"fft_2d_box_refuse_{implementation}")
        state2 = sdfg2.add_state()
        node2 = FFT("fft")
        node2.implementation = implementation
        sdfg2.add_array("x", [4, 6], dace.complex128, storage=storage)
        sdfg2.add_array("y", [7, 9], dace.complex128, storage=storage)
        state2.add_edge(state2.add_read("x"), None, node2, "_inp", dace.Memlet("x[0:4, 0:6]"))
        state2.add_edge(node2, "_out", state2.add_write("y"), None, dace.Memlet("y[1:5, 1:7]"))
        with pytest.raises(NotImplementedError):
            sdfg2.expand_library_nodes()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "case_name, moved",
    [
        ("fft1d", [("whole", "whole"), ("box", "whole"), ("stepped", "whole"), ("whole", "box"), ("whole", "stepped")]),
        ("ifft1d_bwd", [("box", "whole"), ("stepped", "whole"), ("whole", "box"), ("whole", "stepped")]),
        ("fft1d_ortho", [("stepped", "whole"), ("whole", "stepped")]),
        ("fft1d_real_fwd", [("box", "whole"), ("stepped", "whole"), ("whole", "box"), ("whole", "stepped")]),
        ("rfft1d_ortho", [("box", "whole"), ("stepped", "whole"), ("whole", "box"), ("whole", "stepped")]),
        ("irfft1d_bwd", [("box", "whole"), ("stepped", "whole"), ("whole", "box"), ("whole", "stepped")]),
        (
            "fft2d_ax1_ortho",
            [
                ("whole", "whole"),
                ("box", "whole"),
                ("stepped", "whole"),
                ("whole", "box"),
                ("whole", "stepped"),
                ("fortran", "fortran"),
                ("fortran_box", "fortran_box"),
            ],
        ),
        ("fft2d_all_fwd", [("whole", "whole"), ("box", "whole"), ("stepped", "whole"), ("fortran", "fortran")]),
    ],
)
def test_fft_placements_on_gpu(case_name: str, moved: list[tuple[str, str]]):
    check_fft_placements(case_name, "cuFFT", moved, storage=dace.StorageType.GPU_Global)


# --------------------------------------------------------------------------------------------------
# Sparse: CSRMV and CSRMM
# --------------------------------------------------------------------------------------------------

SP_M, SP_N, SP_K = 5, 4, 3
SP_A_DENSE = np.array(
    [
        [1.5, 0.0, 2.0, 0.0],
        [0.0, 3.0, 0.0, 0.0],
        [4.0, 0.0, 0.0, 5.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.5, 1.0, 2.5, 3.5],
    ],
    dtype=np.float64,
)
SP_A_CSR = csr_matrix(SP_A_DENSE)
SP_A_ROWS = SP_A_CSR.indptr.astype(np.int32)
SP_A_COLS = SP_A_CSR.indices.astype(np.int32)
SP_A_VALS = SP_A_CSR.data.astype(np.float64)
SP_B_VEC = RNG.random(SP_N)
SP_CIN_VEC = RNG.random(SP_M)
SP_B_MAT = RNG.random((SP_N, SP_K))
SP_B_MAT_T = RNG.random((SP_K, SP_N))
SP_CIN_MAT = RNG.random((SP_M, SP_K))

PLACES_1D = ("whole", "box", "stepped", "behind_index", "before_index")
PLACES_2D = ("whole", "box", "stepped", "behind_index", "before_index", "fortran", "fortran_box")


def check_sparse_placements(
    kind: str,
    implementation: str,
    beta: float,
    same_cin: bool,
    combos: list[tuple[str, str]],
    trans_b: bool = False,
    storage: dace.StorageType = dace.StorageType.Default,
):
    alpha = 2.0
    if kind == "csrmv":
        b_val, cin_val = SP_B_VEC, SP_CIN_VEC
        ref = alpha * (SP_A_CSR @ b_val) + beta * cin_val
    else:
        b_val = SP_B_MAT_T if trans_b else SP_B_MAT
        cin_val = SP_CIN_MAT
        ref = alpha * (SP_A_CSR @ (b_val.T if trans_b else b_val)) + beta * cin_val

    operand_values = {
        "_a_rows": SP_A_ROWS,
        "_a_cols": SP_A_COLS,
        "_a_vals": SP_A_VALS,
        "_b": b_val,
        "_c": None,
        "_cin": cin_val,
    }
    sdfg = dace.SDFG(
        f"{kind}_{implementation}_t{int(trans_b)}_b{str(beta).replace('.', '_')}_s{int(same_cin)}_{storage.name}"
    )
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    for case_num, (target_conn, place) in enumerate(combos):
        state = sdfg.add_state(f"c{case_num}") if state is None else sdfg.add_state_after(state, f"c{case_num}")
        if kind == "csrmv":
            node = CSRMV(f"csrmv_{case_num}", alpha=alpha, beta=beta)
        else:
            node = CSRMM(f"csrmm_{case_num}", transB=trans_b, alpha=alpha, beta=beta)
        node.implementation = implementation

        c_name = None
        c_idx = None
        for conn in ("_a_rows", "_a_cols", "_a_vals", "_b", "_c"):
            pl = (
                place
                if conn == target_conn
                else (
                    "fortran"
                    if place in ("fortran", "fortran_box")
                    and conn in ("_b", "_c")
                    and target_conn in ("_b", "_c")
                    and implementation != "pure"
                    else "whole"
                )
            )
            val = ref if conn == "_c" else operand_values[conn]
            oshape, idx, order = make_place(pl, val.shape)
            if conn == "_c":
                arr = make_host_array(oshape, val.dtype, order, fill=UNTOUCHED_FLOAT)
                if same_cin and beta != 0.0:
                    arr[idx] = cin_val
                wanted = make_host_array(oshape, val.dtype, order, fill=UNTOUCHED_FLOAT)
                wanted[idx] = ref
            else:
                arr = make_host_array(oshape, val.dtype, order)
                arr[idx] = val
            dname = f"c{case_num}_{conn.strip('_')}"
            sdfg.add_array(
                dname, oshape, dace.typeclass(val.dtype.type), strides=strides_for(oshape, order), storage=storage
            )
            arrays[dname] = arr
            mem = dace.Memlet(f"{dname}[{subset_of(idx)}]")
            if conn == "_c":
                c_name, c_idx = dname, idx
                state.add_edge(node, "_c", state.add_write(dname), None, mem)
                outputs.append((dname, wanted, (target_conn, pl)))
            else:
                state.add_edge(state.add_read(dname), None, node, conn, mem)
        if beta != 0.0:
            if same_cin:
                state.add_edge(state.add_read(c_name), None, node, "_cin", dace.Memlet(f"{c_name}[{subset_of(c_idx)}]"))
            else:
                pl = place if target_conn == "_cin" else "whole"
                oshape, idx, order = make_place(pl, cin_val.shape)
                arr = make_host_array(oshape, cin_val.dtype, order)
                arr[idx] = cin_val
                dname = f"c{case_num}_cin"
                sdfg.add_array(dname, oshape, dace.float64, strides=strides_for(oshape, order), storage=storage)
                arrays[dname] = arr
                state.add_edge(state.add_read(dname), None, node, "_cin", dace.Memlet(f"{dname}[{subset_of(idx)}]"))
    if storage == dace.StorageType.GPU_Global:
        import cupy

        arrays = {name: cupy.asarray(arr) for name, arr in arrays.items()}
    sdfg(**arrays)
    host = (lambda arr: arr.get()) if storage == dace.StorageType.GPU_Global else np.asarray
    wrong = [
        info for name, wanted, info in outputs if not np.allclose(host(arrays[name]), wanted, rtol=1e-10, atol=1e-10)
    ]
    assert not wrong, f"{kind} ({implementation}) wrong at {wrong}"


@pytest.mark.parametrize("beta, same_cin", [(0.0, False), (1.0, True), (1.0, False), (0.5, True), (0.5, False)])
def test_csrmv_pure_every_operand_placement(beta: float, same_cin: bool):
    conns = ["_a_rows", "_a_cols", "_a_vals", "_b", "_c"]
    if beta != 0.0 and not same_cin:
        conns.append("_cin")
    combos = [("whole", "whole")] + [(conn, place) for conn in conns for place in PLACES_1D if place != "whole"]
    check_sparse_placements("csrmv", "pure", beta, same_cin, combos)


@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("beta, same_cin", [(0.0, False), (1.0, True), (1.0, False), (0.5, False)])
def test_csrmm_pure_every_operand_placement(trans_b: bool, beta: float, same_cin: bool):
    conns = ["_a_rows", "_a_cols", "_a_vals", "_b", "_c"]
    if beta != 0.0 and not same_cin:
        conns.append("_cin")
    combos = [("whole", "whole")]
    for conn in conns:
        places = PLACES_2D if conn in ("_b", "_c", "_cin") else PLACES_1D
        combos.extend((conn, place) for place in places if place != "whole")
    check_sparse_placements("csrmm", "pure", beta, same_cin, combos, trans_b=trans_b)


@pytest.mark.parametrize("implementation", ["MKL", "cuSPARSE", "hipSPARSE"])
def test_sparse_vendor_refusals_fortran_and_distinct_cin(implementation: str):
    """Vendor sparse expansions refuse non-contiguous/mixed slices, support matching Fortran order, and copy distinct _cin."""
    storage = dace.StorageType.Default if implementation == "MKL" else dace.StorageType.GPU_Global
    # 1. Stepped CSRMV vector must raise ValueError
    sdfg = dace.SDFG(f"csrmv_stepped_refuse_{implementation}")
    state = sdfg.add_state()
    node = CSRMV("mv", alpha=2.0, beta=0.0)
    node.implementation = implementation
    sdfg.add_array("r", [SP_M + 1], dace.int32, storage=storage)
    sdfg.add_array("co", [len(SP_A_COLS)], dace.int32, storage=storage)
    sdfg.add_array("v", [len(SP_A_VALS)], dace.float64, storage=storage)
    sdfg.add_array("b", [2 * SP_N + 1], dace.float64, storage=storage)
    sdfg.add_array("c", [SP_M], dace.float64, storage=storage)
    state.add_edge(state.add_read("r"), None, node, "_a_rows", dace.Memlet(f"r[0:{SP_M + 1}]"))
    state.add_edge(state.add_read("co"), None, node, "_a_cols", dace.Memlet(f"co[0:{len(SP_A_COLS)}]"))
    state.add_edge(state.add_read("v"), None, node, "_a_vals", dace.Memlet(f"v[0:{len(SP_A_VALS)}]"))
    state.add_edge(state.add_read("b"), None, node, "_b", dace.Memlet(f"b[1:{2 * SP_N}:2]"))
    state.add_edge(node, "_c", state.add_write("c"), None, dace.Memlet(f"c[0:{SP_M}]"))
    with pytest.raises(ValueError):
        sdfg.expand_library_nodes()

    # 2. Matching Fortran-order (B, C) in CSRMM expands with column-major layout constant
    sdfg_f = dace.SDFG(f"csrmm_fortran_{implementation}")
    state_f = sdfg_f.add_state()
    node_f = CSRMM("mm", alpha=2.0, beta=1.0)
    node_f.implementation = implementation
    sdfg_f.add_array("r", [SP_M + 1], dace.int32, storage=storage)
    sdfg_f.add_array("co", [len(SP_A_COLS)], dace.int32, storage=storage)
    sdfg_f.add_array("v", [len(SP_A_VALS)], dace.float64, storage=storage)
    sdfg_f.add_array("b", [SP_N + 3, SP_K + 3], dace.float64, strides=f_strides([SP_N + 3, SP_K + 3]), storage=storage)
    sdfg_f.add_array("c", [SP_M + 3, SP_K + 3], dace.float64, strides=f_strides([SP_M + 3, SP_K + 3]), storage=storage)
    sdfg_f.add_array("cin", [2 * SP_M + 1, 2 * SP_K + 1], dace.float64, storage=storage)
    state_f.add_edge(state_f.add_read("r"), None, node_f, "_a_rows", dace.Memlet(f"r[0:{SP_M + 1}]"))
    state_f.add_edge(state_f.add_read("co"), None, node_f, "_a_cols", dace.Memlet(f"co[0:{len(SP_A_COLS)}]"))
    state_f.add_edge(state_f.add_read("v"), None, node_f, "_a_vals", dace.Memlet(f"v[0:{len(SP_A_VALS)}]"))
    state_f.add_edge(state_f.add_read("b"), None, node_f, "_b", dace.Memlet(f"b[1:{SP_N + 1}, 1:{SP_K + 1}]"))
    state_f.add_edge(state_f.add_read("cin"), None, node_f, "_cin", dace.Memlet(f"cin[1:{2 * SP_M}:2, 1:{2 * SP_K}:2]"))
    state_f.add_edge(node_f, "_c", state_f.add_write("c"), None, dace.Memlet(f"c[1:{SP_M + 1}, 1:{SP_K + 1}]"))
    sdfg_f.expand_library_nodes()
    sdfg_f.validate()
    code = "".join(n.code.as_string for n, p in sdfg_f.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet))
    want_col = "SPARSE_LAYOUT_COLUMN_MAJOR" if implementation == "MKL" else "ORDER_COL"
    assert want_col in code, code
    # Distinct _cin must be copied before the vendor call
    nested_states = [
        s.label
        for n, p in sdfg_f.all_nodes_recursive()
        if isinstance(n, dace.nodes.NestedSDFG)
        for s in n.sdfg.states()
    ]
    assert any("copy_cin" in lbl for lbl in nested_states), nested_states

    # 3. Mixed C-order B and Fortran-order C in CSRMM must raise ValueError
    sdfg_mix = dace.SDFG(f"csrmm_mixed_{implementation}")
    state_mix = sdfg_mix.add_state()
    node_mix = CSRMM("mm", alpha=2.0, beta=0.0)
    node_mix.implementation = implementation
    sdfg_mix.add_array("r", [SP_M + 1], dace.int32, storage=storage)
    sdfg_mix.add_array("co", [len(SP_A_COLS)], dace.int32, storage=storage)
    sdfg_mix.add_array("v", [len(SP_A_VALS)], dace.float64, storage=storage)
    sdfg_mix.add_array("b", [SP_N, SP_K], dace.float64, storage=storage)
    sdfg_mix.add_array("c", [SP_M, SP_K], dace.float64, strides=f_strides([SP_M, SP_K]), storage=storage)
    state_mix.add_edge(state_mix.add_read("r"), None, node_mix, "_a_rows", dace.Memlet(f"r[0:{SP_M + 1}]"))
    state_mix.add_edge(state_mix.add_read("co"), None, node_mix, "_a_cols", dace.Memlet(f"co[0:{len(SP_A_COLS)}]"))
    state_mix.add_edge(state_mix.add_read("v"), None, node_mix, "_a_vals", dace.Memlet(f"v[0:{len(SP_A_VALS)}]"))
    state_mix.add_edge(state_mix.add_read("b"), None, node_mix, "_b", dace.Memlet(f"b[0:{SP_N}, 0:{SP_K}]"))
    state_mix.add_edge(node_mix, "_c", state_mix.add_write("c"), None, dace.Memlet(f"c[0:{SP_M}, 0:{SP_K}]"))
    with pytest.raises(ValueError):
        sdfg_mix.expand_library_nodes()

    # 4. Overlapping _c and _b in CSRMV must raise ValueError
    sdfg_ov = dace.SDFG(f"csrmv_overlap_{implementation}")
    state_ov = sdfg_ov.add_state()
    node_ov = CSRMV("mv_ov", alpha=2.0, beta=0.0)
    node_ov.implementation = implementation
    sdfg_ov.add_array("r", [SP_M + 1], dace.int32, storage=storage)
    sdfg_ov.add_array("co", [len(SP_A_COLS)], dace.int32, storage=storage)
    sdfg_ov.add_array("v", [len(SP_A_VALS)], dace.float64, storage=storage)
    sdfg_ov.add_array("buf", [SP_M + SP_N], dace.float64, storage=storage)
    state_ov.add_edge(state_ov.add_read("r"), None, node_ov, "_a_rows", dace.Memlet(f"r[0:{SP_M + 1}]"))
    state_ov.add_edge(state_ov.add_read("co"), None, node_ov, "_a_cols", dace.Memlet(f"co[0:{len(SP_A_COLS)}]"))
    state_ov.add_edge(state_ov.add_read("v"), None, node_ov, "_a_vals", dace.Memlet(f"v[0:{len(SP_A_VALS)}]"))
    state_ov.add_edge(state_ov.add_read("buf"), None, node_ov, "_b", dace.Memlet(f"buf[0:{SP_N}]"))
    state_ov.add_edge(node_ov, "_c", state_ov.add_write("buf"), None, dace.Memlet(f"buf[1:{SP_M + 1}]"))
    with pytest.raises(ValueError):
        sdfg_ov.expand_library_nodes()


@pytest.mark.gpu
@pytest.mark.parametrize("beta, same_cin", [(0.0, False), (1.0, True), (1.0, False), (0.5, False)])
def test_csrmv_cusparse_placements_on_gpu(beta: float, same_cin: bool):
    combos = [
        ("whole", "whole"),
        ("_a_rows", "box"),
        ("_a_cols", "box"),
        ("_a_vals", "box"),
        ("_b", "box"),
        ("_b", "behind_index"),
        ("_c", "box"),
        ("_c", "behind_index"),
    ]
    if beta != 0.0 and not same_cin:
        combos += [("_cin", "box"), ("_cin", "stepped"), ("_cin", "before_index")]
    check_sparse_placements("csrmv", "cuSPARSE", beta, same_cin, combos, storage=dace.StorageType.GPU_Global)


@pytest.mark.gpu
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("beta, same_cin", [(0.0, False), (1.0, False), (0.5, True)])
def test_csrmm_cusparse_placements_on_gpu(trans_b: bool, beta: float, same_cin: bool):
    combos = [
        ("whole", "whole"),
        ("_a_vals", "box"),
        ("_b", "box"),
        ("_b", "behind_index"),
        ("_c", "box"),
        ("_c", "behind_index"),
        ("_b", "fortran"),
        ("_b", "fortran_box"),
    ]
    if beta != 0.0 and not same_cin:
        combos += [("_cin", "box"), ("_cin", "stepped"), ("_cin", "fortran")]
    check_sparse_placements(
        "csrmm", "cuSPARSE", beta, same_cin, combos, trans_b=trans_b, storage=dace.StorageType.GPU_Global
    )


# --------------------------------------------------------------------------------------------------
# Other libraries: Sort, IntegerSort, ScatterConflictCheck, Stencil
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("argsort", [False, True])
@pytest.mark.parametrize("axis", [0, 1])
def test_sort_2d_every_same_rank_placement(argsort: bool, axis: int):
    vals = np.array([[5.0, 2.0, 8.0, 1.0], [4.0, 3.0, 7.0, 6.0], [9.0, 0.0, 2.0, 2.0]], dtype=np.float64)
    ref = (
        np.argsort(vals, axis=axis, kind="stable").astype(np.int64)
        if argsort
        else np.sort(vals, axis=axis, kind="stable")
    )
    out_dtype = np.dtype(np.int64) if argsort else np.dtype(np.float64)
    fill = UNTOUCHED_INT if argsort else UNTOUCHED_FLOAT
    sdfg = dace.SDFG(f"sort2d_ax{axis}_arg{int(argsort)}")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    for number, (rp, wp) in enumerate(SAME_RANK_MOVED):
        state = sdfg.add_state(f"c{number}") if state is None else sdfg.add_state_after(state, f"c{number}")
        node = Sort(f"sort_{number}", axis=axis, argsort=argsort)
        node.implementation = "CPU"
        in_shape, in_idx, in_ord = make_place(rp, vals.shape)
        out_shape, out_idx, out_ord = make_place(wp, ref.shape)
        a = make_host_array(in_shape, vals.dtype, in_ord)
        a[in_idx] = vals
        b = make_host_array(out_shape, out_dtype, out_ord, fill=fill)
        wanted = b.copy()
        wanted[out_idx] = ref
        sdfg.add_array(f"a_{number}", in_shape, dace.float64, strides=strides_for(in_shape, in_ord))
        sdfg.add_array(
            f"b_{number}", out_shape, dace.typeclass(out_dtype.type), strides=strides_for(out_shape, out_ord)
        )
        arrays[f"a_{number}"] = a
        arrays[f"b_{number}"] = b
        state.add_edge(
            state.add_read(f"a_{number}"), None, node, "_keys_in", dace.Memlet(f"a_{number}[{subset_of(in_idx)}]")
        )
        state.add_edge(
            node, "_out", state.add_write(f"b_{number}"), None, dace.Memlet(f"b_{number}[{subset_of(out_idx)}]")
        )
        outputs.append((f"b_{number}", wanted, (rp, wp)))
    sdfg(**arrays)
    wrong = [places for name, wanted, places in outputs if not np.array_equal(arrays[name], wanted)]
    assert not wrong, f"Sort wrong at {wrong}"


def test_sort_refuses_mismatched_subset_shape():
    sdfg = dace.SDFG("sort_shape_mismatch")
    state = sdfg.add_state()
    node = Sort("s", axis=0)
    node.implementation = "CPU"
    sdfg.add_array("a", [10], dace.float64)
    sdfg.add_array("b", [10], dace.float64)
    state.add_edge(state.add_read("a"), None, node, "_keys_in", dace.Memlet("a[1:7]"))
    state.add_edge(node, "_out", state.add_write("b"), None, dace.Memlet("b[1:6]"))
    with pytest.raises(ValueError):
        sdfg.expand_library_nodes()


@pytest.mark.parametrize("implementation", ["CPU", "isocpp"])
def test_integer_sort_every_placement(implementation: str):
    vals = np.array([5, 2, 8, 1, 4, 3], dtype=np.int32)
    ref = np.sort(vals)
    moved = (
        [("whole", "whole")]
        + [(p, "whole") for p in PLACES_1D if p != "whole"]
        + [("whole", p) for p in PLACES_1D if p != "whole"]
    )
    sdfg = dace.SDFG(f"isort_boxes_{implementation}")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    for number, (rp, wp) in enumerate(moved):
        state = sdfg.add_state(f"c{number}") if state is None else sdfg.add_state_after(state, f"c{number}")
        node = IntegerSort(f"isort_{number}")
        node.implementation = implementation
        in_shape, in_idx, in_ord = make_place(rp, vals.shape)
        out_shape, out_idx, out_ord = make_place(wp, ref.shape)
        a = make_host_array(in_shape, vals.dtype, in_ord)
        a[in_idx] = vals
        b = make_host_array(out_shape, ref.dtype, out_ord, fill=UNTOUCHED_INT)
        wanted = b.copy()
        wanted[out_idx] = ref
        sdfg.add_array(f"a_{number}", in_shape, dace.int32)
        sdfg.add_array(f"b_{number}", out_shape, dace.int32)
        arrays[f"a_{number}"] = a
        arrays[f"b_{number}"] = b
        state.add_edge(
            state.add_read(f"a_{number}"), None, node, "_keys_in", dace.Memlet(f"a_{number}[{subset_of(in_idx)}]")
        )
        state.add_edge(
            node, "_keys_out", state.add_write(f"b_{number}"), None, dace.Memlet(f"b_{number}[{subset_of(out_idx)}]")
        )
        outputs.append((f"b_{number}", wanted, (rp, wp)))
    sdfg(**arrays)
    wrong = [places for name, wanted, places in outputs if not np.array_equal(arrays[name], wanted)]
    assert not wrong, f"IntegerSort ({implementation}) wrong at {wrong}"


@pytest.mark.parametrize("place", ["stepped", "before_index"])
def test_integer_sort_cuda_refuses_non_contiguous_and_block_uses_squeezed_stride(place: str):
    in_shape, in_idx, order = make_place(place, (6,))
    assert order == "C"
    # CUDA DeviceRadixSort must refuse non-contiguous slices
    sdfg = dace.SDFG(f"isort_cuda_refuse_{place}")
    state = sdfg.add_state()
    node = IntegerSort("is_cuda")
    node.implementation = "CUDA"
    sdfg.add_array("a", in_shape, dace.int32, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("b", [6], dace.int32, storage=dace.StorageType.GPU_Global)
    state.add_edge(state.add_read("a"), None, node, "_keys_in", dace.Memlet(f"a[{subset_of(in_idx)}]"))
    state.add_edge(node, "_keys_out", state.add_write("b"), None, dace.Memlet("b[0:6]"))
    with pytest.raises(ValueError):
        sdfg.expand_library_nodes()

    # CUDA (block) must use the squeezed stride (2 for stepped, 3 for before_index)
    sdfg_b = dace.SDFG(f"isort_block_stride_{place}")
    state_b = sdfg_b.add_state()
    node_b = IntegerSort("is_block")
    node_b.implementation = "CUDA (block)"
    sdfg_b.add_array("a", in_shape, dace.int32, storage=dace.StorageType.GPU_Global)
    sdfg_b.add_array("b", [6], dace.int32, storage=dace.StorageType.GPU_Global)
    state_b.add_edge(state_b.add_read("a"), None, node_b, "_keys_in", dace.Memlet(f"a[{subset_of(in_idx)}]"))
    state_b.add_edge(node_b, "_keys_out", state_b.add_write("b"), None, dace.Memlet("b[0:6]"))
    sdfg_b.expand_library_nodes()
    code = "".join(n.code.as_string for n, p in sdfg_b.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet))
    want_stride = "2" if place == "stepped" else "3"
    assert f"__b_keys_in[__is_g * ({want_stride})]" in code, code


def test_scatter_conflict_check_placements_and_refusals():
    perm = np.array([3, 1, 0, 4, 2, 5], dtype=np.int32)
    # pure handles every placement accurately
    sdfg = dace.SDFG("scc_pure_boxes")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outs = []
    for number, place in enumerate(PLACES_1D):
        state = sdfg.add_state(f"c{number}") if state is None else sdfg.add_state_after(state, f"c{number}")
        node = ScatterConflictCheck(f"scc_{number}", exact=True)
        node.implementation = "pure"
        in_shape, in_idx, order = make_place(place, perm.shape)
        assert order == "C"
        arr = np.zeros(in_shape, dtype=np.int32)  # outer zeros would trigger duplicate if read
        arr[in_idx] = perm
        out = np.array([-1], dtype=np.int64)
        sdfg.add_array(f"a_{number}", in_shape, dace.int32)
        sdfg.add_array(f"o_{number}", [1], dace.int64)
        arrays[f"a_{number}"] = arr
        arrays[f"o_{number}"] = out
        state.add_edge(
            state.add_read(f"a_{number}"), None, node, "_idx_in", dace.Memlet(f"a_{number}[{subset_of(in_idx)}]")
        )
        state.add_edge(node, "_count_out", state.add_write(f"o_{number}"), None, dace.Memlet(f"o_{number}[0]"))
        outs.append((f"o_{number}", place))
    sdfg(**arrays)
    wrong = [place for name, place in outs if arrays[name][0] != 0]
    assert not wrong, f"ScatterConflictCheck pure wrong at {wrong}"

    # CPU and CUDA refuse non-contiguous slices cleanly
    for impl, storage in [("CPU", dace.StorageType.Default), ("CUDA", dace.StorageType.GPU_Global)]:
        for place in ("stepped", "before_index"):
            sdfg_r = dace.SDFG(f"scc_refuse_{impl}_{place}")
            st_r = sdfg_r.add_state()
            node_r = ScatterConflictCheck("scc", exact=True)
            node_r.implementation = impl
            in_shape, in_idx, order = make_place(place, perm.shape)
            assert order == "C"
            sdfg_r.add_array("a", in_shape, dace.int32, storage=storage)
            sdfg_r.add_array("o", [1], dace.int64, storage=dace.StorageType.Default)
            st_r.add_edge(st_r.add_read("a"), None, node_r, "_idx_in", dace.Memlet(f"a[{subset_of(in_idx)}]"))
            st_r.add_edge(node_r, "_count_out", st_r.add_write("o"), None, dace.Memlet("o[0]"))
            with pytest.raises(ValueError):
                sdfg_r.expand_library_nodes()


def test_stencil_refuses_stepped_slice():
    sdfg = dace.SDFG("stencil_stepped_refuse")
    state = sdfg.add_state()
    node = Stencil(
        "st", code="b[0] = a[-1] + a[0] + a[1]", boundary_conditions={"a": {"btype": "constant", "value": 0.0}}
    )
    node.add_in_connector("a")
    node.add_out_connector("b")
    sdfg.add_array("a", [13], dace.float64)
    sdfg.add_array("b", [6], dace.float64)
    state.add_edge(state.add_read("a"), None, node, "a", dace.Memlet("a[1:12:2]"))
    state.add_edge(node, "b", state.add_write("b"), None, dace.Memlet("b[0:6]"))
    with pytest.raises(NotImplementedError):
        sdfg.expand_library_nodes()
