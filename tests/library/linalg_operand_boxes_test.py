# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Dense linear algebra (``LU``, ``LUSolve``, ``Solve``, ``Eigh``) and direct LAPACK (``Getrf``, ``Getrs``, ``Syevd``)
library nodes over sliced operands against NumPy / SciPy: boxes in larger arrays, stepped slices, slices behind or
before an indexed dimension, and Fortran order (packed, boxed, stepped).

Every valid placement computes the exact reference result without touching margins; every unsupported direct-LAPACK
layout is refused cleanly during validation or expansion rather than silently corrupting memory.
"""

import re

import numpy as np
import pytest

import dace
from dace.libraries.lapack import Getrf, Getrs, Syevd
from dace.libraries.linalg import LU, Eigh, LUSolve, Solve

RNG = np.random.default_rng(0)
UNTOUCHED_FLOAT = -7.0
UNTOUCHED_COMPLEX = -7.0 - 3.0j
UNTOUCHED_INT = -7

PLACES_1D = ("whole", "box", "stepped", "behind_index", "before_index")
PLACES_2D = ("whole", "box", "stepped", "behind_index", "before_index", "fortran", "fortran_box", "fortran_stepped")
CONTIG_1D = ("whole", "box", "behind_index")
NONCONTIG_1D = ("stepped", "before_index")
ROW_2D = ("whole", "box", "behind_index")
COL_2D = ("fortran", "fortran_box")
NONCONTIG_2D = ("stepped", "before_index", "fortran_stepped")


def ref_lu_factor(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Partial-pivoting LU factorization matching ``scipy.linalg.lu_factor`` (0-based pivots)."""
    lu = np.array(mat, copy=True)
    rows, cols = lu.shape
    k = min(rows, cols)
    piv = np.empty(k, dtype=np.int32)
    for j in range(k):
        pivot = j + int(np.argmax(np.abs(lu[j:rows, j])))
        piv[j] = pivot
        if pivot != j:
            lu[[j, pivot], :] = lu[[pivot, j], :]
        if j + 1 < rows:
            lu[j + 1 : rows, j] /= lu[j, j]
            if j + 1 < cols:
                lu[j + 1 : rows, j + 1 : cols] -= np.outer(lu[j + 1 : rows, j], lu[j, j + 1 : cols])
    return lu, piv


def ref_lu_solve(mat_a: np.ndarray, rhs: np.ndarray, trans: int = 0) -> np.ndarray:
    """Reference solution of ``op(mat_a) x = rhs`` for ``trans`` in ``{0, 1, 2}``."""
    op_a = mat_a if trans == 0 else (mat_a.T if trans == 1 else mat_a.conj().T)
    return np.linalg.solve(op_a, rhs)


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


def strides_for(shape: list[int], order: str) -> list[int]:
    return f_strides(shape) if order == "F" else c_strides(shape)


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


def untouched_fill(dtype: np.dtype):
    if np.issubdtype(dtype, np.complexfloating):
        return UNTOUCHED_COMPLEX
    if np.issubdtype(dtype, np.integer):
        return UNTOUCHED_INT
    return UNTOUCHED_FLOAT


def well_conditioned(n: int, complex_val: bool = False, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((n, n))
    if complex_val:
        mat = mat + 1j * rng.standard_normal((n, n))
        return (mat + n * np.eye(n)).astype(np.complex128)
    return (mat + n * np.eye(n)).astype(np.float64)


def hermitian_matrix(n: int, uplo: str = "L", complex_val: bool = False, seed: int = 7) -> np.ndarray:
    """Hermitian matrix with garbage in the triangle ``uplo`` does not read."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((n, n))
    if complex_val:
        mat = mat + 1j * rng.standard_normal((n, n))
    herm = (mat + np.conj(mat.T)).astype(np.complex128 if complex_val else np.float64)
    if uplo == "L":
        herm[np.triu_indices(n, 1)] = 1e3
    else:
        herm[np.tril_indices(n, -1)] = 1e3
    return herm


def full_hermitian(mat: np.ndarray, uplo: str) -> np.ndarray:
    tri = np.tril(mat) if uplo == "L" else np.triu(mat)
    diag = np.real(np.diagonal(tri))
    full = tri + np.conj(tri.T)
    np.fill_diagonal(full, diag)
    return full


def assert_eigh_correct(mat: np.ndarray, evals: np.ndarray, evecs: np.ndarray, uplo: str, tol: float = 1e-10) -> None:
    scale = float(np.abs(full_hermitian(mat, uplo)).max())
    np.testing.assert_allclose(evals, np.linalg.eigvalsh(mat, UPLO=uplo), rtol=tol, atol=tol * scale)
    full = full_hermitian(mat, uplo)
    np.testing.assert_allclose(full @ evecs, evecs * evals[None, :], rtol=tol, atol=tol * scale)
    np.testing.assert_allclose(np.conj(evecs.T) @ evecs, np.eye(mat.shape[0]), rtol=tol, atol=tol)


def assert_margins_untouched(arr: np.ndarray, index: tuple, fill) -> None:
    mask = np.ones(arr.shape, dtype=bool)
    mask[index] = False
    np.testing.assert_array_equal(arr[mask], fill)


def to_device_if_needed(arrays: dict[str, np.ndarray], storage: dace.StorageType) -> dict:
    if storage != dace.StorageType.GPU_Global:
        return arrays
    import cupy

    return {name: cupy.asarray(arr) for name, arr in arrays.items()}


def to_host_if_needed(arr, storage: dace.StorageType) -> np.ndarray:
    if storage != dace.StorageType.GPU_Global:
        return np.asarray(arr)
    return arr.get()


def add_operand_array(
    sdfg: dace.SDFG,
    name: str,
    shape: list[int],
    dtype: np.dtype,
    order: str,
    storage: dace.StorageType,
) -> None:
    sdfg.add_array(
        name,
        shape,
        dace.typeclass(dtype.type),
        strides=strides_for(shape, order),
        storage=storage,
    )


# --------------------------------------------------------------------------------------------------
# 1. LU (scipy.linalg.lu_factor)
# --------------------------------------------------------------------------------------------------


def build_lu_sdfg(
    shape: tuple[int, int],
    implementation: str,
    combos: list[tuple[str, str]],
    storage: dace.StorageType = dace.StorageType.Default,
) -> tuple[dace.SDFG, dict[str, np.ndarray], list[tuple]]:
    rng = np.random.default_rng(shape[0] * 10 + shape[1])
    mat_a = rng.standard_normal(shape).astype(np.float64)
    if shape[0] == shape[1]:
        mat_a = mat_a + shape[0] * np.eye(shape[0])
    ref_lu, ref_piv = ref_lu_factor(mat_a)

    sdfg = dace.SDFG(f"lu_boxes_{shape[0]}x{shape[1]}_{implementation}_{storage.name}")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    for num, (target_conn, place) in enumerate(combos):
        state = sdfg.add_state(f"c{num}") if state is None else sdfg.add_state_after(state, f"c{num}")
        node = LU(f"lu_{num}")
        node.implementation = implementation
        specs = {"_a": (mat_a, False), "_lu": (ref_lu, True), "_piv": (ref_piv, True)}
        names_and_idx = {}
        for conn, (val, is_out) in specs.items():
            pl = place if conn == target_conn else "whole"
            oshape, idx, order = make_place(pl, val.shape)
            dname = f"c{num}_{conn.strip('_')}"
            add_operand_array(sdfg, dname, oshape, val.dtype, order, storage)
            if is_out:
                fill = untouched_fill(val.dtype)
                arr = make_host_array(oshape, val.dtype, order, fill=fill)
                wanted = arr.copy()
                wanted[idx] = val
                arrays[dname] = arr
                state.add_edge(node, conn, state.add_write(dname), None, dace.Memlet(f"{dname}[{subset_of(idx)}]"))
                names_and_idx[conn] = (dname, wanted)
            else:
                arr = make_host_array(oshape, val.dtype, order)
                arr[idx] = val
                arrays[dname] = arr
                state.add_edge(state.add_read(dname), None, node, conn, dace.Memlet(f"{dname}[{subset_of(idx)}]"))
        outputs.append((names_and_idx["_lu"], names_and_idx["_piv"], (target_conn, place)))
    return sdfg, arrays, outputs


def run_lu_cases(
    shape: tuple[int, int],
    implementation: str,
    combos: list[tuple[str, str]],
    storage: dace.StorageType = dace.StorageType.Default,
) -> None:
    sdfg, arrays, outputs = build_lu_sdfg(shape, implementation, combos, storage=storage)
    dev_arrays = to_device_if_needed(arrays, storage)
    sdfg(**dev_arrays)
    wrong = []
    for (lu_name, want_lu), (piv_name, want_piv), tag in outputs:
        got_lu = to_host_if_needed(dev_arrays[lu_name], storage)
        got_piv = to_host_if_needed(dev_arrays[piv_name], storage)
        if not np.allclose(got_lu, want_lu, rtol=1e-12, atol=1e-12) or not np.array_equal(got_piv, want_piv):
            wrong.append(tag)
    assert not wrong, f"LU {shape} ({implementation}) wrong at {wrong}"


LU_COMBOS = (
    [("whole", "whole")]
    + [("_a", pl) for pl in PLACES_2D if pl != "whole"]
    + [("_lu", pl) for pl in PLACES_2D if pl != "whole"]
    + [("_piv", pl) for pl in PLACES_1D if pl != "whole"]
)
LU_RECT_PURE_COMBOS = [
    ("whole", "whole"),
    ("_a", "stepped"),
    ("_a", "fortran_stepped"),
    ("_lu", "stepped"),
    ("_lu", "before_index"),
    ("_lu", "fortran_box"),
    ("_piv", "stepped"),
    ("_piv", "before_index"),
]


@pytest.mark.parametrize("shape", [(5, 5), (6, 4), (4, 6)], ids=["5x5", "6x4", "4x6"])
@pytest.mark.parametrize("implementation", ["pure", pytest.param("OpenBLAS", marks=pytest.mark.lapack)])
def test_lu_every_placement(shape: tuple[int, int], implementation: str):
    combos = LU_RECT_PURE_COMBOS if implementation == "pure" and shape != (5, 5) else LU_COMBOS
    run_lu_cases(shape, implementation, combos)


@pytest.mark.parametrize("implementation", ["MKL", "cuSolverDn", "hipSolverDn"])
def test_lu_vendor_expansion_every_placement(implementation: str):
    storage = dace.StorageType.Default if implementation == "MKL" else dace.StorageType.GPU_Global
    for shape in ((5, 5), (6, 4), (4, 6)):
        sdfg, unused_arrays, unused_outputs = build_lu_sdfg(shape, implementation, LU_COMBOS, storage=storage)
        sdfg.expand_library_nodes()
        sdfg.validate()


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(5, 5), (6, 4), (4, 6)], ids=["5x5", "6x4", "4x6"])
def test_lu_cusolver_every_placement_on_gpu(shape: tuple[int, int]):
    run_lu_cases(shape, "cuSolverDn", LU_COMBOS, storage=dace.StorageType.GPU_Global)


# --------------------------------------------------------------------------------------------------
# 2. LUSolve (scipy.linalg.lu_solve)
# --------------------------------------------------------------------------------------------------


def build_lu_solve_sdfg(
    rhs_cols: int | None,
    trans: int,
    implementation: str,
    combos: list[tuple[str, str]],
    complex_val: bool = False,
    storage: dace.StorageType = dace.StorageType.Default,
) -> tuple[dace.SDFG, dict[str, np.ndarray], list[tuple]]:
    n = 5
    mat_a = well_conditioned(n, complex_val=complex_val, seed=2 + trans)
    lu_val, piv_val = ref_lu_factor(mat_a)
    rng = np.random.default_rng(20 + trans + (rhs_cols or 0))
    b_shape = (n,) if rhs_cols is None else (n, rhs_cols)
    b_val = rng.standard_normal(b_shape)
    if complex_val:
        b_val = (b_val + 1j * rng.standard_normal(b_shape)).astype(np.complex128)
    else:
        b_val = b_val.astype(np.float64)
    ref_x = ref_lu_solve(mat_a, b_val, trans=trans)

    tag = f"{'1d' if rhs_cols is None else f'2d_{rhs_cols}'}_t{trans}_{'c' if complex_val else 'r'}"
    sdfg = dace.SDFG(f"lusolve_boxes_{tag}_{implementation}_{storage.name}")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    for num, (target_conn, place) in enumerate(combos):
        state = sdfg.add_state(f"c{num}") if state is None else sdfg.add_state_after(state, f"c{num}")
        node = LUSolve(f"lusolve_{num}", trans=trans)
        node.implementation = implementation
        specs = {"_lu": (lu_val, False), "_piv": (piv_val, False), "_b": (b_val, False), "_x": (ref_x, True)}
        for conn, (val, is_out) in specs.items():
            pl = place if conn == target_conn else "whole"
            oshape, idx, order = make_place(pl, val.shape)
            dname = f"c{num}_{conn.strip('_')}"
            add_operand_array(sdfg, dname, oshape, val.dtype, order, storage)
            if is_out:
                fill = untouched_fill(val.dtype)
                arr = make_host_array(oshape, val.dtype, order, fill=fill)
                wanted = arr.copy()
                wanted[idx] = val
                arrays[dname] = arr
                state.add_edge(node, conn, state.add_write(dname), None, dace.Memlet(f"{dname}[{subset_of(idx)}]"))
                outputs.append((dname, wanted, (target_conn, place)))
            else:
                arr = make_host_array(oshape, val.dtype, order)
                arr[idx] = val
                arrays[dname] = arr
                state.add_edge(state.add_read(dname), None, node, conn, dace.Memlet(f"{dname}[{subset_of(idx)}]"))
    return sdfg, arrays, outputs


def lu_solve_combos(rhs_cols: int | None) -> list[tuple[str, str]]:
    rhs_places = PLACES_1D if rhs_cols is None else PLACES_2D
    return (
        [("whole", "whole")]
        + [("_lu", pl) for pl in PLACES_2D if pl != "whole"]
        + [("_piv", pl) for pl in PLACES_1D if pl != "whole"]
        + [("_b", pl) for pl in rhs_places if pl != "whole"]
        + [("_x", pl) for pl in rhs_places if pl != "whole"]
    )


def run_lu_solve_cases(
    rhs_cols: int | None,
    trans: int,
    implementation: str,
    complex_val: bool = False,
    storage: dace.StorageType = dace.StorageType.Default,
    combos: list[tuple[str, str]] | None = None,
) -> None:
    if combos is None:
        combos = lu_solve_combos(rhs_cols)
    sdfg, arrays, outputs = build_lu_solve_sdfg(
        rhs_cols, trans, implementation, combos, complex_val=complex_val, storage=storage
    )
    dev_arrays = to_device_if_needed(arrays, storage)
    sdfg(**dev_arrays)
    wrong = [
        tag
        for dname, wanted, tag in outputs
        if not np.allclose(to_host_if_needed(dev_arrays[dname], storage), wanted, rtol=1e-10, atol=1e-10)
    ]
    assert not wrong, f"LUSolve (rhs={rhs_cols}, trans={trans}, {implementation}) wrong at {wrong}"


LUSOLVE_TRANS_PURE_COMBOS = [
    ("whole", "whole"),
    ("_lu", "stepped"),
    ("_lu", "fortran_stepped"),
    ("_piv", "stepped"),
    ("_piv", "before_index"),
    ("_b", "before_index"),
    ("_b", "fortran_box"),
    ("_x", "stepped"),
    ("_x", "fortran_stepped"),
]


@pytest.mark.parametrize(
    "rhs_cols, trans, complex_val",
    [(None, 0, False), (3, 0, False), (3, 1, False), (3, 2, True)],
    ids=["vec_t0", "mat_t0", "mat_t1", "mat_t2_c128"],
)
@pytest.mark.parametrize("implementation", ["pure", pytest.param("OpenBLAS", marks=pytest.mark.lapack)])
def test_lu_solve_every_placement(rhs_cols: int | None, trans: int, complex_val: bool, implementation: str):
    combos = LUSOLVE_TRANS_PURE_COMBOS if implementation == "pure" and trans != 0 else None
    run_lu_solve_cases(rhs_cols, trans, implementation, complex_val=complex_val, combos=combos)


@pytest.mark.parametrize("implementation", ["MKL", "cuSolverDn", "hipSolverDn"])
@pytest.mark.parametrize("rhs_cols, trans, complex_val", [(None, 0, False), (3, 1, False), (3, 2, True)])
def test_lu_solve_vendor_expansion_every_placement(
    implementation: str, rhs_cols: int | None, trans: int, complex_val: bool
):
    storage = dace.StorageType.Default if implementation == "MKL" else dace.StorageType.GPU_Global
    sdfg, unused_arrays, unused_outputs = build_lu_solve_sdfg(
        rhs_cols, trans, implementation, lu_solve_combos(rhs_cols), complex_val=complex_val, storage=storage
    )
    sdfg.expand_library_nodes()
    sdfg.validate()


@pytest.mark.gpu
@pytest.mark.parametrize("rhs_cols, trans, complex_val", [(None, 0, False), (3, 0, False), (3, 1, False), (3, 2, True)])
def test_lu_solve_cusolver_every_placement_on_gpu(rhs_cols: int | None, trans: int, complex_val: bool):
    run_lu_solve_cases(rhs_cols, trans, "cuSolverDn", complex_val=complex_val, storage=dace.StorageType.GPU_Global)


# --------------------------------------------------------------------------------------------------
# 3. Solve (numpy.linalg.solve: gesv / getrf + getrs)
# --------------------------------------------------------------------------------------------------


def build_solve_sdfg(
    rhs_cols: int | None,
    implementation: str,
    combos: list[tuple[str, str]],
    storage: dace.StorageType = dace.StorageType.Default,
) -> tuple[dace.SDFG, dict[str, np.ndarray], list[tuple]]:
    n = 5
    mat_a = well_conditioned(n, complex_val=False, seed=31)
    rng = np.random.default_rng(32 + (rhs_cols or 0))
    b_shape = (n,) if rhs_cols is None else (n, rhs_cols)
    b_val = rng.standard_normal(b_shape).astype(np.float64)
    ref_x = np.linalg.solve(mat_a, b_val)

    tag = "1d" if rhs_cols is None else f"2d_{rhs_cols}"
    sdfg = dace.SDFG(f"solve_boxes_{tag}_{implementation}_{storage.name}")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    for num, (target_conn, place) in enumerate(combos):
        state = sdfg.add_state(f"c{num}") if state is None else sdfg.add_state_after(state, f"c{num}")
        node = Solve(f"solve_{num}")
        node.implementation = implementation
        specs = {"_ain": (mat_a, False), "_bin": (b_val, False), "_bout": (ref_x, True)}
        for conn, (val, is_out) in specs.items():
            pl = place if conn == target_conn else "whole"
            oshape, idx, order = make_place(pl, val.shape)
            dname = f"c{num}_{conn.strip('_')}"
            add_operand_array(sdfg, dname, oshape, val.dtype, order, storage)
            if is_out:
                fill = untouched_fill(val.dtype)
                arr = make_host_array(oshape, val.dtype, order, fill=fill)
                wanted = arr.copy()
                wanted[idx] = val
                arrays[dname] = arr
                state.add_edge(node, conn, state.add_write(dname), None, dace.Memlet(f"{dname}[{subset_of(idx)}]"))
                outputs.append((dname, wanted, (target_conn, place)))
            else:
                arr = make_host_array(oshape, val.dtype, order)
                arr[idx] = val
                arrays[dname] = arr
                state.add_edge(state.add_read(dname), None, node, conn, dace.Memlet(f"{dname}[{subset_of(idx)}]"))
    return sdfg, arrays, outputs


def solve_combos(rhs_cols: int | None) -> list[tuple[str, str]]:
    rhs_places = PLACES_1D if rhs_cols is None else PLACES_2D
    return (
        [("whole", "whole")]
        + [("_ain", pl) for pl in PLACES_2D if pl != "whole"]
        + [("_bin", pl) for pl in rhs_places if pl != "whole"]
        + [("_bout", pl) for pl in rhs_places if pl != "whole"]
    )


def run_solve_cases(
    rhs_cols: int | None,
    implementation: str,
    storage: dace.StorageType = dace.StorageType.Default,
    combos: list[tuple[str, str]] | None = None,
) -> None:
    if combos is None:
        combos = solve_combos(rhs_cols)
    sdfg, arrays, outputs = build_solve_sdfg(rhs_cols, implementation, combos, storage=storage)
    dev_arrays = to_device_if_needed(arrays, storage)
    sdfg(**dev_arrays)
    wrong = [
        tag
        for dname, wanted, tag in outputs
        if not np.allclose(to_host_if_needed(dev_arrays[dname], storage), wanted, rtol=1e-10, atol=1e-10)
    ]
    assert not wrong, f"Solve (rhs={rhs_cols}, {implementation}) wrong at {wrong}"


SOLVE_COL1_PURE_COMBOS = [
    ("whole", "whole"),
    ("_ain", "stepped"),
    ("_ain", "fortran_stepped"),
    ("_bin", "stepped"),
    ("_bin", "before_index"),
    ("_bout", "stepped"),
    ("_bout", "fortran_box"),
]


@pytest.mark.parametrize("rhs_cols", [None, 1, 3], ids=["vec", "col1", "mat3"])
@pytest.mark.parametrize("implementation", ["pure", pytest.param("OpenBLAS", marks=pytest.mark.lapack)])
def test_solve_every_placement(rhs_cols: int | None, implementation: str):
    combos = SOLVE_COL1_PURE_COMBOS if implementation == "pure" and rhs_cols == 1 else None
    run_solve_cases(rhs_cols, implementation, combos=combos)


@pytest.mark.parametrize("implementation", ["MKL", "cuSolverDn", "hipSolverDn"])
@pytest.mark.parametrize("rhs_cols", [None, 1, 3])
def test_solve_vendor_expansion_every_placement(implementation: str, rhs_cols: int | None):
    storage = dace.StorageType.Default if implementation == "MKL" else dace.StorageType.GPU_Global
    sdfg, unused_arrays, unused_outputs = build_solve_sdfg(
        rhs_cols, implementation, solve_combos(rhs_cols), storage=storage
    )
    sdfg.expand_library_nodes()
    sdfg.validate()


@pytest.mark.gpu
@pytest.mark.parametrize("rhs_cols", [None, 1, 3], ids=["vec", "col1", "mat3"])
def test_solve_cusolver_every_placement_on_gpu(rhs_cols: int | None):
    run_solve_cases(rhs_cols, "cuSolverDn", storage=dace.StorageType.GPU_Global)


# --------------------------------------------------------------------------------------------------
# 4. Eigh (numpy.linalg.eigh / eigvalsh)
# --------------------------------------------------------------------------------------------------


EIGH_COMBOS = (
    [("whole", "whole")]
    + [("_a", pl) for pl in PLACES_2D if pl != "whole"]
    + [("_w", pl) for pl in PLACES_1D if pl != "whole"]
    + [("_v", pl) for pl in PLACES_2D if pl != "whole"]
)


def build_eigh_sdfg(
    uplo: str,
    complex_val: bool,
    implementation: str,
    combos: list[tuple[str, str]],
    include_v: bool = True,
    storage: dace.StorageType = dace.StorageType.Default,
) -> tuple[dace.SDFG, dict[str, np.ndarray], list[tuple], np.ndarray]:
    n = 5
    mat_a = hermitian_matrix(n, uplo=uplo, complex_val=complex_val, seed=41 + int(complex_val))
    w_dtype = np.dtype(np.float64)
    v_dtype = mat_a.dtype

    tag = f"{uplo}_{'c' if complex_val else 'r'}_{'v' if include_v else 'wonly'}"
    sdfg = dace.SDFG(f"eigh_boxes_{tag}_{implementation}_{storage.name}")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    for num, (target_conn, place) in enumerate(combos):
        state = sdfg.add_state(f"c{num}") if state is None else sdfg.add_state_after(state, f"c{num}")
        node = Eigh(f"eigh_{num}", lower=(uplo == "L"))
        node.implementation = implementation
        if not include_v:
            node.remove_out_connector("_v")

        pl_a = place if target_conn == "_a" else "whole"
        a_shape, a_idx, a_order = make_place(pl_a, mat_a.shape)
        a_arr = make_host_array(a_shape, v_dtype, a_order)
        a_arr[a_idx] = mat_a
        a_name = f"c{num}_a"
        add_operand_array(sdfg, a_name, a_shape, v_dtype, a_order, storage)
        arrays[a_name] = a_arr
        state.add_edge(state.add_read(a_name), None, node, "_a", dace.Memlet(f"{a_name}[{subset_of(a_idx)}]"))

        pl_w = place if target_conn == "_w" else "whole"
        w_shape, w_idx, w_order = make_place(pl_w, (n,))
        w_fill = untouched_fill(w_dtype)
        w_arr = make_host_array(w_shape, w_dtype, w_order, fill=w_fill)
        w_name = f"c{num}_w"
        add_operand_array(sdfg, w_name, w_shape, w_dtype, w_order, storage)
        arrays[w_name] = w_arr
        state.add_edge(node, "_w", state.add_write(w_name), None, dace.Memlet(f"{w_name}[{subset_of(w_idx)}]"))

        v_info = None
        if include_v:
            pl_v = place if target_conn == "_v" else "whole"
            v_shape, v_idx, v_order = make_place(pl_v, (n, n))
            v_fill = untouched_fill(v_dtype)
            v_arr = make_host_array(v_shape, v_dtype, v_order, fill=v_fill)
            v_name = f"c{num}_v"
            add_operand_array(sdfg, v_name, v_shape, v_dtype, v_order, storage)
            arrays[v_name] = v_arr
            state.add_edge(node, "_v", state.add_write(v_name), None, dace.Memlet(f"{v_name}[{subset_of(v_idx)}]"))
            v_info = (v_name, v_idx, v_fill)

        outputs.append(((w_name, w_idx, w_fill), v_info, (target_conn, place)))
    return sdfg, arrays, outputs, mat_a


def run_eigh_cases(
    uplo: str,
    complex_val: bool,
    implementation: str,
    combos: list[tuple[str, str]],
    include_v: bool = True,
    storage: dace.StorageType = dace.StorageType.Default,
) -> None:
    sdfg, arrays, outputs, mat_a = build_eigh_sdfg(
        uplo, complex_val, implementation, combos, include_v=include_v, storage=storage
    )
    dev_arrays = to_device_if_needed(arrays, storage)
    sdfg(**dev_arrays)
    for (w_name, w_idx, w_fill), v_info, tag in outputs:
        got_w_full = to_host_if_needed(dev_arrays[w_name], storage)
        assert_margins_untouched(got_w_full, w_idx, w_fill)
        got_w = got_w_full[w_idx]
        if v_info is not None:
            v_name, v_idx, v_fill = v_info
            got_v_full = to_host_if_needed(dev_arrays[v_name], storage)
            assert_margins_untouched(got_v_full, v_idx, v_fill)
            got_v = got_v_full[v_idx]
            assert_eigh_correct(mat_a, got_w, got_v, uplo)
        else:
            np.testing.assert_allclose(got_w, np.linalg.eigvalsh(mat_a, UPLO=uplo), rtol=1e-10, atol=1e-10)


EIGH_COMPLEX_PURE_COMBOS = [
    ("whole", "whole"),
    ("_a", "stepped"),
    ("_a", "fortran_stepped"),
    ("_w", "stepped"),
    ("_w", "before_index"),
    ("_v", "stepped"),
    ("_v", "fortran_box"),
]


@pytest.mark.parametrize("uplo, complex_val", [("L", False), ("U", True)], ids=["L_f64", "U_c128"])
@pytest.mark.parametrize("implementation", ["pure", pytest.param("OpenBLAS", marks=pytest.mark.lapack)])
def test_eigh_every_placement(uplo: str, complex_val: bool, implementation: str):
    combos = EIGH_COMPLEX_PURE_COMBOS if implementation == "pure" and complex_val else EIGH_COMBOS
    run_eigh_cases(uplo, complex_val, implementation, combos)


@pytest.mark.parametrize("implementation", ["pure", pytest.param("OpenBLAS", marks=pytest.mark.lapack)])
def test_eigvalsh_stepped_and_column_output(implementation: str):
    combos = [("whole", "whole")] + [("_w", pl) for pl in PLACES_1D if pl != "whole"]
    run_eigh_cases("L", False, implementation, combos, include_v=False)


@pytest.mark.parametrize("implementation", ["MKL", "cuSolverDn", "hipSolverDn"])
def test_eigh_vendor_expansion_every_placement(implementation: str):
    storage = dace.StorageType.Default if implementation == "MKL" else dace.StorageType.GPU_Global
    sdfg, unused_arrays, unused_outputs, unused_mat = build_eigh_sdfg(
        "L", False, implementation, EIGH_COMBOS, storage=storage
    )
    sdfg.expand_library_nodes()
    sdfg.validate()


@pytest.mark.gpu
@pytest.mark.parametrize("uplo, complex_val", [("L", False), ("U", True)], ids=["L_f64", "U_c128"])
def test_eigh_cusolver_every_placement_on_gpu(uplo: str, complex_val: bool):
    run_eigh_cases(uplo, complex_val, "cuSolverDn", EIGH_COMBOS, storage=dace.StorageType.GPU_Global)


# --------------------------------------------------------------------------------------------------
# 5. Direct LAPACK nodes: Getrf, Getrs, Syevd
# --------------------------------------------------------------------------------------------------


def make_getrf_sdfg(
    shape: tuple[int, int],
    x_place: str,
    ipiv_place: str,
    implementation: str,
    storage: dace.StorageType = dace.StorageType.Default,
    distinct_xout: bool = False,
) -> tuple[dace.SDFG, dict[str, np.ndarray], tuple, tuple, np.ndarray]:
    rng = np.random.default_rng(51 + shape[0] + shape[1])
    mat_a = rng.standard_normal(shape).astype(np.float64)
    if shape[0] == shape[1]:
        mat_a = mat_a + shape[0] * np.eye(shape[0])
    k = min(shape)

    x_shape, x_idx, x_order = make_place(x_place, shape)
    p_shape, p_idx, p_order = make_place(ipiv_place, (k,))
    x_arr = make_host_array(x_shape, mat_a.dtype, x_order, fill=UNTOUCHED_FLOAT)
    x_arr[x_idx] = mat_a
    p_arr = make_host_array(p_shape, np.dtype(np.int32), p_order, fill=UNTOUCHED_INT)
    r_arr = np.array([-1], dtype=np.int32)

    sdfg = dace.SDFG(f"direct_getrf_{shape[0]}x{shape[1]}_{x_place}_{ipiv_place}_{implementation}")
    state = sdfg.add_state()
    add_operand_array(sdfg, "x", x_shape, mat_a.dtype, x_order, storage)
    add_operand_array(sdfg, "ipiv", p_shape, np.dtype(np.int32), p_order, storage)
    info_storage = dace.StorageType.CPU_Pinned if storage == dace.StorageType.GPU_Global else storage
    sdfg.add_array("res", [1], dace.int32, storage=info_storage)
    arrays = {"x": x_arr, "ipiv": p_arr, "res": r_arr}

    node = Getrf("getrf")
    node.implementation = implementation
    state.add_edge(state.add_read("x"), None, node, "_xin", dace.Memlet(f"x[{subset_of(x_idx)}]"))
    if distinct_xout:
        add_operand_array(sdfg, "xout", x_shape, mat_a.dtype, x_order, storage)
        arrays["xout"] = make_host_array(x_shape, mat_a.dtype, x_order, fill=UNTOUCHED_FLOAT)
        state.add_edge(node, "_xout", state.add_write("xout"), None, dace.Memlet(f"xout[{subset_of(x_idx)}]"))
    else:
        state.add_edge(node, "_xout", state.add_write("x"), None, dace.Memlet(f"x[{subset_of(x_idx)}]"))
    state.add_edge(node, "_ipiv", state.add_write("ipiv"), None, dace.Memlet(f"ipiv[{subset_of(p_idx)}]"))
    state.add_edge(node, "_res", state.add_write("res"), None, dace.Memlet("res[0]"))
    return sdfg, arrays, x_idx, p_idx, mat_a


@pytest.mark.lapack
@pytest.mark.parametrize("shape", [(5, 5), (6, 4), (4, 6)], ids=["5x5", "6x4", "4x6"])
def test_direct_getrf_openblas_valid_placements(shape: tuple[int, int]):
    rng = np.random.default_rng(51 + shape[0] + shape[1])
    mat_a = rng.standard_normal(shape).astype(np.float64)
    if shape[0] == shape[1]:
        mat_a = mat_a + shape[0] * np.eye(shape[0])
    ref_lu, ref_piv = ref_lu_factor(mat_a)
    k = min(shape)
    combos = [(pl, "whole") for pl in ROW_2D + COL_2D] + [("whole", pl) for pl in CONTIG_1D if pl != "whole"]

    sdfg = dace.SDFG(f"direct_getrf_openblas_{shape[0]}x{shape[1]}")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    for num, (x_place, ipiv_place) in enumerate(combos):
        state = sdfg.add_state(f"c{num}") if state is None else sdfg.add_state_after(state, f"c{num}")
        x_shape, x_idx, x_order = make_place(x_place, shape)
        p_shape, p_idx, p_order = make_place(ipiv_place, (k,))
        x_arr = make_host_array(x_shape, mat_a.dtype, x_order, fill=UNTOUCHED_FLOAT)
        x_arr[x_idx] = mat_a
        p_arr = make_host_array(p_shape, np.dtype(np.int32), p_order, fill=UNTOUCHED_INT)
        r_arr = np.array([-1], dtype=np.int32)
        xn, pn, rn = f"c{num}_x", f"c{num}_p", f"c{num}_r"
        add_operand_array(sdfg, xn, x_shape, mat_a.dtype, x_order, dace.StorageType.Default)
        add_operand_array(sdfg, pn, p_shape, np.dtype(np.int32), p_order, dace.StorageType.Default)
        sdfg.add_array(rn, [1], dace.int32)
        arrays[xn], arrays[pn], arrays[rn] = x_arr, p_arr, r_arr
        node = Getrf(f"getrf_{num}")
        node.implementation = "OpenBLAS"
        state.add_edge(state.add_read(xn), None, node, "_xin", dace.Memlet(f"{xn}[{subset_of(x_idx)}]"))
        state.add_edge(node, "_xout", state.add_write(xn), None, dace.Memlet(f"{xn}[{subset_of(x_idx)}]"))
        state.add_edge(node, "_ipiv", state.add_write(pn), None, dace.Memlet(f"{pn}[{subset_of(p_idx)}]"))
        state.add_edge(node, "_res", state.add_write(rn), None, dace.Memlet(f"{rn}[0]"))
        outputs.append((xn, x_idx, pn, p_idx, rn, (x_place, ipiv_place)))

    sdfg(**arrays)
    for xn, x_idx, pn, p_idx, rn, tag in outputs:
        assert int(arrays[rn][0]) == 0, tag
        assert_margins_untouched(arrays[xn], x_idx, UNTOUCHED_FLOAT)
        assert_margins_untouched(arrays[pn], p_idx, UNTOUCHED_INT)
        np.testing.assert_allclose(arrays[xn][x_idx], ref_lu, rtol=1e-12, atol=1e-12, err_msg=str(tag))
        np.testing.assert_array_equal(arrays[pn][p_idx], ref_piv + 1, err_msg=str(tag))


@pytest.mark.parametrize("implementation", ["OpenBLAS", "MKL", "cuSolverDn", "hipSolverDn"])
@pytest.mark.parametrize(
    "x_place, ipiv_place, distinct_xout",
    [
        ("stepped", "whole", False),
        ("before_index", "whole", False),
        ("fortran_stepped", "whole", False),
        ("whole", "stepped", False),
        ("whole", "before_index", False),
        ("whole", "whole", True),
    ],
)
def test_direct_getrf_refuses_invalid_layouts(implementation: str, x_place: str, ipiv_place: str, distinct_xout: bool):
    storage = (
        dace.StorageType.GPU_Global if implementation in ("cuSolverDn", "hipSolverDn") else dace.StorageType.Default
    )
    sdfg, unused_arr, unused_xi, unused_pi, unused_m = make_getrf_sdfg(
        (5, 5), x_place, ipiv_place, implementation, storage=storage, distinct_xout=distinct_xout
    )
    with pytest.raises((ValueError, NotImplementedError)):
        sdfg.expand_library_nodes()


def make_getrs_sdfg(
    a_place: str,
    rhs_place: str,
    ipiv_place: str,
    rhs_cols: int | None,
    implementation: str,
    storage: dace.StorageType = dace.StorageType.Default,
    distinct_rhs_out: bool = False,
) -> tuple[dace.SDFG, dict[str, np.ndarray], tuple, np.ndarray]:
    n = 5
    mat_a = well_conditioned(n, complex_val=False, seed=61)
    lu_val, piv_val = ref_lu_factor(mat_a)
    piv_val = piv_val + 1
    rng = np.random.default_rng(62 + (rhs_cols or 0))
    b_shape = (n,) if rhs_cols is None else (n, rhs_cols)
    b_val = rng.standard_normal(b_shape).astype(np.float64)
    ref_x = ref_lu_solve(mat_a, b_val)

    a_shape, a_idx, a_order = make_place(a_place, (n, n))
    b_outer_shape, b_idx, b_order = make_place(rhs_place, b_shape)
    p_shape, p_idx, p_order = make_place(ipiv_place, (n,))

    a_arr = make_host_array(a_shape, np.dtype(np.float64), a_order)
    a_arr[a_idx] = lu_val
    b_arr = make_host_array(b_outer_shape, np.dtype(np.float64), b_order, fill=UNTOUCHED_FLOAT)
    b_arr[b_idx] = b_val
    p_arr = make_host_array(p_shape, np.dtype(np.int32), p_order)
    p_arr[p_idx] = piv_val
    r_arr = np.array([-1], dtype=np.int32)

    sdfg = dace.SDFG(f"direct_getrs_{a_place}_{rhs_place}_{ipiv_place}_{rhs_cols or '1d'}_{implementation}")
    state = sdfg.add_state()
    add_operand_array(sdfg, "a", a_shape, np.dtype(np.float64), a_order, storage)
    add_operand_array(sdfg, "b", b_outer_shape, np.dtype(np.float64), b_order, storage)
    add_operand_array(sdfg, "ipiv", p_shape, np.dtype(np.int32), p_order, storage)
    info_storage = dace.StorageType.CPU_Pinned if storage == dace.StorageType.GPU_Global else storage
    sdfg.add_array("res", [1], dace.int32, storage=info_storage)
    arrays = {"a": a_arr, "b": b_arr, "ipiv": p_arr, "res": r_arr}

    node = Getrs("getrs")
    node.implementation = implementation
    state.add_edge(state.add_read("a"), None, node, "_a", dace.Memlet(f"a[{subset_of(a_idx)}]"))
    state.add_edge(state.add_read("b"), None, node, "_rhs_in", dace.Memlet(f"b[{subset_of(b_idx)}]"))
    state.add_edge(state.add_read("ipiv"), None, node, "_ipiv", dace.Memlet(f"ipiv[{subset_of(p_idx)}]"))
    if distinct_rhs_out:
        shifted_idx = tuple(slice(s.start + 1, s.stop + 1, s.step) if isinstance(s, slice) else s for s in b_idx)
        state.add_edge(node, "_rhs_out", state.add_write("b"), None, dace.Memlet(f"b[{subset_of(shifted_idx)}]"))
    else:
        state.add_edge(node, "_rhs_out", state.add_write("b"), None, dace.Memlet(f"b[{subset_of(b_idx)}]"))
    state.add_edge(node, "_res", state.add_write("res"), None, dace.Memlet("res[0]"))
    return sdfg, arrays, b_idx, ref_x


@pytest.mark.lapack
def test_direct_getrs_openblas_valid_placements():
    n = 5
    mat_a = well_conditioned(n, complex_val=False, seed=61)
    lu_val, piv_val = ref_lu_factor(mat_a)
    piv_val = piv_val + 1
    rng = np.random.default_rng(62)
    b_vec = rng.standard_normal((n,)).astype(np.float64)
    b_mat = rng.standard_normal((n, 3)).astype(np.float64)
    ref_vec = ref_lu_solve(mat_a, b_vec)
    ref_mat = ref_lu_solve(mat_a, b_mat)

    cases = [
        ("whole", "whole", "whole", 3),
        ("box", "whole", "whole", 3),
        ("behind_index", "whole", "whole", 3),
        ("whole", "box", "whole", 3),
        ("whole", "behind_index", "whole", 3),
        ("whole", "whole", "box", 3),
        ("whole", "whole", "behind_index", 3),
        ("whole", "whole", "whole", None),
        ("whole", "box", "whole", None),
        ("whole", "behind_index", "whole", None),
        ("whole", "stepped", "whole", None),
        ("whole", "before_index", "whole", None),
        ("fortran", "fortran", "whole", 3),
        ("fortran_box", "fortran_box", "box", 3),
        ("fortran", "whole", "whole", None),
        ("fortran_box", "box", "behind_index", None),
    ]
    sdfg = dace.SDFG("direct_getrs_openblas_valid")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    for num, (a_place, rhs_place, ipiv_place, rhs_cols) in enumerate(cases):
        state = sdfg.add_state(f"c{num}") if state is None else sdfg.add_state_after(state, f"c{num}")
        b_val = b_vec if rhs_cols is None else b_mat
        ref_x = ref_vec if rhs_cols is None else ref_mat
        a_shape, a_idx, a_order = make_place(a_place, (n, n))
        b_outer_shape, b_idx, b_order = make_place(rhs_place, b_val.shape)
        p_shape, p_idx, p_order = make_place(ipiv_place, (n,))
        a_arr = make_host_array(a_shape, np.dtype(np.float64), a_order)
        a_arr[a_idx] = lu_val
        b_arr = make_host_array(b_outer_shape, np.dtype(np.float64), b_order, fill=UNTOUCHED_FLOAT)
        b_arr[b_idx] = b_val
        p_arr = make_host_array(p_shape, np.dtype(np.int32), p_order)
        p_arr[p_idx] = piv_val
        r_arr = np.array([-1], dtype=np.int32)
        an, bn, pn, rn = f"c{num}_a", f"c{num}_b", f"c{num}_p", f"c{num}_r"
        add_operand_array(sdfg, an, a_shape, np.dtype(np.float64), a_order, dace.StorageType.Default)
        add_operand_array(sdfg, bn, b_outer_shape, np.dtype(np.float64), b_order, dace.StorageType.Default)
        add_operand_array(sdfg, pn, p_shape, np.dtype(np.int32), p_order, dace.StorageType.Default)
        sdfg.add_array(rn, [1], dace.int32)
        arrays[an], arrays[bn], arrays[pn], arrays[rn] = a_arr, b_arr, p_arr, r_arr
        node = Getrs(f"getrs_{num}")
        node.implementation = "OpenBLAS"
        state.add_edge(state.add_read(an), None, node, "_a", dace.Memlet(f"{an}[{subset_of(a_idx)}]"))
        state.add_edge(state.add_read(bn), None, node, "_rhs_in", dace.Memlet(f"{bn}[{subset_of(b_idx)}]"))
        state.add_edge(state.add_read(pn), None, node, "_ipiv", dace.Memlet(f"{pn}[{subset_of(p_idx)}]"))
        state.add_edge(node, "_rhs_out", state.add_write(bn), None, dace.Memlet(f"{bn}[{subset_of(b_idx)}]"))
        state.add_edge(node, "_res", state.add_write(rn), None, dace.Memlet(f"{rn}[0]"))
        outputs.append((bn, b_idx, rn, ref_x, (a_place, rhs_place, ipiv_place, rhs_cols)))

    sdfg(**arrays)
    for bn, b_idx, rn, ref_x, tag in outputs:
        assert int(arrays[rn][0]) == 0, tag
        assert_margins_untouched(arrays[bn], b_idx, UNTOUCHED_FLOAT)
        np.testing.assert_allclose(arrays[bn][b_idx], ref_x, rtol=1e-10, atol=1e-10, err_msg=str(tag))


@pytest.mark.parametrize("implementation", ["OpenBLAS", "MKL", "cuSolverDn", "hipSolverDn"])
@pytest.mark.parametrize(
    "a_place, rhs_place, ipiv_place, rhs_cols, distinct_rhs_out",
    [
        ("stepped", "whole", "whole", None, False),
        ("before_index", "whole", "whole", None, False),
        ("fortran_stepped", "whole", "whole", None, False),
        ("whole", "whole", "stepped", None, False),
        ("whole", "whole", "before_index", None, False),
        ("whole", "stepped", "whole", 3, False),
        ("whole", "before_index", "whole", 3, False),
        ("whole", "fortran_stepped", "whole", 3, False),
        ("fortran", "stepped", "whole", None, False),
        ("fortran", "before_index", "whole", None, False),
        ("box", "box", "whole", None, True),
    ],
)
def test_direct_getrs_refuses_invalid_layouts(
    implementation: str, a_place: str, rhs_place: str, ipiv_place: str, rhs_cols: int | None, distinct_rhs_out: bool
):
    storage = (
        dace.StorageType.GPU_Global if implementation in ("cuSolverDn", "hipSolverDn") else dace.StorageType.Default
    )
    sdfg, unused_arr, unused_idx, unused_ref = make_getrs_sdfg(
        a_place,
        rhs_place,
        ipiv_place,
        rhs_cols,
        implementation,
        storage=storage,
        distinct_rhs_out=distinct_rhs_out,
    )
    with pytest.raises((ValueError, NotImplementedError)):
        sdfg.expand_library_nodes()


@pytest.mark.parametrize("implementation", ["OpenBLAS", "MKL"])
@pytest.mark.parametrize("a_place, rhs_place", [("whole", "fortran"), ("fortran", "whole")])
def test_direct_getrs_host_refuses_mixed_c_and_fortran_2d(implementation: str, a_place: str, rhs_place: str):
    sdfg, unused_arr, unused_idx, unused_ref = make_getrs_sdfg(a_place, rhs_place, "whole", 3, implementation)
    with pytest.raises((ValueError, NotImplementedError)):
        sdfg.expand_library_nodes()


@pytest.mark.parametrize("implementation", ["cuSolverDn", "hipSolverDn"])
@pytest.mark.parametrize("rhs_place", NONCONTIG_1D)
def test_direct_getrs_gpu_refuses_stepped_1d_rhs(implementation: str, rhs_place: str):
    """cuSolverDn / hipSolverDn assume unit stride on a 1-D vector RHS; stepped or column RHS must be refused."""
    sdfg, unused_arr, unused_idx, unused_ref = make_getrs_sdfg(
        "whole", rhs_place, "whole", None, implementation, storage=dace.StorageType.GPU_Global
    )
    with pytest.raises((ValueError, NotImplementedError)):
        sdfg.expand_library_nodes()


@pytest.mark.parametrize("implementation", ["cuSolverDn", "hipSolverDn"])
def test_direct_getrs_gpu_1d_behind_index_emits_nrhs_1_and_ldb_n(implementation: str):
    """A 1-D slice of a 2-D container (``B[1, 1:n+1]``) is rank-1, so GPU getrs must emit nrhs=1 and ldb=n."""
    sdfg, unused_arr, unused_idx, unused_ref = make_getrs_sdfg(
        "whole", "behind_index", "whole", None, implementation, storage=dace.StorageType.GPU_Global
    )
    sdfg.expand_library_nodes()
    sdfg.validate()
    code = "\n".join(n.code.as_string for n, parent in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet))
    match = re.search(r"getrs\([^;]*OP_N,\s*(\w+),\s*(\w+),[^,]+,\s*(\w+),\s*_ipiv,[^,]+,\s*(\w+)", code)
    assert match is not None, code
    assert match.groups() == ("5", "1", "5", "5"), f"unexpected GPU getrs args {match.groups()} in:\n{code}"


def make_syevd_sdfg(
    x_place: str,
    evals_place: str,
    implementation: str,
    uplo: str = "L",
    complex_val: bool = False,
    storage: dace.StorageType = dace.StorageType.Default,
    distinct_xout: bool = False,
) -> tuple[dace.SDFG, dict[str, np.ndarray], tuple, tuple, np.ndarray]:
    n = 5
    mat_a = hermitian_matrix(n, uplo=uplo, complex_val=complex_val, seed=71 + int(complex_val))
    w_dtype = np.dtype(np.float64)
    x_shape, x_idx, x_order = make_place(x_place, (n, n))
    w_shape, w_idx, w_order = make_place(evals_place, (n,))
    x_fill = untouched_fill(mat_a.dtype)
    w_fill = untouched_fill(w_dtype)

    x_arr = make_host_array(x_shape, mat_a.dtype, x_order, fill=x_fill)
    x_arr[x_idx] = mat_a
    w_arr = make_host_array(w_shape, w_dtype, w_order, fill=w_fill)
    r_arr = np.array([-1], dtype=np.int32)

    sdfg = dace.SDFG(f"direct_syevd_{x_place}_{evals_place}_{uplo}_{'c' if complex_val else 'r'}_{implementation}")
    state = sdfg.add_state()
    add_operand_array(sdfg, "x", x_shape, mat_a.dtype, x_order, storage)
    add_operand_array(sdfg, "w", w_shape, w_dtype, w_order, storage)
    info_storage = dace.StorageType.CPU_Pinned if storage == dace.StorageType.GPU_Global else storage
    sdfg.add_array("res", [1], dace.int32, storage=info_storage)
    arrays = {"x": x_arr, "w": w_arr, "res": r_arr}

    node = Syevd("syevd", lower=(uplo == "L"))
    node.implementation = implementation
    state.add_edge(state.add_read("x"), None, node, "_xin", dace.Memlet(f"x[{subset_of(x_idx)}]"))
    if distinct_xout:
        add_operand_array(sdfg, "xout", x_shape, mat_a.dtype, x_order, storage)
        arrays["xout"] = make_host_array(x_shape, mat_a.dtype, x_order, fill=x_fill)
        state.add_edge(node, "_xout", state.add_write("xout"), None, dace.Memlet(f"xout[{subset_of(x_idx)}]"))
    else:
        state.add_edge(node, "_xout", state.add_write("x"), None, dace.Memlet(f"x[{subset_of(x_idx)}]"))
    state.add_edge(node, "_evals", state.add_write("w"), None, dace.Memlet(f"w[{subset_of(w_idx)}]"))
    state.add_edge(node, "_res", state.add_write("res"), None, dace.Memlet("res[0]"))
    return sdfg, arrays, x_idx, w_idx, mat_a


@pytest.mark.lapack
@pytest.mark.parametrize("uplo, complex_val", [("L", False), ("U", True)], ids=["L_f64", "U_c128"])
def test_direct_syevd_openblas_valid_placements(uplo: str, complex_val: bool):
    n = 5
    mat_a = hermitian_matrix(n, uplo=uplo, complex_val=complex_val, seed=71 + int(complex_val))
    w_dtype = np.dtype(np.float64)
    x_fill = untouched_fill(mat_a.dtype)
    combos = [(pl, "whole") for pl in ROW_2D + COL_2D] + [("whole", pl) for pl in CONTIG_1D if pl != "whole"]

    sdfg = dace.SDFG(f"direct_syevd_openblas_{uplo}_{'c' if complex_val else 'r'}")
    state = None
    arrays: dict[str, np.ndarray] = {}
    outputs = []
    for num, (x_place, evals_place) in enumerate(combos):
        state = sdfg.add_state(f"c{num}") if state is None else sdfg.add_state_after(state, f"c{num}")
        x_shape, x_idx, x_order = make_place(x_place, (n, n))
        w_shape, w_idx, w_order = make_place(evals_place, (n,))
        x_arr = make_host_array(x_shape, mat_a.dtype, x_order, fill=x_fill)
        x_arr[x_idx] = mat_a
        w_arr = make_host_array(w_shape, w_dtype, w_order, fill=UNTOUCHED_FLOAT)
        r_arr = np.array([-1], dtype=np.int32)
        xn, wn, rn = f"c{num}_x", f"c{num}_w", f"c{num}_r"
        add_operand_array(sdfg, xn, x_shape, mat_a.dtype, x_order, dace.StorageType.Default)
        add_operand_array(sdfg, wn, w_shape, w_dtype, w_order, dace.StorageType.Default)
        sdfg.add_array(rn, [1], dace.int32)
        arrays[xn], arrays[wn], arrays[rn] = x_arr, w_arr, r_arr
        node = Syevd(f"syevd_{num}", lower=(uplo == "L"))
        node.implementation = "OpenBLAS"
        state.add_edge(state.add_read(xn), None, node, "_xin", dace.Memlet(f"{xn}[{subset_of(x_idx)}]"))
        state.add_edge(node, "_xout", state.add_write(xn), None, dace.Memlet(f"{xn}[{subset_of(x_idx)}]"))
        state.add_edge(node, "_evals", state.add_write(wn), None, dace.Memlet(f"{wn}[{subset_of(w_idx)}]"))
        state.add_edge(node, "_res", state.add_write(rn), None, dace.Memlet(f"{rn}[0]"))
        outputs.append((xn, x_idx, wn, w_idx, rn, (x_place, evals_place)))

    sdfg(**arrays)
    for xn, x_idx, wn, w_idx, rn, tag in outputs:
        assert int(arrays[rn][0]) == 0, tag
        assert_margins_untouched(arrays[xn], x_idx, x_fill)
        assert_margins_untouched(arrays[wn], w_idx, UNTOUCHED_FLOAT)
        assert_eigh_correct(mat_a, arrays[wn][w_idx], arrays[xn][x_idx], uplo)


@pytest.mark.parametrize("implementation", ["OpenBLAS", "MKL", "cuSolverDn", "hipSolverDn"])
@pytest.mark.parametrize(
    "x_place, evals_place, distinct_xout",
    [
        ("stepped", "whole", False),
        ("before_index", "whole", False),
        ("fortran_stepped", "whole", False),
        ("whole", "stepped", False),
        ("whole", "before_index", False),
        ("whole", "whole", True),
    ],
)
def test_direct_syevd_refuses_invalid_layouts(implementation: str, x_place: str, evals_place: str, distinct_xout: bool):
    storage = (
        dace.StorageType.GPU_Global if implementation in ("cuSolverDn", "hipSolverDn") else dace.StorageType.Default
    )
    sdfg, unused_arr, unused_xi, unused_wi, unused_m = make_syevd_sdfg(
        x_place, evals_place, implementation, storage=storage, distinct_xout=distinct_xout
    )
    with pytest.raises((ValueError, NotImplementedError)):
        sdfg.expand_library_nodes()


@pytest.mark.gpu
@pytest.mark.parametrize("x_place", COL_2D)
@pytest.mark.parametrize("evals_place", CONTIG_1D)
def test_direct_syevd_cusolver_fortran_on_gpu(x_place: str, evals_place: str):
    import cupyx

    sdfg, arrays, x_idx, w_idx, mat_a = make_syevd_sdfg(
        x_place, evals_place, "cuSolverDn", uplo="L", complex_val=False, storage=dace.StorageType.GPU_Global
    )
    del arrays["res"]
    info = cupyx.zeros_pinned(1, dtype=np.int32)  # Pinned, as the graph declares it: the solver writes it on the device
    dev_arrays = to_device_if_needed(arrays, dace.StorageType.GPU_Global)
    # cupy hands out pinned memory as a view of its pool
    with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
        sdfg(**dev_arrays, res=info)
    got_x = to_host_if_needed(dev_arrays["x"], dace.StorageType.GPU_Global)
    got_w = to_host_if_needed(dev_arrays["w"], dace.StorageType.GPU_Global)
    assert info[0] == 0
    assert_margins_untouched(got_x, x_idx, UNTOUCHED_FLOAT)
    assert_margins_untouched(got_w, w_idx, UNTOUCHED_FLOAT)
    assert_eigh_correct(mat_a, got_w[w_idx], got_x[x_idx], "L")
