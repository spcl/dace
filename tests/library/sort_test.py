# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``numpy.sort`` and ``numpy.argsort`` along an axis, through the Sort library node, against NumPy's stable sort: NaN of
both signs last, -0.0 equal to 0.0, ties in input order, any axis and stride, on the CPU and on the device."""

import numpy as np
import pytest

import dace
from dace.libraries.sort.nodes import Sort

N = dace.symbol("N", dtype=dace.int64, positive=True)
F = dace.symbol("F", dtype=dace.int64, positive=True)

#: Longer than the header's parallel threshold, so one row takes several threads.
LONG = (1 << 15) + 1237


@dace.program
def sort_rows(x: dace.float64[N, F], out: dace.float64[N, F]):
    out[:] = np.sort(x, axis=-1)


@dace.program
def argsort_columns(x: dace.float32[N, F], out: dace.int64[N, F]):
    out[:] = np.argsort(x, axis=0)


@dace.program
def sort_every_second(a: dace.float64[9], out: dace.float64[9]):
    out[1::2] = np.sort(a[1::2])


@dace.program
def descending_top_two(x: dace.float32[N, F], out: dace.float32[N, F], top: dace.int64[N, 2]):
    out[:] = -np.sort(-x, axis=1)
    top[:] = np.argsort(-x, axis=1)[:, :2]


def keys(dtype: type, shape: tuple) -> np.ndarray:
    """Few distinct values, so ties are everywhere; floats also hold NaN of both signs, both zeros and infinities."""
    rng = np.random.default_rng(int(np.prod(shape)))
    if np.issubdtype(dtype, np.floating):
        nan = np.array(np.nan, dtype)
        pool = np.array([nan, np.copysign(nan, -1), 0.0, -0.0, np.inf, -np.inf, 1.5, -1.5], dtype)
    elif dtype == np.bool_:
        pool = np.array([False, True])
    else:
        info = np.iinfo(dtype)
        pool = np.array([info.min, info.max, 0, 1, 7], dtype)
    return pool[rng.integers(0, len(pool), size=shape)]


def sort_sdfg(name: str, x: np.ndarray, axis: int, argsort: bool, implementation: str, storage=None) -> dace.SDFG:
    """One ``Sort`` of an array with the strides of ``x``."""
    storage = storage or dace.StorageType.Default
    sdfg = dace.SDFG(name)
    strides = [s // x.itemsize for s in x.strides] if x.size else None
    total = max(1, 1 + sum((e - 1) * s for e, s in zip(x.shape, strides))) if strides else None
    key_type = dace.dtype_to_typeclass(x.dtype.type)
    sdfg.add_array("k", x.shape, key_type, strides=strides, total_size=total, storage=storage)
    sdfg.add_array("o", x.shape, dace.int64 if argsort else key_type, storage=storage)
    state = sdfg.add_state()
    node = Sort(axis=axis, argsort=argsort)
    node.implementation = implementation
    state.add_node(node)
    state.add_edge(state.add_read("k"), None, node, "_keys_in", dace.Memlet.from_array("k", sdfg.arrays["k"]))
    state.add_edge(node, "_out", state.add_write("o"), None, dace.Memlet.from_array("o", sdfg.arrays["o"]))
    return sdfg


def assert_numpys_order(out: np.ndarray, x: np.ndarray, axis: int, argsort: bool):
    if argsort:
        np.testing.assert_array_equal(out, np.argsort(x, axis=axis, kind="stable"))
    else:
        # Bytes, not values: the sign of a zero and of a NaN tells which of two equal keys came first
        assert out.tobytes() == np.sort(x, axis=axis, kind="stable").tobytes()


def check_host(x: np.ndarray, axis: int, implementation: str, name: str):
    for argsort in (False, True):
        sdfg = sort_sdfg(f"{name}_{int(argsort)}", x, axis, argsort, implementation)
        out = np.zeros(x.shape, np.int64 if argsort else x.dtype)
        with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
            sdfg(k=x, o=out)
        assert_numpys_order(out, x, axis, argsort)


@pytest.mark.parametrize("implementation", ["CPU", "sequential", "pure"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64, np.uint8, np.bool_])
def test_every_row_along_either_axis_takes_numpys_stable_order(dtype: type, implementation: str):
    x = keys(dtype, (9, 17))
    for axis in (0, 1):
        check_host(x, axis, implementation, f"sort_{implementation}_{dtype.__name__}_{axis}")


@pytest.mark.parametrize("dtype", [np.float64, np.int32])
def test_one_long_row_takes_numpys_stable_order(dtype: type):
    check_host(keys(dtype, (LONG,)), 0, "CPU", f"sort_long_{dtype.__name__}")


@pytest.mark.parametrize("dtype", [np.float64, np.int64])
@pytest.mark.parametrize("length", [0, 1])
def test_a_row_of_no_or_one_key(dtype: type, length: int):
    check_host(keys(dtype, (length,)), 0, "CPU", f"sort_short_{dtype.__name__}_{length}")


@pytest.mark.parametrize("dtype", [np.float32, np.int32])
def test_a_strided_input_sorts_its_own_elements(dtype: type):
    x = keys(dtype, (6, 22))[:, ::2]
    for axis in (0, 1):
        check_host(x, axis, "CPU", f"sort_strided_{dtype.__name__}_{axis}")


def test_the_numpy_calls_take_the_node():
    x = keys(np.float64, (5, 6))
    out = np.zeros_like(x)
    sort_rows(x=x, out=out, N=5, F=6)
    assert_numpys_order(out, x, 1, False)
    y = keys(np.float32, (5, 6))
    order = np.zeros(y.shape, np.int64)
    argsort_columns(x=y, out=order, N=5, F=6)
    assert_numpys_order(order, y, 0, True)


def test_descending_top_two():
    x = np.nan_to_num(keys(np.float32, (5, 6)))
    out = np.zeros(x.shape, np.float32)
    top = np.zeros((x.shape[0], 2), np.int64)
    descending_top_two(x=x, out=out, top=top, N=x.shape[0], F=x.shape[1])
    assert np.array_equal(out, -np.sort(-x, axis=1, kind="stable")), out
    assert np.array_equal(top, np.argsort(-x, axis=1, kind="stable")[:, :2]), top


def host_code(sdfg: dace.SDFG) -> str:
    return "\n".join(obj.clean_code for obj in sdfg.generate_code())


def test_only_integer_keys_reach_the_integer_sort_header():
    integers = host_code(sort_sdfg("sort_header_int", keys(np.int32, (4, 8)), 1, False, "CPU"))
    floats = host_code(sort_sdfg("sort_header_float", keys(np.float64, (4, 8)), 1, False, "CPU"))
    assert "dace::integer_sort::sort_row(" in integers
    assert "integer_sort" not in floats and "dace::sort::sort_row(" in floats


@pytest.mark.parametrize("implementation", ["CPU", "pure", "CUDA"])
def test_a_sort_inside_a_kernel_is_refused(implementation: str):
    sdfg = dace.SDFG(f"sort_in_kernel_{implementation}")
    for name in ("k", "o"):
        sdfg.add_array(name, [3, 8], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"r": "0:3"}, schedule=dace.ScheduleType.GPU_Device)
    node = Sort()
    state.add_node(node)
    state.add_memlet_path(state.add_read("k"), entry, node, dst_conn="_keys_in", memlet=dace.Memlet("k[r, 0:8]"))
    state.add_memlet_path(node, exit_node, state.add_write("o"), src_conn="_out", memlet=dace.Memlet("o[r, 0:8]"))
    with pytest.raises(NotImplementedError, match="inside a GPU kernel"):
        node.expand(state, implementation)


@pytest.mark.parametrize("implementation", ["CPU", "sequential", "pure"])
def test_a_host_sort_of_device_memory_is_refused(implementation: str):
    x = keys(np.float64, (3, 8))
    sdfg = sort_sdfg(f"sort_host_of_device_{implementation}", x, 1, False, implementation, dace.StorageType.GPU_Global)
    [(node, state)] = [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, Sort)]
    with pytest.raises(NotImplementedError, match="only 'CUDA' sorts"):
        node.expand(state, implementation)


#: Memlets of ``k`` (read) and ``o`` (written), the shapes of both, and the sorted axis.
BOXES = {
    "stepped_keys": ((7, 20), "0:7, 0:20:2", (7, 10), "0:7, 0:10", 1),
    "stepped_other_axis": ((7, 20), "0:7:2, 0:20", (4, 20), "0:4, 0:20", 1),
    "stepped_result": ((7, 20), "0:7, 0:20", (14, 40), "0:14:2, 1:40:2", 1),
    "stepped_first_axis": ((20, 7), "1:20:3, 0:7", (7, 7), "0:7, 0:7", 0),
    "inside_a_larger_array": ((4, 9, 5), "1:3, 2:8, 1:4", (5, 8, 6), "2:4, 1:7, 2:5", 1),
}


def as_slices(memlet: str) -> tuple:
    return tuple(slice(*map(int, part.split(":"))) for part in memlet.split(", "))


def check_box(box: str, dtype: type, implementation: str, name: str):
    """One ``Sort`` of a box of ``k`` into a box of ``o``; no element outside it is written."""
    key_shape, key_box, out_shape, out_box, axis = BOXES[box]
    device = implementation == "CUDA"
    storage = dace.StorageType.GPU_Global if device else dace.StorageType.Default
    x = keys(dtype, key_shape)
    for argsort in (False, True):
        sdfg = dace.SDFG(f"{name}_{int(argsort)}")
        key_type = dace.dtype_to_typeclass(x.dtype.type)
        sdfg.add_array("k", key_shape, key_type, storage=storage)
        sdfg.add_array("o", out_shape, dace.int64 if argsort else key_type, storage=storage)
        state = sdfg.add_state()
        node = Sort(axis=axis, argsort=argsort)
        node.implementation = implementation
        state.add_node(node)
        state.add_edge(state.add_read("k"), None, node, "_keys_in", dace.Memlet(f"k[{key_box}]"))
        state.add_edge(node, "_out", state.add_write("o"), None, dace.Memlet(f"o[{out_box}]"))
        out = np.full(out_shape, 3, np.int64 if argsort else x.dtype)
        want = out.copy()
        sort = np.argsort if argsort else np.sort
        want[as_slices(out_box)] = sort(x[as_slices(key_box)], axis=axis, kind="stable")
        if device:
            import cupy  # Deferred: the optional GPU dependency

            moved = cupy.asarray(out)
            sdfg(k=cupy.asarray(x), o=moved)
            out = cupy.asnumpy(moved)
        else:
            sdfg(k=x, o=out)
        np.testing.assert_array_equal(out, want)


@pytest.mark.parametrize("implementation", ["CPU", "sequential", "pure"])
@pytest.mark.parametrize("dtype", [np.float64, np.int32])
@pytest.mark.parametrize("box", list(BOXES))
def test_a_box_of_a_larger_array_sorts_its_own_elements(box: str, dtype: type, implementation: str):
    check_box(box, dtype, implementation, f"sort_box_{box}_{dtype.__name__}_{implementation}")


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.float64, np.int32])
def test_the_device_sort_of_a_box_of_a_larger_array(dtype: type):
    for box in BOXES:
        check_box(box, dtype, "CUDA", f"sort_device_box_{box}_{dtype.__name__}")


def test_numpy_sort_of_a_stepped_view_into_a_stepped_view():
    a = np.array([3.0, 1.0, 2.0, 1.0, np.nan, 0.0, -0.0, 5.0, 4.0])
    out, want = np.zeros(9), np.zeros(9)
    want[1::2] = np.sort(a[1::2], kind="stable")
    sort_every_second(a=a, out=out)
    assert out.tobytes() == want.tobytes(), out


@pytest.mark.parametrize("dtype", [np.float64, np.int32])
def test_gpu_offload_selects_the_device_sort(dtype: type):
    sdfg = sort_sdfg(f"sort_offload_{dtype.__name__}", keys(dtype, (4, 8)), 1, True, None)
    sdfg.apply_gpu_transformations()
    dace.sdfg.infer_types.set_default_schedule_and_storage_types(sdfg, None)
    from dace.transformation.auto.auto_optimize import set_fast_implementations

    set_fast_implementations(sdfg, dace.DeviceType.GPU)
    [node] = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, Sort)]
    assert node.implementation == "CUDA"


def check_device(x: np.ndarray, axis: int, name: str):
    import cupy  # Deferred: the optional GPU dependency

    for argsort in (False, True):
        sdfg = sort_sdfg(f"{name}_{int(argsort)}", x, axis, argsort, "CUDA", dace.StorageType.GPU_Global)
        device = cupy.asarray(np.ascontiguousarray(x))
        if not x.flags.c_contiguous:
            base = cupy.zeros((x.shape[0], 2 * x.shape[1]), x.dtype)
            base[:, ::2] = device
            device = base[:, ::2]
        out = cupy.zeros(x.shape, np.int64 if argsort else x.dtype)
        with dace.config.set_temporary("compiler", "allow_view_arguments", value=True):
            sdfg(k=device, o=out)
        assert_numpys_order(cupy.asnumpy(out), x, axis, argsort)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int8, np.int32, np.uint64, np.bool_])
def test_the_device_sort_takes_numpys_stable_order(dtype: type):
    x = keys(dtype, (9, 700))
    for axis in (0, 1):
        check_device(x, axis, f"sort_device_{dtype.__name__}_{axis}")
    check_device(keys(dtype, (LONG,)), 0, f"sort_device_row_{dtype.__name__}")


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.float64, np.int64])
def test_the_device_sort_of_no_one_or_strided_keys(dtype: type):
    for length in (0, 1):
        check_device(keys(dtype, (length,)), 0, f"sort_device_short_{dtype.__name__}_{length}")
    check_device(keys(dtype, (6, 22))[:, ::2], 0, f"sort_device_strided_{dtype.__name__}")


if __name__ == "__main__":
    for dtype in (np.float32, np.float64, np.int32, np.int64, np.uint8, np.bool_):
        for implementation in ("CPU", "sequential", "pure"):
            test_every_row_along_either_axis_takes_numpys_stable_order(dtype, implementation)
    for dtype in (np.float64, np.int32):
        test_one_long_row_takes_numpys_stable_order(dtype)
    for dtype in (np.float64, np.int64):
        for length in (0, 1):
            test_a_row_of_no_or_one_key(dtype, length)
    for dtype in (np.float32, np.int32):
        test_a_strided_input_sorts_its_own_elements(dtype)
    test_the_numpy_calls_take_the_node()
    test_descending_top_two()
    for box in BOXES:
        for dtype in (np.float64, np.int32):
            for implementation in ("CPU", "sequential", "pure"):
                test_a_box_of_a_larger_array_sorts_its_own_elements(box, dtype, implementation)
    test_numpy_sort_of_a_stepped_view_into_a_stepped_view()
    test_only_integer_keys_reach_the_integer_sort_header()
    for implementation in ("CPU", "pure", "CUDA"):
        test_a_sort_inside_a_kernel_is_refused(implementation)
    for implementation in ("CPU", "sequential", "pure"):
        test_a_host_sort_of_device_memory_is_refused(implementation)
    for dtype in (np.float64, np.int32):
        test_gpu_offload_selects_the_device_sort(dtype)
    for dtype in (np.float32, np.float64, np.int8, np.int32, np.uint64, np.bool_):
        test_the_device_sort_takes_numpys_stable_order(dtype)
    for dtype in (np.float64, np.int64):
        test_the_device_sort_of_no_one_or_strided_keys(dtype)
    for dtype in (np.float64, np.int32):
        test_the_device_sort_of_a_box_of_a_larger_array(dtype)
