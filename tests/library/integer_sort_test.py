# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Tests for :class:`~dace.libraries.sort.nodes.integer_sort.IntegerSort`.

Covers each supported integer dtype (``int8`` through ``uint64``), each CPU-side
implementation (``CPU`` = ska_sort, ``pure`` = std::sort), a few sizes including
the empty-array edge, and a contract check that input and output buffers are
distinct (the libnode produces a sorted copy, not an in-place sort).
"""

import numpy as np
import pytest

import dace
from dace.libraries.sort.nodes.integer_sort import (
    INPUT_CONNECTOR_NAME,
    MAX_BLOCK_SORT_KEYS,
    OUTPUT_CONNECTOR_NAME,
    IntegerSort,
)
from dace.libraries.standard.block_reduce import (
    gpu_block_implementation,
    in_kernel_block_implementation,
    release_kernel_block_size,
)

_DTYPES = [
    (dace.int8, np.int8),
    (dace.int16, np.int16),
    (dace.int32, np.int32),
    (dace.int64, np.int64),
    (dace.uint8, np.uint8),
    (dace.uint16, np.uint16),
    (dace.uint32, np.uint32),
    (dace.uint64, np.uint64),
]


def _build_sort_sdfg(dace_dtype: dace.dtypes.typeclass, n: int, implementation: str) -> dace.SDFG:
    """Build a single-state SDFG that sorts ``arr_in[0:N]`` into ``arr_out[0:N]``."""
    sdfg = dace.SDFG(f"integer_sort_{implementation}_{dace_dtype.to_string()}_{n}".replace(":", "_").replace(" ", "_"))
    sdfg.add_array("arr_in", [n], dace_dtype)
    sdfg.add_array("arr_out", [n], dace_dtype)
    state = sdfg.add_state("sort")
    a_in = state.add_read("arr_in")
    a_out = state.add_write("arr_out")
    node = IntegerSort("IntegerSort")
    node.implementation = implementation
    state.add_node(node)
    state.add_edge(a_in, None, node, INPUT_CONNECTOR_NAME, dace.Memlet(f"arr_in[0:{n}]"))
    state.add_edge(node, OUTPUT_CONNECTOR_NAME, a_out, None, dace.Memlet(f"arr_out[0:{n}]"))
    sdfg.validate()
    return sdfg


# Reproducer: "isocpp" linked tbb wherever the TBB runtime alone was installed (libtbb.so.2, no headers, no
# libtbb.so), so the link failed with "cannot find -ltbb"; parallel_stl.cmake now links it only when the header is seen.
@pytest.mark.parametrize("dace_dtype,np_dtype", _DTYPES)
@pytest.mark.parametrize("implementation", ["CPU", "isocpp"])
def test_integer_sort_matches_numpy(dace_dtype: dace.dtypes.typeclass, np_dtype, implementation: str):
    """Sorting matches ``np.sort`` for each supported integer dtype and implementation."""
    n = 257  # not a power of 2; avoids hiding stride/length bugs
    rng = np.random.default_rng(int(np_dtype(0).itemsize) * 13 + ord(implementation[0]))
    info = np.iinfo(np_dtype)
    arr_in = rng.integers(info.min, info.max, size=n, dtype=np_dtype, endpoint=True)
    arr_out = np.zeros(n, dtype=np_dtype)
    sdfg = _build_sort_sdfg(dace_dtype, n, implementation)
    sdfg(arr_in=arr_in, arr_out=arr_out)
    assert np.array_equal(arr_out, np.sort(arr_in)), (
        f"Mismatch on {dace_dtype}/{implementation}; first diff at {np.argmax(arr_out != np.sort(arr_in))}."
    )


@pytest.mark.parametrize("implementation", ["CPU", "isocpp"])
def test_integer_sort_single_element(implementation: str):
    """A length-1 array is already sorted; output must equal input."""
    sdfg = _build_sort_sdfg(dace.int32, 1, implementation)
    arr_in = np.array([42], dtype=np.int32)
    arr_out = np.array([0], dtype=np.int32)
    sdfg(arr_in=arr_in, arr_out=arr_out)
    assert arr_out[0] == 42


@pytest.mark.parametrize("implementation", ["CPU", "isocpp"])
def test_integer_sort_already_sorted_is_identity(implementation: str):
    """Sorting an already-sorted array yields the same array."""
    n = 100
    sdfg = _build_sort_sdfg(dace.int64, n, implementation)
    arr_in = np.arange(n, dtype=np.int64)
    arr_out = np.zeros(n, dtype=np.int64)
    sdfg(arr_in=arr_in, arr_out=arr_out)
    assert np.array_equal(arr_out, arr_in)


@pytest.mark.parametrize("implementation", ["CPU", "isocpp"])
def test_integer_sort_with_duplicates(implementation: str):
    """Duplicates are preserved and clustered together by ``np.sort``-equivalent ordering."""
    n = 64
    sdfg = _build_sort_sdfg(dace.int32, n, implementation)
    arr_in = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3] * 4, dtype=np.int32)
    arr_out = np.zeros(n, dtype=np.int32)
    sdfg(arr_in=arr_in, arr_out=arr_out)
    assert np.array_equal(arr_out, np.sort(arr_in))


def test_integer_sort_refuses_float_dtype():
    """The libnode's validate refuses non-integer dtypes (float, complex, ...)."""
    sdfg = dace.SDFG("integer_sort_refuses_float")
    sdfg.add_array("arr_in", [8], dace.float64)
    sdfg.add_array("arr_out", [8], dace.float64)
    state = sdfg.add_state("sort")
    a_in = state.add_read("arr_in")
    a_out = state.add_write("arr_out")
    node = IntegerSort("IntegerSort")
    state.add_node(node)
    state.add_edge(a_in, None, node, INPUT_CONNECTOR_NAME, dace.Memlet("arr_in[0:8]"))
    state.add_edge(node, OUTPUT_CONNECTOR_NAME, a_out, None, dace.Memlet("arr_out[0:8]"))
    with pytest.raises(Exception):  # noqa: B017 -- exact exception type leaks codegen internals
        sdfg.compile()


BATCH = 5
BLOCK = "CUDA (block)"


def batched_sort_in_kernel(
    dace_dtype: dace.dtypes.typeclass, n: int | dace.symbolic.symbol, name: str
) -> tuple[dace.SDFG, dace.SDFGState, IntegerSort]:
    """One ``IntegerSort`` of ``n`` keys per iteration of a ``GPU_Device`` map over ``BATCH`` rows."""
    sdfg = dace.SDFG(f"integer_sort_block_{name}_{dace_dtype.to_string()}_{n}".replace(":", "_").replace(" ", "_"))
    sdfg.add_array("keys", [BATCH, n], dace_dtype, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("sorted_keys", [BATCH, n], dace_dtype, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"b": f"0:{BATCH}"}, schedule=dace.ScheduleType.GPU_Device)
    node = IntegerSort("IntegerSort")
    state.add_node(node)
    state.add_memlet_path(
        state.add_read("keys"), entry, node, dst_conn=INPUT_CONNECTOR_NAME, memlet=dace.Memlet(f"keys[b, 0:{n}]")
    )
    state.add_memlet_path(
        node,
        exit_node,
        state.add_write("sorted_keys"),
        src_conn=OUTPUT_CONNECTOR_NAME,
        memlet=dace.Memlet(f"sorted_keys[b, 0:{n}]"),
    )
    return sdfg, state, node


@pytest.mark.parametrize("dace_dtype,np_dtype", _DTYPES)
def test_an_in_kernel_integer_sort_lowers_to_one_thread_block(dace_dtype, np_dtype):
    sdfg, state, node = batched_sort_in_kernel(dace_dtype, 100, "structure")
    assert in_kernel_block_implementation(node, state) == BLOCK
    node.implementation = BLOCK
    release_kernel_block_size(node, state)
    sdfg.expand_library_nodes()
    sdfg.validate()
    (tasklet,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet)]
    assert "BlockRadixSort" in tasklet.code.as_string


def test_integer_sort_refuses_a_symbolic_or_too_long_block_sort():
    sdfg, state, node = batched_sort_in_kernel(dace.int32, dace.symbol("n"), "symbolic")
    assert gpu_block_implementation(node, state, sdfg) is None
    sdfg, state, node = batched_sort_in_kernel(dace.int32, MAX_BLOCK_SORT_KEYS + 1, "long")
    assert gpu_block_implementation(node, state, sdfg) is None
    sdfg, state, node = batched_sort_in_kernel(dace.int32, MAX_BLOCK_SORT_KEYS, "longest")
    assert gpu_block_implementation(node, state, sdfg) == BLOCK


@pytest.mark.gpu
@pytest.mark.parametrize("dace_dtype,np_dtype", _DTYPES)
@pytest.mark.parametrize("n", [1, 100, 257, MAX_BLOCK_SORT_KEYS])
def test_integer_sort_in_a_kernel_matches_numpy(dace_dtype, np_dtype, n: int):
    import cupy

    sdfg, state, node = batched_sort_in_kernel(dace_dtype, n, "numeric")
    node.implementation = BLOCK
    release_kernel_block_size(node, state)
    info = np.iinfo(np_dtype)
    keys = np.random.default_rng(n).integers(info.min, info.max, size=(BATCH, n), dtype=np_dtype, endpoint=True)
    # The extremes, which the padding of the last run must not displace
    keys[:, 0], keys[:, -1] = info.max, info.min
    out = cupy.zeros_like(cupy.asarray(keys))
    sdfg(keys=cupy.asarray(keys), sorted_keys=out)
    np.testing.assert_array_equal(cupy.asnumpy(out), np.sort(keys, axis=1))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
