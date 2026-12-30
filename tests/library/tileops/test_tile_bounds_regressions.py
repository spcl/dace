# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Remainder tiles preserve their bounds and leave lanes outside each tile untouched."""

import contextlib
from collections.abc import Iterator

import numpy as np
import pytest

import dace
from dace.libraries.tileops import TileBinop, TileIota, TileMMA, TileReduce
from dace.libraries.tileops.dispatch import ISA, TileGroup
from dace.libraries.tileops.nodes.tile_op import TileOp


@contextlib.contextmanager
def experimental_gpu_code() -> Iterator[None]:
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        yield


def prepare_gpu(sdfg: dace.SDFG) -> None:
    sdfg.apply_gpu_transformations()
    for node, node_state in sdfg.all_nodes_recursive():
        if isinstance(node, TileOp):
            node.group = TileGroup.BLOCK
            node.target_isa = ISA.CUDA


def run_on_gpu(sdfg: dace.SDFG, **arguments) -> str:
    with experimental_gpu_code():
        sdfg(**arguments)
        return "\n".join(
            obj.clean_code for obj in sdfg.generate_code() if obj.target.target_name in ("cuda", "experimental_cuda")
        )


@pytest.mark.gpu
def test_axis_reduction_projects_bounds_onto_the_kept_dimensions():
    rows, cols = dace.symbol("rows"), dace.symbol("cols")
    sdfg = dace.SDFG("tile_axis_reduction_kept_bounds")
    sdfg.add_symbol("cols", dace.int64)
    sdfg.add_symbol("rows", dace.int32)
    sdfg.add_array("D", (rows + 1,), dace.float64)
    sdfg.add_array("T", (2, 4), dace.float64, transient=True, storage=dace.StorageType.Register)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("tiles", {"r": "0:rows:2", "c": "0:cols:4"})
    tile = state.add_access("T")
    fill = TileIota("fill", widths=(2, 4), expr="10.0 * __l0 + __l1")
    reduce = TileReduce("rowsum", widths=(2, 4), op="+", axis=1)
    for node in (fill, reduce):
        node.lane_bounds = ["rows-r", "cols-c"]
    state.add_nedge(entry, fill, dace.Memlet())
    state.add_edge(fill, "_dst", tile, None, dace.Memlet("T[0:2,0:4]"))
    state.add_edge(tile, None, reduce, "_src", dace.Memlet("T[0:2,0:4]"))
    # The final tile may write only part of this memlet, so its untouched initial values are significant.
    state.add_memlet_path(
        reduce,
        exit_node,
        state.add_write("D"),
        src_conn="_dst",
        memlet=dace.Memlet("D[r:r+2]", dynamic=True),
    )
    prepare_gpu(sdfg)

    output = np.full(4, -7.0)
    run_on_gpu(sdfg, D=output, rows=3, cols=4)

    np.testing.assert_array_equal(output, [6.0, 46.0, 6.0, -7.0])


@pytest.mark.gpu
def test_a_partial_isa_chunk_is_evaluated_lane_by_lane():
    size = dace.symbol("size")
    sdfg = dace.SDFG("tile_partial_isa_chunk")
    sdfg.add_symbol("size", dace.int32)
    for name in ("A", "B", "D"):
        sdfg.add_array(name, (size + 2,), dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("tiles", {"i": "0:size:4"})
    add = TileBinop("add", widths=(4,), op="+")
    add.lanes_per_thread = 2
    add.lane_bounds = ["size-i"]
    state.add_memlet_path(state.add_read("A"), entry, add, dst_conn="_a", memlet=dace.Memlet("A[i:i+4]"))
    state.add_memlet_path(state.add_read("B"), entry, add, dst_conn="_b", memlet=dace.Memlet("B[i:i+4]"))
    state.add_memlet_path(
        add,
        exit_node,
        state.add_write("D"),
        src_conn="_c",
        memlet=dace.Memlet("D[i:i+4]", dynamic=True),
    )
    prepare_gpu(sdfg)

    a = np.arange(1.0, 8.0)
    b = 10.0 * a
    output = np.full(7, -7.0)
    run_on_gpu(sdfg, A=a, B=b, D=output, size=5)

    np.testing.assert_array_equal(output, [11.0, 22.0, 33.0, 44.0, 55.0, -7.0, -7.0])


@pytest.mark.gpu
@pytest.mark.parametrize(
    "bounds,m_bound,k_bound,n_bound",
    [((1, 2, 2), 1, 2, 2), ((2, 2, 1), 2, 2, 1), ((2, 1, 2), 2, 1, 2)],
    ids=["M", "N", "K"],
)
def test_mma_bounds_each_dimension_independently(
    bounds: tuple[int, int, int], m_bound: int, k_bound: int, n_bound: int
):
    sdfg = dace.SDFG(f"tile_mma_bounds_{m_bound}_{k_bound}_{n_bound}")
    for name in ("A", "B", "D"):
        sdfg.add_array(name, (2, 2), dace.float64)
    state = sdfg.add_state(is_start_block=True)
    entry, exit_node = state.add_map("tiles", {"i": "0:1"})
    mma = TileMMA("mma", widths=(2, 2, 2), beta=0)
    mma.lane_bounds = [str(bound) for bound in bounds]
    state.add_memlet_path(state.add_read("A"), entry, mma, dst_conn="_a", memlet=dace.Memlet("A[0:2,0:2]"))
    state.add_memlet_path(state.add_read("B"), entry, mma, dst_conn="_b", memlet=dace.Memlet("B[0:2,0:2]"))
    state.add_memlet_path(
        mma,
        exit_node,
        state.add_write("D"),
        src_conn="_c",
        memlet=dace.Memlet("D[0:2,0:2]", dynamic=True),
    )
    prepare_gpu(sdfg)

    a = np.arange(1.0, 5.0).reshape(2, 2)
    b = np.array([[2.0, 3.0], [5.0, 7.0]])
    output = np.full((2, 2), -7.0)
    run_on_gpu(sdfg, A=a, B=b, D=output)

    expected = np.full((2, 2), -7.0)
    expected[:m_bound, :n_bound] = (a[:, :k_bound] @ b[:k_bound, :])[:m_bound, :n_bound]
    np.testing.assert_array_equal(output, expected)


if __name__ == "__main__":
    test_axis_reduction_projects_bounds_onto_the_kept_dimensions()
    test_a_partial_isa_chunk_is_evaluated_lane_by_lane()
    for bounds, m_bound, k_bound, n_bound in ((1, 2, 2), 1, 2, 2), ((2, 2, 1), 2, 2, 1), ((2, 1, 2), 2, 1, 2):
        test_mma_bounds_each_dimension_independently(bounds, m_bound, k_bound, n_bound)
