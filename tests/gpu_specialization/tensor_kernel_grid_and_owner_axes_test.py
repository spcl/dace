# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for 3-D GPU grid folding past GRID_YZ_LIMIT and guarded/sliced owner-axes splitting."""

import re
import types
import unittest.mock

import pytest

import dace
from dace import dtypes, symbolic
from dace.codegen.targets.experimental_cuda_helpers import kernel_codegen
from dace.codegen.targets.experimental_cuda_helpers.kernel_codegen import (
    GRID_YZ_LIMIT,
    fold_grid,
    kernel_block_index,
)
from dace.transformation.passes.gpu_specialization.block_tile_kernels import BlockTileKernels
from dace.transformation.passes.gpu_specialization.owner_axes_to_threads import OwnerAxesToThreads


def launched_blocks(grid: list, folded, sizes: dict[str, int]) -> list[tuple[int, ...]]:
    """The original ``(x, y, z)`` block of every launched block, in the order the device starts them."""
    exprs = [
        re.sub(r"static_cast<\w+>", "", kernel_block_index(i, [1, 1, 1], False, 1, 1, dtypes.int64, folded))
        for i in range(3)
    ]
    dims = [int(symbolic.evaluate(g, sizes)) for g in grid]
    dim = types.SimpleNamespace(x=dims[0], y=dims[1], z=dims[2])
    return [
        tuple(
            eval(e.replace("/", "//"), {**sizes, "gridDim": dim, "blockIdx": types.SimpleNamespace(x=x, y=y, z=z)})
            for e in exprs
        )
        for z in range(dims[2])
        for y in range(dims[1])
        for x in range(dims[0])
    ]


# Reproducer (never remove): packing z into x started the blocks of a stencil in the order x, z, y, which cost
# icon_gather half its speed on an RTX 3090
@pytest.mark.parametrize("shape", [(1, 4, 11), (3, 2, 11), (3, 11, 2), (3, 11, 7)])
def test_a_folded_3d_grid_keeps_the_order_of_its_blocks(shape):
    names = ("GX", "GY", "GZ")
    x, y, z = (n if n == 1 else dace.symbol(s, dtype=dace.int64, positive=True) for s, n in zip(names, shape))
    sizes = dict(zip(names, shape))
    with unittest.mock.patch.object(kernel_codegen, "GRID_YZ_LIMIT", 5):
        grid, folded = fold_grid("cuda", [x, y, z], [1, 1, 1], allowed=True)
    assert folded is not None
    assert all(int(symbolic.evaluate(g, sizes)) <= 5 for g in grid[1:])
    inside = [block for block in launched_blocks(grid, folded, sizes) if block[2] < shape[2]]
    assert inside == [(i, j, k) for k in range(shape[2]) for j in range(shape[1]) for i in range(shape[0])]


def test_a_3d_grid_within_the_limits_is_launched_as_it_is():
    """seissol_batched_gemm: dim3(1, 84, int_ceil(batch, 2)) exceeds gridDim.z at batch=184005, a literal one not."""
    batch = dace.symbol("batch", dtype=dace.int64, positive=True)
    grid, folded = fold_grid("cuda", [1, 84, symbolic.int_ceil(batch, 2)], [16, 1, 2], allowed=True)
    assert folded is not None and grid[0] == 84
    assert fold_grid("cuda", [8, 84, GRID_YZ_LIMIT], [16, 1, 2], allowed=True) == ([8, 84, GRID_YZ_LIMIT], None)


def test_owner_axes_splits_guarded_slice_wcr_and_block_tile_leaves_it_sequential():
    """Reproducer for scattering_self_energies / omen_distributed: a guarded WCR accumulating into a fixed tile
    ``Sigma[k, E, a, 0:4, 0:4]`` splits the reduced axes into an inner Sequential map that BlockTileKernels does not
    re-parallelize across 256 lanes (which raced on Sigma and multiplied per-thread scratch by 256x)."""
    nk, ne, na, nq, nw = (dace.symbol(s, dtype=dace.int64, positive=True) for s in ("NK", "NE", "NA", "NQ", "NW"))
    sdfg = dace.SDFG("guarded_slice_wcr")
    sdfg.add_array("A", [nk, ne, nq, nw, na, 4], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("Sigma", [nk, ne, na, 4], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state("main", is_start_block=True)

    me, mx = state.add_map(
        "outer",
        {"k": "0:NK", "E": "0:NE", "q": "0:NQ", "w": "0:NW", "a": "0:NA"},
        schedule=dtypes.ScheduleType.GPU_Device,
    )
    body = dace.SDFG("body")
    body.add_array("src", [4], dace.float64, storage=dtypes.StorageType.GPU_Global)
    body.add_array("dst", [4], dace.float64, storage=dtypes.StorageType.GPU_Global)
    body.add_symbol("E", dtypes.int64)
    body.add_symbol("w", dtypes.int64)
    cb = dace.sdfg.state.ConditionalBlock("guard", sdfg=body, parent=body)
    then_cfg = dace.sdfg.state.ControlFlowRegion("then", sdfg=body)
    st = then_cfg.add_state("add", is_start_block=True)
    st.add_mapped_tasklet(
        "tile_add",
        {"t": "0:4"},
        {"x": dace.Memlet("src[t]")},
        "y = x",
        {"y": dace.Memlet("dst[t]", wcr="lambda a, b: a + b")},
        external_edges=True,
        schedule=dtypes.ScheduleType.Sequential,
    )
    cb.add_branch(dace.properties.CodeBlock("E >= w"), then_cfg)
    body.add_node(cb, is_start_block=True)

    ns = state.add_nested_sdfg(body, {"src"}, {"dst"}, symbol_mapping={"E": "E", "w": "w"})
    state.add_memlet_path(state.add_read("A"), me, ns, dst_conn="src", memlet=dace.Memlet("A[k, E, q, w, a, 0:4]"))
    wcr_memlet = dace.Memlet("Sigma[k, E, a, 0:4]", wcr="lambda a, b: a + b", dynamic=True)
    state.add_memlet_path(ns, mx, state.add_write("Sigma"), src_conn="dst", memlet=wcr_memlet)

    assert OwnerAxesToThreads().apply_pass(sdfg, {}) == 1
    assert me.map.params == ["k", "E", "a"]
    # Inner reduced map over (q, w) must stay Sequential and NOT be block-tiled across 256 lanes
    assert not BlockTileKernels().apply_pass(sdfg, {})
    assert not any(
        isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_ThreadBlock
        for n, _ in sdfg.all_nodes_recursive()
    )
