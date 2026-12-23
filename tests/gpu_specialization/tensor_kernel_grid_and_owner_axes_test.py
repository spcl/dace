# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for 3-D GPU grid folding past GRID_YZ_LIMIT and guarded/sliced owner-axes splitting."""

import sympy

import dace
from dace import dtypes, symbolic
from dace.codegen.targets.experimental_cuda_helpers.kernel_codegen import (
    GRID_YZ_LIMIT,
    fold_grid,
    kernel_block_index,
)
from dace.transformation.passes.gpu_specialization.block_tile_kernels import BlockTileKernels
from dace.transformation.passes.gpu_specialization.owner_axes_to_threads import OwnerAxesToThreads


def test_fold_grid_packs_3d_z_over_limit_into_x():
    """Reproducer for seissol_batched_gemm: dim3(1, 84, int_ceil(batch, 2)) exceeds gridDim.z <= 65535 at batch=184005."""
    batch = dace.symbol("batch", dtype=dace.int64, positive=True)
    gz = symbolic.int_ceil(batch, 2)
    grid, folded = fold_grid("cuda", [1, 84, gz], [16, 1, 2], allowed=True)
    assert folded is not None
    assert grid == [gz, 84, 1]
    assert kernel_block_index(0, [16, 1, 2], False, 1, 1, dtypes.int64, folded) == "0"
    assert "blockIdx.y" in kernel_block_index(1, [16, 1, 2], False, 1, 1, dtypes.int64, folded)
    assert "blockIdx.x" in kernel_block_index(2, [16, 1, 2], False, 1, 1, dtypes.int64, folded)


def test_fold_grid_packs_3d_z_and_folds_symbolic_y():
    """When both y and z in a 3-D grid may exceed 65535, z packs into x and y folds into (y, z)."""
    nx, ny, nz = (dace.symbol(s, dtype=dace.int64, positive=True) for s in ("NX", "NY", "NZ"))
    grid, folded = fold_grid("cuda", [nx, ny, nz], [16, 4, 8], allowed=True)
    assert folded is not None
    assert grid == [nx * nz, sympy.Min(ny, GRID_YZ_LIMIT), symbolic.int_ceil(ny, GRID_YZ_LIMIT)]
    bx = kernel_block_index(0, [16, 4, 8], False, 1, 1, dtypes.int64, folded)
    by = kernel_block_index(1, [16, 4, 8], False, 1, 1, dtypes.int64, folded)
    bz = kernel_block_index(2, [16, 4, 8], False, 1, 1, dtypes.int64, folded)
    assert "blockIdx.x" in bx and "%" in bx
    assert "blockIdx.y" in by and "blockIdx.z" in by
    assert "blockIdx.x" in bz and "/" in bz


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
