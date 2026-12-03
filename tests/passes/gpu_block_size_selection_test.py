# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Structural tests for domain-matched GPU device-map block-size selection.

None of these need a GPU: they build SDFGs, run the selection pass, and inspect
``map.gpu_block_size`` -- pure SDFG manipulation.
"""

import pytest

import dace
from dace import dtypes, nodes, subsets
from dace.codegen.common import gpu_warp_size
from dace.transformation.passes.gpu_block_size_selection import (
    domain_matched_block,
    pick_gpu_block_size,
    select_gpu_device_block_size,
    unit_stride_counts,
)

N = dace.symbol("N")
M = dace.symbol("M")

#: The expected shapes: a line of 256; without the lane floor (``min_lanes=1``) a square of 256 and rectangles
#: following a skewed domain.
BLOCK_1D = [256, 1, 1]


def block_2d() -> list[int]:
    """A square or large 2-D domain's block on the active backend: half a warp wide, 256 threads."""
    lanes = gpu_warp_size() // 2
    return [lanes, 256 // lanes, 1]


BLOCK_2D_SQUARE = [16, 16, 1]
#: ``i`` over 256, ``j`` (contiguous, ``x``) over 1024: four times as wide on ``x``.
BLOCK_2D_WIDE_X = [32, 8, 1]
BLOCK_2D_WIDE_Y = [8, 32, 1]


def make_device_map(params, ranges):
    """A bare ``GPU_Device`` ``Map`` with the given params and (b, e, s) ranges."""
    return nodes.Map("kernel", list(params), subsets.Range(list(ranges)), schedule=dtypes.ScheduleType.GPU_Device)


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_pick_block_size_1d():
    m = make_device_map(["i"], [(0, N - 1, 1)])
    assert pick_gpu_block_size(m) == BLOCK_1D


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_pick_block_size_2d_square_symbolic():
    # Symbolic extents are assumed large and roughly equal -> square block.
    m = make_device_map(["i", "j"], [(0, N - 1, 1), (0, M - 1, 1)])
    assert pick_gpu_block_size(m, min_lanes=1) == BLOCK_2D_SQUARE


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_pick_block_size_2d_square_constant():
    m = make_device_map(["i", "j"], [(0, 1023, 1), (0, 1023, 1)])
    assert pick_gpu_block_size(m, min_lanes=1) == BLOCK_2D_SQUARE


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_pick_block_size_2d_skewed_last_dim_wide():
    # Last (contiguous, threadIdx.x) dimension is 4x larger -> 32 on x.
    m = make_device_map(["i", "j"], [(0, 255, 1), (0, 1023, 1)])
    assert pick_gpu_block_size(m, min_lanes=1) == BLOCK_2D_WIDE_X


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_pick_block_size_2d_skewed_outer_dim_wide():
    # Outer (threadIdx.y) dimension is 4x larger -> 32 on y.
    m = make_device_map(["i", "j"], [(0, 4095, 1), (0, 1023, 1)])
    assert pick_gpu_block_size(m, min_lanes=1) == BLOCK_2D_WIDE_Y
    # A constant x of 256 fits one block: it is the block, the outer dimension the grid.
    m = make_device_map(["i", "j"], [(0, 1023, 1), (0, 255, 1)])
    assert pick_gpu_block_size(m, min_lanes=1) == [256, 1, 1]


def make_wcr_reduction_sdfg():
    """A one-state SDFG with a 1-D ``GPU_Device`` map that accumulates into ``s`` via a WCR
    out of the map exit -- the tree-reduction shape."""
    sdfg = dace.SDFG("wcrred")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    state = sdfg.add_state()
    a = state.add_access("a")
    s = state.add_access("s")
    me, mx = state.add_map("kernel", {"i": "0:N"}, schedule=dtypes.ScheduleType.GPU_Device)
    t = state.add_tasklet("acc", {"inp"}, {"out"}, "out = inp")
    state.add_memlet_path(a, me, t, dst_conn="inp", memlet=dace.Memlet("a[i]"))
    state.add_memlet_path(t, mx, s, src_conn="out", memlet=dace.Memlet("s[0]", wcr="lambda x, y: x + y"))
    return sdfg, me.map


def test_tree_reduction_wcr_map_gets_deep_block():
    # A WCR-reduction device map (tree_reduction on) takes the deep 512-thread block, not the
    # 1-D 128 default, so the block-reduce folds more of the reduction per block.
    sdfg, m = make_wcr_reduction_sdfg()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        with dace.config.set_temporary("compiler", "emit_tree_reductions", value=True):
            select_gpu_device_block_size(sdfg)
    assert m.gpu_block_size == [512, 1, 1]


def test_wcr_map_uses_default_block_when_tree_reduction_off():
    # Legacy codegen with the flag off: the WCR write is a plain atomic, not a block tree-reduce,
    # so the map keeps the ordinary 1-D default block.
    sdfg, m = make_wcr_reduction_sdfg()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="legacy"):
        with dace.config.set_temporary("compiler", "emit_tree_reductions", value=False):
            select_gpu_device_block_size(sdfg)
    assert m.gpu_block_size == BLOCK_1D


def test_experimental_codegen_gets_deep_block_with_the_flag_off():
    # ``compiler.emit_tree_reductions`` is legacy-only: the experimental CUDA target always folds
    # the WCR through gpucub::BlockReduce, so the map still wants the deep block with the flag off.
    sdfg, m = make_wcr_reduction_sdfg()
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        with dace.config.set_temporary("compiler", "emit_tree_reductions", value=False):
            select_gpu_device_block_size(sdfg)
    assert m.gpu_block_size == [512, 1, 1]


def make_row_reduction_sdfg(target: str):
    """A 2-D ``GPU_Device`` map over ``(i, j)`` accumulating ``a[i, j]`` into ``target`` via a WCR."""
    sdfg = dace.SDFG("rowred")
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_array("s", [N], dace.float64)
    state = sdfg.add_state()
    me, mx = state.add_map("kernel", {"i": "0:N", "j": "0:N"}, schedule=dtypes.ScheduleType.GPU_Device)
    t = state.add_tasklet("acc", {"inp"}, {"out"}, "out = inp")
    state.add_memlet_path(state.add_access("a"), me, t, dst_conn="inp", memlet=dace.Memlet("a[i, j]"))
    state.add_memlet_path(
        t, mx, state.add_access("s"), src_conn="out", memlet=dace.Memlet(target, wcr="lambda x, y: x + y")
    )
    return sdfg, me.map


def test_a_row_reduction_gets_a_one_row_block():
    """``s[i] += a[i, j]``: a 512 x 1 block holds ``i`` fixed, so the row is one accumulator of the block."""
    sdfg, m = make_row_reduction_sdfg("s[i]")
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        select_gpu_device_block_size(sdfg)
    assert m.gpu_block_size == [512, 1, 1]


def test_a_column_reduction_keeps_the_domain_block():
    """``s[j] += a[i, j]``: ``j`` runs along the block's lanes, so no block shares one target."""
    sdfg, m = make_row_reduction_sdfg("s[j]")
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        select_gpu_device_block_size(sdfg)
    assert m.gpu_block_size != [512, 1, 1]


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_pick_block_size_2d_mild_ratio_leans_toward_the_wider_axis():
    m = make_device_map(["i", "j"], [(0, 599, 1), (0, 1023, 1)])
    assert pick_gpu_block_size(m, min_lanes=1) == [16, 16, 1]
    m = make_device_map(["i", "j"], [(0, 299, 1), (0, 1023, 1)])
    assert pick_gpu_block_size(m, min_lanes=1) == [32, 8, 1]


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_pick_block_size_3d_is_a_cube():
    m = make_device_map(["i", "j", "k"], [(0, N - 1, 1), (0, N - 1, 1), (0, N - 1, 1)])
    assert pick_gpu_block_size(m, min_lanes=1) == [8, 8, 8]


@pytest.mark.parametrize("backend, lanes", [("cuda", 16), ("hip", 32)])
def test_the_coalesced_axis_starts_at_half_a_warp(backend: str, lanes: int):
    """Half a warp of contiguous elements per load (16 on NVIDIA, 32 on a CDNA wavefront), wherever the domain is that
    wide; the rest of the block still follows the domain, and ``block_min_lanes`` only raises the floor."""
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        assert pick_gpu_block_size(make_device_map(["i", "j"], [(0, N - 1, 1), (0, M - 1, 1)])) == [
            lanes,
            256 // lanes,
            1,
        ]
        assert pick_gpu_block_size(make_device_map(["i", "j"], [(0, N - 1, 1), (0, 1023, 1)])) == [
            lanes,
            256 // lanes,
            1,
        ]
        assert (
            pick_gpu_block_size(make_device_map(["i", "j", "k"], [(0, N - 1, 1)] * 3))
            == {16: [16, 8, 4], 32: [32, 4, 4]}[lanes]
        )
        # The unit-stride axis takes the lanes, not ``x``; an axis narrower than the floor keeps its extent.
        assert domain_matched_block([N, N], [0, 1]) == [256 // lanes, lanes, 1]
        assert domain_matched_block([8, N]) == [8, 32, 1]
        with dace.config.set_temporary("compiler", "cuda", "block_min_lanes", value=64):
            assert domain_matched_block([N, N]) == [64, 4, 1]
        with dace.config.set_temporary("compiler", "cuda", "block_min_lanes", value=1):
            assert domain_matched_block([N, N]) == [lanes, 256 // lanes, 1]


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_pick_block_size_4d_leaves_default():
    m = make_device_map(["i", "j", "k", "l"], [(0, N - 1, 1)] * 4)
    assert pick_gpu_block_size(m) is None


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_a_small_axis_hands_its_threads_to_the_unit_stride_axis():
    """An axis of four takes no thread past a symbolic one; of the two symbolic axes the one indexed at unit stride
    more often takes the extra doubling."""
    assert domain_matched_block([N, 4, N], [2, 0, 1], min_lanes=1) == [32, 1, 16]
    assert domain_matched_block([N, 4, N], [1, 0, 2], min_lanes=1) == [16, 1, 32]


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_a_domain_smaller_than_the_block_keeps_only_the_threads_it_uses():
    assert domain_matched_block([100]) == [128, 1, 1]
    assert domain_matched_block([3, 5]) == [4, 8, 1]


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_every_block_stays_in_the_thread_band():
    """256 to 512 threads wherever the domain can fill them, at most three axes."""
    for params, ranges in (
        (["i"], [(0, N - 1, 1)]),
        (["i", "j"], [(0, N - 1, 1), (0, M - 1, 1)]),
        (["i", "j"], [(0, 1023, 1), (0, 7, 1)]),
        (["i", "j"], [(0, 7, 1), (0, 1023, 1)]),
        (["i", "j", "k"], [(0, N - 1, 1), (0, 63, 1), (0, 1, 1)]),
    ):
        block = pick_gpu_block_size(make_device_map(params, ranges))
        assert 256 <= block[0] * block[1] * block[2] <= 512, block


@pytest.mark.parametrize("backend, wavefront", [("cuda", 32), ("hip", 64)])
def test_a_constant_thread_axis_that_fits_a_block_is_the_block(backend: str, wavefront: int):
    """CloudSC's NPROMA of 64 under the symbolic block count: one column block per CTA, not two CTAs of 32 lanes; a
    narrower one than the coalesced floor is no thread axis of its own, a wider one than 512 keeps the 256 band."""
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        assert domain_matched_block([64, N]) == [64, max(1, wavefront // 64), 1]
        assert domain_matched_block([512, N]) == [512, 1, 1]
        assert domain_matched_block([8, N]) == [8, 256 // 8, 1]
        assert domain_matched_block([1024, N]) == [{32: 16, 64: 32}[wavefront], 256 // {32: 16, 64: 32}[wavefront], 1]


def build_2d_map_sdfg(schedule):
    """Minimal SDFG: one 64x64 map writing a 2-D array on the given schedule."""
    sdfg = dace.SDFG("single_map_build_2d_map_sdfg")
    sdfg.add_array("A", [64, 64], dace.float64)
    state = sdfg.add_state()
    _, me, _ = state.add_mapped_tasklet(
        "kernel",
        {"i": "0:64", "j": "0:64"},
        {},
        "o = 1.0",
        {"o": dace.Memlet("A[i, j]")},
        schedule=schedule,
        external_edges=True,
    )
    return sdfg, me


def device_maps(sdfg):
    return [
        n.map
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
    ]


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_pass_assigns_2d_square():
    sdfg, _ = build_2d_map_sdfg(dtypes.ScheduleType.GPU_Device)
    assigned = select_gpu_device_block_size(sdfg)
    # 64 x 64: the constant x of 64 is the block, the rows the grid
    assert assigned == {"kernel_map": [64, 1, 1]}
    assert device_maps(sdfg)[0].gpu_block_size == [64, 1, 1]


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_pass_does_not_override_user_block_size():
    sdfg, me = build_2d_map_sdfg(dtypes.ScheduleType.GPU_Device)
    me.map.gpu_block_size = [8, 8, 1]
    assert select_gpu_device_block_size(sdfg) == {}
    assert device_maps(sdfg)[0].gpu_block_size == [8, 8, 1]


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_pass_ignores_cpu_map():
    sdfg, _ = build_2d_map_sdfg(dtypes.ScheduleType.CPU_Multicore)
    assert select_gpu_device_block_size(sdfg) == {}


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_gpu_transform_end_to_end():
    # Build a plain 2-D map, GPU-transform the SDFG, then select block sizes.
    @dace.program
    def prog2d(a: dace.float64[N, N]):
        for i, j in dace.map[0:N, 0:N]:
            a[i, j] = 1.0

    sdfg = prog2d.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    dmaps = device_maps(sdfg)
    assert len(dmaps) == 1
    assert dmaps[0].gpu_block_size is None  # transform leaves it unset
    select_gpu_device_block_size(sdfg)
    assert dmaps[0].gpu_block_size == block_2d()


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_gpu_transform_1d_end_to_end():

    @dace.program
    def prog1d(a: dace.float64[N]):
        for i in dace.map[0:N]:
            a[i] = 1.0

    sdfg = prog1d.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations()
    dmaps = device_maps(sdfg)
    assert len(dmaps) == 1
    select_gpu_device_block_size(sdfg)
    assert dmaps[0].gpu_block_size == BLOCK_1D


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_config_default_block_size_is_128():
    assert dace.Config.get("compiler", "cuda", "default_block_size") == "128,1,1"


def build_kernel_over_inner_map(inner_schedule, warp_tile=False):
    """A ``GPU_Device`` map over ``i`` wrapping a second map over ``t`` -- the shape a kernel has
    once something below it owns, or is about to own, the thread-block level."""
    sdfg = dace.SDFG("kernel_over_tile")
    sdfg.add_array("A", [64, 64], dace.float64)
    state = sdfg.add_state()
    a = state.add_access("A")
    outer_entry, outer_exit = state.add_map("kernel", {"i": "0:64"}, schedule=dtypes.ScheduleType.GPU_Device)
    inner_entry, inner_exit = state.add_map("tile", {"t": "0:64"}, schedule=inner_schedule)
    inner_entry.map.is_warp_tile = warp_tile
    tasklet = state.add_tasklet("write", {}, {"o"}, "o = 1.0")
    # Empty memlets down the entry chain: the tasklet reads nothing, so these edges carry no data
    # and only place it inside both scopes.
    state.add_nedge(outer_entry, inner_entry, dace.Memlet())
    state.add_nedge(inner_entry, tasklet, dace.Memlet())
    state.add_memlet_path(tasklet, inner_exit, outer_exit, a, src_conn="o", memlet=dace.Memlet("A[i, t]"))
    sdfg.validate()
    return sdfg, outer_entry.map, inner_entry.map


def test_pass_skips_a_kernel_that_already_has_a_thread_block_map():
    # The kernel takes its block from the inner map. A declared size on top of that is the pair
    # codegen refuses.
    sdfg, kernel, _ = build_kernel_over_inner_map(dtypes.ScheduleType.GPU_ThreadBlock)
    assert select_gpu_device_block_size(sdfg) == {}
    assert kernel.gpu_block_size is None


def test_pass_skips_a_kernel_whose_warp_tile_is_not_promoted_yet():
    # ``is_warp_tile`` on a sequentialized map is a thread-block map ``PromoteWarpTiles`` has not
    # created yet -- it runs in codegen preprocessing, after this pass. Sizing the kernel now is the
    # same conflict, deferred until the promotion happens.
    sdfg, kernel, tile = build_kernel_over_inner_map(dtypes.ScheduleType.Sequential, warp_tile=True)
    assert select_gpu_device_block_size(sdfg) == {}
    assert kernel.gpu_block_size is None
    # The skip is all this pass does about the tag; promoting is not its job.
    assert tile.schedule == dtypes.ScheduleType.Sequential


def test_pass_still_sizes_a_kernel_over_an_untagged_sequential_map():
    # No tag and no thread-block schedule: nothing under the kernel will ever own the block, so the
    # 1-D domain takes the ordinary default.
    sdfg, kernel, _ = build_kernel_over_inner_map(dtypes.ScheduleType.Sequential)
    # A 64-iteration kernel keeps the 64 threads it can use.
    assert select_gpu_device_block_size(sdfg) == {"kernel": [64, 1, 1]}
    assert kernel.gpu_block_size == [64, 1, 1]


def test_a_pending_warp_tile_reaches_codegen_without_a_block_size_conflict():
    """End to end: size the kernel, then let codegen preprocessing promote the warp tile.

    ``PromoteWarpTiles`` runs inside ``GPUCodegenPreprocessPipeline``, so the thread-block map
    appears after this pass has already run. While the pass also claimed such a kernel, the two
    sizes disagreed and ``InferGPUGridAndBlockSize`` refused the pair -- rightly, because the kernel
    would have launched 128 threads and indexed 64.
    """
    sdfg, kernel, _ = build_kernel_over_inner_map(dtypes.ScheduleType.Sequential, warp_tile=True)
    for desc in sdfg.arrays.values():
        desc.storage = dtypes.StorageType.GPU_Global
    select_gpu_device_block_size(sdfg)
    assert kernel.gpu_block_size is None
    with dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental"):
        code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    # The tile is what sizes the block: 64 threads on x, and the launch dimensions say so.
    assert "dim3(64, 1, 1)" in code, code


def test_the_z_axis_stays_within_the_last_dimension_limit():
    """A 3-D map whose only wide axis is the outermost puts that axis on z, which holds at most
    ``compiler.cuda.block_size_lastdim_limit`` threads; past it the kernel cannot launch (seissol_tensor_contraction
    asked for 512)."""
    limit = dace.Config.get("compiler", "cuda", "block_size_lastdim_limit")
    assert domain_matched_block([1, 1, dace.symbol("N")]) == [1, 1, limit]


# Reproducer: canon: schedule-aware finalize + perf/correctness fixes (snapshot) (9501372125)
def test_pass_is_idempotent():
    sdfg, _ = build_2d_map_sdfg(dtypes.ScheduleType.GPU_Device)
    select_gpu_device_block_size(sdfg)
    # Re-running assigns nothing (already set) and preserves the value.
    assert select_gpu_device_block_size(sdfg) == {}
    assert device_maps(sdfg)[0].gpu_block_size == [64, 1, 1]


# Reproducer: a kernel whose body is a nested SDFG (ICON velocity tendencies through dace-fortran) hid its accesses
# from the count, so the last parameter (the level, strided in a Fortran array) became threadIdx.x and every warp
# load was uncoalesced
def test_a_nested_body_decides_the_unit_stride_parameter():
    inner = dace.SDFG("unit_stride_nested_body")
    inner.add_array("a", [N, M], dace.float64, strides=[1, N])
    inner.add_array("b", [N, M], dace.float64, strides=[1, N])
    body = inner.add_state()
    task = body.add_tasklet("scale", {"x"}, {"y"}, "y = 2 * x")
    body.add_edge(body.add_read("a"), None, task, "x", dace.Memlet("a[jc, jk]"))
    body.add_edge(task, "y", body.add_write("b"), None, dace.Memlet("b[jc, jk]"))

    sdfg = dace.SDFG("unit_stride_nested_kernel")
    sdfg.add_array("a", [N, M], dace.float64, strides=[1, N])
    sdfg.add_array("b", [N, M], dace.float64, strides=[1, N])
    state = sdfg.add_state()
    entry, exit_node = state.add_map("cols", {"jc": "0:N", "jk": "0:M"}, schedule=dtypes.ScheduleType.GPU_Device)
    nested = state.add_nested_sdfg(inner, {"a": None}, {"b": None}, symbol_mapping={"jc": "jc", "jk": "jk", "N": "N"})
    state.add_memlet_path(state.add_read("a"), entry, nested, dst_conn="a", memlet=dace.Memlet("a[0:N, 0:M]"))
    state.add_memlet_path(nested, exit_node, state.add_write("b"), src_conn="b", memlet=dace.Memlet("b[0:N, 0:M]"))
    sdfg.validate()
    # CUDA order: x is the last parameter (jk), y is jc; both accesses index jc at unit stride
    assert unit_stride_counts(sdfg, state, entry) == [0, 2]


if __name__ == "__main__":
    test_pick_block_size_1d()
    test_pick_block_size_2d_square_symbolic()
    test_pick_block_size_2d_square_constant()
    test_pick_block_size_2d_skewed_last_dim_wide()
    test_pick_block_size_2d_skewed_outer_dim_wide()
    test_pick_block_size_2d_mild_ratio_leans_toward_the_wider_axis()
    test_pick_block_size_3d_is_a_cube()
    test_the_coalesced_axis_starts_at_half_a_warp("cuda", 16)
    test_the_coalesced_axis_starts_at_half_a_warp("hip", 32)
    test_pick_block_size_4d_leaves_default()
    test_a_small_axis_hands_its_threads_to_the_unit_stride_axis()
    test_a_domain_smaller_than_the_block_keeps_only_the_threads_it_uses()
    test_every_block_stays_in_the_thread_band()
    test_pass_assigns_2d_square()
    test_pass_does_not_override_user_block_size()
    test_pass_ignores_cpu_map()
    test_gpu_transform_end_to_end()
    test_gpu_transform_1d_end_to_end()
    test_config_default_block_size_is_128()
    test_the_z_axis_stays_within_the_last_dimension_limit()
    test_pass_is_idempotent()
    test_pass_skips_a_kernel_that_already_has_a_thread_block_map()
    test_pass_skips_a_kernel_whose_warp_tile_is_not_promoted_yet()
    test_pass_still_sizes_a_kernel_over_an_untagged_sequential_map()
    test_a_pending_warp_tile_reaches_codegen_without_a_block_size_conflict()
    test_tree_reduction_wcr_map_gets_deep_block()
    test_wcr_map_uses_default_block_when_tree_reduction_off()
    test_experimental_codegen_gets_deep_block_with_the_flag_off()
    test_a_nested_body_decides_the_unit_stride_parameter()
    print("OK")
