# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""OrderKernelAxes: the contiguous axis of a kernel is ``threadIdx.x``, the next two strides are y and z."""

import itertools
import re

import numpy as np
import pytest

import dace
from dace import dtypes, nodes
from dace.libraries.standard.nodes.scan import INPUT_CONNECTOR_NAME, OUTPUT_CONNECTOR_NAME, Scan
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_block_size_selection import select_gpu_device_block_size
from dace.transformation.passes.gpu_specialization.order_kernel_axes import OrderKernelAxes

N = dace.symbol("N", positive=True)
B = dace.symbol("B", positive=True)
L = dace.symbol("L", positive=True)
K = dace.symbol("K", positive=True)
GPU_CODEGENS = ("legacy", "experimental")


def strides_of(shape: list, order: str) -> list:
    """The strides of ``shape``, contiguous in the last (``C``) or the first (``F``) dimension."""
    dims = list(range(len(shape)))[:: -1 if order == "C" else 1]
    strides, step = {}, 1
    for dim in dims:
        strides[dim], step = step, step * shape[dim]
    return [strides[dim] for dim in range(len(shape))]


def copy_kernel(name: str, shape: list, order: str, params: list[str], schedule=dtypes.ScheduleType.GPU_Device):
    """``b[i0, i1, ..] = 2 * a[i0, i1, ..]`` over a map whose parameters come in the order ``params``."""
    sdfg = dace.SDFG(name)
    for array in ("a", "b"):
        sdfg.add_array(array, shape, dace.float64, strides=strides_of(shape, order))
    index = ", ".join(f"i{dim}" for dim in range(len(shape)))
    tasklet, entry, exit_node = sdfg.add_state().add_mapped_tasklet(
        "kernel",
        {param: f"0:{shape[int(param[1:])]}" for param in params},
        {"x": dace.Memlet(f"a[{index}]")},
        "y = 2 * x",
        {"y": dace.Memlet(f"b[{index}]")},
        schedule=schedule,
        external_edges=True,
    )
    return sdfg, entry


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("rank, position", [(r, p) for r in (2, 3, 4, 5) for p in range(r)])
def test_the_strides_decide_the_axes_wherever_the_contiguous_one_starts(rank: int, position: int, order: str):
    """Largest stride first, unit stride last, for the contiguous axis in every position of the map."""
    by_stride = [f"i{dim}" for dim in range(rank)][:: 1 if order == "C" else -1]
    params = by_stride[:-1]
    params.insert(position, by_stride[-1])
    sdfg, entry = copy_kernel(f"axes_{order}{rank}{position}", [N] * rank, order, params)
    assert OrderKernelAxes().apply_pass(sdfg, {}) == (None if params == by_stride else 1)
    assert entry.map.params == by_stride
    assert OrderKernelAxes().apply_pass(sdfg, {}) is None
    sdfg.validate()


def test_ranges_move_with_their_parameters():
    sdfg, entry = copy_kernel("axes_ranges", [N, 7, B, 16], "C", ["i3", "i1", "i0", "i2"])
    OrderKernelAxes().apply_pass(sdfg, {})
    assert entry.map.params == ["i0", "i1", "i2", "i3"]
    assert [str(size) for size in entry.map.range.size()] == ["N", "7", "B", "16"]


@pytest.mark.parametrize("backend, block", [("cuda", [16, 2, 1]), ("hip", [16, 8, 4])])
def test_a_constant_contiguous_axis_of_16_is_the_x_of_a_4d_kernel(backend: str, block: list[int]):
    """vector_stencil_4d_vc: ``B = 16`` contiguous elements per grid point."""
    with dace.config.set_temporary("compiler", "cuda", "backend", value=backend):
        sdfg, entry = copy_kernel("axes_vector_grid", [N, N, N, 16], "C", ["i3", "i0", "i1", "i2"])
        OrderKernelAxes().apply_pass(sdfg, {})
        select_gpu_device_block_size(sdfg)
        assert entry.map.params == ["i0", "i1", "i2", "i3"] and entry.map.schedule.block_size == tuple(block)


def kept(sdfg: dace.SDFG, entry: nodes.MapEntry) -> bool:
    before = sdfg.hash_sdfg()
    params = list(entry.map.params)
    return OrderKernelAxes().apply_pass(sdfg, {}) is None and entry.map.params == params and sdfg.hash_sdfg() == before


def test_strides_that_do_not_compare_keep_the_order():
    sdfg, entry = copy_kernel("axes_undecided", [N, N, N], "C", ["i2", "i0", "i1"])
    for desc in sdfg.arrays.values():
        desc.set_shape((N, N, N), strides=(N * B, B + N**2, 1), total_size=N**4 * B)
    assert kept(sdfg, entry)


def test_a_kernel_without_a_contiguous_axis_keeps_its_order():
    sdfg, entry = copy_kernel("axes_strided", [N, N], "C", ["i1", "i0"])
    for desc in sdfg.arrays.values():
        desc.set_shape((N, N), strides=(4 * N, 4), total_size=4 * N * N)
    assert kept(sdfg, entry)


def test_a_block_the_user_set_keeps_the_order():
    sdfg, entry = copy_kernel("axes_user_block", [N, N], "C", ["i1", "i0"])
    entry.map.schedule = entry.map.schedule.replace(block_size=(8, 4, 1))
    assert kept(sdfg, entry)


def test_a_host_map_keeps_its_order():
    assert kept(*copy_kernel("axes_host", [N, N], "C", ["i1", "i0"], dtypes.ScheduleType.CPU_Multicore))


def test_an_element_several_iterations_overwrite_keeps_the_order():
    sdfg, entry = copy_kernel("axes_last_write", [N, N], "C", ["i1", "i0"])
    state = next(iter(sdfg.states()))
    for edge in state.edges():
        if edge.data.data == "b" and edge.dst is state.exit_node(entry):
            edge.data.subset = dace.subsets.Range.from_string("0, i1")
    assert kept(sdfg, entry)


@pytest.mark.parametrize("code", ["y = x + threadIdx.x;", "y = x + blockIdx.y;"])
def test_a_body_that_reads_its_thread_or_block_index_keeps_the_order(code: str):
    sdfg, entry = copy_kernel("axes_thread_index", [N, N], "C", ["i1", "i0"])
    [tasklet] = [n for n in next(iter(sdfg.states())).nodes() if isinstance(n, nodes.Tasklet)]
    tasklet.code = dace.properties.CodeBlock(code, dtypes.Language.CPP)
    assert kept(sdfg, entry)


def test_an_unknown_reduction_keeps_the_order():
    sdfg, entry = copy_kernel("axes_custom_wcr", [N, N], "C", ["i1", "i0"])
    state = next(iter(sdfg.states()))
    for edge in state.edges():
        if edge.data.data == "b":
            edge.data.wcr = "lambda old, new: 2 * old + new"
    assert kept(sdfg, entry)


def test_a_scan_keeps_the_order():
    sdfg = dace.SDFG("axes_scan")
    for array in ("a", "b"):
        sdfg.add_array(array, [N, N, 32], dace.float64, strides=[1, N, N * N])
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:N", "j": "0:N"}, schedule=dtypes.ScheduleType.GPU_Device)
    scan = Scan("scan")
    state.add_node(scan)
    state.add_memlet_path(
        state.add_read("a"), entry, scan, dst_conn=INPUT_CONNECTOR_NAME, memlet=dace.Memlet("a[i, j, 0:32]")
    )
    state.add_memlet_path(
        scan, exit_node, state.add_write("b"), src_conn=OUTPUT_CONNECTOR_NAME, memlet=dace.Memlet("b[i, j, 0:32]")
    )
    assert kept(sdfg, entry)


def row_sum(name: str, target: str) -> tuple[dace.SDFG, nodes.MapEntry]:
    """A reduction of the column-major ``a`` over the parameters ``i, j`` into ``out[target]``."""
    sdfg = dace.SDFG(name)
    sdfg.add_array("a", [N, N], dace.float64, strides=[1, N])
    sdfg.add_array("out", [N], dace.float64)
    tasklet, entry, exit_node = sdfg.add_state().add_mapped_tasklet(
        "kernel",
        {"i": "0:N", "j": "0:N"},
        {"x": dace.Memlet("a[i, j]")},
        "y = x",
        {"y": dace.Memlet(f"out[{target}]", wcr="lambda x, y: x + y")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    return sdfg, entry


def test_a_block_that_folds_a_row_sum_keeps_folding_it():
    """``out[i] += a[i, j]``: with ``i`` last, every thread of the one-row block would update another element."""
    sdfg, entry = row_sum("axes_row_sum", "i")
    assert kept(sdfg, entry)
    select_gpu_device_block_size(sdfg)
    assert entry.map.schedule.block_size == (512, 1, 1)


def test_a_full_sum_folds_along_the_contiguous_axis():
    sdfg, entry = row_sum("axes_full_sum", "0")
    assert OrderKernelAxes().apply_pass(sdfg, {}) == 1
    select_gpu_device_block_size(sdfg)
    assert entry.map.params == ["j", "i"] and entry.map.schedule.block_size == (512, 1, 1)


# Reproducer (never remove): the kernel of tsvc_2_s126 walked two of its three arrays across threadIdx.x, 1.30 times
# dace-extended 1.1.10 on an RTX 3090
def test_among_equal_strides_the_axis_that_is_contiguous_for_most_accesses_is_last():
    """``o[i, j] = f[i*N + j] * c[j, i]``: ``i`` and ``j`` each walk one array at unit stride, ``j`` two of three."""
    sdfg = dace.SDFG("axes_most_accesses")
    sdfg.add_array("o", [N, N], dace.float64)
    sdfg.add_array("f", [N * N], dace.float64)
    sdfg.add_array("c", [N, N], dace.float64)
    _, entry, _ = sdfg.add_state().add_mapped_tasklet(
        "kernel",
        {"i": "0:N", "j": "0:N"},
        {"x": dace.Memlet("f[i*N + j]"), "y": dace.Memlet("c[j, i]")},
        "z = x * y",
        {"z": dace.Memlet("o[i, j]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    OrderKernelAxes().apply_pass(sdfg, {})
    assert entry.map.params == ["i", "j"]


@pytest.mark.gpu
@pytest.mark.parametrize("implementation", GPU_CODEGENS)
@pytest.mark.parametrize("rank, order, constant", list(itertools.product((2, 3, 4, 5), "CF", (False, True))))
def test_an_ordered_kernel_computes_every_element_once(rank: int, order: str, constant: bool, implementation: str):
    """Extents that no block divides, over the grid the block leaves; the contiguous axis starts first in the map."""
    extent, contiguous = 13, 16 if constant else 21
    shape = [N] * rank
    shape[-1 if order == "C" else 0] = 16 if constant else B
    sizes = [extent] * rank
    sizes[-1 if order == "C" else 0] = contiguous
    params = [f"i{dim}" for dim in range(rank)]
    if order == "C":
        params = params[-1:] + params[:-1]
    with dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation):
        sdfg, entry = copy_kernel(f"axes_run_{implementation}_{order}{rank}{int(constant)}", shape, order, params)
        for desc in sdfg.arrays.values():
            desc.storage = dtypes.StorageType.GPU_Global
        host = {}
        for name in ("a", "b"):
            desc = sdfg.arrays[name].clone()
            desc.storage = dtypes.StorageType.CPU_Heap
            host[name] = sdfg.add_datadesc(f"host_{name}", desc)
        state = next(iter(sdfg.states()))
        for node in list(state.data_nodes()):
            other = state.add_access(host[node.data])
            ends = (other, node) if node.data == "a" else (node, other)
            state.add_nedge(*ends, dace.Memlet(data=node.data, subset=dace.subsets.Range.from_array(node.desc(sdfg))))
            sdfg.arrays[node.data].transient = True
        assert OrderKernelAxes().apply_pass(sdfg, {}) == 1
        select_gpu_device_block_size(sdfg)
        a = np.asarray(np.random.default_rng(0).random(sizes), order=order)
        b = np.zeros(sizes, order=order)
        sdfg(host_a=a, host_b=b, N=extent, **({} if constant else {"B": contiguous}))
    assert np.array_equal(b, 2 * a)


@dace.program
def vector_grid(a: dace.float64[N, N, N, B], b: dace.float64[N, N, N, B]):
    for v, i, j, k in dace.map[0:B, 0:N, 0:N, 0:N]:
        b[i, j, k, v] = 2.0 * a[i, j, k, v] + 1.0


@pytest.mark.parametrize("implementation", GPU_CODEGENS)
def test_the_launch_of_a_4d_program_has_the_block_on_its_last_three_axes(implementation: str):
    with (
        dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"),
        dace.config.set_temporary("compiler", "cuda", "implementation", value=implementation),
    ):
        sdfg = vector_grid.to_sdfg(simplify=True)
        sdfg.name = f"axes_vector_grid_launch_{implementation}"
        canonicalize(sdfg, target="gpu")
        offload_to_gpu(sdfg)
        finalize_for_target(sdfg, target="gpu")
        code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert re.search(r"dim3\(\s*8,\s*8,\s*8\s*\)", code), code


@dace.program
def table_scatter(
    blk: dace.int64[K, B, N],
    idx: dace.int64[K, B, N],
    val: dace.float64[B, L, N],
    out: dace.float64[B, L, N],
    out_semi: dace.float64[B, L, N],
):
    for jk in range(L):
        for n in range(K):
            for b in range(B):
                for p in range(N):
                    out[blk[n, b, p], jk, idx[n, b, p]] += val[b, jk, p]
            for b in range(B):
                for p in range(N):
                    out_semi[0, jk, idx[n, b, p]] += val[b, jk, p]


@dace.program
def table_gather(
    blk: dace.int64[K, B, N], idx: dace.int64[K, B, N], val: dace.float64[B, L, N], out: dace.float64[K, B, L, N]
):
    for b, p, jk, n in dace.map[0:B, 0:N, 0:L, 0:K]:
        out[n, b, jk, p] = val[blk[n, b, p], jk, idx[n, b, p]]


def finalized_kernel(program, name: str) -> nodes.MapEntry:
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        sdfg = program.to_sdfg(simplify=True)
        sdfg.name = name
        canonicalize(sdfg, target="gpu")
        offload_to_gpu(sdfg)
        finalize_for_target(sdfg, target="gpu")
    [kernel] = [
        node
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    return kernel


def extents(kernel: nodes.MapEntry) -> list[str]:
    """The extents of the iterations a kernel covers, per parameter, whether or not its thread blocks are cut out."""
    return [str(end + 1) for _, end, _ in kernel.map.range]


# Reproducer (never remove): icon_scatter walked the blocks of its cells inside the thread block, 1.6 times
# dace-extended 1.1.10 on an RTX 3090
def test_an_atomic_scatter_blocks_the_axis_its_target_is_indexed_by_next_to_the_contiguous_one():
    """``out[blk[n, b, p], jk, idx[n, b, p]] += val[b, jk, p]``: ``n`` and ``b`` are the grid, ``jk, p`` the block."""
    kernel = finalized_kernel(table_scatter, "axes_table_scatter")
    assert extents(kernel) == ["K", "B", "L", "N"] and kernel.map.schedule.block_size == (16, 16, 1)


def test_a_gather_through_the_same_tables_keeps_the_stride_order_and_its_3d_block():
    """The same tables without an atomic: the block still spans the three parameters of the smallest strides."""
    kernel = finalized_kernel(table_gather, "axes_table_gather")
    assert extents(kernel) == ["K", "B", "L", "N"] and kernel.map.schedule.block_size == (16, 8, 4)


if __name__ == "__main__":
    for map_rank in (2, 3, 4, 5):
        for start, layout in itertools.product(range(map_rank), "CF"):
            test_the_strides_decide_the_axes_wherever_the_contiguous_one_starts(map_rank, start, layout)
    test_ranges_move_with_their_parameters()
    test_a_constant_contiguous_axis_of_16_is_the_x_of_a_4d_kernel("cuda", [16, 2, 1])
    test_a_constant_contiguous_axis_of_16_is_the_x_of_a_4d_kernel("hip", [16, 8, 4])
    test_strides_that_do_not_compare_keep_the_order()
    test_a_kernel_without_a_contiguous_axis_keeps_its_order()
    test_a_block_the_user_set_keeps_the_order()
    test_a_host_map_keeps_its_order()
    test_an_element_several_iterations_overwrite_keeps_the_order()
    test_a_body_that_reads_its_thread_or_block_index_keeps_the_order("y = x + threadIdx.x;")
    test_a_body_that_reads_its_thread_or_block_index_keeps_the_order("y = x + blockIdx.y;")
    test_an_unknown_reduction_keeps_the_order()
    test_a_scan_keeps_the_order()
    test_a_block_that_folds_a_row_sum_keeps_folding_it()
    test_a_full_sum_folds_along_the_contiguous_axis()
    for map_rank, layout, fixed, codegen in itertools.product((2, 3, 4, 5), "CF", (False, True), GPU_CODEGENS):
        test_an_ordered_kernel_computes_every_element_once(map_rank, layout, fixed, codegen)
    for codegen in GPU_CODEGENS:
        test_the_launch_of_a_4d_program_has_the_block_on_its_last_three_axes(codegen)
    test_an_atomic_scatter_blocks_the_axis_its_target_is_indexed_by_next_to_the_contiguous_one()
    test_a_gather_through_the_same_tables_keeps_the_stride_order_and_its_3d_block()
