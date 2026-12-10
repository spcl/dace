# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The GPU reduce expansion falls back to ``pure``, which must still be device code.

``ExpandReduceGPUAuto`` declines a node carrying no identity and hands it to ``ExpandReducePure``,
whose maps carry the default schedule. Schedule inference has already run by the time a library node
expands, so those maps reach codegen as host loops over ``GPU_Global`` memory (npbench nbody).
"""

from collections.abc import Callable

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.libraries.standard.block_reduce import BLOCK_COLLECTIVE_THREADS
from dace.libraries.standard.nodes.reduce import ExpandReducePure, Reduce
from dace.sdfg import nodes
from dace.transformation.passes.gpu_specialization.privatize_scatter_per_block import PrivatizeScatterPerBlock

N = dace.symbol("N")


def gpu_reduce_without_identity() -> dace.SDFG:
    """Row sums of a device array, by a node whose identity nobody set."""
    sdfg = dace.SDFG("gpu_reduce_no_identity")
    sdfg.add_array("A", [8, 256], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("out", [8], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Reduce("reduce_sum", wcr="lambda a, b: a + b", axes=[1], identity=None)
    node.implementation = "GPUAuto"
    state.add_node(node)
    state.add_edge(state.add_access("A"), None, node, "_in", dace.Memlet("A[0:8, 0:256]"))
    state.add_edge(node, "_out", state.add_access("out"), None, dace.Memlet("out[0:8]"))
    node.add_in_connector("_in")
    node.add_out_connector("_out")
    sdfg.validate()
    return sdfg


def test_the_pure_fallback_is_scheduled_as_a_kernel():
    sdfg = gpu_reduce_without_identity()
    sdfg.expand_library_nodes()

    schedules = {
        node.map.label: (node.map.schedule, state.entry_node(node) is None)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry)
    }
    assert schedules, "the fallback emitted no map at all"
    outer = {label for label, (_, top) in schedules.items() if top}
    assert outer, "the fallback emitted no outermost map to launch"
    # Inside the kernel a map runs per thread or over a block's lanes (eight outputs of 256 rows split over blocks).
    inside = {dtypes.ScheduleType.Sequential, dtypes.ScheduleType.GPU_ThreadBlock}
    for label, (schedule, top) in schedules.items():
        expected = {dtypes.ScheduleType.GPU_Device} if top else inside
        assert schedule in expected, f"map {label} is {schedule.name}, not one of {sorted(s.name for s in expected)}"
    sdfg.validate()


def gpu_product_without_identity(length) -> dace.SDFG:
    """``out[0] *= prod(A)``, tsvc s312's shape: the product accumulates onto whatever ``out`` holds."""
    sdfg = dace.SDFG("gpu_product_no_identity")
    sdfg.add_array("A", [length], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("out", [1], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Reduce("reduce_product", wcr="lambda a, b: a * b", axes=None, identity=None)
    node.implementation = "GPUAuto"
    state.add_node(node)
    state.add_edge(state.add_access("A"), None, node, "_in", dace.Memlet(f"A[0:{length}]"))
    state.add_edge(node, "_out", state.add_access("out"), None, dace.Memlet("out[0]"))
    node.add_in_connector("_in")
    node.add_out_connector("_out")
    sdfg.validate()
    return sdfg


def test_a_whole_array_reduction_launches_a_bounded_grid():
    """One block commits one atomic, and a product's atomic is a CAS loop: the grid has to stay bounded
    however long the array is, with each thread striding over its share (s312: 2.5M blocks, 8.5 s)."""
    sdfg = gpu_product_without_identity(N)
    sdfg.expand_library_nodes()
    maps = {
        node.map.schedule: node.map for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)
    }
    assert set(maps) == {
        dtypes.ScheduleType.GPU_Device,
        dtypes.ScheduleType.GPU_ThreadBlock,
        dtypes.ScheduleType.Sequential,
    }, maps
    blocks = maps[dtypes.ScheduleType.GPU_Device].range.num_elements()
    assert blocks.subs(N, 322727372) == ExpandReducePure.GRID_STRIDE_BLOCKS, blocks
    assert blocks.subs(N, 1000) == 4, "a short array must not launch idle blocks"
    assert maps[dtypes.ScheduleType.GPU_ThreadBlock].range.num_elements() == BLOCK_COLLECTIVE_THREADS
    stride = maps[dtypes.ScheduleType.Sequential].range[0][2]
    assert (stride - blocks * BLOCK_COLLECTIVE_THREADS).simplify() == 0, "the threads must stride by the whole grid"
    sdfg.validate()


def gpu_sum_over_every_axis(shape: tuple[int | dace.symbol, ...], subset: str | None = None) -> dace.SDFG:
    """``out[0] += sum(A)`` over a rank-3 device array: poisson_cg_3d's ``b.mean()`` before the division."""
    sdfg = dace.SDFG("gpu_sum_every_axis")
    sdfg.add_array("A", list(shape), dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("out", [1], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Reduce("reduce_sum", wcr="lambda a, b: a + b", axes=None, identity=None)
    node.implementation = "pure"
    state.add_node(node)
    read = subset if subset is not None else ", ".join(f"0:{d}" for d in shape)
    state.add_edge(state.add_access("A"), None, node, "_in", dace.Memlet(f"A[{read}]"))
    state.add_edge(node, "_out", state.add_access("out"), None, dace.Memlet("out[0]"))
    node.add_in_connector("_in")
    node.add_out_connector("_out")
    sdfg.validate()
    return sdfg


def device_maps(sdfg: dace.SDFG) -> dict[dtypes.ScheduleType, nodes.Map]:
    return {
        node.map.schedule: node.map for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)
    }


def test_a_whole_reduction_over_several_axes_launches_a_bounded_grid():
    """Every axis of a contiguous rank-3 array reduced to one value is the one-axis case over its elements.
    It took one block per 128 elements instead, each committing an atomic on the same scalar: 2,048,000
    for poisson_cg_3d's mean over 640^3, 2.31 s per call."""
    sdfg = gpu_sum_over_every_axis((N, N, N))
    sdfg.expand_library_nodes()
    maps = device_maps(sdfg)
    assert set(maps) == {
        dtypes.ScheduleType.GPU_Device,
        dtypes.ScheduleType.GPU_ThreadBlock,
        dtypes.ScheduleType.Sequential,
    }, maps
    blocks = maps[dtypes.ScheduleType.GPU_Device].range.num_elements()
    assert blocks.subs(N, 640) == ExpandReducePure.GRID_STRIDE_BLOCKS, blocks
    values = maps[dtypes.ScheduleType.Sequential].range
    assert len(values) == 1, "the threads must stride over the flattened elements"
    assert (values[0][1] + 1 - N**3).simplify() == 0, values
    sdfg.validate()


def test_an_evenly_strided_whole_reduction_is_still_flat():
    """Every other element of each row is still one evenly spaced range: element ``k`` sits at ``2 * k``."""
    sdfg = gpu_sum_over_every_axis((8, 16, 32), subset="0:8, 0:16, 0:32:2")
    sdfg.expand_library_nodes()
    maps = device_maps(sdfg)
    assert dtypes.ScheduleType.GPU_ThreadBlock in maps, maps
    sdfg.validate()


def test_a_whole_reduction_with_gaps_keeps_its_axes():
    """Rows cut short leave a gap after each one: not one flat range, so it keeps the per-axis map."""
    sdfg = gpu_sum_over_every_axis((8, 16, 32), subset="0:8, 0:16, 0:16")
    sdfg.expand_library_nodes()
    maps = device_maps(sdfg)
    assert dtypes.ScheduleType.GPU_ThreadBlock not in maps, maps
    sdfg.validate()


def gpu_reduce_one_axis(
    rows: int | dace.symbol, cols: int | dace.symbol, axis: int, wcr: str = "lambda x, y: max(x, y)"
) -> dace.SDFG:
    """``out = reduce(A, axis)`` of a row-major ``rows x cols`` device array. Axis 0 is viterbi's step: the outputs are
    the contiguous axis. Axis 1 reduces the contiguous axis (row sums)."""
    sdfg = dace.SDFG(f"gpu_reduce_axis{axis}")
    outputs = cols if axis == 0 else rows
    sdfg.add_array("A", [rows, cols], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("out", [outputs], dace.float64, storage=dtypes.StorageType.GPU_Global)
    state = sdfg.add_state()
    node = Reduce("reduce_one_axis", wcr=wcr, axes=[axis], identity=None)
    node.implementation = "pure"
    state.add_node(node)
    state.add_edge(state.add_access("A"), None, node, "_in", dace.Memlet(f"A[0:{rows}, 0:{cols}]"))
    state.add_edge(node, "_out", state.add_access("out"), None, dace.Memlet(f"out[0:{outputs}]"))
    node.add_in_connector("_in")
    node.add_out_connector("_out")
    sdfg.validate()
    return sdfg


def map_labels(sdfg: dace.SDFG) -> dict[str, nodes.Map]:
    return {node.map.label: node.map for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)}


@pytest.mark.parametrize("axis", [0, 1], ids=["contiguous-outputs", "contiguous-values"])
def test_few_outputs_split_the_reduced_axis_over_blocks(axis: int):
    """8192 outputs of 8192 values each: one thread per output is 8192 threads, and its speed is up to the launch
    (viterbi's step: 1.66 ms in CPF's 64 blocks of 128 threads). Each block now folds one output's share in registers
    and commits it once (0.51 ms in the program); along the contiguous axis the lanes also read neighbours."""
    sdfg = gpu_reduce_one_axis(8192, 8192, axis)
    sdfg.expand_library_nodes()
    maps = map_labels(sdfg)
    assert "reduce_output" not in maps, "a known size that splits keeps no one-thread-per-output path"
    grid, lanes = maps["reduce_split_grid"], maps["reduce_lanes"]
    assert grid.schedule is dtypes.ScheduleType.GPU_Device
    assert lanes.schedule is dtypes.ScheduleType.GPU_ThreadBlock
    assert lanes.range.num_elements() == BLOCK_COLLECTIVE_THREADS
    assert grid.range.num_elements() >= 8192, "every output needs at least one block"
    sdfg.validate()


def test_a_split_output_is_not_privatized_as_a_scatter():
    """A block of the split writes one output, which its grid index alone picks: the code generator folds it in
    registers, so the per-block privatization must not name a [blocks, outputs] global buffer the kernel never uses."""
    sdfg = gpu_reduce_one_axis(8192, 8192, axis=0)
    sdfg.expand_library_nodes()
    with dace.config.set_temporary("compiler", "cuda", "device_multiprocessors", value=132):
        assert PrivatizeScatterPerBlock().apply_pass(sdfg, {}) is None
    assert not any(name.endswith("_block_private") for owner, name, descriptor in sdfg.arrays_recursive())


def kernel_bodies(code: str, label: str) -> list[str]:
    """The ``__global__`` functions of ``code`` whose name contains ``label``."""
    return [chunk for chunk in code.split("__global__")[1:] if label in chunk.split("{", 1)[0]]


@pytest.mark.parametrize("rows, cols", [(4, 1 << 17), (N, N)], ids=["many-outputs", "symbolic-fallback"])
def test_one_thread_per_output_folds_without_atomics(rows: int | dace.symbol, cols: int | dace.symbol):
    """Each output has one thread, folding its values in a Sequential map. With a symbolic size (the run-time
    fallback of the split) the grid-stride tiling hid that from the code generator and every element was a CAS loop:
    8.82 ms against 0.45 ms with plain writes for a max over axis 0 of 8192^2 on a GH200."""
    sdfg = gpu_reduce_one_axis(rows, cols, axis=0)
    sdfg.expand_library_nodes()
    assert "reduce_output" in map_labels(sdfg)
    with dace.config.set_temporary("compiler", "cuda", "device_multiprocessors", value=132):
        code = "\n".join(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cu")
    owned = kernel_bodies(code, "reduce_output")
    assert len(owned) == 1, "one kernel for the one-thread-per-output path"
    assert "reduce_atomic" not in owned[0]
    assert "wcr_fixed<dace::ReductionType::Max, double>::reduce(" in owned[0]


def test_many_short_outputs_keep_one_thread_per_output():
    """A tall array of short rows already fills the device with one thread per output: no split."""
    sdfg = gpu_reduce_one_axis(1 << 20, 4, axis=1)
    sdfg.expand_library_nodes()
    maps = map_labels(sdfg)
    assert "reduce_split_grid" not in maps and "reduce_output" in maps, maps
    sdfg.validate()


def test_zero_outputs_do_not_construct_a_split_reduction():
    sdfg = gpu_reduce_one_axis(0, 256, axis=1)
    sdfg.expand_library_nodes()
    maps = map_labels(sdfg)
    assert "reduce_split_grid" not in maps and "reduce_output" in maps, maps
    with pytest.warns(UserWarning, match="zero or negative sized range"):
        sdfg.validate()


def test_symbolic_sizes_choose_the_split_at_run_time():
    sdfg = gpu_reduce_one_axis(N, N, axis=0)
    sdfg.expand_library_nodes()
    maps = map_labels(sdfg)
    assert {"reduce_split_grid", "reduce_output"} <= set(maps), maps
    conditions = [
        edge.data.condition.as_string
        for nested, parent in sdfg.all_nodes_recursive()
        if isinstance(nested, nodes.NestedSDFG)
        for edge in nested.sdfg.all_interstate_edges()
        if not edge.data.is_unconditional()
    ]
    assert len(conditions) == 2, conditions
    sdfg.validate()


def test_symbolic_zero_outputs_use_the_non_split_path():
    sdfg = gpu_reduce_one_axis(N, 256, axis=1)
    sdfg.expand_library_nodes()
    maps = map_labels(sdfg)
    assert {"reduce_split_grid", "reduce_output"} <= set(maps), maps
    conditions = [
        (edge.dst.label, dace.symbolic.pystr_to_symbolic(edge.data.condition.as_string))
        for nested, parent in sdfg.all_nodes_recursive()
        if isinstance(nested, nodes.NestedSDFG)
        for edge in nested.sdfg.all_interstate_edges()
        if not edge.data.is_unconditional()
    ]
    assert len(conditions) == 2, conditions
    split = next(condition for label, condition in conditions if label == "reduce_split")
    fallback = next(condition for label, condition in conditions if label != "reduce_split")
    assert not split.subs(N, 0)
    assert fallback.subs(N, 0)
    assert split.subs(N, 1)
    assert not fallback.subs(N, 1)
    sdfg.validate()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "rows, cols, axis", [(3000, 77, 0), (77, 3000, 1), (4, 70000, 0)], ids=["split-axis0", "split-axis1", "owned"]
)
@pytest.mark.parametrize("wcr, fold", [("lambda x, y: max(x, y)", np.max), ("lambda x, y: x + y", np.sum)])
def test_a_one_axis_reduction_matches_numpy(wcr: str, fold: Callable[..., np.ndarray], rows: int, cols: int, axis: int):
    import cupy  # deferred: only GPU runners have it

    values = np.random.default_rng(20261204).uniform(-1.0, 1.0, size=(rows, cols))
    outputs = cols if axis == 0 else rows
    start = np.full(outputs, -np.inf) if fold is np.max else np.zeros(outputs)
    out = cupy.asarray(start)
    gpu_reduce_one_axis(rows, cols, axis, wcr)(A=cupy.asarray(values), out=out)
    np.testing.assert_allclose(cupy.asnumpy(out), fold(values, axis=axis), rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_a_whole_reduction_over_several_axes_sums_every_element():
    import cupy

    shape = (33, 65, 129)
    values = np.random.default_rng(20261204).uniform(-1.0, 1.0, size=shape)
    out = cupy.zeros(1)
    gpu_sum_over_every_axis(shape)(A=cupy.asarray(values), out=out)
    np.testing.assert_allclose(cupy.asnumpy(out)[0], values.sum(), rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_a_whole_array_product_accumulates_onto_the_output():
    import cupy

    length = 3 * ExpandReducePure.GRID_STRIDE_BLOCKS * BLOCK_COLLECTIVE_THREADS + 7
    values = np.random.default_rng(20261006).uniform(0.9999, 1.0001, size=length)
    out = cupy.full(1, 2.0)
    gpu_product_without_identity(length)(A=cupy.asarray(values), out=out)
    np.testing.assert_allclose(cupy.asnumpy(out)[0], 2.0 * np.prod(values), rtol=1e-10)


if __name__ == "__main__":
    dace.config.Config.set("compiler", "cuda", "device_multiprocessors", value=304)
    dace.config.Config.set("compiler", "cuda", "backend", value="cuda")
    test_the_pure_fallback_is_scheduled_as_a_kernel()
    test_a_whole_array_reduction_launches_a_bounded_grid()
    test_a_whole_reduction_over_several_axes_launches_a_bounded_grid()
    test_an_evenly_strided_whole_reduction_is_still_flat()
    test_a_whole_reduction_with_gaps_keeps_its_axes()
    test_few_outputs_split_the_reduced_axis_over_blocks(0)
    test_few_outputs_split_the_reduced_axis_over_blocks(1)
    test_a_split_output_is_not_privatized_as_a_scatter()
    test_one_thread_per_output_folds_without_atomics(4, 1 << 17)
    test_one_thread_per_output_folds_without_atomics(N, N)
    test_many_short_outputs_keep_one_thread_per_output()
    test_zero_outputs_do_not_construct_a_split_reduction()
    test_symbolic_sizes_choose_the_split_at_run_time()
    test_symbolic_zero_outputs_use_the_non_split_path()
    # GPU: test_a_one_axis_reduction_matches_numpy for every reduction, shape and axis.
    # GPU: test_a_whole_reduction_over_several_axes_sums_every_element().
    # GPU: test_a_whole_array_product_accumulates_onto_the_output().
