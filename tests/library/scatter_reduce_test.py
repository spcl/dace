# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``ScatterReduce``: a GPU kernel scattering with a WCR becomes a library node, a pass picks its implementation by the
size of the target, and the expansion is plain SDFG nodes. Everything here is structural: it builds and inspects the
SDFGs, the numeric checks are in ``tests/gpu_specialization/block_private_scatter_test.py``."""

import contextlib
import copy
import re
from unittest import mock

import pytest

import dace
from dace.libraries.standard.nodes.scatter_reduce import ScatterReduce
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.gpu_specialization.gpu_specialization_pipeline import GPUCodegenPreprocessPipeline
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import (
    ExpandScatterReduce,
    LiftScatterToScatterReduce,
    SpecializeScatterReduce,
)
from dace.transformation.passes.gpu_specialization.stage_thread_block_data import static_bound

N, M = dace.symbol("N"), dace.symbol("M")
BINS = 100
SMALL_SHARED = 16  # the shared capacity that sends a ``BINS``-element target to a global slice
BINS_PER_BLOCK = 2 * BINS  # holds one ``BINS``-element copy, not one per warp


@dace.program
def scatter_add(idx: dace.int64[N], w: dace.float64[N], h: dace.float64[BINS]):
    for i in dace.map[0:N]:
        h[idx[i]] += w[i]


@dace.program
def scatter_add_symbolic(idx: dace.int64[N], w: dace.float64[N], h: dace.float64[M]):
    for i in dace.map[0:N]:
        h[idx[i] % M] += w[i]


@dace.program
def scatter_rows(idx: dace.int64[N], w: dace.float64[N, 3], f: dace.float64[BINS, 3]):
    for i in dace.map[0:N]:
        f[idx[i], :] += w[i, :]


@dace.program
def scatter_write(idx: dace.int64[N], w: dace.float64[N], h: dace.float64[BINS]):
    for i in dace.map[0:N]:
        h[idx[i]] = w[i]


@dace.program
def scatter_reading_target(idx: dace.int64[N], w: dace.float64[N], h: dace.float64[BINS]):
    for i in dace.map[0:N]:
        h[idx[i]] += w[i] * h[0]


@dace.program
def scatter_huge(idx: dace.int64[N], w: dace.float64[N], h: dace.float64[1000000]):
    for i in dace.map[0:N]:
        h[idx[i]] += w[i]


@contextlib.contextmanager
def device_config(shared: int = scatter_privatization.SHARED_PRIVATE_ELEMENTS):
    """A device of 108 multiprocessors, no chiplets to detect, and ``shared`` elements of shared memory per copy."""
    with contextlib.ExitStack() as stack:
        stack.enter_context(dace.config.set_temporary("compiler", "cuda", "device_multiprocessors", value=108))
        stack.enter_context(dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1))
        stack.enter_context(mock.patch.object(scatter_privatization, "SHARED_PRIVATE_ELEMENTS", shared))
        yield


def canonical_gpu(program, name: str) -> dace.SDFG:
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    return sdfg


class Halt(Exception):
    """Raised by the pass after the one a test stops at, to take the SDFG the code generator is preprocessing."""


def halted_after(sdfg: dace.SDFG, stop: type, shared: int = scatter_privatization.SHARED_PRIVATE_ELEMENTS):
    """``sdfg`` as the code generator preprocesses it, right after the pass ``stop`` of the preprocessing pipeline."""
    passes = GPUCodegenPreprocessPipeline().passes
    following = type(passes[next(i for i, p in enumerate(passes) if isinstance(p, stop)) + 1])
    captured = []

    def halt(self, sdfg, pipeline_results):
        captured.append(sdfg)
        raise Halt

    with device_config(shared), mock.patch.object(following, "apply_pass", halt), pytest.raises(Halt):
        sdfg.generate_code()
    return captured[0]


def run_until(program, name: str, stop: type, shared: int = scatter_privatization.SHARED_PRIVATE_ELEMENTS):
    return halted_after(canonical_gpu(program, name), stop, shared)


def scatter_nodes(sdfg: dace.SDFG) -> list[ScatterReduce]:
    return [n for n, unused in sdfg.all_nodes_recursive() if isinstance(n, ScatterReduce)]


def kernel_arrays(sdfg: dace.SDFG) -> dict[str, dace.data.Data]:
    """The arrays of the SDFG the expansion of the scatter reduction returned."""
    (kernel,) = [
        n
        for n, unused in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.NestedSDFG)
        and any(
            isinstance(m, nodes.MapEntry) and m.map.schedule == dace.ScheduleType.GPU_Device
            for m, unused in n.sdfg.all_nodes_recursive()
        )
    ]
    return kernel.sdfg.arrays


def map_schedules(sdfg: dace.SDFG) -> dict[str, dace.ScheduleType]:
    return {n.map.label: n.map.schedule for n, unused in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)}


def test_a_kernel_scattering_with_a_wcr_is_lifted_to_a_scatter_reduce_holding_the_kernel():
    sdfg = run_until(scatter_add, "sr_lift", LiftScatterToScatterReduce)
    (node,) = scatter_nodes(sdfg)
    assert node.targets == ["h"] and node.implementation is None
    assert {"idx", "w", "h"} <= set(node.in_connectors) | set(node.out_connectors) and "h" in node.out_connectors
    assert any(isinstance(n, nodes.MapEntry) for n in node.body.start_state.nodes())
    sdfg.validate()


def test_a_scatter_reduce_survives_serialization():
    sdfg = run_until(scatter_add, "sr_json", LiftScatterToScatterReduce)
    loaded = dace.SDFG.from_json(sdfg.to_json())
    (node,) = scatter_nodes(loaded)
    assert node.targets == ["h"] and "h" in node.body.arrays
    assert copy.deepcopy(node).targets == ["h"]


@pytest.mark.parametrize("program", [scatter_write, scatter_reading_target], ids=["plain_write", "target_read"])
def test_a_scatter_that_is_not_a_privatizable_reduction_is_not_lifted(program):
    sdfg = run_until(program, f"sr_nolift_{program.name}", LiftScatterToScatterReduce)
    assert not scatter_nodes(sdfg)


def test_a_scatter_of_rows_is_lifted():
    (node,) = scatter_nodes(run_until(scatter_rows, "sr_rows", LiftScatterToScatterReduce))
    assert node.targets == ["f"]


@pytest.mark.parametrize(
    "program, shared, expected",
    [
        (scatter_add, scatter_privatization.SHARED_PRIVATE_ELEMENTS, "warp_private"),
        (scatter_add, BINS_PER_BLOCK, "block_private_shared"),
        (scatter_add, SMALL_SHARED, "block_private_global"),
        (scatter_huge, scatter_privatization.SHARED_PRIVATE_ELEMENTS, "atomics"),
    ],
    ids=["fits_per_warp", "fits_shared", "fits_global", "fits_neither"],
)
def test_the_implementation_is_chosen_by_the_size_of_the_target(program, shared, expected):
    sdfg = run_until(program, f"sr_choice_{expected}", SpecializeScatterReduce, shared)
    (node,) = scatter_nodes(sdfg)
    assert node.implementation == expected


def test_a_target_past_the_global_limit_keeps_the_atomics():
    with mock.patch.object(scatter_privatization, "GLOBAL_PRIVATE_ELEMENTS", BINS - 1):
        sdfg = run_until(scatter_add, "sr_limit", SpecializeScatterReduce, SMALL_SHARED)
    (node,) = scatter_nodes(sdfg)
    assert node.implementation == "atomics"


def test_a_target_of_a_size_known_at_run_time_gets_a_version_per_implementation_its_size_allows():
    sdfg = run_until(scatter_add_symbolic, "sr_symbolic", SpecializeScatterReduce)
    (branches,) = [n for n, unused in sdfg.all_nodes_recursive() if isinstance(n, ConditionalBlock)]
    conditions = [None if cond is None else cond.as_string for cond, unused in branches.branches]
    assert conditions[1:] == ["(M <= 2048)", "(M <= 8192)", None]
    assert conditions[0].startswith("(M <= ") and int(conditions[0][6:-1]) < 2048, conditions
    versions = [n.implementation for n in scatter_nodes(sdfg)]
    assert versions == ["warp_private", "block_private_shared", "block_private_global", "atomics"]


# Reproducer: the earlier in-place rewrite versioned one symbolic target per kernel
def test_two_targets_of_a_size_known_at_run_time_share_the_versions():
    """Both targets are sized by a run-time extent and both fold into copies."""
    sdfg = dace.SDFG("sr_two_targets")
    gpu = dace.StorageType.GPU_Global
    for name in ("idx", "w"):
        sdfg.add_array(name, [N], dace.int64 if name == "idx" else dace.float64, storage=gpu)
    sdfg.add_array("h", [M], dace.float64, storage=gpu)
    sdfg.add_array("g", [M], dace.float64, storage=gpu)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "scatter",
        {"i": "0:N"},
        {"ix": dace.Memlet("idx[i]"), "v": dace.Memlet("w[i]")},
        "oh[ix % M] = v\nog[ix % M] = v",
        {
            "oh": dace.Memlet("h[0:M]", wcr="lambda a, b: a + b", dynamic=True),
            "og": dace.Memlet("g[0:M]", wcr="lambda a, b: a + b", dynamic=True),
        },
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    sdfg = halted_after(sdfg, SpecializeScatterReduce)
    for implementation in ("warp_private", "block_private_shared"):
        copies = [n for n in scatter_nodes(sdfg) if n.implementation == implementation]
        assert len(copies) == 1 and sorted(copies[0].targets) == ["g", "h"], implementation


def test_the_shared_expansion_is_plain_nodes_around_the_kernels_lanes():
    sdfg = run_until(scatter_add, "sr_ir_shared", ExpandScatterReduce, BINS_PER_BLOCK)
    assert not scatter_nodes(sdfg)
    copy_desc = kernel_arrays(sdfg)["h_block_private"]
    assert copy_desc.storage == dace.StorageType.GPU_Shared and tuple(copy_desc.shape) == (BINS,)
    schedules = map_schedules(sdfg)
    # A thread-block map fills the copy, one more commits it, with a barrier before the lanes and one after
    assert schedules["h_block_private_init"] == dace.ScheduleType.GPU_ThreadBlock
    assert schedules["h_block_private_commit"] == dace.ScheduleType.GPU_ThreadBlock
    barriers = [n for n, unused in sdfg.all_nodes_recursive() if isinstance(n, Sync) and n.scope == SyncScope.BLOCK]
    assert len(barriers) == 2
    sdfg.validate()


def test_the_warp_expansion_gives_each_warp_a_slice_of_one_shared_buffer():
    """The CTA lowering: each warp folds into its own slice in shared memory, the block commits every slice."""
    sdfg = run_until(scatter_add, "sr_ir_warp", ExpandScatterReduce)
    assert not scatter_nodes(sdfg)
    copy_desc = kernel_arrays(sdfg)["h_warp_private"]
    assert copy_desc.storage == dace.StorageType.GPU_Shared
    assert tuple(copy_desc.shape)[1:] == (BINS,) and tuple(copy_desc.shape)[0] > 1
    schedules = map_schedules(sdfg)
    assert schedules["h_warp_private_init"] == dace.ScheduleType.GPU_ThreadBlock
    assert schedules["h_warp_private_commit"] == dace.ScheduleType.GPU_ThreadBlock
    sdfg.validate()
    with dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1):
        with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
            code = "\n".join(c.clean_code for c in sdfg.generate_code() if c.title == "CUDA")
    assert "__shared__" in code and "h_warp_private" in code


def test_the_global_expansion_adds_a_buffer_of_one_slice_per_resident_block():
    sdfg = run_until(scatter_add, "sr_ir_global", ExpandScatterReduce, SMALL_SHARED)
    buffer = kernel_arrays(sdfg)["h_block_private"]
    assert buffer.storage == dace.StorageType.GPU_Global
    blocks, bins = buffer.shape
    assert bins == BINS and blocks >= 108, "at least a block per multiprocessor"
    # The kernel is a grid of that many blocks, each walking the iterations
    (grid,) = [
        n
        for n, unused in sdfg.all_nodes_recursive()
        if isinstance(n, nodes.MapEntry) and n.map.schedule == dace.ScheduleType.GPU_Device
    ]
    assert static_bound(grid.map.range.num_elements()) == blocks
    sdfg.validate()


def test_the_atomics_expansion_keeps_the_kernel_as_it_was():
    sdfg = run_until(scatter_huge, "sr_ir_atomics", ExpandScatterReduce)
    assert not any(label.endswith("_block_private_init") for label in map_schedules(sdfg))
    assert not any(isinstance(n, Sync) and n.scope == SyncScope.BLOCK for n, unused in sdfg.all_nodes_recursive())
    sdfg.validate()


# Reproducer: the earlier in-place rewrite kept the atomics of a target sized ``(M, 3)``
def device_code(program, name: str, lifted: bool) -> str:
    sdfg = canonical_gpu(program, name)
    with device_config(), contextlib.ExitStack() as stack:
        if not lifted:
            stack.enter_context(mock.patch.object(LiftScatterToScatterReduce, "apply_pass", return_value=None))
        return "\n".join(obj.clean_code for obj in sdfg.generate_code())


def test_the_atomics_expansion_generates_the_code_the_kernel_generated_before_the_lift():
    with_lift = device_code(scatter_huge, "sr_same_code", lifted=True)
    without = device_code(scatter_huge, "sr_same_code", lifted=False)
    assert "reduce_atomic" in without
    # The generated names end in the ids of the nodes, which the lift and its inlining renumber
    ids = r"(scatter_huge)(?:_\d+)+"
    assert re.sub(ids, r"\1_ID", with_lift) == re.sub(ids, r"\1_ID", without)


def test_a_symbolic_extent_needs_no_leading_symbolic_dimension():
    """The copy is the target's shape at the capacity, so no leading extent has to fit the shared memory."""
    sdfg = dace.SDFG("sr_matrix_rows")
    gpu = dace.StorageType.GPU_Global
    sdfg.add_array("idx", [N], dace.int64, storage=gpu)
    sdfg.add_array("w", [N, 3], dace.float64, storage=gpu)
    sdfg.add_array("f", [M, 3], dace.float64, storage=gpu)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "scatter",
        {"i": "0:N", "j": "0:3"},
        {"ix": dace.Memlet("idx[i]"), "v": dace.Memlet("w[i, j]")},
        "of[ix % M, j] = v",
        {"of": dace.Memlet("f[0:M, 0:3]", wcr="lambda a, b: a + b", dynamic=True)},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    sdfg = halted_after(sdfg, SpecializeScatterReduce)
    assert {n.implementation for n in scatter_nodes(sdfg)} >= {"block_private_shared"}


def block_walk_kernel(rows: int) -> dace.SDFG:
    """A kernel of blocks of 256 iterations, each folding into the row ``(b // 256) % rows`` of ``h``, its block's."""
    size = rows
    sdfg = dace.SDFG(f"sr_walk_{rows}")
    gpu = dace.StorageType.GPU_Global
    sdfg.add_array("w", [N], dace.float64, storage=gpu)
    sdfg.add_array("h", [rows, 3], dace.float64, storage=gpu)
    state = sdfg.add_state()
    grid, grid_exit = state.add_map("grid", {"b": "0:N:256"}, schedule=dace.ScheduleType.GPU_Device)
    lanes, lanes_exit = state.add_map("lanes", {"i": "b:Min(N, b + 256)"}, schedule=dace.ScheduleType.GPU_ThreadBlock)
    fold = state.add_tasklet("fold", {"a"}, {"o"}, "o[0] = a\no[1] = a\no[2] = a")
    state.add_memlet_path(state.add_read("w"), grid, lanes, fold, dst_conn="a", memlet=dace.Memlet("w[i]"))
    state.add_memlet_path(
        fold,
        lanes_exit,
        grid_exit,
        state.add_write("h"),
        src_conn="o",
        memlet=dace.Memlet(f"h[int_floor(b, 256) % {size}, 0:3]", wcr="lambda x, y: x + y"),
    )
    return sdfg


# Reproducer: Map.gpu_block_private privatized a target indexed by the device map's own parameter, which the grid-stride
# tiling turns into the walk of one block; the first ScatterReduce lift left it to the atomics
def test_a_target_indexed_by_the_device_maps_parameter_is_lifted_and_takes_a_global_slice():
    sdfg = halted_after(block_walk_kernel(1600), SpecializeScatterReduce)
    (node,) = scatter_nodes(sdfg)
    assert node.targets == ["h"] and node.implementation == "block_private_global"
    halted_after(block_walk_kernel(1600), ExpandScatterReduce).validate()


def test_a_walked_target_that_fits_shared_memory_is_a_tree_reduction_and_not_lifted():
    sdfg = halted_after(block_walk_kernel(100), LiftScatterToScatterReduce)
    assert not scatter_nodes(sdfg)


def test_the_map_has_no_block_private_property_any_more():
    assert "gpu_block_private" not in nodes.Map.__properties__


if __name__ == "__main__":
    test_a_kernel_scattering_with_a_wcr_is_lifted_to_a_scatter_reduce_holding_the_kernel()
    test_a_scatter_reduce_survives_serialization()
    for program in [scatter_write, scatter_reading_target]:
        test_a_scatter_that_is_not_a_privatizable_reduction_is_not_lifted(program)
    test_a_scatter_of_rows_is_lifted()
    test_the_implementation_is_chosen_by_the_size_of_the_target(
        scatter_add, scatter_privatization.SHARED_PRIVATE_ELEMENTS, "warp_private"
    )
    test_the_implementation_is_chosen_by_the_size_of_the_target(scatter_add, BINS_PER_BLOCK, "block_private_shared")
    test_the_implementation_is_chosen_by_the_size_of_the_target(scatter_add, SMALL_SHARED, "block_private_global")
    test_the_implementation_is_chosen_by_the_size_of_the_target(
        scatter_huge, scatter_privatization.SHARED_PRIVATE_ELEMENTS, "atomics"
    )
    test_a_target_past_the_global_limit_keeps_the_atomics()
    test_a_target_of_a_size_known_at_run_time_gets_a_version_per_implementation_its_size_allows()
    test_two_targets_of_a_size_known_at_run_time_share_the_versions()
    test_the_shared_expansion_is_plain_nodes_around_the_kernels_lanes()
    test_the_warp_expansion_gives_each_warp_a_slice_of_one_shared_buffer()
    test_the_global_expansion_adds_a_buffer_of_one_slice_per_resident_block()
    test_the_atomics_expansion_keeps_the_kernel_as_it_was()
    test_the_atomics_expansion_generates_the_code_the_kernel_generated_before_the_lift()
    test_a_symbolic_extent_needs_no_leading_symbolic_dimension()
    test_a_target_indexed_by_the_device_maps_parameter_is_lifted_and_takes_a_global_slice()
    test_a_walked_target_that_fits_shared_memory_is_a_tree_reduction_and_not_lifted()
    test_the_map_has_no_block_private_property_any_more()
