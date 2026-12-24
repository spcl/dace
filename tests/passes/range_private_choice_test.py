# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""At run time, each thread of a range-private CPU scatter takes its copy of the rows only if they are no more than its
iterations, and adds straight into the target with atomics otherwise."""

import ctypes
from unittest import mock

import numpy as np
import pytest

import dace
from dace.libraries.tileops.dispatch import detect_host_isa
from dace.libraries.tileops.nodes.tile_scatter import TileScatter
from dace.sdfg.state import ConditionalBlock
from dace.transformation.passes.analysis import scatter_privatization
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization import range_private_scatter
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import privatize_cpu_scatters
from dace.transformation.passes.vectorization.config import VectorizeConfig
from dace.transformation.passes.vectorization.enums import BranchMode, RemainderStrategy
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeCPUMultiDim

N = dace.symbol("N")
M = dace.symbol("M")

#: Where adding one rounds away, so atomics leave a bin unchanged, and a copy that sums first does not.
ABSORBING = 2.0**53


@dace.program
def indirect_sum(ip: dace.int64[N], src: dace.float64[N], bins: dace.float64[M]):
    for i in range(N):
        bins[ip[i]] += src[i]


@dace.program
def guarded_sum(ip: dace.int64[N], src: dace.float64[N], bins: dace.float64[M]):
    for i in range(N):
        if src[i] > 0:
            bins[ip[i]] += src[i]


@dace.program
def indirect_and_owned_sum(ip: dace.int64[N], src: dace.float64[N], bins: dace.float64[N]):
    for i in dace.map[0:N]:
        bins[ip[i]] += src[i]
        bins[i] += src[i]


def compiled(program, name: str, vectorized: bool = False):
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    canonicalize(sdfg, validate=True, target="cpu")
    if vectorized:
        config = VectorizeConfig(
            widths=(8,),
            target_isa=detect_host_isa(),
            remainder_strategy=RemainderStrategy.MASKED_TAIL,
            branch_mode=BranchMode.MERGE,
        )
        VectorizeCPUMultiDim(config).apply_pass(sdfg, {})
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        finalize_for_target(sdfg, "cpu")
    sdfg.validate()
    return sdfg


@pytest.fixture(scope="module", params=[False, True], ids=["canonical", "vectorized"])
def scatter(request):
    sdfg = compiled(indirect_sum, f"range_private_choice_{int(request.param)}", vectorized=request.param)
    assert any(isinstance(block, ConditionalBlock) for block in sdfg.all_control_flow_blocks(recursive=True))
    scatters = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, TileScatter)]
    assert any(node.nonatomic for node in scatters) == request.param
    return sdfg.compile()


@pytest.mark.parametrize("length", [0, 1, 7, 4096, 4099])
@pytest.mark.parametrize("pattern", ["permutation", "repeats", "few_bins", "sorted"])
def test_the_values_are_those_of_the_sequential_loop(scatter, length: int, pattern: str):
    rng = np.random.default_rng(length)
    size = max(length, 64)
    ip = {
        "permutation": rng.permutation(length),
        "repeats": rng.integers(0, size, length),
        "few_bins": rng.integers(0, 4, length),
        "sorted": np.arange(length),
    }[pattern].astype(np.int64)
    src = rng.integers(1, 100, length).astype(np.float64)
    bins = np.ones(size)
    expected = bins.copy()
    np.add.at(expected, ip, src)
    scatter(ip=ip, src=src, bins=bins, N=length, M=size)
    np.testing.assert_array_equal(bins, expected)


def test_rows_within_the_iterations_of_a_thread_take_the_copy(scatter):
    length = 1 << 16
    ip = (np.arange(length) % 4).astype(np.int64)
    bins = np.full(4, ABSORBING)
    scatter(ip=ip, src=np.ones(length), bins=bins, N=length, M=4)
    assert np.all(bins > ABSORBING), bins - ABSORBING


def test_more_rows_than_the_iterations_of_a_thread_take_atomics(scatter):
    length, size = 1 << 12, 1 << 16
    ip = np.where(np.arange(length) % 2 == 0, 0, size - 1).astype(np.int64)
    bins = np.full(size, ABSORBING)
    scatter(ip=ip, src=np.ones(length), bins=bins, N=length, M=size)
    np.testing.assert_array_equal(bins, ABSORBING)


def test_a_scattered_and_an_owned_write_of_one_row_both_count():
    sdfg = indirect_and_owned_sum.to_sdfg(simplify=True)
    sdfg.name = "range_private_two_writes"
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.schedule = dace.ScheduleType.CPU_Multicore
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        assert privatize_cpu_scatters(sdfg)
    assert any("_range_private" in name for _, name, _ in sdfg.arrays_recursive())
    assert any(isinstance(block, ConditionalBlock) for block in sdfg.all_control_flow_blocks(recursive=True))
    # As many rows as iterations of the whole map: every thread of a team takes atomics
    length = 1 << 16
    rng = np.random.default_rng(1)
    ip = rng.integers(0, length, length).astype(np.int64)
    src = rng.integers(1, 100, length).astype(np.float64)
    bins = np.zeros(length)
    expected = src.copy()
    np.add.at(expected, ip, src)
    sdfg(ip=ip, src=src, bins=bins, N=length)
    np.testing.assert_array_equal(bins, expected)


@pytest.mark.parametrize("threads", [1, 4])
def test_a_second_run_leaves_the_atomics_of_a_team_to_that_team(threads: int):
    """The finalization privatizes again after it strip-mines. The atomics a thread falls back to are a fold like any
    other, and a team of their own inside the first ran every iteration once per thread, past the end of its copy."""
    sdfg = indirect_sum.to_sdfg(simplify=True)
    sdfg.name = f"range_private_second_run_{threads}"
    canonicalize(sdfg, validate=True, target="cpu")
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        assert privatize_cpu_scatters(sdfg) == 1
    assert privatize_cpu_scatters(sdfg) is None
    program = sdfg.compile()
    ctypes.CDLL("libgomp.so.1").omp_set_num_threads(threads)
    # Each thread's share writes rows of its own, so a copy holds only those
    length = 1 << 12
    bins = np.zeros(length)
    program(ip=np.arange(length), src=np.ones(length), bins=bins, N=length, M=length)
    np.testing.assert_array_equal(bins, 1)


@pytest.mark.parametrize("threads", [1, 8])
def test_a_vectorized_copy_adds_every_lane_where_the_compiler_sees_no_atomics(threads: int):
    """With the choice a constant the loop holds no atomic, so nothing but the pass keeps ``omp simd`` off it: tiles
    in different SIMD lanes would overwrite each other's sums."""
    pre_pass = range_private_scatter.add_pre_pass

    def always_copy(state, entry, targets):
        rows, flag = pre_pass(state, entry, targets)
        state.parent_graph.in_edges(state)[0].data.assignments[flag] = "1"
        return rows, flag

    with mock.patch.object(range_private_scatter, "add_pre_pass", always_copy):
        program = compiled(indirect_sum, f"range_private_constant_copy_{threads}", vectorized=True).compile()
    ctypes.CDLL("libgomp.so.1").omp_set_num_threads(threads)
    length, used = 1 << 18, 64
    rng = np.random.default_rng(3)
    ip = rng.integers(0, used, length).astype(np.int64)
    src = rng.integers(1, 100, length).astype(np.float64)
    bins = np.zeros(used)
    expected = np.zeros(used)
    np.add.at(expected, ip, src)
    program(ip=ip, src=src, bins=bins, N=length, M=used)
    np.testing.assert_array_equal(bins, expected)


@pytest.mark.parametrize("vectorized", [False, True], ids=["canonical", "vectorized"])
@pytest.mark.parametrize("bins_used", [4, 4096], ids=["few_bins", "all_bins"])
def test_a_guarded_scatter_adds_only_where_the_guard_holds(vectorized: bool, bins_used: int):
    sdfg = compiled(guarded_sum, f"range_private_guarded_{int(vectorized)}_{bins_used}", vectorized=vectorized)
    scatters = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, TileScatter)]
    assert any(node.nonatomic for node in scatters) == vectorized
    length = 4099
    rng = np.random.default_rng(bins_used)
    ip = rng.integers(0, bins_used, length).astype(np.int64) + (4096 - bins_used)
    src = rng.integers(-99, 100, length).astype(np.float64)
    bins = np.ones(4096)
    expected = bins.copy()
    np.add.at(expected, ip[src > 0], src[src > 0])
    sdfg(ip=ip, src=src, bins=bins, N=length, M=4096)
    np.testing.assert_array_equal(bins, expected)


@pytest.mark.parametrize("length", [1, 7, 4099])
def test_a_masked_tile_finds_its_rows_and_adds_only_its_lanes(length: int):
    sdfg = indirect_sum.to_sdfg(simplify=True)
    sdfg.name = f"range_private_masked_{length}"
    canonicalize(sdfg, validate=True, target="cpu")
    config = VectorizeConfig(
        widths=(8,), target_isa=detect_host_isa(), remainder_strategy=RemainderStrategy.MASKED_TAIL
    )
    VectorizeCPUMultiDim(config).apply_pass(sdfg, {})
    # Before the CPU schedules are decided the masked tail is a parallel map too, so it takes a copy as well
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        assert privatize_cpu_scatters(sdfg) == 2
    scatters = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, TileScatter)]
    assert any(node.nonatomic and node.has_mask for node in scatters)
    rng = np.random.default_rng(length)
    ip = rng.integers(0, 4, length).astype(np.int64)
    src = rng.integers(1, 100, length).astype(np.float64)
    bins = np.ones(4)
    expected = bins.copy()
    np.add.at(expected, ip, src)
    sdfg(ip=ip, src=src, bins=bins, N=length, M=4)
    np.testing.assert_array_equal(bins, expected)
