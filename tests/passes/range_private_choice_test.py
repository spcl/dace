# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""At run time, each thread of a range-private CPU scatter takes its copy of the rows only if it makes at least
two updates per element of them, and adds straight into the target with atomics otherwise."""

import ctypes
import re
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
K = dace.symbol("K")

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


@dace.program
def indirect_sum_beside_a_store(ip: dace.int64[N], src: dace.float64[N], bins: dace.float64[M], twice: dace.float64[N]):
    for i in dace.map[0:N]:
        twice[i] = 2 * src[i]
        bins[ip[i]] += src[i]


@dace.program
def indirect_sum_map(ip: dace.int64[N], src: dace.float64[N], bins: dace.float64[M]):
    for i in dace.map[0:N]:
        bins[ip[i]] += src[i]


@dace.program
def rows_of_updates(ip: dace.int64[N, 64], src: dace.float64[N, 64], bins: dace.float64[M]):
    for i in dace.map[0:N]:
        scale = src[i, 0]
        for j in range(64):
            bins[ip[i, j]] += src[i, j] * scale


@dace.program
def forces_on_atoms(ip: dace.int64[N, 16], src: dace.float64[N, 16], force: dace.float64[M, 3]):
    for i in dace.map[0:N]:
        for j in range(16):
            atom = ip[i, j]
            force[atom, 0] += src[i, j]
            force[atom, 1] += 2 * src[i, j]
            force[atom, 2] += 3 * src[i, j]


@dace.program
def csr_transpose_sum(ptr: dace.int64[N + 1], ip: dace.int64[K], src: dace.float64[K], bins: dace.float64[M]):
    for i in dace.map[0:N]:
        for j in range(ptr[i], ptr[i + 1]):
            bins[ip[j]] += src[j]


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


def lowered(program, name: str) -> dace.SDFG:
    """``program`` with its scatter lowered under the size limit in force."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.name = name
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]:
            node.map.schedule = dace.ScheduleType.CPU_Multicore
    assert privatize_cpu_scatters(sdfg)
    sdfg.validate()
    return sdfg


def pre_pass_reads(sdfg: dace.SDFG) -> set[str]:
    """The arrays the pre-passes that find the rows read."""
    return {
        edge.data.data
        for graph in sdfg.all_sdfgs_recursive()
        for state in graph.states()
        if any("_no_rows" in node.label for node in state.nodes() if isinstance(node, dace.nodes.Tasklet))
        for node in state.nodes()
        if isinstance(node, dace.nodes.MapEntry)
        for edge in state.in_edges(node)
        if not edge.data.is_empty()
    }


def test_the_pre_pass_reads_the_indices_alone():
    sdfg = lowered(indirect_sum_beside_a_store, "range_private_store_beside")
    assert pre_pass_reads(sdfg) == {"ip"}
    length = 4099
    rng = np.random.default_rng(3)
    ip = rng.integers(0, 64, length).astype(np.int64)
    src = rng.integers(1, 100, length).astype(np.float64)
    bins, twice = np.zeros(1 << 18), np.zeros(length)
    expected = bins.copy()
    np.add.at(expected, ip, src)
    sdfg(ip=ip, src=src, bins=bins, twice=twice, N=length, M=1 << 18)
    np.testing.assert_array_equal(bins, expected)
    np.testing.assert_array_equal(twice, 2 * src)


def test_a_small_target_larger_than_the_share_of_a_thread_takes_atomics():
    """The whole target stays under the size limit, but a copy per thread costs more than the updates."""
    sdfg = lowered(indirect_sum_map, "range_private_small_target")
    length, size = 1 << 12, 1 << 16
    ip = np.where(np.arange(length) % 2 == 0, 0, size - 1).astype(np.int64)
    bins = np.full(size, ABSORBING)
    sdfg(ip=ip, src=np.ones(length), bins=bins, N=length, M=size)
    np.testing.assert_array_equal(bins, ABSORBING)


def test_the_updates_of_an_inner_loop_count():
    """Few iterations of the parallel map, each with 64 updates of the same four bins: the copy pays."""
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        sdfg = lowered(rows_of_updates, "range_private_inner_updates")
    ip = np.tile(np.arange(64) % 4, (4, 1)).astype(np.int64)
    bins = np.full(4, ABSORBING)
    sdfg(ip=ip, src=np.ones((4, 64)), bins=bins, N=4, M=4)
    assert np.all(bins > ABSORBING), bins - ABSORBING


def test_the_pre_pass_drops_a_dead_nested_sdfg():
    """qe_vexx_k: a nested SDFG that computes only folded values goes as a whole."""
    dead = dace.SDFG("dead")
    dead.add_array("v", [1], dace.float64)
    body = dead.add_state()
    body.add_edge(body.add_tasklet("one", {}, {"o"}, "o = 1"), "o", body.add_write("v"), None, dace.Memlet("v[0]"))
    sdfg = dace.SDFG("range_private_dead_nested")
    sdfg.add_scalar("value", dace.float64, transient=True)
    sdfg.add_array("row", [1], dace.int64)
    state = sdfg.add_state()
    nested = state.add_nested_sdfg(dead, {}, {"v"})
    state.add_edge(nested, "v", state.add_write("value"), None, dace.Memlet("value[0]"))
    bound = state.add_tasklet("bound", {}, {"o"}, "o = 3")
    state.add_edge(bound, "o", state.add_write("row"), None, dace.Memlet("row[0]"))

    range_private_scatter.drop_dead_dataflow(state, {"row"})

    assert [node.data for node in state.data_nodes()] == ["row"]
    assert nested not in state.nodes()


def test_the_pre_pass_drops_a_value_copied_out_of_the_map():
    """spgemm_hash: the value goes with the write it was computed for. Left in the map without a way to its exit, it was
    generated behind the loop, where the parameter ``i`` it reads is not declared."""
    sdfg = dace.SDFG("range_private_copied_value")
    sdfg.add_array("src", [N], dace.float64)
    sdfg.add_array("other", [N], dace.float64)
    sdfg.add_array("row", [1], dace.int64)
    sdfg.add_scalar("value", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "0:N"})
    value = state.add_access("value")
    state.add_memlet_path(state.add_read("src"), entry, value, memlet=dace.Memlet("src[i]"))
    state.add_memlet_path(value, exit_node, state.add_write("other"), memlet=dace.Memlet("other[i]"))
    bound = state.add_tasklet("bound", {}, {"o"}, "o = i")
    state.add_nedge(entry, bound, dace.Memlet())
    largest = dace.Memlet("row[0]", wcr="lambda a, b: max(a, b)")
    state.add_memlet_path(bound, exit_node, state.add_write("row"), src_conn="o", memlet=largest)

    range_private_scatter.drop_dead_dataflow(state, {"row"})

    assert [node.data for node in state.data_nodes()] == ["row"]
    assert bound in state.nodes()


@pytest.mark.parametrize("rows, copied", [(32, True), (33, False)])
def test_the_copy_takes_two_updates_per_element(rows: int, copied: bool):
    """One iteration makes 64 updates of ``rows`` bins, most of them of the first bin."""
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        sdfg = lowered(rows_of_updates, f"range_private_two_updates_{rows}")
    ip = np.maximum(np.arange(64) - (64 - rows), 0).astype(np.int64)[np.newaxis].copy()
    bins = np.full(rows, ABSORBING)
    sdfg(ip=ip, src=np.ones((1, 64)), bins=bins, N=1, M=rows)
    assert (bins[0] > ABSORBING) == copied, bins - ABSORBING


# Reproducer: the pre-pass found the row of each of the three components again, a fifth of the whole run (gromacs_nbnxm, 8
# threads: 2.92 ms, 2.61 ms with one)
@pytest.mark.parametrize("rows, copied", [(8, True), (9, False)])
def test_writes_to_one_row_find_it_once_and_all_count(rows: int, copied: bool):
    """One iteration makes 48 updates, three to each atom: two per element of a copy of 8 atoms, fewer for 9."""
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        sdfg = lowered(forces_on_atoms, f"range_private_forces_{rows}")
    stated = [
        n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.Tasklet) and n.label.endswith("_rows")
    ]
    assert len([n for n in stated if not n.label.endswith("_no_rows")]) == 1, stated

    ip = np.maximum(np.arange(16) - (16 - rows), 0).astype(np.int64)[np.newaxis].copy()
    force = np.full((rows, 3), ABSORBING)
    sdfg(ip=ip, src=np.ones((1, 16)), force=force, N=1, M=rows)
    assert (force[0, 0] > ABSORBING) == copied, force - ABSORBING

    # Values: each component of each atom gets its own sum
    ip, src = np.random.default_rng(7).integers(0, rows, (64, 16)), np.ones((64, 16))
    force, expected = np.zeros((rows, 3)), np.zeros((rows, 3))
    np.add.at(expected, ip, src[..., np.newaxis] * [1.0, 2.0, 3.0])
    sdfg(ip=ip.astype(np.int64), src=src, force=force, N=64, M=rows)
    np.testing.assert_array_equal(force, expected)


@pytest.mark.parametrize("supported", [True, False], ids=["each_thread_chooses", "atomics"])
def test_threads_that_meet_on_an_element_lose_no_update(supported: bool):
    """Every thread adds into the same two elements at once."""
    unsupported = None if supported else "refused by the test"
    with mock.patch.object(range_private_scatter, "range_unsupported", autospec=True, return_value=unsupported):
        sdfg = lowered(indirect_sum_map, f"range_private_contended_{int(supported)}")
    length, size = 1 << 18, 1 << 19
    ip = np.where(np.arange(length) % 2 == 0, 0, size - 1).astype(np.int64)
    bins = np.zeros(size)
    for _ in range(5):
        sdfg(ip=ip, src=np.ones(length), bins=bins, N=length, M=size)
    assert (bins[0], bins[-1], bins.sum()) == (5 * length / 2, 5 * length / 2, 5 * length)


# Reproducer: every thread added its copy with one atomic per element, on rows other threads added to at the same time
# (gromacs_nbnxm, 64 cores: 1.0 ms, 0.57 ms with the rows shared out)
@pytest.mark.parametrize("threads", [1, 4])
def test_the_copies_of_a_sum_are_added_without_atomics(threads: int):
    """The only atomics are those of threads that take no copy. Rows of few and of many blocks, shared and apart."""
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        sdfg = lowered(forces_on_atoms, f"range_private_commit_{threads}")
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    commits = [line for line in code.splitlines() if "atomic" in line and "_commit" in line]
    assert "force_range_private" in code and not commits, commits

    rng = np.random.default_rng(20261224)
    program = sdfg.compile()
    ctypes.CDLL("libgomp.so.1").omp_set_num_threads(threads)
    for atoms, spread in ((5, 5), (300, 300), (3000, 40), (200000, 40)):
        near = np.sort(rng.integers(0, atoms, 2000))[:, np.newaxis] + rng.integers(0, spread, (2000, 16))
        ip, src = (near % atoms).astype(np.int64), rng.integers(1, 100, (2000, 16)).astype(np.float64)
        force = rng.integers(1, 100, (atoms, 3)).astype(np.float64)
        expected = force.copy()
        np.add.at(expected, ip, src[..., np.newaxis] * [1.0, 2.0, 3.0])
        program(ip=ip, src=src, force=force, N=2000, M=atoms)
        np.testing.assert_array_equal(force, expected)


@pytest.mark.parametrize(
    "layout",
    [
        {"strides": [1, M]},
        {"strides": [4, 1], "total_size": 4 * M},
        {"start_offset": 3, "total_size": 3 * M + 3},
    ],
    ids=["columns_first", "padded_rows", "shifted_start"],
)
def test_rows_that_are_no_dense_block_take_no_range_copy(layout: dict):
    """The commit takes rows as one dense block of the target. Padding, for one, may belong to other data."""
    assert range_private_scatter.contiguous_rows(dace.data.Array(dace.float64, [M, 3]))
    assert not range_private_scatter.contiguous_rows(dace.data.Array(dace.float64, [M, 3], **layout))
    assert not range_private_scatter.contiguous_rows(dace.data.ArrayView(dace.float64, [M, 3]))


def test_a_target_in_column_order_folds_with_atomics():
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        sdfg = forces_on_atoms.to_sdfg(simplify=True)
        sdfg.name = "range_private_columns_first"
        for _, name, desc in sdfg.arrays_recursive():
            if name == "force":
                desc.strides = [1, desc.shape[0]]
        for node, _ in sdfg.all_nodes_recursive():
            if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]:
                node.map.schedule = dace.ScheduleType.CPU_Multicore
        privatize_cpu_scatters(sdfg)
    assert not any("_range_private" in name for _, name, _ in sdfg.arrays_recursive())
    ip = np.random.default_rng(2).integers(0, 9, (64, 16)).astype(np.int64)
    force = np.ones((9, 3), order="F")
    expected = force.copy(order="F")
    np.add.at(expected, ip, [1.0, 2.0, 3.0])
    sdfg(ip=ip, src=np.ones((64, 16)), force=force, N=64, M=9)
    np.testing.assert_array_equal(force, expected)


def test_a_target_whose_rows_count_from_one_keeps_the_commit_through_memlets():
    """The memlets of the commit know the shift, element counts from the start of the array do not."""
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        sdfg = forces_on_atoms.to_sdfg(simplify=True)
        sdfg.name = "range_private_rows_from_one"
        sdfg.arrays["force"].offset = [-1, 0]
        for node, _ in sdfg.all_nodes_recursive():
            if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]:
                node.map.schedule = dace.ScheduleType.CPU_Multicore
        assert privatize_cpu_scatters(sdfg)
    assert "force_range_private_commit_k" in "".join(obj.clean_code for obj in sdfg.generate_code())
    ip = np.random.default_rng(2).integers(0, 9, (64, 16)).astype(np.int64)
    force = np.ones((9, 3))
    expected = force.copy()
    np.add.at(expected, ip, [1.0, 2.0, 3.0])
    sdfg(ip=ip + 1, src=np.ones((64, 16)), force=force, N=64, M=9)
    np.testing.assert_array_equal(force, expected)


@dace.program
def forces_on_some_rows(ip: dace.int64[N, 16], src: dace.float64[N, 16], rows: dace.float64[M + 5, 3]):
    forces_on_atoms(ip, src, rows[2 : M + 2])


def test_a_target_that_is_some_rows_of_an_outer_array_leaves_the_others_alone():
    """The scatter sees a connector of a nested SDFG: rows 2 to M + 2 of the caller's array."""
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        sdfg = forces_on_some_rows.to_sdfg(simplify=False)
        for node, _ in sdfg.all_nodes_recursive():
            if isinstance(node, dace.nodes.MapEntry) and node.map.params == ["i"]:
                node.map.schedule = dace.ScheduleType.CPU_Multicore
        assert privatize_cpu_scatters(sdfg)
    copies = {name for _, name, _ in sdfg.arrays_recursive() if "_range_private" in name}
    assert copies and not any(name.startswith("rows") for name in copies), copies
    ip = np.random.default_rng(4).integers(0, 40, (256, 16)).astype(np.int64)
    rows = np.ones((45, 3))
    expected = rows.copy()
    np.add.at(expected, ip + 2, [1.0, 2.0, 3.0])
    sdfg(ip=ip, src=np.ones((256, 16)), rows=rows, N=256, M=40)
    np.testing.assert_array_equal(rows, expected)


def one_thread_arms(sdfg: dace.SDFG) -> list:
    """The regions a program of one thread alone runs."""
    return [region for region in sdfg.all_control_flow_regions(recursive=True) if region.label == "one_thread"]


# Reproducer: one thread searched its rows, filled a copy and added it back with atomics (pic_sort_migrate, one thread on a
# laptop: 0.08 ms in dace-extended 1.1.10, 0.25 ms after, 0.07 ms with a plain update)
@pytest.mark.parametrize("supported", [True, False], ids=["each_thread_chooses", "atomics"])
def test_one_thread_updates_the_target_itself(supported: bool):
    """The test for one thread is around the update alone: no loop gets a second version."""
    unsupported = None if supported else "refused by the test"
    with (
        mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0),
        mock.patch.object(range_private_scatter, "range_unsupported", autospec=True, return_value=unsupported),
    ):
        sdfg = lowered(forces_on_atoms, f"range_private_one_thread_{int(supported)}")
    arms = one_thread_arms(sdfg)
    folds = [edge.data for arm in arms for state in arm.states() for edge in state.edges() if edge.data.wcr is not None]
    assert len(arms) == 3 and folds and all(fold.wcr_nonatomic for fold in folds)
    assert not any(isinstance(n, dace.nodes.MapEntry) for arm in arms for n, _ in arm.all_nodes_recursive())

    program = sdfg.compile()
    rng = np.random.default_rng(20261224)
    for threads in (1, 2, 8, 1, 37):
        ctypes.CDLL("libgomp.so.1").omp_set_num_threads(threads)
        for atoms in (3, 40, 30000):
            ip = rng.integers(0, atoms, (2000, 16)).astype(np.int64)
            src = rng.integers(1, 100, (2000, 16)).astype(np.float64)
            force = np.ones((atoms, 3))
            expected = force.copy()
            np.add.at(expected, ip, src[..., np.newaxis] * [1.0, 2.0, 3.0])
            program(ip=ip, src=src, force=force, N=2000, M=atoms)
            np.testing.assert_array_equal(force, expected, err_msg=f"{threads} threads, {atoms} atoms")


def test_one_thread_updates_the_target_itself_from_a_scalar():
    """Reproducer (tsvc_2_s141): the update is a copy out of a scalar, no code node makes it."""
    sdfg = dace.SDFG("range_private_from_a_scalar")
    for name in ("N", "M"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("ip", [N], dace.int64)
    sdfg.add_array("src", [N], dace.float64)
    sdfg.add_array("bins", [M], dace.float64)
    body = dace.SDFG("body")
    for name in ("N", "M"):
        body.add_symbol(name, dace.int64)
    body.add_array("ip", [N], dace.int64)
    body.add_array("src", [N], dace.float64)
    body.add_scalar("value", dace.float64, transient=True)
    body.add_array("bins", [M], dace.float64)
    body.add_symbol("i", dace.int64)
    body.add_symbol("row", dace.int64)
    update = body.add_state_after(body.add_state("find", is_start_block=True), "update")
    body.edges()[0].data.assignments["row"] = "ip[i]"
    fold = dace.Memlet("bins[row]", wcr="lambda x, y: x + y")
    value = update.add_access("value")
    update.add_nedge(update.add_read("src"), value, dace.Memlet("src[i]"))
    update.add_nedge(value, update.add_write("bins"), fold)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("scatter", {"i": "0:N"}, schedule=dace.ScheduleType.CPU_Multicore)
    nested = state.add_nested_sdfg(body, {"ip", "src"}, {"bins"}, {"N": "N", "M": "M", "i": "i"})
    for name in ("ip", "src"):
        whole = dace.Memlet(f"{name}[0:N]")
        state.add_memlet_path(state.add_read(name), entry, nested, dst_conn=name, memlet=whole)
    whole = dace.Memlet("bins[0:M]", wcr="lambda x, y: x + y")
    state.add_memlet_path(nested, exit_, state.add_write("bins"), src_conn="bins", memlet=whole)
    sdfg.validate()
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        assert privatize_cpu_scatters(sdfg)
    assert len(one_thread_arms(sdfg)) == 1
    program = sdfg.compile()
    rng = np.random.default_rng(20261224)
    for threads in (1, 8):
        ctypes.CDLL("libgomp.so.1").omp_set_num_threads(threads)
        ip, src = rng.integers(0, 50, 5000).astype(np.int64), rng.integers(1, 100, 5000).astype(np.float64)
        bins, expected = np.zeros(50), np.zeros(50)
        np.add.at(expected, ip, src)
        program(ip=ip, src=src, bins=bins, N=5000, M=50)
        np.testing.assert_array_equal(bins, expected)


def test_one_thread_keeps_its_copy_where_an_update_has_no_plain_form():
    """A tile scatter keeps its atomics, so without its copy one thread would pay one per lane."""
    sdfg = compiled(indirect_sum, "range_private_tiles_one_thread", vectorized=True)
    assert any("_range_private" in name for _, name, _ in sdfg.arrays_recursive())
    conditions = [
        test.as_string
        for block in sdfg.all_control_flow_blocks(recursive=True)
        if isinstance(block, ConditionalBlock)
        for test, _ in block.branches
        if test is not None
    ]
    assert not any("__dace_num_threads > 1" in condition for condition in conditions), conditions


@pytest.mark.parametrize("supported", [True, False], ids=["each_thread_chooses", "atomics"])
def test_a_team_of_a_size_the_map_fixes_keeps_its_atomics(supported: bool):
    """Such a team can have more threads than the program, whose thread count then says nothing about it."""
    unsupported = None if supported else "refused by the test"
    sdfg = indirect_sum_map.to_sdfg(simplify=True)
    sdfg.name = f"range_private_fixed_team_{int(supported)}"
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.MapEntry):
            node.map.schedule = dace.ScheduleType.CPU_Multicore
            node.map.schedule = node.map.schedule.replace(num_threads=4)
    with (
        mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0),
        mock.patch.object(range_private_scatter, "range_unsupported", autospec=True, return_value=unsupported),
    ):
        assert privatize_cpu_scatters(sdfg)
    assert not one_thread_arms(sdfg)
    program = sdfg.compile()
    ctypes.CDLL("libgomp.so.1").omp_set_num_threads(1)
    length = 1 << 18
    ip, bins = (np.arange(length) % 2).astype(np.int64), np.zeros(1 << 19)
    for _ in range(5):
        program(ip=ip, src=np.ones(length), bins=bins, N=length, M=bins.size)
    assert (bins[0], bins[1]) == (5 * length / 2, 5 * length / 2)


def test_a_fold_nested_deeper_adds_to_the_copy_without_atomics():
    """bicg_solvers' transposed CSR product: the fold sits in a loop body inside the map body."""
    sdfg = compiled(csr_transpose_sum, "range_private_csr")
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert "bins_range_private" in code, code
    folds = [line for line in code.splitlines() if re.search(r"reduce_atomic\(.*- \(?\w*first_row", line)]
    assert not folds, folds
    rng = np.random.default_rng(5)
    ptr = np.arange(0, 8 * 513, 8).astype(np.int64)
    ip = rng.integers(0, 16, 4096).astype(np.int64)
    src = rng.integers(1, 100, 4096).astype(np.float64)
    bins, expected = np.zeros(16), np.zeros(16)
    np.add.at(expected, ip, src)
    sdfg(ptr=ptr, ip=ip, src=src, bins=bins, N=512, K=4096, M=16)
    np.testing.assert_array_equal(bins, expected)


@dace.program
def repeated_forces_on_atoms(ip: dace.int64[3, N, 16], src: dace.float64[3, N, 16], force: dace.float64[M, 3]):
    for step in range(3):
        for i in dace.map[0:N]:
            for j in range(16):
                atom = ip[step, i, j]
                force[atom, 0] += src[step, i, j]
                force[atom, 1] += 2 * src[step, i, j]
                force[atom, 2] += 3 * src[step, i, j]


# Reproducer: gromacs_nbnxm on 64 cores paid per-call heap allocation/trim (~550 us init + delete),
# scalar div/mod zeroing, and 4 barriers + malloc/free per commit-by-rows (18 us even when empty)
def test_range_private_copy_is_on_stack_zeroes_without_dividing_and_commits_without_heap():
    """The range-private copy lives on the thread stack, zeroes over its axes without div/mod,
    and commits through a team-shared table with an empty-commit fast path and no malloc/free."""
    with mock.patch.object(scatter_privatization, "THREAD_PRIVATE_BYTES", 0):
        sdfg = lowered(forces_on_atoms, "range_private_stack_and_commit")
    code = sdfg.generate_code()[0].clean_code
    assert "force_range_private[" in code, code
    assert "aligned_new_array" not in code, code
    assert "copyprivate" not in code and "malloc(" not in code and "free(" not in code, code
    assert "if ((copied != 0))" in code, code  # the barrier of the commit
    assert "#pragma omp for" in code and "add_back" in code, code
    init_lines = [line for line in code.splitlines() if "force_range_private_init" in line]
    assert init_lines and not any("/ 3" in line or "% 3" in line for line in init_lines), init_lines


@pytest.mark.parametrize("threads", [1, 4])
def test_hoisted_repeated_scatters_reset_empty_mixed_and_full_commits(threads: int):
    """A hoisted team alternating all-empty (atomics), mixed (some threads private, some atomic),
    and all-private steps resets its shared commit flag between steps and matches numpy."""
    sdfg = compiled(repeated_forces_on_atoms, f"range_private_hoisted_mixed_{threads}")
    program = sdfg.compile()
    ctypes.CDLL("libgomp.so.1").omp_set_num_threads(threads)

    atoms, length = 4096, 64
    ip = np.zeros((3, length, 16), dtype=np.int64)
    # Step 0: every thread spans the whole array -> all empty copies (atomics only, commit skipped)
    ip[0, :, ::2] = 0
    ip[0, :, 1::2] = atoms - 1
    # Step 1: first half dense (private copy), second half wide (atomics) -> mixed commit
    ip[1, : length // 2, :] = np.arange(16) % 4
    ip[1, length // 2 :, ::2] = 0
    ip[1, length // 2 :, 1::2] = atoms - 1
    # Step 2: every thread dense -> all private copies
    rng = np.random.default_rng(20261224)
    ip[2] = rng.integers(0, 8, (length, 16), dtype=np.int64)
    src = rng.integers(1, 10, (3, length, 16)).astype(np.float64)

    force = np.zeros((atoms, 3), dtype=np.float64)
    expected = np.zeros_like(force)
    for step in range(3):
        np.add.at(expected, ip[step], src[step, ..., np.newaxis] * [1.0, 2.0, 3.0])

    program(ip=ip, src=src, force=force, N=length, M=atoms)
    np.testing.assert_array_equal(force, expected)
