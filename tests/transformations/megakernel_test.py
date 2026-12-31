# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``MegaKernelOptimization``: which chains of GPU kernels one persistent kernel runs, the cooperative kernel and its
host-side sizing, the grid barriers between dependent stages, and the fused kernel itself."""

import copy
import re
import sys
from pathlib import Path

import numpy as np
import pytest

import dace
from dace.codegen.cpf import render
from dace.libraries.standard.block_reduce import in_kernel_block_implementation
from dace.libraries.standard.nodes import ComputePersistentKernelRange
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.sync import Sync, SyncScope, has_grid_sync
from dace.properties import CodeBlock
from dace.sdfg.state import BreakBlock, ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.auto.auto_optimize import auto_optimize
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.megakernel import MegaKernelOptimization
from dace.transformation.passes.megakernel.discovery import GPU, find_chains, linear_chain
from dace.transformation.passes.megakernel.gather_kernels import GatherKernelStates, hoist_host_scalar_states
from dace.transformation.passes.megakernel.grid_sync import InsertGridSyncs, is_grid_sync

sys.path.insert(0, str(Path(__file__).parents[1] / "npbench" / "polybench"))
import heat_3d_test  # noqa: E402
import jacobi_2d_test  # noqa: E402

N = dace.symbol("N")


def chains_of(sdfg: dace.SDFG):
    return find_chains(sdfg, sdfg)


@pytest.mark.parametrize("program", [jacobi_2d_test.kernel, heat_3d_test.heat_3d_kernel], ids=["jacobi2d", "heat3d"])
def test_a_time_loop_of_stencil_kernels_is_one_chain(program):
    """The copies to and from the device stay on the host; the whole ``for t`` loop with both stencils is one chain."""
    sdfg = program.to_sdfg(simplify=True)
    auto_optimize(sdfg, dace.dtypes.DeviceType.GPU)
    chains = chains_of(sdfg)
    assert len(chains) == 1
    assert len(chains[0].blocks) == 1 and isinstance(chains[0].blocks[0], LoopRegion)
    assert len(chains[0].kernels) == 2


def gpu_sdfg(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for array in "ABC":
        sdfg.add_array(array, [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_symbol("T", dace.int64)
    return sdfg


def add_kernel(state: dace.SDFGState, label: str, src: str = "A", dst: str = "A", latest: dict | None = None) -> None:
    """``dst = src + 1`` as one kernel. With ``latest``, the kernel reads ``src`` through the access node the last
    kernel wrote it to, so a kernel reading another's output in one state runs after it."""
    inputs = {src: latest[src]} if latest is not None and src in latest else None
    tasklet, entry, exit_ = state.add_mapped_tasklet(
        label,
        {"i": "0:N"},
        {"a": dace.Memlet(f"{src}[i]")},
        "b = a + 1",
        {"b": dace.Memlet(f"{dst}[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        input_nodes=inputs,
        external_edges=True,
    )
    entry.map.schedule = entry.map.schedule.replace(block_size=(256, 1, 1))
    if latest is not None:
        latest[dst] = state.out_edges(exit_)[0].dst


def add_stages(state: dace.SDFGState, kernels: list[tuple[str, str]]) -> None:
    """The ``(src, dst)`` kernels in order in ``state``, each reading the output of the last one that wrote its
    input."""
    latest: dict = {}
    for idx, (src, dst) in enumerate(kernels):
        add_kernel(state, f"k{idx}", src, dst, latest)


def add_time_loop(sdfg: dace.SDFG, label: str, condition: str = "t < T") -> LoopRegion:
    loop = LoopRegion(label, "t < T", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop)
    add_kernel(loop.add_state(f"{label}_body", is_start_block=True), f"{label}_kernel")
    # Set last: building the body infers the loop symbols from the condition, which may read data
    loop.loop_condition = CodeBlock(condition)
    return loop


def test_a_kernel_state_with_a_view_forms_no_chain():
    """Grid barriers order containers by name, so a view (another name for a container) keeps a state out."""
    sdfg = gpu_sdfg("megakernel_view")
    sdfg.add_view("V", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state("kernels", is_start_block=True)
    add_kernel(state, "k0", "A", "B")
    view = state.add_access("V")
    state.add_edge(state.add_read("C"), None, view, "views", dace.Memlet("C[1:N - 1]"))
    tasklet, entry, exit_ = state.add_mapped_tasklet(
        "k1",
        {"i": "0:N"},
        {"a": dace.Memlet("V[i]")},
        "b = a",
        {"b": dace.Memlet("A[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        input_nodes={"V": view},
        external_edges=True,
    )
    sdfg.validate()

    assert chains_of(sdfg) == []


def test_host_work_between_loops_splits_them_into_two_chains():
    sdfg = gpu_sdfg("megakernel_two_chains")
    sdfg.add_array("H", [1], dace.float64)
    first = add_time_loop(sdfg, "first")
    host = sdfg.add_state_after(first, "host")
    task = host.add_tasklet("count", {}, {"h"}, "h = 1")
    host.add_edge(task, "h", host.add_write("H"), None, dace.Memlet("H[0]"))
    second = add_time_loop(sdfg, "second")
    sdfg.add_edge(host, second, dace.InterstateEdge())
    sdfg.validate()

    assert [chain.blocks for chain in chains_of(sdfg)] == [[first], [second]]


def test_a_loop_that_breaks_still_finds_its_kernel():
    """A jump block (``break``) holds no state, so it reads and writes nothing (poisson_cg_3d's solver loop)."""
    sdfg = gpu_sdfg("megakernel_break")
    loop = add_time_loop(sdfg, "solve")
    guard = ConditionalBlock("converged")
    loop.add_node(guard)
    loop.add_edge(loop.start_block, guard, dace.InterstateEdge())
    branch = ControlFlowRegion("stop", sdfg=sdfg)
    branch.add_node(BreakBlock("stop_break"), is_start_block=True)
    guard.add_branch(CodeBlock("t > 3"), branch)
    sdfg.validate()

    kernels = [kernel for chain in chains_of(sdfg) for kernel in chain.kernels]

    assert [entry.map.label for entry in kernels] == ["solve_kernel_map"]


def test_a_loop_whose_condition_reads_data_keeps_only_its_body():
    """``while A[0] < 10`` is not the same for every thread once the kernel writes ``A``: the loop stays on the host and
    only its body becomes a megakernel."""
    sdfg = gpu_sdfg("megakernel_data_condition")
    loop = add_time_loop(sdfg, "until", condition="A[0] < 10")
    sdfg.validate()

    chains = chains_of(sdfg)
    assert len(chains) == 1
    assert chains[0].region is loop and chains[0].blocks == [loop.start_block]


def new_gpu_codegen():
    """Megakernels are emitted by the new GPU code generator only."""
    return dace.config.set_temporary("compiler", "cuda", "implementation", value="experimental")


def cooperative_counter() -> dace.SDFG:
    """``ComputePersistentKernelRange`` sizes a cooperative kernel of 256-thread blocks (cooperative by its grid barrier);
    every thread adds one."""
    sdfg = dace.SDFG("megakernel_cooperative_counter")
    sdfg.add_array("C", [1], dace.int64, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("nblk", dace.int32, transient=True)
    size = sdfg.add_state("size", is_start_block=True)
    sizing = ComputePersistentKernelRange("sizing", kernel_handle="counter")
    size.add_node(sizing)
    size.add_edge(sizing, "resident_blocks", size.add_write("nblk"), None, dace.Memlet("nblk[0]"))

    run = sdfg.add_state_after(size, "run")
    entry, exit_ = run.add_map("counter", {"w": "0:nblk*256"}, schedule=dace.ScheduleType.GPU_Device)
    entry.map.schedule = entry.map.schedule.replace(block_size=(256, 1, 1))
    entry.add_in_connector("nblk")
    run.add_edge(run.add_read("nblk"), None, entry, "nblk", dace.Memlet("nblk[0]"))
    task = run.add_tasklet("one", {}, {"c"}, "c = 1")
    barrier = Sync("barrier", scope=SyncScope.GRID)
    run.add_edge(entry, None, barrier, None, dace.Memlet())
    run.add_edge(barrier, None, task, None, dace.Memlet())
    run.add_memlet_path(
        task, exit_, run.add_write("C"), src_conn="c", memlet=dace.Memlet("C[0]", wcr="lambda a, b: a + b")
    )
    return sdfg


def test_the_cooperative_launch_survives_serialization():
    sdfg = cooperative_counter()
    loaded = dace.SDFG.from_json(sdfg.to_json())
    kernel, state = next((n, st) for n, st in loaded.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry))
    assert has_grid_sync(state, kernel) and kernel.map.label == "counter"
    plain = dace.nodes.Map("plain", ["i"], dace.subsets.Range.from_string("0:4"))
    serialized = dace.serialize.all_properties_to_json(plain)
    assert not {"cooperative", "explicit_sync", "kernel_handle"} & serialized.keys()


def test_a_sizing_that_names_no_kernel_map_is_refused():
    sdfg = cooperative_counter()
    sizing = next(n for n, state in sdfg.all_nodes_recursive() if isinstance(n, ComputePersistentKernelRange))
    sizing.kernel_handle = "elsewhere"
    with pytest.raises(dace.sdfg.InvalidSDFGError, match="no kernel map is labeled elsewhere"):
        sdfg.validate()


def test_a_cooperative_kernel_launches_cooperatively_and_sizes_its_grid():
    """The kernel keeps the grid ``nblk`` it was given: an explicitly synchronized kernel is not re-gridded."""
    with new_gpu_codegen():
        code = "\n".join(obj.clean_code for obj in cooperative_counter().generate_code())
    launches = [line for line in code.splitlines() if "LaunchCooperativeKernel" in line]
    assert len(launches) == 1 and "dim3(nblk, 1, 1)" in launches[0]
    assert "LaunchKernel(" not in code
    assert "__dace_persistent_blocks_counter(__state)" in code  # the host asks before the launch
    assert "OccupancyMaxActiveBlocksPerMultiprocessor" in code
    assert "occupancy query failed" in code  # a failed query reports its GPU error, not "does not fit"


@pytest.mark.gpu
def test_the_sized_grid_runs_every_block_at_once():
    import cupy

    sdfg = cooperative_counter()
    counter = cupy.zeros(1, dtype=np.int64)
    with new_gpu_codegen():
        sdfg(C=counter)
    threads = int(counter[0])
    sms = cupy.cuda.runtime.getDeviceProperties(0)["multiProcessorCount"]  # ROCm cupy has no attribute table
    assert threads > 0 and threads % 256 == 0
    assert threads // 256 <= sms * 2048 // 256  # never more blocks than the device holds resident


def top_level_maps(state: dace.SDFGState) -> list[dace.nodes.MapEntry]:
    return [n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry) and state.entry_node(n) is None]


def straight(sdfg: dace.SDFG, kernels: list[tuple[str, str]]) -> dace.sdfg.state.ControlFlowRegion:
    add_stages(sdfg.add_state("stages", is_start_block=True), kernels)
    return sdfg


def looped(sdfg: dace.SDFG, kernels: list[tuple[str, str]]) -> dace.sdfg.state.ControlFlowRegion:
    loop = LoopRegion("time", "t < T", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    add_stages(loop.add_state("stages", is_start_block=True), kernels)
    return loop


@pytest.mark.parametrize(
    "build, kernels, expected",
    [
        (straight, [("A", "A"), ("B", "B")], ["stage", "stage"]),
        (straight, [("A", "B"), ("B", "C")], ["stage", "sync", "stage"]),
        (looped, [("A", "A")], ["stage", "sync"]),
    ],
    ids=["independent", "read_after_write", "loop_latch"],
)
def test_grid_syncs_separate_exactly_the_dependent_stages(build, kernels, expected):
    """Every kernel becomes a stage; a barrier follows a stage only when the next stage, or the next iteration's first
    stage, touches what it wrote."""
    sdfg = gpu_sdfg("megakernel_grid_syncs")
    region = build(sdfg, kernels)
    InsertGridSyncs(sync_all=False, ownership=False).apply_pass(sdfg, {})

    order = list(region.bfs_nodes(region.start_block))
    assert ["sync" if is_grid_sync(b) else "stage" for b in order] == expected
    assert all(len(top_level_maps(b)) == 1 for b in order if not is_grid_sync(b))


def test_sync_all_separates_independent_stages_too():
    sdfg = gpu_sdfg("megakernel_sync_all")
    region = straight(sdfg, [("A", "A"), ("B", "B")])
    assert InsertGridSyncs().apply_pass(sdfg, {}) == 1

    order = list(region.bfs_nodes(region.start_block))
    assert ["sync" if is_grid_sync(b) else "stage" for b in order] == ["stage", "sync", "stage"]


def test_a_small_dimension_stays_a_loop_in_every_thread():
    """With ``K`` small, the grid strides over ``i`` only, and every thread runs all of ``k``."""
    sdfg = gpu_sdfg("megakernel_small_dimension")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("D", [N, "K"], dace.float64, storage=dace.StorageType.GPU_Global)
    loop = LoopRegion("time", "t < T", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True).add_mapped_tasklet(
        "small",
        {"i": "0:N", "k": "0:K"},
        {"a": dace.Memlet("D[i, k]")},
        "b = a + 1",
        {"b": dace.Memlet("D[i, k]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    MegaKernelOptimization(small_symbols={"K"}).apply_pass(sdfg, {})
    sdfg.validate()

    body = next(n for n, s in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)).sdfg
    maps = [n.map for n, s in body.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert [m.params for m in maps] == [["__mk_g"], ["k"]]
    assert maps[0].range[0][1] == N - 1
    assert all(m.schedule == dace.ScheduleType.Sequential for m in maps)


STENCILS = [(jacobi_2d_test.kernel, np.float32, 2, 300), (heat_3d_test.heat_3d_kernel, np.float64, 3, 40)]
STENCIL_IDS = ["jacobi2d", "heat3d"]


def fused_stencil(program) -> tuple[dace.SDFG, dace.SDFG]:
    """The GPU-optimized stencil, and a copy with its time loop fused into one megakernel."""
    sdfg = program.to_sdfg(simplify=True)
    auto_optimize(sdfg, dace.dtypes.DeviceType.GPU)
    fused = copy.deepcopy(sdfg)
    fused.name = f"{sdfg.name}_megakernel"
    assert len(MegaKernelOptimization().apply_pass(fused, {})) == 1
    fused.validate()
    return sdfg, fused


@pytest.mark.parametrize("program", [stencil[0] for stencil in STENCILS], ids=STENCIL_IDS)
def test_a_stencil_time_loop_is_one_cooperative_launch_with_grid_syncs_between_stages(program):
    """One launch runs every time step: a barrier after the first stencil (the second reads its output), one after
    the second stencil (the slice copy it writes through a transient reads its output: the copy is a stage of its
    own, never inside the second stencil's state, where every thread would run it while others still write), and
    one at the end of the step (the next step reads the copied output)."""
    fused = fused_stencil(program)[1]
    syncs = [n for n, s in fused.all_nodes_recursive() if isinstance(n, Sync)]
    assert len(syncs) == 3
    for node, parent_state in fused.all_nodes_recursive():
        if isinstance(node, dace.nodes.NestedSDFG):
            for st in node.sdfg.states():
                has_kernel = any(isinstance(n, dace.nodes.MapEntry) for n in st.nodes())
                has_copy = any(
                    isinstance(e.src, dace.nodes.AccessNode)
                    and isinstance(e.dst, dace.nodes.AccessNode)
                    and st.entry_node(e.src) is None
                    and st.entry_node(e.dst) is None
                    for e in st.edges()
                )
                assert not (has_kernel and has_copy), st.label
    with new_gpu_codegen():
        code = "\n".join(obj.clean_code for obj in fused.generate_code())
    assert code.count("LaunchCooperativeKernel(") == 1 and "LaunchKernel(" not in code
    assert code.count("cooperative_groups::this_grid().sync();") == 3
    # The flat index is as wide as the iteration space needs (int for an int32 extent)
    assert len(re.findall(r"for \((int|int64_t) __mk_g = __mk_tid;", code)) == 2


def test_a_slice_copy_after_the_last_kernel_is_its_own_stage():
    """``B = A + 1; Tmp = B + 1; A = Tmp`` in one state: the copy edge ``Tmp -> A`` runs on every megakernel
    thread, so it is fissioned into a trailing stage behind a grid barrier instead of staying in the second
    kernel's state, with ``sync_all`` off as well as on."""
    for sync_all in (True, False):
        sdfg = gpu_sdfg("megakernel_trailing_copy")
        sdfg.add_array("Tmp", [N], dace.float64, storage=dace.StorageType.GPU_Global, transient=True)
        state = sdfg.add_state("kernels", is_start_block=True)
        add_stages(state, [("A", "B"), ("B", "Tmp")])
        state.add_edge(state.add_read("Tmp"), None, state.add_write("A"), None, dace.Memlet("A[0:N]"))
        sdfg.validate()

        assert InsertGridSyncs(sync_all=sync_all, ownership=False).apply_pass(sdfg, {}) == 2
        sdfg.validate()

        def kind(block) -> str:
            if any(isinstance(n, Sync) for n in block.nodes()):
                return "sync"
            if any(isinstance(n, dace.nodes.MapEntry) for n in block.nodes()):
                return "kernel"
            return "copy"

        def copies(block) -> list[tuple[str, str]]:
            return [
                (e.src.data, e.dst.data)
                for e in block.edges()
                if isinstance(e.src, dace.nodes.AccessNode)
                and isinstance(e.dst, dace.nodes.AccessNode)
                and block.entry_node(e.src) is None
                and block.entry_node(e.dst) is None
                and not e.data.is_empty()
            ]

        blocks = linear_chain(sdfg)
        assert [kind(b) for b in blocks] == ["kernel", "sync", "kernel", "sync", "copy"]
        assert copies(blocks[-1]) == [("Tmp", "A")]
        assert all(not copies(b) for b in blocks if kind(b) == "kernel")


def test_a_lone_kernel_without_a_copy_is_not_split():
    sdfg = gpu_sdfg("megakernel_lone_kernel")
    state = sdfg.add_state("kernels", is_start_block=True)
    add_kernel(state, "k0")
    sdfg.validate()

    assert InsertGridSyncs().apply_pass(sdfg, {}) is None
    assert linear_chain(sdfg) == [state]


def cpu_megakernel_sdfg(name: str, tmp_transient: bool = True) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for array in "ABC":
        sdfg.add_array(array, [N], dace.float64)
    if tmp_transient:
        sdfg.add_transient("Tmp", [N], dace.float64)
    else:
        sdfg.add_array("Tmp", [N], dace.float64)
    return sdfg


def add_cpu_kernel(state: dace.SDFGState, label: str, src: str, dst: str, latest: dict | None = None) -> None:
    inputs = {src: latest[src]} if latest is not None and src in latest else None
    tasklet, map_entry, exit_ = state.add_mapped_tasklet(
        label,
        {"i": "0:N"},
        {"a": dace.Memlet(f"{src}[i]")},
        "b = a + 1",
        {"b": dace.Memlet(f"{dst}[i]")},
        schedule=dace.ScheduleType.CPU_Multicore,
        input_nodes=inputs,
        external_edges=True,
    )
    if latest is not None:
        latest[dst] = state.out_edges(exit_)[0].dst


def add_cpu_copy(state: dace.SDFGState, src: str, dst: str, latest: dict | None = None) -> None:
    write = state.add_write(dst)
    state.add_edge(state.add_read(src), None, write, None, dace.Memlet(f"{dst}[0:N]"))
    if latest is not None:
        latest[dst] = write


def run_cpu_megakernel(sdfg: dace.SDFG, extra: dict | None = None) -> None:
    inputs = {"A": np.full(1000, 1.0), "B": np.full(1000, 100.0), "C": np.full(1000, 200.0)} | (extra or {})
    want = copy.deepcopy(inputs)
    sdfg(N=1000, **want)
    fused = copy.deepcopy(sdfg)
    fused.name = f"{sdfg.name}_fused"
    assert len(MegaKernelOptimization(device=dace.dtypes.DeviceType.CPU).apply_pass(fused, {})) == 1
    fused.validate()
    got = copy.deepcopy(inputs)
    fused(N=1000, **got)
    for name in inputs:
        np.testing.assert_array_equal(got[name], want[name])


def test_a_middle_slice_copy_runs_before_the_kernel_that_reads_it():
    sdfg = cpu_megakernel_sdfg("megakernel_cpu_middle_copy")
    state = sdfg.add_state("kernels", is_start_block=True)
    latest: dict = {}
    add_cpu_kernel(state, "k1", "A", "Tmp", latest)
    add_cpu_copy(state, "Tmp", "B", latest)
    add_cpu_kernel(state, "k2", "B", "C", latest)
    add_cpu_kernel(state, "k3", "C", "A", latest)
    run_cpu_megakernel(sdfg)


def test_a_middle_slice_copy_with_a_trailing_copy_of_the_same_scratch_matches():
    sdfg = cpu_megakernel_sdfg("megakernel_cpu_middle_and_trailing_copy")
    state = sdfg.add_state("kernels", is_start_block=True)
    latest: dict = {}
    add_cpu_kernel(state, "k1", "A", "Tmp", latest)
    add_cpu_copy(state, "Tmp", "B")
    add_cpu_kernel(state, "k2", "B", "Tmp", latest)
    add_cpu_copy(state, "Tmp", "A")
    run_cpu_megakernel(sdfg)


def test_a_single_kernel_slice_copy_matches_the_kernel_version():
    sdfg = cpu_megakernel_sdfg("megakernel_cpu_single_kernel_copy")
    state = sdfg.add_state("kernels", is_start_block=True)
    latest: dict = {}
    add_cpu_kernel(state, "k1", "A", "Tmp", latest)
    add_cpu_copy(state, "Tmp", "A")
    run_cpu_megakernel(sdfg)


def test_an_early_slice_copy_of_a_reused_name_stays_early():
    sdfg = cpu_megakernel_sdfg("megakernel_cpu_early_copy", tmp_transient=False)
    state = sdfg.add_state("kernels", is_start_block=True)
    latest: dict = {}
    add_cpu_copy(state, "Tmp", "B")
    add_cpu_kernel(state, "k1", "B", "C", latest)
    add_cpu_kernel(state, "k2", "A", "Tmp", latest)
    run_cpu_megakernel(sdfg, {"Tmp": np.full(1000, 10.0)})


def test_a_copy_sharing_its_destination_with_a_kernel_stays_in_place():
    """Fission cannot cut a copy from a kernel that writes its same destination node; leave the original state valid."""
    for shared_reader in (False, True):
        sdfg = cpu_megakernel_sdfg(f"megakernel_cpu_shared_copy_destination_{shared_reader}", tmp_transient=False)
        state = sdfg.add_state("kernels", is_start_block=True)
        latest: dict = {}
        add_cpu_kernel(state, "k1", "A", "B", latest)
        state.add_edge(state.add_read("Tmp"), None, latest["B"], None, dace.Memlet("B[0:N]"))
        add_cpu_kernel(state, "k2", "B", "C", latest if shared_reader else None)
        sdfg.validate()
        # Both writes produce two, so the shared-writer input itself has one deterministic result.
        run_cpu_megakernel(sdfg, {"Tmp": np.full(1000, 2.0)})


@pytest.mark.gpu
@pytest.mark.parametrize("program, dtype, rank, size", STENCILS, ids=STENCIL_IDS)
def test_the_fused_stencil_matches_the_kernel_per_step_version(program, dtype, rank, size):
    sdfg, fused = fused_stencil(program)
    rng = np.random.default_rng(0)
    inputs = {name: rng.random((size,) * rank).astype(dtype) for name in "AB"}
    want = copy.deepcopy(inputs)
    sdfg(TSTEPS=9, N=size, **want)
    with new_gpu_codegen():
        fused(TSTEPS=9, N=size, **inputs)
    for name in "AB":
        np.testing.assert_array_equal(inputs[name], want[name])


def kernels_under_a_host_loop() -> dace.SDFG:
    """``for b in 0:4 (host): nested { B = A + 1; A = B + 1 }``: two dependent kernels per host iteration."""
    body = gpu_sdfg("megakernel_block_body")
    straight(body, [("A", "B"), ("B", "A")])
    body.remove_data("C")
    body.remove_symbol("T")
    sdfg = gpu_sdfg("megakernel_host_loop")
    sdfg.remove_data("C")
    state = sdfg.add_state("blocks", is_start_block=True)
    entry, exit_ = state.add_map("blocks", {"b": "0:4"}, schedule=dace.ScheduleType.Sequential)
    node = state.add_nested_sdfg(body, {"A": None, "B": None}, {"A": None, "B": None})
    for name in "AB":
        state.add_memlet_path(state.add_read(name), entry, node, dst_conn=name, memlet=dace.Memlet(f"{name}[0:N]"))
        state.add_memlet_path(node, exit_, state.add_write(name), src_conn=name, memlet=dace.Memlet(f"{name}[0:N]"))
    return sdfg


def test_kernels_in_a_nested_sdfg_under_a_host_loop_form_a_chain():
    """The host loop stays on the host; the nested SDFG it calls is one chain, fused once per host iteration."""
    sdfg = kernels_under_a_host_loop()
    sdfg.validate()
    chains = chains_of(sdfg)
    assert len(chains) == 1 and chains[0].region.name == "megakernel_block_body"
    assert len(chains[0].kernels) == 2


@pytest.mark.gpu
def test_a_megakernel_per_host_iteration_matches_the_kernels():
    import cupy

    sdfg = kernels_under_a_host_loop()
    fused = copy.deepcopy(sdfg)
    fused.name = "megakernel_host_loop_fused"
    assert len(MegaKernelOptimization().apply_pass(fused, {})) == 1
    fused.validate()
    init = np.random.default_rng(0).random(1000)
    want = {name: cupy.asarray(init) for name in "AB"}
    got = {name: cupy.asarray(init) for name in "AB"}
    sdfg(N=1000, **want)
    with new_gpu_codegen():
        fused(N=1000, **got)
    for name in "AB":
        np.testing.assert_array_equal(cupy.asnumpy(got[name]), cupy.asnumpy(want[name]))


def add_kernel_from(
    state: dace.SDFGState, label: str, src: str, dst: str, code: str = "b = a + 1", extra: dict | None = None
) -> None:
    """A kernel over ``lo:N`` writing ``dst[i]`` from ``src[i]`` and the ``extra`` inputs."""
    inputs = {"a": dace.Memlet(f"{src}[i]")} | (extra or {})
    tasklet, entry, exit_ = state.add_mapped_tasklet(
        label,
        {"i": "lo:N"},
        inputs,
        code,
        {"b": dace.Memlet(f"{dst}[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    entry.map.schedule = entry.map.schedule.replace(block_size=(256, 1, 1))


def kernel_beside_a_copy_back() -> dace.SDFG:
    """One state with the kernel ``A = A * 0.5`` and the copy of ``device_total``, which the kernel does not touch, to
    the host argument ``total``."""
    sdfg = gpu_sdfg("megakernel_copy_back")
    sdfg.add_array("device_total", [1], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("total", [1], dace.float64)
    state = sdfg.add_state("copy_total_to_host", is_start_block=True)
    state.add_nedge(state.add_read("device_total"), state.add_write("total"), dace.Memlet("device_total[0]"))
    unused, entry, unused_exit = state.add_mapped_tasklet(
        "halve",
        {"i": "0:N"},
        {"a": dace.Memlet("A[i]")},
        "b = a * 0.5",
        {"b": dace.Memlet("A[i]")},
        schedule=dace.ScheduleType.GPU_Device,
        external_edges=True,
    )
    entry.map.schedule = entry.map.schedule.replace(block_size=(256, 1, 1))
    sdfg.validate()
    return sdfg


def test_a_copy_back_beside_a_kernel_leaves_no_isolated_node():
    """Reproducer (12-25): 'Isolated node (at state copy_total_to_host_kernels, node total)'. The container of a copy
    back that no kernel of the state touches stayed in the state of the kernels as well, without an edge."""
    sdfg = kernel_beside_a_copy_back()
    GatherKernelStates().apply_pass(sdfg, {})
    sdfg.validate()
    (copy_back,) = (s for s in sdfg.states() if any(n.data == "total" for n in s.data_nodes()))
    (kernels,) = (s for s in sdfg.states() if any(n.data == "A" for n in s.data_nodes()))
    assert copy_back is not kernels
    assert {n.data for n in copy_back.data_nodes()} == {"device_total", "total"}


@pytest.mark.gpu
def test_a_copy_back_beside_a_kernel_gives_both_values():
    import cupy

    sdfg = kernel_beside_a_copy_back()
    GatherKernelStates().apply_pass(sdfg, {})
    arrays = {name: cupy.arange(1000.0) for name in "ABC"}
    total = np.zeros(1)
    with new_gpu_codegen():
        sdfg(N=1000, device_total=cupy.full(1, 3.0), total=total, **arrays)
    np.testing.assert_array_equal(cupy.asnumpy(arrays["A"]), np.arange(1000.0) * 0.5)
    assert total[0] == 3.0


def test_a_copy_back_ahead_of_the_kernel_that_rewrites_its_source_stays_there():
    """``total = device_total`` and behind it, by an empty edge, a kernel that adds to ``device_total``: the copy went into
    the state after the kernel, and the host got the later value."""
    sdfg = kernel_beside_a_copy_back()
    (state,) = sdfg.states()
    (entry,) = (n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry))
    (halve,) = (n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet))
    (source,) = (n for n in state.data_nodes() if n.data == "device_total")
    halve.add_out_connector("c")
    halve.code = CodeBlock("b = a * 0.5; c = a")
    added = dace.Memlet("device_total[0]", wcr="lambda x, y: x + y")
    state.add_memlet_path(halve, state.exit_node(entry), state.add_write("device_total"), src_conn="c", memlet=added)
    state.add_nedge(source, entry, dace.Memlet())
    sdfg.validate()

    GatherKernelStates().apply_pass(sdfg, {})
    sdfg.validate()
    (copy_back,) = (s for s in sdfg.states() if any(n.data == "total" for n in s.data_nodes()))
    assert entry in copy_back.nodes(), "the copy back is behind the kernel that writes its source"


def kernels_split_by_a_reassigned_bound() -> dace.SDFG:
    """Two kernel states that the edge between them splits: it reassigns their lower bound from a host array, and the
    second state computes on the host the scalar its kernel takes by value."""
    sdfg = gpu_sdfg("megakernel_split_by_bound")
    sdfg.add_array("bounds", [2], dace.int64)
    sdfg.add_scalar("scale", dace.float64, transient=True)
    sdfg.add_symbol("lo", dace.int64)
    init = sdfg.add_state("init", is_start_block=True)
    first, second = sdfg.add_state("first"), sdfg.add_state("second")
    sdfg.add_edge(init, first, dace.InterstateEdge(assignments={"lo": "bounds[0]"}))
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"lo": "bounds[1]"}))
    sdfg.add_state_after(second, "done")
    add_kernel_from(first, "k_first", "A", "B")
    add_kernel_from(second, "k_second", "B", "C", "b = a * s", {"s": dace.Memlet("scale[0]")})
    host = second.add_tasklet("set_scale", {}, {"out"}, "out = 2.0")
    scale = next(n for n in second.data_nodes() if n.data == "scale")
    second.add_edge(host, "out", scale, None, dace.Memlet("scale[0]"))
    return sdfg


def test_kernels_split_by_a_reassigned_bound_become_one_state_and_one_megakernel():
    """Renaming each write of ``lo``, sifting the assignments up and fusing the states leaves both kernels in one
    state, the host tasklet in a state before it, and one cooperative kernel."""
    sdfg = kernels_split_by_a_reassigned_bound()
    sdfg.validate()
    fused = copy.deepcopy(sdfg)
    fused.name = "megakernel_split_by_bound_fused"
    chains = MegaKernelOptimization().apply_pass(fused, {})
    fused.validate()

    assert len(chains) == 1 and len(chains[0].kernels) == 2
    kernel_states = {id(s) for s in chains[0].blocks for k in chains[0].kernels if k in s.nodes()}
    assert len(kernel_states) == 1
    cooperative = [
        n
        for n, state in fused.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry)
        and n.map.schedule == dace.ScheduleType.GPU_Device
        and has_grid_sync(state, n)
    ]
    assert len(cooperative) == 1
    kernel_bounds = {
        str(n.map.range[0][0])
        for n, _ in fused.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.ScheduleType.Sequential
    }
    assert "lo" not in kernel_bounds


@pytest.mark.gpu
def test_kernels_split_by_a_reassigned_bound_match_as_one_megakernel():
    import cupy

    sdfg = kernels_split_by_a_reassigned_bound()
    fused = copy.deepcopy(sdfg)
    fused.name = "megakernel_split_by_bound_run"
    MegaKernelOptimization().apply_pass(fused, {})
    rng = np.random.default_rng(0)
    init = {name: rng.random(1000) for name in "ABC"}
    want = {name: cupy.asarray(v) for name, v in init.items()}
    got = {name: cupy.asarray(v) for name, v in init.items()}
    bounds = np.array([3, 17], dtype=np.int64)
    sdfg(N=1000, bounds=bounds, **want)
    with new_gpu_codegen():
        fused(N=1000, bounds=bounds, **got)
    for name in "ABC":
        np.testing.assert_array_equal(cupy.asnumpy(got[name]), cupy.asnumpy(want[name]))


def kernels_after_a_conditional_bound() -> dace.SDFG:
    """A conditional picks the lower bound ``lo`` of two kernels; host code after them reads ``lo`` too."""
    sdfg = gpu_sdfg("megakernel_conditional_bound")
    sdfg.add_symbol("lo", dace.int64)
    sdfg.add_symbol("flag", dace.int64)
    sdfg.add_array("out", [1], dace.int64)
    pick = ConditionalBlock("pick_lo")
    sdfg.add_node(pick, is_start_block=True)
    for condition, value in [("flag > 0", 3), (None, 5)]:
        branch = ControlFlowRegion(f"lo_{value}", sdfg=sdfg)
        set_lo = branch.add_state(f"set_{value}", is_start_block=True)
        branch.add_edge(
            set_lo, branch.add_state(f"set_{value}_done"), dace.InterstateEdge(assignments={"lo": str(value)})
        )
        pick.add_branch(CodeBlock(condition) if condition else None, branch)
    kernels = sdfg.add_state_after(pick, "kernels")
    add_kernel_from(kernels, "k_first", "A", "B")
    add_kernel_from(kernels, "k_second", "B", "C")
    host = sdfg.add_state_after(kernels, "host")
    tasklet = host.add_tasklet("read_lo", {}, {"o"}, "o = lo")
    host.add_edge(tasklet, "o", host.add_write("out"), None, dace.Memlet("out[0]"))
    return sdfg


@pytest.mark.gpu
def test_a_bound_the_host_reads_after_the_kernels_stays_on_the_host():
    """The conditional assigning ``lo`` leaves the chain: a kernel cannot hand ``lo`` to the host code after it."""
    import cupy

    sdfg = kernels_after_a_conditional_bound()
    sdfg.validate()
    fused = copy.deepcopy(sdfg)
    fused.name = "megakernel_conditional_bound_fused"
    chains = MegaKernelOptimization().apply_pass(fused, {})
    fused.validate()

    assert len(chains) == 1 and len(chains[0].kernels) == 2
    assert not any(isinstance(b, ConditionalBlock) for b in chains[0].blocks)
    nested = [n for n, _ in fused.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)]
    assert not any(conn.startswith("__sym_out") for n in nested for conn in n.out_connectors)

    rng = np.random.default_rng(0)
    init = {name: rng.random(1000) for name in "ABC"}
    want = {name: cupy.asarray(v) for name, v in init.items()}
    got = {name: cupy.asarray(v) for name, v in init.items()}
    out_want, out_got = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
    sdfg(N=1000, flag=1, out=out_want, **want)
    with new_gpu_codegen():
        fused(N=1000, flag=1, out=out_got, **got)
    assert out_got[0] == out_want[0] == 3
    for name in "ABC":
        np.testing.assert_array_equal(cupy.asnumpy(got[name]), cupy.asnumpy(want[name]))


def test_independent_host_scalar_states_hoist_past_a_kernel_and_stop():
    """Two host scalar states next to each other can each run before the other: hoisting must not swap them forever."""
    sdfg = gpu_sdfg("megakernel_two_scalar_states")
    kernel = sdfg.add_state("kernel", is_start_block=True)
    add_kernel(kernel, "k0")
    previous = kernel
    for name in "xy":
        sdfg.add_scalar(name, dace.float64, transient=True)
        state = sdfg.add_state_after(previous, f"scalar_{name}")
        tasklet = state.add_tasklet(name, {}, {"o"}, "o = 1.0")
        state.add_edge(tasklet, "o", state.add_write(name), None, dace.Memlet(f"{name}[0]"))
        previous = state
    sdfg.add_state_after(previous, "end")
    assert hoist_host_scalar_states(sdfg, GPU) == 2
    assert [b.label for b in linear_chain(sdfg)] == ["scalar_x", "scalar_y", "kernel", "end"]


@pytest.mark.parametrize("program, dtype, rank, size", STENCILS, ids=STENCIL_IDS)
def test_a_cpu_stencil_time_loop_is_one_omp_team_with_three_barriers(program, dtype, rank, size):
    """On the CPU, the time loop runs in one ``omp parallel`` team and its three grid barriers become ``omp barrier``s.
    Both stencils and the copy back into the stencil's input are ``omp for nowait`` loops, each one followed by a
    barrier. Static scheduling gives a thread the same iterations in every stage."""
    sdfg = program.to_sdfg(simplify=True)
    auto_optimize(sdfg, dace.dtypes.DeviceType.CPU)
    fused = copy.deepcopy(sdfg)
    fused.name = f"{sdfg.name}_cpu_megakernel"
    assert len(MegaKernelOptimization(device=dace.dtypes.DeviceType.CPU).apply_pass(fused, {})) == 1
    fused.validate()
    team = next(n for n, s in fused.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry))
    team.map.schedule = team.map.schedule.replace(num_threads=4)

    code = fused.generate_code()[0].clean_code
    assert code.count("#pragma omp parallel") == 1
    assert code.count("#pragma omp for nowait schedule(static)") == 3 and code.count("#pragma omp barrier") == 3
    assert "memcpy" not in code

    rng = np.random.default_rng(0)
    inputs = {name: rng.random((size,) * rank).astype(dtype) for name in "AB"}
    want = copy.deepcopy(inputs)
    sdfg(TSTEPS=9, N=size, **want)
    fused(TSTEPS=9, N=size, **inputs)
    for name in "AB":
        np.testing.assert_array_equal(inputs[name], want[name])


#: How stage B reads what stage A wrote (memlet, tasklet code), and whether a grid barrier must separate them under
#: column ownership
COLUMN_READS = [
    ("X[k, i]", "y = x + 1", 0),  # Same element, B's levels start one below A's
    ("X[k - 1, i]", "y = x + 1", 0),  # The level above, in the same column
    ("X[k, (i + 1) % N]", "y = x + 1", 1),  # The next column: another thread
    ("X[0:K, 0:N]", "y = x[k, idx] + 1", 1),  # A column through an index array: any thread
]
COLUMN_READ_IDS = ["same_element", "level_above", "next_column", "indirect_column"]


def two_column_stages(read: str, code: str) -> dace.SDFG:
    """Stage A writes ``X[k, i]`` on levels ``0:K``; stage B, on levels ``1:K``, writes ``Y[k, i]`` from ``read``."""
    sdfg = dace.SDFG("megakernel_two_column_stages")
    sdfg.add_symbol("K", dace.int64)
    for name in "WXY":
        sdfg.add_array(name, ["K", N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("IDX", [N], dace.int64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state("stages", is_start_block=True)
    stages = [
        ("A", "0:K", {"w": dace.Memlet("W[k, i]")}, "x = 2 * w", "x", "X"),
        ("B", "1:K", {"x": dace.Memlet(read), "idx": dace.Memlet("IDX[i]")}, code, "y", "Y"),
    ]
    latest: dict = {}  # B reads X through the access node A writes it to, so B runs after A
    for label, levels, inputs, tasklet_code, out, dst in stages:
        tasklet, entry, exit_ = state.add_mapped_tasklet(
            label,
            {"k": levels, "i": "0:N"},
            inputs,
            tasklet_code,
            {out: dace.Memlet(f"{dst}[k, i]")},
            schedule=dace.ScheduleType.GPU_Device,
            input_nodes={m.data: latest[m.data] for m in inputs.values() if m.data in latest},
            external_edges=True,
        )
        entry.map.schedule = entry.map.schedule.replace(block_size=(256, 1, 1))
        latest[dst] = state.out_edges(exit_)[0].dst
    return sdfg


@pytest.mark.parametrize("read, code, barriers", COLUMN_READS, ids=COLUMN_READ_IDS)
def test_a_stage_reading_only_its_own_column_needs_no_grid_barrier(read, code, barriers):
    """With one thread per column ``i`` and the levels ``k`` a loop in that thread, the thread that writes ``X[k, i]``
    also runs every read of column ``i``, whatever level range each stage covers. Only a read of another column
    (shifted or through ``IDX``) needs a grid barrier."""
    sdfg = two_column_stages(read, code)
    sdfg.validate()
    assert (InsertGridSyncs(sync_all=False).apply_pass(sdfg, {}) or 0) == barriers


def column_stage_in_a_nested_sdfg(read: str) -> dace.SDFG:
    """Stage A writes ``X[k, i]``; stage B's body is a nested SDFG that gets all of ``X`` and ``Y`` and reads ``read``
    (in its own symbols ``kk``, ``ii``) for ``Y[kk, ii]``."""
    sdfg = two_column_stages("X[k, i]", "y = x + 1")
    state = sdfg.start_block
    b_entry = next(n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry) and n.map.label.startswith("B"))
    state.remove_nodes_from(state.scope_subgraph(b_entry).nodes())
    for node in [n for n in state.data_nodes() if state.degree(n) == 0]:
        state.remove_node(node)

    body = dace.SDFG("column_body")
    body.add_symbol("kk", dace.int64)
    body.add_symbol("ii", dace.int64)
    body.add_symbol("K", dace.int64)
    for name in "XY":
        body.add_array(name, ["K", N], dace.float64, storage=dace.StorageType.GPU_Global)
    inner = body.add_state("body", is_start_block=True)
    tasklet = inner.add_tasklet("B", {"x"}, {"y"}, "y = x + 1")
    inner.add_edge(inner.add_read("X"), None, tasklet, "x", dace.Memlet(read))
    inner.add_edge(tasklet, "y", inner.add_write("Y"), None, dace.Memlet("Y[kk, ii]"))

    entry, exit_ = state.add_map("B", {"k": "1:K", "i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    entry.map.schedule = entry.map.schedule.replace(block_size=(256, 1, 1))
    node = state.add_nested_sdfg(body, {"X"}, {"Y"}, symbol_mapping={"K": "K", "N": "N", "kk": "k", "ii": "i"})
    x_written = next(n for n in state.data_nodes() if n.data == "X")
    state.add_memlet_path(x_written, entry, node, dst_conn="X", memlet=dace.Memlet("X[0:K, 0:N]"))
    state.add_memlet_path(node, exit_, state.add_write("Y"), src_conn="Y", memlet=dace.Memlet("Y[0:K, 0:N]"))
    return sdfg


@pytest.mark.parametrize("read, barriers", [("X[kk - 1, ii]", 0), ("X[kk, (ii + 1) % N]", 1)], ids=["own", "next"])
def test_a_nested_sdfg_stage_is_keyed_by_the_memlets_inside_it(read, barriers):
    """The whole-array connectors of a nested SDFG say nothing about which elements one iteration touches; the memlets
    inside it, in the iteration's symbols, do."""
    sdfg = column_stage_in_a_nested_sdfg(read)
    sdfg.validate()
    assert (InsertGridSyncs(sync_all=False).apply_pass(sdfg, {}) or 0) == barriers


def test_a_column_keys_whichever_dimension_it_indexes():
    """``T`` keeps its levels contiguous (``T[i, k]``, the transpose of the other arrays): stage B still reads the
    column ``i`` that its own thread wrote in stage A, so no barrier is needed."""
    sdfg = two_column_stages("X[k, i]", "y = x + 1")
    sdfg.add_array("T", [N, "K"], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.start_block
    for node in state.nodes():
        for edge in state.all_edges(node):
            if edge.data.data == "X":
                edge.data = dace.Memlet(str(edge.data).replace("X[", "T[").replace("[k, i]", "[i, k]"))
        if isinstance(node, dace.nodes.AccessNode) and node.data == "X":
            node.data = "T"
    sdfg.validate()
    assert (InsertGridSyncs(sync_all=False).apply_pass(sdfg, {}) or 0) == 0


# Reproducer: a megakernel without a grid barrier launched normally, and its host code called a block-count function
# that only cooperative kernels emitted ("__dace_persistent_blocks_... was not declared in this scope").
def test_a_barrier_free_megakernel_defines_the_block_count_its_host_reads():
    read, code, _ = COLUMN_READS[COLUMN_READ_IDS.index("same_element")]
    sdfg = two_column_stages(read, code)
    mk = MegaKernelOptimization()
    mk.sync_all = False
    mk.apply_pass(sdfg, {})
    with new_gpu_codegen():
        objects = sdfg.generate_code()
    units = {
        name: "\n".join(o.clean_code for o in objects if o.target.target_name == name)
        for name in ("cpu", "experimental_cuda")
    }
    function = "__dace_persistent_blocks_megakernel_two_column_stages_megakernel_0"
    assert "LaunchCooperativeKernel" not in units["experimental_cuda"]
    assert f"int {function}(" in units["experimental_cuda"] and f"{function}(__state)" in units["cpu"]
    assert f"DACE_EXPORTED int {function}(" in units["cpu"]


@pytest.mark.gpu
@pytest.mark.parametrize("read, code, barriers", COLUMN_READS, ids=COLUMN_READ_IDS)
def test_column_owned_stages_match_the_kernels(read, code, barriers):
    """The megakernel runs both stages by column ownership (a thread loops over the levels of the columns it owns,
    from the first one it owns in steps of the grid), with a barrier only where B reads another column."""
    import cupy

    sdfg = two_column_stages(read, code)
    fused = copy.deepcopy(sdfg)
    fused.name = "megakernel_two_column_stages_fused"
    mk = MegaKernelOptimization()
    mk.sync_all = False
    assert len(mk.apply_pass(fused, {})) == 1
    fused.validate()
    syncs = [n for n, s in fused.all_nodes_recursive() if isinstance(n, Sync)]
    assert len(syncs) == barriers
    loops = sorted(
        (n.map.params[0], str(n.map.range[0][2]))
        for n, s in fused.all_nodes_recursive()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dace.ScheduleType.Sequential
    )
    # The columns stride over the grid and the levels loop inside: owned where that saves the barrier, else through
    # the flat grid-stride index (54e5bb2f4: the grid stride runs over the innermost dimension, the others stay loops)
    columns = ("i", "__mk_nthreads") if barriers == 0 else ("__mk_g", "__mk_nthreads")
    assert loops == [columns, columns, ("k", "1"), ("k", "1")]

    rng = np.random.default_rng(0)
    size, levels = 70001, 5
    inputs = {"W": rng.random((levels, size)), "X": np.zeros((levels, size)), "Y": np.zeros((levels, size))}
    index = rng.integers(0, size, size)
    want = {name: cupy.asarray(value) for name, value in inputs.items()}
    got = {name: cupy.asarray(value) for name, value in inputs.items()}
    sdfg(K=levels, N=size, IDX=cupy.asarray(index), **want)
    with new_gpu_codegen():
        fused(K=levels, N=size, IDX=cupy.asarray(index), **got)
    for name in "XY":
        np.testing.assert_array_equal(cupy.asnumpy(got[name]), cupy.asnumpy(want[name]))


COLUMN_LEVELS = 4


def stage_with_a_column_scratch() -> dace.SDFG:
    """Stage A writes ``X[i] = W[i] + 1``; stage B keeps a column ``C[k] = X[i] + k`` that only its map scope touches
    and writes ``Y[k, i] = 2 * C[k]``. Offloading places such a column in global memory (``GPU_Global``)."""
    sdfg = dace.SDFG("megakernel_column_scratch")
    for name in "WX":
        sdfg.add_array(name, [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("Y", [COLUMN_LEVELS, N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_transient("C", [COLUMN_LEVELS], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state("stages", is_start_block=True)
    add_kernel(state, "A", "W", "X")
    entry, exit_ = state.add_map("B", {"i": "0:N"}, schedule=dace.ScheduleType.GPU_Device)
    entry.map.schedule = entry.map.schedule.replace(block_size=(256, 1, 1))
    fill_entry, fill_exit = state.add_map("fill", {"k": f"0:{COLUMN_LEVELS}"}, schedule=dace.ScheduleType.Sequential)
    use_entry, use_exit = state.add_map("use", {"k": f"0:{COLUMN_LEVELS}"}, schedule=dace.ScheduleType.Sequential)
    fill = state.add_tasklet("fill", {"x"}, {"c"}, "c = x + k")
    use = state.add_tasklet("use", {"c"}, {"y"}, "y = 2 * c")
    column = state.add_access("C")
    state.add_memlet_path(state.add_read("X"), entry, fill_entry, fill, dst_conn="x", memlet=dace.Memlet("X[i]"))
    state.add_memlet_path(fill, fill_exit, column, src_conn="c", memlet=dace.Memlet("C[k]"))
    state.add_memlet_path(column, use_entry, use, dst_conn="c", memlet=dace.Memlet("C[k]"))
    state.add_memlet_path(use, use_exit, exit_, state.add_write("Y"), src_conn="y", memlet=dace.Memlet("Y[k, i]"))
    return sdfg


def test_a_column_only_one_stage_scope_touches_stays_per_thread():
    """A global-memory transient only a stage's map scope touches holds one iteration's data: the megakernel keeps it
    per thread instead of hoisting it into one buffer every thread races on."""
    sdfg = stage_with_a_column_scratch()
    sdfg.validate()
    assert len(MegaKernelOptimization().apply_pass(sdfg, {})) == 1
    sdfg.validate()
    body = next(n for n, s in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG)).sdfg
    assert "C" not in sdfg.arrays
    assert body.arrays["C"].transient and body.arrays["C"].storage == dace.StorageType.Register


@pytest.mark.gpu
def test_a_per_thread_column_matches_the_kernels():
    import cupy

    sdfg = stage_with_a_column_scratch()
    fused = copy.deepcopy(sdfg)
    fused.name = "megakernel_column_scratch_fused"
    assert len(MegaKernelOptimization().apply_pass(fused, {})) == 1
    size = 70001
    w = np.random.default_rng(0).random(size)
    want = {"W": cupy.asarray(w), "X": cupy.zeros(size), "Y": cupy.zeros((COLUMN_LEVELS, size))}
    got = {"W": cupy.asarray(w), "X": cupy.zeros(size), "Y": cupy.zeros((COLUMN_LEVELS, size))}
    sdfg(N=size, **want)
    with new_gpu_codegen():
        fused(N=size, **got)
    for name in "XY":
        np.testing.assert_array_equal(cupy.asnumpy(got[name]), cupy.asnumpy(want[name]))


N_ROWS, M_COLS = dace.symbol("N_ROWS"), dace.symbol("M_COLS")


@dace.program
def row_sums_then_flip(a: dace.float64[N_ROWS, M_COLS], b: dace.float64[N_ROWS], c: dace.float64[N_ROWS]):
    for i in dace.map[0:N_ROWS]:
        b[i] = np.sum(a[i])
    for i in dace.map[0:N_ROWS]:
        c[i] = b[N_ROWS - 1 - i] * 2.0


def megakernel_with_a_library_node() -> dace.SDFG:
    """Two kernels, the first holding a ``Reduce`` per iteration, as one cooperative megakernel."""
    sdfg = row_sums_then_flip.to_sdfg(simplify=True)
    canonicalize(sdfg, validate=True, validate_all=False, target="gpu")
    offload_to_gpu(sdfg)
    sdfg = finalize_for_target(sdfg, "gpu", validate=True) or sdfg
    MegaKernelOptimization().apply_pass(sdfg, {})
    return sdfg


def test_a_megakernel_body_keeps_no_thread_block_map_and_launches_its_resident_blocks():
    """A megakernel spans threads, so a map below it (a library node's expansion, a map's default schedule) runs per
    thread. Left a thread-block map, the kernel was not tiled and the launch took its thread range ``256 * nblk`` for
    the grid, which no cooperative launch holds (qe_vexx_k on GPU, T48-50) or which conflicted with the block size."""
    with dace.config.set_temporary("compiler", "cuda", "device_multiprocessors", value=132):
        rendering = render(megakernel_with_a_library_node(), language="cuda")
    grids = re.findall(
        r"LaunchCooperativeKernel\([^;]*?, cpf_launch_dim3\((.*?)\), cpf_launch_dim3\((\d+), 1, 1\)",
        rendering.device_code,
    )
    assert len(grids) == 1, "one cooperative launch"
    grid, block = grids[0]
    assert block == "256" and "256" not in grid, f"the grid is the resident block count, not {grid}"


def test_a_library_node_in_a_megakernel_takes_no_block_collective():
    """Inside a kernel whose grid is final, every thread runs its own iterations: no block of lanes is there to share
    one node, so the in-kernel lowering is not the block collective."""
    sdfg = megakernel_with_a_library_node()
    assert any(
        isinstance(n, dace.nodes.MapEntry)
        and n.map.schedule == dace.ScheduleType.GPU_Device
        and has_grid_sync(parent, n)
        for n, parent in sdfg.all_nodes_recursive()
    ), "the megakernel holds a grid barrier, so its body runs per thread"
    libs = [(n, st) for n, st in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.LibraryNode)]
    assert libs, "the row sum is still a library node before expansion"
    for node, state in libs:
        assert in_kernel_block_implementation(node, state) is None


def cpu_stages_with_a_copy(as_edge: bool) -> dace.SDFG:
    """``B = A + 1``, the copy ``C[1:N-1] = B[1:N-1]`` (a library node, or an edge between the access nodes), then ``D = 2 * C``, in
    one state."""
    sdfg = dace.SDFG("cpu_megakernel_copy")
    sdfg.add_symbol("N", dace.int64)
    for name in "ABCD":
        sdfg.add_array(name, [N], dace.float64)
    state = sdfg.add_state()
    _, _, first_exit = state.add_mapped_tasklet(
        "first",
        {"i": "0:N"},
        {"a": dace.Memlet("A[i]")},
        "b = a + 1",
        {"b": dace.Memlet("B[i]")},
        schedule=dace.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    b_node = state.out_edges(first_exit)[0].dst
    c_node = state.add_access("C")
    if as_edge:
        state.add_nedge(b_node, c_node, dace.Memlet("B[1:N - 1] -> C[1:N - 1]"))
    else:
        copy_node = CopyLibraryNode("copy_b_to_c")
        state.add_node(copy_node)
        state.add_edge(b_node, None, copy_node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("B[1:N - 1]"))
        state.add_edge(copy_node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, c_node, None, dace.Memlet("C[1:N - 1]"))
    state.add_mapped_tasklet(
        "second",
        {"i": "1:N - 1"},
        {"c": dace.Memlet("C[i]")},
        "d = 2 * c",
        {"d": dace.Memlet("D[i]")},
        schedule=dace.ScheduleType.CPU_Multicore,
        input_nodes={"C": c_node},
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize("as_edge", [False, True], ids=["library_node", "copy_edge"])
def test_a_copy_between_cpu_stages_is_work_shared_by_the_team(as_edge):
    """A copy between two CPU kernels became one ``std::memcpy`` every team thread ran in full: redundant work and a
    data race. It is a work-shared map like the kernels around it."""
    sdfg = cpu_stages_with_a_copy(as_edge)
    assert len(MegaKernelOptimization(device=dace.dtypes.DeviceType.CPU).apply_pass(sdfg, {})) == 1
    sdfg.validate()
    team = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry))
    team.map.schedule = team.map.schedule.replace(num_threads=4)

    body = next(n.sdfg for n, _ in sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.NestedSDFG))
    for state in body.states():
        assert not any(isinstance(n, CopyLibraryNode) for n in state.nodes())
        unshared = [
            n
            for n in state.nodes()
            if isinstance(n, dace.nodes.Tasklet) and state.entry_node(n) is None and n.label != "team_size"
        ]
        assert not unshared, f"tasklets outside every work-shared map: {unshared}"
        assert not any(isinstance(n, dace.nodes.NestedSDFG) for n in state.nodes())
    assert not any(isinstance(desc, dace.data.View) for desc in body.arrays.values())

    code = sdfg.generate_code()[0].clean_code
    assert "memcpy" not in code
    assert code.count("#pragma omp parallel") == 1
    assert code.count("#pragma omp for simd nowait schedule(static)") == 3 and code.count("#pragma omp barrier") == 2

    rng = np.random.default_rng(0)
    arrays = {name: rng.random(1000) for name in "ABCD"}
    arrays["C"][:], arrays["D"][:] = 0, 0
    inner = slice(1, -1)
    want = 2 * (arrays["A"][inner] + 1)
    sdfg(N=1000, **arrays)
    np.testing.assert_array_equal(arrays["D"][inner], want)
    np.testing.assert_array_equal(arrays["C"][inner], arrays["A"][inner] + 1)


if __name__ == "__main__":
    test_a_barrier_free_megakernel_defines_the_block_count_its_host_reads()
    test_a_time_loop_of_stencil_kernels_is_one_chain(jacobi_2d_test.kernel)
    test_a_time_loop_of_stencil_kernels_is_one_chain(heat_3d_test.heat_3d_kernel)
    test_a_kernel_state_with_a_view_forms_no_chain()
    test_host_work_between_loops_splits_them_into_two_chains()
    test_a_loop_that_breaks_still_finds_its_kernel()
    test_a_loop_whose_condition_reads_data_keeps_only_its_body()
    test_the_cooperative_launch_survives_serialization()
    test_a_sizing_that_names_no_kernel_map_is_refused()
    test_a_cooperative_kernel_launches_cooperatively_and_sizes_its_grid()
    test_the_sized_grid_runs_every_block_at_once()
    test_grid_syncs_separate_exactly_the_dependent_stages(straight, [("A", "A"), ("B", "B")], ["stage", "stage"])
    test_grid_syncs_separate_exactly_the_dependent_stages(
        straight, [("A", "B"), ("B", "C")], ["stage", "sync", "stage"]
    )
    test_grid_syncs_separate_exactly_the_dependent_stages(looped, [("A", "A")], ["stage", "sync"])
    test_sync_all_separates_independent_stages_too()
    test_a_small_dimension_stays_a_loop_in_every_thread()
    for program in [stencil[0] for stencil in STENCILS]:
        test_a_stencil_time_loop_is_one_cooperative_launch_with_grid_syncs_between_stages(program)
    test_a_slice_copy_after_the_last_kernel_is_its_own_stage()
    test_a_lone_kernel_without_a_copy_is_not_split()
    test_a_middle_slice_copy_runs_before_the_kernel_that_reads_it()
    test_a_middle_slice_copy_with_a_trailing_copy_of_the_same_scratch_matches()
    test_a_single_kernel_slice_copy_matches_the_kernel_version()
    test_an_early_slice_copy_of_a_reused_name_stays_early()
    test_a_copy_sharing_its_destination_with_a_kernel_stays_in_place()
    for stencil in STENCILS:
        test_the_fused_stencil_matches_the_kernel_per_step_version(*stencil)
    test_kernels_in_a_nested_sdfg_under_a_host_loop_form_a_chain()
    test_a_megakernel_per_host_iteration_matches_the_kernels()
    test_kernels_split_by_a_reassigned_bound_become_one_state_and_one_megakernel()
    test_kernels_split_by_a_reassigned_bound_match_as_one_megakernel()
    test_a_bound_the_host_reads_after_the_kernels_stays_on_the_host()
    test_independent_host_scalar_states_hoist_past_a_kernel_and_stop()
    for stencil in STENCILS:
        test_a_cpu_stencil_time_loop_is_one_omp_team_with_three_barriers(*stencil)
    for column_read in COLUMN_READS:
        test_a_stage_reading_only_its_own_column_needs_no_grid_barrier(*column_read)
    for column_read in COLUMN_READS:
        test_column_owned_stages_match_the_kernels(*column_read)
    test_a_nested_sdfg_stage_is_keyed_by_the_memlets_inside_it("X[kk - 1, ii]", 0)
    test_a_nested_sdfg_stage_is_keyed_by_the_memlets_inside_it("X[kk, (ii + 1) % N]", 1)
    test_a_column_keys_whichever_dimension_it_indexes()
    test_a_column_only_one_stage_scope_touches_stays_per_thread()
    test_a_per_thread_column_matches_the_kernels()
    test_a_megakernel_body_keeps_no_thread_block_map_and_launches_its_resident_blocks()
    test_a_library_node_in_a_megakernel_takes_no_block_collective()
    test_a_copy_between_cpu_stages_is_work_shared_by_the_team(False)
    test_a_copy_between_cpu_stages_is_work_shared_by_the_team(True)
