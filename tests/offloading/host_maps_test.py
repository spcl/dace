# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Maps the offloading keeps on the HOST, and the things it must never offload at all.

Structural tests: they assert which schedule each map came out with, so they do not need a GPU. The ``gpu`` tests run
the offloaded graph against the host one.
"""

import numpy as np
import pytest

import dace
from dace.libraries.blas.nodes.gemm import Gemm
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.loop_specialization import SPECIALIZATION_FALLBACK_PIN
from dace.transformation.passes.offloading.host_maps import (
    host_maps,
    is_fallback_loop,
    map_containers_and_traffic,
    maps_pinned_by_host_loops,
    moved_elements,
)
from dace.transformation.passes.offloading.offload_to_accelerator import (
    OffloadToAccelerator,
)
from dace.transformation.passes.offloading.offloading_helpers import callback_symbol_names, is_callback_tasklet
from dace.transformation.passes.offloading.paths import in_sequential_specialization_arm
from dace.transformation.passes.parallelization.wavefront.skew import WAVEFRONT_PIN

NB = dace.symbol("NB")
NLEV = dace.symbol("NLEV")
NPROMA = dace.symbol("NPROMA")


def dace_inhibitor(f):
    """Marks a function the frontend must NOT parse, so the call becomes a real callback."""
    return f


@dace.program
def icon_zekinh_gather(
    e_bln: dace.float64[NB, 3, NPROMA],
    edge_idx: dace.int32[NB, NPROMA, 3],
    edge_blk: dace.int32[NB, NPROMA, 3],
    z_kin_hor_e: dace.float64[NB, NLEV, NPROMA],
    z_ekinh: dace.float64[NB, NLEV, NPROMA],
):
    """ICON ``velocity_zekinh_block``: cell-from-edges bilinear interpolation.

    The canonical "parent map only launches" shape -- ``jb`` over blocks exists to launch the
    ``jk``/``jc`` work under it, and its body's extents do not mention ``jb``.
    """
    for jb in dace.map[0:NB]:
        for jk, jc in dace.map[0:NLEV, 0:NPROMA]:
            z_ekinh[jb, jk, jc] = (
                e_bln[jb, 0, jc] * z_kin_hor_e[edge_blk[jb, jc, 0], jk, edge_idx[jb, jc, 0]]
                + e_bln[jb, 1, jc] * z_kin_hor_e[edge_blk[jb, jc, 1], jk, edge_idx[jb, jc, 1]]
                + e_bln[jb, 2, jc] * z_kin_hor_e[edge_blk[jb, jc, 2], jk, edge_idx[jb, jc, 2]]
            )


def map_schedules(sdfg: dace.SDFG) -> dict:
    """Every map in ``sdfg`` by label -> schedule, nested SDFGs included."""
    return {
        node.map.label: node.map.schedule for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)
    }


def outer_map_label(sdfg: dace.SDFG) -> str:
    """The label of the map over ``jb`` -- the one whose body is the kernel."""
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and parent.entry_node(node) is None and "jb" in node.map.params:
            return node.map.label
    raise AssertionError("no top-level jb map in the gather kernel")


def zekinh_sdfg() -> dace.SDFG:
    return icon_zekinh_gather.to_sdfg(simplify=False)


def test_without_host_maps_the_outer_map_is_the_kernel():
    """The control: with nothing named, the outer map is offloaded and its body is sequential.

    Without this the pinning tests below could pass while doing nothing, because they would be
    asserting the schedule the pass produces anyway.
    """
    sdfg = zekinh_sdfg()
    outer = outer_map_label(sdfg)
    assert not host_maps(sdfg, None) and not host_maps(sdfg, [])
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})

    schedules = map_schedules(sdfg)
    assert schedules[outer] == dace.ScheduleType.GPU_Device
    inner = [s for label, s in schedules.items() if label != outer]
    assert inner, "the gather kernel has maps under jb"
    assert all(s == dace.ScheduleType.Sequential for s in inner), schedules


@pytest.mark.parametrize("by_node", [False, True], ids=["label", "map_entry"])
def test_a_named_host_map_keeps_the_host_and_its_body_becomes_the_kernel(by_node: bool):
    """The ICON shape: ``jb`` launches, so it stays host and ``jk``/``jc`` become the kernels."""
    sdfg = zekinh_sdfg()
    outer = outer_map_label(sdfg)
    entry = next(
        n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and n.map.label == outer
    )
    ppl.Pipeline([OffloadToAccelerator(host_maps=[entry if by_node else outer])]).apply_pass(sdfg, {})

    schedules = map_schedules(sdfg)
    assert schedules[outer] != dace.ScheduleType.GPU_Device, schedules
    inner = [s for label, s in schedules.items() if label != outer]
    assert inner and all(s == dace.ScheduleType.GPU_Device for s in inner), schedules


def test_a_map_entry_object_pins_the_same_map_as_its_label():
    """``host_maps`` takes the node as readily as its name, and the two agree."""
    by_label = zekinh_sdfg()
    outer = outer_map_label(by_label)
    ppl.Pipeline([OffloadToAccelerator(host_maps=[outer])]).apply_pass(by_label, {})

    by_node = zekinh_sdfg()
    entry = next(n for n, p in by_node.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and n.map.label == outer)
    ppl.Pipeline([OffloadToAccelerator(host_maps=[entry])]).apply_pass(by_node, {})

    assert map_schedules(by_label) == map_schedules(by_node)


def test_the_spellings_that_name_no_host_maps_agree() -> None:
    """``None`` (the default) and ``[]`` name no host maps."""
    sdfg = zekinh_sdfg()
    for spec in (None, []):
        assert not host_maps(sdfg, spec), f"{spec!r} must name no host maps"


def test_host_maps_rejects_anything_that_is_not_a_label_or_a_map():
    sdfg = zekinh_sdfg()
    with pytest.raises(TypeError, match="map labels or MapEntry nodes"):
        host_maps(sdfg, [object()])
    for spec in ("nblks", True, False):
        with pytest.raises(TypeError, match="map labels or MapEntry nodes"):
            host_maps(sdfg, spec)


def test_apply_gpu_transformations_forwards_host_maps() -> None:
    """The public entry point reaches the same decision the pass does.

    ``apply_gpu_transformations`` is how callers outside this package offload, so a ``host_maps``
    the pass honours but the method drops is a feature nobody can use. Asserting the two agree keeps
    the parameter plumbed.
    """
    through_pass = zekinh_sdfg()
    outer = outer_map_label(through_pass)
    ppl.Pipeline([OffloadToAccelerator(host_maps=[outer])]).apply_pass(through_pass, {})

    through_method = zekinh_sdfg()
    through_method.apply_gpu_transformations(host_maps=[outer], validate=False, simplify=False)

    assert map_schedules(through_method) == map_schedules(through_pass)
    assert map_schedules(through_method)[outer] != dace.ScheduleType.GPU_Device


def test_apply_gpu_transformations_without_host_maps_offloads_the_outer_map() -> None:
    """The control: the parameter defaults to naming nothing, so the outer map is still the kernel."""
    sdfg = zekinh_sdfg()
    outer = outer_map_label(sdfg)
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    assert map_schedules(sdfg)[outer] == dace.ScheduleType.GPU_Device


def test_a_frontend_callback_is_never_offloaded():
    """Neither kind of callback can run on the device, so nothing around one is offloaded.

    This is what ``host_data=['__pystate']`` and ``exclude_tasklets`` were pinning by hand against
    the transformation this pass replaces: the pass derives it from the callback itself.
    """

    @dace_inhibitor
    def host_only(x):
        return x * 2.0

    @dace.program
    def calls_back(A: dace.float64[8], B: dace.float64[8]):
        for i in range(8):
            B[i] = host_only(A[i])

    sdfg = calls_back.to_sdfg(simplify=False)
    assert any(isinstance(stype, dace.dtypes.callback) for stype in sdfg.symbols.values()), (
        "the fixture must produce a real callback"
    )
    callbacks = [
        node
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.Tasklet) and is_callback_tasklet(node, callback_symbol_names(sdfg))
    ]
    assert callbacks, "the detector must recognise a frontend-generated callback"

    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()

    for label, schedule in map_schedules(sdfg).items():
        assert schedule != dace.ScheduleType.GPU_Device, f"map {label} around a callback was offloaded"


def callback_in_a_map_sdfg() -> dace.SDFG:
    """A map whose body calls back into Python, wired the way the frontend wires one.

    Built by hand because the frontend declines to create a callback whose result is assigned
    inside a ``dace.map`` -- the shape still has to be handled, however it is reached.
    """
    sdfg = dace.SDFG("callback_in_a_map")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    sdfg.add_scalar("__pystate", dace.int32, transient=True)
    sdfg.add_symbol("host_only", dace.dtypes.callback(dace.float64, dace.float64))

    state = sdfg.add_state("body", is_start_block=True)
    entry, exit_ = state.add_map("over_i", {"i": "0:8"})
    task = state.add_tasklet("call_host", {"__inp", "__istate"}, {"__out", "__ostate"}, "__out = host_only(__inp)")
    state.add_memlet_path(state.add_read("A"), entry, task, dst_conn="__inp", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(task, exit_, state.add_write("B"), src_conn="__out", memlet=dace.Memlet("B[i]"))
    state.add_edge(state.add_read("__pystate"), None, task, "__istate", dace.Memlet("__pystate[0]"))
    state.add_edge(task, "__ostate", state.add_write("__pystate"), None, dace.Memlet("__pystate[0]"))
    sdfg.validate()
    return sdfg


def test_a_map_around_a_callback_stays_on_the_host():
    """A kernel cannot issue a callback, so the map holding one is host code, not a launch."""
    sdfg = callback_in_a_map_sdfg()
    entry = next(n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert entry in host_maps(sdfg, None), "a map around a callback is host code without being named"

    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert map_schedules(sdfg)["over_i"] != dace.ScheduleType.GPU_Device


def test_a_sequential_scan_in_a_loop_region_is_not_offloaded():
    """``__1d_scan``: a scan carries its value across iterations, so it has no parallel map in it.

    The transformation this pass replaces wrapped the loop body's tasklet in a size-1 GPU map, which
    is one kernel launch per scan step. Nothing here may become a map at all.
    """
    sdfg = dace.SDFG("scan_1d")
    sdfg.add_array("out", [16], dace.float64)
    sdfg.add_scalar("carry", dace.float64, transient=True)

    init = sdfg.add_state("init", is_start_block=True)
    seed = init.add_tasklet("seed", {}, {"c"}, "c = 0.0")
    init.add_edge(seed, "c", init.add_write("carry"), None, dace.Memlet("carry[0]"))

    loop = LoopRegion("scan", "k < 16", "k", "k = 0", "k = k + 1")
    sdfg.add_node(loop)
    sdfg.add_edge(init, loop, dace.InterstateEdge())
    body = loop.add_state("scan_compute", is_start_block=True)
    step = body.add_tasklet("accumulate", {"c_in"}, {"c_out", "o"}, "c_out = c_in + 1.0\no = c_in + 1.0")
    body.add_edge(body.add_read("carry"), None, step, "c_in", dace.Memlet("carry[0]"))
    body.add_edge(step, "c_out", body.add_write("carry"), None, dace.Memlet("carry[0]"))
    body.add_edge(step, "o", body.add_write("out"), None, dace.Memlet("out[k]"))
    sdfg.validate()

    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()

    maps = [n.map.label for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert not maps, f"a sequential scan must not gain a map, got {maps}"


def pinned_loop_over_a_map(parent: ControlFlowRegion, pin: str = "a test pin") -> nodes.MapEntry:
    """``for i: B[:] = A[:] + i`` with the loop pinned sequential by ``pin``, added to ``parent``; returns the map."""
    loop = LoopRegion("carried", "i < N", "i", "i = 0", "i = i + 1")
    loop.pinned_by = pin
    parent.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    _, entry, _ = body.add_mapped_tasklet(
        "add_i", {"j": "0:N"}, {"a": dace.Memlet("A[j]")}, "b = a + i", {"b": dace.Memlet("B[j]")}, external_edges=True
    )
    return entry


def sdfg_with_two_arrays(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    return sdfg


# Reproducer: a wavefront pin at the top of a branch was taken for a specialization's fallback arm
@pytest.mark.parametrize("pin, fallback", [(WAVEFRONT_PIN, False), (SPECIALIZATION_FALLBACK_PIN, True)])
def test_only_a_specializations_pin_makes_a_branch_a_fallback_arm(pin: str, fallback: bool):
    sdfg = sdfg_with_two_arrays("fallback_arm")
    conditional = ConditionalBlock("branch")
    sdfg.add_node(conditional, is_start_block=True)
    arm = ControlFlowRegion("arm", sdfg=sdfg)
    conditional.add_branch(CodeBlock("N > 4"), arm)
    loop = LoopRegion("seq", "i < N", "i", "i = 0", "i = i + 1")
    loop.pinned_by = pin
    arm.add_node(loop, is_start_block=True)
    assert is_fallback_loop(loop) is fallback
    assert in_sequential_specialization_arm(loop) is fallback


def test_a_loop_pinned_for_a_carried_dependence_keeps_its_map_a_kernel():
    """A pin (``pinned_by``) on a top-level loop is a dependence fact, not a specialization's
    fallback arm; its map is the loop's only device work (tsvc s118, polybench lu)."""
    sdfg = sdfg_with_two_arrays("carried_pin")
    pinned_loop_over_a_map(sdfg)

    pinned = maps_pinned_by_host_loops(sdfg)

    assert list(pinned) == []


def test_the_sequential_fallback_arm_of_a_guard_keeps_its_map_on_the_host():
    sdfg = sdfg_with_two_arrays("fallback_pin")
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard, is_start_block=True)
    arm = ControlFlowRegion("seq_arm", sdfg=sdfg)
    guard.add_branch(CodeBlock("N > 1"), arm)
    entry = pinned_loop_over_a_map(arm, SPECIALIZATION_FALLBACK_PIN)

    pinned = maps_pinned_by_host_loops(sdfg)

    assert list(pinned) == [entry]


# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_an_index_read_the_propagation_cannot_see_moves_at_most_its_subset():
    """ilu0's per-iteration ``col_j = A_indices[m]`` propagates to ``A_indices[0:nnz]`` with volume ``nnz * len``:
    the map can touch no more than the ``nnz`` elements, so that is what it moves."""
    nnz, length, n = dace.symbol("nnz"), dace.symbol("len"), dace.symbol("N")
    assert moved_elements(dace.Memlet(data="A", subset="0:nnz", volume=nnz * length)) == nnz
    # An exact volume, a constant subset, or a factor of the subset's own size stays the volume.
    assert moved_elements(dace.Memlet(data="A", subset="0:N", volume=n)) == n
    assert moved_elements(dace.Memlet(data="A", subset="0:4", volume=4 * length)) == 4 * length
    assert moved_elements(dace.Memlet(data="A", subset="0:N", volume=n * n)) == n * n


# Reproducer (never remove): the named map stayed on the host and its data, behind a view, went to the device (fuzzing)
@pytest.mark.parametrize("inside", [True, False])
def test_a_host_map_without_a_kernel_finds_its_data_behind_a_view_on_the_host(inside):
    sdfg = dace.SDFG(f"host_map_and_view_{int(inside)}")
    for name in "AB":
        sdfg.add_array(name, [256], dace.float64)
    sdfg.add_view("v", [1] if inside else [256], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("on_the_host", {"i": "0:256"})
    view, copy = state.add_access("v"), state.add_tasklet("copy", {"a"}, {"o"}, "o = a")
    if inside:
        state.add_memlet_path(state.add_read("A"), entry, view, dst_conn="views", memlet=dace.Memlet("A[i]"))
        state.add_edge(view, None, copy, "a", dace.Memlet("v[0]"))
    else:
        sdfg.add_view("square", [16, 16], dace.float64)
        square = state.add_access("square")
        state.add_edge(state.add_read("A"), None, square, "views", dace.Memlet("A[0:256]"))
        state.add_edge(square, None, view, "views", dace.Memlet("square[0:16, 0:16]"))
        state.add_memlet_path(view, entry, copy, dst_conn="a", memlet=dace.Memlet("v[i]"))
    state.add_memlet_path(copy, exit_node, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[i]"))
    sdfg.apply_gpu_transformations(simplify=False, host_maps=["on_the_host"])
    assert all(desc.storage != dace.StorageType.GPU_Global for desc in sdfg.arrays.values())


# Reproducer (never remove): the host read the range of a named map through a device pointer (fuzzing)
def test_the_range_of_a_host_map_that_a_kernel_wrote_is_read_from_host_memory():
    sdfg = dace.SDFG("host_map_range")
    for name in "AB":
        sdfg.add_array(name, [256], dace.float64)
    sdfg.add_transient("n", [2], dace.int64)
    start = sdfg.add_state(is_start_block=True)
    start.add_mapped_tasklet("sizes", {"i": "0:2"}, {}, "o = i + 3", {"o": dace.Memlet("n[i]")}, external_edges=True)
    state = sdfg.add_state_after(start)
    entry, exit_node = state.add_map("on_the_host", {"k": "0:end"})
    entry.add_in_connector("end")
    state.add_edge(state.add_read("n"), None, entry, "end", dace.Memlet("n[1]"))
    kernel, kernel_exit = state.add_map("kernel", {"i": "0:256"})
    add = state.add_tasklet("add", {"a"}, {"o"}, "o = a + k")
    state.add_memlet_path(state.add_read("A"), entry, kernel, add, dst_conn="a", memlet=dace.Memlet("A[i]"))
    result = dace.Memlet("B[i]", wcr="lambda x, y: x + y")
    state.add_memlet_path(add, kernel_exit, exit_node, state.add_write("B"), src_conn="o", memlet=result)
    sdfg.apply_gpu_transformations(simplify=False, host_maps=["on_the_host"])
    assert map_schedules(sdfg)["kernel"] == dace.ScheduleType.GPU_Device
    assert [value for edge in sdfg.all_interstate_edges() for value in edge.data.assignments.values()] == ["n_host[1]"]


# Reproducer (never remove): NotImplementedError, "no state can be split around the callback" (fuzzing of offloading)
@pytest.mark.parametrize("kernel_first", [True, False])
def test_a_map_around_a_callback_is_split_from_a_kernel_on_the_same_array(kernel_first):
    sdfg = dace.SDFG("callback_beside_a_kernel")
    for name in "ABC":
        sdfg.add_array(name, [256], dace.float64)
    sdfg.add_symbol("host_only", dace.dtypes.callback(dace.float64, dace.float64))
    state = sdfg.add_state()
    shared = state.add_access("A")
    maps = {
        "call": ("A", "B", "o = host_only(a)"),
        "kernel": ("C", "A", "o = 2 * a") if kernel_first else ("A", "C", "o = 2 * a"),
    }
    for label, (source, target, code) in maps.items():
        state.add_mapped_tasklet(
            label,
            {"i": "0:256"},
            {"a": dace.Memlet(f"{source}[i]")},
            code,
            {"o": dace.Memlet(f"{target}[i]")},
            input_nodes={"A": shared} if source == "A" else None,
            output_nodes={"A": shared} if target == "A" else None,
            external_edges=True,
        )
    sdfg.apply_gpu_transformations(simplify=False)
    assert map_schedules(sdfg)["kernel_map"] == dace.ScheduleType.GPU_Device
    (caller,) = [s for s in sdfg.states() if any(node.label == "call" for node in s.nodes())]
    assert {node.data for node in caller.data_nodes()} == {"A", "B"}
    order = [node.map.label for s in sdfg.bfs_nodes() for node in s.nodes() if isinstance(node, nodes.MapEntry)]
    assert not kernel_first or order == ["kernel_map", "call_map"]


# Reproducer (never remove): a map around ``float(a)`` stayed on the host because a callback is called ``f`` (review of
# #2553, H3)
def test_a_callback_is_recognized_by_its_whole_name():
    sdfg = dace.SDFG("callback_named_f")
    sdfg.add_symbol("f", dace.dtypes.callback(None, dace.float64))
    for name in "AB":
        sdfg.add_array(name, [NB], dace.float64)
    state = sdfg.add_state()
    ends = {"a": dace.Memlet("A[i]")}, "b = float(a)", {"b": dace.Memlet("B[i]")}
    _, entry, _ = state.add_mapped_tasklet("convert", {"i": "0:NB"}, *ends, external_edges=True)
    OffloadToAccelerator().apply_pass(sdfg, {})
    assert entry.map.schedule == dace.dtypes.ScheduleType.GPU_Device


if __name__ == "__main__":
    test_a_callback_is_recognized_by_its_whole_name()
    pytest.main([__file__, "-v"])


@dace.program
def scaled_total(A: dace.float64[NB], B: dace.float64[NB], C: dace.float64[1]):
    for i in dace.map[0:NB]:
        B[i] = A[i] * 2.0
    C[0] = np.sum(B)


class HostLibraryNodes(OffloadToAccelerator):
    """Keeps every library node on the host, as NestForge keeps a kernel placed on the CPU."""

    def assign_schedules(self, sdfg: dace.SDFG, host_level: bool = True) -> None:
        super().assign_schedules(sdfg, host_level)
        for node, _ in sdfg.all_nodes_recursive():
            if isinstance(node, nodes.LibraryNode):
                node.schedule = dace.ScheduleType.CPU_Multicore


def test_a_library_node_kept_on_the_host_beside_a_kernel_runs_in_a_state_of_its_own_on_host_data():
    """Sharing the kernel's state, the state was hybrid: the library node was wrapped into a size-1 kernel, or, once
    not, read the device copies of its arrays from the host."""
    sdfg = scaled_total.to_sdfg(simplify=True)
    ppl.Pipeline([HostLibraryNodes()]).apply_pass(sdfg, {})

    ((reduce, state),) = [
        (node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.LibraryNode)
    ]
    operands = {edge.data.data for edge in state.all_edges(reduce)}

    assert (reduce.schedule, state.entry_node(reduce)) == (dace.ScheduleType.CPU_Multicore, None)
    assert not any(isinstance(node, nodes.MapEntry) for node in state.nodes())
    assert {sdfg.arrays[name].storage for name in operands} == {dace.StorageType.Default}


def block_bounds_read_on_the_host(read_in: str) -> dace.SDFG:
    """ICON's ``i_endidx = end_index(jb)``: a host tasklet reads a bound out of a table the kernels read too, and the
    host map over the blocks binds it to a body that reads it on the host -- on an interstate edge as its kernel's
    extent, or in a branch condition (``jb == i_startblk``)."""
    body = dace.SDFG("block_body")
    body.add_scalar("e", dace.int32)
    body.add_array("idx", [4], dace.int32)
    body.add_array("A", [3, 8], dace.float64)
    body.add_array("B", [3, 8], dace.float64)
    body.add_symbol("jb", dace.int64)
    head = body.add_state("head", is_start_block=True)
    if read_in == "interstate":
        body.add_symbol("iend", dace.int32)
        work = body.add_state_after(head, "work", assignments={"iend": "e"})
        extent = "0:iend"
    else:
        branch = ConditionalBlock("below_the_bound")
        body.add_edge(head, branch, dace.InterstateEdge())
        arm = ControlFlowRegion("arm", sdfg=body)
        branch.add_branch(CodeBlock("jb < e"), arm)
        work = arm.add_state("work", is_start_block=True)
        extent = "0:8"
    work.add_mapped_tasklet(
        "scale",
        {"i": extent},
        {"a": dace.Memlet("A[jb, i]"), "k": dace.Memlet("idx[0]")},
        "b = a * k",
        {"b": dace.Memlet("B[jb, i]")},
        external_edges=True,
    )

    sdfg = dace.SDFG(f"block_bound_read_in_{read_in}")
    sdfg.add_array("idx", [4], dace.int32)
    sdfg.add_array("A", [3, 8], dace.float64)
    sdfg.add_array("B", [3, 8], dace.float64)
    sdfg.add_scalar("e", dace.int32, transient=True)
    state = sdfg.add_state("main")
    idx = state.add_read("idx")
    load = state.add_tasklet("load_end", {"inp": None}, {"out": None}, "out = inp")
    bound = state.add_access("e")
    state.add_edge(idx, None, load, "inp", dace.Memlet("idx[2]"))
    state.add_edge(load, "out", bound, None, dace.Memlet("e[0]"))
    entry, exit_node = state.add_map("blocks", {"jb": "0:3"})
    inputs = {"e": None, "idx": None, "A": None}
    nested = state.add_nested_sdfg(body, inputs, {"B": None}, symbol_mapping={"jb": "jb"})
    state.add_memlet_path(bound, entry, nested, dst_conn="e", memlet=dace.Memlet("e[0]"))
    state.add_memlet_path(idx, entry, nested, dst_conn="idx", memlet=dace.Memlet("idx[0:4]"))
    state.add_memlet_path(state.add_read("A"), entry, nested, dst_conn="A", memlet=dace.Memlet("A[0:3, 0:8]"))
    state.add_memlet_path(nested, exit_node, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:3, 0:8]"))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("read_in", ["interstate", "condition"])
def test_a_bound_a_host_maps_body_reads_on_the_host_reaches_it_in_host_memory(read_in):
    """The body under a host map is a host level, as a taskloop's is, and a condition reads on the host as an
    interstate edge does. ``e`` reached the body as device memory once the hybrid resolution moved the table read
    into a size-1 kernel."""
    sdfg = block_bounds_read_on_the_host(read_in)
    OffloadToAccelerator(host_maps=["blocks"]).apply_pass(sdfg, {})
    sdfg.validate()

    ((nested, state),) = [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG)]
    (binding,) = [edge for edge in state.in_edges(nested) if edge.dst_conn == "e"]
    assert sdfg.arrays[binding.data.data].storage == dace.StorageType.Default, binding.data.data
    assert map_schedules(sdfg)["blocks"] == dace.ScheduleType.Sequential
    assert map_schedules(sdfg)["scale_map"] == dace.ScheduleType.GPU_Device


@pytest.mark.gpu
@pytest.mark.parametrize("read_in", ["interstate", "condition"])
def test_a_bound_a_host_maps_body_reads_on_the_host_computes_what_the_host_computes(read_in):
    idx = np.array([2, 0, 2, 0], dtype=np.int32)
    A = np.random.default_rng(0).random((3, 8))
    expected, got = np.zeros((3, 8)), np.zeros((3, 8))
    block_bounds_read_on_the_host(read_in)(idx=idx, A=A, B=expected)
    sdfg = block_bounds_read_on_the_host(read_in)
    OffloadToAccelerator(host_maps=["blocks"]).apply_pass(sdfg, {})
    sdfg(idx=idx, A=A, B=got)
    assert np.array_equal(got, expected)
    assert np.count_nonzero(expected) == (3 * 2 if read_in == "interstate" else 2 * 8)


def row_loop_under_pin(store: str = "tasklet") -> tuple[dace.SDFG, nodes.MapEntry]:
    """amg_setup's shape: a carried-pinned level loop around a row loop whose host code writes ``A[i]`` beside a map
    copying the ``K = lengths[i]`` first elements of ``A`` to ``B``; returns the SDFG and the map. ``store`` is how the
    host code writes: a ``tasklet``, or a ``copy`` of a scalar."""
    sdfg = sdfg_with_two_arrays("row_loop_under_pin")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("lengths", ["N"], dace.int64)
    levels = LoopRegion("levels", "t < 4", "t", "t = 0", "t = t + 1")
    levels.pinned_by = "a test pin"
    sdfg.add_node(levels, is_start_block=True)
    rows = LoopRegion("rows", "i < N", "i", "i = 0", "i = i + 1")
    levels.add_node(rows, is_start_block=True)
    head = rows.add_state("head", is_start_block=True)
    body = rows.add_state("body")
    rows.add_edge(head, body, dace.InterstateEdge(assignments={"K": "lengths[i]"}))
    if store == "copy":
        sdfg.add_scalar("aggregate", dace.float64)
        body.add_nedge(body.add_read("aggregate"), body.add_write("A"), dace.Memlet("A[i]"))
    else:
        host = body.add_tasklet("host", {}, {"a"}, "a = i")
        body.add_edge(host, "a", body.add_write("A"), None, dace.Memlet("A[i]"))
    _, entry, _ = body.add_mapped_tasklet(
        "copy_out", {"j": "0:K"}, {"a": dace.Memlet("A[j]")}, "b = a", {"b": dace.Memlet("B[j]")}, external_edges=True
    )
    return sdfg, entry


# Reproducer: amg_setup's ``agg[i] = na`` is a copy since ``na`` is a scalar, so its row loop launched three kernels and
# copied ``agg`` per row (22.5 s on an RTX 3090 against 3.2 s with 1.1.10)
@pytest.mark.parametrize("store", ["tasklet", "copy"])
def test_a_map_in_a_row_loop_under_a_carried_pin_stays_on_the_host(store):
    """Offloading the map of :func:`row_loop_under_pin` copies ``A`` once per row for a row's work, so it stays on the
    host; the outer pin is a dependence fact, not a fallback arm, and does not exempt it."""
    sdfg, entry = row_loop_under_pin(store)

    assert list(maps_pinned_by_host_loops(sdfg)) == [entry]


def test_regression_sparse_cholesky_a_map_around_a_data_dependent_map_in_a_row_loop_stays_a_kernel():
    """sparse_cholesky: the column loop's update map over ``K = lengths[i]`` children, each scattering over a range
    read from data, was pinned to the host with its inner map and copied the arrays back per child (13 s on GH200
    against 0.75 s as a kernel). A map around maps is device work, so the sequential loop launches it."""
    sdfg, copy_out = row_loop_under_pin()
    body = next(state for state in sdfg.states() if state.label == "body")
    outer, outer_exit = body.add_map("children", {"k": "0:K"})
    inner, inner_exit = body.add_map("scatter", {"q": "0:K"})
    update = body.add_tasklet("update", {"a"}, {"b"}, "b = a")
    body.add_memlet_path(body.add_read("A"), outer, inner, update, dst_conn="a", memlet=dace.Memlet("A[q]"))
    body.add_memlet_path(
        update,
        inner_exit,
        outer_exit,
        body.add_write("B"),
        src_conn="b",
        memlet=dace.Memlet("B[q]", wcr="lambda x, y: x + y"),
    )
    body.remove_nodes_from(list(body.scope_subgraph(copy_out).nodes()))
    body.remove_nodes_from([n for n in body.data_nodes() if body.degree(n) == 0])

    assert list(maps_pinned_by_host_loops(sdfg)) == []
    OffloadToAccelerator().apply_pass(sdfg, {})
    assert map_schedules(sdfg)["children"] == dace.ScheduleType.GPU_Device


def test_a_row_map_kept_on_the_host_runs_on_one_thread():
    """The row map stays ``Sequential`` on the host, as the CPU rule decides its range read from data inside a
    sequential loop. As ``CPU_Multicore`` it forked a team per row for the few elements of the row (amg_setup's
    ``ntouch`` maps: GPU 3.8 s against 0.65 s on the CPU, nearly all of it in libgomp)."""
    sdfg, _ = row_loop_under_pin()

    OffloadToAccelerator().apply_pass(sdfg, {})

    assert map_schedules(sdfg)["copy_out_map"] == dace.ScheduleType.Sequential


def test_a_map_kept_on_the_host_over_a_program_size_is_shared_out():
    """A map the offload keeps on the host over a program size (a guard's sequential fallback arm over ``N``) still
    runs on the host's team."""
    sdfg = sdfg_with_two_arrays("fallback_shared_out")
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard, is_start_block=True)
    arm = ControlFlowRegion("seq_arm", sdfg=sdfg)
    guard.add_branch(CodeBlock("N > 1"), arm)
    pinned_loop_over_a_map(arm, SPECIALIZATION_FALLBACK_PIN)

    OffloadToAccelerator().apply_pass(sdfg, {})

    assert map_schedules(sdfg)["add_i_map"] == dace.ScheduleType.CPU_Multicore


@pytest.mark.gpu
def test_a_row_map_kept_on_the_host_computes_what_the_host_computes():
    lengths = np.array([3, 0, 5, 2, 7, 1, 4, 6], dtype=np.int64)
    expected, got = np.zeros(8), np.zeros(8)
    A, A_dev = np.zeros(8), np.zeros(8)
    sdfg, _ = row_loop_under_pin()
    sdfg(A=A, B=expected, lengths=lengths, N=8)
    sdfg, _ = row_loop_under_pin()
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg(A=A_dev, B=got, lengths=lengths, N=8)
    assert np.array_equal(got, expected) and np.array_equal(A_dev, A)
    assert np.array_equal(expected[:7], np.arange(7.0)) and expected[7] == 0.0


def test_a_map_in_a_row_loop_over_a_program_size_stays_a_kernel():
    """The same loop with ``K`` a program size: no rule ranks it against ``N``, and it is taken as big."""
    sdfg = sdfg_with_two_arrays("row_loop_program_size")
    sdfg.add_symbol("K", dace.int64)
    rows = LoopRegion("rows", "i < N", "i", "i = 0", "i = i + 1")
    sdfg.add_node(rows, is_start_block=True)
    body = rows.add_state("body", is_start_block=True)
    host = body.add_tasklet("host", {}, {"a"}, "a = i")
    body.add_edge(host, "a", body.add_write("A"), None, dace.Memlet("A[i]"))
    body.add_mapped_tasklet(
        "copy_out", {"j": "0:K"}, {"a": dace.Memlet("A[j]")}, "b = a", {"b": dace.Memlet("B[j]")}, external_edges=True
    )

    assert list(maps_pinned_by_host_loops(sdfg)) == []


def test_a_nested_index_read_on_an_interstate_edge_moves_one_element_per_iteration():
    """``c = idx[j]`` on an interstate edge of a map's nested body widens the memlet into the nest to all of ``idx``;
    the map still reads one element of it per iteration."""
    sdfg = dace.SDFG("nest_index_read")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("idx", ["N"], dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("B", ["N"], dace.float64)
    inner = dace.SDFG("inner")
    inner.add_symbol("N", dace.int64)
    inner.add_symbol("j", dace.int64)
    for name in ("idx", "A", "B"):
        inner.add_array(name, ["N"], sdfg.arrays[name].dtype)
    first = inner.add_state("first", is_start_block=True)
    second = inner.add_state("second")
    inner.add_edge(first, second, dace.InterstateEdge(assignments={"c": "idx[j]"}))
    copy = second.add_tasklet("copy", {"a"}, {"b"}, "b = a")
    second.add_edge(second.add_read("A"), None, copy, "a", dace.Memlet("A[c]"))
    second.add_edge(copy, "b", second.add_write("B"), None, dace.Memlet("B[j]"))
    state = sdfg.add_state("main")
    entry, exit_ = state.add_map("over_k", {"j": "0:K"})
    nest = state.add_nested_sdfg(inner, ["idx", "A"], ["B"], {"N": "N", "j": "j"})
    for name in ("idx", "A"):
        state.add_memlet_path(state.add_read(name), entry, nest, dst_conn=name, memlet=dace.Memlet(f"{name}[0:N]"))
    state.add_memlet_path(nest, exit_, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:K]"))

    names, traffic = map_containers_and_traffic(state, entry)

    assert set(names) == {"idx", "A", "B"}
    assert dace.symbolic.simplify(traffic - 3 * dace.symbol("K")) == 0


def test_a_map_sharing_only_what_both_sides_read_stays_a_kernel():
    """nussinov's wavefront: the loop's host code reads ``A`` and the map reads it too, so no copy runs per
    iteration and the map keeps its kernel even under a carried pin."""
    sdfg = sdfg_with_two_arrays("read_only_share")
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    levels = LoopRegion("diagonals", "t < N", "t", "t = 0", "t = t + 1")
    levels.pinned_by = "a test pin"
    sdfg.add_node(levels, is_start_block=True)
    body = levels.add_state("body", is_start_block=True)
    host = body.add_tasklet("host", {"a"}, {"o"}, "o = a")
    body.add_edge(body.add_read("A"), None, host, "a", dace.Memlet("A[t]"))
    body.add_edge(host, "o", body.add_write("s"), None, dace.Memlet("s[0]"))
    body.add_mapped_tasklet(
        "sweep", {"j": "0:K"}, {"a": dace.Memlet("A[j]")}, "b = a", {"b": dace.Memlet("B[j]")}, external_edges=True
    )

    assert list(maps_pinned_by_host_loops(sdfg)) == []


def test_a_table_only_a_host_maps_body_reads_on_the_host_stays_in_host_memory():
    """ICON's ``i_endidx = end_index(rl_end)``: the body reads one element of ``end`` on an interstate edge, its kernel
    reads ``A``. The host map put every container it passes on the host side beside the kernel's device side, so the
    state was hybrid and ``end`` moved to the device, bound element-wise through the host map (velocity tendencies)."""
    body = dace.SDFG("block_body")
    body.add_array("end", [4], dace.int32)
    body.add_array("A", [3, 8], dace.float64)
    body.add_array("B", [3, 8], dace.float64)
    body.add_symbol("jb", dace.int64)
    body.add_symbol("iend", dace.int32)
    head = body.add_state("head", is_start_block=True)
    work = body.add_state_after(head, "work", assignments={"iend": "end[2]"})
    work.add_mapped_tasklet(
        "scale",
        {"i": "0:iend"},
        {"a": dace.Memlet("A[jb, i]")},
        "b = 2 * a",
        {"b": dace.Memlet("B[jb, i]")},
        external_edges=True,
    )
    sdfg = dace.SDFG("table_read_on_the_host_in_a_block_body")
    for name, desc in body.arrays.items():
        sdfg.add_datadesc(name, desc.clone())
    state = sdfg.add_state("main")
    entry, exit_node = state.add_map("blocks", {"jb": "0:3"})
    nested = state.add_nested_sdfg(body, {"end": None, "A": None}, {"B": None}, symbol_mapping={"jb": "jb"})
    state.add_memlet_path(state.add_read("end"), entry, nested, dst_conn="end", memlet=dace.Memlet("end[2]"))
    state.add_memlet_path(state.add_read("A"), entry, nested, dst_conn="A", memlet=dace.Memlet("A[0:3, 0:8]"))
    state.add_memlet_path(nested, exit_node, state.add_write("B"), src_conn="B", memlet=dace.Memlet("B[0:3, 0:8]"))
    sdfg.validate()

    OffloadToAccelerator(host_maps=["blocks"]).apply_pass(sdfg, {})
    sdfg.validate()

    bindings = {edge.dst_conn: edge.data.data for edge in state.in_edges(nested)}
    assert bindings == {"end": "end", "A": "A_gpu"}
    assert "end_gpu" not in sdfg.arrays
    assert body.arrays["end"].storage == dace.StorageType.Default
    assert not any(isinstance(n, nodes.AccessNode) for n in head.nodes()), "no per-block copy of end"
    assert map_schedules(sdfg) == {"blocks": dace.ScheduleType.Sequential, "scale_map": dace.ScheduleType.GPU_Device}


def blocks_with_partial_ends() -> dace.SDFG:
    """ICON's block loop: the first and last block cover part of ``nproma``, so the lane map's extent names the block
    index (velocity tendencies' ``rot_vertex`` after canonicalization)."""
    sdfg = dace.SDFG("blocks_with_partial_ends")
    sdfg.add_array("A", [NB, NPROMA], dace.float64)
    state = sdfg.add_state()
    blocks, blocks_exit = state.add_map("blocks", {"jb": "0:NB"})
    lanes, lanes_exit = state.add_map("lanes", {"jc": "(1 if jb == 0 else 0):(NPROMA - 1 if jb == NB - 1 else NPROMA)"})
    tasklet = state.add_tasklet("fill", {}, {"a"}, "a = 100 * jb + jc")
    state.add_nedge(blocks, lanes, dace.Memlet())
    state.add_nedge(lanes, tasklet, dace.Memlet())
    state.add_memlet_path(
        tasklet, lanes_exit, blocks_exit, state.add_write("A"), src_conn="a", memlet=dace.Memlet("A[jb, jc]")
    )
    return sdfg


def test_a_named_host_map_whose_lane_extents_name_the_block_launches_them():
    """Named, the block map is the host loop and its lanes the kernel; it was made the kernel, its lanes a loop."""
    sdfg = blocks_with_partial_ends()
    OffloadToAccelerator(host_maps=["blocks"]).apply_pass(sdfg, {})
    sdfg.validate()
    assert map_schedules(sdfg) == {"blocks": dace.ScheduleType.Sequential, "lanes": dace.ScheduleType.GPU_Device}


@pytest.mark.gpu
def test_a_named_host_map_whose_lane_extents_name_the_block_computes_what_the_host_computes():
    expected, got = np.zeros((3, 8)), np.zeros((3, 8))
    blocks_with_partial_ends()(A=expected, NB=3, NPROMA=8)
    sdfg = blocks_with_partial_ends()
    OffloadToAccelerator(host_maps=["blocks"]).apply_pass(sdfg, {})
    sdfg(A=got, NB=3, NPROMA=8)
    assert np.array_equal(got, expected)
    assert (expected[0, 0], expected[0, 1], expected[1, 7], expected[2, 7]) == (0.0, 1.0, 107.0, 0.0)


def sequential_blocks(lanes: str) -> dace.SDFG:
    """A ``Sequential`` map over the blocks, as ``small_maps`` leaves it, around a map over ``lanes``."""
    sdfg = dace.SDFG(f"sequential_blocks_{len(lanes)}")
    sdfg.add_array("A", [NB, NPROMA], dace.float64)
    state = sdfg.add_state()
    blocks, blocks_exit = state.add_map("blocks", {"jb": "0:NB"}, schedule=dace.ScheduleType.Sequential)
    inner, inner_exit = state.add_map("lanes", {"jc": lanes})
    tasklet = state.add_tasklet("fill", {}, {"a"}, "a = 100 * jb + jc")
    state.add_nedge(blocks, inner, dace.Memlet())
    state.add_nedge(inner, tasklet, dace.Memlet())
    state.add_memlet_path(
        tasklet, inner_exit, blocks_exit, state.add_write("A"), src_conn="a", memlet=dace.Memlet("A[jb, jc]")
    )
    return sdfg


def test_a_sequential_block_map_that_launches_a_kernel_stays_the_host_loop():
    sdfg = sequential_blocks("0:NPROMA")
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    assert map_schedules(sdfg) == {"blocks": dace.ScheduleType.Sequential, "lanes": dace.ScheduleType.GPU_Device}


def test_a_sequential_block_map_around_small_maps_only_is_the_kernel():
    """Reproducer (owner's placement rule, 12-03): kept on the host it launched a three-thread kernel per block; it
    launches nothing worth a kernel, so the whole nest is one."""
    sdfg = sequential_blocks("0:3")
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    assert map_schedules(sdfg)["blocks"] == dace.ScheduleType.GPU_Device


def host_map_with_a_buffer_between_kernels() -> dace.SDFG:
    """ICON velocity tendencies after canonicalization: a map over the three edges of a cell, kept on the host, fills a
    gather buffer in one map and reads it in the next one."""
    sdfg = dace.SDFG("host_map_buffer_between_kernels")
    sdfg.add_array("A", [3, NPROMA], dace.float64)
    sdfg.add_array("B", [3, NPROMA], dace.float64)
    sdfg.add_transient("gathered", [NPROMA], dace.float64)
    state = sdfg.add_state()
    edges, edges_exit = state.add_map("edges", {"n": "0:3"}, schedule=dace.ScheduleType.Sequential)
    gather, gather_exit = state.add_map("gather", {"i": "0:NPROMA"})
    scale, scale_exit = state.add_map("scale", {"i": "0:NPROMA"})
    first = state.add_tasklet("first", {"a"}, {"g"}, "g = a + n")
    second = state.add_tasklet("second", {"g"}, {"b"}, "b = 2 * g")
    buffer = state.add_access("gathered")
    state.add_memlet_path(
        state.add_read("A"), edges, gather, first, dst_conn="a", memlet=dace.Memlet("A[n, NPROMA - 1 - i]")
    )
    state.add_memlet_path(first, gather_exit, buffer, src_conn="g", memlet=dace.Memlet("gathered[i]"))
    state.add_memlet_path(buffer, scale, second, dst_conn="g", memlet=dace.Memlet("gathered[i]"))
    state.add_memlet_path(
        second, scale_exit, edges_exit, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[n, i]")
    )
    sdfg.validate()
    return sdfg


def test_a_buffer_between_two_kernels_of_a_host_map_stays_on_the_device():
    """Reproducer (12-24): the offload took the buffer's access node in the host map for a host access and raised
    "GPU->CPU inside a map" on ICON velocity tendencies."""
    sdfg = host_map_with_a_buffer_between_kernels()
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    schedules = map_schedules(sdfg)
    assert schedules.pop("edges") == dace.ScheduleType.Sequential
    assert set(schedules.values()) == {dace.ScheduleType.GPU_Device}
    buffers = [desc for unused, name, desc in sdfg.arrays_recursive() if name.startswith("gathered")]
    assert [desc.storage for desc in buffers] == [dace.StorageType.GPU_Global], "no copy of the buffer on the host"


@pytest.mark.gpu
def test_a_buffer_between_two_kernels_of_a_host_map_holds_what_the_first_one_wrote():
    values = np.random.default_rng(20261224).random((3, 1000))
    got = np.zeros((3, 1000))
    sdfg = host_map_with_a_buffer_between_kernels()
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg(A=values, B=got, NPROMA=1000)
    np.testing.assert_array_equal(got, 2 * (values[:, ::-1] + np.arange(3)[:, None]))


def host_map_with_work_between_kernels() -> dace.SDFG:
    """``for n: s = sum(A[n] ** 2) / NPROMA; B[n] = A[n] - s``, the map over ``n`` kept on the host, like the mean per
    sample and channel in HB convt3d_bn_sub."""
    sdfg = dace.SDFG("host_map_work_between_kernels")
    sdfg.add_array("A", [3, NPROMA], dace.float64)
    sdfg.add_array("B", [3, NPROMA], dace.float64)
    sdfg.add_transient("squares", [NPROMA], dace.float64)
    sdfg.add_scalar("total", dace.float64, transient=True)
    sdfg.add_scalar("mean", dace.float64, transient=True)
    state = sdfg.add_state()
    rows, rows_exit = state.add_map("rows", {"n": "0:3"}, schedule=dace.ScheduleType.Sequential)
    square, square_exit = state.add_map("square", {"i": "0:NPROMA"})
    multiply = state.add_tasklet("multiply", {"a"}, {"o"}, "o = a * a")
    reduction = state.add_reduce("lambda x, y: x + y", None, 0)
    divide = state.add_tasklet("divide", {"t"}, {"m"}, "m = t / NPROMA")
    center, center_exit = state.add_map("center", {"i": "0:NPROMA"})
    subtract = state.add_tasklet("subtract", {"a", "m"}, {"b"}, "b = a - m")
    values, total, mean = state.add_read("A"), state.add_access("total"), state.add_access("mean")
    squares = state.add_access("squares")
    state.add_memlet_path(values, rows, square, multiply, dst_conn="a", memlet=dace.Memlet("A[n, i]"))
    state.add_memlet_path(multiply, square_exit, squares, src_conn="o", memlet=dace.Memlet("squares[i]"))
    state.add_edge(squares, None, reduction, "_in", dace.Memlet("squares[0:NPROMA]"))
    state.add_edge(reduction, "_out", total, None, dace.Memlet("total[0]"))
    state.add_edge(total, None, divide, "t", dace.Memlet("total[0]"))
    state.add_edge(divide, "m", mean, None, dace.Memlet("mean[0]"))
    state.add_memlet_path(mean, center, subtract, dst_conn="m", memlet=dace.Memlet("mean[0]"))
    state.add_memlet_path(values, rows, center, subtract, dst_conn="a", memlet=dace.Memlet("A[n, i]"))
    state.add_memlet_path(
        subtract, center_exit, rows_exit, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[n, i]")
    )
    sdfg.validate()
    return sdfg


def test_work_between_the_kernels_of_a_host_map_runs_on_the_device():
    """Reproducer (12-25): the division reads what a kernel reduced, and the offload raised "GPU->CPU inside a map" on
    it (HB convt3d_bn_sub, resnet18, shufflenet). It runs where its data is, as in a taskloop."""
    sdfg = host_map_with_work_between_kernels()
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    assert map_schedules(sdfg)["rows"] == dace.ScheduleType.Sequential
    ((divide, state),) = [
        (node, parent)
        for node, parent in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.Tasklet) and node.label == "divide"
    ]
    assert required_kernel(state, divide).map.schedule == dace.ScheduleType.GPU_Device


def required_kernel(state: dace.SDFGState, node: nodes.Node) -> nodes.MapEntry:
    """The outermost map around ``node`` below the host map."""
    scope = state.entry_node(node)
    assert scope is not None and scope.map.label != "rows", "host code between the kernels"
    return scope


@pytest.mark.gpu
def test_work_between_the_kernels_of_a_host_map_computes_the_same_on_the_device():
    values, got = np.random.default_rng(20261225).random((3, 1000)), np.zeros((3, 1000))
    sdfg = host_map_with_work_between_kernels()
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg(A=values, B=got, NPROMA=1000)
    # The difference of two values near one may be near zero: its error is that of the values
    np.testing.assert_allclose(got, values - (values**2).mean(axis=1, keepdims=True), rtol=1e-12, atol=1e-15)


def test_a_map_around_a_library_call_in_the_fallback_arm_is_host_code():
    """Reproducer (12-25): the call made the pinned map a launcher too, which put the arm's arrays on the device while
    its other maps read them on the host (qe_vexx_k's FFT per band)."""
    sdfg = dace.SDFG("fallback_arm_around_a_call")
    sdfg.add_symbol("N", dace.int64)
    for name, shape in (("A", ["N", "N"]), ("C", ["N", "N", "N"]), ("D", ["N", "N"])):
        sdfg.add_array(name, shape, dace.float64)
    sdfg.add_transient("copied", ["N", "N"], dace.float64)
    guard = ConditionalBlock("guard")
    sdfg.add_node(guard, is_start_block=True)
    arm = ControlFlowRegion("seq_arm", sdfg=sdfg)
    guard.add_branch(CodeBlock("N > 1"), arm)
    pinned_loop = LoopRegion("carried", "i < N", "i", "i = 0", "i = i + 1")
    pinned_loop.pinned_by = SPECIALIZATION_FALLBACK_PIN
    arm.add_node(pinned_loop, is_start_block=True)
    body = pinned_loop.add_state("body", is_start_block=True)
    values = body.add_read("A")
    products, products_exit = body.add_map("products", {"k": "0:N"})
    product = Gemm("product")
    body.add_node(product)
    # Copied in: no code in the map says where ``A`` lives, and a launcher takes such data for the device's
    copied = body.add_access("copied")
    body.add_memlet_path(values, products, copied, memlet=dace.Memlet("A[0:N, 0:N]"))
    for connector in ("_a", "_b"):
        body.add_edge(copied, None, product, connector, dace.Memlet("copied[0:N, 0:N]"))
    body.add_memlet_path(
        product, products_exit, body.add_write("C"), src_conn="_c", memlet=dace.Memlet("C[k, 0:N, 0:N]")
    )
    body.add_mapped_tasklet(
        "shift",
        {"j": "0:N", "l": "0:N"},
        {"a": dace.Memlet("A[j, l]")},
        "d = a + i",
        {"d": dace.Memlet("D[j, l]")},
        input_nodes={"A": values},
        external_edges=True,
    )
    sdfg.validate()

    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()

    assert not any(schedule in dace.dtypes.GPU_SCHEDULES for schedule in map_schedules(sdfg).values())
    read = {edge.data.data for edge in body.in_edges(products)}
    assert all(sdfg.arrays[name].storage != dace.StorageType.GPU_Global for name in read)
