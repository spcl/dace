# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Maps the offloading runs as loops on the host, and the things it must never offload.

Structural tests asserting which maps become loops and which kernels, so no GPU is needed.
"""

import sys

import numpy as np
import pytest

import dace
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading import OffloadToAccelerator
from dace.transformation.passes.offloading.launching_maps_to_loops import LaunchingMapsToLoops
from dace.transformation.passes.offloading.offloading_helpers import callback_symbol_names, is_callback_tasklet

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
    """ICON ``velocity_zekinh_block``: the parent map over blocks only launches the ``jk``/``jc`` work under it, and
    its body's extents do not mention ``jb``.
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


def loop_variables(sdfg: dace.SDFG) -> list[str]:
    return [
        region.loop_variable
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion)
    ]


def outer_map_label(sdfg: dace.SDFG) -> str:
    """The label of the map over ``jb`` -- the one whose body is the kernel."""
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and parent.entry_node(node) is None and "jb" in node.map.params:
            return node.map.label
    raise AssertionError("no top-level jb map in the gather kernel")


def zekinh_sdfg() -> dace.SDFG:
    return icon_zekinh_gather.to_sdfg(simplify=False)


def test_without_host_maps_the_outer_map_is_the_kernel():
    """The control: with nothing named, the outer map is offloaded and its body is sequential."""
    sdfg = zekinh_sdfg()
    outer = outer_map_label(sdfg)
    assert LaunchingMapsToLoops().apply_pass(sdfg, {}) is None
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})

    schedules = map_schedules(sdfg)
    assert schedules[outer] == dace.ScheduleType.GPU_Device
    inner = [s for label, s in schedules.items() if label != outer]
    assert inner, "the gather kernel has maps under jb"
    assert all(s == dace.ScheduleType.Sequential for s in inner), schedules


def test_a_named_map_becomes_a_loop_and_its_body_becomes_the_kernel():
    """The ICON shape: ``jb`` launches, so it is a loop on the host and ``jk``/``jc`` become the kernels."""
    sdfg = zekinh_sdfg()
    outer = outer_map_label(sdfg)
    ppl.Pipeline([LaunchingMapsToLoops([outer]), OffloadToAccelerator()]).apply_pass(sdfg, {})

    assert loop_variables(sdfg) == ["jb"]
    schedules = map_schedules(sdfg)
    assert outer not in schedules
    assert schedules and all(s == dace.ScheduleType.GPU_Device for s in schedules.values()), schedules


def test_host_maps_rejects_anything_that_is_not_a_list_of_labels():
    entry = next(n for n, _ in zekinh_sdfg().all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    for spec in ([entry], "nblks"):
        with pytest.raises(TypeError, match="list of map labels"):
            LaunchingMapsToLoops(spec)


def test_a_frontend_callback_is_never_offloaded():
    """Neither kind of callback can run on the device, so nothing around one is offloaded."""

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
    """A map whose body calls back into Python, wired the way the frontend wires one; built by hand because the
    frontend declines a callback whose result is assigned inside a ``dace.map``.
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
    before, after = state.add_read("__pystate"), state.add_write("__pystate")
    state.add_nedge(entry, before, dace.Memlet())
    state.add_edge(before, None, task, "__istate", dace.Memlet("__pystate[0]"))
    state.add_edge(task, "__ostate", after, None, dace.Memlet("__pystate[0]"))
    state.add_nedge(after, exit_, dace.Memlet())
    sdfg.validate()
    return sdfg


def test_a_map_around_a_callback_becomes_a_loop():
    """A kernel cannot issue a callback, so the map holding one is a loop without being named."""
    sdfg = callback_in_a_map_sdfg()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert not map_schedules(sdfg) and loop_variables(sdfg) == ["i"]


def callback_beside_kernels_sdfg() -> dace.SDFG:
    """``B = 2 * A; B[1] = host_only(B[0]); A = B`` in one state, a kernel on each side of the callback."""
    sdfg = dace.SDFG("callback_beside_kernels")
    for name in "AB":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_symbol("host_only", dace.dtypes.callback(dace.float64, dace.float64))
    state = sdfg.add_state()
    task = state.add_tasklet("call_host", ["__inp"], ["__out"], "__out = host_only(__inp)")
    for name, source, target in (("before", "A", "B"), ("after", "B", "A")):
        access = state.add_access("B")
        state.add_mapped_tasklet(
            name,
            {"i": "0:8"},
            {"a": dace.Memlet(f"{source}[i]")},
            "o = 2 * a",
            {"o": dace.Memlet(f"{target}[i]")},
            input_nodes={"B": access},
            output_nodes={"B": access},
            external_edges=True,
        )
        if name == "before":
            state.add_edge(access, None, task, "__inp", dace.Memlet("B[0]"))
        else:
            state.add_edge(task, "__out", access, None, dace.Memlet("B[1]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the placement never settled on a callback and a kernel with a common array (#2553)
def test_a_callback_beside_kernels_reads_and_writes_host_memory():
    sdfg = callback_beside_kernels_sdfg()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    ((task, state),) = [(n, s) for n, s in sdfg.all_nodes_recursive() if n.label == "call_host"]
    assert state.entry_node(task) is None
    assert all(sdfg.arrays[e.data.data].storage == dace.StorageType.Default for e in state.all_edges(task))
    assert list(map_schedules(sdfg).values()) == [dace.ScheduleType.GPU_Device] * 2


def test_a_sequential_scan_in_a_loop_region_is_not_offloaded():
    """``__1d_scan`` carries its value across iterations, so nothing in it becomes a map or a kernel."""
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


def zekinh_inputs(nb: int = 3, nlev: int = 4, nproma: int = 5) -> dict:
    rng = np.random.default_rng(0)
    return {
        "e_bln": rng.random((nb, 3, nproma)),
        "edge_idx": rng.integers(0, nproma, (nb, nproma, 3)).astype(np.int32),
        "edge_blk": rng.integers(0, nb, (nb, nproma, 3)).astype(np.int32),
        "z_kin_hor_e": rng.random((nb, nlev, nproma)),
        "z_ekinh": np.zeros((nb, nlev, nproma)),
    }


def test_a_named_host_map_hands_its_kernels_device_memory():
    """The arrays that enter and leave the kernels under ``jb`` are the device twins."""
    sdfg = zekinh_sdfg()
    sdfg.apply_gpu_transformations(host_maps=[outer_map_label(sdfg)], simplify=False)
    kernels = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]
    bound = [
        state.sdfg.arrays[edge.data.data].storage
        for entry, state in kernels
        for edge in (*state.in_edges(entry), *state.out_edges(state.exit_node(entry)))
    ]
    assert bound and all(storage == dace.StorageType.GPU_Global for storage in bound)


@pytest.mark.gpu
def test_a_named_host_map_computes_what_numpy_computes():
    sdfg = zekinh_sdfg()
    sdfg.apply_gpu_transformations(host_maps=[outer_map_label(sdfg)])
    args = zekinh_inputs()
    nb, nlev, nproma = args["z_ekinh"].shape
    sdfg(**args, NB=nb, NLEV=nlev, NPROMA=nproma)
    blk, idx = args["edge_blk"], args["edge_idx"]
    levels = np.arange(nlev)[None, :, None]
    want = sum(
        args["e_bln"][:, None, k, :] * args["z_kin_hor_e"][blk[:, :, k][:, None, :], levels, idx[:, :, k][:, None, :]]
        for k in range(3)
    )
    np.testing.assert_allclose(args["z_ekinh"], want)


if __name__ == "__main__":
    test_without_host_maps_the_outer_map_is_the_kernel()
    test_a_named_map_becomes_a_loop_and_its_body_becomes_the_kernel()
    test_host_maps_rejects_anything_that_is_not_a_list_of_labels()
    test_a_frontend_callback_is_never_offloaded()
    test_a_map_around_a_callback_becomes_a_loop()
    test_a_callback_beside_kernels_reads_and_writes_host_memory()
    test_a_sequential_scan_in_a_loop_region_is_not_offloaded()
    test_a_named_host_map_hands_its_kernels_device_memory()
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        test_a_named_host_map_computes_what_numpy_computes()
