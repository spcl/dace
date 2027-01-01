# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Which maps become loops on the host, which become kernels, and what always stays on the host."""

import sys

import numpy as np
import pytest
from shared_graphs import add_kernel, copies, map_guids, offloaded

import dace
from dace.sdfg import nodes
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading import OffloadToGPU, PrepareForOffloading
from dace.transformation.passes.offloading.offloading_helpers import callback_symbol_names, is_callback_tasklet

NB = dace.symbol("NB")
NLEV = dace.symbol("NLEV")
NPROMA = dace.symbol("NPROMA")


def dace_inhibitor(f):
    """The frontend does not parse a function with this decorator, so a call to it becomes a callback."""
    return f


@dace.program
def icon_zekinh_gather(
    e_bln: dace.float64[NB, 3, NPROMA],
    edge_idx: dace.int32[NB, NPROMA, 3],
    edge_blk: dace.int32[NB, NPROMA, 3],
    z_kin_hor_e: dace.float64[NB, NLEV, NPROMA],
    z_ekinh: dace.float64[NB, NLEV, NPROMA],
):
    """The ICON kernel ``velocity_zekinh_block``. The map over ``jb`` only launches the map over ``jk`` and ``jc``."""
    for jb in dace.map[0:NB]:
        for jk, jc in dace.map[0:NLEV, 0:NPROMA]:
            z_ekinh[jb, jk, jc] = (
                e_bln[jb, 0, jc] * z_kin_hor_e[edge_blk[jb, jc, 0], jk, edge_idx[jb, jc, 0]]
                + e_bln[jb, 1, jc] * z_kin_hor_e[edge_blk[jb, jc, 1], jk, edge_idx[jb, jc, 1]]
                + e_bln[jb, 2, jc] * z_kin_hor_e[edge_blk[jb, jc, 2], jk, edge_idx[jb, jc, 2]]
            )


def map_schedules(sdfg: dace.SDFG) -> dict:
    """The schedule of each map in ``sdfg`` and its nested SDFGs, by label."""
    return {
        node.map.label: node.map.schedule for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)
    }


def loop_variables(sdfg: dace.SDFG) -> list[str]:
    return [
        region.loop_variable
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion)
    ]


def outer_map(sdfg: dace.SDFG) -> nodes.MapEntry:
    """The outermost map over ``jb``."""
    for node, parent in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and parent.entry_node(node) is None and "jb" in node.map.params:
            return node
    raise AssertionError("no top-level jb map in the gather kernel")


def zekinh_sdfg() -> dace.SDFG:
    return icon_zekinh_gather.to_sdfg(simplify=False)


def test_without_host_maps_the_outer_map_is_the_kernel():
    """Without options, the outer map becomes the kernel, and the maps inside it are sequential."""
    sdfg = zekinh_sdfg()
    outer = outer_map(sdfg).map.label
    offloaded(sdfg)

    schedules = map_schedules(sdfg)
    assert schedules[outer] == dace.ScheduleType.GPU_Device
    inner = [s for label, s in schedules.items() if label != outer]
    assert inner, "the gather kernel has maps under jb"
    assert all(s == dace.ScheduleType.Sequential for s in inner), schedules


def test_a_named_map_becomes_a_loop_and_its_body_becomes_kernels_on_device_memory():
    """The map over ``jb`` is in ``host_maps``, so it becomes a loop. The maps inside it become the kernels."""
    sdfg = zekinh_sdfg()
    outer = outer_map(sdfg)
    sdfg.apply_gpu_transformations(host_maps=[outer.guid], simplify=False)

    assert loop_variables(sdfg) == ["jb"]
    kernels = [(node, state) for node, state in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert kernels and all(
        entry is not outer and entry.map.schedule == dace.ScheduleType.GPU_Device for entry, _ in kernels
    )
    for entry, state in kernels:
        for edge in (*state.in_edges(entry), *state.out_edges(state.exit_node(entry))):
            assert state.sdfg.arrays[edge.data.data].storage == dace.StorageType.GPU_Global, edge.data


def map_around_a_map(outer: str, inner: str) -> dace.SDFG:
    """A map over ``i`` in ``0:outer`` around a map over ``j`` in ``0:inner`` that computes ``A[i, j] += 1``."""
    sdfg = dace.SDFG("map_around_a_map")
    sdfg.add_array("A", [outer, inner], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", {"i": f"0:{outer}"})
    inner_entry, inner_exit = state.add_map("inner", {"j": f"0:{inner}"})
    task = state.add_tasklet("add", {"a"}, {"b"}, "b = a + 1")
    read, write = state.add_read("A"), state.add_write("A")
    state.add_memlet_path(read, outer_entry, inner_entry, task, dst_conn="a", memlet=dace.Memlet("A[i, j]"))
    state.add_memlet_path(task, inner_exit, outer_exit, write, src_conn="b", memlet=dace.Memlet("A[i, j]"))
    sdfg.validate()
    return sdfg


SMALL_MAP_CASES = [
    ("4", "NLEV", False, "inner"),
    ("4", "128", False, "inner"),
    ("4", "8", False, "outer"),
    ("128", "NLEV", False, "outer"),
    ("NB", "NLEV", False, "outer"),
    ("4", "NLEV", True, "outer"),
]


def check_the_kernel(sdfg: dace.SDFG, kernel: str) -> None:
    """Checks that ``kernel`` is the only kernel of ``map_around_a_map``. If it is the inner map, the outer map is a
    loop."""
    device, sequential = dace.ScheduleType.GPU_Device, dace.ScheduleType.Sequential
    assert map_schedules(sdfg) == ({"inner": device} if kernel == "inner" else {"outer": device, "inner": sequential})
    assert loop_variables(sdfg) == (["i"] if kernel == "inner" else [])


@pytest.mark.parametrize(("outer", "inner", "scheduled", "kernel"), SMALL_MAP_CASES)
def test_a_small_map_around_a_larger_one_is_no_kernel_unless_it_is_scheduled(outer, inner, scheduled, kernel):
    """With ``scheduled``, the outer map already has a GPU schedule."""
    sdfg = map_around_a_map(outer, inner)
    if scheduled:
        (entry,) = [n for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and not s.entry_node(n)]
        entry.map.schedule = dace.ScheduleType.GPU_Device
    sdfg.apply_gpu_transformations(simplify=False)
    check_the_kernel(sdfg, kernel)


@pytest.mark.parametrize(("small_map_size", "kernel"), [(4, "outer"), (5, "inner")])
def test_small_map_size_sets_which_map_is_small(small_map_size, kernel):
    sdfg = map_around_a_map("4", "NLEV")
    ppl.Pipeline([PrepareForOffloading(small_map_size=small_map_size), OffloadToGPU()]).apply_pass(sdfg, {})
    check_the_kernel(sdfg, kernel)


def test_a_map_with_a_small_constant_extent_is_small():
    sdfg = map_around_a_map("NB", "NLEV")
    sdfg.add_constant("NB", 4)
    sdfg.apply_gpu_transformations(simplify=False)
    check_the_kernel(sdfg, "inner")


def test_a_host_map_inside_a_host_map_stays_on_the_host():
    """``host_maps`` names both maps, so neither becomes a loop or a kernel."""
    sdfg = map_around_a_map("4", "NLEV")
    sdfg.apply_gpu_transformations(host_maps=map_guids(sdfg, "outer") + map_guids(sdfg, "inner"), simplify=False)
    schedules = map_schedules(sdfg)
    assert schedules.keys() == {"outer", "inner"} and dace.ScheduleType.GPU_Device not in schedules.values()
    assert not loop_variables(sdfg) and not copies(sdfg)


def host_map_between_kernels() -> dace.SDFG:
    """``B = 2 * A; C = 2 * B; D = 2 * C`` in one state."""
    sdfg = dace.SDFG("host_map_between_kernels")
    for name in "ABCD":
        sdfg.add_array(name, [NLEV], dace.float64)
    state = sdfg.add_state()
    accesses = {name: state.add_access(name) for name in "ABCD"}
    for label, source, target in (("first", "A", "B"), ("middle", "B", "C"), ("last", "C", "D")):
        add_kernel(
            state,
            label,
            "0:NLEV",
            {"x": f"{source}[i]"},
            "y = 2 * x",
            {"y": f"{target}[i]"},
            input_nodes=accesses,
            output_nodes=accesses,
        )
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("option", ["host_maps", "host_data"])
def test_a_host_map_between_kernels_uses_host_memory(option):
    """The map stays a parallel map on the host. If ``C`` stays on the host, so does ``last``, which reads ``C``."""
    sdfg = host_map_between_kernels()
    if option == "host_maps":
        sdfg.apply_gpu_transformations(host_maps=map_guids(sdfg, "middle_map"))
        on_host = {"middle_map"}
    else:
        sdfg.apply_gpu_transformations(host_data=["C"])
        on_host = {"middle_map", "last_map"}
    assert map_schedules(sdfg).keys() == {"first_map", "middle_map", "last_map"}
    for node, state in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.MapEntry):
            continue
        kept = node.map.label in on_host
        assert (node.map.schedule == dace.ScheduleType.GPU_Device) != kept, node
        for edge in (*state.in_edges(node), *state.out_edges(state.exit_node(node))):
            assert (state.sdfg.arrays[edge.data.data].storage == dace.StorageType.GPU_Global) != kept, edge.data


@pytest.mark.parametrize("option", ["host_maps", "host_data"])
def test_a_map_on_the_host_with_a_gpu_schedule_is_refused(option):
    sdfg = host_map_between_kernels()
    (middle,) = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and "middle" in n.map.label]
    middle.map.schedule = dace.ScheduleType.GPU_Device
    options = {"host_maps": [middle.guid]} if option == "host_maps" else {"host_data": ["C"]}
    with pytest.raises(ValueError, match="middle.*have a GPU schedule"):
        sdfg.apply_gpu_transformations(**options)


def body_beside_a_kernel(host_code: str) -> tuple[dace.SDFG, list[str]]:
    """A kernel writes ``A``. In the same state, a nested SDFG copies ``A`` to ``C`` in a callback or in a map. Also
    returns the GUID of this map."""
    body = dace.SDFG("body")
    for name in "AC":
        body.add_array(name, [8], dace.float64)
    work = body.add_state()
    if host_code == "callback":
        body.add_symbol("host_only", dace.dtypes.callback(dace.float64, dace.float64))
        task = work.add_tasklet("host", ["x"], ["y"], "y = host_only(x)")
        work.add_edge(work.add_read("A"), None, task, "x", dace.Memlet("A[0]"))
        work.add_edge(task, "y", work.add_write("C"), None, dace.Memlet("C[0]"))
    else:
        ends = {"x": dace.Memlet("A[i]")}, "y = x", {"y": dace.Memlet("C[i]")}
        work.add_mapped_tasklet("host", {"i": "0:8"}, *ends, external_edges=True)
    sdfg = dace.SDFG("body_beside_a_kernel")
    for name in "AC":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_view("V", [8], dace.float64)
    symbols = {}
    if host_code == "callback":
        sdfg.add_symbol("host_only", dace.dtypes.callback(dace.float64, dace.float64))
        symbols["host_only"] = "host_only"
    state = sdfg.add_state()
    written = state.add_access("A")
    ends = {}, "o = 1.0", {"o": dace.Memlet("A[i]")}
    state.add_mapped_tasklet("kernel", {"i": "0:8"}, *ends, output_nodes={"A": written}, external_edges=True)
    call = state.add_nested_sdfg(body, {"A"}, {"C"}, symbols)
    state.add_edge(written, None, call, "A", dace.Memlet("A[0:8]"))
    state.add_edge(call, "C", state.add_write("C"), None, dace.Memlet("C[0:8]"))
    sdfg.validate()
    return sdfg, map_guids(sdfg, "host_map")


# Reproducer (never remove): a kernel wrapped a nested SDFG with a callback or a host map (#2553)
@pytest.mark.parametrize("option", ["callback", "host_maps", "host_data"])
def test_host_code_in_a_nested_sdfg_beside_a_kernel_stays_on_the_host(option):
    sdfg, guids = body_beside_a_kernel("callback" if option == "callback" else "map")
    options = {"callback": {}, "host_maps": {"host_maps": guids}, "host_data": {"host_data": ["C"]}}[option]
    sdfg.apply_gpu_transformations(simplify=False, **options)
    ((task, state),) = [
        (n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet) and n.label == "host"
    ]
    assert not is_devicelevel_gpu(state.sdfg, state, task)
    assert map_schedules(sdfg)["kernel_map"] == dace.ScheduleType.GPU_Device


# Reproducer (never remove): ``host_data`` did not work for scalars or for an array that a nested SDFG takes through a
# view (#2553)
def test_host_data_holds_for_scalars_and_behind_views():
    sdfg = dace.SDFG("sum_into_a_scalar")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    add = {"o": dace.Memlet("s[0]", wcr="lambda a, b: a + b")}
    sdfg.add_state().add_mapped_tasklet(
        "sum", {"i": "0:8"}, {"a": dace.Memlet("A[i]")}, "o = a", add, external_edges=True
    )
    sdfg.apply_gpu_transformations(simplify=False, host_data=["s"])
    assert dace.ScheduleType.GPU_Device not in map_schedules(sdfg).values()

    sdfg, _ = body_beside_a_kernel("map")
    state = sdfg.start_state
    (edge,) = [edge for edge in state.edges() if isinstance(edge.dst, nodes.NestedSDFG)]
    view = state.add_access("V")
    state.remove_edge(edge)
    state.add_edge(edge.src, None, view, "views", dace.Memlet("A[0:8]"))
    state.add_edge(view, None, edge.dst, "A", dace.Memlet("V[0:8]"))
    sdfg.apply_gpu_transformations(simplify=False, host_data=["A"])
    assert dace.ScheduleType.GPU_Device not in map_schedules(sdfg).values()


def test_a_host_map_ordered_after_a_kernel_without_data_is_refused():
    sdfg = dace.SDFG("ordered")
    for name in "AB":
        sdfg.add_array(name, [8], dace.float64)
    state = sdfg.add_state()
    ends = [add_kernel(state, f"write_{n}", "0:8", {}, "o = 1.0", {"o": f"{n}[i]"}) for n in "AB"]
    state.add_nedge(ends[0][2], ends[1][1], dace.Memlet())
    with pytest.raises(NotImplementedError, match="cannot be split"):
        sdfg.apply_gpu_transformations(host_maps=[ends[1][1].guid])


def test_unknown_host_maps_and_host_data_are_refused():
    for options in ({"host_maps": ["no_such_guid"]}, {"host_data": ["no_such_array"]}):
        with pytest.raises(ValueError, match="no_such"):
            zekinh_sdfg().apply_gpu_transformations(**options)


# Reproducer (never remove): the pass did not see a kernel in a nested SDFG below two host maps (review of #2553)
def test_a_map_in_a_nested_sdfg_below_two_host_maps_is_a_kernel():
    body = dace.SDFG("body")
    body.add_array("a", [20], dace.float64)
    loop = LoopRegion("loop", "t < 3", "t", "t = 0", "t = t + 1")
    body.add_node(loop, is_start_block=True)
    add_kernel(loop.add_state(is_start_block=True), "inner", "0:20", {}, "o = 1.0", {"o": "a[i]"})
    sdfg = dace.SDFG("nested_below_two_maps")
    sdfg.add_array("A", [2, 2, 20], dace.float64)
    state = sdfg.add_state()
    (first, first_exit), (second, second_exit) = (
        state.add_map("first", {"i": "0:2"}),
        state.add_map("second", {"j": "0:2"}),
    )
    call = state.add_nested_sdfg(body, {}, {"a"})
    state.add_nedge(first, second, dace.Memlet())
    state.add_nedge(second, call, dace.Memlet())
    memlet = dace.Memlet("A[i, j, 0:20]")
    state.add_memlet_path(call, second_exit, first_exit, state.add_write("A"), src_conn="a", memlet=memlet)
    sdfg.apply_gpu_transformations(host_maps=[first.guid, second.guid], simplify=False)
    assert map_schedules(sdfg)["inner_map"] == dace.ScheduleType.GPU_Device


def test_a_host_map_inside_a_kernel_is_refused():
    sdfg = map_around_a_map("NB", "NLEV")
    with pytest.raises(ValueError, match="names inner, but not outer"):
        sdfg.apply_gpu_transformations(host_maps=map_guids(sdfg, "inner"), simplify=False)


# Reproducer (never remove): a host map and a kernel that write through one node could not be separated (review of #2553)
def test_a_host_map_and_a_kernel_write_parts_of_one_array():
    sdfg = dace.SDFG("host_map_and_kernel_write_parts")
    sdfg.add_array("B", [NB], dace.float64)
    state = sdfg.add_state()
    written = state.add_write("B")
    add_kernel(state, "host", "0:4", {}, "o = i", {"o": "B[i]"}, output_nodes={"B": written})
    add_kernel(state, "device", "4:NB", {}, "o = i", {"o": "B[i]"}, output_nodes={"B": written})
    sdfg.apply_gpu_transformations(host_maps=map_guids(sdfg, "host_map"), simplify=False)
    schedules = map_schedules(sdfg)
    assert schedules["device_map"] == dace.ScheduleType.GPU_Device != schedules["host_map"]


def test_a_frontend_callback_after_a_kernel_stays_on_the_host():
    @dace_inhibitor
    def host_only(x):
        return x * 2.0

    @dace.program
    def calls_back(A: dace.float64[8], B: dace.float64[8]):
        for i in dace.map[0:8]:
            A[i] = A[i] + 1.0
        for i in range(8):
            B[i] = host_only(A[i])

    sdfg = calls_back.to_sdfg(simplify=False)
    names = callback_symbol_names(sdfg)
    offloaded(sdfg)

    callbacks = [(node, state) for node, state in sdfg.all_nodes_recursive() if is_callback_tasklet(node, names)]
    assert callbacks and not any(is_devicelevel_gpu(state.sdfg, state, node) for node, state in callbacks)
    assert list(map_schedules(sdfg).values()) == [dace.ScheduleType.GPU_Device]


def callback_in_a_map_sdfg() -> dace.SDFG:
    """A map with a callback inside, connected as the frontend does it. The frontend itself refuses a callback in a map
    if the program uses its result."""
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
    """A kernel cannot issue a callback, so the map becomes a loop without any option."""
    sdfg = offloaded(callback_in_a_map_sdfg())
    assert not map_schedules(sdfg) and loop_variables(sdfg) == ["i"]


def callback_beside_kernels_sdfg() -> dace.SDFG:
    """``B = 2 * A; B[1] = host_only(B[0]); A = 2 * B`` in one state. The callback runs between two kernels."""
    sdfg = dace.SDFG("callback_beside_kernels")
    for name in "AB":
        sdfg.add_array(name, [8], dace.float64)
    sdfg.add_symbol("host_only", dace.dtypes.callback(dace.float64, dace.float64))
    state = sdfg.add_state()
    task = state.add_tasklet("call_host", ["__inp"], ["__out"], "__out = host_only(__inp)")
    for name, source, target in (("before", "A", "B"), ("after", "B", "A")):
        access = state.add_access("B")
        add_kernel(
            state,
            name,
            "0:8",
            {"a": f"{source}[i]"},
            "o = 2 * a",
            {"o": f"{target}[i]"},
            input_nodes={"B": access},
            output_nodes={"B": access},
        )
        if name == "before":
            state.add_edge(access, None, task, "__inp", dace.Memlet("B[0]"))
        else:
            state.add_edge(task, "__out", access, None, dace.Memlet("B[1]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the pass did not finish if a callback and a kernel used the same array (#2553)
def test_a_callback_beside_kernels_reads_and_writes_host_memory():
    sdfg = offloaded(callback_beside_kernels_sdfg())
    ((task, state),) = [(n, s) for n, s in sdfg.all_nodes_recursive() if n.label == "call_host"]
    assert state.entry_node(task) is None
    assert all(sdfg.arrays[e.data.data].storage == dace.StorageType.Default for e in state.all_edges(task))
    assert list(map_schedules(sdfg).values()) == [dace.ScheduleType.GPU_Device] * 2


def zekinh_inputs(nb: int = 3, nlev: int = 4, nproma: int = 5) -> dict:
    rng = np.random.default_rng(0)
    return {
        "e_bln": rng.random((nb, 3, nproma)),
        "edge_idx": rng.integers(0, nproma, (nb, nproma, 3)).astype(np.int32),
        "edge_blk": rng.integers(0, nb, (nb, nproma, 3)).astype(np.int32),
        "z_kin_hor_e": rng.random((nb, nlev, nproma)),
        "z_ekinh": np.zeros((nb, nlev, nproma)),
    }


@pytest.mark.gpu
def test_a_named_host_map_computes_what_numpy_computes():
    sdfg = zekinh_sdfg()
    sdfg.apply_gpu_transformations(host_maps=[outer_map(sdfg).guid])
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
    test_a_named_map_becomes_a_loop_and_its_body_becomes_kernels_on_device_memory()
    for case in SMALL_MAP_CASES:
        test_a_small_map_around_a_larger_one_is_no_kernel_unless_it_is_scheduled(*case)
    for case in ((4, "outer"), (5, "inner")):
        test_small_map_size_sets_which_map_is_small(*case)
    test_a_map_with_a_small_constant_extent_is_small()
    test_a_host_map_inside_a_host_map_stays_on_the_host()
    test_a_host_map_between_kernels_uses_host_memory("host_maps")
    test_a_host_map_between_kernels_uses_host_memory("host_data")
    for option in ("host_maps", "host_data"):
        test_a_map_on_the_host_with_a_gpu_schedule_is_refused(option)
    for option in ("callback", "host_maps", "host_data"):
        test_host_code_in_a_nested_sdfg_beside_a_kernel_stays_on_the_host(option)
    test_host_data_holds_for_scalars_and_behind_views()
    test_a_host_map_ordered_after_a_kernel_without_data_is_refused()
    test_unknown_host_maps_and_host_data_are_refused()
    test_a_map_in_a_nested_sdfg_below_two_host_maps_is_a_kernel()
    test_a_host_map_inside_a_kernel_is_refused()
    test_a_host_map_and_a_kernel_write_parts_of_one_array()
    test_a_frontend_callback_after_a_kernel_stays_on_the_host()
    test_a_map_around_a_callback_becomes_a_loop()
    test_a_callback_beside_kernels_reads_and_writes_host_memory()
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        test_a_named_host_map_computes_what_numpy_computes()
