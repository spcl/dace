# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A small table the host fills and kernels read is filled on the device, not copied there mid-run.

The shape of CloudSC's ``imelt[0:5] = 2, 3, 4, 3, -99``: filled by free tasklets in one state, read by
kernels in later states. No state holds both the host write and a device read, so the hybrid resolution
never lifted the fill, and the copy analysis shipped the finished table down between two kernels.
CloudSC's ``iphase`` and ``zvqx`` are the same fill with interstate reads on top, so the host keeps its
own fill and the device fills a twin.
"""

import networkx as nx
import numpy as np
import pytest

import dace
from dace import dtypes
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.sdfg.state import LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading.offload_to_accelerator import OffloadToAccelerator

N = 16
#: What the fill writes, ``None`` standing for the by-value scalar ``s``.
TABLE = (1.0, 2.0, None, -3.0)


def fill_then_kernel(host_read: str | None = None, looped: bool = False) -> dace.SDFG:
    """``table`` filled by free tasklets in one state, read as ``table[i % 4]`` by a map in the next.

    ``host_read`` adds a host read: ``interstate`` of ``table[1]`` in the edge between the states
    (CloudSC's ``zvqx``), ``tasklet`` of ``table[2]`` by a host tasklet after the kernel. ``looped`` puts
    the fill inside a loop.
    """
    sdfg = dace.SDFG(f"fill_then_kernel_{host_read}_{looped}")
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("first", [1], dace.float64)
    sdfg.add_scalar("s", dace.float64)
    sdfg.add_array("table", [len(TABLE)], dace.float64, transient=True)

    if looped:
        region = LoopRegion("fill_loop", "r < 2", "r", "r = 0", "r = r + 1")
        sdfg.add_node(region, is_start_block=True)
        fill = region.add_state("fill", is_start_block=True)
    else:
        region = fill = sdfg.add_state("fill", is_start_block=True)
    table = fill.add_write("table")
    for index, value in enumerate(TABLE):
        if value is None:
            tasklet = fill.add_tasklet(f"fill_{index}", {"inp"}, {"out"}, "out = inp")
            fill.add_edge(fill.add_read("s"), None, tasklet, "inp", dace.Memlet("s[0]"))
        else:
            tasklet = fill.add_tasklet(f"fill_{index}", {}, {"out"}, f"out = {value}")
        fill.add_edge(tasklet, "out", table, None, dace.Memlet(f"table[{index}]"))

    use = sdfg.add_state("use")
    use.add_mapped_tasklet(
        "scale",
        {"i": f"0:{N}"},
        {"x_in": dace.Memlet("x[i]"), "t_in": dace.Memlet(f"table[i % {len(TABLE)}]")},
        "o = x_in * t_in",
        {"o": dace.Memlet("y[i]")},
        external_edges=True,
    )
    sdfg.add_edge(region, use, dace.InterstateEdge(assignments={"k": "table[1]"} if host_read == "interstate" else {}))

    if host_read == "tasklet":
        after = sdfg.add_state_after(use, "after")
        tasklet = after.add_tasklet("peek", {"inp"}, {"out"}, "out = inp")
        after.add_edge(after.add_read("table"), None, tasklet, "inp", dace.Memlet("table[2]"))
        after.add_edge(tasklet, "out", after.add_write("first"), None, dace.Memlet("first[0]"))
    sdfg.validate()
    return sdfg


def offloaded(host_read: str | None = None, looped: bool = False) -> dace.SDFG:
    sdfg = fill_then_kernel(host_read, looped)
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


def add_table_kernel(state: dace.SDFGState, table: str, output: str) -> None:
    state.add_mapped_tasklet(
        f"scale_{table}",
        {"i": f"0:{N}"},
        {"x_in": dace.Memlet("x[i]"), "t_in": dace.Memlet(f"{table}[i % 2]")},
        "o = x_in * t_in",
        {"o": dace.Memlet(f"{output}[i]")},
        external_edges=True,
    )


def ordered_fills(host_read: bool = False) -> dace.SDFG:
    """``table[p] = 1; table[q] = 2`` with an ordering edge between the writes, which meet for ``p == q`` (CloudSC's
    ``imelt[ncldqv - 1]``, ``imelt[ncldql - 1]``), read by a kernel in the next state."""
    sdfg = dace.SDFG(f"ordered_fills_{host_read}")
    for name in ("p", "q", "k"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("y", [N], dace.float64)
    sdfg.add_array("table", [2], dace.float64, transient=True)
    fill = sdfg.add_state("fill", is_start_block=True)
    zero = fill.add_tasklet("fill_all", {}, {"out"}, "out = 0.0")
    fill.add_edge(zero, "out", fill.add_write("table"), None, dace.Memlet("table[1 - q]"))
    for index, value in (("p", 1.0), ("q", 2.0)):
        (last,) = fill.sink_nodes()
        tasklet = fill.add_tasklet(f"fill_{index}", {}, {"out"}, f"out = {value}")
        fill.add_nedge(last, tasklet, dace.Memlet())
        fill.add_edge(tasklet, "out", fill.add_write("table"), None, dace.Memlet(f"table[{index}]"))
    use = sdfg.add_state("use")
    add_table_kernel(use, "table", "y")
    sdfg.add_edge(fill, use, dace.InterstateEdge(assignments={"k": "table[q]"} if host_read else {}))
    sdfg.validate()
    return sdfg


def fills_around_a_kernel() -> dace.SDFG:
    """One state fills ``first``, runs a kernel that reads it, then fills ``second``."""
    sdfg = dace.SDFG("fills_around_a_kernel")
    for name in ("x", "y", "z"):
        sdfg.add_array(name, [N], dace.float64)
    for name in ("first", "second"):
        sdfg.add_array(name, [2], dace.float64, transient=True)
    fill = sdfg.add_state("fill", is_start_block=True)
    add_table_kernel(fill, "first", "y")
    (read,) = (node for node in fill.source_nodes() if node.data == "first")
    (written,) = fill.sink_nodes()
    for index in range(2):
        before = fill.add_tasklet(f"first_{index}", {}, {"out"}, f"out = {index + 1}.0")
        fill.add_edge(before, "out", read, None, dace.Memlet(f"first[{index}]"))
        after = fill.add_tasklet(f"second_{index}", {}, {"out"}, f"out = {index + 3}.0")
        fill.add_nedge(written, after, dace.Memlet())
        fill.add_edge(after, "out", fill.add_write("second"), None, dace.Memlet(f"second[{index}]"))
    add_table_kernel(sdfg.add_state_after(fill, "use"), "second", "z")
    sdfg.validate()
    return sdfg


def table_copies(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    """``(source, destination)`` of every host/device copy of the table."""
    found = []
    for state in sdfg.states():
        for edge in state.edges():
            if not (isinstance(edge.src, dace.nodes.AccessNode) and isinstance(edge.dst, dace.nodes.AccessNode)):
                continue
            if not edge.src.data.startswith("table"):
                continue
            sides = [n.desc(state.sdfg).storage in GPU_RESIDENT_STORAGES for n in (edge.src, edge.dst)]
            if sides[0] != sides[1]:
                found.append((edge.src.data, edge.dst.data))
    return found


def fill_scopes(sdfg: dace.SDFG) -> list:
    """The scope entry of every tasklet in the fill state: None for host code."""
    fill = next(state for state in sdfg.states() if state.label == "fill")
    scopes = fill.scope_dict()
    return [scopes[node] for node in fill.nodes() if isinstance(node, dace.nodes.Tasklet)]


@pytest.mark.parametrize("host_read", [None, "interstate", "tasklet"])
def test_a_table_kernels_read_is_never_copied_to_the_device(host_read):
    copies = table_copies(offloaded(host_read))
    assert not copies, copies


@pytest.mark.parametrize("host_read", [None, "interstate", "tasklet"])
def test_the_device_fill_is_one_kernel_launch(host_read):
    """One size-1 kernel per state replaces the copy; a launch per element would trade one transfer for four."""
    kernels = {scope for scope in fill_scopes(offloaded(host_read)) if scope is not None}
    assert len(kernels) == 1, kernels
    assert next(iter(kernels)).map.schedule == dtypes.ScheduleType.GPU_Device


@pytest.mark.parametrize("host_read", ["interstate", "tasklet"])
def test_a_table_the_host_reads_keeps_its_host_fill(host_read):
    """The host reads its own copy; filling only the device one would need the copy back."""
    host = [scope for scope in fill_scopes(offloaded(host_read)) if scope is None]
    assert len(host) == len(TABLE), host


def test_a_fill_inside_a_loop_stays_host_code():
    """A kernel there would launch once per iteration to replace one copy after the loop."""
    scopes = fill_scopes(offloaded(looped=True))
    assert scopes and all(scope is None for scope in scopes), scopes


def test_a_table_the_device_only_reads_is_not_copied_back():
    """The host copy is still current, so a device-to-host copy of it before the host read is dead traffic."""
    assert table_copies(offloaded("tasklet", looped=True)) == [("table", "table_gpu")]


@pytest.mark.parametrize("host_read", [False, True])
def test_ordered_fills_share_one_kernel_that_keeps_their_order(host_read):
    """The write node between two fills stays outside the kernel: the order through it closed a cycle with the kernel,
    and the fills of a device twin lost it."""
    sdfg = ordered_fills(host_read)
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert not table_copies(sdfg)
    fill = next(state for state in sdfg.states() if state.label == "fill")
    (entry,) = (node for node in fill.nodes() if isinstance(node, dace.nodes.MapEntry))
    fills = {n.label: n for n in fill.scope_children()[entry] if isinstance(n, dace.nodes.Tasklet)}
    assert nx.has_path(fill.nx, fills["fill_all"], fills["fill_p"])
    assert nx.has_path(fill.nx, fills["fill_p"], fills["fill_q"])


def test_fills_on_both_sides_of_a_kernel_take_a_kernel_each():
    """One kernel for both would feed the kernel between them and wait for it."""
    sdfg = fills_around_a_kernel()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    fill = next(state for state in sdfg.states() if state.label == "fill")
    scopes = fill.scope_dict()
    kernels = {n.label: scopes[n] for n in fill.nodes() if isinstance(n, dace.nodes.Tasklet)}
    assert kernels["first_0"] is kernels["first_1"] and kernels["second_0"] is kernels["second_1"]
    assert None not in kernels.values() and kernels["first_0"] is not kernels["second_0"]


@pytest.mark.gpu
@pytest.mark.parametrize("host_read", [False, True])
@pytest.mark.parametrize("p", [0, 1])
def test_the_last_of_two_ordered_fills_wins_on_the_device(host_read, p):
    sdfg = ordered_fills(host_read)
    sdfg.apply_gpu_transformations()
    x = np.random.default_rng(3).random(N)
    y = np.zeros(N)
    sdfg(x=x, y=y, p=p, q=1)
    table = np.array([0.0 if p == 1 else 1.0, 2.0])
    np.testing.assert_array_equal(y, x * table[np.arange(N) % 2])


@pytest.mark.gpu
def test_fills_on_both_sides_of_a_kernel_compute_what_numpy_computes():
    sdfg = fills_around_a_kernel()
    sdfg.apply_gpu_transformations()
    x = np.random.default_rng(3).random(N)
    y, z = np.zeros(N), np.zeros(N)
    sdfg(x=x, y=y, z=z)
    np.testing.assert_array_equal(y, x * np.array([1.0, 2.0])[np.arange(N) % 2])
    np.testing.assert_array_equal(z, x * np.array([3.0, 4.0])[np.arange(N) % 2])


@pytest.mark.gpu
@pytest.mark.parametrize("host_read", [None, "interstate", "tasklet"])
def test_the_table_filled_on_the_device_computes_what_numpy_computes(host_read):
    sdfg = fill_then_kernel(host_read)
    sdfg.apply_gpu_transformations()
    x = np.random.default_rng(3).random(N)
    s = 0.5
    y = np.zeros(N)
    first = np.zeros(1)
    sdfg(x=x, y=y, s=s, first=first)
    table = np.array([s if value is None else value for value in TABLE])
    np.testing.assert_array_equal(y, x * table[np.arange(N) % len(TABLE)])
    if host_read == "tasklet":
        np.testing.assert_array_equal(first, [s])


# Reproducer (never remove): a callback that sets an element of the table was moved into a kernel (seed 1026)
def test_a_callback_that_fills_a_table_stays_on_the_host():
    sdfg = fill_then_kernel()
    sdfg.add_symbol("from_python", dace.callback(dace.float64, dace.float64))
    (fill,) = [state for state in sdfg.states() if state.label == "fill"]
    (scalar,) = [node for node in fill.nodes() if isinstance(node, dace.nodes.Tasklet) and node.in_connectors]
    scalar.code.as_string = "out = from_python(inp)"
    sdfg.apply_gpu_transformations(simplify=False)
    calls = [
        (state, node)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.Tasklet) and "from_python" in node.code.as_string
    ]
    assert [state.entry_node(node) for state, node in calls] == [None]
