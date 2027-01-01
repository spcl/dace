# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Graphs and helper functions for several offloading tests."""

import contextlib
from collections.abc import Iterator
from typing import NamedTuple

import dace
from dace import InterstateEdge, Memlet, dtypes, nodes
from dace.codegen import common
from dace.libraries.blas.nodes.dot import Dot
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading import OffloadToGPU

N = dace.symbol("N")
#: For a smaller ``N``, ``later_arm_writes_then_gap_then_host_read`` takes the host arm and leaves ``T`` unwritten.
SMALL = 4


def map_guids(sdfg: dace.SDFG, label: str) -> list[str]:
    """The GUIDs of the maps with this label in ``sdfg`` and its nested SDFGs."""
    maps = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    return [entry.guid for entry in maps if entry.map.label == label]


def offloaded(sdfg: dace.SDFG) -> dace.SDFG:
    """Offloads ``sdfg`` in place and returns it."""
    ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})
    sdfg.validate()
    return sdfg


def add_kernel(
    state: dace.SDFGState,
    name: str,
    iterations: str,
    reads: dict[str, str],
    code: str,
    writes: dict[str, str],
    **options: dict[str, nodes.AccessNode] | dace.ScheduleType,
) -> tuple[nodes.Tasklet, nodes.MapEntry, nodes.MapExit]:
    """Adds a tasklet in a map over ``i``. ``reads`` and ``writes`` give the memlet of each connector as text."""
    inputs, outputs = ({connector: Memlet(text) for connector, text in ends.items()} for ends in (reads, writes))
    return state.add_mapped_tasklet(name, {"i": iterations}, inputs, code, outputs, external_edges=True, **options)


def add_branch(sdfg: dace.SDFG, after: ControlFlowBlock, condition: str) -> tuple[ConditionalBlock, ControlFlowRegion]:
    """Adds ``if condition:`` with an empty arm after the block ``after``. Returns the conditional and its arm."""
    branch, arm = ConditionalBlock("branch"), ControlFlowRegion("arm", sdfg=sdfg)
    sdfg.add_node(branch)
    sdfg.add_edge(after, branch, InterstateEdge())
    branch.add_branch(CodeBlock(condition), arm)
    return branch, arm


def writes_container(state: dace.SDFGState, name: str) -> bool:
    return any(node.data == name and node.has_writes(state) for node in state.data_nodes())


@contextlib.contextmanager
def cuda_backend() -> Iterator[None]:
    """Selects the CUDA backend on every machine. Without it, some library nodes use a CPU library, which cannot read
    device memory. ``get_gpu_backend`` caches its result, so the function clears the cache before and after."""
    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        common.get_gpu_backend.cache_clear()
        try:
            yield
        finally:
            common.get_gpu_backend.cache_clear()


class Copy(NamedTuple):
    """An edge between two access nodes in a state of ``region``."""

    source: str
    target: str
    region: ControlFlowRegion


def copies(region: ControlFlowRegion) -> list[Copy]:
    """All copies in ``region``, including nested regions and nested SDFGs."""
    return [
        Copy(node.data, edge.dst.data, state.parent_graph)
        for node, state in region.all_nodes_recursive()
        if isinstance(node, nodes.AccessNode)
        for edge in state.out_edges(node)
        if isinstance(edge.dst, nodes.AccessNode)
    ]


def in_a_loop(region: ControlFlowRegion) -> bool:
    while not isinstance(region, (LoopRegion, dace.SDFG)):
        region = region.parent_graph
    return isinstance(region, LoopRegion)


@dace.program
def loop_then_host_read(A: dace.float64[N], B: dace.float64[N]):
    for k in range(3):
        for i in dace.map[0:N]:
            A[i] = A[i] + 1.0
    s = A[0]
    if s > 2.0:
        B[0] = s


def copy_that_adds_to_an_array() -> dace.SDFG:
    """A kernel computes ``T = 2 * A``. A copy with a WCR then computes ``B += T``."""
    sdfg = dace.SDFG("copy_that_adds_to_an_array")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    state = sdfg.add_state()
    *_, exit_node = add_kernel(state, "double", "0:N", {"a": "A[i]"}, "o = 2 * a", {"o": "T[i]"})
    (filled,) = state.successors(exit_node)
    state.add_nedge(filled, state.add_write("B"), Memlet("T[0:N] -> [0:N]", wcr="lambda x, y: x + y"))
    sdfg.validate()
    return sdfg


def dots_added_up_by_a_host_map() -> dace.SDFG:
    """``for h: B[0] += dot(A[2 * h : 2 * h + 2], A[2 * h : 2 * h + 2])``. Only the host can issue the dot product."""
    sdfg = dace.SDFG("dots_added_up_by_a_host_map")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_scalar("d", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"h": "0:2"}, schedule=dace.ScheduleType.Sequential)
    dot = Dot("dot")
    dot.implementation = "cuBLAS"
    state.add_node(dot)
    values = state.add_read("A")
    for connector in ("_x", "_y"):
        state.add_memlet_path(values, entry, dot, dst_conn=connector, memlet=Memlet("A[2 * h : 2 * h + 2]"))
    result = state.add_access("d")
    state.add_edge(dot, "_result", result, None, Memlet("d[0]"))
    state.add_memlet_path(result, exit_node, state.add_write("B"), memlet=Memlet("B[0]", wcr="lambda x, y: x + y"))
    sdfg.validate()
    return sdfg


def kernel_range_read_from_an_array(written_by_a_kernel: bool) -> dace.SDFG:
    """``for i in map[0 : n[0]]: B[i] = n[1] * A[i]``. With ``written_by_a_kernel``, a kernel in the same state first
    sets ``n[0]``."""
    sdfg = dace.SDFG(f"kernel_range_read_from_an_array_{written_by_a_kernel}")
    for name in "AB":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("n", [2], dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    add_kernel(start, "sizes", "0:2", {}, "o = i + 3", {"o": "n[i]"})
    state = sdfg.add_state_after(start, "main")
    sizes = state.add_access("n")
    if written_by_a_kernel:
        add_kernel(state, "resize", "0:1", {}, "o = 5", {"o": "n[i]"}, output_nodes={"n": sizes})
    entry, exit_node = state.add_map("scale", {"i": "0:end"})
    entry.add_in_connector("end")
    state.add_edge(sizes, None, entry, "end", Memlet("n[0]"))
    scale = state.add_tasklet("scale", ["a", "f"], ["b"], "b = a * f")
    state.add_memlet_path(state.add_read("A"), entry, scale, dst_conn="a", memlet=Memlet("A[i]"))
    state.add_memlet_path(sizes, entry, scale, dst_conn="f", memlet=Memlet("n[1]"))
    state.add_memlet_path(scale, exit_node, state.add_write("B"), src_conn="b", memlet=Memlet("B[i]"))
    sdfg.validate()
    return sdfg


def nested_body_reading_a_device_scalar(in_condition: bool) -> dace.SDFG:
    """A tasklet computes ``e = T[3]`` beside a kernel that reads ``T``. A nested SDFG then reads ``e`` in a condition
    or on an interstate edge."""
    body = dace.SDFG("body")
    body.add_scalar("e", dace.float64)
    body.add_array("B", [N], dace.float64)
    head = body.add_state("head", is_start_block=True)
    if in_condition:
        guard, arm = add_branch(body, head, "e > 2")
        work = arm.add_state("work", is_start_block=True)
    else:
        body.add_symbol("value", dace.float64)
        work = body.add_state_after(head, "work", assignments={"value": "e"})
    add_kernel(work, "fill", "0:N", {}, "o = 1" if in_condition else "o = value", {"o": "B[i]"})
    sdfg = dace.SDFG(f"nested_body_reading_a_device_scalar_{in_condition}")
    for name in "BC":
        sdfg.add_array(name, [N], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    sdfg.add_scalar("e", dace.float64, transient=True)
    start = sdfg.add_state("start", is_start_block=True)
    add_kernel(start, "fill_t", "0:N", {}, "o = i", {"o": "T[i]"})
    state = sdfg.add_state_after(start, "main")
    values, bound = state.add_read("T"), state.add_access("e")
    load = state.add_tasklet("load", ["t"], ["o"], "o = t")
    state.add_edge(values, None, load, "t", Memlet("T[3]"))
    state.add_edge(load, "o", bound, None, Memlet("e[0]"))
    add_kernel(state, "copy", "0:N", {"t": "T[i]"}, "o = t", {"o": "C[i]"}, input_nodes={"T": values})
    call = state.add_nested_sdfg(body, {"e"}, {"B"}, symbol_mapping={"N": "N"})
    state.add_edge(bound, None, call, "e", Memlet("e[0]"))
    state.add_edge(call, "B", state.add_write("B"), None, Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg


@dace.program
def loop_ending_in_branches(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    for k in range(4):
        for i in dace.map[0:N]:
            B[i] = A[i] + 1.0
        if c > 2:
            A[0] = A[0] + 1.0
        elif c > 1:
            A[1] = 2.0
        elif c > 0:
            A[2] = 3.0
        else:
            A[3] = 4.0


def later_arm_writes_then_gap_then_host_read() -> dace.SDFG:
    """``if N < SMALL: X[0] = 1``, else a kernel computes ``T = 2 * A``. An empty state follows. The host then computes
    ``out = T[0]``."""
    sdfg = dace.SDFG("later_arm_writes_then_gap_then_host_read")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("X", [1], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_transient("T", [N], dace.float64)
    start = sdfg.add_state("start", is_start_block=True)

    guard, host_arm = add_branch(sdfg, start, f"N < {SMALL}")
    touch = host_arm.add_state("touch_x", is_start_block=True)
    one = touch.add_tasklet("one", {}, {"o"}, "o = 1.0")
    touch.add_edge(one, "o", touch.add_write("X"), None, Memlet("X[0]"))
    device_arm = ControlFlowRegion("device_arm", sdfg=sdfg)
    guard.add_branch(None, device_arm)
    add_kernel(
        device_arm.add_state("write_T", is_start_block=True), "double", "0:N", {"a": "A[i]"}, "t = 2 * a", {"t": "T[i]"}
    )

    gap = sdfg.add_state("gap")
    sdfg.add_edge(guard, gap, InterstateEdge())
    read = sdfg.add_state_after(gap, "read_T")
    first = read.add_tasklet("first", {"t"}, {"o"}, "o = t")
    read.add_edge(read.add_read("T"), None, first, "t", Memlet("T[0]"))
    read.add_edge(first, "o", read.add_write("out"), None, Memlet("out[0]"))
    sdfg.validate()
    return sdfg


@dace.program
def fill_then_maybe_a_kernel(A: dace.float64[256], B: dace.float64[256], c: dace.int64):
    T = dace.define_local([256], dace.float64)
    T[:] = A
    if c > 1:
        for i in dace.map[0:256]:
            T[i] = T[i] + 1.0
        T[0] = 5.0
    B[0] = T[0]


@dace.program
def count_then_fill(A: dace.float64[2000], B: dace.int64[2000], k: dace.int64):
    n = k + 1
    for i in dace.map[0:2000]:
        n += B[i]
    for i in dace.map[0:2000]:
        A[i] = n


def two_host_tasklets_beside_a_kernel_then_an_interstate_read() -> dace.SDFG:
    """Two independent tasklets beside a kernel. Each becomes a kernel, and the two are fused. The next edge reads
    ``B[0]``."""
    sdfg = dace.SDFG("two_host_tasklets_beside_a_kernel_then_an_interstate_read")
    for name, size in (("A", 16), ("B", 16), ("C", 1), ("D", 1), ("E", 16)):
        sdfg.add_array(name, [size], dace.float64)
    mixed = sdfg.add_state("mixed", is_start_block=True)
    add_kernel(mixed, "double", "0:16", {"inp": "A[i]"}, "out = inp * 2.0", {"out": "B[i]"})
    for label, index, target, offset in (("first", 0, "C", 1.0), ("second", 1, "D", 2.0)):
        tasklet = mixed.add_tasklet(label, {"inp"}, {"out"}, f"out = inp + {offset}")
        mixed.add_edge(mixed.add_read("A"), None, tasklet, "inp", dace.Memlet(f"A[{index}]"))
        mixed.add_edge(tasklet, "out", mixed.add_write(target), None, dace.Memlet(f"{target}[0]"))
    after = sdfg.add_state("after")
    add_kernel(after, "shift", "0:16", {"inp": "B[i]"}, "out = inp + k", {"out": "E[i]"})
    sdfg.add_edge(mixed, after, dace.InterstateEdge(assignments={"k": "B[0]"}))
    sdfg.validate()
    # Store all arguments on the device, like ``apply_gpu_storage``. The edge reads device memory until the pass inserts
    # copies.
    for desc in sdfg.arrays.values():
        desc.storage = dtypes.StorageType.GPU_Global
    return sdfg


def host_accumulator_beside_a_kernel_in_a_loop() -> dace.SDFG:
    """In every iteration of a loop, a kernel updates ``A`` and a host tasklet updates ``PE``, as in npbench nbody. Both
    arrays are stored on the device."""
    sdfg = dace.SDFG("host_accumulator_beside_a_kernel_in_a_loop")
    sdfg.add_array("A", [64], dace.float64)
    sdfg.add_array("PE", [1], dace.float64)
    loop = LoopRegion("steps", "t < 10", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    add_kernel(body, "scale", "0:64", {"a": "A[i]"}, "b = a * 0.5", {"b": "A[i]"})
    bump = body.add_tasklet("bump", {"p": None}, {"q": None}, "q = p + 1.0")
    body.add_edge(body.add_read("PE"), None, bump, "p", dace.Memlet("PE[0]"))
    body.add_edge(bump, "q", body.add_write("PE"), None, dace.Memlet("PE[0]"))
    sdfg.validate()
    for desc in sdfg.arrays.values():
        desc.storage = dtypes.StorageType.GPU_Global
    return sdfg


def register_array_two_kernels_share() -> dace.SDFG:
    """One map fills the ``Register`` array ``tmp``, and a second map reads it. dace-fortran creates such arrays for
    ICON."""
    sdfg = dace.SDFG("register_array_two_kernels_share")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_array("B", [16], dace.float64)
    sdfg.add_transient("tmp", [16], dace.float64, storage=dtypes.StorageType.Register)
    state = sdfg.add_state("kernels")
    tmp = state.add_access("tmp")
    add_kernel(state, "fill", f"0:{16}", {"a": "A[i]"}, "t = a + 1", {"t": "tmp[i]"}, output_nodes={"tmp": tmp})
    add_kernel(state, "use", f"0:{16}", {"t": "tmp[i]"}, "b = 2 * t", {"b": "B[i]"}, input_nodes={"tmp": tmp})
    sdfg.validate()
    return sdfg
