# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Placement around branches, loops, returns and views."""

import sys
from collections.abc import Callable
from copy import deepcopy

import networkx as nx
import numpy as np
import pytest
from shared_graphs import add_kernel, copies, cuda_backend, offloaded, writes_container

import dace
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, LoopRegion, ReturnBlock
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import GPUTransformMap
from dace.transformation.optimizer import Optimizer
from dace.transformation.passes.offloading import OffloadToGPU, PrepareForOffloading
from dace.transformation.passes.offloading.offloading_helpers import kernels_of
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising


def host_state_then_kernel_in_a_loop() -> dace.SDFG:
    """``for i in range(4): A = in + 1; out = 2 * A`` with arrays of one element. The host writes ``A``, and a kernel
    writes ``out``."""
    sdfg = dace.SDFG("host_state_then_kernel_in_a_loop")
    for name in ("in", "A", "out"):
        sdfg.add_array(name, [1], dace.float64)
    loop = LoopRegion("steps", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    host = loop.add_state("host", is_start_block=True)
    add = host.add_tasklet("add", {"x"}, {"y"}, "y = x + 1")
    host.add_edge(host.add_read("in"), None, add, "x", dace.Memlet("in[0]"))
    host.add_edge(add, "y", host.add_write("A"), None, dace.Memlet("A[0]"))
    ends = {"a": dace.Memlet("A[j]")}, "y = a * 2", {"y": dace.Memlet("out[j]")}
    loop.add_state_after(host, "kernel").add_mapped_tasklet("double", {"j": "0:1"}, *ends, external_edges=True)
    sdfg.validate()
    return sdfg


def nested_sdfg():

    @dace.program
    def nested_kernel_program(inp: dace.float64[5], out: dace.float64[5]):
        for idx in dace.map[0:5]:
            tmp = dace.define_local([1], dace.float64)

            for phase in range(2):
                if phase == 0:
                    tmp[0] = inp[idx] + 1.0
                else:
                    out[idx] = tmp[0] * 2.0

    sdfg = nested_kernel_program.to_sdfg()
    sdfg.validate()
    return sdfg


def kernel_sdfg():
    TS = dace.symbol("TS")

    @dace.program
    def example(
        A: dace.float64[100, 100],
        B: dace.float64[100, 100],
        C: dace.float64[100, 100],
        D: dace.float64[100, 100],
        E: dace.float64[100],
    ) -> dace.float64[100, 100]:
        for t1 in range(TS):
            for i, j in dace.map[0:100, 0:100]:
                C[i, j] = A[i, j] + B[i, j]
        for t2 in range(2):
            for j in range(100):
                for i in dace.map[0:100]:
                    E[i] = E[i] + C[i, j]
            for i in range(1, 100):
                E[i] = (E[i - 1] + E[i]) / 100.0
        for t3 in range(2):
            for i, j in dace.map[0:100, 0:100]:
                D[i, j] = E[i] * 2.0 + C[i, j]

    return example.to_sdfg()


def tasklet_map_wrapper_sdfg():

    @dace.program
    def tasklet_map_wrapper_program(A: dace.float64[4, 4], B: dace.float64[4, 4], out: dace.float64[4, 4]):
        B = A @ A  # parallel

        B[0, 0] += A[0, 0]  # sequential region
        A[1, 0] += 5

        B = B @ A  # parallel

        s = 5  # sequential region
        B[0, 3] += s
        out[1, 1] += s

    sdfg = tasklet_map_wrapper_program.to_sdfg()
    sdfg.validate()
    return sdfg


def scalar_init_sdfg():

    @dace.program
    def scalar_init_program(alpha: dace.float64, A: dace.float64[16], out: dace.float64[16]):
        A[0] = alpha
        A[2] = alpha

        for i in dace.map[0:16]:
            out[i] = A[i] * 2.0 + 1.0

    sdfg = scalar_init_program.to_sdfg()
    sdfg.validate()
    return sdfg


def len1_array_init_sdfg():

    @dace.program
    def len1_array_init(alpha: dace.float64[1], A: dace.float64[16], out: dace.float64[16]):
        alpha[0] = 3.0

        for i in dace.map[0:16]:
            out[i] = A[i] * 2.0 + alpha[0]

    sdfg = len1_array_init.to_sdfg()
    sdfg.validate()
    return sdfg


def reduce_to_scalar_sdfg(n: int = 16):
    sdfg = dace.SDFG("reduction_library_node")
    state = sdfg.add_state("state", is_start_block=True)

    sdfg.add_array("inp", [n], dace.float64)
    sdfg.add_scalar("red_scalar", dace.float64, transient=True)
    sdfg.add_array("out", [1], dace.float64)

    inp = state.add_access("inp")
    red_scalar = state.add_access("red_scalar")
    out = state.add_access("out")
    red = state.add_reduce("lambda a, b: a + b", axes=(0,), identity=0)

    state.add_nedge(inp, red, dace.Memlet(f"inp[0:{n}]"))
    state.add_nedge(red, red_scalar, dace.Memlet("red_scalar[0]"))
    state.add_nedge(red_scalar, out, dace.Memlet("red_scalar[0]"))

    sdfg.validate()
    return sdfg


def single_element_copy_sdfg():

    @dace.program
    def single_elements_map(A: dace.float64[16], B: dace.float64[16]):
        b = B[0]
        for i in dace.map[0:16]:
            A[i] = b * A[i]

    sdfg = single_elements_map.to_sdfg()
    sdfg.validate()
    return sdfg


def check_against_the_host(
    sdfg: dace.SDFG, inputs: dict[str, np.ndarray | np.number], result: str, initial: np.ndarray
) -> None:
    """Runs ``sdfg`` before and after offloading. ``initial`` is the value of the argument ``result`` before each run."""
    on_host, on_device = initial.copy(), initial.copy()
    sdfg(**deepcopy(inputs), **{result: on_host})
    offloaded(sdfg)
    sdfg._recompile = True
    sdfg(**inputs, **{result: on_device})
    assert np.allclose(on_host, on_device), f"{on_host} != {on_device}"


SQUARE = np.arange(10000, dtype=np.float64).reshape(100, 100)
#: The builder, the inputs, the name of the result and its value before the run.
COMPARED_WITH_THE_HOST = {
    "host_state_and_kernel_in_a_loop": (
        host_state_then_kernel_in_a_loop,
        {"in": np.array([4321.1234]), "A": np.zeros(1)},
        "out",
        np.zeros(1),
    ),
    "control_flow_in_a_kernel": (nested_sdfg, {"inp": np.arange(5.0)}, "out", np.zeros(5)),
    "kernels_and_a_host_recurrence_in_loops": (
        kernel_sdfg,
        {
            "A": SQUARE / 1000.0,
            "B": (SQUARE % 97) / 97.0,
            "C": np.zeros((100, 100)),
            "E": np.arange(100.0, 200.0),
            "TS": np.int32(3),
        },
        "D",
        np.zeros((100, 100)),
    ),
    "host_tasklets_wrapped_in_size1_maps": (
        tasklet_map_wrapper_sdfg,
        {"A": np.arange(16.0).reshape(4, 4) / 10.0, "B": np.zeros((4, 4))},
        "out",
        np.zeros((4, 4)),
    ),
    "fill_from_a_scalar": (scalar_init_sdfg, {"alpha": np.float64(3.5), "A": np.zeros(16)}, "out", np.zeros(16)),
    "fill_from_a_length_one_array": (
        len1_array_init_sdfg,
        {"alpha": np.ones(1), "A": np.zeros(16)},
        "out",
        np.zeros(16),
    ),
    "reduction_into_a_scalar": (reduce_to_scalar_sdfg, {"inp": np.arange(16.0) + 1.0}, "out", np.zeros(1)),
    "single_element_copy": (single_element_copy_sdfg, {"B": np.arange(16.0) + 5.0}, "A", np.arange(16.0)),
}


@pytest.mark.gpu
@pytest.mark.parametrize("program", COMPARED_WITH_THE_HOST)
def test_the_offloaded_program_computes_what_the_host_computes(program: str) -> None:
    build, inputs, result, initial = COMPARED_WITH_THE_HOST[program]
    check_against_the_host(build(), inputs, result, initial)


def device_map_state_sdfg() -> dace.SDFG:
    """Two states with kernels and a host state between them that writes ``B[0]``. The last state writes the rest of
    ``B``."""
    sdfg = dace.SDFG("device_map_states")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)

    first = sdfg.add_state("scale_a", is_start_block=True)
    entry, exit_ = first.add_map("scale", dict(i="0:20"))
    scale = first.add_tasklet("scale", {"x"}, {"y"}, "y = x * 2.0")
    first.add_memlet_path(first.add_read("A"), entry, scale, dst_conn="x", memlet=dace.Memlet("A[i]"))
    first.add_memlet_path(scale, exit_, first.add_write("A"), src_conn="y", memlet=dace.Memlet("A[i]"))

    seed = sdfg.add_state_after(first, "seed_b")
    one = seed.add_tasklet("one", {}, {"y"}, "y = 1.0")
    seed.add_edge(one, "y", seed.add_write("B"), None, dace.Memlet("B[0]"))

    second = sdfg.add_state_after(seed, "fill_b")
    entry, exit_ = second.add_map("fill", dict(i="1:20"))
    fill = second.add_tasklet("fill", {"x"}, {"y"}, "y = x + 1.0")
    second.add_memlet_path(second.add_read("A"), entry, fill, dst_conn="x", memlet=dace.Memlet("A[i]"))
    second.add_memlet_path(fill, exit_, second.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))

    sdfg.fill_scope_connectors()
    sdfg.validate()
    return sdfg


def test_a_device_copy_stays_below_a_host_state_that_writes_the_array():
    sdfg = offloaded(device_map_state_sdfg())

    order = list(sdfg.bfs_nodes())
    labels = [state.label for state in order]
    seeded_at = next(index for index, state in enumerate(order) if state.label == "seed_b")
    copied_at = next(index for index, state in enumerate(order) if writes_container(state, "gpu_B"))
    assert copied_at > seeded_at, f"B was copied to the device before the host wrote it: {labels}"


def read_only_input_sdfg() -> dace.SDFG:
    """The kernel reads ``A`` and writes ``B``. Nothing uses ``C``."""
    sdfg = dace.SDFG("read_only_input")
    sdfg.add_array("A", [20], dace.float64)
    sdfg.add_array("B", [20], dace.float64)
    sdfg.add_array("C", [20], dace.float64)

    state = sdfg.add_state("scale", is_start_block=True)
    entry, exit_ = state.add_map("scale", dict(i="0:20"))
    scale = state.add_tasklet("scale", {"x"}, {"y"}, "y = x * 2.0")
    state.add_memlet_path(state.add_read("A"), entry, scale, dst_conn="x", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(scale, exit_, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[i]"))

    sdfg.fill_scope_connectors()
    sdfg.validate()
    return sdfg


N = dace.symbol("N")


@dace.program
def laplace_program(A: dace.float64[N], T: dace.int64):
    tmp = np.zeros_like(A)
    for _ in range(T):
        for i in dace.map[1 : N - 1]:
            tmp[i] = A[i - 1] - 2 * A[i] + A[i + 1]
        for i in dace.map[1 : N - 1]:
            A[i] = tmp[i - 1] - 2 * tmp[i] + tmp[i + 1]


def test_only_what_a_kernel_writes_is_copied_back_and_only_what_it_uses_is_placed():
    """``A`` is only read, so it needs no copy back. ``C`` is unused, so it gets no twin."""
    sdfg = offloaded(read_only_input_sdfg())

    states = list(sdfg.states())
    labels = [state.label for state in states]
    assert any(writes_container(state, "gpu_A") for state in states), (
        f"the read-only array was not staged onto the device at all: {labels}"
    )
    assert any(writes_container(state, "B") for state in states), f"the written array was not copied back: {labels}"
    assert not any(writes_container(state, "A") for state in states), f"the read-only array was copied back: {labels}"
    assert "gpu_C" not in sdfg.arrays, f"an untouched array was given a device twin: {sorted(sdfg.arrays)}"
    assert sdfg.arrays["C"].storage == dace.StorageType.Default


# Reproducer (never remove): an array that nothing writes was copied back, which wrote to an input (laplace, a01de1e1a3)
def test_a_map_over_a_read_only_container_survives_being_nested():
    """``GPUTransformMap`` nests the map. The nested SDFG cannot write back an array that it only reads."""
    sdfg = laplace_program.to_sdfg()
    matches = list(Optimizer(sdfg).get_pattern_matches(patterns=[GPUTransformMap]))
    assert matches, "no map to offload -- the fixture no longer exercises the transformation"

    for match in matches:
        candidate = deepcopy(sdfg)
        cfg = candidate.cfg_list[match.cfg_id]
        target = cfg.sdfg if not isinstance(cfg, dace.SDFG) else cfg
        graph = cfg.node(match.state_id) if match.state_id >= 0 else cfg
        match._sdfg = target
        match.apply(graph, target)
        candidate.validate()


def view_on_both_sides_sdfg() -> dace.SDFG:
    """``C_view`` is a view of ``C``. A kernel reads it in one state, and host code reads it in the next (npbench
    mandelbrot2)."""
    sdfg = dace.SDFG("view_on_both_sides")
    sdfg.add_array("C", [4, 5], dace.float64)
    sdfg.add_array("out", [20], dace.float64)
    sdfg.add_array("total", [1], dace.float64)
    sdfg.add_view("C_view", [20], dace.float64)

    device = sdfg.add_state("on_the_device", is_start_block=True)
    flat = device.add_access("C_view")
    device.add_edge(device.add_read("C"), None, flat, "views", dace.Memlet("C[0:4, 0:5]"))
    entry, exit_ = device.add_map("scale", dict(i="0:20"))
    scale = device.add_tasklet("scale", {"x"}, {"y"}, "y = x * 2.0")
    device.add_memlet_path(flat, entry, scale, dst_conn="x", memlet=dace.Memlet("C_view[i]"))
    device.add_memlet_path(scale, exit_, device.add_write("out"), src_conn="y", memlet=dace.Memlet("out[i]"))

    host = sdfg.add_state("on_the_host")
    sdfg.add_edge(device, host, dace.InterstateEdge())
    host_flat = host.add_access("C_view")
    host.add_edge(host.add_read("C"), None, host_flat, "views", dace.Memlet("C[0:4, 0:5]"))
    pick = host.add_tasklet("pick", {"x"}, {"y"}, "y = x")
    host.add_edge(host_flat, None, pick, "x", dace.Memlet("C_view[0]"))
    host.add_edge(pick, "y", host.add_write("total"), None, dace.Memlet("total[0]"))

    sdfg.fill_scope_connectors()
    sdfg.validate()
    return sdfg


# Reproducer (never remove): a view was not stored where its container was (npbench mandelbrot2, 7e2b80fce9)
def test_a_view_of_a_staged_container_is_staged_with_it():
    """A view has one storage. A view that kernels and host code read therefore needs a twin."""
    sdfg = offloaded(view_on_both_sides_sdfg())

    views = {name: desc for name, desc in sdfg.arrays.items() if isinstance(desc, dace.data.View)}
    assert len(views) > 1, f"the view was not staged with its container: {sorted(views)}"

    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data not in views:
                continue
            origin = sdutil.get_last_view_node(state, node)
            assert origin is not None, f"{node.data} in {state.label} aliases nothing"
            assert views[node.data].storage == sdfg.arrays[origin.data].storage, (
                f"{node.data} ({views[node.data].storage}) does not live where "
                f"{origin.data} ({sdfg.arrays[origin.data].storage}) does"
            )


def two_arm_branch_sdfg(arms_meet: bool) -> dace.SDFG:
    """A kernel doubles ``A`` into ``t``. A condition on ``t[0]`` then picks one of two kernels that write ``A``.

    With ``arms_meet``, both arms lead to an empty state ``end``. Without it, the program ends after each arm.
    """
    sdfg = dace.SDFG("two_arm_branch_" + ("meeting" if arms_meet else "sinks"))
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("t", [8], dace.float64, transient=True)
    fill = sdfg.add_state("fill", is_start_block=True)
    add_kernel(fill, "double", "0:8", {"inp": "A[i]"}, "out = inp * 2.0", {"out": "t[i]"})
    arms = []
    for label, condition, offset in (("big", "t[0] > 5.0", "1.0"), ("small", "not (t[0] > 5.0)", "-1.0")):
        arm = sdfg.add_state(label)
        add_kernel(arm, label, "0:8", {"inp": "t[i]"}, f"out = inp + {offset}", {"out": "A[i]"})
        sdfg.add_edge(fill, arm, dace.InterstateEdge(condition=condition))
        arms.append(arm)
    if arms_meet:
        end = sdfg.add_state("end")
        for arm in arms:
            sdfg.add_edge(arm, end, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


def exits_not_writing_after(sdfg: dace.SDFG, block: ControlFlowBlock, name: str) -> list:
    """The paths through ``sdfg`` on which no state writes ``name`` after ``block``."""
    stale = []
    for sink in sdfg.sink_nodes():
        for path in nx.all_simple_paths(sdfg.nx, sdfg.start_block, sink):
            later = path[path.index(block) + 1 :]
            if not any(isinstance(step, dace.SDFGState) and writes_container(step, name) for step in later):
                stale.append([step.label for step in path])
    return stale


ARMS_MEET = [False, True]


@pytest.mark.parametrize("arms_meet", ARMS_MEET, ids=["arms_are_sinks", "arms_meet_in_an_end_state"])
def test_every_exit_of_a_device_branch_copies_the_written_array_back(arms_meet: bool) -> None:
    """Both arms write ``A`` on the device."""
    sdfg = offloaded(two_arm_branch_sdfg(arms_meet))

    labels = [state.label for state in sdfg.states()]
    arms = [state for state in sdfg.states() if state.label in ("big", "small")]
    assert len(arms) == 2 and all(kernels_of(arm) for arm in arms), f"an arm was not offloaded: {labels}"
    branch = next(block for block in sdfg.nodes() if isinstance(block, ConditionalBlock))
    stale_exits = exits_not_writing_after(sdfg, branch, "A")
    assert not stale_exits, f"these exits never copy A back to the host after the branch: {stale_exits}"
    assert all(state.nodes() for state in sdfg.states() if state.label.startswith("copy_")), f"an empty copy: {labels}"


def host_only_two_arm_branch_sdfg() -> dace.SDFG:
    """A condition on ``A[0]`` picks one of two host tasklets that write ``A[0]``. The program ends after each arm."""
    sdfg = dace.SDFG("host_only_two_arm_branch")
    sdfg.add_array("A", [4], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    for label, condition, value in (("big", "A[0] > 5.0", "1.0"), ("small", "not (A[0] > 5.0)", "-1.0")):
        arm = sdfg.add_state(label)
        write = arm.add_tasklet(label, {}, {"y"}, f"y = {value}")
        arm.add_edge(write, "y", arm.add_write("A"), None, dace.Memlet("A[0]"))
        sdfg.add_edge(fill, arm, dace.InterstateEdge(condition=condition))
    sdfg.validate()
    return sdfg


def test_a_host_only_branch_gets_no_blocks_from_offloading() -> None:
    """The program has no kernel, so the pass adds no copy."""
    sdfg = host_only_two_arm_branch_sdfg()
    raised = deepcopy(sdfg)
    ControlFlowRaising().apply_pass(raised, {})

    offloaded(sdfg)

    assert sorted(block.label for block in sdfg.all_control_flow_blocks(recursive=True)) == sorted(
        block.label for block in raised.all_control_flow_blocks(recursive=True)
    )


def early_return_sdfg(return_after_arm: bool) -> dace.SDFG:
    """A kernel doubles ``A`` into ``A`` and ``t``. If ``t[0] > 5``, the program returns. Otherwise a kernel computes
    ``A = t - 1``.

    With ``return_after_arm``, the kernel ``big`` computes ``A = t + 1`` before the return.
    """
    sdfg = dace.SDFG("early_return_" + ("after_arm" if return_after_arm else "direct"))
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("t", [8], dace.float64, transient=True)
    fill = sdfg.add_state("fill", is_start_block=True)
    add_kernel(
        fill,
        "double",
        "0:8",
        {"inp": "A[i]"},
        "out_a = inp * 2.0\nout_t = inp * 2.0",
        {"out_a": "A[i]", "out_t": "t[i]"},
    )
    early = sdfg.add_return("early")
    big_condition = dace.InterstateEdge(condition="t[0] > 5.0")
    if return_after_arm:
        big = sdfg.add_state("big")
        add_kernel(big, "big", "0:8", {"inp": "t[i]"}, "out = inp + 1.0", {"out": "A[i]"})
        sdfg.add_edge(fill, big, big_condition)
        sdfg.add_edge(big, early, dace.InterstateEdge())
    else:
        sdfg.add_edge(fill, early, big_condition)
    small = sdfg.add_state("small")
    add_kernel(small, "small", "0:8", {"inp": "t[i]"}, "out = inp - 1.0", {"out": "A[i]"})
    sdfg.add_edge(fill, small, dace.InterstateEdge(condition="not (t[0] > 5.0)"))
    sdfg.validate()
    return sdfg


RETURN_AFTER_ARM = [True, False]


@pytest.mark.parametrize("return_after_arm", RETURN_AFTER_ARM)
def test_an_early_return_copies_the_result_back_first(return_after_arm: bool) -> None:
    sdfg = offloaded(early_return_sdfg(return_after_arm))
    returns = [block for block in sdfg.all_control_flow_blocks() if isinstance(block, ReturnBlock)]
    assert returns
    for block in returns:
        (before,) = block.parent_graph.predecessors(block)
        assert ("gpu_A", "A") in [copy[:2] for copy in copies(before)], before.label
    with cuda_backend():
        assert sdfg.generate_code()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "build, argument, want",
    [
        (two_arm_branch_sdfg, False, 7.0),
        (two_arm_branch_sdfg, True, 7.0),
        (early_return_sdfg, False, 6.0),
        (early_return_sdfg, True, 7.0),
    ],
)
def test_a_branch_on_a_device_value_computes_both_ways(
    build: Callable[[bool], dace.SDFG], argument: bool, want: float
) -> None:
    """3.0 becomes 6.0 and passes the test, where ``big`` adds 1. 0.5 becomes 1.0, and ``small`` makes it 0.0."""
    compiled = offloaded(build(argument)).compile()
    for start, result in ((3.0, want), (0.5, 0.0)):
        a = np.full(8, start)
        compiled(A=a)
        np.testing.assert_array_equal(a, np.full(8, result))


def branch_into_a_sibling_arm_sdfg() -> dace.SDFG:
    """A branch on ``n`` with three arms. The first arm can jump into the third, which no ``ConditionalBlock`` can
    express."""
    sdfg = dace.SDFG("branch_into_a_sibling_arm")
    sdfg.add_symbol("n", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    first, second, third, end = (sdfg.add_state(label) for label in ("first", "second", "third", "end"))
    sdfg.add_edge(start, first, dace.InterstateEdge(condition="n > 1"))
    sdfg.add_edge(start, second, dace.InterstateEdge(condition="n == 1"))
    sdfg.add_edge(start, third, dace.InterstateEdge(condition="n < 1"))
    sdfg.add_edge(first, third, dace.InterstateEdge(condition="n > 5"))
    sdfg.add_edge(first, end, dace.InterstateEdge(condition="n <= 5"))
    sdfg.add_edge(second, end, dace.InterstateEdge())
    sdfg.add_edge(third, end, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


def test_offloading_refuses_control_flow_that_raising_leaves_unstructured() -> None:
    sut = branch_into_a_sibling_arm_sdfg()

    with pytest.raises(NotImplementedError, match=r"offloading requires structured control flow.*'start'"):
        ppl.Pipeline([OffloadToGPU()]).apply_pass(sut, {})


def test_a_block_that_leaves_through_one_conditional_edge_is_refused() -> None:
    """Runs the pass alone, because the pipeline would first raise the control flow."""
    sdfg = dace.SDFG("one_conditional_edge")
    sdfg.add_symbol("n", dace.int64)
    start = sdfg.add_state("start", is_start_block=True)
    sdfg.add_edge(start, sdfg.add_state("end"), dace.InterstateEdge(condition="n > 0"))
    with pytest.raises(NotImplementedError, match=r"structured control flow.*'start'"):
        PrepareForOffloading().apply_pass(sdfg, {})


if __name__ == "__main__":
    test_a_device_copy_stays_below_a_host_state_that_writes_the_array()
    test_only_what_a_kernel_writes_is_copied_back_and_only_what_it_uses_is_placed()
    test_a_map_over_a_read_only_container_survives_being_nested()
    test_a_view_of_a_staged_container_is_staged_with_it()
    for arms_meet in ARMS_MEET:
        test_every_exit_of_a_device_branch_copies_the_written_array_back(arms_meet)
    test_a_host_only_branch_gets_no_blocks_from_offloading()
    for return_after_arm in RETURN_AFTER_ARM:
        test_an_early_return_copies_the_result_back_first(return_after_arm)
    test_offloading_refuses_control_flow_that_raising_leaves_unstructured()
    test_a_block_that_leaves_through_one_conditional_edge_is_refused()
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        for name in COMPARED_WITH_THE_HOST:
            test_the_offloaded_program_computes_what_the_host_computes(name)
        for argument in (False, True):
            test_a_branch_on_a_device_value_computes_both_ways(two_arm_branch_sdfg, argument, 7.0)
            test_a_branch_on_a_device_value_computes_both_ways(early_return_sdfg, argument, 7.0 if argument else 6.0)
