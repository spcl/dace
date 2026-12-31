# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.

import sys
from copy import deepcopy

import networkx as nx
import numpy as np
import pytest
from shared_graphs import copies, cuda_backend

import dace
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, LoopRegion, ReturnBlock
from dace.transformation import pass_pipeline as ppl
from dace.transformation.dataflow import GPUTransformMap
from dace.transformation.optimizer import Optimizer
from dace.transformation.passes.offloading import OffloadToGPU, PrepareForOffloading
from dace.transformation.passes.simplification.control_flow_raising import ControlFlowRaising

# SDFGs for Tests


def host_state_then_kernel_in_a_loop() -> dace.SDFG:
    """``for i in range(4): A = in + 1; out = 2 * A`` with arrays of one element, the first on the host, the second in a
    kernel."""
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
        A[0] = alpha  # - 1.0
        A[2] = alpha  # + 1.0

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


# OFFLOADING TESTS


# helper
def run_numerical_offloading_test(sdfg, param_dict: dict, result_array1, result_array2, result_name="out"):
    # note: all parameters can be modified by this function
    # deepcopy before passing if previous state needs to be retained
    sdfg.validate()

    # compile and run sdfg without offloading (all on CPU)
    input1 = deepcopy(param_dict)
    input1[result_name] = result_array1
    sdfg(**input1)

    # offload sdfg (in place)
    ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})
    sdfg.validate()

    # compile and run offloaded sdfg (part may be on GPU, necessary copies were added)
    sdfg._recompile = True
    input2 = param_dict
    input2[result_name] = result_array2

    sdfg(**input2)

    # assert the results are equal
    assert np.allclose(result_array1, result_array2), f"{result_array1} != {result_array2}"


@pytest.mark.gpu
def test_a_host_state_and_a_kernel_in_a_loop_compute_what_the_host_computes():
    inputs = {"in": np.array([4321.1234]), "A": np.zeros(1)}
    run_numerical_offloading_test(host_state_then_kernel_in_a_loop(), inputs, np.zeros(1), np.zeros(1))


@pytest.mark.gpu
def test_control_flow_in_a_kernel_computes_what_the_host_computes():
    sdfg = nested_sdfg()

    orig_output = np.zeros(5, dtype=np.float64)
    new_output = np.zeros(5, dtype=np.float64)
    run_numerical_offloading_test(
        sdfg,
        {"inp": np.arange(5, dtype=np.float64)},
        orig_output,
        new_output,
    )


@pytest.mark.gpu
def test_kernels_and_a_host_recurrence_in_loops_compute_what_the_host_computes():
    sdfg = kernel_sdfg()
    orig_output = np.zeros((100, 100), dtype=np.float64)
    new_output = np.zeros((100, 100), dtype=np.float64)

    A = np.arange(10000, dtype=np.float64).reshape(100, 100) / 1000.0
    B = (np.arange(10000, dtype=np.float64).reshape(100, 100) % 97) / 97.0
    C = np.zeros((100, 100), dtype=np.float64)
    E = np.arange(100, 200, dtype=np.float64)

    run_numerical_offloading_test(
        sdfg,
        {
            "A": A,
            "B": B,
            "C": C,
            "E": E,
            "TS": np.int32(3),
        },
        orig_output,
        new_output,
        result_name="D",
    )


@pytest.mark.gpu
def test_host_tasklets_wrapped_in_size1_maps_compute_what_the_host_computes():
    inputs = {"A": np.arange(16, dtype=np.float64).reshape(4, 4) / 10.0, "B": np.zeros((4, 4))}
    run_numerical_offloading_test(tasklet_map_wrapper_sdfg(), inputs, np.zeros((4, 4)), np.zeros((4, 4)))


@pytest.mark.gpu
@pytest.mark.parametrize("length_one_array", [False, True])
def test_a_fill_from_a_single_element_computes_what_the_host_computes(length_one_array):
    sdfg = len1_array_init_sdfg() if length_one_array else scalar_init_sdfg()

    alpha = np.ones(1, dtype=np.float64) if length_one_array else np.float64(3.5)
    A = np.zeros(16, dtype=np.float64)
    orig_out = np.zeros(16, dtype=np.float64)
    new_out = np.zeros(16, dtype=np.float64)
    run_numerical_offloading_test(sdfg, {"alpha": alpha, "A": A}, orig_out, new_out)


@pytest.mark.gpu
def test_a_reduction_into_a_scalar_computes_what_the_host_computes():
    inputs = {"inp": np.arange(16, dtype=np.float64) + 1.0}
    run_numerical_offloading_test(reduce_to_scalar_sdfg(), inputs, np.zeros(1), np.zeros(1))


@pytest.mark.gpu
def test_a_single_element_copy_computes_what_the_host_computes():
    sdfg = single_element_copy_sdfg()
    A = np.arange(16, dtype=np.float64)
    run_numerical_offloading_test(sdfg, {"B": A + 5.0}, A, A.copy(), result_name="A")


def device_map_state_sdfg() -> dace.SDFG:
    """Two device states and a host state between them that writes ``B[0]``. The last one writes the rest of ``B``."""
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


def states_in_execution_order(sdfg: dace.SDFG) -> list:
    return list(nx.topological_sort(sdfg.nx))


def holds_device_map(state: dace.SDFGState) -> bool:
    return any(
        isinstance(node, nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device for node in state.nodes()
    )


def writes_container(state: dace.SDFGState, name: str) -> bool:
    return any(node.data == name and state.in_degree(node) > 0 for node in state.data_nodes())


def test_a_device_copy_stays_below_a_host_state_that_writes_the_array():
    sdfg = device_map_state_sdfg()
    ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})

    order = states_in_execution_order(sdfg)
    labels = [state.label for state in order]
    seeded_at = next(index for index, state in enumerate(order) if state.label == "seed_b")
    copied_at = next(index for index, state in enumerate(order) if writes_container(state, "gpu_B"))
    assert copied_at > seeded_at, f"B was copied to the device before the host wrote it: {labels}"


def read_only_input_sdfg() -> dace.SDFG:
    """``A`` is read and never written, ``B`` is written, ``C`` is untouched and must not be placed anywhere."""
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
    """Only a container something wrote is restored: a twin is staged on the other side, so the home copy goes stale
    only once something writes the twin, and restoring a read-only one writes through an input-only connector.
    """
    sdfg = read_only_input_sdfg()
    ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})

    states = list(sdfg.states())
    labels = [state.label for state in states]
    assert any(writes_container(state, "gpu_A") for state in states), (
        f"the read-only array was not staged onto the device at all: {labels}"
    )
    assert any(writes_container(state, "B") for state in states), f"the written array was not copied back: {labels}"
    assert not any(writes_container(state, "A") for state in states), f"the read-only array was copied back: {labels}"
    assert "gpu_C" not in sdfg.arrays, f"an untouched array was given a device twin: {sorted(sdfg.arrays)}"
    assert sdfg.arrays["C"].storage == dace.StorageType.Default


# Reproducer (never remove): the copy back of an array that nothing writes wrote through an input (laplace, a01de1e1a3)
def test_a_map_over_a_read_only_container_survives_being_nested():
    """``GPUTransformMap`` nests one map and offloads it, so each container reaches it one-way: laplace's maps each
    hold one container they never write, and copying it back would write through an input-only connector.
    """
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
    """``C_view`` aliases ``C``, and the two are read on different sides of the machine (npbench mandelbrot2)."""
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


# Reproducer (never remove): a view stayed on the side that its container left (npbench mandelbrot2, 7e2b80fce9)
def test_a_view_of_a_staged_container_is_staged_with_it():
    """A view follows the container it aliases onto whichever side that container was staged to: one descriptor
    carries one storage, so a view read from a kernel and from host code needs a twin per side.
    """
    sdfg = view_on_both_sides_sdfg()
    ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})
    sdfg.validate()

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
    """A device map doubles ``A`` into ``t``, and a condition on ``t[0]`` picks one of two device maps writing ``A``.

    With ``arms_meet`` both arms flow into an empty ``end`` state; without it each arm is a sink of
    the control flow, so the program has two exits.
    """
    sdfg = dace.SDFG("two_arm_branch_" + ("meeting" if arms_meet else "sinks"))
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("t", [8], dace.float64, transient=True)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet(
        "double",
        dict(i="0:8"),
        {"inp": dace.Memlet("A[i]")},
        "out = inp * 2.0",
        {"out": dace.Memlet("t[i]")},
        external_edges=True,
    )
    arms = []
    for label, condition, offset in (("big", "t[0] > 5.0", "1.0"), ("small", "not (t[0] > 5.0)", "-1.0")):
        arm = sdfg.add_state(label)
        arm.add_mapped_tasklet(
            label,
            dict(i="0:8"),
            {"inp": dace.Memlet("t[i]")},
            f"out = inp + {offset}",
            {"out": dace.Memlet("A[i]")},
            external_edges=True,
        )
        sdfg.add_edge(fill, arm, dace.InterstateEdge(condition=condition))
        arms.append(arm)
    if arms_meet:
        end = sdfg.add_state("end")
        for arm in arms:
            sdfg.add_edge(arm, end, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


def exits_not_writing_after(sdfg: dace.SDFG, block: ControlFlowBlock, name: str) -> list:
    """The top-level ways out of ``sdfg`` on which no state writes ``name`` after ``block``."""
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
    """Both arms write ``A`` on the device, so every way out of the program copies ``A`` back after the branch."""
    sdfg = two_arm_branch_sdfg(arms_meet)
    ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})

    labels = [state.label for state in sdfg.states()]
    arms = [state for state in sdfg.states() if state.label in ("big", "small")]
    assert len(arms) == 2 and all(holds_device_map(arm) for arm in arms), f"an arm was not offloaded: {labels}"
    branch = next(block for block in sdfg.nodes() if isinstance(block, ConditionalBlock))
    stale_exits = exits_not_writing_after(sdfg, branch, "A")
    assert not stale_exits, f"these exits never copy A back to the host after the branch: {stale_exits}"
    assert all(state.nodes() for state in sdfg.states() if state.label.startswith("copy_")), f"an empty copy: {labels}"


@pytest.mark.gpu
@pytest.mark.parametrize("arms_meet", ARMS_MEET, ids=["arms_are_sinks", "arms_meet_in_an_end_state"])
def test_a_device_branch_returns_the_result_of_the_arm_it_took(arms_meet: bool) -> None:
    """3.0 doubles to 6.0 and takes ``big`` (+1 -> 7.0); 0.5 doubles to 1.0 and takes ``small`` (-1 -> 0.0)."""
    sdfg = two_arm_branch_sdfg(arms_meet)
    ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})
    sdfg.validate()
    compiled = sdfg.compile()

    took_big = np.full(8, 3.0)
    compiled(A=took_big)
    took_small = np.full(8, 0.5)
    compiled(A=took_small)

    np.testing.assert_array_equal(took_big, np.full(8, 7.0))
    np.testing.assert_array_equal(took_small, np.full(8, 0.0))


def host_only_two_arm_branch_sdfg() -> dace.SDFG:
    """A condition on ``A[0]`` picks one of two host tasklets writing ``A[0]``; each arm is a sink."""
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
    """Nothing lives on the device, so the pass adds no copy to the raised branch."""
    sdfg = host_only_two_arm_branch_sdfg()
    raised = deepcopy(sdfg)
    ControlFlowRaising().apply_pass(raised, {})

    ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})

    assert sorted(block.label for block in sdfg.all_control_flow_blocks(recursive=True)) == sorted(
        block.label for block in raised.all_control_flow_blocks(recursive=True)
    )


def early_return_sdfg(return_after_arm: bool) -> dace.SDFG:
    """A device map doubles ``A`` into ``A`` and ``t``; if ``t[0] > 5`` the program returns early, else ``small`` runs.

    With ``return_after_arm`` a device map ``big`` adds 1 to ``A`` before the return; without it the
    condition jumps straight to the return. ``small`` subtracts 1 from ``A`` and falls through to the end.
    """
    sdfg = dace.SDFG("early_return_" + ("after_arm" if return_after_arm else "direct"))
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("t", [8], dace.float64, transient=True)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet(
        "double",
        dict(i="0:8"),
        {"inp": dace.Memlet("A[i]")},
        "out_a = inp * 2.0\nout_t = inp * 2.0",
        {"out_a": dace.Memlet("A[i]"), "out_t": dace.Memlet("t[i]")},
        external_edges=True,
    )
    early = sdfg.add_return("early")
    big_condition = dace.InterstateEdge(condition="t[0] > 5.0")
    if return_after_arm:
        big = sdfg.add_state("big")
        big.add_mapped_tasklet(
            "big",
            dict(i="0:8"),
            {"inp": dace.Memlet("t[i]")},
            "out = inp + 1.0",
            {"out": dace.Memlet("A[i]")},
            external_edges=True,
        )
        sdfg.add_edge(fill, big, big_condition)
        sdfg.add_edge(big, early, dace.InterstateEdge())
    else:
        sdfg.add_edge(fill, early, big_condition)
    small = sdfg.add_state("small")
    small.add_mapped_tasklet(
        "small",
        dict(i="0:8"),
        {"inp": dace.Memlet("t[i]")},
        "out = inp - 1.0",
        {"out": dace.Memlet("A[i]")},
        external_edges=True,
    )
    sdfg.add_edge(fill, small, dace.InterstateEdge(condition="not (t[0] > 5.0)"))
    sdfg.validate()
    return sdfg


RETURN_AFTER_ARM = [True, False]


@pytest.mark.parametrize("return_after_arm", RETURN_AFTER_ARM)
def test_an_early_return_copies_the_result_back_first(return_after_arm: bool) -> None:
    sdfg = early_return_sdfg(return_after_arm)
    ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})
    returns = [block for block in sdfg.all_control_flow_blocks() if isinstance(block, ReturnBlock)]
    assert returns
    for block in returns:
        (before,) = block.parent_graph.predecessors(block)
        assert ("gpu_A", "A") in [copy[:2] for copy in copies(before)], before.label
    with cuda_backend():
        assert sdfg.generate_code()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "return_after_arm", RETURN_AFTER_ARM, ids=["return_after_a_device_arm", "return_on_the_branch"]
)
def test_an_early_return_hands_back_the_device_result(return_after_arm: bool) -> None:
    """3.0 doubles to 6.0 and returns (+1 -> 7.0 after ``big``); 0.5 doubles to 1.0 and takes ``small`` (-1 -> 0.0)."""
    sdfg = early_return_sdfg(return_after_arm)
    ppl.Pipeline([OffloadToGPU()]).apply_pass(sdfg, {})
    sdfg.validate()
    compiled = sdfg.compile()

    returned = np.full(8, 3.0)
    compiled(A=returned)
    fell_through = np.full(8, 0.5)
    compiled(A=fell_through)

    np.testing.assert_array_equal(returned, np.full(8, 7.0 if return_after_arm else 6.0))
    np.testing.assert_array_equal(fell_through, np.full(8, 0.0))


def branch_into_a_sibling_arm_sdfg() -> dace.SDFG:
    """A three-way branch on ``n`` whose first arm can jump into the third arm, which no ConditionalBlock expresses."""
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
    """The pass on its own: the pipeline raises the control flow first."""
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
        test_a_host_state_and_a_kernel_in_a_loop_compute_what_the_host_computes()
        test_control_flow_in_a_kernel_computes_what_the_host_computes()
        test_kernels_and_a_host_recurrence_in_loops_compute_what_the_host_computes()
        test_host_tasklets_wrapped_in_size1_maps_compute_what_the_host_computes()
        for length_one_array in (False, True):
            test_a_fill_from_a_single_element_computes_what_the_host_computes(length_one_array)
        test_a_reduction_into_a_scalar_computes_what_the_host_computes()
        test_a_single_element_copy_computes_what_the_host_computes()
        for arms_meet in ARMS_MEET:
            test_a_device_branch_returns_the_result_of_the_arm_it_took(arms_meet)
        for return_after_arm in RETURN_AFTER_ARM:
            test_an_early_return_hands_back_the_device_result(return_after_arm)
