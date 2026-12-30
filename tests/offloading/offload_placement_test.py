# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Where ``OffloadToAccelerator`` places data and copies: one graph per defect, plus its numeric companion."""

import sys

import numpy as np
import pytest
from shared_graphs import copies

import dace
from dace import data, dtypes
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion, ReturnBlock
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading import OffloadToAccelerator
from dace.transformation.passes.offloading import offloading_helpers as helpers

#: Extent of the ordering-edge graph.
LENGTH = 16


def host_tasklet_behind_an_interstate_read() -> dace.SDFG:
    """A device map over ``A``, then a state whose HOST tasklet writes ``A[0]``, behind an interstate edge reading ``C``."""
    sdfg = dace.SDFG("host_tasklet_behind_an_interstate_read")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_array("C", [256], dace.int64)
    first = sdfg.add_state("device_work")
    first.add_mapped_tasklet(
        "scale",
        {"i": "0:256"},
        {"inp": dace.Memlet("A[i]")},
        "out = inp * 2.0",
        {"out": dace.Memlet("A[i]")},
        external_edges=True,
    )
    second = sdfg.add_state("host_work")
    tasklet = second.add_tasklet("bump", {"inp": None}, {"out": None}, "out = inp + 1.0")
    second.add_edge(second.add_read("A"), None, tasklet, "inp", dace.Memlet("A[0]"))
    second.add_edge(tasklet, "out", second.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.add_edge(first, second, dace.InterstateEdge(assignments={"k": "C[0]"}))
    sdfg.validate()
    return sdfg


def test_an_interstate_read_does_not_hand_the_next_state_the_device_name():
    """A host tasklet behind an interstate read keeps writing the host array (tsvc ``s315``)."""
    sdfg = host_tasklet_behind_an_interstate_read()
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    sdfg.validate()
    host_state = next(state for state in sdfg.states() if state.label == "host_work")
    written = {edge.data.data for edge in host_state.edges() if not edge.data.is_empty()}
    assert not [name for name in written if sdfg.arrays[name].storage == dtypes.StorageType.GPU_Global], (
        f"host tasklet left holding a device container: {written}"
    )


def two_host_tasklets_beside_a_kernel_then_an_interstate_read() -> dace.SDFG:
    """Two unconnected host tasklets get two size-1 wrappers that fuse; the next edge reads ``B[0]``."""
    sdfg = dace.SDFG("two_host_tasklets_beside_a_kernel_then_an_interstate_read")
    for name, size in (("A", 16), ("B", 16), ("C", 1), ("D", 1), ("E", 16)):
        sdfg.add_array(name, [size], dace.float64)
    mixed = sdfg.add_state("mixed", is_start_block=True)
    mixed.add_mapped_tasklet(
        "double",
        {"i": "0:16"},
        {"inp": dace.Memlet("A[i]")},
        "out = inp * 2.0",
        {"out": dace.Memlet("B[i]")},
        external_edges=True,
    )
    for label, index, target, offset in (("first", 0, "C", 1.0), ("second", 1, "D", 2.0)):
        tasklet = mixed.add_tasklet(label, {"inp"}, {"out"}, f"out = inp + {offset}")
        mixed.add_edge(mixed.add_read("A"), None, tasklet, "inp", dace.Memlet(f"A[{index}]"))
        mixed.add_edge(tasklet, "out", mixed.add_write(target), None, dace.Memlet(f"{target}[0]"))
    after = sdfg.add_state("after")
    after.add_mapped_tasklet(
        "shift",
        {"i": "0:16"},
        {"inp": dace.Memlet("B[i]")},
        "out = inp + k",
        {"out": dace.Memlet("E[i]")},
        external_edges=True,
    )
    sdfg.add_edge(mixed, after, dace.InterstateEdge(assignments={"k": "B[0]"}))
    sdfg.validate()
    # What ``apply_gpu_storage`` does to a signature; the edge reads device memory until copies exist.
    for desc in sdfg.arrays.values():
        desc.storage = dtypes.StorageType.GPU_Global
    return sdfg


def test_fusing_the_wrappers_does_not_validate_before_the_copies_exist():
    """CloudSC's ``pap``: the wrapper fusion validated a graph whose interstate edge still read ``B``."""
    sdfg = two_host_tasklets_beside_a_kernel_then_an_interstate_read()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()

    mixed = next(state for state in sdfg.states() if state.label == "mixed")
    scopes = mixed.scope_dict()
    wrappers = {
        scopes[node]
        for node in mixed.nodes()
        if isinstance(node, dace.nodes.Tasklet) and node.label in ("first", "second")
    }
    assert len(wrappers) == 1, f"the two size-1 wrappers were not fused: {wrappers}"
    assert next(iter(wrappers)).map.schedule == dtypes.ScheduleType.GPU_Device
    edge = next(edge for edge in sdfg.all_interstate_edges() if edge.dst.label == "after")
    assert set(edge.data.used_arrays(sdfg.arrays)) == {"host_B"}, edge.data.assignments


@pytest.mark.gpu
def test_the_fused_wrappers_compute_what_the_host_tasklets_computed():
    import cupy  # GPU-only dependency; a CPU collection of this file must not need it

    sdfg = two_host_tasklets_beside_a_kernel_then_an_interstate_read()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    host_a = np.random.default_rng(7).random(16)
    arrays = {
        "A": cupy.asarray(host_a),
        "B": cupy.zeros(16),
        "C": cupy.zeros(1),
        "D": cupy.zeros(1),
        "E": cupy.zeros(16),
    }
    sdfg(**arrays)
    assert np.allclose(arrays["B"].get(), host_a * 2.0)
    assert np.allclose(arrays["C"].get(), [host_a[0] + 1.0])
    assert np.allclose(arrays["D"].get(), [host_a[1] + 2.0])
    assert np.allclose(arrays["E"].get(), host_a * 2.0 + host_a[0] * 2.0)


def fallback_arm_first_then_an_interstate_read() -> dace.SDFG:
    """A guard whose first arm is a host loop and whose second is a kernel, then an edge reading ``A[0]``; nothing before the edge touches ``A``."""
    sdfg = dace.SDFG("fallback_arm_first_then_an_interstate_read")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", [4], dace.int64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("B", [16], dace.float64, storage=dtypes.StorageType.GPU_Global)
    start = sdfg.add_state("start", is_start_block=True)

    dispatch = ConditionalBlock("dispatch")
    fallback = ControlFlowRegion("fallback", sdfg=sdfg)
    loop = LoopRegion("seq", "i < 16", "i", "i = 0", "i = i + 1")
    fallback.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    bump = body.add_tasklet("bump", {"inp": None}, {"out": None}, "out = inp + 1.0")
    body.add_edge(body.add_read("B"), None, bump, "inp", dace.Memlet("B[i]"))
    body.add_edge(bump, "out", body.add_write("B"), None, dace.Memlet("B[i]"))
    dispatch.add_branch(dace.properties.CodeBlock("N < 4"), fallback)
    parallel = ControlFlowRegion("parallel", sdfg=sdfg)
    parallel.add_state("par", is_start_block=True).add_mapped_tasklet(
        "bump_all",
        {"i": "0:16"},
        {"inp": dace.Memlet("B[i]")},
        "out = inp + 1.0",
        {"out": dace.Memlet("B[i]")},
        external_edges=True,
    )
    dispatch.add_branch(None, parallel)
    sdfg.add_node(dispatch)
    sdfg.add_edge(start, dispatch, dace.InterstateEdge())

    between = sdfg.add_state("between")
    between.add_mapped_tasklet(
        "double",
        {"i": "0:16"},
        {"inp": dace.Memlet("B[i]")},
        "out = inp * 2.0",
        {"out": dace.Memlet("B[i]")},
        external_edges=True,
    )
    sdfg.add_edge(dispatch, between, dace.InterstateEdge())
    after = sdfg.add_state("after")
    after.add_mapped_tasklet(
        "shift",
        {"i": "0:16"},
        {"inp": dace.Memlet("B[i]")},
        "out = inp + k",
        {"out": dace.Memlet("B[i]")},
        external_edges=True,
    )
    sdfg.add_edge(between, after, dace.InterstateEdge(assignments={"k": "A[0]"}))
    return sdfg


def test_a_join_hands_on_the_locations_its_later_arm_carries():
    """The edge after a conditional reads ``A`` where the later arm left it, and the copy for that read exists (QE vexx_k)."""
    sdfg = fallback_arm_first_then_an_interstate_read()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()

    edge = next(edge for edge in sdfg.all_interstate_edges() if edge.dst.label == "after")
    assert set(edge.data.used_arrays(sdfg.arrays)) == {"host_A"}, edge.data.assignments
    assert copy_blocks_for(sdfg, "A") == ["copy_A_to_host"], "the host read needs exactly one copy of A"


@pytest.mark.gpu
def test_a_join_hands_on_the_locations_its_later_arm_carries_and_computes():
    import cupy  # GPU-only dependency; a CPU collection of this file must not need it

    b = np.arange(16, dtype=np.float64)
    sdfg = fallback_arm_first_then_an_interstate_read()
    sdfg.apply_gpu_transformations()
    compiled = sdfg.compile()
    for n in (2, 8):  # both arms of the guard
        arrays = {"A": cupy.asarray([5, 0, 0, 0]), "B": cupy.asarray(b)}
        compiled(**arrays, N=n)
        np.testing.assert_array_equal(arrays["B"].get(), (b + 1.0) * 2.0 + 5.0)


def free_computation_with_a_reading_and_a_sourceless_tasklet() -> dace.SDFG:
    """One state holding a device map and a free region with two roots feeding ``combine``: ``scale`` reads an array,
    ``seed`` reads nothing, so only an ordering edge can put it under the wrapper's entry (tsvc ``s252``).
    """
    sdfg = dace.SDFG("free_computation_with_a_reading_and_a_sourceless_tasklet")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_array("B", [256], dace.float64)
    sdfg.add_scalar("half", dace.float64, transient=True)
    sdfg.add_scalar("bias", dace.float64, transient=True)
    state = sdfg.add_state("mixed")

    state.add_mapped_tasklet(
        "device",
        {"i": "0:256"},
        {"inp": dace.Memlet("A[i]")},
        "out = inp * 2.0",
        {"out": dace.Memlet("B[i]")},
        external_edges=True,
    )

    scale = state.add_tasklet("scale", {"inp": None}, {"out": None}, "out = inp * 0.5")
    half = state.add_access("half")
    state.add_edge(state.add_read("A"), None, scale, "inp", dace.Memlet("A[0]"))
    state.add_edge(scale, "out", half, None, dace.Memlet("half[0]"))

    seed = state.add_tasklet("seed", {}, {"out": None}, "out = 1.0")
    bias = state.add_access("bias")
    state.add_edge(seed, "out", bias, None, dace.Memlet("bias[0]"))

    combine = state.add_tasklet("combine", {"lhs": None, "rhs": None}, {"out": None}, "out = lhs + rhs")
    state.add_edge(half, None, combine, "lhs", dace.Memlet("half[0]"))
    state.add_edge(bias, None, combine, "rhs", dace.Memlet("bias[0]"))
    state.add_edge(combine, "out", state.add_write("B"), None, dace.Memlet("B[0]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the copy-in after a host state kept that state out of a persistent kernel
# (gpu_scalar_execution_context_test, a49b491103)
@pytest.mark.parametrize("branch_first", [False, True])
def test_the_first_copy_of_an_argument_stands_at_the_entry(branch_first):
    """Not in front of a branch, which may return."""
    sdfg = dace.SDFG("first_copy")
    sdfg.add_array("A", [LENGTH], dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    sdfg.add_symbol("c", dace.int64)
    init = sdfg.add_state(is_start_block=True)
    init.add_edge(init.add_tasklet("init", {}, {"o"}, "o = 12.3"), "o", init.add_write("t"), None, dace.Memlet("t[0]"))
    before = init
    if branch_first:
        before = ConditionalBlock("branch")
        arm = ControlFlowRegion("arm", sdfg=sdfg)
        sdfg.add_node(before)
        sdfg.add_edge(init, before, dace.InterstateEdge())
        before.add_branch(CodeBlock("c > 0"), arm)
        arm.add_node(ReturnBlock("leave"), is_start_block=True)
    kernel = sdfg.add_state("kernel")
    sdfg.add_edge(before, kernel, dace.InterstateEdge())
    ends = {"a": dace.Memlet("A[i]"), "s": dace.Memlet("t[0]")}, "o = a + s", {"o": dace.Memlet("A[i]")}
    kernel.add_mapped_tasklet("add", {"i": f"0:{LENGTH}"}, *ends, external_edges=True)
    sdfg.validate()
    sdfg.apply_gpu_transformations(simplify=False)
    assert sdfg.start_block.label.startswith("copy_A_") != branch_first, sdfg.start_block.label


def test_the_host_tasklets_that_touch_an_array_beside_a_kernel_are_wrapped():
    """``seed`` touches no array: it stays on the host, and the wrapper of ``combine`` takes its scalar by value."""
    sdfg = free_computation_with_a_reading_and_a_sourceless_tasklet()
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    sdfg.validate()
    wrapped = {
        node.label: state.entry_node(node) is not None
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, dace.sdfg.nodes.Tasklet)
    }
    assert wrapped["scale"] and wrapped["combine"] and not wrapped["seed"], wrapped


ROWS = dace.symbol("ROWS")


@dace.program
def copy_into_a_host_recurrence(x: dace.float64[ROWS], flag: dace.int64, out: dace.float64[ROWS]):
    """``u`` lives on the device (the first arm writes it there); the second copies into it, then scans it on the host."""
    t = x * 2.0
    u = np.empty_like(t)
    if flag > 0:
        u[:] = t + 1.0
    else:
        u[:] = t
        for i in range(1, ROWS):
            u[i] = u[i] + u[i - 1]
    out[:] = u


def test_a_copy_hands_its_destination_the_side_of_its_source():
    sdfg = copy_into_a_host_recurrence.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    sdfg.validate()
    loop = next(b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, LoopRegion))
    arm = loop.parent_graph
    fills = [b for b in arm.predecessors(loop) if b.label == "copy_u_to_host"]
    assert fills, [b.label for b in arm.nodes()]


@pytest.mark.gpu
def test_a_copy_before_a_host_recurrence_computes_what_numpy_computes():
    sdfg = copy_into_a_host_recurrence.to_sdfg(simplify=True)
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    x = np.arange(8, dtype=np.float64)
    for flag, want in ((1, x * 2.0 + 1.0), (0, np.cumsum(x * 2.0))):
        out = np.zeros(8)
        sdfg(x=x, flag=flag, out=out, ROWS=8)
        np.testing.assert_allclose(out, want)


def kernel_then_host_staging_copy() -> dace.SDFG:
    """A kernel writes ``A``; host code then copies ``A[0]`` into the host Scalar ``s``."""
    sdfg = dace.SDFG("kernel_then_host_staging_copy")
    sdfg.add_array("A", [8], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state("main", is_start_block=True)
    _, _, exit_node = state.add_mapped_tasklet(
        "fill",
        {"i": "0:8"},
        {},
        "a = 1.0",
        {"a": dace.Memlet("A[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    written = state.out_edges(exit_node)[0].dst
    state.add_edge(written, None, state.add_write("s"), None, dace.Memlet("A[0] -> [0]"))
    return sdfg


def test_a_host_copy_out_of_a_kernel_output_is_not_a_kernel_write():
    """The staged host Scalar downstream of the kernel's output is written by a copy the host issues,
    so it may stay by value (polybench durbin's ``host_alpha``)."""
    sdfg = kernel_then_host_staging_copy()

    written = helpers.data_written_by_device_code(sdfg)

    assert list(written) == ["A"]


def kernel_writing_a_scalar_a_later_state_reads() -> dace.SDFG:
    """A hybrid state whose free tasklet writes a scalar, and a second state that reads it: the size-1 wrapper pulls
    the tasklet and the scalar's access node in, so nothing crosses the ``MapExit``.
    """
    sdfg = dace.SDFG("kernel_writing_a_scalar_a_later_state_reads")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_array("B", [256], dace.float64)
    sdfg.add_scalar("acc", dace.float64, transient=True)

    produce = sdfg.add_state("produce")
    produce.add_mapped_tasklet(
        "device",
        {"i": "0:256"},
        {"inp": dace.Memlet("A[i]")},
        "out = inp * 2.0",
        {"out": dace.Memlet("B[i]")},
        external_edges=True,
    )
    pick = produce.add_tasklet("pick", {"inp": None}, {"out": None}, "out = inp + 1.0")
    acc = produce.add_access("acc")
    produce.add_edge(produce.add_read("B"), None, pick, "inp", dace.Memlet("B[0]"))
    produce.add_edge(pick, "out", acc, None, dace.Memlet("acc[0]"))
    # A second consumer inside the region makes ``acc`` interior; as the region's last node it would stay outside
    # the ``MapExit``.
    use = produce.add_tasklet("use", {"inp": None}, {"out": None}, "out = inp * 3.0")
    produce.add_edge(acc, None, use, "inp", dace.Memlet("acc[0]"))
    produce.add_edge(use, "out", produce.add_write("B"), None, dace.Memlet("B[1]"))

    consume = sdfg.add_state_after(produce, "consume")
    spread = consume.add_tasklet("spread", {"inp": None}, {"out": None}, "out = inp")
    consume.add_edge(consume.add_read("acc"), None, spread, "inp", dace.Memlet("acc[0]"))
    consume.add_edge(spread, "out", consume.add_write("A"), None, dace.Memlet("A[0]"))
    sdfg.validate()
    return sdfg


def test_a_scalar_a_kernel_writes_and_a_later_state_reads_is_device_resident():
    """A scalar enters a kernel by value, so a kernel that writes one loses the write: the descriptor has to be device
    memory and the parameter a pointer (polybench durbin).
    """
    sdfg = kernel_writing_a_scalar_a_later_state_reads()
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    sdfg.validate()

    written = [name for name, desc in sdfg.arrays.items() if name.startswith("acc") and desc.transient]
    assert written, "the scalar vanished, so this asserts nothing"
    resident = [name for name in written if sdfg.arrays[name].storage in GPU_RESIDENT_STORAGES]
    assert resident, (
        f"no device copy of the kernel-written scalar: {[(n, sdfg.arrays[n].storage.name) for n in written]}"
    )

    # Not filtered by ``obj.language``: the CUDA target names the device file's language after the
    # detected backend (``cu`` for CUDA, ``cpp`` for HIP -- ``dace/codegen/targets/cuda.py``), so a
    # language-specific filter here would only run on an NVIDIA host.
    signatures = [line for obj in sdfg.generate_code() for line in obj.clean_code.splitlines() if "__global__" in line]
    assert signatures, "nothing was emitted as a kernel, so the signature asserts nothing"
    by_value = [line for line in signatures for name in resident if f"double {name}" in line]
    assert not by_value, f"a kernel takes a scalar it writes by value: {by_value}"


def copy_blocks_for(sdfg: dace.SDFG, name: str):
    """The copy states the pass inserted for ``name``, by the label ``create_interstate_copy`` gives."""
    return [
        block.label
        for block in sdfg.all_control_flow_blocks()
        if block.label.startswith("copy_") and f"copy_{name}_" in block.label
    ]


def indirect_read_only_sdfg() -> dace.SDFG:
    """``idx`` is read by a parallel map and by a sequential data-dependent loop (host code), and written by neither."""
    sdfg = dace.SDFG("indirect_read_only")
    sdfg.add_array("idx", [16], dace.int64, transient=False, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("data", [16], dace.float64, transient=False, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("out", [16], dace.float64, transient=False, storage=dace.StorageType.GPU_Global)
    sdfg.add_scalar("cursor", dace.int64, transient=True)
    sdfg.add_symbol("k", dace.int64)

    parallel = sdfg.add_state("parallel", is_start_block=True)
    entry, exit_ = parallel.add_map("gather", {"i": "0:16"}, schedule=dace.ScheduleType.GPU_Device)
    gather = parallel.add_tasklet("gather", {"j": None, "d": None}, {"o": None}, "o = d * float(j)")
    parallel.add_memlet_path(parallel.add_read("idx"), entry, gather, dst_conn="j", memlet=dace.Memlet("idx[i]"))
    parallel.add_memlet_path(parallel.add_read("data"), entry, gather, dst_conn="d", memlet=dace.Memlet("data[i]"))
    parallel.add_memlet_path(gather, exit_, parallel.add_write("out"), src_conn="o", memlet=dace.Memlet("out[i]"))

    # The pointer chase: sequential by construction, and host code. Not a guarded fallback -- there
    # is no ConditionalBlock above it, so its reads of `idx` are reads every execution performs.
    chase = LoopRegion("chase", "k < 16", "k", "k = 0", "k = k + 1")
    sdfg.add_node(chase)
    sdfg.add_edge(parallel, chase, dace.InterstateEdge())
    step = chase.add_state("step", is_start_block=True)
    hop = step.add_tasklet("hop", {"j": None}, {"c": None}, "c = j")
    step.add_edge(step.add_read("idx"), None, hop, "j", dace.Memlet("idx[k]"))
    step.add_edge(hop, "c", step.add_write("cursor"), None, dace.Memlet("cursor[0]"))
    return sdfg


def test_a_read_only_array_both_sides_read_is_copied_exactly_once():
    """``idx`` is read on both sides and written by neither, so one copy at entry serves every host read; a read-write
    container would be copied on every crossing, once per loop iteration here.
    """
    sdfg = indirect_read_only_sdfg()
    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    sdfg.validate()

    copies = copy_blocks_for(sdfg, "idx")
    assert len(copies) == 1, f"expected one copy of a read-only array, got {copies}"
    assert copies[0].endswith("_to_host"), f"the copy must bring idx down to the host: {copies[0]}"
    assert sdfg.arrays["idx"].storage == dace.StorageType.GPU_Global, "the device side keeps the original"
    assert sdfg.arrays["host_idx"].storage != dace.StorageType.GPU_Global, "the host side must be host memory"


@dace.program
def read_on_both_sides_of_a_loop(A: dace.float64[ROWS], B: dace.float64[ROWS]):
    for k in range(ROWS):
        for i in dace.map[0:ROWS]:
            B[i] = B[i] + A[i]
        if A[k] > 1.0:
            for i in dace.map[0:ROWS]:
                B[i] = B[i] * 2.0


def test_an_array_that_nothing_writes_is_copied_once_when_its_reads_alternate_in_a_loop():
    """A kernel and a branch condition read ``A`` in every iteration."""
    sdfg = read_on_both_sides_of_a_loop.to_sdfg(simplify=True)
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert [copy for copy in copies(sdfg) if "A" in copy] == [("A", "gpu_A", sdfg)]


def test_a_host_only_array_is_staged_once_each_way_and_not_wrapped():
    """A container only host code touches gets a home, not a kernel: one copy each way for the whole run instead of a
    size-1 kernel launch per iteration.
    """
    sdfg = indirect_read_only_sdfg()
    # `total` is touched by the host loop alone: no map, no library node, nothing on the device.
    sdfg.add_array("total", [16], dace.float64, transient=False, storage=dace.StorageType.GPU_Global)
    step = next(state for state in sdfg.states() if state.label == "step")
    accumulate = step.add_tasklet("accumulate", {}, {"t": None}, "t = 1.0")
    step.add_edge(accumulate, "t", step.add_write("total"), None, dace.Memlet("total[k]"))

    sdfg.apply_gpu_transformations(validate=False, simplify=False)
    sdfg.validate()

    copies = copy_blocks_for(sdfg, "total")
    assert len(copies) == 2, f"expected one copy each way for a written host-only array, got {copies}"
    assert sorted(c.split("_")[-2] + "_" + c.split("_")[-1] for c in copies) == ["to_gpu", "to_host"]


def cpu_heap_sdfg() -> dace.SDFG:
    """One map writing a non-transient array, with every descriptor on ``CPU_Heap`` (what ``auto_optimize`` for the CPU leaves)."""
    sdfg = dace.SDFG("cpu_heap_offload")
    for name in ("A", "B"):
        sdfg.add_array(name, [32], dace.float64, storage=dace.dtypes.StorageType.CPU_Heap)
    state = sdfg.add_state("compute")
    state.add_mapped_tasklet(
        "double",
        {"i": "0:32"},
        {"a": dace.Memlet("A[i]")},
        "b = a * 2.0",
        {"b": dace.Memlet("B[i]")},
        external_edges=True,
    )
    return sdfg


def test_a_device_access_to_a_cpu_heap_array_is_renamed_to_the_device_copy():
    """A host array put on the device is renamed at every device access, whichever host storage it was declared with;
    asserted on the graph because a wrong rename still validates (npbench vadv).
    """
    sdfg = cpu_heap_sdfg()
    sdfg.apply_gpu_transformations(simplify=False)
    sdfg.validate()

    for state in sdfg.states():
        scopes = state.scope_dict()
        for node in state.data_nodes():
            entry = scopes.get(node)
            if entry is None or entry.map.schedule not in dtypes.GPU_SCHEDULES:
                continue
            assert sdfg.arrays[node.data].storage in GPU_RESIDENT_STORAGES, (
                f"{node.data!r} is accessed inside a {entry.map.schedule} map but lives in "
                f"{sdfg.arrays[node.data].storage}"
            )

    kernel_writes = {
        edge.dst.data
        for state in sdfg.states()
        for edge in state.edges()
        if isinstance(edge.src, dace.nodes.MapExit)
        and isinstance(edge.dst, dace.nodes.AccessNode)
        and state.entry_node(edge.src).map.schedule in dtypes.GPU_SCHEDULES
    }
    assert kernel_writes, "no kernel write to check"
    for name in kernel_writes:
        assert sdfg.arrays[name].storage in GPU_RESIDENT_STORAGES, (
            f"a GPU map writes {name!r}, which lives in {sdfg.arrays[name].storage}: the write never "
            "reaches the device buffer that is copied back"
        )


#: States in a chain, comfortably past CPython's 1000-frame default. CloudSC canonicalized for the GPU
#: carries about twice this.
LONG_CHAIN = 5000


def empty_chain_then_kernel(length: int) -> dace.SDFG:
    """``length`` empty states in a row, then a kernel over ``A``."""
    sdfg = dace.SDFG("empty_chain_then_kernel")
    sdfg.add_array("A", [LENGTH], dace.float64)
    previous = sdfg.add_state("first", is_start_block=True)
    for index in range(length - 1):
        previous = sdfg.add_state_after(previous, f"empty_{index}")
    last = sdfg.add_state_after(previous, "kernel")
    last.add_mapped_tasklet(
        "scale",
        {"i": f"0:{LENGTH}"},
        {"a": dace.Memlet("A[i]")},
        "o = a * 2.0",
        {"o": dace.Memlet("A[i]")},
        external_edges=True,
    )
    return sdfg


def test_the_placement_does_not_recurse_once_per_block():
    """The placement spends no Python frame per block, so a chain longer than the interpreter's recursion limit
    offloads, and ``A`` is copied in at the entry: nothing in the chain touches it.
    """
    sdfg = empty_chain_then_kernel(LONG_CHAIN)
    # The chain is structured already; ControlFlowRaising, which the pipeline would run first, is quadratic in it.
    OffloadToAccelerator().apply_pass(sdfg, {})
    assert sdfg.start_block.label.startswith("copy_A_"), sdfg.start_block.label
    assert sdfg.number_of_nodes() == LONG_CHAIN + 3


@pytest.mark.gpu
def test_a_cpu_heap_array_survives_the_round_trip():
    """The same program, run: what the kernel computed has to come back to the caller."""
    sdfg = cpu_heap_sdfg()
    sdfg.apply_gpu_transformations()

    a = np.arange(32, dtype=np.float64)
    b = np.zeros(32, dtype=np.float64)
    sdfg(A=a, B=b)

    assert np.allclose(b, a * 2.0), "the device result never reached the host array"


def ordering_edge_after_a_kernel() -> dace.SDFG:
    """A kernel writes ``A``; an empty memlet orders the read of scalar ``s`` by a second kernel after it (CloudSC ``zpsupsatsrce``)."""
    sdfg = dace.SDFG("ordering_edge_after_a_kernel")
    sdfg.add_array("A", [LENGTH], dace.float64)
    sdfg.add_array("B", [LENGTH], dace.float64)
    sdfg.add_scalar("s", dace.float64)
    state = sdfg.add_state("ordered")
    _, _, exit_a = state.add_mapped_tasklet(
        "write_a", {"i": f"0:{LENGTH}"}, {}, "o = 1.0", {"o": dace.Memlet("A[i]")}, external_edges=True
    )
    written = state.out_edges(exit_a)[0].dst
    _, entry_b, _ = state.add_mapped_tasklet(
        "scale_b",
        {"i": f"0:{LENGTH}"},
        {"inp": dace.Memlet("s[0]")},
        "o = inp * 2.0",
        {"o": dace.Memlet("B[i]")},
        external_edges=True,
    )
    state.add_nedge(written, state.in_edges(entry_b)[0].src, dace.Memlet())
    sdfg.validate()
    return sdfg


def test_an_ordering_edge_does_not_make_a_scalar_device_written():
    """A scalar no kernel writes stays a by-value scalar: a device copy of it would be copied in mid-run."""
    sdfg = ordering_edge_after_a_kernel()
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert isinstance(sdfg.arrays["s"], data.Scalar), sdfg.arrays["s"]
    assert not [name for name in sdfg.arrays if name != "s" and name.endswith("_s")], list(sdfg.arrays)


def test_the_pass_reports_what_it_placed_on_the_device():
    """A Pipeline reads the result as "did anything change", so an offload must not answer None."""
    sdfg = cpu_heap_sdfg()
    placed = OffloadToAccelerator().apply_pass(sdfg, {})
    assert placed is not None and {name.split(".", 1)[1] for name in placed} == {"gpu_A", "gpu_B"}, placed


def test_a_graph_with_nothing_to_offload_reports_no_change():
    sdfg = dace.SDFG("host_only")
    sdfg.add_scalar("s", dace.float64)
    state = sdfg.add_state("host")
    one = state.add_tasklet("one", {}, {"o"}, "o = 1.0")
    state.add_edge(one, "o", state.add_write("s"), None, dace.Memlet("s[0]"))
    assert OffloadToAccelerator().apply_pass(sdfg, {}) is None


def one_element_read_by_two_maps() -> dace.SDFG:
    """``s = A[3]`` on the host, then two maps that both read ``s``."""
    sdfg = dace.SDFG("one_element_read_by_two_maps")
    for name in "ABC":
        sdfg.add_array(name, [LENGTH], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state("main")
    source = state.add_read("A")
    element = state.add_access("s")
    state.add_edge(source, None, element, None, dace.Memlet("A[3] -> [0]"))
    for name in "BC":
        entry, exit_node = state.add_map(f"scale_{name}", {"i": f"0:{LENGTH}"})
        tasklet = state.add_tasklet(f"times_{name}", {"x": None, "y": None}, {"o": None}, "o = x * y")
        state.add_memlet_path(element, entry, tasklet, dst_conn="x", memlet=dace.Memlet("s[0]"))
        state.add_memlet_path(source, entry, tasklet, dst_conn="y", memlet=dace.Memlet("A[i]"))
        state.add_memlet_path(tasklet, exit_node, state.add_write(name), src_conn="o", memlet=dace.Memlet(f"{name}[i]"))
    sdfg.validate()
    return sdfg


def test_a_single_element_two_maps_read_stays_outside_both():
    """Moving the copy into the first map left the second reading a node inside the first one's scope,
    and the scope tree put ``times_B`` under ``scale_C``."""
    sdfg = one_element_read_by_two_maps()
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    state = next(state for state in sdfg.states() if state.label == "main")
    scopes = state.scope_dict()
    tasklets = {node.label: scopes[node].map.label for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)}
    assert tasklets == {"times_B": "scale_B", "times_C": "scale_C"}, tasklets
    assert all(scopes[node] is None for node in state.data_nodes() if node.data == "s")


def per_iteration_scratch() -> dace.SDFG:
    """``tmp`` is written and read inside the scope of one map."""
    sdfg = dace.SDFG("per_iteration_scratch")
    sdfg.add_array("A", [LENGTH], dace.float64)
    sdfg.add_array("B", [LENGTH], dace.float64)
    sdfg.add_transient("tmp", [2], dace.float64)
    state = sdfg.add_state("kernel")
    entry, exit_node = state.add_map("twice", {"i": f"0:{LENGTH}"})
    fill = state.add_tasklet("fill", {"a": None}, {"t": None}, "t = a")
    scratch = state.add_access("tmp")
    use = state.add_tasklet("use", {"t": None}, {"b": None}, "b = 2 * t")
    state.add_memlet_path(state.add_read("A"), entry, fill, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_edge(fill, "t", scratch, None, dace.Memlet("tmp[0]"))
    state.add_edge(scratch, None, use, "t", dace.Memlet("tmp[0]"))
    state.add_memlet_path(use, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    sdfg.validate()
    return sdfg


def test_a_transient_one_kernel_uses_is_a_register():
    """A transient only one kernel accesses is a register: in ``GPU_Global`` a block-wide reduce refuses it."""
    sdfg = per_iteration_scratch()
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    assert sdfg.arrays["tmp"].storage == dtypes.StorageType.Register


def is_copy_state(sdfg: dace.SDFG, block: dace.sdfg.state.ControlFlowBlock) -> bool:
    """A state of access nodes only, with an edge joining a ``GPU_Global`` container to a host one."""
    if not isinstance(block, dace.SDFGState) or not block.nodes():
        return False
    if not all(isinstance(n, dace.nodes.AccessNode) for n in block.nodes()):
        return False
    gpu = dtypes.StorageType.GPU_Global
    return any(
        (sdfg.arrays[e.src.data].storage is gpu) != (sdfg.arrays[e.dst.data].storage is gpu) for e in block.edges()
    )


def copies_inside_loops(sdfg: dace.SDFG) -> list[str]:
    return [
        b.label
        for loop in sdfg.all_control_flow_blocks(recursive=True)
        if isinstance(loop, LoopRegion)
        for b in loop.all_control_flow_blocks(recursive=True)
        if is_copy_state(sdfg, b)
    ]


def kernel_with_a_one_iteration_inner_map() -> dace.SDFG:
    """A map whose body is a single-iteration map writing and reading the length-1 local ``acc``."""
    sdfg = dace.SDFG("kernel_with_a_one_iteration_inner_map")
    sdfg.add_array("A", [256], dace.float64)
    sdfg.add_array("B", [256], dace.float64)
    sdfg.add_array("acc", [1], dace.float64, transient=True)
    state = sdfg.add_state("kernel")
    outer_entry, outer_exit = state.add_map("device", {"i": "0:256"})
    inner_entry, inner_exit = state.add_map("once", {"k": "0:1"})
    double = state.add_tasklet("double", {"inp": None}, {"out": None}, "out = inp * 2.0")
    acc = state.add_access("acc")
    bump = state.add_tasklet("bump", {"inp": None}, {"out": None}, "out = inp + 1.0")
    state.add_memlet_path(
        state.add_read("A"), outer_entry, inner_entry, double, dst_conn="inp", memlet=dace.Memlet("A[i]")
    )
    state.add_edge(double, "out", acc, None, dace.Memlet("acc[0]"))
    state.add_edge(acc, None, bump, "inp", dace.Memlet("acc[0]"))
    state.add_memlet_path(
        bump, inner_exit, outer_exit, state.add_write("B"), src_conn="out", memlet=dace.Memlet("B[i]")
    )
    sdfg.validate()
    return sdfg


def test_a_length_one_local_of_a_one_iteration_map_in_a_kernel_is_a_register():
    """Extended scalarized this after dropping the trivial map; here it only has to live in the kernel."""
    sdfg = kernel_with_a_one_iteration_inner_map()
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    assert sdfg.arrays["acc"].storage == dtypes.StorageType.Register
    state = next(state for state in sdfg.states() if state.label == "kernel")
    kernels = [
        n.map.label
        for n in state.nodes()
        if isinstance(n, dace.nodes.MapEntry) and n.map.schedule == dtypes.ScheduleType.GPU_Device
    ]
    assert kernels == ["device"], kernels


@pytest.mark.gpu
def test_a_length_one_local_of_a_one_iteration_map_computes_what_numpy_computes():
    sdfg = kernel_with_a_one_iteration_inner_map()
    OffloadToAccelerator().apply_pass(sdfg, {})
    A = np.random.default_rng(3).random(256)
    B = np.zeros(256)
    sdfg(A=A, B=B)
    np.testing.assert_allclose(B, A * 2.0 + 1.0)


def host_accumulator_beside_a_kernel_in_a_loop(length: int) -> dace.SDFG:
    """npbench nbody's shape: a kernel on ``A`` and a host tasklet bumping ``PE``, every iteration of a loop,
    with both signature arrays handed over in device memory."""
    sdfg = dace.SDFG(f"host_accumulator_beside_a_kernel_in_a_loop_{length}")
    sdfg.add_array("A", [64], dace.float64)
    sdfg.add_array("PE", [length], dace.float64)
    loop = LoopRegion("steps", "t < 10", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    body.add_mapped_tasklet(
        "scale",
        {"i": "0:64"},
        {"a": dace.Memlet("A[i]")},
        "b = a * 0.5",
        {"b": dace.Memlet("A[i]")},
        external_edges=True,
    )
    bump = body.add_tasklet("bump", {"p": None}, {"q": None}, "q = p + 1.0")
    body.add_edge(body.add_read("PE"), None, bump, "p", dace.Memlet("PE[0]"))
    body.add_edge(bump, "q", body.add_write("PE"), None, dace.Memlet("PE[0]"))
    sdfg.validate()
    for desc in sdfg.arrays.values():
        desc.storage = dtypes.StorageType.GPU_Global
    return sdfg


LENGTHS = [1, 4]


@pytest.mark.parametrize("length", LENGTHS)
def test_a_host_accumulator_is_copied_once_each_way_and_not_wrapped(length):
    """A length-1 host accumulator is staged as a scalar that stays on the host, not wrapped into a kernel."""
    sdfg = host_accumulator_beside_a_kernel_in_a_loop(length)
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    body = next(state for state in sdfg.states() if state.label == "body")
    scopes = body.scope_dict()
    bump = next(node for node in body.nodes() if isinstance(node, dace.nodes.Tasklet) and node.label == "bump")
    assert scopes[bump] is None, "the host accumulation was wrapped into a kernel"
    assert not copies_inside_loops(sdfg), copies_inside_loops(sdfg)


@pytest.mark.gpu
@pytest.mark.parametrize("length", LENGTHS)
def test_a_host_accumulator_beside_a_kernel_computes_what_numpy_computes(length):
    import cupy  # GPU-only dependency; a CPU collection of this file must not need it

    sdfg = host_accumulator_beside_a_kernel_in_a_loop(length)
    OffloadToAccelerator().apply_pass(sdfg, {})
    A = cupy.asarray(np.arange(64, dtype=np.float64))
    PE = cupy.zeros(length)
    sdfg(A=A, PE=PE)
    np.testing.assert_allclose(A.get(), np.arange(64) * 0.5**10)
    assert PE.get()[0] == 10.0


def kernel_with_a_shared_tile() -> dace.SDFG:
    """A block map stages ``A`` in the ``GPU_Shared`` transient ``tile``, and a second inner map reads it."""
    sdfg = dace.SDFG("kernel_with_a_shared_tile")
    sdfg.add_array("A", [64], dace.float64)
    sdfg.add_array("B", [64], dace.float64)
    sdfg.add_transient("tile", [32], dace.float64, storage=dtypes.StorageType.GPU_Shared)
    state = sdfg.add_state("kernel")
    blocks, blocks_exit = state.add_map("blocks", {"b": "0:2"})
    load_entry, load_exit = state.add_map("load", {"t": "0:32"})
    use_entry, use_exit = state.add_map("use", {"t": "0:32"})
    load = state.add_tasklet("load", {"a": None}, {"o": None}, "o = a")
    use = state.add_tasklet("use", {"s": None}, {"o": None}, "o = s * 2")
    tile = state.add_access("tile")
    state.add_memlet_path(
        state.add_read("A"), blocks, load_entry, load, dst_conn="a", memlet=dace.Memlet("A[b * 32 + t]")
    )
    state.add_memlet_path(load, load_exit, tile, src_conn="o", memlet=dace.Memlet("tile[t]"))
    state.add_memlet_path(tile, use_entry, use, dst_conn="s", memlet=dace.Memlet("tile[t]"))
    state.add_memlet_path(
        use, use_exit, blocks_exit, state.add_write("B"), src_conn="o", memlet=dace.Memlet("B[b * 32 + t]")
    )
    sdfg.validate()
    return sdfg


def test_a_shared_memory_transient_keeps_its_storage():
    """The placement made the tile GPU_Global and the register rule then a per-thread register."""
    sdfg = kernel_with_a_shared_tile()
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    assert sdfg.arrays["tile"].storage == dtypes.StorageType.GPU_Shared


def column_major_input() -> dace.SDFG:
    """A kernel doubles the column-major ``A`` into ``B``."""
    sdfg = dace.SDFG("column_major_input")
    sdfg.add_array("A", [4, 8], dace.float64, strides=[1, 4])
    sdfg.add_array("B", [4, 8], dace.float64)
    state = sdfg.add_state("kernel")
    state.add_mapped_tasklet(
        "double",
        {"i": "0:4", "j": "0:8"},
        {"a": dace.Memlet("A[i, j]")},
        "b = 2 * a",
        {"b": dace.Memlet("B[i, j]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def test_a_device_twin_keeps_the_layout_of_its_home():
    """The twin was declared row-major: a nested SDFG bound to it no longer matched its own column-major descriptor
    (ICON velocity tendencies)."""
    sdfg = column_major_input()
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    home, twin = sdfg.arrays["A"], sdfg.arrays["gpu_A"]
    assert (twin.strides, twin.total_size) == (home.strides, home.total_size), (twin.strides, home.strides)


def register_array_two_kernels_share() -> dace.SDFG:
    """One map fills the ``Register`` array ``tmp`` and a second map reads it, as dace-fortran declares the loop-local
    arrays of an ICON block body."""
    sdfg = dace.SDFG("register_array_two_kernels_share")
    sdfg.add_array("A", [LENGTH], dace.float64)
    sdfg.add_array("B", [LENGTH], dace.float64)
    sdfg.add_transient("tmp", [LENGTH], dace.float64, storage=dtypes.StorageType.Register)
    state = sdfg.add_state("kernels")
    tmp = state.add_access("tmp")
    state.add_mapped_tasklet(
        "fill",
        {"i": f"0:{LENGTH}"},
        {"a": dace.Memlet("A[i]")},
        "t = a + 1",
        {"t": dace.Memlet("tmp[i]")},
        output_nodes={"tmp": tmp},
        external_edges=True,
    )
    state.add_mapped_tasklet(
        "use",
        {"i": f"0:{LENGTH}"},
        {"t": dace.Memlet("tmp[i]")},
        "b = 2 * t",
        {"b": dace.Memlet("B[i]")},
        input_nodes={"tmp": tmp},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def test_a_register_array_two_kernels_share_is_device_memory():
    """Kept a register, it was a host stack array both kernels were handed."""
    sdfg = register_array_two_kernels_share()
    OffloadToAccelerator().apply_pass(sdfg, {})
    sdfg.validate()
    assert sdfg.arrays["tmp"].storage == dtypes.StorageType.GPU_Global


@pytest.mark.gpu
def test_a_register_array_two_kernels_share_computes_what_numpy_computes():
    sdfg = register_array_two_kernels_share()
    OffloadToAccelerator().apply_pass(sdfg, {})
    a = np.random.default_rng(0).random(LENGTH)
    b = np.zeros(LENGTH)
    sdfg(A=a, B=b)
    np.testing.assert_array_equal(b, 2 * (a + 1))


# Reproducer (never remove): the offloading made the user's thread-block maps sequential (#2553)
def test_thread_block_maps_stay_and_share_their_buffer():
    """``T`` is filled by one thread-block map and read by the next: a register would give each thread its own."""
    sdfg = dace.SDFG("thread_block_maps")
    sdfg.add_array("A", [64], dace.float64)
    sdfg.add_transient("T", [32], dace.float64)
    state = sdfg.add_state()
    entry, exit_ = state.add_map("blocks", {"b": "0:64:32"}, schedule=dtypes.ScheduleType.GPU_Device)
    first, first_exit = state.add_map("first", {"i": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    second, second_exit = state.add_map("second", {"i": "0:32"}, schedule=dtypes.ScheduleType.GPU_ThreadBlock)
    fill = state.add_tasklet("fill", [], ["o"], "o = b + i")
    reverse = state.add_tasklet("reverse", ["t"], ["o"], "o = t")
    state.add_nedge(entry, first, dace.Memlet())
    state.add_nedge(first, fill, dace.Memlet())
    buffer = state.add_access("T")
    state.add_memlet_path(fill, first_exit, buffer, src_conn="o", memlet=dace.Memlet("T[i]"))
    state.add_memlet_path(buffer, second, reverse, dst_conn="t", memlet=dace.Memlet("T[31 - i]"))
    state.add_memlet_path(
        reverse, second_exit, exit_, state.add_write("A"), src_conn="o", memlet=dace.Memlet("A[b + i]")
    )
    sdfg.validate()

    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert [entry.map.schedule, first.map.schedule, second.map.schedule] == [
        dtypes.ScheduleType.GPU_Device,
        dtypes.ScheduleType.GPU_ThreadBlock,
        dtypes.ScheduleType.GPU_ThreadBlock,
    ]
    assert sdfg.arrays["T"].storage == dtypes.StorageType.Default, "code generation makes it shared memory"


# Reproducer (never remove): the threads of a kernel shared its scratch array in device memory (#2553)
def test_a_transient_one_kernel_of_a_nested_sdfg_uses_is_a_register():
    body = dace.SDFG("body")
    body.add_array("A", [LENGTH], dace.float64)
    body.add_transient("scratch", [2], dace.float64)
    work = body.add_state()
    entry, exit_node = work.add_map("scale", {"i": f"0:{LENGTH}"})
    fill = work.add_tasklet("fill", ["a"], ["o"], "o = 2 * a")
    keep = work.add_tasklet("keep", ["s"], ["o"], "o = s")
    scratch = work.add_access("scratch")
    work.add_memlet_path(work.add_read("A"), entry, fill, dst_conn="a", memlet=dace.Memlet("A[i]"))
    work.add_edge(fill, "o", scratch, None, dace.Memlet("scratch[1]"))
    work.add_edge(scratch, None, keep, "s", dace.Memlet("scratch[1]"))
    work.add_memlet_path(keep, exit_node, work.add_write("A"), src_conn="o", memlet=dace.Memlet("A[i]"))
    sdfg = dace.SDFG("nested_scratch")
    sdfg.add_array("A", [LENGTH], dace.float64)
    state = sdfg.add_state()
    call = state.add_nested_sdfg(body, {"A"}, {"A"})
    state.add_edge(state.add_read("A"), None, call, "A", dace.Memlet(f"A[0:{LENGTH}]"))
    state.add_edge(call, "A", state.add_write("A"), None, dace.Memlet(f"A[0:{LENGTH}]"))

    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert body.arrays["scratch"].storage == dtypes.StorageType.Register


def is_written(sdfg: dace.SDFG, name: str) -> bool:
    return any(
        not edge.data.is_empty()
        for state in sdfg.states()
        for node in state.data_nodes()
        if node.data == name
        for edge in state.in_edges(node)
    )


def host_code_beside_a_kernel(writes: bool) -> dace.SDFG:
    """Two tasklets joined by a node of ``A``, which the first one also reads from outside. The first tasklet writes that
    node, or an ordering edge puts the read after it. A kernel in the same state reads ``A``."""
    sdfg = dace.SDFG(f"host_code_beside_a_kernel_{writes}")
    for name in "ABCD":
        sdfg.add_array(name, [LENGTH], dace.float64)
    state = sdfg.add_state()
    source, middle = state.add_read("A"), state.add_access("A")
    first = state.add_tasklet("first", ["a"], ["o"], "o = a + 1")
    second = state.add_tasklet("second", ["a"], ["o"], "o = 2 * a")
    state.add_edge(source, None, first, "a", dace.Memlet("A[0]"))
    if writes:
        state.add_edge(first, "o", middle, None, dace.Memlet("A[1]"))
    else:
        state.add_edge(first, "o", state.add_write("D"), None, dace.Memlet("D[0]"))
        state.add_nedge(first, middle, dace.Memlet())
    state.add_edge(middle, None, second, "a", dace.Memlet("A[1]"))
    state.add_edge(second, "o", state.add_write("B"), None, dace.Memlet("B[0]"))
    state.add_mapped_tasklet(
        "kernel",
        {"i": f"2:{LENGTH}"},
        {"a": dace.Memlet("A[i]")},
        "o = a",
        {"o": dace.Memlet("C[i]")},
        input_nodes={"A": source},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the wrapper of host code wrote back an array it only read (#2553)
def test_an_array_that_wrapped_code_only_reads_is_not_copied_back():
    sdfg = host_code_beside_a_kernel(writes=False)
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    assert not is_written(sdfg, "A")


def test_an_array_that_wrapped_code_writes_is_no_constant_argument():
    sdfg = host_code_beside_a_kernel(writes=True)
    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    code = "\n".join(source.clean_code for source in sdfg.generate_code())
    wrappers = [line for line in code.splitlines() if "__global__" in line and "size1_wrap" in line]
    assert wrappers and not any("const double * __restrict__ gpu_A" in line for line in wrappers), wrappers
    assert is_written(sdfg, "A")


# Reproducer (never remove): one scalar that a kernel wrote turned the scalars of every nested SDFG into arrays (#2553)
def test_the_scalars_in_the_body_of_a_kernel_stay_scalars():
    body = dace.SDFG("body")
    body.add_array("a", [1], dace.float64)
    body.add_array("b", [1], dace.float64)
    body.add_scalar("local", dace.float64, transient=True)
    work = body.add_state()
    double = work.add_tasklet("double", ["i"], ["o"], "o = 2 * i")
    keep = work.add_tasklet("keep", ["i"], ["o"], "o = i")
    local = work.add_access("local")
    work.add_edge(work.add_read("a"), None, double, "i", dace.Memlet("a[0]"))
    work.add_edge(double, "o", local, None, dace.Memlet("local[0]"))
    work.add_edge(local, None, keep, "i", dace.Memlet("local[0]"))
    work.add_edge(keep, "o", work.add_write("b"), None, dace.Memlet("b[0]"))

    sdfg = dace.SDFG("scalars_in_a_body")
    for name in "AB":
        sdfg.add_array(name, [LENGTH], dace.float64)
    sdfg.add_scalar("total", dace.float64, transient=True)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"i": f"0:{LENGTH}"})
    call = state.add_nested_sdfg(body, {"a"}, {"b"})
    state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="a", memlet=dace.Memlet("A[i]"))
    state.add_memlet_path(call, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[i]"))
    reduce = state.add_reduce("lambda x, y: x + y", None, 0)
    state.add_nedge(state.add_read("A"), reduce, dace.Memlet(f"A[0:{LENGTH}]"))
    state.add_nedge(reduce, state.add_write("total"), dace.Memlet("total[0]"))

    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    assert isinstance(sdfg.arrays["total"], data.Array), "the kernel writes it"
    assert isinstance(body.arrays["local"], data.Scalar), "each thread has its own"


# Reproducer (never remove): a tasklet that wrote a view used the array behind another node of that view (#2553)
def test_a_view_of_two_arrays_does_not_mix_them_up():
    """A kernel reads ``A`` through ``v``; host code writes ``B`` through ``v``. They share no array."""
    sdfg = dace.SDFG("view_of_two_arrays")
    for name in "ABC":
        sdfg.add_array(name, [LENGTH], dace.float64)
    sdfg.add_view("v", [LENGTH], dace.float64)
    state = sdfg.add_state()
    whole = f"0:{LENGTH}"
    read, write = state.add_access("v"), state.add_access("v")
    state.add_edge(state.add_read("A"), None, read, "views", dace.Memlet(f"A[{whole}]"))
    state.add_mapped_tasklet(
        "kernel",
        {"i": whole},
        {"a": dace.Memlet("v[i]")},
        "o = a",
        {"o": dace.Memlet("C[i]")},
        input_nodes={"v": read},
        external_edges=True,
    )
    one = state.add_tasklet("one", [], ["o"], "o = 1")
    state.add_edge(one, "o", write, None, dace.Memlet("v[0]"))
    state.add_edge(write, "views", state.add_write("B"), None, dace.Memlet(f"B[{whole}]"))
    sdfg.validate()

    ppl.Pipeline([OffloadToAccelerator()]).apply_pass(sdfg, {})
    sdfg.validate()
    kernels = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    assert [entry.map.label for entry in kernels] == ["kernel_map"], "the tasklet stays on the host"


if __name__ == "__main__":
    test_a_view_of_two_arrays_does_not_mix_them_up()
    test_the_scalars_in_the_body_of_a_kernel_stay_scalars()
    test_an_array_that_wrapped_code_only_reads_is_not_copied_back()
    test_an_array_that_wrapped_code_writes_is_no_constant_argument()
    test_a_transient_one_kernel_of_a_nested_sdfg_uses_is_a_register()
    test_thread_block_maps_stay_and_share_their_buffer()
    test_an_interstate_read_does_not_hand_the_next_state_the_device_name()
    test_fusing_the_wrappers_does_not_validate_before_the_copies_exist()
    test_a_join_hands_on_the_locations_its_later_arm_carries()
    test_the_first_copy_of_an_argument_stands_at_the_entry(False)
    test_the_first_copy_of_an_argument_stands_at_the_entry(True)
    test_the_host_tasklets_that_touch_an_array_beside_a_kernel_are_wrapped()
    test_a_copy_hands_its_destination_the_side_of_its_source()
    test_a_host_copy_out_of_a_kernel_output_is_not_a_kernel_write()
    test_a_scalar_a_kernel_writes_and_a_later_state_reads_is_device_resident()
    test_a_read_only_array_both_sides_read_is_copied_exactly_once()
    test_an_array_that_nothing_writes_is_copied_once_when_its_reads_alternate_in_a_loop()
    test_a_host_only_array_is_staged_once_each_way_and_not_wrapped()
    test_a_device_access_to_a_cpu_heap_array_is_renamed_to_the_device_copy()
    test_the_placement_does_not_recurse_once_per_block()
    test_an_ordering_edge_does_not_make_a_scalar_device_written()
    test_the_pass_reports_what_it_placed_on_the_device()
    test_a_graph_with_nothing_to_offload_reports_no_change()
    test_a_single_element_two_maps_read_stays_outside_both()
    test_a_transient_one_kernel_uses_is_a_register()
    test_a_length_one_local_of_a_one_iteration_map_in_a_kernel_is_a_register()
    for length in LENGTHS:
        test_a_host_accumulator_is_copied_once_each_way_and_not_wrapped(length)
    test_a_shared_memory_transient_keeps_its_storage()
    test_a_device_twin_keeps_the_layout_of_its_home()
    test_a_register_array_two_kernels_share_is_device_memory()
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        test_the_fused_wrappers_compute_what_the_host_tasklets_computed()
        test_a_join_hands_on_the_locations_its_later_arm_carries_and_computes()
        test_a_copy_before_a_host_recurrence_computes_what_numpy_computes()
        test_a_cpu_heap_array_survives_the_round_trip()
        test_a_length_one_local_of_a_one_iteration_map_computes_what_numpy_computes()
        for length in LENGTHS:
            test_a_host_accumulator_beside_a_kernel_computes_what_numpy_computes(length)
        test_a_register_array_two_kernels_share_computes_what_numpy_computes()
