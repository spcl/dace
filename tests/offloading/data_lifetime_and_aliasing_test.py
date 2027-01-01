# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Offloading keeps the values of a program or refuses it.

The programs cover names that clash with twins, early returns, persistent containers, streams, references and containers
that a nested SDFG takes twice."""

import pytest
from shared_graphs import N, add_branch, add_kernel, copies, cuda_backend, offloaded

import dace
from dace import Memlet, dtypes
from dace.libraries import blas
from dace.sdfg import infer_types, nodes
from dace.sdfg.state import ReturnBlock


def program(*arrays: str) -> dace.SDFG:
    sdfg = dace.SDFG("lifetime_and_aliasing")
    for name in arrays:
        sdfg.add_array(name, [N], dace.float64)
    return sdfg


def add_host_copy(state: dace.SDFGState, read: str, write: str) -> None:
    """Adds a tasklet outside every map that computes ``write = read``. ``read`` can be a literal."""
    tasklet = state.add_tasklet("host", {"x"} if "[" in read else {}, {"y"}, "y = x" if "[" in read else f"y = {read}")
    if "[" in read:
        state.add_edge(state.add_read(read.split("[")[0]), None, tasklet, "x", Memlet(read))
    state.add_edge(tasklet, "y", state.add_write(write.split("[")[0]), None, Memlet(write))


def offload(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    """Offloads ``sdfg`` and returns its copies as ``(from, to)``."""
    sdfg.validate()
    return [(copy.source, copy.target) for copy in copies(offloaded(sdfg))]


# Reproducer (never remove): the pass used the array ``gpu_x`` of the program as the twin of ``x`` and overwrote it
# (#2553)
def test_an_argument_named_as_a_twin_is_left_alone():
    sdfg = program("x", "host_x", "gpu_x")
    add_kernel(sdfg.add_state(), "kernel", "0:N", {"a": "x[i]", "b": "host_x[i]"}, "o = a + b", {"o": "gpu_x[i]"})
    copies = offload(sdfg)
    assert ("x", "gpu_x") not in copies, copies
    assert len(copies) == 3 and all(
        sdfg.arrays[name].storage == dace.StorageType.Default for name in ("host_x", "gpu_x")
    )


# Reproducer (never remove): a length-1 argument was only copied back at the end, so an early return lost its value
# (#2553)
def test_a_return_keeps_a_length_one_result():
    sdfg = program("B")
    sdfg.add_array("out", [1], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    add_host_copy(first, "1.0", "out[0]")
    sdfg.add_symbol("c", dace.int64)
    branch, arm = add_branch(sdfg, first, "c > 0")
    arm.add_node(ReturnBlock("leave"), is_start_block=True)
    add_kernel(sdfg.add_state_after(branch), "kernel", "0:N", {"a": "B[i]"}, "o = 2 * a", {"o": "B[i]"})
    offload(sdfg)
    assert [node.data for node in first.sink_nodes()] == ["out"]


# Reproducer (never remove): an optional length-1 argument was read before the test for None, which crashed (#2553)
@pytest.mark.parametrize("in_kernel", [False, True])
def test_an_optional_length_one_argument_is_read_behind_its_guard_only(in_kernel):
    """A tasklet or a kernel reads the argument. Without a kernel, the pass adds no copy."""
    sdfg = program("B")
    sdfg.add_array("maybe", [1], dace.float64)
    sdfg.arrays["maybe"].optional = True
    sdfg.add_symbol("c", dace.int64)
    _, arm = add_branch(sdfg, sdfg.add_state(is_start_block=True), "c > 0")
    inside = arm.add_state(is_start_block=True)
    if in_kernel:
        add_kernel(inside, "kernel", "0:N", {"a": "maybe[0]"}, "o = a", {"o": "B[i]"})
    else:
        add_host_copy(inside, "maybe[0]", "B[0]")
    offload(sdfg)
    readers = [state for state in sdfg.states() for node in state.data_nodes() if node.data == "maybe"]
    assert readers and all(state.parent_graph is arm for state in readers), readers
    assert in_kernel or readers == [inside]


# Reproducer (never remove): a map with ``float(a)`` became a loop, because the program has a callback named ``f``
# (#2553)
def test_a_callback_is_recognized_by_its_whole_name():
    sdfg = program("A", "B")
    sdfg.add_symbol("f", dtypes.callback(None, dace.float64))
    _, entry, _ = add_kernel(sdfg.add_state(), "kernel", "0:N", {"a": "A[i]"}, "o = float(a)", {"o": "B[i]"})
    offload(sdfg)
    assert entry.map.schedule == dace.ScheduleType.GPU_Device


# Reproducer (never remove): the next call read an old value of a persistent container, which the host wrote last
# (#2553)
def test_a_persistent_container_ends_a_call_where_the_next_one_reads_it():
    sdfg = program("A")
    sdfg.add_transient("total", [N], dace.float64, lifetime=dace.AllocationLifetime.Persistent)
    kernel = sdfg.add_state(is_start_block=True)
    add_kernel(kernel, "kernel", "0:N", {"a": "total[i]"}, "o = a", {"o": "A[i]"})
    host = sdfg.add_state_after(kernel)
    add_host_copy(host, "1.0 + 2.0", "total[0]")
    copies = offload(sdfg)
    (read,), (written,) = ([node.data for node in ends] for ends in (kernel.source_nodes(), host.sink_nodes()))
    assert read != written and copies.count((written, read)) == 1, copies


# Reproducer (never remove): a stream that a kernel fills stayed on the host, and code generation failed (#2553)
def test_a_stream_that_a_kernel_fills_is_on_the_device():
    sdfg = program("A", "B")
    sdfg.add_stream("found", dace.float64, transient=True, buffer_size=N)
    push = sdfg.add_state(is_start_block=True)
    add_kernel(push, "kernel", "0:N", {"a": "A[i]"}, "o = a", {"o": "found[0]"})
    drain = sdfg.add_state_after(push)
    drain.add_nedge(drain.add_read("found"), drain.add_write("B"), Memlet("B[0:N]"))
    offload(sdfg)
    assert sdfg.arrays["found"].storage == dace.StorageType.GPU_Global
    with cuda_backend():
        assert sdfg.generate_code()


# Reproducer (never remove): a kernel used the twin of a reference, but nothing sets the twin (#2553)
def test_a_reference_in_a_kernel_is_refused():
    sdfg = program("A")
    sdfg.add_reference("r", [N], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_edge(state.add_read("A"), None, state.add_write("r"), "set", Memlet("A[0:N]"))
    add_kernel(sdfg.add_state_after(state), "kernel", "0:N", {}, "o = 2.0", {"o": "r[i]"})
    with pytest.raises(NotImplementedError, match="reference 'r'"):
        offload(sdfg)


def body_with_a_kernel_beside_a_kernel(written: str) -> dace.SDFG:
    """A nested SDFG fills ``written`` in a kernel and then reads ``a[0]`` on the host. ``a`` is ``A``. If ``written``
    is ``b``, it is ``A`` too. If it is ``c``, it is ``C``, and another kernel beside the nested SDFG reads ``A``."""
    body = dace.SDFG("body")
    for name in ("a", written, "out"):
        body.add_array(name, [N], dace.float64)
    fill = body.add_state(is_start_block=True)
    add_kernel(fill, "kernel", "0:N", {}, "o = 5.0", {"o": f"{written}[i]"})
    add_host_copy(body.add_state_after(fill), "a[0]", "out[0]")
    sdfg = program("A", "B", "C", "O")
    state = sdfg.add_state()
    if written == "c":
        add_kernel(state, "kernel", "0:N", {"a": "A[i]"}, "o = a", {"o": "B[i]"})
    call = state.add_nested_sdfg(body, {"a": None}, {written: None, "out": None}, {"N": "N"})
    state.add_edge(state.add_read("A"), None, call, "a", Memlet("A[0:N]"))
    for connector, name in ((written, "A" if written == "b" else "C"), ("out", "O")):
        state.add_edge(call, connector, state.add_write(name), None, Memlet(f"{name}[0:N]"))
    return sdfg


# Reproducer (never remove): a nested SDFG got one container through two connectors. A kernel wrote it through one, and
# the host read an old copy through the other (#2553)
def test_a_container_bound_twice_is_copied_before_the_host_reads_it():
    assert offload(body_with_a_kernel_beside_a_kernel(written="b")) == [("gpu_A", "A")]


# Reproducer (never remove): a nested SDFG with a kernel was refused if a kernel beside it read the same array (#2553)
def test_a_nested_sdfg_beside_a_kernel_on_the_same_array_is_offloaded():
    sdfg = body_with_a_kernel_beside_a_kernel(written="c")
    offload(sdfg)
    kernels = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert [n.map.schedule for n in kernels] == [dace.ScheduleType.GPU_Device] * 2


def scalar_or_stream_read_by_a_kernel(source: str) -> tuple[dace.SDFG, dace.SDFGState, nodes.AccessNode]:
    """``s = source[0]``, then ``B[i] = s`` in a map."""
    sdfg = program("A", "B")
    sdfg.add_stream("S", dace.float64, buffer_size=N)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state(is_start_block=True)
    scalar = state.add_access("s")
    state.add_nedge(state.add_read(source), scalar, Memlet(f"{source}[0]"))
    add_kernel(state, "kernel", "0:N", {"a": "s[0]"}, "o = a", {"o": "B[i]"}, input_nodes={"s": scalar})
    return sdfg, state, scalar


#: The container with the element, and what reads the element again after the kernel.
ELEMENTS_IN_FRONT_OF_A_KERNEL = [("A", "copy"), ("A", "branch"), ("S", None)]


# Reproducers (never remove): the read of an element moved into a map (#2553)
# * copy: the map may have no iteration. The scalar then had no value.
# * branch: the later branch read an undefined value.
# * stream: each iteration popped an element.
@pytest.mark.parametrize(("source", "later"), ELEMENTS_IN_FRONT_OF_A_KERNEL)
def test_an_element_is_read_once_in_front_of_a_kernel(source, later):
    sdfg, state, scalar = scalar_or_stream_read_by_a_kernel(source)
    if later == "copy":
        sdfg.add_array("C", [N], dace.float64)
        last = sdfg.add_state_after(state)
        last.add_nedge(last.add_read("s"), last.add_write("C"), Memlet("C[1]"))
    elif later == "branch":
        _, arm = add_branch(sdfg, state, "s > 0")
        add_kernel(arm.add_state(is_start_block=True), "kernel", "0:N", {}, "o = 1.0", {"o": "B[i]"})
    offload(sdfg)
    assert state.scope_dict()[scalar] is None


# Reproducer (never remove): a tile that all threads of a block share became a register of each thread (#2553)
def test_a_tile_shared_by_the_blocks_in_two_nested_sdfgs_is_no_register():
    sdfg = program("A", "B")
    sdfg.add_transient("tile", [8], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("kernel", {"b": "0:N"})
    tile = state.add_access("tile")
    for label, source, target in (("fill", "A[j]", "tile[j]"), ("use", "tile[7 - j]", "B[j]")):
        body = dace.SDFG(label)
        read, write = source.split("[")[0], target.split("[")[0]
        for name in (read, write):
            body.add_array(name, sdfg.arrays[name].shape, dace.float64)
        body.add_state().add_mapped_tasklet(
            "threads",
            {"j": "0:8"},
            {"x": Memlet(source)},
            "y = x",
            {"y": Memlet(target)},
            schedule=dace.ScheduleType.GPU_ThreadBlock,
            external_edges=True,
        )
        call = state.add_nested_sdfg(body, {read}, {write})
        if label == "fill":
            state.add_memlet_path(state.add_read("A"), entry, call, dst_conn="A", memlet=Memlet("A[0:N]"))
            state.add_edge(call, "tile", tile, None, Memlet("tile[0:8]"))
        else:
            state.add_edge(tile, None, call, "tile", Memlet("tile[0:8]"))
            state.add_memlet_path(call, exit_node, state.add_write("B"), src_conn="B", memlet=Memlet("B[0:N]"))
    offload(sdfg)
    infer_types.set_default_schedule_and_storage_types(sdfg)
    assert sdfg.arrays["tile"].storage == dace.StorageType.GPU_Shared


# Reproducer (never remove): the host read device memory through a reference to an array that a kernel wrote (#2553)
@pytest.mark.parametrize("through_view", [False, True])
def test_a_reference_to_what_a_kernel_writes_is_refused(through_view):
    sdfg = program("A", "B")
    sdfg.add_reference("r", [N], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    add_kernel(state, "kernel", "0:N", {}, "o = 2.0", {"o": "A[i]"})
    point = sdfg.add_state_after(state)
    source = point.add_read("A")
    if through_view:
        sdfg.add_view("v", [N], dace.float64)
        view = point.add_access("v")
        point.add_edge(source, None, view, "views", Memlet("A[0:N]"))
        source = view
    point.add_edge(source, None, point.add_write("r"), "set", Memlet(f"{source.data}[0:N]"))
    add_host_copy(sdfg.add_state_after(point), "r[2]", "B[0]")
    with pytest.raises(NotImplementedError, match="reference 'r'"):
        offload(sdfg)


# Reproducer (never remove): a kernel read the array of a structure through a host pointer (#2553)
def test_a_structure_in_a_kernel_is_refused():
    sdfg = program("B")
    sdfg.add_datadesc("s", dace.data.Structure({"values": dace.float64[8]}, name="Values"))
    sdfg.add_view("v", [8], dace.float64)
    state = sdfg.add_state()
    view = state.add_access("v")
    state.add_edge(state.add_read("s"), None, view, "views", Memlet("s.values[0:8]"))
    add_kernel(state, "kernel", "0:8", {"x": "v[i]"}, "o = x", {"o": "B[i]"}, input_nodes={"v": view})
    with pytest.raises(NotImplementedError, match="structure or container array in host memory"):
        offload(sdfg)


# Reproducer (never remove): one kernel wrapped the host tasklets before and after a dot product, which made a cycle
# (spcl/dace #2877)
def test_host_tasklets_on_both_sides_of_device_work_stay_apart():
    sdfg = program("A", "X", "Y")
    sdfg.add_transient("d", [1], dace.float64)
    state = sdfg.add_state()
    shared, x, d = state.add_read("A"), state.add_access("X"), state.add_access("d")
    before = state.add_tasklet("before", {"a"}, {"o"}, "o = a")
    after = state.add_tasklet("after", {"a", "s"}, {"o"}, "o = a + s")
    dot = blas.Dot("dot", n=N)
    state.add_edge(shared, None, before, "a", Memlet("A[0]"))
    state.add_edge(shared, None, after, "a", Memlet("A[1]"))
    state.add_edge(before, "o", x, None, Memlet("X[0]"))
    state.add_edge(x, None, dot, "_x", Memlet("X[0:N]"))
    state.add_edge(shared, None, dot, "_y", Memlet("A[0:N]"))
    state.add_edge(dot, "_result", d, None, Memlet("d[0]"))
    state.add_edge(d, None, after, "s", Memlet("d[0]"))
    state.add_edge(after, "o", state.add_write("Y"), None, Memlet("Y[0]"))
    offload(sdfg)


# Reproducer (never remove): a map that skips elements counted as a full overwrite, so the skipped elements were garbage
# (spcl/dace main and #2553)
@pytest.mark.parametrize(
    ("index", "size", "copied"),
    [
        ("2*i + 3*j", 16, True),
        ("2*i", 7, True),
        ("4*i + j", 16, True),
        ("i, j", (5, 4), True),
        ("i, j", (4, 4), False),
        ("j, 3 - i", (4, 4), False),
    ],
)
def test_an_array_is_copied_unless_a_map_writes_each_element(index, size, copied):
    sdfg = dace.SDFG("overwritten")
    sdfg.add_array("A", size if isinstance(size, tuple) else [size], dace.float64)
    write = {"o": Memlet(f"A[{index}]")}
    sdfg.add_state().add_mapped_tasklet("kernel", {"i": "0:4", "j": "0:4"}, {}, "o = 1.0", write, external_edges=True)
    assert (("A", "gpu_A") in offload(sdfg)) == copied


def test_an_array_is_copied_if_a_memlet_covers_more_than_it_writes():
    """The memlet of each iteration covers all of ``A``, but the map only writes every second element."""
    sdfg = dace.SDFG("one_of_all_elements")
    sdfg.add_array("A", [16], dace.float64)
    write = {"o": Memlet("A[0:16]", volume=1)}
    sdfg.add_state().add_mapped_tasklet("kernel", {"i": "0:8"}, {}, "o[2 * i] = 1.0", write, external_edges=True)
    assert ("A", "gpu_A") in offload(sdfg)


# Reproducer (never remove): the inner map may have no iteration, but the pass skipped the copy to the device (spcl/dace
# main and #2553)
def test_an_array_is_copied_if_an_inner_map_may_not_run():
    sdfg = dace.SDFG("inner_map_without_iterations")
    sdfg.add_array("A", [16], dace.float64)
    sdfg.add_symbol("M", dace.int64)
    ranges = {"i": "0:16", "j": "0:M - 1"}
    sdfg.add_state().add_mapped_tasklet("kernel", ranges, {}, "o = 1.0", {"o": Memlet("A[i]")}, external_edges=True)
    assert ("A", "gpu_A") in offload(sdfg)


def test_an_opaque_scalar_that_a_kernel_writes_is_refused():
    sdfg = dace.SDFG("opaque")
    sdfg.add_scalar("handle", dtypes.opaque("handle_t"), transient=True)
    add_kernel(sdfg.add_state(), "kernel", "0:4", {}, "o = 0", {"o": "handle[0]"})
    with pytest.raises(NotImplementedError, match="handle"):
        offload(sdfg)


if __name__ == "__main__":
    test_an_array_is_copied_if_an_inner_map_may_not_run()
    test_an_argument_named_as_a_twin_is_left_alone()
    test_a_return_keeps_a_length_one_result()
    for in_kernel in (False, True):
        test_an_optional_length_one_argument_is_read_behind_its_guard_only(in_kernel)
    test_a_callback_is_recognized_by_its_whole_name()
    test_a_persistent_container_ends_a_call_where_the_next_one_reads_it()
    test_a_stream_that_a_kernel_fills_is_on_the_device()
    test_a_reference_in_a_kernel_is_refused()
    test_a_container_bound_twice_is_copied_before_the_host_reads_it()
    test_a_nested_sdfg_beside_a_kernel_on_the_same_array_is_offloaded()
    for source, later in ELEMENTS_IN_FRONT_OF_A_KERNEL:
        test_an_element_is_read_once_in_front_of_a_kernel(source, later)
    test_a_tile_shared_by_the_blocks_in_two_nested_sdfgs_is_no_register()
    test_a_reference_to_what_a_kernel_writes_is_refused(through_view=False)
    test_a_reference_to_what_a_kernel_writes_is_refused(through_view=True)
    test_a_structure_in_a_kernel_is_refused()
    test_host_tasklets_on_both_sides_of_device_work_stay_apart()
    for case in (("2*i + 3*j", 16, True), ("2*i", 7, True), ("4*i + j", 16, True), ("i, j", (5, 4), True)):
        test_an_array_is_copied_unless_a_map_writes_each_element(*case)
    for index in ("i, j", "j, 3 - i"):
        test_an_array_is_copied_unless_a_map_writes_each_element(index, (4, 4), False)
    test_an_array_is_copied_if_a_memlet_covers_more_than_it_writes()
    test_an_opaque_scalar_that_a_kernel_writes_is_refused()
