# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The offloaded SDFG computes what the original computes, with device memory emulated on the host.

Device containers become separate host buffers, filled with NaN where the pass only declares them, and kernels run
as sequential loops. A copy that is missing, stale or run on the wrong path then changes the result, which needs no
GPU to observe.
"""

import copy
import tempfile

import numpy as np
import pytest
from shared_graphs import (
    block_bound_read_on_the_host,
    copy_that_adds_to_an_array,
    dot_over_a_value_the_host_reads_first,
    dots_added_up_by_a_host_map,
    host_code_on_both_sides_of_a_dot,
    host_map_over_two_parameters,
    host_work_between_the_kernels_of_a_host_map,
    host_write_then_kernel_arm,
    kernel_in_a_host_map_summing_into_a_scalar,
    kernel_overwriting_the_element_it_divides_by,
    kernel_range_read_from_an_array,
    loop_then_host_read,
    loop_until_a_sum_is_small,
    map_guids,
    nested_body_reading_a_device_scalar,
    nested_kernel_reading_a_host_value,
    transient_filled_by_copies_in_a_loop,
    transient_of_an_arm_that_returns,
    two_host_regions_crossed_by_two_dots,
)

import dace
from dace import Memlet, dtypes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading import OffloadToAccelerator
from dace.transformation.passes.offloading.launching_maps_to_loops import LaunchingMapsToLoops

N = dace.symbol("N")
LENGTH = 8
CONDITIONS = [0, 1, 3, 10]


def emulate_device(sdfg: dace.SDFG) -> dace.SDFG:
    """Run ``sdfg``'s device code on the host; the twins the pass declared start out as NaN."""
    for nested in sdfg.all_sdfgs_recursive():
        for desc in nested.arrays.values():
            if desc.storage == dtypes.StorageType.GPU_Global:
                desc.storage = dtypes.StorageType.CPU_Heap
        for node, _ in nested.all_nodes_recursive():
            if isinstance(node, dace.nodes.MapEntry) and node.map.schedule in dtypes.GPU_SCHEDULES:
                node.map.schedule = dtypes.ScheduleType.Sequential
            elif isinstance(node, dace.nodes.LibraryNode):
                node.schedule = dtypes.ScheduleType.Sequential
                node.implementation = "pure"
    twins = [
        name
        for name, desc in sdfg.arrays.items()
        if name.startswith(("gpu_", "host_"))
        and desc.transient
        and desc.dtype == dace.float64
        and not isinstance(desc, dace.data.View)
    ]
    if twins:
        poison = sdfg.add_state_before(sdfg.start_block, "poison", is_start_block=True)
        for name in twins:
            ranges = {f"i{axis}": f"0:{extent}" for axis, extent in enumerate(sdfg.arrays[name].shape)}
            poison.add_mapped_tasklet(
                f"poison_{name}",
                ranges,
                {},
                'o = std::nan("");',
                {"o": Memlet(f"{name}[{', '.join(ranges)}]")},
                external_edges=True,
                language=dace.Language.CPP,
            )
    return sdfg


def offloaded_on_the_host(sdfg: dace.SDFG) -> dace.SDFG:
    """``sdfg`` offloaded and emulated; a map labelled ``host`` becomes a loop."""
    off = copy.deepcopy(sdfg)
    off.name = f"{sdfg.name}_offloaded"
    ppl.Pipeline([LaunchingMapsToLoops(map_guids(off, "host")), OffloadToAccelerator()]).apply_pass(off, {})
    emulate_device(off).validate()
    return off


@dace.program
def host_read_on_an_edge(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    for i in dace.map[0:N]:
        A[i] = A[i] + 1.0
    x = A[0]
    if x > c:
        for i in dace.map[0:N]:
            B[i] = A[i] * x


@dace.program
def host_write_in_a_loop_arm(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    for k in range(4):
        for i in dace.map[0:N]:
            B[i] = A[i] + 1.0
        if k < c:
            A[0] = A[0] + 1.0


@dace.program
def break_after_host_read(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    for k in range(5):
        if A[0] > 3.0:
            B[0] = k
        for i in dace.map[0:N]:
            A[i] = A[i] + 1.0
        if k > c:
            break
    B[1] = A[1]


@dace.program
def continue_before_a_host_read(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    for k in range(5):
        if A[0] > 3.0:
            B[0] = k
        for i in dace.map[0:N]:
            A[i] = A[i] + 1.0
        if k < c:
            continue
        for i in dace.map[0:N]:
            B[i] = A[i] * 2.0


@dace.program
def transient_left_on_the_host_by_an_arm(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    T = dace.define_local([N], dace.float64)
    if c > 1:
        for i in dace.map[0:N]:
            T[i] = A[i]
        T[0] = 5.0
    elif c < 2:
        for i in dace.map[0:N]:
            T[i] = A[i] * 3.0
    for i in dace.map[0:N]:
        B[i] = T[i]


@dace.program
def return_after_a_kernel(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    for i in dace.map[0:N]:
        A[i] = A[i] + 1.0
    if c > 0:
        if c > 2:
            for i in dace.map[0:N]:
                A[i] = A[i] * 3.0
        return
    for i in dace.map[0:N]:
        B[i] = A[i] * 2.0


@dace.program
def copy_into_a_host_recurrence(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    """``u`` lives on the device (the first arm writes it there); the second copies into it, then scans it on the host."""
    t = A * 2.0
    u = np.empty_like(t)
    if c > 0:
        u[:] = t + 1.0
    else:
        u[:] = t
        for i in range(1, N):
            u[i] = u[i] + u[i - 1]
    B[:] = u


@dace.program
def overwritten_in_one_arm(A: dace.float64[N], B: dace.float64[N], c: dace.int64):
    if c > 0:
        for i in dace.map[0:N]:
            A[i] = 2.0 * i
    else:
        for i in dace.map[0:N]:
            B[i] = 3.0 * i


@dace.program
def overwritten_in_a_loop_that_may_not_run(A: dace.float64[N], c: dace.int64):
    for k in range(c):
        for i in dace.map[0:N]:
            A[i] = 2.0 * k


def loop_with_a_continue() -> dace.SDFG:
    """``continue_before_a_host_read`` with its ``continue``, which the simplification turns into a condition."""
    sdfg = continue_before_a_host_read.to_sdfg(simplify=False)
    sdfg.simplify(skip={"ContinueToCondition"})
    return sdfg


def reduce_onto_the_old_values() -> dace.SDFG:
    """``B[i] += sum(T[i, :])``: a reduction without an identity starts from its output."""
    sdfg = dace.SDFG("reduce_onto_the_old_values")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("T", [N, N], dace.float64)
    fill = sdfg.add_state("fill", is_start_block=True)
    fill.add_mapped_tasklet(
        "fill", {"i": "0:N", "j": "0:N"}, {"a": Memlet("A[i]")}, "o = a", {"o": Memlet("T[i, j]")}, external_edges=True
    )
    state = sdfg.add_state_after(fill, "reduce")
    reduce = state.add_reduce("lambda x, y: x + y", [1], None)
    state.add_edge(state.add_read("T"), None, reduce, None, Memlet("T[0:N, 0:N]"))
    state.add_edge(reduce, None, state.add_write("B"), None, Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg


def nested_body_writing_a_part() -> dace.SDFG:
    """A nested SDFG that gets the whole of ``B`` and writes three elements of it."""
    body = dace.SDFG("body")
    body.add_array("B", [N], dace.float64)
    body.add_state("fill").add_mapped_tasklet(
        "fill", {"i": "0:3"}, {}, "o = i", {"o": Memlet("B[i]")}, external_edges=True
    )
    sdfg = dace.SDFG("nested_body_writing_a_part")
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state("call")
    call = state.add_nested_sdfg(body, {}, {"B"}, symbol_mapping={"N": "N"})
    state.add_edge(call, "B", state.add_write("B"), None, Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg


PROGRAMS = {
    "host_write_then_kernel_arm": host_write_then_kernel_arm,
    "host_read_on_an_edge": lambda: host_read_on_an_edge.to_sdfg(simplify=True),
    "host_write_in_a_loop_arm": lambda: host_write_in_a_loop_arm.to_sdfg(simplify=True),
    "break_after_host_read": lambda: break_after_host_read.to_sdfg(simplify=True),
    "continue_before_a_host_read": loop_with_a_continue,
    # Unsimplified: the write of ``T[0]`` stays apart from the kernel
    "transient_left_on_the_host_by_an_arm": lambda: transient_left_on_the_host_by_an_arm.to_sdfg(simplify=False),
    "return_after_a_kernel": lambda: return_after_a_kernel.to_sdfg(simplify=True),
    "copy_into_a_host_recurrence": lambda: copy_into_a_host_recurrence.to_sdfg(simplify=True),
    "loop_then_host_read": lambda: loop_then_host_read.to_sdfg(simplify=True),
    # Reproducers (never remove): the copy-in of an array the device seemed to overwrite was skipped (#2553)
    "overwritten_in_one_arm": lambda: overwritten_in_one_arm.to_sdfg(simplify=True),
    "overwritten_in_a_loop_that_may_not_run": lambda: overwritten_in_a_loop_that_may_not_run.to_sdfg(simplify=True),
    "reduce_onto_the_old_values": reduce_onto_the_old_values,
    "nested_body_writing_a_part": nested_body_writing_a_part,
    # Reproducers (never remove): the size-1 kernels around host code closed a cycle (#2877) or were wired straight to
    # a library node or a nested SDFG
    "host_code_on_both_sides_of_a_dot": host_code_on_both_sides_of_a_dot,
    "two_host_regions_crossed_by_two_dots": two_host_regions_crossed_by_two_dots,
    "dot_over_a_value_the_host_reads_first": dot_over_a_value_the_host_reads_first,
    "nested_kernel_reading_a_host_value": nested_kernel_reading_a_host_value,
    # Reproducers (never remove): data that changes side inside a map kept on the host had no place for its copy (#2553)
    "host_work_between_the_kernels_of_a_host_map": host_work_between_the_kernels_of_a_host_map,
    "kernel_in_a_host_map_summing_into_a_scalar": kernel_in_a_host_map_summing_into_a_scalar,
    "block_bound_read_on_an_edge": lambda: block_bound_read_on_the_host(in_condition=False),
    "block_bound_read_in_a_condition": lambda: block_bound_read_on_the_host(in_condition=True),
    "host_map_over_two_parameters": host_map_over_two_parameters,
    "copy_that_adds_to_an_array": copy_that_adds_to_an_array,
    "dots_added_up_by_a_host_map": dots_added_up_by_a_host_map,
    "kernel_range_read_from_an_array": lambda: kernel_range_read_from_an_array(written_by_a_kernel=False),
    "nested_edge_reading_a_device_scalar": lambda: nested_body_reading_a_device_scalar(in_condition=False),
    "nested_condition_reading_a_device_scalar": lambda: nested_body_reading_a_device_scalar(in_condition=True),
    "kernel_range_a_kernel_writes_first": lambda: kernel_range_read_from_an_array(written_by_a_kernel=True),
    # Reproducer (never remove): the condition of a loop kept reading the value from before the loop (#2553)
    "loop_until_a_sum_is_small": loop_until_a_sum_is_small,
    # Reproducer (never remove): the read of ``A[0]`` moved into the kernel that overwrites it (#2553)
    "kernel_overwriting_the_element_it_divides_by": kernel_overwriting_the_element_it_divides_by,
    # Reproducers (never remove): the side of a transient was forgotten after the loop or arm that placed it (#2553)
    "transient_filled_by_copies_in_a_loop": transient_filled_by_copies_in_a_loop,
    "transient_of_an_arm_that_returns": transient_of_an_arm_that_returns,
}


@pytest.mark.parametrize("program", sorted(PROGRAMS))
def test_the_offloaded_program_computes_what_the_original_computes(program):
    original = PROGRAMS[program]()
    # A folder of its own: parallel workers share names.
    with dace.config.set_temporary("default_build_folder", value=tempfile.mkdtemp(prefix=f"{program}_")):
        offloaded = offloaded_on_the_host(original).compile()
        # The library nodes of the original may name a device implementation too.
        reference = emulate_device(original).compile()
    names = [name for name in "ABC" if name in reference.sdfg.arglist()]

    for c in CONDITIONS if "c" in reference.sdfg.arglist() else [0]:
        rng = np.random.default_rng(7)
        want = {name: rng.random(LENGTH) + 1.0 for name in names}
        got = {name: value.copy() for name, value in want.items()}
        for program_run, arrays in ((reference, want), (offloaded, got)):
            values = {**arrays, "c": c, "N": LENGTH}
            program_run(**{name: value for name, value in values.items() if name in program_run.sdfg.arglist()})
        for name in names:
            np.testing.assert_array_equal(got[name], want[name], err_msg=f"{name} for c = {c}")


@dace.program
def optional_input(A: dace.float64[N] | None, B: dace.float64[N], c: dace.int64):
    for k in range(2):
        if A is not None:
            for i in dace.map[0:N]:
                B[i] = B[i] + A[i]
        else:
            for i in dace.map[0:N]:
                B[i] = B[i] * 2.0


# Reproducer (never remove): the copy of an absent argument read a null pointer (#2553)
@pytest.mark.parametrize("given", [False, True])
def test_an_optional_argument_is_copied_only_under_its_guard(given):
    original = optional_input.to_sdfg(simplify=True)
    with dace.config.set_temporary("default_build_folder", value=tempfile.mkdtemp(prefix="optional_")):
        offloaded = offloaded_on_the_host(original).compile()
    A = np.arange(LENGTH, dtype=np.float64)
    B = np.ones(LENGTH)
    offloaded(A=A if given else None, B=B, c=0, N=LENGTH)
    np.testing.assert_array_equal(B, 1 + 2 * A if given else np.full(LENGTH, 4.0))


if __name__ == "__main__":
    for given in (False, True):
        test_an_optional_argument_is_copied_only_under_its_guard(given)
    for program in sorted(PROGRAMS):
        test_the_offloaded_program_computes_what_the_original_computes(program)
