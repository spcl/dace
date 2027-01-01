# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The offloaded SDFG computes the same results as the original. The tests need no GPU.

Buffers on the host replace device memory, and kernels run as sequential loops. All containers that the pass adds start
with values that no program computes. A missing or misplaced copy therefore changes the results.
"""

import contextlib
import copy
import tempfile
from collections.abc import Iterator

import numpy as np
import pytest
from emulated_graphs import (
    block_bound_read_on_the_host,
    dot_over_a_value_the_host_reads_first,
    host_code_on_both_sides_of_a_dot,
    host_map_over_two_parameters,
    host_work_between_the_kernels_of_a_host_map,
    kernel_in_a_host_map_summing_into_a_scalar,
    kernel_overwriting_the_element_it_divides_by,
    kernel_with_a_one_iteration_inner_map,
    loop_until_a_sum_is_small,
    nested_kernel_reading_a_host_value,
    transient_filled_by_copies_in_a_loop,
    transient_of_an_arm_that_returns,
    two_host_regions_crossed_by_two_dots,
)
from shared_graphs import (
    add_kernel,
    copy_that_adds_to_an_array,
    count_then_fill,
    dots_added_up_by_a_host_map,
    fill_then_maybe_a_kernel,
    host_accumulator_beside_a_kernel_in_a_loop,
    kernel_range_read_from_an_array,
    later_arm_writes_then_gap_then_host_read,
    loop_ending_in_branches,
    loop_then_host_read,
    map_guids,
    nested_body_reading_a_device_scalar,
    register_array_two_kernels_share,
    two_host_tasklets_beside_a_kernel_then_an_interstate_read,
)

import dace
from dace import Memlet, dtypes
from dace.transformation import pass_pipeline as ppl
from dace.transformation.passes.offloading import OffloadToGPU, PrepareForOffloading
from dace.transformation.passes.offloading.offloading_helpers import control_flow_reads, is_array_stored_on_GPU

N = dace.symbol("N")
LENGTH = 8
CONDITIONS = [0, 1, 2, 3, 10]
#: Initial value of new integer containers. No program computes it, and a map with this extent has no iteration.
SENTINEL = -987654


def emulate_device(sdfg: dace.SDFG) -> dace.SDFG:
    """Makes the kernels of ``sdfg`` run on the host."""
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
    return sdfg


def container_names(sdfg: dace.SDFG) -> set[str]:
    return {name for nested in sdfg.all_sdfgs_recursive() for name in nested.arrays}


def poison_new_transients(sdfg: dace.SDFG, known: set[str]) -> None:
    """Fills each transient that is not in ``known`` with NaN, or with ``SENTINEL`` if it holds integers."""
    for nested in list(sdfg.all_sdfgs_recursive()):
        new = [
            name
            for name, desc in nested.arrays.items()
            if desc.transient
            and name not in known
            and name not in nested.constants
            and isinstance(desc, (dace.data.Array, dace.data.Scalar))
            and not isinstance(desc, dace.data.View)
        ]
        if not new:
            continue
        poison = nested.add_state_before(nested.start_block, "poison", is_start_block=True)
        for name in new:
            desc = nested.arrays[name]
            ranges = {f"i{axis}": f"0:{extent}" for axis, extent in enumerate(desc.shape)}
            floating = desc.dtype.as_numpy_dtype().kind in "fc"
            poison.add_mapped_tasklet(
                f"poison_{name}",
                ranges,
                {},
                'o = std::nan("");' if floating else f"o = {SENTINEL};",
                {"o": Memlet(f"{name}[{', '.join(ranges)}]")},
                external_edges=True,
                language=dace.Language.CPP,
            )


def offloaded_on_the_host(sdfg: dace.SDFG) -> dace.SDFG:
    """Returns an offloaded and emulated copy of ``sdfg``. Maps with the label ``host`` and the array ``H`` stay on the
    host."""
    off = copy.deepcopy(sdfg)
    off.name = f"{sdfg.name}_offloaded"
    host_data = [name for name in off.arrays if name == "H"]
    prepare = PrepareForOffloading(host_maps=map_guids(off, "host"), host_data=host_data)
    results = ppl.Pipeline([prepare, OffloadToGPU()]).apply_pass(off, {})
    assert results["PrepareForOffloading"], "the pass created no kernel"
    # The emulation makes device memory readable, so it would hide these reads
    for level in off.all_sdfgs_recursive():
        on_device = [name for name in control_flow_reads(level) if is_array_stored_on_GPU(level, name)]
        assert not on_device, f"control flow in {level.label} reads {on_device} in device memory"
    emulate_device(off)
    poison_new_transients(off, container_names(sdfg))
    off.validate()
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
def host_write_then_kernel_arm(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N], c: dace.int64):
    if c > 0:
        A[0] = 5.0
        for i in dace.map[0:N]:
            B[i] = A[i] + 1.0
    for i in dace.map[0:N]:
        C[i] = A[i] * 2.0


@dace.program
def host_write_between_kernels_in_a_loop(A: dace.float64[N], B: dace.float64[N], H: dace.float64[N], c: dace.int64):
    """``H`` stays on the host, and so does the write of ``A[0]``. The next iteration needs it on the device."""
    for k in range(4):
        for i in dace.map[0:N]:
            B[i] = A[i] + 1.0
        if k < c:
            A[0] = B[1] + H[k]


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
    """The first arm writes ``u`` in a kernel. The second arm copies into ``u`` and updates it in a host loop."""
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


@dace.program
def small_maps_writing_parts_of_one_array(A: dace.float64[8, N], B: dace.float64[8, N]):
    for i in dace.map[0:4]:
        for j in dace.map[0:N]:
            B[i, j] = A[i, j]
    for i in dace.map[4:8]:
        for j in dace.map[0:N]:
            B[i, j] = 2.0 * A[i, j]


@dace.program
def map_reusing_the_name_of_a_loop_variable(A: dace.float64[N], B: dace.float64[N]):
    for i in range(4):
        s = A[i]
        for i in dace.map[0:N]:
            B[i] += s


def kernel_overwriting_the_element_it_reads_through_a_view() -> dace.SDFG:
    """``s = V[0]``, where ``V`` is a view of ``A``. A kernel then computes ``A[i] = s + 1``."""
    sdfg = dace.SDFG("kernel_overwriting_the_element_it_reads_through_a_view")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_view("V", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    state = sdfg.add_state()
    view, scalar = state.add_access("V"), state.add_access("s")
    state.add_edge(state.add_read("A"), None, view, "views", Memlet("A[0:N]"))
    state.add_nedge(view, scalar, Memlet("V[0]"))
    add_kernel(state, "fill", "0:N", {"x": "s[0]"}, "o = x + 1", {"o": "A[i]"}, input_nodes={"s": scalar})
    sdfg.validate()
    return sdfg


def loop_with_a_continue() -> dace.SDFG:
    """``continue_before_a_host_read``. Full simplification would replace its ``continue`` with a condition."""
    sdfg = continue_before_a_host_read.to_sdfg(simplify=False)
    sdfg.simplify(skip={"ContinueToCondition"})
    return sdfg


def reduce_onto_the_old_values() -> dace.SDFG:
    """``B[i] += sum(T[i, :])``. A reduction without an identity starts from the old value of its output."""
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
    """A nested SDFG that takes all of ``B`` and writes three elements."""
    body = dace.SDFG("body")
    body.add_array("B", [N], dace.float64)
    add_kernel(body.add_state("fill"), "fill", "0:3", {}, "o = i", {"o": "B[i]"})
    sdfg = dace.SDFG("nested_body_writing_a_part")
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state("call")
    call = state.add_nested_sdfg(body, {}, {"B"}, symbol_mapping={"N": "N"})
    state.add_edge(call, "B", state.add_write("B"), None, Memlet("B[0:N]"))
    sdfg.validate()
    return sdfg


PROGRAMS = {
    # Without simplification, the write of ``A[0]`` stays outside the kernel
    "host_write_then_kernel_arm": lambda: host_write_then_kernel_arm.to_sdfg(simplify=False),
    "host_read_on_an_edge": lambda: host_read_on_an_edge.to_sdfg(simplify=True),
    "host_write_between_kernels_in_a_loop": lambda: host_write_between_kernels_in_a_loop.to_sdfg(simplify=True),
    "break_after_host_read": lambda: break_after_host_read.to_sdfg(simplify=True),
    "continue_before_a_host_read": loop_with_a_continue,
    # Without simplification, the write of ``T[0]`` stays outside the kernel
    "transient_left_on_the_host_by_an_arm": lambda: transient_left_on_the_host_by_an_arm.to_sdfg(simplify=False),
    "return_after_a_kernel": lambda: return_after_a_kernel.to_sdfg(simplify=True),
    "copy_into_a_host_recurrence": lambda: copy_into_a_host_recurrence.to_sdfg(simplify=True),
    "loop_then_host_read": lambda: loop_then_host_read.to_sdfg(simplify=True),
    # Reproducers (never remove): the pass skipped the copy of an array to the device, although kernels did not
    # overwrite all of it (#2553)
    "overwritten_in_one_arm": lambda: overwritten_in_one_arm.to_sdfg(simplify=True),
    "overwritten_in_a_loop_that_may_not_run": lambda: overwritten_in_a_loop_that_may_not_run.to_sdfg(simplify=True),
    "reduce_onto_the_old_values": reduce_onto_the_old_values,
    "nested_body_writing_a_part": nested_body_writing_a_part,
    # Reproducers (never remove): the kernels around host tasklets formed a cycle (#2877) or had a direct edge to a
    # library node or nested SDFG
    "host_code_on_both_sides_of_a_dot": host_code_on_both_sides_of_a_dot,
    "two_host_regions_crossed_by_two_dots": two_host_regions_crossed_by_two_dots,
    "dot_over_a_value_the_host_reads_first": dot_over_a_value_the_host_reads_first,
    "nested_kernel_reading_a_host_value": nested_kernel_reading_a_host_value,
    # Reproducers (never remove): a map on the host needed copies inside it, which the pass could not insert (#2553)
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
    # Reproducer (never remove): the condition of a loop always read the value from before the loop (#2553)
    "loop_until_a_sum_is_small": loop_until_a_sum_is_small,
    # Reproducer (never remove): the read of ``A[0]`` moved into the kernel that overwrites it (#2553)
    "kernel_overwriting_the_element_it_divides_by": kernel_overwriting_the_element_it_divides_by,
    # Reproducers (never remove): the read of one element moved into a kernel that overwrites it through another name or
    # that redefines its index (review of #2553)
    "kernel_overwriting_the_element_it_reads_through_a_view": kernel_overwriting_the_element_it_reads_through_a_view,
    "map_reusing_the_name_of_a_loop_variable": lambda: map_reusing_the_name_of_a_loop_variable.to_sdfg(simplify=True),
    # Reproducer (never remove): a small map could not become a loop if another map wrote through the same node (review
    # of #2553)
    "small_maps_writing_parts_of_one_array": lambda: small_maps_writing_parts_of_one_array.to_sdfg(simplify=True),
    # Reproducers (never remove): after a loop or an arm, the pass did not know the side of a transient that was first
    # used there (#2553)
    "transient_filled_by_copies_in_a_loop": transient_filled_by_copies_in_a_loop,
    "transient_of_an_arm_that_returns": transient_of_an_arm_that_returns,
    # Reproducer (never remove): the path that skips the branch did not fill the twin on the host (review of #2553)
    "fill_then_maybe_a_kernel": lambda: fill_then_maybe_a_kernel.to_sdfg(simplify=True),
    "count_then_fill": lambda: count_then_fill.to_sdfg(simplify=True),
    "loop_ending_in_branches": lambda: loop_ending_in_branches.to_sdfg(simplify=True),
    "later_arm_writes_then_gap_then_host_read": later_arm_writes_then_gap_then_host_read,
    "kernel_with_a_one_iteration_inner_map": kernel_with_a_one_iteration_inner_map,
    "host_accumulator_beside_a_kernel_in_a_loop": host_accumulator_beside_a_kernel_in_a_loop,
    "register_array_two_kernels_share": register_array_two_kernels_share,
    "two_host_tasklets_then_an_interstate_read": two_host_tasklets_beside_a_kernel_then_an_interstate_read,
}


def random_arguments(signature: dict[str, dace.data.Data], condition: int) -> dict[str, np.ndarray | int]:
    """An argument for each entry of ``signature``. ``N`` is ``LENGTH``, and every other scalar is ``condition``."""
    rng = np.random.default_rng(7)
    arguments: dict[str, np.ndarray | int] = {}
    for name, desc in signature.items():
        if not isinstance(desc, dace.data.Array):
            arguments[name] = LENGTH if name == "N" else condition
            continue
        shape = [int(dace.symbolic.evaluate(extent, {N: LENGTH})) for extent in desc.shape]
        # Integers are 1 or 2, other values are between 1 and 2
        values = rng.integers(1, 3, shape) if desc.dtype.as_numpy_dtype().kind == "i" else rng.random(shape) + 1.0
        arguments[name] = values.astype(desc.dtype.as_numpy_dtype())
    return arguments


@contextlib.contextmanager
def own_build_folder() -> Iterator[None]:
    """Builds in a temporary folder. Parallel test workers use the same SDFG names, so each needs its own."""
    with tempfile.TemporaryDirectory() as folder, dace.config.set_temporary("default_build_folder", value=folder):
        yield


def check_same_results(original: dace.SDFG, offloaded: dace.SDFG) -> None:
    """Runs both SDFGs for every condition and compares the results. ``original`` must be emulated too, because it can
    have GPU library nodes."""
    # A twin can add the argument ``N``.
    signature = {**original.arglist(), **offloaded.arglist()}
    scalars = [name for name, desc in signature.items() if not isinstance(desc, dace.data.Array)]
    with own_build_folder():
        run_offloaded, run_original = offloaded.compile(), original.compile()
        for condition in CONDITIONS if set(scalars) - {"N"} else [0]:
            want, got = random_arguments(signature, condition), random_arguments(signature, condition)
            run_original(**{name: want[name] for name in original.arglist()})
            run_offloaded(**{name: got[name] for name in offloaded.arglist()})
            for name, value in want.items():
                np.testing.assert_array_equal(got[name], value, err_msg=f"{name} for the condition {condition}")


@pytest.mark.parametrize("program", sorted(PROGRAMS))
def test_the_offloaded_program_computes_what_the_original_computes(program):
    original = PROGRAMS[program]()
    offloaded = offloaded_on_the_host(original)
    check_same_results(emulate_device(original), offloaded)


@pytest.mark.parametrize("direction", ["to_gpu", "to_host"])
def test_the_emulation_notices_a_missing_copy(direction):
    original = PROGRAMS["host_write_then_kernel_arm"]()
    offloaded = offloaded_on_the_host(original)
    offloaded.name = f"{offloaded.name}_without_a_copy_{direction}"
    removed = next(
        state for state in offloaded.states() if state.label.startswith("copy_") and direction in state.label
    )
    removed.remove_nodes_from(list(removed.nodes()))
    with pytest.raises(AssertionError, match="for the condition"):
        check_same_results(emulate_device(original), offloaded)


@dace.program
def optional_input(A: dace.float64[N] | None, B: dace.float64[N], c: dace.int64):
    for k in range(2):
        if A is not None:
            for i in dace.map[0:N]:
                B[i] = B[i] + A[i]
        else:
            for i in dace.map[0:N]:
                B[i] = B[i] * 2.0


# Reproducer (never remove): the pass copied an optional argument that was None (#2553)
@pytest.mark.parametrize("given", [False, True])
def test_an_optional_argument_is_copied_only_under_its_guard(given):
    original = optional_input.to_sdfg(simplify=True)
    A = np.arange(LENGTH, dtype=np.float64)
    B = np.ones(LENGTH)
    with own_build_folder():
        offloaded = offloaded_on_the_host(original).compile()
        offloaded(A=A if given else None, B=B, c=0, N=LENGTH)
    np.testing.assert_array_equal(B, 1 + 2 * A if given else np.full(LENGTH, 4.0))


if __name__ == "__main__":
    for given in (False, True):
        test_an_optional_argument_is_copied_only_under_its_guard(given)
    for program in sorted(PROGRAMS):
        test_the_offloaded_program_computes_what_the_original_computes(program)
    for direction in ("to_gpu", "to_host"):
        test_the_emulation_notices_a_missing_copy(direction)
