# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Loops the scan lifts read, canonicalized and compared with the same loop in NumPy."""

import numpy as np

import dace
from dace import Memlet
from dace.libraries.standard.nodes.scan import Scan
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.idiom_recognition.lift_scans import LiftScans
from dace.transformation.passes.canonicalize.pipeline import canonicalize

N = dace.symbol("N")
M = dace.symbol("M")


def check(program, reference, symbols: dict, **arrays) -> int:
    """Canonicalize ``program``, compare every array with ``reference``'s, and return how many scans it holds."""
    sdfg = program.to_sdfg(simplify=False)
    canonicalize(sdfg)
    sdfg.validate()
    expected = {name: value.copy() for name, value in arrays.items()}
    reference(**expected)
    sdfg(**arrays, **symbols)
    for name, value in arrays.items():
        assert np.allclose(value, expected[name]), name
    return sum(isinstance(found[0], Scan) for found in sdfg.all_nodes_recursive())


def random(seed: int, *shape: int) -> np.ndarray:
    return np.random.default_rng(seed).random(shape)


@dace.program
def shared_factor(x: dace.float64[N], y: dace.float64[N], z: dace.float64[N], a: dace.float64[N], b: dace.float64[N]):
    c = x * 0.5
    for i in range(1, N):
        a[i] = c[i] * a[i - 1] + y[i]
        b[i] = c[i] * b[i - 1] + z[i]


# Reproducer (never remove): splitting two recurrences renamed a factor filled before the loop, so both read
# uninitialized memory (canonicalize review scans-0)
def test_split_recurrences_keep_a_factor_filled_before_the_loop():
    def reference(x, y, z, a, b):
        for i in range(1, len(x)):
            a[i] = 0.5 * x[i] * a[i - 1] + y[i]
            b[i] = 0.5 * x[i] * b[i - 1] + z[i]

    arrays = dict(x=random(0, 7), y=random(1, 7), z=random(2, 7), a=random(3, 7), b=random(4, 7))
    assert check(shared_factor, reference, {"N": 7}, **arrays) == 2


@dace.program
def bound_row(x: dace.float64[M, N], idx: dace.int64[N], a: dace.float64[N]):
    for i in range(1, N):
        k = idx[i]
        a[i] = a[i - 1] + x[k, i]


@dace.program
def bound_source(x: dace.float64[2 * N], idx: dace.int64[N], a: dace.float64[N]):
    for i in range(1, N):
        k = idx[i]
        a[i] = 0.5 * a[i - 1] + x[i + k]


@dace.program
def bound_accumulated(x: dace.float64[M, N], idx: dace.int64[N], out: dace.float64[N]):
    s = 0.0
    for i in range(N):
        k = idx[i]
        s += x[k, i]
        out[i] = s


@dace.program
def bound_target(x: dace.float64[N], idx: dace.int64[N], a: dace.float64[2 * N]):
    for i in range(1, N):
        k = idx[i]
        a[i + k] = 0.5 * a[i + k - 1] + x[i]


def rows() -> np.ndarray:
    return np.random.default_rng(1).integers(0, 5, 7)


# Reproducer (never remove): the lifted scan indexed its operands with the last value of a symbol the loop assigns
# (canonicalize review scans-1)
def test_an_operand_index_assigned_in_the_loop_stays_per_iteration():
    def reference(x, idx, a):
        for i in range(1, len(a)):
            a[i] = a[i - 1] + x[idx[i], i]

    check(bound_row, reference, {"N": 7, "M": 5}, x=random(0, 5, 7), idx=rows(), a=random(1, 7))


# Reproducer (never remove): the same for a shifted operand of a linear recurrence (canonicalize review scans-1)
def test_a_shifted_operand_assigned_in_the_loop_stays_per_iteration():
    def reference(x, idx, a):
        for i in range(1, len(a)):
            a[i] = 0.5 * a[i - 1] + x[i + idx[i]]

    check(bound_source, reference, {"N": 7}, x=random(0, 14), idx=rows(), a=random(1, 7))


# Reproducer (never remove): the scalar-carry lift dropped the assignment its input index used, KeyError "k" at the
# call (canonicalize review scans-1)
def test_an_accumulated_element_picked_in_the_loop_runs():
    def reference(x, idx, out):
        out[:] = np.cumsum(x[idx, np.arange(len(idx))])

    check(bound_accumulated, reference, {"N": 7, "M": 5}, x=random(0, 5, 7), idx=rows(), out=np.zeros(7))


# Reproducer (never remove): a recurrence written at an index the loop assigns became a scan at its last value
# (canonicalize review scans-1)
def test_a_recurrence_stored_at_an_index_assigned_in_the_loop_stays():
    def reference(x, idx, a):
        for i in range(1, len(x)):
            a[i + idx[i]] = 0.5 * a[i + idx[i] - 1] + x[i]

    check(bound_target, reference, {"N": 7}, x=random(0, 7), idx=rows(), a=random(1, 14))


@dace.program
def two_carriers_with_slots(x: dace.float64[N], a: dace.float64[N, 2], b: dace.float64[N]):
    for i in range(1, N):
        a[i, 0] = a[i - 1, 0] + x[i]
        a[i, 1] = a[i - 1, 1] + 2 * x[i]
        b[i] = b[i - 1] + 3 * x[i]


# Reproducer (never remove): one multi-chain scan wrote every carrier into the first one's access node,
# InvalidSDFGEdgeError (canonicalize review scans-3)
def test_slots_of_one_array_and_a_second_array_lift_apart():
    def reference(x, a, b):
        for i in range(1, len(x)):
            a[i, 0] = a[i - 1, 0] + x[i]
            a[i, 1] = a[i - 1, 1] + 2 * x[i]
            b[i] = b[i - 1] + 3 * x[i]

    assert check(two_carriers_with_slots, reference, {"N": 7}, x=random(0, 7), a=random(1, 7, 2), b=random(2, 7)) == 2


@dace.program
def rounded_output(x: dace.float64[N], out: dace.int64[N], total: dace.float64[1]):
    s = 0.0
    for i in range(N):
        s = s + x[i]
        out[i] = s
    total[0] = s


@dace.program
def integer_total(x: dace.float64[N], out: dace.int64[N]):
    s = np.int64(0)
    for i in range(N):
        s += x[i]
        out[i] = s


# Reproducer (never remove): a float accumulator stored into an int output built an invalid Scan
# (canonicalize review scans-4)
def test_the_scan_folds_in_the_accumulator_dtype():
    def reference(x, out, total):
        sums = np.cumsum(x)
        out[:] = sums
        total[0] = sums[-1]

    x = np.full(8, 0.6)
    assert check(rounded_output, reference, {"N": 8}, x=x, out=np.zeros(8, np.int64), total=np.zeros(1)) == 1


# Reproducer (never remove): an integer accumulator of float deltas was scanned over truncated deltas
# (canonicalize review scans-4)
def test_an_integer_accumulator_of_float_deltas_truncates_every_step():
    def reference(x, out):
        total = 0
        for i in range(len(x)):
            total = int(total + x[i])
            out[i] = total

    check(integer_total, reference, {"N": 9}, x=random(0, 9) * 8 - 4, out=np.zeros(9, np.int64))


def composite(carry: str, shape: tuple[int, ...]) -> dace.SDFG:
    """``a[i] = a[i - 1]`` through a scalar, then ``a[i] += b[i]``, the other axes of ``a`` looped inside ``i``."""
    sdfg = dace.SDFG("composite")
    for name in "ab":
        sdfg.add_array(name, shape, dace.float64)
    sdfg.add_scalar("held", dace.float64, transient=True)
    region, axes = sdfg, "ijk"[: len(shape)]
    for axis, extent in zip(axes, shape):
        first = 1 if axis == "i" else 0
        loop = LoopRegion(f"l{axis}", f"{axis} < {extent}", axis, f"{axis} = {first}", f"{axis} = {axis} + 1")
        region.add_node(loop, is_start_block=True)
        region = loop
    index = ", ".join(axes)
    before = ", ".join(["i - 1", *axes[1:]])
    copy = region.add_state("copy", is_start_block=True)
    held = copy.add_access("held")
    if carry == "tasklet":
        tasklet = copy.add_tasklet("carry", {"u"}, {"o"}, "o = u")
        copy.add_edge(copy.add_read("a"), None, tasklet, "u", Memlet(f"a[{before}]"))
        copy.add_edge(tasklet, "o", held, None, Memlet("held[0]"))
    else:
        copy.add_edge(copy.add_read("a"), None, held, None, Memlet(data="a", subset=before, other_subset="0"))
    copy.add_edge(held, None, copy.add_write("a"), None, Memlet(data="a", subset=index, other_subset="0"))
    add = region.add_state_after(copy, "add")
    tasklet = add.add_tasklet("accumulate", {"u", "v"}, {"o"}, "o = u + v")
    add.add_edge(add.add_read("a"), None, tasklet, "u", Memlet(f"a[{index}]"))
    add.add_edge(add.add_read("b"), None, tasklet, "v", Memlet(f"b[{index}]"))
    add.add_edge(tasklet, "o", add.add_write("a"), None, Memlet(f"a[{index}]"))
    return sdfg


def composite_values(carry: str, *shape: int) -> None:
    sdfg = composite(carry, shape)
    LiftScans(lift_residual=True, lift_counter=False, lift_compaction=False).apply_pass(sdfg, {})
    sdfg.validate()
    a, b = random(0, *shape), random(1, *shape)
    expected = a.copy()
    for i in range(1, shape[0]):
        expected[i] = expected[i - 1] + b[i]
    sdfg(a=a, b=b)
    assert np.allclose(a, expected)


# Reproducer (never remove): removing a carry-copy tasklet left its read node isolated (canonicalize review scans-6)
def test_a_composite_carry_through_a_tasklet_lifts():
    composite_values("tasklet", 6, 4)


# Reproducer (never remove): the composite lift vectorized one of two inner axes and scanned the other as a constant
# (canonicalize review scans-5)
def test_a_composite_carry_under_two_inner_loops_keeps_the_values():
    composite_values("copy", 6, 5, 4)


@dace.program
def total_read_by_a_condition(x: dace.float64[N], out: dace.float64[N], flag: dace.float64[1]):
    s = 0.0
    for i in range(N):
        s = s + x[i]
        out[i] = s
    if s > 2.0:
        flag[0] = 1.0


# Reproducer (never remove): an accumulator only a condition after the loop reads was not written back
# (canonicalize review scans-2)
def test_an_accumulator_a_later_condition_reads_is_written_back():
    def reference(x, out, flag):
        out[:] = np.cumsum(x)
        flag[0] = 1.0

    check(total_read_by_a_condition, reference, {"N": 7}, x=np.ones(7), out=np.zeros(7), flag=np.zeros(1))


if __name__ == "__main__":
    test_split_recurrences_keep_a_factor_filled_before_the_loop()
    test_an_operand_index_assigned_in_the_loop_stays_per_iteration()
    test_a_shifted_operand_assigned_in_the_loop_stays_per_iteration()
    test_an_accumulated_element_picked_in_the_loop_runs()
    test_a_recurrence_stored_at_an_index_assigned_in_the_loop_stays()
    test_slots_of_one_array_and_a_second_array_lift_apart()
    test_the_scan_folds_in_the_accumulator_dtype()
    test_an_integer_accumulator_of_float_deltas_truncates_every_step()
    test_a_composite_carry_through_a_tasklet_lifts()
    test_a_composite_carry_under_two_inner_loops_keeps_the_values()
    test_an_accumulator_a_later_condition_reads_is_written_back()
