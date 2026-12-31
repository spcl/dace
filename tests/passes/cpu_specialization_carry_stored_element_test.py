# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CarryStoredElement: a loop that reads what its last iteration stored takes it from a scalar."""

import numpy as np
import pytest

import dace
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.carry_stored_element import CarryStoredElement
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def smoothed(a: dace.float64[N]):
    for j in range(N - 1):
        a[j + 1] = (a[j + 1] + a[j]) / 9.0


@dace.program
def backwards(a: dace.float64[N]):
    for j in range(N - 2, -1, -1):
        a[j] = 0.5 * a[j + 1] * a[j + 1] + a[j]


@dace.program
def two_arrays(a: dace.float64[N], b: dace.float64[N]):
    for j in range(1, N):
        last_a = a[j - 1]
        last_b = b[j - 1]
        a[j] = 0.5 * last_a + last_b
        b[j] = 0.25 * last_b * last_b + last_a


@dace.program
def two_apart(a: dace.float64[N]):
    for j in range(2, N):
        a[j] = 0.5 * a[j - 2] * a[j - 2] + a[j]


@dace.program
def one_element(a: dace.float64[N]):
    for j in range(N - 1):
        a[0] = 0.5 * a[0] * a[0] + a[j + 1]


@dace.program
def by_unknown_distance(a: dace.float64[N], k: dace.int64):
    for j in range(k, N):
        a[j] = 0.5 * a[j - k] * a[j - k] + a[j]


# Reproducer (never remove): the host loop reloaded what it had stored two iterations before (scan_strided_2 and
# fission_dep_const_offset, 1.35 and 1.38 times dace-extended 1.1.10 on an RTX 3090)
@dace.program
def strided_sum(a: dace.float64[N]):
    for j in range(2, N):
        a[j] = a[j - 2] + a[j]


@dace.program
def one_and_three(a: dace.float64[N]):
    for j in range(3, N):
        a[j] = 0.5 * a[j - 1] - a[j - 3] + a[j]


@pytest.mark.parametrize("n", [1, 2, 3, 4, 9])
@pytest.mark.parametrize("program, depth", [(two_apart, 2), (strided_sum, 2), (one_and_three, 3)])
def test_elements_stored_several_iterations_back_are_read_from_scalars(program, depth: int, n: int) -> None:
    sdfg = program.to_sdfg(simplify=True)
    assert CarryStoredElement().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert sum("_carried" in name for name in sdfg.arrays) == depth
    assert loops_reading(sdfg, "a") == 0
    got = np.random.default_rng(0).random(n)
    expected = got.copy()
    if program is one_and_three:
        for j in range(3, n):
            expected[j] = 0.5 * expected[j - 1] - expected[j - 3] + expected[j]
    else:
        for j in range(2, n):
            back = expected[j - 2]
            expected[j] = (0.5 * back * back if program is two_apart else back) + expected[j]
    sdfg(a=got, N=n)
    np.testing.assert_allclose(got, expected, rtol=1e-14)


# The old value is read by a tasklet the store does not depend on, so only the order of the state keeps it old
def test_a_reader_beside_the_store_sees_the_value_of_the_last_iteration() -> None:
    sdfg = dace.SDFG("reader_beside_the_store")
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [N], dace.float64)
    loop = LoopRegion("loop", "j < N", "j", "j = 1", "j = j + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    store = body.add_tasklet("store", {"v"}, {"o"}, "o = 2.0 * v")
    body.add_edge(body.add_read("c"), None, store, "v", dace.Memlet("c[j]"))
    written = body.add_access("a")
    body.add_edge(store, "o", written, None, dace.Memlet("a[j]"))
    reader = body.add_tasklet("reader", {"v"}, {"o"}, "o = v")
    old = body.add_read("a")
    body.add_edge(old, None, reader, "v", dace.Memlet("a[j - 1]"))
    body.add_edge(reader, "o", body.add_write("b"), None, dace.Memlet("b[j]"))
    assert CarryStoredElement().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    a, b, c = np.arange(5.0), np.zeros(5), np.arange(10.0, 15.0)
    sdfg(a=a, b=b, c=c, N=5)
    np.testing.assert_array_equal(b, [0, 0, 22, 24, 26])


def loops_reading(sdfg: dace.SDFG, name: str) -> int:
    """How many reads of ``name`` at an element other than the stored one are left in the loops."""
    found = 0
    for nested in sdfg.all_sdfgs_recursive():
        for region in nested.all_control_flow_regions():
            for state in region.states() if isinstance(region, LoopRegion) else ():
                written = {str(e.data.subset) for n in state.data_nodes() if n.data == name for e in state.in_edges(n)}
                reads = [e for n in state.data_nodes() if n.data == name for e in state.out_edges(n)]
                found += sum(str(e.data.subset) not in written for e in reads if not e.data.is_empty())
    return found


@pytest.mark.parametrize("n", [1, 2, 9])
@pytest.mark.parametrize("program, arrays", [(smoothed, 1), (backwards, 1), (two_arrays, 2)])
def test_the_stored_element_is_read_from_a_scalar(program, arrays: int, n: int) -> None:
    """seidel_2d took 1.6 times as long since GCC no longer removes the load. An empty loop loads nothing: with ``n``
    of 1 the element before the first store does not exist for ``backwards``."""
    sdfg = program.to_sdfg(simplify=True)
    assert CarryStoredElement().apply_pass(sdfg, {}) == arrays
    sdfg.validate()
    names = ("a", "b")[:arrays]
    assert [loops_reading(sdfg, name) for name in names] == [0] * arrays
    got = {name: np.random.default_rng(i).random(n) for i, name in enumerate(names)}
    expected = {name: value.copy() for name, value in got.items()}
    reference(program.name, n, **expected)
    sdfg(**got, N=n)
    for name in names:
        np.testing.assert_allclose(got[name], expected[name], rtol=1e-14)


def reference(name: str, n: int, a: np.ndarray, b: np.ndarray | None = None) -> None:
    if name.endswith("smoothed"):
        for j in range(n - 1):
            a[j + 1] = (a[j + 1] + a[j]) / 9.0
    elif name.endswith("backwards"):
        for j in range(n - 2, -1, -1):
            a[j] = 0.5 * a[j + 1] * a[j + 1] + a[j]
    else:
        for j in range(1, n):
            a[j], b[j] = 0.5 * a[j - 1] + b[j - 1], 0.25 * b[j - 1] * b[j - 1] + a[j - 1]


@pytest.mark.parametrize("program", [one_element, by_unknown_distance])
def test_another_element_than_the_last_stored_one_stays_in_memory(program) -> None:
    sdfg = program.to_sdfg(simplify=True)
    assert CarryStoredElement().apply_pass(sdfg, {}) is None


@dace.program
def swept(a: dace.float64[N, N]):
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            a[i, j] = (a[i - 1, j] + a[i + 1, j] + a[i, j - 1] + a[i, j + 1]) / 4.0


def test_the_cpu_target_carries_the_element() -> None:
    sdfg = swept.to_sdfg(simplify=True)
    canonicalize(sdfg)
    finalize_for_target(sdfg, "cpu")
    assert any("_carried" in name for nested in sdfg.all_sdfgs_recursive() for name in nested.arrays)
    a = np.random.default_rng(0).random((33, 33))
    expected = a.copy()
    for i in range(1, 32):
        for j in range(1, 32):
            expected[i, j] = (expected[i - 1, j] + expected[i + 1, j] + expected[i, j - 1] + expected[i, j + 1]) / 4.0
    sdfg(a=a, N=33)
    np.testing.assert_allclose(a, expected, rtol=1e-13)


@dace.program
def squared_beside_a_kernel(a: dace.float64[N], e: dace.float64[N]):
    for i in range(1, N):
        e[i] = e[i - 1] * e[i - 1]
    for i in range(N):
        a[i] = 2.0 * a[i]


# Reproducer (never remove): the host loop of a GPU program loaded what it had just stored (tsvc_2_s222, 2.1 times
# dace-extended 1.1.10 on an RTX 3090, since GCC host builds go without predictive commoning)
def test_the_gpu_target_carries_the_element_of_a_host_loop() -> None:
    sdfg = squared_beside_a_kernel.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    assert any("_carried" in name for name in sdfg.arrays)


@pytest.mark.gpu
def test_the_carried_host_loop_keeps_its_values() -> None:
    import cupy

    sdfg = squared_beside_a_kernel.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    a, e = np.random.default_rng(0).random(9), np.linspace(0.99, 0.1, 9)
    expected = 2.0 * a, e[0] ** (2.0 ** np.arange(9))
    got = cupy.asarray(a), cupy.asarray(e)
    sdfg(a=got[0], e=got[1], N=9)
    np.testing.assert_allclose(got[0].get(), expected[0], rtol=1e-14)
    np.testing.assert_allclose(got[1].get(), expected[1], rtol=1e-12)


@dace.program
def column_sums(a: dace.float64[N, N]):
    for i in range(N):
        for j in range(1, N):
            a[i, j] = a[i, j - 1] * a[i, j] + 1.0


def test_a_loop_inside_a_kernel_keeps_its_element_in_memory() -> None:
    sdfg = column_sums.to_sdfg(simplify=True)
    canonicalize(sdfg, target="gpu")
    offload_to_gpu(sdfg)
    finalize_for_target(sdfg, "gpu")
    assert not any("_carried" in name for nested in sdfg.all_sdfgs_recursive() for name in nested.arrays)


@dace.program
def scan(a: dace.float64[N], s: dace.float64[N]):
    for k in range(N):
        if k == 0:
            s[k] = 0.5 * a[k]
        else:
            s[k] = 0.5 * s[k - 1] + a[k]


@dace.program
def switched(a: dace.float64[N], s: dace.float64[N]):
    for k in range(1, N):
        if k % 3 == 0:
            s[k] = 0.5 * s[k - 1] + a[k]
        else:
            s[k] = s[k - 1] - a[k]


@pytest.mark.parametrize("n", [1, 2, 9])
@pytest.mark.parametrize("program", [scan, switched])
def test_a_scan_that_branches_reads_the_stored_element_from_a_scalar(program, n: int) -> None:
    """column_scan_nproma_nlev waited for its own store: its first iteration is a branch of the body. ``scan`` has no
    element before the first one, ``switched`` reads it in every branch."""
    sdfg = program.to_sdfg(simplify=True)
    assert CarryStoredElement().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert loops_reading(sdfg, "s") == 0
    a = np.random.default_rng(0).random(n)
    got = np.random.default_rng(1).random(n)
    expected = got.copy()
    for k in range(0 if program is scan else 1, n):
        if program is scan:
            expected[k] = 0.5 * a[k] if k == 0 else 0.5 * expected[k - 1] + a[k]
        else:
            expected[k] = 0.5 * expected[k - 1] + a[k] if k % 3 == 0 else expected[k - 1] - a[k]
    sdfg(a=a, s=got, N=n)
    np.testing.assert_allclose(got, expected, rtol=1e-14)


@dace.program
def restarted(a: dace.float64[N], s: dace.float64[N]):
    for k in range(N):
        if a[k] > 0.5:
            s[k] = a[k]
        else:
            s[k] = s[k - 1] + a[k]


@dace.program
def only_sometimes(a: dace.float64[N], s: dace.float64[N]):
    for k in range(1, N):
        if a[k] > 0.5:
            s[k] = s[k - 1] + a[k]


@pytest.mark.parametrize("program", [restarted, only_sometimes])
def test_a_branch_that_may_not_give_the_next_iteration_its_element_stays_in_memory(program) -> None:
    """``restarted`` may or may not read an element before the first one, ``only_sometimes`` may store none."""
    sdfg = program.to_sdfg(simplify=True)
    assert CarryStoredElement().apply_pass(sdfg, {}) is None


def test_an_element_folded_into_another_array_is_not_carried() -> None:
    """``s += x[i]`` as an edge from ``x`` to ``s``: read from the scalar, the edge stored the element and lost the sum."""
    sdfg = dace.SDFG("folded_element")
    sdfg.add_array("x", [10], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    loop = LoopRegion("steps", "i < 9", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    read = state.add_read("x")
    tasklet = state.add_tasklet("next", {"a"}, {"b"}, "b = a + 1")
    state.add_edge(read, None, tasklet, "a", dace.Memlet("x[i]"))
    state.add_edge(tasklet, "b", state.add_write("x"), None, dace.Memlet("x[i+1]"))
    fold = dace.Memlet(data="s", subset="0", other_subset="i", wcr="lambda a, b: a + b")
    state.add_edge(read, None, state.add_write("s"), None, fold)
    CarryStoredElement().apply_pass(sdfg, {})
    x, s = np.zeros(10), np.zeros(1)
    sdfg(x=x, s=s)
    assert s[0] == 36


if __name__ == "__main__":
    for size in (1, 2, 9):
        for case, count in ((smoothed, 1), (backwards, 1), (two_arrays, 2)):
            test_the_stored_element_is_read_from_a_scalar(case, count, size)
    for size in (1, 2, 3, 4, 9):
        for case, depth in ((two_apart, 2), (strided_sum, 2), (one_and_three, 3)):
            test_elements_stored_several_iterations_back_are_read_from_scalars(case, depth, size)
    for case in (one_element, by_unknown_distance):
        test_another_element_than_the_last_stored_one_stays_in_memory(case)
    test_a_reader_beside_the_store_sees_the_value_of_the_last_iteration()
    test_the_cpu_target_carries_the_element()
    test_the_gpu_target_carries_the_element_of_a_host_loop()
    test_the_carried_host_loop_keeps_its_values()
    test_a_loop_inside_a_kernel_keeps_its_element_in_memory()
    for size in (1, 2, 9):
        for case in (scan, switched):
            test_a_scan_that_branches_reads_the_stored_element_from_a_scalar(case, size)
    for case in (restarted, only_sometimes):
        test_a_branch_that_may_not_give_the_next_iteration_its_element_stays_in_memory(case)
