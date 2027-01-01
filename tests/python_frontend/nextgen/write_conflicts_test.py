# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""
Maps whose iterations write the same element give the result of the equivalent Python loop: reductions stay parallel, and
other maps run sequentially.
"""

import warnings

import numpy as np
import pytest

import dace
from dace.codegen.targets import cpp
from dace.sdfg import nodes

N = 200
DECLARATION = {"a": dace.float64[N], "b": dace.float64[N], "c": dace.float64[N], "k": dace.int64[N]}


def _arguments():
    generator = np.random.default_rng(0)
    return {"a": generator.random(N), "b": generator.random(N) / 8, "c": np.zeros(N), "k": generator.integers(0, 4, N)}


def _run(function):
    """Runs a program like the Python function, and returns its map schedules and conflict resolutions."""
    expected = _arguments()
    function(**expected)
    function.__annotations__ = DECLARATION
    program = dace.program(function)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg = program.to_sdfg(simplify=True)
    compiled = sdfg.compile()
    for _ in range(5):  # Data races do not always have an effect
        arguments = _arguments()
        compiled(**arguments)
        for name, value in arguments.items():
            assert np.allclose(value, expected[name]), name
    schedules = [node.map.schedule.name for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    messages = [str(warning.message) for warning in caught]
    assert not any("data race" in message for message in messages)
    assert ("Sequential" in schedules) == any("runs sequentially" in message for message in messages)
    return schedules, {edge.data.wcr for edge, _ in sdfg.all_edges_recursive() if _has_wcr(edge)}


def _has_wcr(edge):
    return isinstance(edge.data, dace.Memlet) and edge.data.wcr is not None


# Maps that run sequentially


def _overwrite(a, b, c, k):
    for i in dace.map[0:N]:
        b[0] = a[i]


def _overwrite_in_branch(a, b, c, k):
    for i in dace.map[0:N]:
        if a[i] > 0.5:
            b[0] = i


def _overwrite_slice(a, b, c, k):
    for i in dace.map[0:N]:
        b[0:4] = a[i]


def _different_constants(a, b, c, k):
    for i in dace.map[0:N]:
        if a[i] > 0.5:
            b[0] = 1
        else:
            b[0] = 2


def _scaled(a, b, c, k):
    for i in dace.map[0:N]:
        b[0] = b[0] * 0.5 + a[i]


def _floor_division(a, b, c, k):
    b[0] = 1e6
    for i in dace.map[0:N]:
        b[0] //= a[i] + 1.3


def _power(a, b, c, k):
    for i in dace.map[0:N]:
        b[0] **= a[i] + 0.5


def _floor_division_at_index(a, b, c, k):
    b[:] = 1e6
    for i in dace.map[0:N]:
        b[k[i]] //= a[i] + 1.3


def _different_updates(a, b, c, k):
    for i in dace.map[0:N]:
        b[0] += a[i]
        b[0] *= 0.5


def _different_updates_at_index(a, b, c, k):
    for i in dace.map[0:N]:
        b[k[i]] += a[i]
        b[k[i]] *= 0.5


def _different_updates_of_neighbors(a, b, c, k):
    for i in dace.map[0 : N - 1]:
        b[i] += a[i]
        b[i + 1] *= 0.5


def _limits(a, b, c, k):
    for i in dace.map[0:N]:
        b[0] = max(b[0], a[i])
        b[0] = min(b[0], 1 - a[i])


def _reset_before_update(a, b, c, k):
    for i in dace.map[0:N]:
        b[0] = 0
        b[0] += a[i]


def _prefix_sum(a, b, c, k):
    for i in dace.map[0:N]:
        b[0] += a[i]
        c[i] = b[0]


def _prefix_sum_before_update(a, b, c, k):
    for i in dace.map[0:N]:
        c[i] = b[0]
        b[0] += a[i]


def _update_depends_on_sum(a, b, c, k):
    for i in dace.map[0:N]:
        if b[0] < 20:
            b[0] += a[i]


def _windows_of_loop(a, b, c, k):
    for i in dace.map[0 : N - 3]:
        for j in range(3):
            b[i + j] = a[i]


def _neighbors(a, b, c, k):
    for i in dace.map[0 : N - 1]:
        b[i] = a[i]
        b[i + 1] = 2 * a[i]


@pytest.mark.parametrize(
    "function",
    [
        _overwrite,
        _overwrite_in_branch,
        _overwrite_slice,
        _different_constants,
        _scaled,
        _floor_division,
        _power,
        _floor_division_at_index,
        _different_updates,
        _different_updates_at_index,
        _different_updates_of_neighbors,
        _limits,
        _reset_before_update,
        _prefix_sum,
        _prefix_sum_before_update,
        _update_depends_on_sum,
        _windows_of_loop,
        _neighbors,
    ],
)
def test_order_dependent_map_runs_sequentially(function):
    schedules, _ = _run(function)
    assert "Sequential" in schedules


# Only the map that conflicts


def _rows(a, b, c, k):
    for i in dace.map[0:10]:
        for j in dace.map[0:20]:
            b[i] = a[20 * i + j]


def _columns(a, b, c, k):
    for i in dace.map[0:10]:
        for j in dace.map[0:20]:
            b[j] = a[20 * i + j]


@pytest.mark.parametrize("function, sequential", [(_rows, "j"), (_columns, "i")])
def test_only_the_conflicting_map_runs_sequentially(function, sequential):
    schedules, _ = _run(function)
    assert sorted(schedules) == ["Default", "Sequential"]
    sdfg = dace.program(function).to_sdfg(simplify=True)
    entries = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    names = [e.map.params[0] for e in entries if e.map.schedule == dace.ScheduleType.Sequential]
    assert len(names) == 1 and names[0].startswith(sequential)


# Maps that stay parallel


def _sum(a, b, c, k):
    for i in dace.map[0:N]:
        b[0] += a[i]


def _sum_and_difference(a, b, c, k):
    for i in dace.map[0:N]:
        b[0] += a[i]
        b[0] -= 2 * a[i]


def _histogram(a, b, c, k):
    for i in dace.map[0:N]:
        b[k[i]] += a[i]


def _separate_extrema(a, b, c, k):
    for i in dace.map[0:N]:
        b[0] = max(b[0], a[i])
        b[1] = min(b[1], a[i])


def _sum_of_windows(a, b, c, k):
    for i in dace.map[0 : N - 3]:
        for j in range(3):
            b[i + j] += a[i]


@pytest.mark.parametrize("function", [_sum, _sum_and_difference, _histogram, _separate_extrema, _sum_of_windows])
def test_reduction_stays_parallel(function):
    schedules, resolutions = _run(function)
    assert "Sequential" not in schedules and resolutions


def _tickets(a, b, c, k):
    for i in dace.map[0:N]:
        if k[0] < 1000:
            c[i] = dace.atomic.add(k, 0, 1) >= 0
        dace.atomic.max(k, 0, 1)


def _claimed_slots(a, b, c, k):
    for i in dace.map[0:N]:
        with dace.tasklet:
            count >> k(-1, lambda x, y: x + y)[0]
            out >> c(-1)[:]
            slot = count = 1
            out[slot] = 1


@pytest.mark.parametrize("function", [_tickets, _claimed_slots])
def test_atomic_updates_with_old_value_are_not_reported(function):
    """These programs synchronize the iterations themselves."""
    program = dace.program(function)
    arguments = _arguments() | {"k": np.zeros(N, np.int64)}
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*write conflict.*")
        sdfg = program.to_sdfg(*arguments.values(), simplify=True)
    maps = [node.map for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert maps and all(each.schedule == dace.ScheduleType.Default for each in maps)
    sdfg(**arguments)
    assert arguments["k"][0] == N
    assert arguments["c"].sum() == N


def _same_constant(a, b, c, k):
    for i in dace.map[0 : N - 3]:
        b[i] = 7
        b[i + 3] = 7


def _blocks(a, b, c, k):
    for i in dace.map[0 : N // 4]:
        for j in range(4):
            b[4 * i + j] = b[4 * i + j] * 0.5 + a[i]


def _block_slices(a, b, c, k):
    for i in dace.map[0 : N // 4]:
        b[4 * i : 4 * i + 4] = a[i]


def _groups_in_data(a, b, c, k):
    for i in dace.map[0:4]:
        first, last = 5 * k[i], 5 * k[i] + 5
        for j in dace.map[first:last]:
            b[j] = a[j] + i


def _groups_in_loop(a, b, c, k):
    for i in dace.map[0:4]:
        for j in range(5 * k[i], 5 * k[i] + 5):
            b[j] = a[j] + i


@pytest.mark.parametrize("function", [_groups_in_data, _groups_in_loop])
def test_bounds_from_data_are_not_a_conflict(function):
    """Whether iterations write the same element depends on the values in ``k``, as for ``b[k[i]] = a[i]``."""
    function.__annotations__ = DECLARATION
    arguments, expected = _arguments(), _arguments()
    arguments["k"][:4] = expected["k"][:4] = [2, 0, 3, 1]
    function(**expected)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*write conflict.*")
        sdfg = dace.program(function).to_sdfg(simplify=True)
    sdfg(**arguments)
    assert np.allclose(arguments["b"], expected["b"])


@pytest.mark.parametrize("function", [_same_constant, _blocks, _block_slices])
def test_map_without_conflict_is_unchanged(function):
    schedules, resolutions = _run(function)
    assert "Sequential" not in schedules and not resolutions


# Writes through views


def _halve(x):
    x[:] = x * 0.5 + 1


def _called_with_column(A, b):
    for i in dace.map[0:6]:
        _halve(A[:, i])


def _view_of_row(A, b):
    for i in dace.map[0:6]:
        row = A[i]
        row[:] = row * 0.5 + b


def _element_of_view(A, b):
    for i in dace.map[0:6]:
        part = A[i, 2:5]
        part[1] = b[i]


def _part_of_transpose(A, b):
    A.T[0:3][1] = 5.0


def _part_of_flat(A, b):
    A.reshape(-1)[10:15][0:2] += 5


def _row_of_all_iterations(A, b):
    for i in dace.map[0:6]:
        row = A[3]
        row[:] = b[i]


@pytest.mark.parametrize(
    "function, conflicts",
    [
        (_called_with_column, False),
        (_view_of_row, False),
        (_element_of_view, False),
        (_part_of_transpose, False),
        (_part_of_flat, False),
        (_row_of_all_iterations, True),
    ],
)
def test_writes_through_views(function, conflicts):
    generator = np.random.default_rng(0)
    A, b = generator.random((6, 6)), generator.random(6)
    expected = A.copy()
    function(expected, b)
    function.__annotations__ = {"A": dace.float64[6, 6], "b": dace.float64[6]}
    program = dace.program(function)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg = program.to_sdfg(simplify=True)
    assert any("write conflict" in str(warning.message) for warning in caught) == conflicts
    sdfg(A=A, b=b)
    assert np.allclose(A, expected)


@pytest.mark.parametrize("schedule", [dace.ScheduleType.Default, dace.ScheduleType.CPU_Persistent])
def test_same_symbol_in_every_iteration(schedule):
    """All iterations write the same value if it only depends on symbols that the map does not define."""
    size = dace.symbol("size")

    @dace.program
    def program(A: dace.int64[2], B: dace.int64[2]):
        for _ in dace.map[0:size] @ schedule:
            A[0] = size + 1
        for i in dace.map[0:size]:
            B[0] = i + size

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg = program.to_sdfg(simplify=False)
    assert sum("write conflict" in str(warning.message) for warning in caught) == 1
    schedules = [node.map.schedule for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert sorted(schedules, key=str) == sorted([schedule, dace.ScheduleType.Sequential], key=str)

    A, B = np.zeros(2, np.int64), np.zeros(2, np.int64)
    sdfg(A=A, B=B, size=5)
    assert A[0] == 6 and B[0] == 9


def test_conflict_resolution_through_view():
    """A write with a conflict resolution into a view, such as the argument of a called program, is no conflict."""

    @dace.program
    def accumulate(values: dace.float64[N], result: dace.float64[1]):
        for i in dace.map[0:N]:
            with dace.tasklet:
                value << values[i]
                out >> result(1, lambda x, y: x + y)[0]
                out = value

    @dace.program
    def program(a: dace.float64[N], b: dace.float64[4]):
        for j in dace.map[0:4]:
            accumulate(a, b[j : j + 1])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdfg = program.to_sdfg(simplify=False)
    assert not any("write conflict" in str(warning.message) for warning in caught)
    schedules = [node.map.schedule.name for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert len(schedules) == 2 and "Sequential" not in schedules

    a, b = np.random.default_rng(0).random(N), np.zeros(4)
    sdfg(a=a, b=b)
    assert np.allclose(b, a.sum())


def test_index_array_with_new_axis():
    """The new axis adds a map parameter with a single iteration, which the subset does not contain."""

    @dace.program
    def program(A: dace.float64[6, 6], rows: dace.int64[3]):
        return A[rows[:, None]]

    A, rows = np.random.default_rng(0).random((6, 6)), np.array([4, 0, 2])
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*write conflict.*")
        assert np.array_equal(program(A, rows), A[rows[:, None]])


def test_symbolic_blocks_do_not_conflict():
    M, K = dace.symbol("M", positive=True), dace.symbol("K", positive=True)

    @dace.program
    def program(a: dace.float64[M, K], b: dace.float64[M * K]):
        for i, j in dace.map[0:M, 0:K]:
            b[i * K + j] = b[i * K + j] * 0.5 + a[i, j]

    a, b = np.random.default_rng(0).random((5, 7)), np.ones(35)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*write conflict.*")
        sdfg = program.to_sdfg(simplify=True)
    sdfg(a=a, b=b, M=5, K=7)
    assert np.allclose(b, 0.5 + a.reshape(-1))


# Schedule trees


def _update_in_map(schedule):
    sdfg = dace.SDFG(f"update_in_{schedule.name}_map")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    state = sdfg.add_state()
    state.add_mapped_tasklet(
        "update",
        {"i": "0:8"},
        {"a": dace.Memlet("A[i]"), "x": dace.Memlet("s[0]")},
        "o = x * 0.5 + a",
        {"o": dace.Memlet("s[0]")},
        schedule=schedule,
        external_edges=True,
    )
    return sdfg


@pytest.mark.parametrize("schedule", [dace.ScheduleType.Sequential, dace.ScheduleType.CPU_Multicore])
def test_sdfg_keeps_its_dataflow_as_a_tree(schedule):
    """The conversion of an SDFG to a schedule tree and back neither resolves nor reports conflicts."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*write conflict.*")
        sdfg = _update_in_map(schedule).as_schedule_tree().as_sdfg()
    entry = next(node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry))
    assert entry.map.schedule == schedule
    assert not any(_has_wcr(edge) for edge, _ in sdfg.all_edges_recursive())
    if schedule == dace.ScheduleType.Sequential:
        A, s, expected = np.arange(8.0), np.ones(1), 1.0
        for value in A:
            expected = expected * 0.5 + value
        sdfg(A=A, s=s)
        assert s[0] == expected


def test_conflict_resolution_into_view_in_map_is_atomic():
    """
    The iterations of a parallel map that write into a view inside of the map update the same memory: the view of
    a row exists before the graph is simplified.
    """

    @dace.program
    def program(A: dace.float64[3, 6], indices: dace.int64[N]):
        for k in range(3):
            np.add.at(A[k], indices, 1)

    sdfg = program.to_sdfg(simplify=False)
    resolved = [(state, edge) for state in sdfg.states() for edge in state.edges() if edge.data.wcr is not None]
    assert resolved and all(cpp.is_write_conflicted(state, edge) for state, edge in resolved)

    A = np.zeros((3, 6))
    sdfg(A=A, indices=np.full(N, 2))
    assert np.array_equal(A[:, 2], [N, N, N]) and A.sum() == 3 * N


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
