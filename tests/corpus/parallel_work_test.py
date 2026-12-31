# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``parallel_work``: the share of work in parallel regions and how often they are entered, on SDFGs built by hand."""

import pytest

import dace
from dace import dtypes
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.memlet import Memlet
from dace.properties import CodeBlock
from dace.sdfg.state import BreakBlock, ConditionalBlock, ControlFlowRegion, LoopRegion
from tests.corpus.parallel_work import ParallelWork, parallel_work, sized

N, M = 10, 7
VALUES = {"N": N, "M": M}


def program(name: str) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    for symbol in VALUES:
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("A", ["N", "M"], dace.float64)
    sdfg.add_array("bound", ["N"], dace.int64)
    return sdfg


def loop(region: ControlFlowRegion, variable: str, end: str, begin: str = "0") -> LoopRegion:
    """``for variable in range(begin, end)`` as the only block of ``region``."""
    block = LoopRegion(
        f"loop_{variable}", f"{variable} < {end}", variable, f"{variable} = {begin}", f"{variable} = {variable} + 1"
    )
    region.add_node(block, is_start_block=True)
    return block


def mapped(
    region: ControlFlowRegion, ranges: dict[str, str], at: str, tasklets: int = 1, start: bool = True, **options
):
    """A state with a map over ``ranges`` that writes ``A[at]`` with ``tasklets`` tasklets."""
    state = region.add_state("compute", is_start_block=start)
    entry, exit_node = state.add_map("elements", ranges, **options)
    for number in range(tasklets):
        write(state, at, entry, exit_node)
    return state


def write(state: dace.SDFGState, at: str, entry=None, exit_node=None) -> None:
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1")
    target = state.add_write("A")
    if entry is None:
        state.add_edge(tasklet, "o", target, None, Memlet(f"A[{at}]"))
        return
    state.add_edge(entry, None, tasklet, None, Memlet())
    state.add_memlet_path(tasklet, exit_node, target, src_conn="o", memlet=Memlet(f"A[{at}]"))


def numbers(sdfg: dace.SDFG) -> tuple[int, int, int]:
    work = parallel_work(sdfg, VALUES)
    assert not work.unknown, work.lines()
    return work.total, work.parallel, work.entries


def test_fused_and_split_maps_cover_the_same_work():
    fused, split = program("fused"), program("split")
    mapped(fused, {"i": "0:N"}, "i, 0", tasklets=2)
    first = mapped(split, {"i": "0:N"}, "i, 0")
    split.add_edge(first, mapped(split, {"i": "0:N"}, "i, 1", start=False), dace.InterstateEdge())
    assert numbers(fused) == (2 * N, 2 * N, 1)
    assert numbers(split) == (2 * N, 2 * N, 2)
    assert parallel_work(fused, VALUES).coverage == parallel_work(split, VALUES).coverage == 1


def test_an_inner_parallel_loop_enters_its_region_once_per_outer_iteration():
    """Both cover everything: only the entries tell them apart."""
    outer, inner = program("outer"), program("inner")
    state = outer.add_state("compute")
    entry, exit_node = state.add_map("rows", {"i": "0:N"})
    inside, inside_exit = state.add_map("columns", {"j": "0:M"}, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet("one", {}, {"o"}, "o = 1")
    state.add_edge(entry, None, inside, None, Memlet())
    state.add_edge(inside, None, tasklet, None, Memlet())
    state.add_memlet_path(tasklet, inside_exit, exit_node, state.add_write("A"), src_conn="o", memlet=Memlet("A[i, j]"))
    mapped(loop(inner, "i", "N"), {"j": "0:M"}, "i, j")
    assert numbers(outer) == (N * M, N * M, 1)
    assert numbers(inner) == (N * M, N * M, N)


def test_work_outside_of_every_map_lowers_the_coverage():
    sdfg = program("partly")
    write(loop(sdfg, "i", "N").add_state("compute"), "i, 0")
    sdfg.add_edge(sdfg.start_block, mapped(sdfg, {"i": "0:N", "j": "0:3"}, "i, j", start=False), dace.InterstateEdge())
    assert numbers(sdfg) == (4 * N, 3 * N, 1)
    assert parallel_work(sdfg, VALUES).coverage == 0.75


def test_a_sequential_map_is_no_parallel_region():
    sdfg = program("sequential")
    mapped(sdfg, {"i": "0:N"}, "i, 0", schedule=dtypes.ScheduleType.Sequential)
    assert numbers(sdfg) == (N, 0, 0)


@pytest.mark.parametrize("clause", [{"omp_parallel_if": "0 > 1024"}, {"num_threads": 1}])
@pytest.mark.parametrize("schedule", [dtypes.ScheduleType.CPU_Multicore, dtypes.ScheduleType.CPU_Persistent])
def test_a_team_of_one_thread_is_no_parallel_region(clause: dict, schedule: dtypes.ScheduleType) -> None:
    """A strip-mined tile loop ran under ``if(false)`` and counted as shared out."""
    sdfg = program("alone")
    state = mapped(sdfg, {"i": "0:N"}, "i, 0", schedule=schedule)
    (entry,) = [node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry)]
    if "num_threads" in clause:
        entry.map.schedule = entry.map.schedule.replace(**clause)
    else:
        entry.map.omp_parallel_if = clause["omp_parallel_if"]
    assert numbers(sdfg) == (N, 0, 0)


def test_a_condition_on_the_size_keeps_a_region_parallel() -> None:
    sdfg = program("large_enough")
    state = mapped(sdfg, {"i": "0:N"}, "i, 0", schedule=dtypes.ScheduleType.CPU_Multicore)
    (entry,) = [node for node in state.nodes() if isinstance(node, dace.nodes.MapEntry)]
    entry.map.omp_parallel_if = "N >= 256"
    assert numbers(sdfg) == (N, N, 1)


def test_a_triangular_nest_is_counted_exactly():
    """The last row is empty, so it starts no team."""
    sdfg = program("triangle")
    mapped(loop(sdfg, "i", "N"), {"j": "i + 1:N"}, "j, 0")
    pairs = N * (N - 1) // 2
    assert numbers(sdfg) == (pairs, pairs, N - 1)


def test_a_lifted_fill_keeps_the_work_of_its_map():
    sdfg = program("filled")
    state = sdfg.add_state("fill")
    node = FillLibraryNode("zeros", value=0)
    state.add_edge(node, node.OUTPUT_CONNECTOR_NAME, state.add_write("A"), None, Memlet("A[0:N, 0:M]"))
    assert numbers(sdfg) == (N * M, N * M, 1)


def test_values_reach_nested_sdfgs_and_assigned_symbols():
    sdfg, inner = program("outside"), dace.SDFG("inside")
    inner.add_symbol("count", dace.int64)
    inner.add_array("A", ["count", 1], dace.float64)
    mapped(inner, {"i": "0:count"}, "i, 0")
    sdfg.add_symbol("twice", dace.int64)
    sdfg.add_array("B", ["twice", 1], dace.float64)
    before, state = sdfg.add_state("before", is_start_block=True), sdfg.add_state("call")
    sdfg.add_edge(before, state, dace.InterstateEdge(assignments={"twice": "2 * N"}))
    node = state.add_nested_sdfg(inner, {}, {"A"}, symbol_mapping={"count": "twice"})
    state.add_edge(node, "A", state.add_write("B"), None, Memlet("B[0:twice, 0]"))
    assert numbers(sdfg) == (2 * N, 2 * N, 1)


def test_a_loop_sized_by_data_is_named_and_not_counted():
    sdfg = program("sized_by_data")
    rows = loop(sdfg, "i", "N")
    mapped(rows, {"j": "0:M"}, "i, j")
    before = rows.start_block
    read = rows.add_state("read", is_start_block=True)
    sdfg.add_symbol("last", dace.int64)
    rows.add_edge(read, before, dace.InterstateEdge(assignments={"last": "bound[i]"}))
    entries = rows.add_state("entries")
    rows.add_edge(before, entries, dace.InterstateEdge())
    mapped_columns, columns_exit = entries.add_map("columns", {"j": "0:last"})
    write(entries, "i, j", mapped_columns, columns_exit)

    work = parallel_work(sdfg, VALUES)
    assert (work.total, work.parallel) == (N * M, N * M)
    assert work.entries == 2 * N, "the team of a map of unknown size still starts once per row"
    ((name, columns),) = work.unknown.items()
    assert name == "columns" and "last" in columns.reason and columns.parallel
    assert columns.iteration == ParallelWork(total=1, parallel=1)
    assert not work.sequential_loops()


@pytest.mark.parametrize("kind", ["while", "break"])
def test_a_loop_without_a_trip_count_is_named_and_not_counted(kind):
    sdfg = program(kind)
    if kind == "while":
        block = LoopRegion("search", "bound[0] > 0")
        sdfg.add_node(block, is_start_block=True)
    else:
        block = loop(sdfg, "i", "N")
        stop = ConditionalBlock("found")
        block.add_node(stop)
        leave = ControlFlowRegion("leave", sdfg=sdfg)
        leave.add_node(BreakBlock("stop"), is_start_block=True)
        stop.add_branch(CodeBlock("bound[i] > 0"), leave)
    compute = mapped(block, {"j": "0:M"}, "0, j")
    if kind == "break":
        block.add_edge(compute, stop, dace.InterstateEdge())

    work = parallel_work(sdfg, VALUES)
    assert (work.total, work.parallel, work.entries) == (0, 0, 0)
    ((name, search),) = work.unknown.items()
    assert name == block.label and search.reason == {"while": "a while loop", "break": "an early exit"}[kind]
    iteration = work.sequential_loops()[name]
    assert (iteration.total, iteration.parallel, iteration.entries) == (M, M, 1)


def test_only_the_branches_the_values_allow_count():
    sdfg = program("branches")
    choice = ConditionalBlock("choice")
    sdfg.add_node(choice, is_start_block=True)
    for condition, extent in (("N > 100", 100), ("bound[0] > 0", 5), (None, 3)):
        branch = ControlFlowRegion(f"take_{extent}", sdfg=sdfg)
        mapped(branch, {"i": f"0:{extent}"}, "i, 0")
        choice.add_branch(None if condition is None else CodeBlock(condition), branch)
    assert numbers(sdfg) == (5 + 3, 5 + 3, 2)
    everything = parallel_work(sdfg, sized(sdfg, N), every_branch=True)
    assert (everything.total, everything.entries) == (100 + 5 + 3, 3)


def test_a_symbol_without_a_value_is_an_error():
    sdfg = program("missing")
    mapped(sdfg, {"i": "0:N"}, "i, 0")
    with pytest.raises(ValueError, match="'N'"):
        parallel_work(sdfg, {"M": M})


if __name__ == "__main__":
    test_fused_and_split_maps_cover_the_same_work()
    test_an_inner_parallel_loop_enters_its_region_once_per_outer_iteration()
    test_work_outside_of_every_map_lowers_the_coverage()
    test_a_sequential_map_is_no_parallel_region()
    test_a_triangular_nest_is_counted_exactly()
    test_a_lifted_fill_keeps_the_work_of_its_map()
    test_values_reach_nested_sdfgs_and_assigned_symbols()
    test_a_loop_sized_by_data_is_named_and_not_counted()
    test_a_loop_without_a_trip_count_is_named_and_not_counted("while")
    test_a_loop_without_a_trip_count_is_named_and_not_counted("break")
    test_only_the_branches_the_values_allow_count()
    test_a_symbol_without_a_value_is_an_error()
