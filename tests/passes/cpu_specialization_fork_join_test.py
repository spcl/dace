# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""The CPU fork/join cost model and the transfer selection that follows it.

Pins the decisions of
:class:`~dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes.DecideCpuParallelAxes`
and of :func:`~dace.libraries.standard.helper.transfer_runs_on_one_core`, which a copy / fill reads when it picks
its implementation and the schedule of its element map -- the homes of "make it sequential again" on CPU. The canonical form these run on is the
maximally parallel one, so every assertion here is about what the SPECIALIZATION takes away, never
about what canonicalization produced.

Kernel shapes referenced by name below (all measured on a 72-thread node, LEN_2D=768):
``s115``   ``for j: map i in j+1:LEN_2D``  -- 768 regions per call, ~100% team startup.
``s119``   ``for i: map j in 1:LEN_2D``    -- same shape, 767 regions.
jacobi/heat ``for t: map[i, j] over N x N`` -- must KEEP its map: the work per entry outgrows the
number of entries, which is exactly what separates it from the two above.
"""

import re

import numpy as np
import pytest

import dace
from dace import dtypes
from dace.libraries.standard.helper import transfer_runs_on_one_core
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.copy.select import select_copy_implementation
from dace.libraries.standard.nodes.fill import FillLibraryNode
from dace.libraries.standard.nodes.fill.select import select_fill_implementation
from dace.libraries.standard.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import DecideCpuParallelAxes

N = dace.symbol("N")
M = dace.symbol("M")

#: Literal iteration counts either side of ``SMALL_CONSTANT_EXTENT`` (64), far enough out that no rounding decides.
BELOW_BREAK_EVEN = 32
ABOVE_BREAK_EVEN = 2048


def map_state(container, sdfg, label, ranges, schedule=dtypes.ScheduleType.Default):
    """A state whose only content is one mapped ``a[...] = 1.0`` tasklet over ``ranges``."""
    state = container.add_state(label, is_start_block=len(container.nodes()) == 0)
    index = ", ".join(ranges)
    state.add_mapped_tasklet(
        label,
        {f"__i{i}": r for i, r in enumerate(ranges)},
        {},
        "out = 1.0",
        {"out": dace.Memlet(f"a[{','.join(f'__i{i}' for i in range(len(ranges)))}]")},
        schedule=schedule,
        external_edges=True,
    )
    assert index  # ranges must be non-empty
    return state


def loop(container, label, end, var="it"):
    """A ``for var in 0:end`` LoopRegion added to ``container``."""
    region = LoopRegion(
        label,
        initialize_expr=f"{var} = 0",
        condition_expr=f"{var} < {end}",
        update_expr=f"{var} = {var} + 1",
        loop_var=var,
    )
    container.add_node(region, is_start_block=len(container.nodes()) == 0)
    return region


def one_map_sdfg(name, shape, ranges, loop_end=None, schedule=dtypes.ScheduleType.Default):
    """An SDFG holding one map, optionally wrapped in a ``for it in 0:loop_end`` loop."""
    sdfg = dace.SDFG(name)
    for dim in shape:
        for sym in dace.symbolic.free_symbols_and_functions(dim):
            label = str(sym)
            if label not in sdfg.symbols and label not in sdfg.arrays:
                sdfg.add_symbol(label, dace.int64)
    sdfg.add_array("a", shape, dace.float64)
    if loop_end is not None and str(loop_end) not in sdfg.symbols and not str(loop_end).isdigit():
        sdfg.add_symbol(str(loop_end), dace.int64)
    container = sdfg if loop_end is None else loop(sdfg, "outer", loop_end)
    map_state(container, sdfg, "body", ranges, schedule)
    sdfg.validate()
    return sdfg


def schedules(sdfg):
    """Every map label -> schedule in ``sdfg``."""
    return {n.map.label: n.map.schedule for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)}


def test_map_below_break_even_goes_sequential():
    """A constant trip count under the threshold cannot pay for a fork/join, at any nesting."""
    sdfg = one_map_sdfg("small_top_level", [BELOW_BREAK_EVEN], [f"0:{BELOW_BREAK_EVEN}"])
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert schedules(sdfg)["body_map"] == dtypes.ScheduleType.Sequential


def test_map_above_break_even_stays_parallel():
    """A constant trip count above the threshold keeps its region."""
    sdfg = one_map_sdfg("large_top_level", [ABOVE_BREAK_EVEN], [f"0:{ABOVE_BREAK_EVEN}"])
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert schedules(sdfg)["body_map"] == dtypes.ScheduleType.CPU_Multicore


def test_symbolic_extent_stays_parallel():
    """A symbolic extent not provably below break-even keeps its parallel map: a symbol is assumed big."""
    sdfg = one_map_sdfg("symbolic_top_level", [N], ["0:N-1"])
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    entry = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert entry.map.schedule == dtypes.ScheduleType.CPU_Multicore


# Reproducer: TRS4 S re-enters symbolic 12 -- 48-trip maps hundreds of times and pays for a full team on every entry.
def test_a_symbolic_map_enters_a_team_only_when_its_runtime_extent_pays_for_one():
    """A symbolic extent is not necessarily large. Preserve the parallel map for large inputs, but let small inputs
    take OpenMP's serial path instead of choosing one of those costs statically."""
    with dace.config.set_temporary("compiler", "cpu", "parallel_min_work_per_region", value=256):
        sdfg = one_map_sdfg("symbolic_runtime_guard", [N], ["0:N"], loop_end=N)
        DecideCpuParallelAxes().apply_pass(sdfg, {})
        code = "\n".join(obj.clean_code for obj in sdfg.generate_code() if obj.language == "cpp")
    pragma = next(line.strip() for line in code.splitlines() if line.strip().startswith("#pragma omp parallel for"))
    assert re.search(r"\bif\(", pragma), pragma

    sdfg = dace.SDFG.from_json(sdfg.to_json())
    program = sdfg.compile()
    for count in (12, 4096):
        result = np.zeros(count)
        program(a=result, N=count)
        assert np.array_equal(result, np.ones(count))


# Reproducer: velocity_tendencies' level loop (nlev = 90) ran on one thread once a fill map sat beside its body's
# map: the work guard counted the levels only, ``90 >= 256`` failed at run time.
def test_the_work_guard_counts_every_sequential_map_of_the_body():
    """Two sequential maps over ``M`` in the body of a map over ``N``: the guard counts ``N * 2 * M`` iterations."""
    sdfg = dace.SDFG("guard_sibling_maps")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("a", [N, M], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("levels", {"i": "0:N"})
    write = state.add_write("a")
    for name in ("fill", "body"):
        entry, exit_node = state.add_map(name, {"j": "0:M"}, schedule=dtypes.ScheduleType.Sequential)
        tasklet = state.add_tasklet(name, {}, {"out"}, "out = 1.0")
        state.add_nedge(outer_entry, entry, dace.Memlet())
        state.add_nedge(entry, tasklet, dace.Memlet())
        state.add_edge(tasklet, "out", exit_node, "IN_a", dace.Memlet("a[i, j]"))
        exit_node.add_in_connector("IN_a")
        exit_node.add_out_connector("OUT_a")
        state.add_edge(exit_node, "OUT_a", outer_exit, f"IN_a_{name}", dace.Memlet("a[i, 0:M]"))
        outer_exit.add_in_connector(f"IN_a_{name}")
        outer_exit.add_out_connector(f"OUT_a_{name}")
        state.add_edge(outer_exit, f"OUT_a_{name}", write, None, dace.Memlet("a[0:N, 0:M]"))
    with dace.config.set_temporary("compiler", "cpu", "parallel_min_work_per_region", value=256):
        DecideCpuParallelAxes().apply_pass(sdfg, {})
    guard = str(outer_entry.map.omp_parallel_if)
    assert "M" in guard, guard


def test_runtime_guard_threshold_zero_disables_the_guard():
    with dace.config.set_temporary("compiler", "cpu", "parallel_min_work_per_region", value=0):
        sdfg = one_map_sdfg("symbolic_runtime_guard_disabled", [N], ["0:N"])
        DecideCpuParallelAxes().apply_pass(sdfg, {})
    entry = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert entry.map.schedule == dtypes.ScheduleType.CPU_Multicore
    assert entry.map.omp_parallel_if is None


# Reproducer: canonicalize: fix untile test assertion, and sequentialize only provably-small top-level maps (1981aec775)
def test_map_re_entered_by_symbolic_loop_stays_parallel():
    """An enclosing loop is not a reason to sequentialize: a region entered ``E`` times costs
    ``E * (fork + work/P)`` against ``E * work``, so ``E`` multiplies both sides and cancels.

    The extent is symbolic, so the map keeps its region -- the same ruling as
    :func:`test_symbolic_extent_stays_parallel`, which the enclosing loop does not overturn. This is npbench ``cavity_flow``'s shape, whose 1,044,484-element pressure map
    was pinned ``Sequential`` by the old work-vs-entries comparison."""
    sdfg = one_map_sdfg("map_in_long_loop", [N], ["0:N"], loop_end="N")
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None
    assert schedules(sdfg)["body_map"] == dtypes.ScheduleType.CPU_Multicore


def csr_segment_sdfg(name, in_loop):
    """A map over ``b:e`` with both ends read from ``indptr`` (a CSR row), in a ``for it in 0:N`` loop or at top level."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("indptr", [N + 1], dace.int64)
    sdfg.add_array("a", [M], dace.float64)
    for bound in ("b", "e"):
        sdfg.add_symbol(bound, dace.int64)
    container = loop(sdfg, "rows", "N") if in_loop else sdfg
    row = "it" if in_loop else "0"
    read = container.add_state("read_row", is_start_block=True)
    body = map_state(container, sdfg, "body", ["b:e"])
    container.add_edge(read, body, dace.InterstateEdge(assignments={"b": f"indptr[{row}]", "e": f"indptr[{row} + 1]"}))
    sdfg.validate()
    return sdfg


@pytest.mark.parametrize("in_loop", [True, False])
# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_a_data_segment_map_in_a_sequential_loop_goes_sequential(in_loop):
    """ilu0's shape: inside a sequential loop, a map over a range read from data forks once per outer iteration over a
    few elements (1.5 s against numba's 11 ms). At top level the same map is one region and keeps it."""
    sdfg = csr_segment_sdfg(f"csr_segment_{in_loop}", in_loop)
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    entry = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    if in_loop:
        assert entry.map.schedule == dtypes.ScheduleType.Sequential
        assert (
            "; not parallelized: its range b:e - 1 is read from data inside a sequential loop"
            in entry.specialization_hint.splitlines()[0]
        )
    else:
        assert entry.map.schedule == dtypes.ScheduleType.CPU_Multicore


def segment_wide_body_sdfg(name: str, wcr: str | None) -> tuple[dace.SDFG, nodes.MapEntry]:
    """QE vexx's ``jblock`` map: trips over a band segment read from data, each running a nested SDFG over ``0:M``
    grid points; with ``wcr`` the map's exit folds each trip into ``a``."""
    inner = dace.SDFG(f"{name}_inner")
    inner.add_symbol("j", dace.int64)
    inner.add_symbol("M", dace.int64)
    inner.add_array("a", [M, M], dace.float64)
    st = inner.add_state("scale", is_start_block=True)
    st.add_mapped_tasklet(
        "points", {"k": "0:M"}, {}, "out = 2.0 * k", {"out": dace.Memlet("a[j, k]")}, external_edges=True
    )
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("indptr", [N + 1], dace.int64)
    sdfg.add_array("a", [M, M], dace.float64)
    for bound in ("b", "e"):
        sdfg.add_symbol(bound, dace.int64)
    rows = loop(sdfg, "rows", "N")
    read = rows.add_state("read_row", is_start_block=True)
    body = rows.add_state("body")
    rows.add_edge(read, body, dace.InterstateEdge(assignments={"b": "indptr[it]", "e": "indptr[it + 1]"}))
    entry, exit_ = body.add_map("segment", {"j": "b:e"})
    node = body.add_nested_sdfg(inner, {}, {"a": None}, symbol_mapping={"j": "j", "M": "M"})
    body.add_nedge(entry, node, dace.Memlet())
    body.add_memlet_path(node, exit_, body.add_write("a"), src_conn="a", memlet=dace.Memlet("a[b:e, 0:M]", wcr=wcr))
    sdfg.validate()
    return sdfg, entry


def test_a_data_segment_map_whose_body_is_wide_work_stays_parallel():
    """Four trips of the ``jblock`` map, each FFTing and scaling the whole grid: counting only the map's own
    iterations made it sequential; a nested body over ``0:M`` points is large work per trip."""
    sdfg, entry = segment_wide_body_sdfg("segment_wide_body", None)
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert entry.map.schedule == dtypes.ScheduleType.CPU_Multicore


# Reproducer: a map reducing into complex arrays was shared out, one omp critical per element (QE vexx, ault 926759)
def test_a_data_segment_map_reducing_its_wide_body_stays_sequential():
    """vexx's ``jblock`` map folds each trip into the complex ``deexx`` with a WCR exit: shared out, every element
    took an ``omp critical`` (207 ms at 1 thread, 760 ms at 16 against 100 / 87 sequential). A wide body does not
    pay for a fork whose exit reduces."""
    sdfg, entry = segment_wide_body_sdfg("segment_wide_body_wcr", "lambda x, y: x + y")
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert entry.map.schedule == dtypes.ScheduleType.Sequential


def segment_times_wide_sdfg(name: str) -> dace.SDFG:
    """QE cegterg's h_psi: a map over ``0:cnt`` bands, ``cnt`` read from data each trip, times ``0:M`` grid points."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("counts", [N], dace.int64)
    sdfg.add_array("a", [N, M], dace.float64)
    sdfg.add_symbol("cnt", dace.int64)
    rows = loop(sdfg, "iterations", "N")
    read = rows.add_state("read_count", is_start_block=True)
    body = map_state(rows, sdfg, "body", ["0:cnt", "0:M"])
    rows.add_edge(read, body, dace.InterstateEdge(assignments={"cnt": "counts[it]"}))
    sdfg.validate()
    return sdfg


def test_a_data_segment_times_a_wide_axis_stays_parallel_and_collapses():
    """A segment read from data is a handful of iterations only when nothing else is large: ``0:cnt`` bands of
    ``0:M`` grid points is wide work, so the map keeps its team and shares out both axes. cegterg's h_psi ran these
    maps on one thread."""
    sdfg = segment_times_wide_sdfg("segment_times_wide")
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    entry = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert entry.map.schedule == dtypes.ScheduleType.CPU_Multicore
    assert entry.map.collapse == 2


def test_library_node_over_a_data_segment_of_wide_rows_stays_parallel():
    """Rule 4 for a blackbox: ``cnt`` rows of ``M`` elements, ``cnt`` read from data each trip, is wide work."""
    sdfg = dace.SDFG("reduce_wide_segment")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("counts", [N], dace.int64)
    sdfg.add_array("rows", [N, M], dace.float64)
    sdfg.add_array("acc", [N], dace.float64)
    sdfg.add_symbol("cnt", dace.int64)
    rows = loop(sdfg, "iterations", "N")
    read = rows.add_state("read_count", is_start_block=True)
    state = rows.add_state("body")
    rows.add_edge(read, state, dace.InterstateEdge(assignments={"cnt": "counts[it]"}))
    node = Reduce("reduce_sum", wcr="lambda a, b: a + b", axes=None, identity=0.0)
    node.schedule = dtypes.ScheduleType.CPU_Multicore
    state.add_node(node)
    state.add_edge(state.add_access("rows"), None, node, "_in", dace.Memlet("rows[0:cnt, 0:M]"))
    state.add_edge(node, "_out", state.add_access("acc"), None, dace.Memlet("acc[it]"))
    sdfg.validate()
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert node.schedule == dtypes.ScheduleType.CPU_Multicore


# Reproducer: QE cegterg's Ritz-block GEMMs (an nbase x notcnv result over kdim plane waves, kdim read from npw once)
# ran on one core in the Davidson loop: one small memlet, or a size read before the loop, made the node a segment
@pytest.mark.parametrize("width", ["K", "M"])
def test_library_node_with_one_small_segment_memlet_over_wide_rows_stays_parallel(width):
    """``cnt`` rows of ``width`` into ``acc[0:cnt]``: wide work whether ``width`` is a size or read once before."""
    sdfg = dace.SDFG(f"reduce_segment_rows_{width}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("counts", [N], dace.int64)
    sdfg.add_array("sizes", [1], dace.int64)
    sdfg.add_array("rows", [N, M], dace.float64)
    sdfg.add_array("acc", [N], dace.float64)
    sdfg.add_symbol("cnt", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    start = sdfg.add_state("read_size", is_start_block=True)
    rows = loop(sdfg, "iterations", "N")
    sdfg.add_edge(start, rows, dace.InterstateEdge(assignments={"K": "sizes[0]"}))
    read = rows.add_state("read_count", is_start_block=True)
    state = rows.add_state("body")
    rows.add_edge(read, state, dace.InterstateEdge(assignments={"cnt": "counts[it]"}))
    node = Reduce("reduce_sum", wcr="lambda a, b: a + b", axes=[1], identity=0.0)
    node.schedule = dtypes.ScheduleType.CPU_Multicore
    state.add_node(node)
    state.add_edge(state.add_access("rows"), None, node, "_in", dace.Memlet(f"rows[0:cnt, 0:{width}]"))
    state.add_edge(node, "_out", state.add_access("acc"), None, dace.Memlet("acc[0:cnt]"))
    sdfg.validate()
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert node.schedule == dtypes.ScheduleType.CPU_Multicore


def csr_row_sum_sdfg() -> dace.SDFG:
    """sgs_pcg's ``s = s - A_data[k] * y[j]`` over a CSR row: a map over ``b:e`` adding into ``s`` in a row loop."""
    sdfg = dace.SDFG("csr_row_sum")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("indptr", [N + 1], dace.int64)
    sdfg.add_array("a", [M], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    for bound in ("b", "e"):
        sdfg.add_symbol(bound, dace.int64)
    rows = loop(sdfg, "rows", "N")
    read = rows.add_state("read_row", is_start_block=True)
    body = rows.add_state("body")
    body.add_mapped_tasklet(
        "body",
        {"k": "b:e"},
        {"v": dace.Memlet("a[k]")},
        "w = v",
        {"w": dace.Memlet("s[0]", wcr="lambda x, y: x + y")},
        external_edges=True,
    )
    rows.add_edge(read, body, dace.InterstateEdge(assignments={"b": "indptr[it]", "e": "indptr[it + 1]"}))
    sdfg.validate()
    return sdfg


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_sequential_map_made_after_the_labels_says_it_reduces():
    """sgs_pcg, sparse_cholesky: a lifted row sum kept in order on CPU read ``parallel -- independent``."""
    sdfg = csr_row_sum_sdfg()
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    entry = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert entry.map.schedule == dtypes.ScheduleType.Sequential
    assert entry.specialization_hint.startswith("parallel -- reduction: + into s;"), entry.specialization_hint


def row_count_sdfg(name: str, count: str, assign_in_loop: bool) -> dace.SDFG:
    """A map over ``0:cnt`` in a ``for it in 0:N`` loop, ``cnt = count`` assigned in the loop body or once before it."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("indptr", [N + 1], dace.int64)
    sdfg.add_array("a", [M], dace.float64)
    sdfg.add_symbol("cnt", dace.int64)
    rows = loop(sdfg, "rows", "N")
    container = rows if assign_in_loop else sdfg
    read = container.add_state("read_row", is_start_block=True)
    if assign_in_loop:
        body = map_state(rows, sdfg, "body", ["0:cnt"])
        rows.add_edge(read, body, dace.InterstateEdge(assignments={"cnt": count}))
    else:
        map_state(rows, sdfg, "body", ["0:cnt"])
        sdfg.add_edge(read, rows, dace.InterstateEdge(assignments={"cnt": count}))
    sdfg.validate()
    return sdfg


def test_a_row_length_map_in_a_sequential_loop_goes_sequential():
    """amg_setup's per-row gather: a map over ``0:cnt``, ``cnt`` read from data every row, forks once per row over a
    few elements (9.5 s against 0.55 s sequential)."""
    sdfg = row_count_sdfg("row_count", "indptr[it + 1] - indptr[it]", assign_in_loop=True)
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert schedules(sdfg)["body_map"] == dtypes.ScheduleType.Sequential


@pytest.mark.parametrize("inner_reads_data", [True, False])
def test_a_counter_of_a_row_segment_goes_sequential(inner_reads_data):
    """amg_setup's ``csr_matmul`` copy-out: ``ntouch`` is reset every row and counts trips of the row's CSR segment,
    so ``0:ntouch`` is a row segment too (8.4M regions). A counter of a loop over ``0:M`` is not one."""
    sdfg = dace.SDFG("row_counter")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("indptr", [N + 1], dace.int64)
    sdfg.add_array("a", [M], dace.float64)
    for name in ("cnt", "lo", "hi"):
        sdfg.add_symbol(name, dace.int64)
    rows = loop(sdfg, "rows", "N")
    read = rows.add_state("read_row", is_start_block=True)
    segment = LoopRegion(
        "segment",
        "k < hi" if inner_reads_data else "k < M",
        "k",
        "k = lo" if inner_reads_data else "k = 0",
        "k = k + 1",
    )
    rows.add_node(segment)
    rows.add_edge(
        read, segment, dace.InterstateEdge(assignments={"cnt": "0", "lo": "indptr[it]", "hi": "indptr[it + 1]"})
    )
    first = segment.add_state("visit", is_start_block=True)
    segment.add_edge(first, segment.add_state("counted"), dace.InterstateEdge(assignments={"cnt": "cnt + 1"}))
    body = map_state(rows, sdfg, "body", ["0:cnt"])
    rows.add_edge(segment, body, dace.InterstateEdge())
    sdfg.validate()
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    expected = dtypes.ScheduleType.Sequential if inner_reads_data else dtypes.ScheduleType.CPU_Multicore
    assert schedules(sdfg)["body_map"] == expected


@pytest.mark.parametrize("order_is_small", [True, False])
def test_a_stencil_width_map_in_a_sequential_loop_goes_sequential(order_is_small):
    """warpx's per-particle stencil: a map over ``0:order + 2 - cnt``, ``cnt`` read from data every particle and
    ``order`` a SMALL size, forked once per particle over at most a handful (136 s against numba's 1.4 s). A size
    of the default scale leaves the extent unbounded and the map keeps its region."""
    sdfg = row_count_sdfg(f"stencil_width_{order_is_small}", "indptr[it + 1] - indptr[it]", assign_in_loop=True)
    sdfg.add_symbol("order", dace.int64)
    if order_is_small:
        sdfg.set_symbol_scale("order", dace.symbolic.Scale.SMALL)
    entry = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    entry.map.range = dace.subsets.Range.from_string("0:order + 2 - cnt")
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    expected = dtypes.ScheduleType.Sequential if order_is_small else dtypes.ScheduleType.CPU_Multicore
    assert schedules(sdfg)["body_map"] == expected


def test_a_level_size_read_from_data_in_a_short_loop_stays_parallel():
    """amg_setup's level loop: 15 trips, each over a level of ``cnt`` rows read from data. Few trips of a data-sized
    extent are whole levels, not handfuls, so the map keeps its region."""
    sdfg = dace.SDFG("level_size")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("indptr", [N + 1], dace.int64)
    sdfg.add_array("a", [M], dace.float64)
    sdfg.add_symbol("cnt", dace.int64)
    levels = loop(sdfg, "levels", "15")
    read = levels.add_state("read_level", is_start_block=True)
    body = map_state(levels, sdfg, "body", ["0:cnt"])
    levels.add_edge(read, body, dace.InterstateEdge(assignments={"cnt": "indptr[it]"}))
    sdfg.validate()
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None
    assert schedules(sdfg)["body_map"] == dtypes.ScheduleType.CPU_Multicore


def test_an_extent_read_from_data_once_before_the_loop_stays_parallel():
    """The same extent read once, before the loop, is the same size every iteration: the enclosing loop cancels
    out of the fork/join algebra and the map keeps its region."""
    sdfg = row_count_sdfg("count_before_loop", "indptr[N]", assign_in_loop=False)
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None
    assert schedules(sdfg)["body_map"] == dtypes.ScheduleType.CPU_Multicore


def test_an_extent_only_the_loop_variable_moves_stays_parallel():
    """A triangular ``0:it`` grows with the loop and reads no data: it keeps its region."""
    sdfg = row_count_sdfg("triangular", "it", assign_in_loop=True)
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None
    assert schedules(sdfg)["body_map"] == dtypes.ScheduleType.CPU_Multicore


def test_map_inside_a_conditional_is_decided():
    """A ConditionalBlock is not a ControlFlowRegion, so its branches need their own descent.

    Without it every map an ``if`` guards was invisible to the cost model -- amg_setup puts its
    whole body under one, and its three stream-compaction loops kept a region per row.
    """
    sdfg = dace.SDFG("small_map_under_if")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [BELOW_BREAK_EVEN], dace.float64)
    body = ControlFlowRegion("body", sdfg=sdfg)
    map_state(body, sdfg, "body", [f"0:{BELOW_BREAK_EVEN}"])
    branch = ConditionalBlock("guard")
    branch.add_branch(CodeBlock("N > 0"), body)
    sdfg.add_node(branch, is_start_block=True)
    sdfg.validate()

    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert schedules(sdfg)["body_map"] == dtypes.ScheduleType.Sequential


def test_one_trip_map_releases_the_maps_in_its_body():
    """A peeled first trip ``14:Min(14, N - 1) + 1`` is at most one iteration: it runs sequentially, and the
    map in its body keeps its region through schedule inference and the cost model instead of being pinned
    under it (``cloudsc_monolith``'s first vertical level, 3.7 s serial at 24 threads)."""
    inner = dace.SDFG("one_trip_body")
    inner.add_symbol("N", dace.int64)
    inner.add_array("a", [N], dace.float64)
    map_state(inner, inner, "plane", ["0:N"])
    sdfg = dace.SDFG("one_trip_wrapper")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    state = sdfg.add_state("peeled", is_start_block=True)
    entry, exit_node = state.add_map("peeled", {"k": "14:Min(14, N - 1) + 1"})
    nsdfg = state.add_nested_sdfg(inner, {}, {"a"}, symbol_mapping={"N": N})
    state.add_nedge(entry, nsdfg, dace.Memlet())
    state.add_memlet_path(nsdfg, exit_node, state.add_write("a"), src_conn="a", memlet=dace.Memlet("a[0:N]"))
    sdfg.validate()
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert schedules(sdfg) == {"peeled": dtypes.ScheduleType.Sequential, "plane_map": dtypes.ScheduleType.CPU_Multicore}


def test_map_of_at_most_one_trip_by_the_sdfg_facts_is_released():
    """``K <= 1`` is a registry relation, not a numeric bound of the extent."""
    inner = dace.SDFG("facts_one_trip_body")
    inner.add_symbol("N", dace.int64)
    inner.add_array("a", [N], dace.float64)
    map_state(inner, inner, "plane", ["0:N"])
    sdfg = dace.SDFG("facts_one_trip_wrapper")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    k = dace.symbolic.pystr_to_symbolic("K")
    sdfg.add_symbol_relation(
        dace.symbolic.Relation(dace.symbolic.RelationKind.LE, k, dace.symbolic.pystr_to_symbolic("1"))
    )
    state = sdfg.add_state("peeled", is_start_block=True)
    entry, exit_node = state.add_map("peeled", {"k": "0:K"})
    nsdfg = state.add_nested_sdfg(inner, {}, {"a"}, symbol_mapping={"N": N})
    state.add_nedge(entry, nsdfg, dace.Memlet())
    state.add_memlet_path(nsdfg, exit_node, state.add_write("a"), src_conn="a", memlet=dace.Memlet("a[0:N]"))
    sdfg.validate()
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert schedules(sdfg)["peeled"] == dtypes.ScheduleType.Sequential


def staged_map_state(container, label, out):
    """A state with one map over ``0:N`` that computes ``out[i]`` through the scalar transient ``t`` inside it."""
    state = container.add_state(label, is_start_block=len(container.nodes()) == 0)
    entry, exit_node = state.add_map(label, {"i": "0:N"})
    first = state.add_tasklet(f"{label}_first", {}, {"o"}, "o = 2.0")
    second = state.add_tasklet(f"{label}_second", {"x"}, {"o"}, "o = x + 1.0")
    staged = state.add_access("t")
    state.add_nedge(entry, first, dace.Memlet())
    state.add_edge(first, "o", staged, None, dace.Memlet("t[0]"))
    state.add_edge(staged, None, second, "x", dace.Memlet("t[0]"))
    state.add_memlet_path(second, exit_node, state.add_write(out), src_conn="o", memlet=dace.Memlet(f"{out}[i]"))
    return state


def test_released_maps_get_their_own_staged_scalars():
    """Two maps of a one-trip body stage a value through one scalar transient ``t``: code generation declares it
    once outside both, shared by every thread once they run in parallel. Each released map gets its own copy."""
    inner = dace.SDFG("staged_body")
    inner.add_symbol("N", dace.int64)
    inner.add_array("a", [N], dace.float64)
    inner.add_array("b", [N], dace.float64)
    inner.add_scalar("t", dace.float64, transient=True)
    first = staged_map_state(inner, "first", "a")
    inner.add_edge(first, staged_map_state(inner, "second", "b"), dace.InterstateEdge())
    sdfg = dace.SDFG("staged_wrapper")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    state = sdfg.add_state("peeled", is_start_block=True)
    entry, exit_node = state.add_map("peeled", {"k": "14:Min(14, N - 1) + 1"})
    nsdfg = state.add_nested_sdfg(inner, {}, {"a": None, "b": None}, symbol_mapping={"N": N})
    state.add_nedge(entry, nsdfg, dace.Memlet())
    for name in ("a", "b"):
        state.add_memlet_path(
            nsdfg, exit_node, state.add_write(name), src_conn=name, memlet=dace.Memlet(f"{name}[0:N]")
        )
    sdfg.validate()
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    sdfg.validate()
    assert schedules(sdfg) == {
        "peeled": dtypes.ScheduleType.Sequential,
        "first": dtypes.ScheduleType.CPU_Multicore,
        "second": dtypes.ScheduleType.CPU_Multicore,
    }
    staged = {st.label: {n.data for n in st.data_nodes() if inner.arrays[n.data].transient} for st in inner.states()}
    assert len(staged["first"]) == len(staged["second"]) == 1 and staged["first"] != staged["second"]


def test_a_map_reading_a_shared_scalar_first_stays_under_its_parent():
    """A map whose scope reads the scalar ``t`` another state wrote, without writing it first, would read that
    state's value through a private copy: it is not released."""
    inner = dace.SDFG("carried_body")
    inner.add_symbol("N", dace.int64)
    inner.add_array("a", [N], dace.float64)
    inner.add_scalar("t", dace.float64, transient=True)
    init = inner.add_state("init", is_start_block=True)
    init.add_edge(init.add_tasklet("seed", {}, {"o"}, "o = 3.0"), "o", init.add_write("t"), None, dace.Memlet("t[0]"))
    use = inner.add_state("use")
    inner.add_edge(init, use, dace.InterstateEdge())
    reader, reader_exit = use.add_map("reader", {"i": "0:N"})
    carried = use.add_access("t")
    copy_out = use.add_tasklet("copy_out", {"x"}, {"o"}, "o = x")
    use.add_nedge(reader, carried, dace.Memlet())
    use.add_edge(carried, None, copy_out, "x", dace.Memlet("t[0]"))
    use.add_memlet_path(copy_out, reader_exit, use.add_write("a"), src_conn="o", memlet=dace.Memlet("a[i]"))
    inner.validate()
    sdfg = dace.SDFG("carried_wrapper")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    state = sdfg.add_state("peeled", is_start_block=True)
    entry, exit_node = state.add_map("peeled", {"k": "14:Min(14, N - 1) + 1"})
    nsdfg = state.add_nested_sdfg(inner, {}, {"a"}, symbol_mapping={"N": N})
    state.add_nedge(entry, nsdfg, dace.Memlet())
    state.add_memlet_path(nsdfg, exit_node, state.add_write("a"), src_conn="a", memlet=dace.Memlet("a[0:N]"))
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert schedules(sdfg) == {"peeled": dtypes.ScheduleType.Sequential, "reader": dtypes.ScheduleType.Sequential}


def atoms_sdfg(name, outer, inner="0:N"):
    """``b[k, i] = 2 * a[k, i] + 1`` in a map over the atoms ``k`` (extent ``outer``) around a map over ``i``,
    both ``Default`` as canonicalization leaves them: ``newdxx_g``'s atom map around its ``ngms`` maps."""
    sdfg = dace.SDFG(name)
    for extent in (outer, inner.split(":")[1]):
        for sym in dace.symbolic.free_symbols_and_functions(extent):
            label = str(sym)
            if label not in sdfg.symbols and label not in sdfg.arrays:
                sdfg.add_symbol(label, dace.int64)
    for array in ("a", "b"):
        sdfg.add_array(array, [outer, inner.split(":")[1]], dace.float64)
    state = sdfg.add_state("atoms")
    outer_entry, outer_exit = state.add_map("atom", {"k": f"0:{outer}"})
    inner_entry, inner_exit = state.add_map("plane", {"i": inner})
    tasklet = state.add_tasklet("scale", {"x"}, {"y"}, "y = 2.0 * x + 1.0")
    state.add_memlet_path(
        state.add_read("a"), outer_entry, inner_entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[k, i]")
    )
    state.add_memlet_path(
        tasklet, inner_exit, outer_exit, state.add_write("b"), src_conn="y", memlet=dace.Memlet("b[k, i]")
    )
    sdfg.validate()
    return sdfg


def specialize_atoms(sdfg):
    """Decide ``sdfg`"'s schedules as ``cpu_specialize`` does; ``1`` if the atom map handed the team to the plane map."""
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    return int(schedules(sdfg)["plane"] == dtypes.ScheduleType.CPU_Multicore)


def test_few_atoms_give_the_team_to_the_inner_map():
    """Five atoms around a map over ``N``: the five would leave most of a team idle, so the atom map runs
    sequentially and the inner map is shared out (``newdxx_g``, spcl/NestForge#78: 5 of 72 cores worked)."""
    sdfg = atoms_sdfg("few_atoms", 5)
    assert specialize_atoms(sdfg) == 1
    assert schedules(sdfg) == {"atom": dtypes.ScheduleType.Sequential, "plane": dtypes.ScheduleType.CPU_Multicore}
    a = np.random.default_rng(7).random((5, 300))
    b = np.zeros_like(a)
    sdfg(a=a, b=b, N=300)
    np.testing.assert_allclose(b, 2.0 * a + 1.0)


@pytest.mark.parametrize("outer", ["M", f"{ABOVE_BREAK_EVEN}"])
def test_many_atoms_keep_the_team(outer):
    """A symbolic count, or a literal above any core count, may fill the team: the outer map keeps it."""
    sdfg = atoms_sdfg(f"many_atoms_{outer}", outer)
    assert specialize_atoms(sdfg) == 0
    assert schedules(sdfg) == {"atom": dtypes.ScheduleType.CPU_Multicore, "plane": dtypes.ScheduleType.Sequential}


def test_few_atoms_around_a_small_map_stay_together():
    """Five atoms around a map of three: no inner map shares out more, so nothing is released."""
    sdfg = atoms_sdfg("few_atoms_small_planes", 5, "0:3")
    assert specialize_atoms(sdfg) == 0


@pytest.mark.parametrize("cores, released", [(96, 1), (8, 0)])
def test_a_literal_below_the_core_count_releases_its_body(monkeypatch, cores, released):
    """80 atoms is not ``SMALL``, but fewer than 96 cores: the release follows the host's core count."""
    from types import SimpleNamespace

    from dace.transformation.passes.cpu_specialization import decide_cpu_parallel_axes

    monkeypatch.setattr(decide_cpu_parallel_axes, "topology", lambda: SimpleNamespace(physical_cores=cores))
    assert specialize_atoms(atoms_sdfg(f"atoms_on_{cores}_cores", 80)) == released


def test_cpu_specialize_decides_before_inference_pins_the_body():
    """``cpu_specialize`` decides the map schedules before schedule inference runs: inferred first, the plane map
    would be pinned ``Sequential`` under the atom map for good."""
    from dace.transformation.passes.cpu_specialization.pipeline import cpu_specialize

    sdfg = cpu_specialize(atoms_sdfg("few_atoms_specialized", 5))
    assert schedules(sdfg) == {"atom": dtypes.ScheduleType.Sequential, "plane": dtypes.ScheduleType.CPU_Multicore}


# Reproducer: canonicalize: fix untile test assertion, and sequentialize only provably-small top-level maps (1981aec775)
def test_triangular_map_in_loop_stays_parallel():
    """s115 exactly: ``for j in 0:N { map i in j+1:N }``. The inner map IS data-parallel -- that is
    why it is a Map -- and its extent ``N - j - 1`` is symbolic, so it keeps its region. Reading it at the last iteration (empty) is an artifact of substituting the sweep variable with
    the same value as ``N``, not a property of the nest, so it must not pin the schedule."""
    sdfg = dace.SDFG("triangular")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    outer = loop(sdfg, "outer", "N", var="j")
    map_state(outer, sdfg, "body", ["j+1:N"])
    sdfg.validate()
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None
    assert schedules(sdfg)["body_map"] == dtypes.ScheduleType.CPU_Multicore


def test_wide_map_in_time_loop_stays_parallel():
    """jacobi / heat: ``for t: map[i, j]`` keeps its map. Symbolic work, so above break-even."""
    sdfg = one_map_sdfg("wide_map_in_loop", [N, M], ["0:N", "0:M"], loop_end="N")
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert schedules(sdfg)["body_map"] == dtypes.ScheduleType.CPU_Multicore


def test_provably_short_loop_is_not_re_entry():
    """A provably short loop around real work keeps the map parallel -- the trip-count awareness
    that ``libnode_is_sequential`` lacks (it counts ANY enclosing loop as re-entry)."""
    sdfg = one_map_sdfg("map_in_short_loop", [N], ["0:N"], loop_end="4")
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert schedules(sdfg)["body_map"] == dtypes.ScheduleType.CPU_Multicore


def test_nested_parallel_map_is_always_sequentialized():
    """The rule inherited from the canonicalize finalize tail: an explicit ``CPU_Multicore`` map
    inside a parallel map forks a team per outer iteration, at any size."""
    sdfg = dace.SDFG("nested_parallel")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", dict(i="0:N"), schedule=dtypes.ScheduleType.CPU_Multicore)
    inner_entry, inner_exit = state.add_map("inner", dict(j="0:N"), schedule=dtypes.ScheduleType.CPU_Multicore)
    tasklet = state.add_tasklet("t", {}, {"out"}, "out = 1.0")
    access = state.add_access("a")
    state.add_edge(outer_entry, None, inner_entry, None, dace.Memlet())
    state.add_edge(inner_entry, None, tasklet, None, dace.Memlet())
    state.add_memlet_path(tasklet, inner_exit, outer_exit, access, src_conn="out", memlet=dace.Memlet("a[i, j]"))
    sdfg.validate()

    DecideCpuParallelAxes().apply_pass(sdfg, {})

    assert schedules(sdfg)["outer"] == dtypes.ScheduleType.CPU_Multicore
    assert schedules(sdfg)["inner"] == dtypes.ScheduleType.Sequential


def test_nested_parallel_canonical_form_is_valid():
    """Schedules are labels: canonical form may leave parallel maps nested and still validate, so
    resolving the nesting is a specialization and not a correctness repair."""
    sdfg = dace.SDFG("nested_parallel_valid")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    state = sdfg.add_state()
    outer_entry, outer_exit = state.add_map("outer", dict(i="0:N"), schedule=dtypes.ScheduleType.CPU_Multicore)
    inner_entry, inner_exit = state.add_map("inner", dict(j="0:N"), schedule=dtypes.ScheduleType.CPU_Multicore)
    tasklet = state.add_tasklet("t", {}, {"out"}, "out = 1.0")
    access = state.add_access("a")
    state.add_edge(outer_entry, None, inner_entry, None, dace.Memlet())
    state.add_edge(inner_entry, None, tasklet, None, dace.Memlet())
    state.add_memlet_path(tasklet, inner_exit, outer_exit, access, src_conn="out", memlet=dace.Memlet("a[i, j]"))

    sdfg.validate()


def reduce_in_loop(name, loop_end):
    """An SDFG with one ``Reduce`` library node inside a ``for it in 0:loop_end`` loop."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("row", [N], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)
    outer = loop(sdfg, "outer", loop_end)
    state = outer.add_state("body", is_start_block=True)
    node = Reduce("reduce_sum", wcr="lambda a, b: a + b", axes=None, identity=0.0)
    node.schedule = dtypes.ScheduleType.CPU_Multicore
    state.add_node(node)
    state.add_edge(state.add_access("row"), None, node, "_in", dace.Memlet("row[0:N]"))
    state.add_edge(node, "_out", state.add_access("acc"), None, dace.Memlet("acc[0]"))
    sdfg.validate()
    return sdfg, node


# Reproducer: Fork/join cost model: a sequential loop alone does not serialize a compute library node (a... (2778ef3375)
def test_library_node_in_long_loop_stays_parallel():
    """A library node is a map over a blackbox: a loop around it multiplies its fork and its work alike
    (cp2k_trs4's iteration loop over a 1.2M-block batched einsum ran single-core)."""
    sdfg, node = reduce_in_loop("reduce_long_loop", "N")
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert node.schedule == dtypes.ScheduleType.CPU_Multicore


# Reproducer: Fork/join cost model: a sequential loop alone does not serialize a compute library node (a... (2778ef3375)
def test_library_node_over_a_data_segment_in_a_loop_goes_sequential():
    """Rule 3 for a blackbox: a reduction over a CSR row, ``row[b:e]`` with both ends read from data each trip."""
    sdfg = dace.SDFG("reduce_csr_row")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("indptr", [N + 1], dace.int64)
    sdfg.add_array("row", [M], dace.float64)
    sdfg.add_array("acc", [N], dace.float64)
    for bound in ("b", "e"):
        sdfg.add_symbol(bound, dace.int64)
    rows = loop(sdfg, "rows", "N")
    read = rows.add_state("read_row", is_start_block=True)
    state = rows.add_state("body")
    rows.add_edge(read, state, dace.InterstateEdge(assignments={"b": "indptr[it]", "e": "indptr[it + 1]"}))
    node = Reduce("reduce_sum", wcr="lambda a, b: a + b", axes=None, identity=0.0)
    node.schedule = dtypes.ScheduleType.CPU_Multicore
    state.add_node(node)
    state.add_edge(state.add_access("row"), None, node, "_in", dace.Memlet("row[b:e]"))
    state.add_edge(node, "_out", state.add_access("acc"), None, dace.Memlet("acc[it]"))
    sdfg.validate()
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert node.schedule == dtypes.ScheduleType.Sequential


def test_library_node_in_short_loop_stays_parallel():
    """A provably short loop is no re-entry either."""
    sdfg, node = reduce_in_loop("reduce_short_loop", "4")
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert node.schedule == dtypes.ScheduleType.CPU_Multicore


def transfer_sdfg(name, loop_end, kind, subset="0:N", pre_assign=None):
    """An SDFG with one copy / memset library node inside a ``for it in 0:loop_end`` loop.

    ``pre_assign`` maps a size symbol to an expression of the loop variable (e.g.
    ``{"cnt": "it + 1"}``): the loop first assigns it on an interstate edge, so a
    trip-varying size never spells the scope-bound loop variable inside a memlet.
    """
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    if pre_assign:
        for sym in pre_assign:
            if sym not in sdfg.symbols and sym not in sdfg.arrays:
                sdfg.add_symbol(sym, dace.int64)
    sdfg.add_array("src", [N], dace.float64)
    sdfg.add_array("dst", [N], dace.float64)
    container = sdfg if loop_end is None else loop(sdfg, "outer", loop_end)
    if pre_assign and loop_end is not None:
        head = container.add_state("size_head", is_start_block=True)
        state = container.add_state("body")
        container.add_edge(head, state, dace.InterstateEdge(assignments=dict(pre_assign)))
    else:
        state = container.add_state("body", is_start_block=True)
    if kind == "copy":
        node = CopyLibraryNode(name="cpy")
        state.add_edge(
            state.add_access("src"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet(f"src[{subset}]")
        )
        state.add_edge(
            node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_access("dst"), None, dace.Memlet(f"dst[{subset}]")
        )
    else:
        node = FillLibraryNode(name="mset")
        state.add_edge(
            node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_access("dst"), None, dace.Memlet(f"dst[{subset}]")
        )
    sdfg.validate()
    return sdfg, node


def selected(kind, node, sdfg):
    """The implementation the copy / fill selector picks for ``node``."""
    state = next(st for st in sdfg.states() if node in st.nodes())
    select = select_copy_implementation if kind == "copy" else select_fill_implementation
    return select(node, state), transfer_runs_on_one_core(node, state)


@pytest.mark.parametrize("kind,implementation", [("copy", "MemcpyCPU"), ("memset", "CPU")])
def test_re_entered_transfer_collapses_to_libc(kind, implementation):
    """stockham_fft's inner copy: re-entered at a size the loop changes -> one core, and a contiguous
    transfer on one core is one libc call, not a serial element loop."""
    sdfg, node = transfer_sdfg(f"{kind}_in_loop", "N", kind, subset="0:it + 1")
    assert selected(kind, node, sdfg) == (implementation, True)


def test_a_re_entered_copy_out_of_a_stack_array_is_sequential():
    """warpx's per-particle copy-back from its VLA scratch: a host-level ``Register`` array is host memory, so the
    copy is the same re-entered transfer as one out of the heap (a fork/join per particle otherwise, 27 s -> 71 s)."""
    sdfg, node = transfer_sdfg("copy_from_stack_in_loop", "N", "copy", subset="0:it + 1")
    sdfg.arrays["src"].transient = True
    sdfg.arrays["src"].storage = dtypes.StorageType.Register
    assert selected("copy", node, sdfg) == ("MemcpyCPU", True)


def test_a_small_copy_out_of_a_host_stack_array_is_one_memcpy():
    """Copy selection reads a host-level ``Register`` array as host memory too."""
    sdfg, node = transfer_sdfg("copy_from_stack_top_level", None, "copy", subset="0:8")
    sdfg.arrays["src"].transient = True
    sdfg.arrays["src"].storage = dtypes.StorageType.Register
    state = next(iter(sdfg.states()))
    assert select_copy_implementation(node, state) == "MemcpyCPU"


@pytest.mark.parametrize("kind,parallel", [("copy", "MappedTasklet"), ("memset", "pure")])
# Reproducer: Canon fixes and performance work (canon-wip WIP 1-32) (eabfcf9196)
def test_a_loop_that_keeps_the_transfer_size_does_not_sequentialize_it(kind, parallel):
    """bicgstab's per-iteration ``N``-element memsets: every entry is the same size, so the entry count cancels
    out of the fork-or-not decision and only the size decides -- not the loop around it."""
    sdfg, node = transfer_sdfg(f"{kind}_invariant_in_loop", "N", kind)
    assert selected(kind, node, sdfg) == (parallel, False)


@pytest.mark.parametrize("kind,parallel", [("copy", "MappedTasklet"), ("memset", "pure")])
def test_top_level_transfer_keeps_the_parallel_element_map(kind, parallel):
    """A bulk transfer nobody re-enters keeps the canonical parallel element map -- ``memcpy`` is not the
    default."""
    sdfg, node = transfer_sdfg(f"{kind}_top_level", None, kind)
    assert selected(kind, node, sdfg) == (parallel, False)


def test_passes_are_idempotent():
    """The pass runs in the canonicalize band AND in the ``finalize_for_target`` tail, so a
    second application must find nothing left to do."""
    sdfg = one_map_sdfg("idempotent_map", [BELOW_BREAK_EVEN], [f"0:{BELOW_BREAK_EVEN}"], loop_end="N")
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None


def test_strided_re_entered_copy_is_a_sequential_element_map():
    """A non-contiguous copy has no single-``memcpy`` form: it expands to an element map, sequential because a
    long loop re-enters it."""
    sdfg, node = transfer_sdfg("strided_copy_in_loop", "N", "copy", subset="0:cnt:2", pre_assign={"cnt": "it + 1"})
    assert selected("copy", node, sdfg) == ("MappedTasklet", True)
    state = next(st for st in sdfg.states() if node in st.nodes())
    node.implementation = "MappedTasklet"
    expanded = node.expand(state)
    maps = [n for n, _ in state.sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]
    assert expanded and maps and all(m.map.schedule == dtypes.ScheduleType.Sequential for m in maps)


# Reproducer: Fix  copies between different types (#2663) (e219ad0e89)
def test_converting_re_entered_copy_is_not_memcpy():
    """A converting copy is a cast, so a ``memcpy`` cannot do it: the values must be converted."""
    sdfg, node = transfer_sdfg("converting_copy_in_loop", "N", "copy")
    sdfg.arrays["dst"].dtype = dace.float32
    assert selected("copy", node, sdfg)[0] != "MemcpyCPU"

    src = np.arange(1, 9, dtype=np.float64)
    dst = np.zeros(8, dtype=np.float32)
    sdfg(src=src, dst=dst, N=8)
    np.testing.assert_array_equal(dst, src)


def short_map_over_a_pinned_inner_map(name, inner_end):
    """``map b in 0:BELOW { map (Sequential) j in 0:inner_end { a[b, j] = 1 } }``."""
    sdfg = dace.SDFG(name)
    for extent in (BELOW_BREAK_EVEN, inner_end):
        for sym in dace.symbolic.free_symbols_and_functions(extent):
            label = str(sym)
            if label not in sdfg.symbols and label not in sdfg.arrays:
                sdfg.add_symbol(label, dace.int64)
    sdfg.add_array("a", [BELOW_BREAK_EVEN, inner_end], dace.float64)
    state = sdfg.add_state()
    oe, ox = state.add_map("outer", {"b": f"0:{BELOW_BREAK_EVEN}"})
    ie, ix = state.add_map("inner", {"j": f"0:{inner_end}"}, schedule=dtypes.ScheduleType.Sequential)
    t = state.add_tasklet("one", {}, {"out": None}, "out = 1.0")
    state.add_nedge(oe, ie, dace.Memlet())
    state.add_nedge(ie, t, dace.Memlet())
    state.add_memlet_path(t, ix, ox, state.add_write("a"), src_conn="out", memlet=dace.Memlet("a[b, j]"))
    sdfg.validate()
    return sdfg


def test_a_short_map_over_a_pinned_inner_map_counts_the_whole_nest():
    """The inner map is already ``Sequential`` (a reduction axis split off), so no release gives its work to
    another region: the outer map's fork pays for ``BELOW * N`` iterations, not ``BELOW`` (gem's tail points)."""
    sdfg = short_map_over_a_pinned_inner_map("short_over_pinned_big", "N")
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert schedules(sdfg)["outer"] == dtypes.ScheduleType.CPU_Multicore


# Reproducer: TSVC s1232 generated ``if(... b ... )`` before the loop that declares ``b``.
def test_a_runtime_guard_does_not_read_the_maps_own_iterator():
    sdfg = one_map_sdfg("triangular_runtime_guard", [N, N], ["0:N", "0:Min(N - 1, __i0 // 8)"])
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    result = np.zeros((64, 64))
    sdfg.compile()(a=result, N=64)

    entry = next(n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry))
    assert entry.map.omp_parallel_if is None
    expected = np.zeros((64, 64))
    for row in range(64):
        expected[row, : min(63, row // 8)] = 1.0
    assert np.array_equal(result, expected)


def test_a_short_map_over_a_short_pinned_inner_map_goes_sequential():
    sdfg = short_map_over_a_pinned_inner_map("short_over_pinned_small", 1)
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert schedules(sdfg)["outer"] == dtypes.ScheduleType.Sequential


# Reproducer: cloudsc_monolith's one block map carried ``if(nblocks >= 256)``: the work guard counted the blocks only,
# not the level loops over ``klev`` in its nested body, so small block counts ran the whole kernel on one thread.
def test_a_nested_body_with_a_symbolic_loop_needs_no_work_guard():
    """A map over ``N`` whose nested body loops over ``M``: each iteration is large work, so no runtime threshold."""
    inner = dace.SDFG("block_body")
    inner.add_symbol("M", dace.int64)
    inner.add_array("row", [M], dace.float64)
    loop = LoopRegion("levels", "k < M", "k", "k = 0", "k = k + 1")
    inner.add_node(loop, is_start_block=True)
    body = loop.add_state("level", is_start_block=True)
    tasklet = body.add_tasklet("set", {}, {"out"}, "out = 1.0")
    body.add_edge(tasklet, "out", body.add_write("row"), None, dace.Memlet("row[k]"))

    sdfg = dace.SDFG("guard_nested_loop")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("a", [N, M], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("blocks", {"i": "0:N"})
    nest = state.add_nested_sdfg(inner, {}, {"row": None}, {"M": "M"})
    state.add_nedge(entry, nest, dace.Memlet())
    state.add_memlet_path(nest, exit_node, state.add_write("a"), src_conn="row", memlet=dace.Memlet("a[i, 0:M]"))
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert entry.map.schedule == dtypes.ScheduleType.CPU_Multicore
    assert entry.map.omp_parallel_if is None, entry.map.omp_parallel_if


# Reproducer: velocity_tendencies' level map (``nlev`` = 90) carried ``if(nlev >= 256)``: its nested body runs the edge
# maps over ``nproma``, which neither the guard's count nor the nested-loop check saw, so the whole edge phase ran on
# one thread (vt C at 0.8x numba).
def test_a_nested_body_with_a_symbolic_map_needs_no_work_guard():
    """A map over ``N`` whose nested body maps over ``M``: each iteration is large work, so no runtime threshold."""
    inner = dace.SDFG("level_body")
    inner.add_symbol("M", dace.int64)
    inner.add_array("row", [M], dace.float64)
    body = inner.add_state("edges", is_start_block=True)
    body.add_mapped_tasklet("set", {"k": "0:M"}, {}, "out = 1.0", {"out": dace.Memlet("row[k]")}, external_edges=True)

    sdfg = dace.SDFG("guard_nested_map")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("a", [N, M], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("levels", {"i": "0:N"})
    nest = state.add_nested_sdfg(inner, {}, {"row": None}, {"M": "M"})
    state.add_nedge(entry, nest, dace.Memlet())
    state.add_memlet_path(nest, exit_node, state.add_write("a"), src_conn="row", memlet=dace.Memlet("a[i, 0:M]"))
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    assert entry.map.schedule == dtypes.ScheduleType.CPU_Multicore
    assert entry.map.omp_parallel_if is None, entry.map.omp_parallel_if


if __name__ == "__main__":
    test_map_of_at_most_one_trip_by_the_sdfg_facts_is_released()
    test_map_below_break_even_goes_sequential()
    test_map_above_break_even_stays_parallel()
    test_symbolic_extent_stays_parallel()
    test_a_symbolic_map_enters_a_team_only_when_its_runtime_extent_pays_for_one()
    test_the_work_guard_counts_every_sequential_map_of_the_body()
    test_runtime_guard_threshold_zero_disables_the_guard()
    test_map_re_entered_by_symbolic_loop_stays_parallel()
    for in_loop in [True, False]:
        test_a_data_segment_map_in_a_sequential_loop_goes_sequential(in_loop)
    test_a_sequential_map_made_after_the_labels_says_it_reduces()
    test_a_row_length_map_in_a_sequential_loop_goes_sequential()
    for order_is_small in [True, False]:
        test_a_stencil_width_map_in_a_sequential_loop_goes_sequential(order_is_small)
    test_an_extent_read_from_data_once_before_the_loop_stays_parallel()
    test_an_extent_only_the_loop_variable_moves_stays_parallel()
    test_map_inside_a_conditional_is_decided()
    test_one_trip_map_releases_the_maps_in_its_body()
    test_released_maps_get_their_own_staged_scalars()
    test_a_map_reading_a_shared_scalar_first_stays_under_its_parent()
    test_triangular_map_in_loop_stays_parallel()
    test_wide_map_in_time_loop_stays_parallel()
    test_provably_short_loop_is_not_re_entry()
    test_nested_parallel_map_is_always_sequentialized()
    test_nested_parallel_canonical_form_is_valid()
    test_runtime_guard_threshold_zero_disables_the_guard()
    test_library_node_in_long_loop_stays_parallel()
    test_library_node_over_a_data_segment_in_a_loop_goes_sequential()
    test_library_node_over_a_data_segment_of_wide_rows_stays_parallel()
    test_library_node_with_one_small_segment_memlet_over_wide_rows_stays_parallel("K")
    test_library_node_with_one_small_segment_memlet_over_wide_rows_stays_parallel("M")
    test_a_data_segment_map_whose_body_is_wide_work_stays_parallel()
    test_a_data_segment_map_reducing_its_wide_body_stays_sequential()
    test_a_data_segment_times_a_wide_axis_stays_parallel_and_collapses()
    test_library_node_in_short_loop_stays_parallel()
    for kind, implementation in [("copy", "MemcpyCPU"), ("memset", "CPU")]:
        test_re_entered_transfer_collapses_to_libc(kind, implementation)
    for kind, parallel in [("copy", "MappedTasklet"), ("memset", "pure")]:
        test_a_loop_that_keeps_the_transfer_size_does_not_sequentialize_it(kind, parallel)
    for kind, parallel in [("copy", "MappedTasklet"), ("memset", "pure")]:
        test_top_level_transfer_keeps_the_parallel_element_map(kind, parallel)
    test_passes_are_idempotent()
    test_strided_re_entered_copy_is_a_sequential_element_map()
    test_converting_re_entered_copy_is_not_memcpy()
    test_a_short_map_over_a_pinned_inner_map_counts_the_whole_nest()
    test_a_runtime_guard_does_not_read_the_maps_own_iterator()
    test_a_short_map_over_a_short_pinned_inner_map_goes_sequential()
    test_a_nested_body_with_a_symbolic_loop_needs_no_work_guard()
    test_a_nested_body_with_a_symbolic_map_needs_no_work_guard()
