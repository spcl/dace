# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Canonicalization maps a loop over a SMALL axis it proves independent; specialization decides it gets no threads.

``nblks`` is declared small (a handful of blocks). Every path that turns a loop into
a map -- the ``ParallelizeLoops`` sweep, a lift a caller has proven independent, the sibling chain and the whole
canonicalization pipeline -- maps the ``nblks`` loops like the ``nproma`` ones; the CPU specialization then never
shares out ``nblks`` alone. The wavefront skew still refuses a SMALL front.
"""

import numpy as np

import dace
from dace import symbolic
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion, SymbolResolver
from dace.transformation import helpers as xfh
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import DecideCpuParallelAxes
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.parallelization.parallelize_loops import ParallelizeLoops, parallelize_loop
from dace.transformation.passes.parallelization.wavefront.skew import WavefrontSkew

nblks = dace.symbol("nblks", dace.int64)
nproma = dace.symbol("nproma", dace.int64)

NBLKS, NPROMA = 3, 40


def loops(sdfg: dace.SDFG) -> list[LoopRegion]:
    return [r for r in sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion) and r.loop_variable]


def maps(sdfg: dace.SDFG) -> list[tuple[nodes.MapEntry, dace.SDFGState]]:
    return [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]


def small_map_params(sdfg: dace.SDFG) -> list[str]:
    """Every map parameter, anywhere in ``sdfg``, whose range spans SMALL symbols only."""
    resolver = SymbolResolver()
    found = []
    for entry, state in maps(sdfg):
        facts = resolver.facts_at(state, entry)
        for param, (begin, end, _) in zip(entry.map.params, entry.map.range.ranges):
            if symbolic.is_small(end - begin, facts):
                found.append(param)
    return found


def parsed(program: dace.frontend.python.parser.DaceProgram) -> dace.SDFG:
    """``program`` with few blocks."""
    sdfg = program.to_sdfg(simplify=True)
    sdfg.add_premise("nblks", dace.PremiseKind.SMALL)
    return sdfg


@dace.program
def blocked_axpy(A: dace.float64[nblks, nproma], B: dace.float64[nblks, nproma]):
    for b in range(nblks):
        for i in range(nproma):
            B[b, i] = 2.0 * A[b, i] + 1.0


@dace.program
def blocked_columns(A: dace.float64[nproma, nblks], B: dace.float64[nproma, nblks]):
    for i in range(nproma):
        for b in range(nblks):
            B[i, b] = A[i, b] - 3.0 * A[i, 0]


def run_blocked(sdfg: dace.SDFG, shape: tuple[int, int], reference) -> None:
    rng = np.random.default_rng(7)
    A = rng.random(shape)
    B = np.zeros(shape)
    sdfg(A=A, B=B, nblks=NBLKS, nproma=NPROMA)
    assert np.allclose(B, reference(A))


def test_parallelize_loops_maps_the_block_loop():
    sdfg = parsed(blocked_axpy)
    assert ParallelizeLoops().apply_pass(sdfg, {})
    sdfg.validate()
    assert small_map_params(sdfg), "the independent nblks loop is a map"
    assert any("nproma" in str(entry.map.range) for entry, _ in maps(sdfg))
    assert not loops(sdfg)
    run_blocked(sdfg, (NBLKS, NPROMA), lambda A: 2.0 * A + 1.0)


def test_parallelize_loops_maps_an_inner_block_loop():
    sdfg = parsed(blocked_columns)
    assert ParallelizeLoops().apply_pass(sdfg, {})
    sdfg.validate()
    assert small_map_params(sdfg), "the independent nblks loop is a map"
    assert any("nproma" in str(entry.map.range) for entry, _ in maps(sdfg))
    run_blocked(sdfg, (NPROMA, NBLKS), lambda A: A - 3.0 * A[:, :1])


def scaled_loop(extent: str) -> tuple[dace.SDFG, LoopRegion]:
    sdfg = dace.SDFG(f"scaled_loop_{extent}")
    sdfg.add_symbol("nblks", dace.int64)
    sdfg.add_premise("nblks", dace.PremiseKind.SMALL)
    sdfg.add_symbol("nproma", dace.int64)
    sdfg.add_array("A", ["nproma"], dace.float64)
    loop = LoopRegion("loop", f"i < {extent}", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("one", {}, {"o"}, "o = 1.0")
    body.add_edge(tasklet, "o", body.add_write("A"), None, dace.Memlet("A[i]"))
    return sdfg, loop


def test_a_proven_lift_maps_a_small_loop():
    """A caller's independence proof lifts a SMALL loop like any other."""
    sdfg, loop = scaled_loop("nblks")
    assert parallelize_loop(sdfg, loop, proven=True)
    assert loops(sdfg) == []
    assert [entry.map.params for entry, _ in maps(sdfg)] == [["i"]]


def test_a_proven_lift_of_a_large_loop_still_lifts():
    sdfg, loop = scaled_loop("nproma")
    assert parallelize_loop(sdfg, loop, proven=True)
    assert loops(sdfg) == []
    assert [entry.map.params for entry, _ in maps(sdfg)] == [["i"]]


@dace.program
def sibling_chain_with_a_block_prefix(A: dace.float64[nproma, nproma]):
    for i in range(1, nproma):
        for j in range(0, nblks):
            A[i, j] = A[i - 1, j] + 1.0
        for k in range(nblks, nproma):
            A[i, k] = A[i - 1, k] * 0.5


def sibling_chain_reference(A: np.ndarray) -> np.ndarray:
    A = A.copy()
    for i in range(1, NPROMA):
        A[i, :NBLKS] = A[i - 1, :NBLKS] + 1.0
        A[i, NBLKS:] = A[i - 1, NBLKS:] * 0.5
    return A


def test_a_small_sibling_and_its_large_doall_sibling_both_map():
    """Both siblings are DOALL and become maps."""
    sdfg = parsed(sibling_chain_with_a_block_prefix)
    ParallelizeLoops().apply_pass(sdfg, {})
    sdfg.validate()
    ranges = [str(entry.map.range) for entry, _ in maps(sdfg)]
    assert any("nblks" in r and "nproma" in r for r in ranges), ranges
    A = np.random.default_rng(3).random((NPROMA, NPROMA))
    expected = sibling_chain_reference(A)
    sdfg(A=A, nblks=NBLKS, nproma=NPROMA)
    assert np.allclose(A, expected)


@dace.program
def wavefront_over_blocks(aa: dace.float64[nblks, nproma]):
    for i in range(1, nblks):
        for j in range(1, nproma):
            aa[i, j] = (aa[i, j - 1] + aa[i - 1, j]) / 1.9


@dace.program
def wavefront_within_blocks(aa: dace.float64[nproma, nblks]):
    for i in range(1, nproma):
        for j in range(1, nblks):
            aa[i, j] = (aa[i, j - 1] + aa[i - 1, j]) / 1.9


def test_wavefront_skew_refuses_a_nest_with_a_small_axis():
    """The front of a 2-D wavefront is at most as wide as the shorter axis: over a SMALL axis it is a SMALL map."""
    for program in (wavefront_over_blocks, wavefront_within_blocks):
        sdfg = parsed(program)
        assert WavefrontSkew().apply_pass(sdfg, {}) is None, program.name
        assert maps(sdfg) == []


@dace.program
def blocked_two_stage(A: dace.float64[nblks, nproma], B: dace.float64[nblks, nproma]):
    for b in range(nblks):
        for i in range(nproma):
            B[b, i] = A[b, i] * A[b, i]
    for b in range(nblks):
        for i in range(1, nproma):
            B[b, i] = B[b, i] + 0.5 * A[b, i - 1]


def blocked_two_stage_reference(A: np.ndarray) -> np.ndarray:
    B = A * A
    B[:, 1:] += 0.5 * A[:, :-1]
    return B


def test_canonicalize_maps_a_block_axis_it_proves_independent():
    for program, shape, reference in (
        (blocked_axpy, (NBLKS, NPROMA), lambda A: 2.0 * A + 1.0),
        (blocked_columns, (NPROMA, NBLKS), lambda A: A - 3.0 * A[:, :1]),
        (blocked_two_stage, (NBLKS, NPROMA), blocked_two_stage_reference),
    ):
        sdfg = canonicalize(parsed(program), validate=True)
        assert small_map_params(sdfg), program.name
        assert any("nproma" in str(entry.map.range) for entry, _ in maps(sdfg)), program.name
        run_blocked(sdfg, shape, reference)


@dace.program
def blocked_slice(A: dace.float64[nblks, nproma], B: dace.float64[nblks, nproma]):
    B[:] = 2.0 * A + 1.0


def test_the_cpu_target_never_shares_out_a_block_axis():
    """Canonicalization keeps the map a slice makes over ``(nblks, nproma)``; the CPU specialization then shares out
    ``nblks`` only collapsed with ``nproma``, never alone."""
    for program, shape, reference in (
        (blocked_slice, (NBLKS, NPROMA), lambda A: 2.0 * A + 1.0),
        (blocked_axpy, (NBLKS, NPROMA), lambda A: 2.0 * A + 1.0),
        (blocked_columns, (NPROMA, NBLKS), lambda A: A - 3.0 * A[:, :1]),
    ):
        sdfg = finalize_for_target(canonicalize(parsed(program)), "cpu")
        resolver = SymbolResolver()
        for entry, state in maps(sdfg):
            if entry.map.schedule == dace.ScheduleType.CPU_Multicore:
                facts = resolver.facts_at(state, entry)
                shared = entry.map.range.ranges[: entry.map.schedule.collapse]
                assert not all(symbolic.is_small(end - begin, facts) for begin, end, _ in shared), program.name
        run_blocked(sdfg, shape, reference)


def block_loop_over_data_bounds(small: bool = True) -> tuple[dace.SDFG, dace.SDFGState, nodes.MapEntry]:
    """ICON's block loop: ``jb`` over ``start_blk:end_blk + 1`` (symbols the program reads from data), its body a
    nested SDFG, so the map's memlets are dynamic, reading ``A[:, jb - off]`` with the Fortran lower bound ``off``."""
    sdfg = dace.SDFG("block_loop_over_data_bounds")
    for name in ("start_blk", "end_blk", "off", "np_"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_symbol("nb", dace.int64)
    if small:
        sdfg.add_premise("nb", dace.PremiseKind.SMALL)
    sdfg.add_array("A", ["np_", "nb"], dace.float64)
    sdfg.add_array("B", ["np_", "nb"], dace.float64)
    inner = dace.SDFG("block_body")
    for name in ("np_", "nb", "col"):
        inner.add_symbol(name, dace.int64)
    inner.add_array("a", ["np_", "nb"], dace.float64)
    inner.add_array("b", ["np_", "nb"], dace.float64)
    body = inner.add_state()
    body.add_mapped_tasklet(
        "row",
        {"i": "0:np_"},
        {"x": dace.Memlet("a[i, col]")},
        "y = 2.0 * x",
        {"y": dace.Memlet("b[i, col]")},
        external_edges=True,
    )
    state = sdfg.add_state()
    entry, exit_node = state.add_map("blocks", {"jb": "start_blk:end_blk + 1"})
    nested = state.add_nested_sdfg(inner, {"a"}, {"b"}, symbol_mapping={"np_": "np_", "nb": "nb", "col": "jb - off"})
    state.add_memlet_path(
        state.add_read("A"), entry, nested, dst_conn="a", memlet=dace.Memlet("A[0:np_, jb - off]", dynamic=True)
    )
    state.add_memlet_path(
        nested, exit_node, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[0:np_, jb - off]", dynamic=True)
    )
    sdfg.validate()
    return sdfg, state, entry


def test_a_block_index_into_a_small_dimension_bounds_its_map():
    """``jb - off`` addresses the SMALL ``nb`` dimension in bounds, so ``jb`` takes at most ``nb`` values: the map is
    as small as ``nb`` although its range is read from data (VT's GPU layout ran its block maps on 2 threads)."""
    sdfg, state, entry = block_loop_over_data_bounds()
    assert xfh.small_map_axes(state, entry, SymbolResolver()) == [True]


def test_a_block_index_into_a_default_dimension_bounds_nothing():
    sdfg, state, entry = block_loop_over_data_bounds(small=False)
    assert xfh.small_map_axes(state, entry, SymbolResolver()) == [False]


def test_the_cpu_target_gives_a_data_bounded_block_loops_threads_to_its_rows():
    """VT's GPU layout on the CPU: two blocks of 20480 cells. The block map runs sequentially and the row map inside
    it shares the cells out (it ran its block maps on 2 threads)."""
    sdfg, state, entry = block_loop_over_data_bounds()
    DecideCpuParallelAxes().apply_pass(sdfg, {})
    schedules = {
        tuple(n.map.params): n.map.schedule for n, owner in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)
    }
    assert schedules == {("jb",): dace.ScheduleType.Sequential, ("i",): dace.ScheduleType.CPU_Multicore}, schedules


if __name__ == "__main__":
    test_parallelize_loops_maps_the_block_loop()
    test_parallelize_loops_maps_an_inner_block_loop()
    test_a_proven_lift_maps_a_small_loop()
    test_a_proven_lift_of_a_large_loop_still_lifts()
    test_a_small_sibling_and_its_large_doall_sibling_both_map()
    test_wavefront_skew_refuses_a_nest_with_a_small_axis()
    test_canonicalize_maps_a_block_axis_it_proves_independent()
    test_the_cpu_target_never_shares_out_a_block_axis()
    test_a_block_index_into_a_small_dimension_bounds_its_map()
    test_a_block_index_into_a_default_dimension_bounds_nothing()
    test_the_cpu_target_gives_a_data_bounded_block_loops_threads_to_its_rows()
