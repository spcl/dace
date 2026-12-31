# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A parallel CPU map never shares out a SMALL axis.

``nblks`` is declared ``SMALL``: a handful of blocks, much smaller than ``nproma``. The CPU code generator shares
out the first parameter of a map, so a map over ``(b, i)`` gave each of ``nblks`` threads a whole block and left the
rest idle. The leading SMALL axes are now shared out together with the first large one (``collapse``), every axis in
its order, so the contiguous axis stays innermost; a map over SMALL axes only, around a map over large ones, is
collapsed with it, or turns sequential when the inner range reads the block.
"""

import numpy as np

import dace
from dace import dtypes
from dace.libraries.standard.nodes.fill.node import FillLibraryNode
from dace.sdfg import infer_types, nodes
from dace.symbolic_facts import SMALL_CONSTANT_EXTENT
from dace.transformation.helpers import collapsed_dimensions
from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import DecideCpuParallelAxes
from dace.transformation.passes.cpu_specialization.machine import ITERATIONS_PER_THREAD, topology
from dace.transformation.passes.cpu_specialization.pipeline import cpu_specialize

PAR = dtypes.ScheduleType.CPU_Multicore
SEQ = dtypes.ScheduleType.Sequential
NBLKS, NPROMA = 3, 50
BLOCK = 64


def blocked_sdfg(name: str, small: bool = True) -> dace.SDFG:
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("nblks", dace.int64)
    if small:
        sdfg.add_premise("nblks", dace.PremiseKind.SMALL)
    sdfg.add_symbol("nproma", dace.int64)
    sdfg.add_array("A", ["nblks", "nproma"], dace.float64)
    sdfg.add_array("B", ["nblks", "nproma"], dace.float64)
    return sdfg


def one_map(name: str, small: bool = True) -> dace.SDFG:
    """``B = 2 * A + 1`` in one parallel map over ``(b, i)``."""
    sdfg = blocked_sdfg(name, small)
    state = sdfg.add_state("compute")
    state.add_mapped_tasklet(
        "scale",
        {"b": "0:nblks", "i": "0:nproma"},
        {"x": dace.Memlet("A[b, i]")},
        "y = 2.0 * x + 1.0",
        {"y": dace.Memlet("B[b, i]")},
        schedule=PAR,
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def nested_maps(name: str, inner_range: str = "0:nproma") -> dace.SDFG:
    """``B = 2 * A + 1`` in a parallel map over ``b`` around a sequential map over ``i``."""
    sdfg = blocked_sdfg(name)
    state = sdfg.add_state("compute")
    outer_entry, outer_exit = state.add_map("blocks", {"b": "0:nblks"}, schedule=PAR)
    inner_entry, inner_exit = state.add_map("rows", {"i": inner_range}, schedule=SEQ)
    tasklet = state.add_tasklet("scale", {"x"}, {"y"}, "y = 2.0 * x + 1.0")
    state.add_memlet_path(
        state.add_read("A"), outer_entry, inner_entry, tasklet, dst_conn="x", memlet=dace.Memlet("A[b, i]")
    )
    state.add_memlet_path(
        tasklet, inner_exit, outer_exit, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[b, i]")
    )
    sdfg.validate()
    return sdfg


def collapse_of(sdfg: dace.SDFG) -> int:
    """The ``collapse`` of the one parallel map in the ``compute`` state."""
    state = next(s for s in sdfg.states() if s.label == "compute")
    return next(
        n.map.schedule.collapse for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.schedule == PAR
    )


def map_nest(sdfg: dace.SDFG) -> list[tuple[list[str], dtypes.ScheduleType]]:
    """Every map's parameters and schedule, outermost first."""
    state = next(s for s in sdfg.states() if s.label == "compute")
    scopes = state.scope_dict()

    def depth(node: nodes.Node) -> int:
        level = 0
        while scopes[node] is not None:
            node, level = scopes[node], level + 1
        return level

    entries = sorted((n for n in state.nodes() if isinstance(n, nodes.MapEntry)), key=depth)
    return [(e.map.params, e.map.schedule) for e in entries]


def check_values(sdfg: dace.SDFG) -> None:
    A = np.random.default_rng(11).random((NBLKS, NPROMA))
    B = np.zeros_like(A)
    sdfg(A=A, B=B, nblks=NBLKS, nproma=NPROMA)
    np.testing.assert_allclose(B, 2.0 * A + 1.0)


def test_a_leading_block_axis_is_collapsed_with_the_next():
    sdfg = one_map("cpu_block_first")
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert map_nest(sdfg) == [(["b", "i"], PAR)]
    assert collapse_of(sdfg) == 2
    check_values(sdfg)


def test_a_block_map_around_a_row_map_shares_out_the_rows():
    sdfg = nested_maps("cpu_block_around_rows")
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert map_nest(sdfg) == [(["b", "i"], PAR)]
    assert collapse_of(sdfg) == 2
    check_values(sdfg)


def test_a_row_map_whose_range_reads_the_block_shares_out_the_rows():
    """The rows depend on the block; nothing collapses, the block map turns sequential and the rows are shared out."""
    sdfg = nested_maps("cpu_block_dependent_rows", inner_range="0:nproma - b")
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert map_nest(sdfg) == [(["b"], SEQ), (["i"], PAR)]


def test_a_block_map_without_a_large_axis_runs_sequentially():
    """Only ``SMALL`` axes: a handful of iterations, too few to share out."""
    sdfg = blocked_sdfg("cpu_blocks_only")
    state = sdfg.add_state("compute")
    state.add_mapped_tasklet(
        "first",
        {"b": "0:nblks"},
        {"x": dace.Memlet("A[b, 0]")},
        "y = x",
        {"y": dace.Memlet("B[b, 0]")},
        schedule=PAR,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    assert map_nest(sdfg) == [(["b"], SEQ)]


def test_a_block_axis_after_a_large_one_keeps_its_place():
    """Only a leading SMALL axis moves: a map over ``(i, b)`` already shares out ``i``."""
    sdfg = blocked_sdfg("cpu_block_second")
    state = sdfg.add_state("compute")
    state.add_mapped_tasklet(
        "scale",
        {"i": "0:nproma", "b": "0:nblks"},
        {"x": dace.Memlet("A[b, i]")},
        "y = 2.0 * x + 1.0",
        {"y": dace.Memlet("B[b, i]")},
        schedule=PAR,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None
    assert map_nest(sdfg) == [(["i", "b"], PAR)]


def test_without_small_symbols_nothing_changes():
    sdfg = one_map("cpu_no_small", small=False)
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None
    assert map_nest(sdfg) == [(["b", "i"], PAR)]


def test_a_leading_literal_small_axis_is_collapsed_with_the_next():
    """A literal extent below ``SMALL_CONSTANT_EXTENT`` is as small as a ``SMALL`` symbol: no symbol is declared."""
    sdfg = dace.SDFG("cpu_literal_block_first")
    sdfg.add_symbol("nproma", dace.int64)
    sdfg.add_array("A", [NBLKS, "nproma"], dace.float64)
    sdfg.add_array("B", [NBLKS, "nproma"], dace.float64)
    state = sdfg.add_state("compute")
    state.add_mapped_tasklet(
        "scale",
        {"b": f"0:{NBLKS}", "i": "0:nproma"},
        {"x": dace.Memlet("A[b, i]")},
        "y = 2.0 * x + 1.0",
        {"y": dace.Memlet("B[b, i]")},
        schedule=PAR,
        external_edges=True,
    )
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert map_nest(sdfg) == [(["b", "i"], PAR)]
    assert collapse_of(sdfg) == 2
    A = np.random.default_rng(11).random((NBLKS, NPROMA))
    B = np.zeros_like(A)
    sdfg(A=A, B=B, nproma=NPROMA)
    np.testing.assert_allclose(B, 2.0 * A + 1.0)


def test_cpu_specialize_never_shares_out_a_block_axis():
    for sdfg in (one_map("cpu_spec_one_map"), nested_maps("cpu_spec_nested")):
        for entry in (e for e, _ in sdfg.all_nodes_recursive() if isinstance(e, nodes.MapEntry)):
            entry.map.schedule = dtypes.ScheduleType.Default
        cpu_specialize(sdfg)
        # ``b`` is shared out only collapsed with ``i``
        state = next(s for s in sdfg.states() if s.label == "compute")
        for entry in (n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.schedule == PAR):
            assert entry.map.params[0] != "b" or entry.map.schedule.collapse >= 2, map_nest(sdfg)
        check_values(sdfg)


def expanded_fill_maps(small: bool) -> list[tuple[list[str], dtypes.ScheduleType, int]]:
    """Expand a whole-array fill of ``B`` into its element map and return that map nest, outermost first."""
    sdfg = blocked_sdfg("cpu_expanded_fill_small" if small else "cpu_expanded_fill", small)
    state = sdfg.add_state("compute")
    fill = FillLibraryNode("fill", value=0.0)
    fill.implementation = "pure"
    state.add_node(fill)
    state.add_edge(
        fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, state.add_write("B"), None, dace.Memlet("B[0:nblks, 0:nproma]")
    )
    sdfg.validate()
    # As finalization leaves it for code generation: the top-level node scheduled on the device.
    infer_types.set_default_schedule_and_storage_types(sdfg, None)
    fill.expand(state)
    nested = next(n for n in state.nodes() if isinstance(n, nodes.NestedSDFG))
    inner = next(iter(nested.sdfg.states()))
    scopes = inner.scope_dict()
    entries = [n for n in inner.nodes() if isinstance(n, nodes.MapEntry)]
    entries.sort(key=lambda e: scopes[e] is not None)
    B = np.ones((NBLKS, NPROMA))
    sdfg(A=np.zeros((NBLKS, NPROMA)), B=B, nblks=NBLKS, nproma=NPROMA)
    np.testing.assert_allclose(B, 0.0)
    return [(e.map.params, e.map.schedule, collapsed_dimensions(e.map)) for e in entries]


def test_a_library_expansion_never_shares_out_a_block_axis():
    """A library node expands at code generation, after ``DecideCpuParallelAxes``: a whole-array fill of a
    ``(nblks, nproma)`` temporary was one map shared out over ``nblks`` -- velocity_tendencies at one block
    filled five ``(nblks, nlev, nproma)`` temporaries per call on one thread each."""
    assert expanded_fill_maps(small=True) == [(["__i0", "__i1"], PAR, 2)]
    assert expanded_fill_maps(small=False) == [(["__i0", "__i1"], PAR, 1)]


def block_strip_sdfg(name: str, ranges: dict[str, str], inner: dict[str, str] | None = None, wcr: bool = False):
    """``B[b, p, c] = 2 * A[b, p, c] + 1`` over ``(nblocks, 64, ncol)``: one map over ``ranges``, or a map over
    ``ranges`` around a sequential map over ``inner``."""
    sdfg = dace.SDFG(name)
    for size in ("nblocks", "ncol"):
        sdfg.add_symbol(size, dace.int64)
    sdfg.add_array("A", ["nblocks", BLOCK, "ncol"], dace.float64)
    sdfg.add_array("B", ["nblocks", BLOCK, "ncol"], dace.float64)
    state = sdfg.add_state("compute")
    if inner is None:
        state.add_mapped_tasklet(
            "scale",
            ranges,
            {"x": dace.Memlet("A[b, p, c]")},
            "y = 2.0 * x + 1.0",
            {"y": dace.Memlet("B[b, p, c]", wcr="lambda a, b: a + b" if wcr else None)},
            schedule=PAR,
            external_edges=True,
        )
    else:
        outer_entry, outer_exit = state.add_map("blocks", ranges, schedule=PAR)
        inner_entry, inner_exit = state.add_map("cols", inner, schedule=SEQ)
        tasklet = state.add_tasklet("scale", {"x"}, {"y"}, "y = 2.0 * x + 1.0")
        state.add_memlet_path(
            state.add_read("A"), outer_entry, inner_entry, tasklet, dst_conn="x", memlet=dace.Memlet("A[b, p, c]")
        )
        state.add_memlet_path(
            tasklet, inner_exit, outer_exit, state.add_write("B"), src_conn="y", memlet=dace.Memlet("B[b, p, c]")
        )
    sdfg.validate()
    return sdfg


def check_block_strip(sdfg: dace.SDFG, nblocks: int = 2, ncol: int = 5) -> None:
    A = np.random.default_rng(12).random((nblocks, BLOCK, ncol))
    B = np.zeros_like(A)
    sdfg(A=A, B=B, nblocks=nblocks, ncol=ncol)
    np.testing.assert_allclose(B, 2.0 * A + 1.0)


def test_a_symbolic_block_count_is_collapsed_with_the_points_and_the_columns_stay_vectorizable():
    """``nblocks`` alone may leave threads idle; blocks and points are shared out together, the columns run in an inner
    sequential map that takes ``simd``."""
    sdfg = block_strip_sdfg("cpu_collapse_block_strip", {"b": "0:nblocks", "p": f"0:{BLOCK}", "c": "0:ncol"})
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert map_nest(sdfg) == [(["b", "p"], PAR), (["c"], SEQ)]
    assert collapse_of(sdfg) == 2
    code = "".join(obj.clean_code for obj in sdfg.generate_code())
    assert "collapse(2)" in code and "omp simd" in code
    check_block_strip(sdfg)


def test_a_leaf_map_never_collapses_its_innermost_axis():
    sdfg = one_map("cpu_collapse_keeps_innermost", small=False)
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None
    assert map_nest(sdfg) == [(["b", "i"], PAR)] and collapse_of(sdfg) == 1


def test_a_first_axis_that_fills_the_team_is_shared_out_alone():
    # Not a few-trip map either, which a host with few cores would make it
    extent = max(ITERATIONS_PER_THREAD * topology().physical_cores, SMALL_CONSTANT_EXTENT)
    sdfg = block_strip_sdfg("cpu_collapse_wide_first", {"b": f"0:{extent}", "p": f"0:{BLOCK}", "c": "0:ncol"})
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None
    assert map_nest(sdfg) == [(["b", "p", "c"], PAR)] and collapse_of(sdfg) == 1


def test_a_map_around_a_loop_keeps_its_innermost_axis_out_of_the_collapse():
    """A body loop does not make the map's innermost axis free to collapse: it is still the contiguous one."""
    sdfg = block_strip_sdfg("cpu_collapse_around_loop", {"b": "0:nblocks", "p": f"0:{BLOCK}"}, {"c": "0:ncol"})
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None
    assert map_nest(sdfg) == [(["b", "p"], PAR), (["c"], SEQ)] and collapse_of(sdfg) == 1


def test_a_reducing_or_triangular_map_is_not_collapsed():
    reducing = block_strip_sdfg("cpu_collapse_wcr", {"b": "0:nblocks", "p": f"0:{BLOCK}", "c": "0:ncol"}, wcr=True)
    triangular = block_strip_sdfg("cpu_collapse_triangle", {"b": "0:nblocks", "p": "0:b + 1", "c": "0:ncol"})
    for sdfg in (reducing, triangular):
        assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is None
        assert map_nest(sdfg) == [(["b", "p", "c"], PAR)] and collapse_of(sdfg) == 1


def test_a_map_reducing_into_an_unindexed_output_collapses_every_axis():
    """``addusxx_g``: ``R[idx[g]] += A[t, a, g]`` over ``(ntyp, nat, ngms)`` reduces into an output no axis indexes (an
    OpenMP array ``reduction``); sharing out ``ntyp`` alone would leave all but one or two threads idle."""
    sdfg = dace.SDFG("cpu_collapse_scatter_reduction")
    for size in ("ntyp", "nat", "ngms", "nnr"):
        sdfg.add_symbol(size, dace.int64)
    sdfg.add_array("A", ["ntyp", "nat", "ngms"], dace.float64)
    sdfg.add_array("idx", ["ngms"], dace.int64)
    sdfg.add_array("R", ["nnr"], dace.float64)
    state = sdfg.add_state("compute")
    entry, exit_ = state.add_map("scatter", {"t": "0:ntyp", "a": "0:nat", "g": "0:ngms"}, schedule=PAR)
    tasklet = state.add_tasklet("add", {"x", "i"}, {"y"}, "y[i] = x")
    state.add_memlet_path(state.add_read("A"), entry, tasklet, dst_conn="x", memlet=dace.Memlet("A[t, a, g]"))
    state.add_memlet_path(state.add_read("idx"), entry, tasklet, dst_conn="i", memlet=dace.Memlet("idx[g]"))
    state.add_memlet_path(
        tasklet,
        exit_,
        state.add_write("R"),
        src_conn="y",
        memlet=dace.Memlet("R[0:nnr]", wcr="lambda a, b: a + b", dynamic=True),
    )
    sdfg.validate()
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) == 1
    assert map_nest(sdfg) == [(["t", "a", "g"], PAR)] and collapse_of(sdfg) == 3


PAIRS, TERMS = dace.symbol("PAIRS"), dace.symbol("TERMS")


@dace.program
def pair_sums(X: dace.float64[PAIRS, PAIRS, TERMS], M: dace.float64[PAIRS, PAIRS]):
    for i, j in dace.map[0:PAIRS, 0:PAIRS]:
        acc = 0.0
        for g in range(TERMS):
            acc = acc + X[i, j, g]
        M[i, j] = acc


def test_a_map_whose_body_runs_a_long_loop_collapses_its_innermost_axis_too():
    """newdxx_g: a pair map over 19 x 19 projector pairs, each a sum over the G vectors, shared out its 19 rows alone. A
    body that loops does not vectorize, so both axes are shared out."""
    sdfg = pair_sums.to_sdfg(simplify=True)
    entry, state = next(
        (n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry) and n.map.params == ["i", "j"]
    )
    assert any(isinstance(n, nodes.NestedSDFG) for n in state.scope_children()[entry])
    entry.map.schedule = PAR
    assert DecideCpuParallelAxes().apply_pass(sdfg, {}) is not None
    assert entry.map.schedule.collapse == 2
    assert "collapse(2)" in "".join(obj.clean_code for obj in sdfg.generate_code())
    X = np.random.default_rng(13).random((5, 5, 7))
    M = np.zeros((5, 5))
    sdfg(X=X, M=M, PAIRS=5, TERMS=7)
    np.testing.assert_allclose(M, X.sum(axis=2))


if __name__ == "__main__":
    test_a_leading_block_axis_is_collapsed_with_the_next()
    test_a_block_map_around_a_row_map_shares_out_the_rows()
    test_a_row_map_whose_range_reads_the_block_shares_out_the_rows()
    test_a_block_map_without_a_large_axis_runs_sequentially()
    test_a_block_axis_after_a_large_one_keeps_its_place()
    test_without_small_symbols_nothing_changes()
    test_a_leading_literal_small_axis_is_collapsed_with_the_next()
    test_cpu_specialize_never_shares_out_a_block_axis()
    test_a_library_expansion_never_shares_out_a_block_axis()
    test_a_symbolic_block_count_is_collapsed_with_the_points_and_the_columns_stay_vectorizable()
    test_a_leaf_map_never_collapses_its_innermost_axis()
    test_a_first_axis_that_fills_the_team_is_shared_out_alone()
    test_a_map_around_a_loop_keeps_its_innermost_axis_out_of_the_collapse()
    test_a_reducing_or_triangular_map_is_not_collapsed()
    test_a_map_reducing_into_an_unindexed_output_collapses_every_axis()
    test_a_map_whose_body_runs_a_long_loop_collapses_its_innermost_axis_too()
