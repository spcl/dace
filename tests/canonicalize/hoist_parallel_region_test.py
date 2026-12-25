# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""One OpenMP team for a whole sequential loop, asserted on the pragmas that reach the compiler.

:class:`~dace.transformation.passes.cpu_specialization.hoist_parallel_region.HoistParallelRegion`
is a rewrite whose entire effect is in the emitted form: the computation, the iteration-to-thread
assignment and every barrier stay exactly as they were, and only the fork/join per trip of the
enclosing loop goes away. So the assertions here are on the emitted C++ -- ONE ``#pragma omp
parallel`` where there used to be one ``#pragma omp parallel for`` per trip -- paired with a
numeric check, because "it still computes the right answer" passes just as happily on the
un-hoisted form and is not the property at stake.

The refusal tests are the other half, and the more important one. Every statement inside a parallel
region that is not inside a worksharing construct runs once per THREAD, so a loop body carrying one
is a wrong answer waiting to happen; the pass has to leave those graphs untouched, byte for byte.
"""

import os

os.environ.setdefault("OMPI_MCA_pml", "ob1")
os.environ.setdefault("OMPI_MCA_btl", "self,vader")
os.environ.setdefault("UCX_VFS_ENABLE", "n")

import ctypes
import ctypes.util
import re
import warnings

import numpy as np
import pytest
import sympy

import dace
from dace import dtypes
from dace.properties import CodeBlock
from dace.sdfg import nodes as nd
from dace.sdfg.dealias import convert_legacy_nested_sdfgs
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from dace.transformation.passes.cpu_specialization.hoist_parallel_region import (
    WORKSHARED,
    HoistParallelRegion,
    narrow_whole_fills,
)
from dace.transformation.passes.cpu_specialization.strip_mine_interchange import StripMineInterchange
from dace.transformation.passes.cpu_specialization.supply_num_threads import SupplyNumThreads
from dace.transformation.passes.finalize.finalize import finalize_for_target
from dace.transformation.passes.gpu_specialization.scatter_reduce_passes import privatize_cpu_scatters
from tests.cfg_tree import assert_tree_matches_a_reset, spy_on_resets
from tests.corpus.tsvc import tsvc
from tests.corpus.tsvc.tsvc_numpy import REFERENCES

N = dace.symbol("N")

#: The three TSVC kernels whose canonical form is exactly "sequential loop around one parallel
#: map", i.e. the shape this pass exists for. ``s115`` additionally carries an anti-dependence
#: snapshot at the state's top level, which is the branch that has to be worksharing-wrapped.
#: Kernels the team hoist takes. ``s233`` is NOT among them any more: every one of its
#: loop-carried dependences is at distance zero in the map parameter, so ``StripMineInterchange``
#: claims it first and gives each tile its whole carry, which is the faster shape and the one this
#: file's ``test_the_canonical_form_keeps_every_barrier`` predicted a specialization stage would
#: take. Its numerics and its barrier policy are still checked, over ``TSVC_KERNELS`` below.
HOISTED_KERNELS = ["s115_d_single", "s119_d_single"]

#: Kernels tiled instead of hoisted -- one region for the nest either way, but the worksharing
#: construct sits OUTSIDE the carry rather than inside it.
TILED_KERNELS = ["s233_d_single"]

#: Every TSVC kernel this file finalizes, whichever of the two rewrites claims it.
TSVC_KERNELS = HOISTED_KERNELS + TILED_KERNELS


def finalized(name, tag):
    """``(kernel, sdfg)`` for one TSVC kernel put through canonicalize and the CPU perf tail."""
    kernel = tsvc.collect(name=name)[0]
    sdfg = tsvc.to_sdfg(kernel, tag, simplify=True)
    canonicalize(sdfg, validate=True)
    finalize_for_target(sdfg, "cpu")
    return kernel, sdfg


def pragmas(sdfg):
    """``(teams, per_trip_regions, worksharing_loops)`` counted in ``sdfg``'s emitted C++.

    A bare ``#pragma omp parallel`` opens a team; ``#pragma omp parallel for`` opens one AND
    distributes, which is the per-trip form this pass replaces; ``#pragma omp for`` distributes
    inside a team already open.
    """
    code = sdfg.generate_code()[0].clean_code
    return (
        len(re.findall(r"#pragma omp parallel(?! for)", code)),
        len(re.findall(r"#pragma omp parallel for", code)),
        len(re.findall(r"#pragma omp for", code)),
    )


def assert_matches_reference(kernel, sdfg):
    """The finalized kernel must reproduce the numpy reference element for element."""
    arrays, call_kwargs = tsvc.make_inputs(kernel)
    ref = {n: a.copy() for n, a in arrays.items()}
    REFERENCES[kernel.name](**ref, **call_kwargs)
    got = {n: a.copy() for n, a in arrays.items()}
    sdfg.compile()(**got, **call_kwargs)
    for n, arr in arrays.items():
        if np.issubdtype(arr.dtype, np.integer):
            continue
        assert np.allclose(ref[n], got[n], equal_nan=True), f"{kernel.name}: value mismatch on {n}"


def loop_region(container, label, end, var="it"):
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


def mapped_state(container, label, target, expr, ranges, schedule=dtypes.ScheduleType.CPU_Multicore, inputs=None):
    """A state whose only content is one mapped ``target[i] = expr`` tasklet over ``ranges``."""
    state = container.add_state(label, is_start_block=len(container.nodes()) == 0)
    params = {f"__i{i}": r for i, r in enumerate(ranges)}
    index = ",".join(params)
    state.add_mapped_tasklet(
        label,
        params,
        {f"in_{name}": dace.Memlet(f"{name}[{index}]") for name in (inputs or ())},
        f"out = {expr}",
        {"out": dace.Memlet(f"{target}[{index}]")},
        schedule=schedule,
        external_edges=True,
    )
    return state


def loop_over_map_sdfg(name):
    """``for it in 0:N { map i in 0:N: a[i] = 1.0 }`` -- the minimal hoistable shape."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    mapped_state(loop_region(sdfg, "outer", "N"), "body", "a", "1.0", ["0:N"])
    sdfg.validate()
    return sdfg


def teams(sdfg):
    """How many ``CPU_Persistent`` map scopes the pass left in ``sdfg``."""
    return sum(
        1
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nd.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Persistent
    )


def assert_declined(sdfg, why):
    """The pass must refuse ``sdfg`` AND leave it bit-identical."""
    before = sdfg.to_json()
    assert HoistParallelRegion().apply_pass(sdfg, {}) is None, why
    assert sdfg.to_json() == before, f"declining must not mutate the SDFG ({why})"


@pytest.mark.parametrize("name", HOISTED_KERNELS)
def test_one_team_replaces_the_per_trip_region(name):
    """The whole point: one ``#pragma omp parallel``, no ``#pragma omp parallel for`` left."""
    _kernel, sdfg = finalized(name, "hoist_" + name)
    team_count, per_trip, worksharing = pragmas(sdfg)
    assert team_count == 1, f"{name} must open exactly one team, got {team_count}"
    assert per_trip == 0, f"{name} must not open a region per trip, got {per_trip}"
    assert worksharing >= 1, f"{name} must still distribute its map, got {worksharing} omp-for"


@pytest.mark.parametrize("name", TSVC_KERNELS)
def test_finalized_kernel_matches_the_numpy_reference(name):
    """Neither rewrite reorders anything, so the values must be the reference's."""
    kernel, sdfg = finalized(name, "num_" + name)
    assert teams(sdfg) == (1 if name in HOISTED_KERNELS else 0), f"{name} took the wrong rewrite"
    assert_matches_reference(kernel, sdfg)


def tasklets_outside_the_map(sdfg):
    """Tasklets sitting beside a map rather than inside it, in every state that has one.

    Inside a hoisted team such a tasklet runs on EVERY thread. It is the hazard the snapshot
    wrapping existed to avoid, and it stays checkable however many worksharing loops the state
    ends up with. States with no map cannot replicate anything and are skipped -- the symbol
    assumption checks live in one.
    """
    loose = []
    for sd in sdfg.all_sdfgs_recursive():
        for state in sd.states():
            if not any(isinstance(n, nd.MapEntry) for n in state.nodes()):
                continue
            scope = state.scope_dict()
            loose += [
                f"{state.label}:{n.label}" for n in state.nodes() if isinstance(n, nd.Tasklet) and scope[n] is None
            ]
    return loose


def test_s115_keeps_every_store_inside_a_worksharing_map():
    """``s115`` no longer needs a snapshot beside its sweep, so the team distributes ONE loop.

    It used to be two. The read that looked like a write-after-read has no writer at all, so
    8d0f36f77 stopped ``break_anti_dependence`` splitting the sweep, and with no separate scalar
    store there is nothing left to wrap in a one-iteration map. That commit measured the pass's
    own suite and s115's numerics, not this count, which is how the pin came to disagree.

    Counting to two pinned the workaround rather than the property, so the count is stated as the
    shape it now has and the HAZARD is asserted directly: nothing may sit beside the map, where a
    hoisted team would run it per thread. That hazard check and the value check both hold with
    8d0f36f77 reverted as well -- only the count moved -- and the values are asserted here so a
    lost store cannot pass as a simplification.
    """
    kernel, sdfg = finalized("s115_d_single", "snapshot_s115")
    team_count, per_trip, worksharing = pragmas(sdfg)
    assert (team_count, per_trip) == (1, 0)
    assert worksharing == 1, "the sweep no longer carries a snapshot region beside it"
    assert not tasklets_outside_the_map(sdfg), "a store beside the map runs on every thread"
    assert_matches_reference(kernel, sdfg)


def test_wavefront_reaching_into_the_neighbouring_tile_is_still_correct():
    """``a[i, j] = a[i, j] + a[i-1, j] + a[i-1, j+1]``: the case a ``nowait`` would silently break.

    Every tile reads one element of the tile to its right, written on the previous trip. The team
    hoist keeps the barrier that makes that read safe, so this must agree with numpy exactly -- it
    is the kernel that catches a barrier removed one stage too early.
    """

    @dace.program
    def wf_diff_skew(a: dace.float64[N, N]):
        for i in range(1, N):
            for j in range(0, N - 1):
                a[i, j] = a[i, j] + a[i - 1, j] + a[i - 1, j + 1]

    sdfg = wf_diff_skew.to_sdfg(simplify=False)
    canonicalize(sdfg, validate=True)
    finalize_for_target(sdfg, "cpu")
    assert teams(sdfg) == 1, "the wavefront must hoist its team"
    assert pragmas(sdfg)[1] == 0, "no per-trip region may survive"

    rng = np.random.default_rng(1234)
    a = rng.random((37, 37))
    ref = a.copy()
    for i in range(1, 37):
        for j in range(0, 36):
            ref[i, j] = ref[i, j] + ref[i - 1, j] + ref[i - 1, j + 1]
    got = a.copy()
    sdfg.compile()(a=got, N=37)
    assert np.allclose(ref, got)


def test_minimal_loop_over_map_hoists():
    """The predicate's positive control: the refusal tests below differ from this by one node."""
    sdfg = loop_over_map_sdfg("hoistable")
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    assert teams(sdfg) == 1
    sdfg.validate()


def test_the_team_is_sized_to_the_work_one_trip_shares_out():
    """Every thread of the team joins the barrier after each trip's map, so a team of the machine's size around a
    short row costs more than the row: the region takes at most one thread per
    ``PARALLEL_MIN_WORK_PER_THREAD`` iterations of the largest map a trip runs, decided at run time."""
    sdfg = loop_over_map_sdfg("sized_team")
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    (team,) = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nd.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Persistent
    ]
    assert team.map.omp_team_work == sympy.Max(0, N) / 1024
    code = "\n".join(obj.clean_code for obj in sdfg.generate_code())
    assert "#pragma omp parallel num_threads(((Max(0, N) / 1024)) < 1 ? 1 : (" in code, code


# Reproducer: bdf_newton_krylov opens a region of N * N / 1024 threads between regions of all threads, in its innermost
# solver loop. libgomp ended and started the threads in between on every trip, and the kernel did not end in 20 minutes
@pytest.mark.parametrize("other_map", [False, True])
def test_a_team_reopened_between_other_parallel_maps_takes_all_threads_or_one(other_map):
    """``for step in 0:N while a[0] < 3 { for it in 0:N { map over a }; map over b }``: the loop over ``step`` cannot
    join the team, as its condition reads what the team writes, and opens it on every trip. Without the map over ``b``
    all its teams have one size, and the one sized to the work stays."""
    sdfg = dace.SDFG("reopened_team")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    steps = loop_region(sdfg, "steps", "N", var="step")
    steps.loop_condition = CodeBlock("step < N and a[0] < 3.0")
    inner = loop_region(steps, "inner", "N")
    mapped_state(inner, "body", "a", "1.0", ["0:N"])
    if other_map:
        steps.add_edge(inner, mapped_state(steps, "after", "b", "2.0", ["0:N"]), dace.InterstateEdge())
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    team = team_of(sdfg)
    (line,) = [
        line
        for line in sdfg.generate_code()[0].clean_code.splitlines()
        if re.search(r"#pragma omp parallel(?! for)", line)
    ]
    if other_map:
        assert team.map.omp_team_work == 0
        assert "if(" in line and "> 1024" in line and "num_threads" not in line, line
    else:
        assert team.map.omp_team_work == sympy.Max(0, N) / 1024
        assert "num_threads" in line, line


# Reproducer: QE addusxx_g without array facts shares out its few atoms with a whole G-vector loop inside each, and
# the team took one thread per 1024 ATOMS -- one thread at every real atom count
def test_the_team_counts_the_iterations_of_a_sequential_map_inside_the_shared_one():
    """``for it in 0:N { map i in 0:M { seq map k in 0:K: a[i, k] = 1.0 } }``: each shared iteration runs K inner
    ones, so the team takes one thread per ``PARALLEL_MIN_WORK_PER_THREAD`` of the ``M * K`` iterations, not of M."""
    M, K = dace.symbol("M"), dace.symbol("K")
    sdfg = dace.SDFG("sized_team_inner_map")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("a", [M, K], dace.float64)
    state = loop_region(sdfg, "outer", "N").add_state("body", is_start_block=True)
    entry, exit_ = state.add_map("shared", {"i": "0:M"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    inner_entry, inner_exit = state.add_map("inner", {"k": "0:K"}, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet("one", {}, {"out"}, "out = 1.0")
    write = state.add_access("a")
    state.add_nedge(entry, inner_entry, dace.Memlet())
    state.add_nedge(inner_entry, tasklet, dace.Memlet())
    state.add_memlet_path(tasklet, inner_exit, exit_, write, src_conn="out", memlet=dace.Memlet("a[i, k]"))
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    (team,) = [
        n
        for n, parent in sdfg.all_nodes_recursive()
        if isinstance(n, nd.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Persistent
    ]
    assert team.map.omp_team_work == sympy.Max(0, M * K) / 1024


def column_dot_sdfg(name, begin):
    """``for it in 0:N { map i in 0:M: out[i] = dot(b[begin:K]) }``: a tasklet reading a slice of ``K - begin`` elements."""
    M, K = dace.symbol("M"), dace.symbol("K")
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("out", [M], dace.float64)
    sdfg.add_array("b", [K], dace.float64)
    state = loop_region(sdfg, "outer", "N").add_state("body", is_start_block=True)
    state.add_mapped_tasklet(
        "dot",
        {"i": "0:M"},
        {"v": dace.Memlet(f"b[{begin}:K]")},
        "r = v[0]",
        {"r": dace.Memlet("out[i]")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def team_of(sdfg):
    (team,) = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nd.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Persistent
    ]
    return team


# Reproducer: trmm's worksharing map over N columns holds a dot over a column slice, and the team took one thread per
# 1024 COLUMNS -- one thread at N < 2048, 12 s where the machine finishes in under one
def test_the_team_counts_the_elements_a_body_tasklet_reads_per_iteration():
    """Each iteration reads K elements at once, so the team takes one thread per ``PARALLEL_MIN_WORK_PER_THREAD`` of
    the ``M * K`` element reads, not of the M iterations."""
    M, K = dace.symbol("M"), dace.symbol("K")
    sdfg = column_dot_sdfg("sized_team_slice", "0")
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    assert team_of(sdfg).map.omp_team_work == sympy.Max(0, M * sympy.Max(1, K)) / 1024


def test_a_slice_whose_length_moves_with_the_loop_leaves_the_team_at_its_default_size():
    """``b[it:K]`` shortens with the loop, so no symbol ahead of the region bounds the work per iteration."""
    sdfg = column_dot_sdfg("unsized_team_slice", "it")
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    assert team_of(sdfg).map.omp_team_work == 0


# Reproducer: vexx_k's loop over 33 bands holds FFTs over the whole grid in a nested SDFG. The team took one thread per
# 1024 BANDS, so one thread ran them all
@pytest.mark.parametrize("trips, sized", [("K", False), ("3", True)])
def test_a_loop_inside_the_shared_map_that_the_count_misses_leaves_the_team_at_its_default_size(
    trips: str, sized: bool
):
    """``for it in 0:N { map i in 0:M { for k in 0:trips: b[i, k] = i } }``, the inner loop in a nested SDFG. A loop of three
    trips is no such work: the team stays sized to the M iterations."""
    sdfg = dace.SDFG(f"sized_team_nested_loop_{trips}")
    for symbol in ("N", "M", "K"):
        sdfg.add_symbol(symbol, dace.int64)
    sdfg.add_array("a", ["M", "K"], dace.float64)
    state = loop_region(sdfg, "outer", "N").add_state("body", is_start_block=True)
    entry, exit_ = state.add_map("shared", {"i": "0:M"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    body = dace.SDFG("body")
    for symbol in ("M", "K", "i"):
        body.add_symbol(symbol, dace.int64)
    body.add_array("b", ["M", "K"], dace.float64)
    loop = LoopRegion("inner", f"k < {trips}", "k", "k = 0", "k = k + 1")
    body.add_node(loop, is_start_block=True)
    store = loop.add_state("store", is_start_block=True)
    tasklet = store.add_tasklet("one", {}, {"out"}, "out = i")
    store.add_edge(tasklet, "out", store.add_write("b"), None, dace.Memlet("b[i, k]"))
    nest = state.add_nested_sdfg(body, {}, {"b"}, {"M": "M", "K": "K", "i": "i"})
    state.add_nedge(entry, nest, dace.Memlet())
    state.add_memlet_path(nest, exit_, state.add_write("a"), src_conn="b", memlet=dace.Memlet("a[i, 0:K]"))
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    assert (team_of(sdfg).map.omp_team_work != 0) == sized


def test_a_row_whose_length_moves_with_the_loop_leaves_the_team_at_its_default_size():
    """``for it in 0:N { map i in it:N }``: no symbol ahead of the region bounds the row (a wavefront's rows are
    longest in the middle of the range), and a team sized too small costs more than the barriers of a large one."""
    sdfg = dace.SDFG("unsized_team_triangular")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    mapped_state(loop_region(sdfg, "outer", "N"), "body", "a", "1.0", ["it:N"])
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    (team,) = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nd.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Persistent
    ]
    assert team.map.omp_team_work == 0
    assert "num_threads" not in "\n".join(obj.clean_code for obj in sdfg.generate_code())


def test_second_run_adds_no_second_team():
    """Idempotent: the hoisted loop now sits inside a map scope, which the walk never descends into."""
    sdfg = loop_over_map_sdfg("idempotent")
    HoistParallelRegion().apply_pass(sdfg, {})
    assert HoistParallelRegion().apply_pass(sdfg, {}) is None
    assert teams(sdfg) == 1


def test_nested_sdfg_inside_the_map_keeps_its_parent_pointers(monkeypatch):
    """Outlining moves states into a NEW SDFG, and a nested SDFG that rode along must name the new one.
    Validation reads that pointer -- the wavefront kernels, whose skewed body is a nested SDFG under the
    map, are the ones that found this. ``add_node`` re-homes it, without a whole-tree rebuild."""
    sdfg = dace.SDFG("nested_in_map")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    body = loop_region(sdfg, "outer", "N").add_state("body", is_start_block=True)
    inner = dace.SDFG("inner_nested_sdfg_inside_the_map_keeps_its_parent_pointers")
    inner.add_array("o", [1], dace.float64)
    inner_state = inner.add_state("set", is_start_block=True)
    tasklet = inner_state.add_tasklet("set", {}, {"out"}, "out = 1.0")
    inner_state.add_edge(tasklet, "out", inner_state.add_access("o"), None, dace.Memlet("o[0]"))
    nsdfg = body.add_nested_sdfg(inner, {}, {"o"})
    entry, exit_node = body.add_map("m", {"i": "0:N"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    body.add_nedge(entry, nsdfg, dace.Memlet())
    body.add_memlet_path(nsdfg, exit_node, body.add_access("a"), src_conn="o", memlet=dace.Memlet("a[i]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()

    resets = spy_on_resets(monkeypatch)
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    monkeypatch.undo()
    assert resets == []
    assert_tree_matches_a_reset(sdfg)
    sdfg.validate()


def worksharing_maps(sdfg):
    """Labels of every ``CPU_Multicore`` map in ``sdfg``, nested SDFGs included."""
    return sorted(
        n.map.label
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nd.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Multicore
    )


def test_top_level_sequential_map_in_the_loop_is_shared_out():
    """A ``Sequential`` map beside the parallel one would run P times in the team, so it becomes an ``omp for``
    too: the cost model sequentialized it to save a fork, and inside the team it costs a barrier instead."""
    sdfg = dace.SDFG("sequential_neighbour")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    mapped_state(outer, "par", "a", "1.0", ["0:N"])
    mapped_state(outer, "seq", "b", "2.0", ["0:N"], schedule=dtypes.ScheduleType.Sequential)
    outer.add_edge(outer.nodes()[0], outer.nodes()[1], dace.InterstateEdge())
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    assert worksharing_maps(sdfg) == ["par_map", "seq_map"]
    a, b = np.zeros(5), np.zeros(5)
    sdfg(a=a, b=b, N=5)
    assert np.allclose(a, 1.0) and np.allclose(b, 2.0)


# Reproducer: CPF: race-free forms, TaskletFusion and guard fixes, loop-kind annotations (8fbddbc0a7)
def test_a_map_the_team_shares_out_drops_its_no_thread_pragma_note():
    """cloudsc_sedimentation: a map the cost model left without a thread pragma became an ``omp for`` in the team,
    and its comment still said no pragma."""
    from dace.transformation.passes.cpu_specialization.decide_cpu_parallel_axes import (
        SEQUENTIAL_ON_CPU,
        note_sequential,
    )

    sdfg = dace.SDFG("sequential_note_shared_out")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    mapped_state(outer, "par", "a", "1.0", ["0:N"])
    seq = mapped_state(outer, "seq", "b", "2.0", ["0:N"], schedule=dtypes.ScheduleType.Sequential)
    outer.add_edge(outer.nodes()[0], outer.nodes()[1], dace.InterstateEdge())
    (entry,) = [n for n in seq.nodes() if isinstance(n, nd.MapEntry)]
    note_sequential(seq, entry, "only 3 iterations")
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    (shared,) = [
        n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry) and n.map.label == "seq_map"
    ]
    assert shared.map.schedule == dtypes.ScheduleType.CPU_Multicore
    assert SEQUENTIAL_ON_CPU.split("{")[0] not in (shared.specialization_hint or ""), shared.specialization_hint
    assert shared.specialization_hint.startswith("parallel -- "), shared.specialization_hint


def persistent_scratch_sdfg(name, lifetime=dtypes.AllocationLifetime.Persistent):
    """``for it: { map i: b[i] = 1; seq map j: { scratch[0] = 2 j; b[j] = scratch[0] + 1 } }`` with ``scratch`` of
    ``lifetime``, as ``finalize_transient_storage`` leaves a sequential map body's scratch."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("scratch", [N], dace.float64, transient=True, lifetime=lifetime)
    outer = loop_region(sdfg, "outer", "N")
    # Both maps write ``b``, so loop distribution cannot set the parallel map apart and hoist it alone
    mapped_state(outer, "par", "b", "1.0", ["0:N"])
    seq = outer.add_state("seq")
    entry, exit_ = seq.add_map("seq", {"j": "0:N"}, schedule=dtypes.ScheduleType.Sequential)
    stage = seq.add_tasklet("stage", {}, {"out"}, "out = 2.0 * j")
    use = seq.add_tasklet("use", {"inp"}, {"out"}, "out = inp + 1.0")
    scratch = seq.add_access("scratch")
    seq.add_nedge(entry, stage, dace.Memlet())
    seq.add_edge(stage, "out", scratch, None, dace.Memlet("scratch[0]"))
    seq.add_edge(scratch, None, use, "inp", dace.Memlet("scratch[0]"))
    seq.add_memlet_path(use, exit_, seq.add_access("b"), src_conn="out", memlet=dace.Memlet("b[j]"))
    outer.add_edge(outer.nodes()[0], seq, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


def test_a_sequential_map_staging_through_a_persistent_scratch_gets_a_copy_per_thread():
    """``finalize_transient_storage`` makes a sequential map body's scratch ``Persistent``: one instance in the state
    struct. Shared out as an ``omp for``, every thread wrote that one buffer (QE vexx: ``vc_d`` per ``jblock``, wrong
    from 16 threads on); refusing the map left vexx's ``jblock`` loop on one thread. The map is parallel by
    definition, so its scratch returns to a ``Scope`` lifetime, one copy per thread."""
    sdfg = persistent_scratch_sdfg("sequential_persistent_scratch")
    assert HoistParallelRegion().apply_pass(sdfg, {}) is not None
    assert teams(sdfg) == 1
    lifetimes = {
        sd.arrays[name].lifetime for sd in sdfg.all_sdfgs_recursive() for name in sd.arrays if "scratch" in name
    }
    assert lifetimes == {dtypes.AllocationLifetime.Scope}, lifetimes
    (seq,) = [n for n, owner in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry) and n.map.params == ["j"]]
    assert seq.map.schedule == WORKSHARED
    n = 4096
    b = np.zeros(n)
    sdfg(b=b, N=n)
    np.testing.assert_array_equal(b, 2.0 * np.arange(n) + 1.0)


def band_loop_scratch_sdfg(name):
    """``for it: { map i: b[i] = 1; seq map j: body(j) }`` where ``body`` loops ``k`` over an ``inner`` nested SDFG
    staging through a ``Persistent`` ``scratch[N]`` of its own: QE vexx's ``jblock`` map over its band loop."""
    inner = dace.SDFG(f"{name}_inner")
    inner.add_symbol("j", dace.int64)
    inner.add_symbol("N", dace.int64)
    inner.add_array("o", [N], dace.float64)
    inner.add_array("scratch", [N], dace.float64, transient=True, lifetime=dtypes.AllocationLifetime.Persistent)
    st = inner.add_state("stage", is_start_block=True)
    stage = st.add_tasklet("stage", {}, {"out"}, "out = 2.0 * j")
    use = st.add_tasklet("use", {"inp"}, {"out"}, "out = inp + 1.0")
    scratch = st.add_access("scratch")
    st.add_edge(stage, "out", scratch, None, dace.Memlet("scratch[0]"))
    st.add_edge(scratch, None, use, "inp", dace.Memlet("scratch[0]"))
    st.add_edge(use, "out", st.add_write("o"), None, dace.Memlet("o[j]"))

    body = dace.SDFG(f"{name}_body")
    body.add_symbol("j", dace.int64)
    body.add_symbol("N", dace.int64)
    body.add_array("o", [N], dace.float64)
    trips = loop_region(body, "trips", "2", var="k")
    call = trips.add_state("call", is_start_block=True)
    node = call.add_nested_sdfg(inner, {}, {"o": None}, symbol_mapping={"j": "j", "N": "N"})
    call.add_edge(node, "o", call.add_write("o"), None, dace.Memlet("o[j]"))

    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("b", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    mapped_state(outer, "par", "b", "1.0", ["0:N"])
    seq = outer.add_state("seq")
    entry, exit_ = seq.add_map("seq", {"j": "0:N"}, schedule=dtypes.ScheduleType.Sequential)
    node = seq.add_nested_sdfg(body, {}, {"o": None}, symbol_mapping={"j": "j", "N": "N"})
    seq.add_nedge(entry, node, dace.Memlet())
    seq.add_memlet_path(node, exit_, seq.add_access("b"), src_conn="o", memlet=dace.Memlet("b[0:N]"))
    outer.add_edge(outer.nodes()[0], seq, dace.InterstateEdge())
    sdfg.validate()
    return sdfg, body, inner


def test_a_private_scratch_inside_a_loop_of_the_map_body_is_allocated_once_per_iteration():
    """vexx's ``vc_d`` sits in a nested SDFG the band loop of the ``jblock`` body calls. Returned to a ``Scope``
    lifetime there, it was allocated on every band trip: 128 allocations per call, 2.2x the runtime on one thread.
    It moves up to the body the map calls, one copy per map iteration and thread."""
    sdfg, body, inner = band_loop_scratch_sdfg("nested_private_scratch")
    assert HoistParallelRegion().apply_pass(sdfg, {}) is not None
    assert teams(sdfg) == 1
    assert not inner.arrays["scratch"].transient
    (lifted,) = [desc for name, desc in body.arrays.items() if "scratch" in name]
    assert lifted.transient and lifted.lifetime == dtypes.AllocationLifetime.SDFG
    (seq,) = [n for n, owner in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry) and n.map.params == ["j"]]
    assert seq.map.schedule == WORKSHARED
    n = 4096
    b = np.zeros(n)
    sdfg(b=b, N=n)
    np.testing.assert_array_equal(b, 2.0 * np.arange(n) + 1.0)


def test_a_sequential_map_reducing_into_its_output_is_not_shared_out():
    """QE vexx's ``jblock`` map adds into ``deexx`` and ``result_d`` (complex). Shared out, each ``+`` update became a
    per-element critical section: 208 ms against 93 ms on one thread, 580 ms on 16 to 128. The map stays sequential:
    the parallel map may take a team, the reducing one never becomes an ``omp for``."""
    sdfg = dace.SDFG("sequential_reducing_map")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("s", [1], dace.complex128)
    outer = loop_region(sdfg, "outer", "N")
    mapped_state(outer, "par", "b", "1.0", ["0:N"])
    seq = outer.add_state("seq")
    seq.add_mapped_tasklet(
        "acc",
        {"j": "0:N"},
        {},
        "out = dace.complex128(j, 1.0)",
        {"out": dace.Memlet("s[0]", wcr="lambda a, b: a + b")},
        schedule=dtypes.ScheduleType.Sequential,
        external_edges=True,
    )
    outer.add_edge(outer.nodes()[0], seq, dace.InterstateEdge())
    sdfg.validate()
    HoistParallelRegion().apply_pass(sdfg, {})
    (acc,) = [n for n, owner in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry) and n.map.params == ["j"]]
    assert acc.map.schedule == dtypes.ScheduleType.Sequential
    n = 64
    b, s = np.zeros(n), np.zeros(1, np.complex128)
    sdfg(b=b, s=s, N=n)
    np.testing.assert_array_equal(b, np.ones(n))
    assert s[0] == n * complex(n * (n - 1) / 2, n)


def test_a_sequential_map_staging_through_a_global_scratch_is_refused():
    """A ``Global`` buffer is one instance by request, not by storage choice: the map stays sequential."""
    sdfg = persistent_scratch_sdfg("sequential_global_scratch", dtypes.AllocationLifetime.Global)
    assert_declined(sdfg, "a shared-out map would race on its Global scratch")


def test_sequential_map_around_a_parallel_map_is_refused():
    """A ``Sequential`` map with a parallel map inside is a loop nest of its own, not a statement to share
    out: the team would run its inner region P times over."""
    sdfg = dace.SDFG("sequential_around_parallel")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N, N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    # The map writes ``b`` too, so loop distribution cannot set the nest apart and hoist the map alone
    mapped_state(outer, "par", "b", "1.0", ["0:N", "0:N"])
    nest = outer.add_state("nest")
    seq_entry, seq_exit = nest.add_map("seq", {"j": "0:N"}, schedule=dtypes.ScheduleType.Sequential)
    par_entry, par_exit = nest.add_map("inner", {"k": "0:N"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    tasklet = nest.add_tasklet("set", {}, {"out"}, "out = 2.0")
    nest.add_nedge(seq_entry, par_entry, dace.Memlet())
    nest.add_nedge(par_entry, tasklet, dace.Memlet())
    nest.add_memlet_path(
        tasklet, par_exit, seq_exit, nest.add_access("b"), src_conn="out", memlet=dace.Memlet("b[j, k]")
    )
    outer.add_edge(outer.nodes()[0], nest, dace.InterstateEdge())
    sdfg.validate()
    assert_declined(sdfg, "a Sequential map with a parallel map inside breaks replication-freedom (H)")


def reduce_then_map_sdfg(name, extent):
    """``for it in 0:N { s = sum(x[0:extent]); map i in 0:N: a[i] = a[i] + s }``: the shape fusing ``newdxx_g``'s
    ``eigqts`` loop into its atom loop gives (an ``np.sum`` of a 3-vector before the parallel maps)."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("x", [extent], dace.float64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_transient("s", [1], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    head = outer.add_state("head", is_start_block=True)
    reduce = head.add_reduce("lambda p, q: p + q", axes=None, identity=0)
    head.add_edge(head.add_read("x"), None, reduce, "_in", dace.Memlet(f"x[0:{extent}]"))
    head.add_edge(reduce, "_out", head.add_write("s"), None, dace.Memlet("s[0]"))
    body = outer.add_state("body")
    body.add_mapped_tasklet(
        "add",
        {"i": "0:N"},
        {"in_a": dace.Memlet("a[i]"), "in_s": dace.Memlet("s[0]")},
        "out = in_a + in_s",
        {"out": dace.Memlet("a[i]")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    outer.add_edge(head, body, dace.InterstateEdge())
    sdfg.validate()
    return sdfg


def test_small_reduction_in_the_loop_runs_once_in_the_team():
    """A ``Reduce`` over three elements no longer refuses the team: it runs in a one-iteration ``omp for``, and the
    map after it reads the sum the barrier publishes (spcl/NestForge#78, ``newdxx_g`` after the ``eigqts``
    fusion)."""
    sdfg = reduce_then_map_sdfg("small_reduce", 3)
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    assert teams(sdfg) == 1
    reduces = [(n, st) for n, st in sdfg.all_nodes_recursive() if isinstance(n, dace.libraries.standard.Reduce)]
    assert len(reduces) == 1
    node, state = reduces[0]
    scope = state.entry_node(node)
    assert scope is not None and scope.map.schedule == dtypes.ScheduleType.CPU_Multicore
    assert node.schedule == dtypes.ScheduleType.Sequential
    # Intentional notice: same outlined-nest state as below; the oracle proves the value defined.
    with pytest.warns(UserWarning, match=r'Use of uninitialized transient "s" in state "nested_sdfg_parent"'):
        sdfg.validate()
    x, a = np.array([1.0, 2.0, 4.0]), np.zeros(37)
    # Intentional notice: the outlined nest trips the conservative check; the oracle proves defined.
    with pytest.warns(UserWarning, match=r'Use of uninitialized transient "s" in state "nested_sdfg_parent"'):
        sdfg(x=x, a=a, N=37)
    assert np.allclose(a, 37 * 7.0)


def test_large_reduction_in_the_loop_is_refused():
    """A ``Reduce`` over ``N`` elements is work, not a statement: one thread running it in the team would serialize
    it, so the loop keeps its per-trip regions."""
    assert_declined(reduce_then_map_sdfg("large_reduce", "N"), "a Reduce over N elements is not small")


def test_a_read_inside_a_map_narrows_a_whole_fill_over_the_map_range():
    """A node inside a map (an in-place fusion leaves them) reads ``t[i]``: the hull is the map's range, not ``i``."""
    from dace.libraries.standard.nodes.fill import FillLibraryNode

    sdfg = dace.SDFG("fill_read_in_scope")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_transient("t", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    fill_state = sdfg.add_state("fill")
    fill = FillLibraryNode("fill_t", value=3.0)
    fill_state.add_node(fill)
    written = fill_state.add_edge(
        fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, fill_state.add_access("t"), None, dace.Memlet("t[0:N]")
    )
    state = sdfg.add_state_after(fill_state, "read")
    entry, exit_node = state.add_map("read", {"i": "K:N - 1"})
    inner = state.add_access("t")
    state.add_nedge(entry, inner, dace.Memlet())
    copy_value = state.add_tasklet("copy_value", {"x"}, {"y"}, "y = x")
    state.add_edge(inner, None, copy_value, "x", dace.Memlet("t[i]"))
    state.add_memlet_path(copy_value, exit_node, state.add_access("b"), src_conn="y", memlet=dace.Memlet("b[i]"))
    sdfg.validate()
    narrow_whole_fills(sdfg)
    assert str(written.data.subset) == "K:N - 1"


def test_top_level_fill_in_the_loop_is_expanded_and_shared_out():
    """A fill expands to one map over the elements it writes, so it is shared out like any other map."""
    from dace.libraries.standard.nodes.fill import FillLibraryNode

    sdfg = dace.SDFG("library_neighbour")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    mapped_state(outer, "par", "a", "1.0", ["0:N"])
    fill_state = outer.add_state("fill")
    node = FillLibraryNode("fill_b", value=3.0)
    fill_state.add_node(node)
    fill_state.add_edge(
        node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, fill_state.add_access("b"), None, dace.Memlet("b[0:N]")
    )
    outer.add_edge(outer.nodes()[0], fill_state, dace.InterstateEdge())
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    assert not any(isinstance(n, nd.LibraryNode) for n, _ in sdfg.all_nodes_recursive())
    assert len(worksharing_maps(sdfg)) == 2
    a, b = np.zeros(5), np.zeros(5)
    sdfg(a=a, b=b, N=5)
    assert np.allclose(a, 1.0) and np.allclose(b, 3.0)


# Reproducer: HoistParallelRegion shares out only the outermost map of an elementwise expansion: the inn... (04f74f2ad4)
def test_a_fill_expanding_to_a_map_nest_shares_out_only_its_outer_map():
    """fv3_dycore: a fill over ``[N, N, K]`` with ``K`` small expands to an ``(i0, i1)`` map around a ``K`` map. Both
    became ``omp for``, and GCC refused the work-sharing loop nested in another."""
    from dace.libraries.standard.nodes.fill import FillLibraryNode

    sdfg = dace.SDFG("nested_fill_neighbour")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.set_symbol_scale("K", dace.symbolic.Scale.SMALL)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N, N, "K"], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    mapped_state(outer, "par", "a", "1.0", ["0:N"])
    fill_state = outer.add_state("fill")
    node = FillLibraryNode("fill_b", value=3.0)
    # As schedule inference leaves a top-level fill: its expansion moves the small axis into an inner map
    node.schedule = dtypes.ScheduleType.CPU_Multicore
    fill_state.add_node(node)
    fill_state.add_edge(
        node, FillLibraryNode.OUTPUT_CONNECTOR_NAME, fill_state.add_access("b"), None, dace.Memlet("b[0:N, 0:N, 0:K]")
    )
    outer.add_edge(outer.nodes()[0], fill_state, dace.InterstateEdge())
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    for entry, state in sdfg.all_nodes_recursive():
        if isinstance(entry, nd.MapEntry) and state.entry_node(entry) is not None:
            assert entry.map.schedule != dtypes.ScheduleType.CPU_Multicore, entry.map.label
    a, b = np.zeros(5), np.zeros((5, 5, 3))
    sdfg(a=a, b=b, N=5, K=3)
    assert np.allclose(a, 1.0) and np.allclose(b, 3.0)


def test_a_loop_over_small_maps_only_gets_no_team():
    """A worksharing map over an 8-element literal splits nothing worth a barrier: rayleigh_ritz_rotation's Jacobi
    sweeps put one ``omp for`` around every scalar statement for such maps."""
    sdfg = dace.SDFG("small_maps_only")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [8], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    mapped_state(outer, "par", "a", "1.0", ["0:8"])
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) is None
    assert teams(sdfg) == 0


def test_top_level_nested_sdfg_in_the_loop_is_refused():
    """A nested SDFG beside the maps is a statement nothing can share out. Refuse."""
    sdfg = dace.SDFG("nested_neighbour")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    mapped_state(outer, "par", "a", "1.0", ["0:N"])
    inner = dace.SDFG("nested_neighbour_body")
    inner.add_symbol("N", dace.int64)
    inner.add_array("o", [N], dace.float64)
    inner_state = inner.add_state("set", is_start_block=True)
    tasklet = inner_state.add_tasklet("set", {}, {"out"}, "out = 1.0")
    inner_state.add_edge(tasklet, "out", inner_state.add_access("o"), None, dace.Memlet("o[0]"))
    nest_state = outer.add_state("nest")
    nsdfg = nest_state.add_nested_sdfg(inner, {}, {"o"})
    # Into ``a``, which the map writes, so loop distribution cannot set the nested SDFG apart
    nest_state.add_edge(nsdfg, "o", nest_state.add_access("a"), None, dace.Memlet("a[0:N]"))
    outer.add_edge(outer.nodes()[0], nest_state, dace.InterstateEdge())
    sdfg.validate()
    assert_declined(sdfg, "a top-level nested SDFG breaks replication-freedom (H)")


def fill_read_by_control_flow_sdfg(name):
    """``t[:] = 3; b[1:N] = t[1:N]; c = t[0]; out[0] = c``: the interstate edge reads the one cell no map reads."""
    from dace.libraries.standard.nodes.fill import FillLibraryNode

    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_transient("t", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_array("out", [1], dace.float64)
    sdfg.add_symbol("c", dace.float64)
    fill_state = sdfg.add_state("fill", is_start_block=True)
    fill = FillLibraryNode("fill_t", value=3.0)
    fill_state.add_node(fill)
    fill_state.add_edge(
        fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, fill_state.add_access("t"), None, dace.Memlet("t[0:N]")
    )
    read = sdfg.add_state_after(fill_state, "read")
    read.add_mapped_tasklet(
        "copy_t", {"i": "1:N"}, {"x": dace.Memlet("t[i]")}, "y = x", {"y": dace.Memlet("b[i]")}, external_edges=True
    )
    store = sdfg.add_state("store")
    sdfg.add_edge(read, store, dace.InterstateEdge(assignments={"c": "t[0]"}))
    tasklet = store.add_tasklet("store_c", {}, {"o": None}, "o = c")
    store.add_edge(tasklet, "o", store.add_write("out"), None, dace.Memlet("out[0]"))
    sdfg.validate()
    return sdfg, fill_state.out_edges(fill)[0]


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_fill_read_by_an_interstate_edge_keeps_the_cell_it_reads():
    """The hull of the dataflow reads is ``t[1:N]``, but ``c = t[0]`` reads ``t[0]``: the fill must still write it."""
    sdfg, written = fill_read_by_control_flow_sdfg("fill_read_by_interstate_edge")
    whole = str(written.data.subset)
    HoistParallelRegion().apply_pass(sdfg, {})
    assert str(written.data.subset) == whole
    b, out = np.zeros(16), np.zeros(1)
    sdfg(b=b, out=out, N=16)
    assert out[0] == 3.0
    assert np.array_equal(b[1:], np.full(15, 3.0))


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_narrowed_fill_alone_reports_the_pass_applied():
    """No loop is hoisted, but the fill is narrowed: ``None`` would tell the caller the SDFG is unchanged."""
    from dace.libraries.standard.nodes.fill import FillLibraryNode

    sdfg = dace.SDFG("fill_narrowed_no_loop")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_transient("t", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    fill_state = sdfg.add_state("fill", is_start_block=True)
    fill = FillLibraryNode("fill_t", value=3.0)
    fill_state.add_node(fill)
    written = fill_state.add_edge(
        fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, fill_state.add_access("t"), None, dace.Memlet("t[0:N]")
    )
    read = sdfg.add_state_after(fill_state, "read")
    read.add_mapped_tasklet(
        "copy_t", {"i": "1:N"}, {"x": dace.Memlet("t[i]")}, "y = x", {"y": dace.Memlet("b[i]")}, external_edges=True
    )
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 0
    assert str(written.data.subset) == "1:N"


def converge_loop_sdfg(name):
    """``while err > 0.5: err = 0; for i in map: x[i] *= 0.5; err = max(err, x[i])``. Every thread of a team would
    test ``err`` while thread 0 resets it for the next trip, with no barrier between."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("err", [1], dace.float64)
    loop = LoopRegion("converge", condition_expr="err[0] > 0.5")
    sdfg.add_node(loop, is_start_block=True)
    reset = loop.add_state("reset", is_start_block=True)
    tasklet = reset.add_tasklet("reset", {}, {"o": None}, "o = 0.0")
    reset.add_edge(tasklet, "o", reset.add_write("err"), None, dace.Memlet("err[0]"))
    halve = loop.add_state_after(reset, "halve")
    halve.add_mapped_tasklet(
        "halve",
        {"i": "0:N"},
        {"v": dace.Memlet("x[i]")},
        "y = 0.5 * v\nm = y",
        {"y": dace.Memlet("x[i]"), "m": dace.Memlet("err[0]", wcr="lambda a, b: max(a, b)")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


# Reproducer: CPF: render and canonicalization fixes for v1.0.1 (6db8721f3d)
def test_a_loop_whose_condition_reads_what_it_writes_gets_no_team():
    sdfg = converge_loop_sdfg("converge_condition_race")
    assert_declined(sdfg, "the loop condition reads err, which the body writes with no barrier ahead")
    x = np.random.default_rng(5).random(64) * 8.0
    want = x * 0.5
    while want.max() > 0.5:
        want *= 0.5
    err = np.array([1e9])
    sdfg(x=x, err=err, N=64)
    assert np.array_equal(x, want)
    assert err[0] == want.max()


def test_a_private_scalar_statement_runs_on_every_thread_without_a_barrier():
    """``s = 2 * c`` reads nothing the loop writes and writes a loop-local scalar: every thread computes its own
    ``s``, so it needs no one-iteration ``omp for`` (a barrier per trip), and the map reading ``s`` stays exact."""
    sdfg = dace.SDFG("private_scalar_statement")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_scalar("c", dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    outer = loop_region(sdfg, "outer", "N")
    head = outer.add_state("head", is_start_block=True)
    t = head.add_tasklet("scale", {"__c"}, {"__s"}, "__s = 2.0 * __c")
    head.add_edge(head.add_read("c"), None, t, "__c", dace.Memlet("c[0]"))
    head.add_edge(t, "__s", head.add_write("s"), None, dace.Memlet("s[0]"))
    body = outer.add_state("body")
    body.add_mapped_tasklet(
        "acc",
        {"i": "0:N"},
        {"__s": dace.Memlet("s[0]"), "__a": dace.Memlet("a[i]")},
        "__o = __a + __s",
        {"__o": dace.Memlet("a[i]")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    outer.add_edge(head, body, dace.InterstateEdge())
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    singles = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry) and "_single" in n.map.label]
    assert not singles, f"the scalar statement was wrapped in a one-iteration worksharing map: {singles}"
    a = np.zeros(64)
    sdfg(a=a, c=1.5, N=64)
    assert np.allclose(a, 64 * 3.0)


def carried_element_sdfg(name: str, read: str, write: str, relayed: bool = False) -> dace.SDFG:
    """``for it in 0:N-1 { s = a[read]; map i: b[i] = b[i] + s; a[write] = b[N-1] }`` -- tsvc ``s257``'s shape: one
    element carried from trip to trip, read by every iteration of the map, with ``relayed`` through a node of ``s`` in
    the map."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64, transient=True)
    outer = loop_region(sdfg, "outer", "N - 1")
    head = outer.add_state("head", is_start_block=True)
    load = head.add_tasklet("load", {"x"}, {"y"}, "y = x")
    head.add_edge(head.add_read("a"), None, load, "x", dace.Memlet(f"a[{read}]"))
    head.add_edge(load, "y", head.add_write("s"), None, dace.Memlet("s[0]"))
    body = sweep_state(outer, "body", "b[i]", "out = in0 + in1", {"i": "0:N"}, ["b[i]", "s[0]"])
    if relayed:
        (load_edge,) = [e for e in body.edges() if e.data.data == "s" and isinstance(e.src, nd.MapEntry)]
        inner = body.add_access("s")
        body.add_edge(load_edge.src, load_edge.src_conn, inner, None, dace.Memlet("s[0]"))
        body.add_edge(inner, None, load_edge.dst, load_edge.dst_conn, dace.Memlet("s[0]"))
        body.remove_edge(load_edge)
    tail = outer.add_state("tail")
    store = tail.add_tasklet("store", {"x"}, {"y"}, "y = x")
    tail.add_edge(tail.add_read("b"), None, store, "x", dace.Memlet("b[N - 1]"))
    tail.add_edge(store, "y", tail.add_write("a"), None, dace.Memlet(f"a[{write}]"))
    chain(outer, head, body, tail)
    sdfg.validate()
    return sdfg


# Reproducer: tsvc_2_s257, one more barrier per trip than 1.1.10 for a read every thread can make itself (1.2x slower)
@pytest.mark.parametrize(
    "read, write, relayed, own_read",
    [
        ("it", "it + 1", False, True),
        ("it", "it + 1", True, True),
        ("it", "it", False, False),
        ("it + 1", "it", False, False),
        ("0", "it + 1", False, False),
    ],
    ids=[
        "written by the trip before",
        "written by the trip before, read through a node in the map",
        "written later in the trip",
        "written by a later trip",
        "no fixed distance",
    ],
)
def test_every_thread_reads_an_element_no_write_can_reach_any_more(
    read: str, write: str, relayed: bool, own_read: bool
):
    sdfg = carried_element_sdfg(f"carried_element_{len(read)}_{len(write)}_{relayed}", read, write, relayed)

    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1

    maps = [node.map.label for node, parent in sdfg.all_nodes_recursive() if isinstance(node, nd.MapEntry)]
    singles = {label for label in maps if "_single" in label}
    assert singles == ({"store_single"} if own_read else {"load_single", "store_single"})
    a, b = np.random.default_rng(5).random((2, 65))
    ref_a, ref_b = a.copy(), b.copy()
    for it in range(64):
        ref_b += ref_a[eval(read)]
        ref_a[eval(write)] = ref_b[-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matches_at_every_team_size(sdfg, {"a": ref_a, "b": ref_b}, a=a, b=b, N=65)


def test_a_one_element_reduction_in_the_team_reduces_into_the_shared_section():
    """``acc[0] += x[i]`` in the team is an ``omp for`` reducing into the caller's ``acc[0:1]``: a local scalar held
    for it would be declared inside the region, private to each thread, and GCC rejects reducing into it (pagerank's
    ``sum(rank)`` after ``expand-library``)."""
    sdfg = dace.SDFG("team_one_element_reduction")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("x", [N], dace.float64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("acc", [1], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    seed = outer.add_state("seed", is_start_block=True)
    t = seed.add_tasklet("zero", {}, {"__o": None}, "__o = 0.0")
    seed.add_edge(t, "__o", seed.add_write("acc"), None, dace.Memlet("acc[0]"))
    total = outer.add_state("total")
    total.add_mapped_tasklet(
        "sum",
        {"i": "0:N"},
        {"__x": dace.Memlet("x[i]")},
        "__o = __x",
        {"__o": dace.Memlet("acc[0]", wcr="lambda p, q: p + q")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    body = outer.add_state("body")
    body.add_mapped_tasklet(
        "add",
        {"i": "0:N"},
        {"__a": dace.Memlet("a[i]"), "__s": dace.Memlet("acc[0]")},
        "__o = __a + __s",
        {"__o": dace.Memlet("a[i]")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    outer.add_edge(seed, total, dace.InterstateEdge())
    outer.add_edge(total, body, dace.InterstateEdge())
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    assert teams(sdfg) == 1
    code = sdfg.generate_code()[0].clean_code
    assert re.search(r"#pragma omp for\b.*reduction\(\+:acc\[0:1\]\)", code), code
    assert "__red_" not in code, "a held local scalar inside the team is thread-private"
    x, a = np.arange(1.0, 65.0), np.zeros(64)
    sdfg(x=x, a=a, acc=np.zeros(1), N=64)
    assert np.allclose(a, 64 * x.sum())


def test_scalar_recurrence_in_an_inner_loop_is_not_worth_a_team():
    """``seidel_2d``'s shape: a worksharing map per outer trip, and an inner loop of scalar statements. In a
    team each statement becomes a one-iteration ``omp for`` -- a barrier per element of the inner loop
    against one fork saved per outer trip -- so the loop is left alone, copies and all."""
    sdfg = dace.SDFG("inner_scalar_recurrence")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    par = mapped_state(outer, "par", "a", "1.0", ["0:N"])
    par.add_nedge(par.add_access("a"), par.add_access("b"), dace.Memlet("a[0:N] -> [0:N]"))
    inner = loop_region(outer, "inner", "N", var="jt")
    body = inner.add_state("body", is_start_block=True)
    tasklet = body.add_tasklet("step", {"x"}, {"y"}, "y = x + 1.0")
    body.add_edge(body.add_read("b"), None, tasklet, "x", dace.Memlet("b[jt]"))
    body.add_edge(tasklet, "y", body.add_write("b"), None, dace.Memlet("b[jt]"))
    outer.add_edge(par, inner, dace.InterstateEdge())
    sdfg.validate()
    assert_declined(sdfg, "a repair inside an inner loop with no worksharing map costs a barrier per trip")


def test_loop_local_transient_crossing_two_map_scopes_stays_outside_the_nest():
    """A scope-lifetime transient would move INTO the outlined nest, one copy per thread -- condition (T).

    The first map fills ``t`` and the second reads it, so a private copy would hand the second ``omp for``
    whatever its own thread happened to write. ``t`` stays in the enclosing SDFG instead, allocated
    before the region opens and shared by the team.
    """
    sdfg = dace.SDFG("privatized_transient")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    producer = mapped_state(outer, "produce", "t", "1.0", ["0:N"])
    consumer = mapped_state(outer, "consume", "a", "in_t + 1.0", ["0:N"], inputs=["t"])
    outer.add_edge(producer, consumer, dace.InterstateEdge())
    sdfg.arrays["t"].lifetime = dtypes.AllocationLifetime.Scope
    sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    assert "t" in sdfg.arrays, "the hand-off transient must stay in the enclosing SDFG"
    (nest,) = [n for n in sdfg.all_nodes_recursive() if isinstance(n[0], nd.NestedSDFG)]
    assert "t" not in nest[0].sdfg.arrays or not nest[0].sdfg.arrays["t"].transient
    a = np.zeros(6)
    # Intentional notice: the outlined nest trips the conservative check; the oracle proves defined.
    with pytest.warns(UserWarning, match=r'Use of uninitialized transient "t" in state "nested_sdfg_parent"'):
        sdfg(a=a, N=6)
    assert np.allclose(a, 2.0)


def bulk_copy_in_loop_sdfg(name, copy):
    """``for it { map i: b[i] = 1.0; a = b }`` with the copy given as a memlet string."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    body = mapped_state(outer, "par", "b", "1.0", ["0:N"])
    body.add_nedge(body.add_access("b"), body.add_access("a"), dace.Memlet(copy))
    sdfg.validate()
    return sdfg


def test_bulk_copy_between_access_nodes_in_the_loop_is_shared_out_as_a_worksharing_map():
    """``jacobi_2d``'s ``A[1:N-1, 1:N-1] = B[1:N-1, 1:N-1]``: two access nodes and a memlet.

    Replicated across the team it would be a data race with no barrier before the next trip reads it, so
    the copy becomes an ``omp for`` over the copied elements, with the barrier of any other map.
    """
    sdfg = bulk_copy_in_loop_sdfg("bulk_copy_neighbour", "b[0:N] -> [0:N]")
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    sdfg.validate()
    assert not any(
        isinstance(e.src, nd.AccessNode) and isinstance(e.dst, nd.AccessNode) and not e.data.is_empty()
        for e, _ in sdfg.all_edges_recursive()
    ), "the copy must leave as a worksharing map, not as a copy every thread replicates"
    a, b = np.zeros(7), np.zeros(7)
    sdfg(a=a, b=b, N=7)
    assert np.allclose(a, 1.0) and np.allclose(b, 1.0)


def test_element_copy_naming_only_its_source_runs_as_an_assignment():
    """``s = t`` between two scalars, its memlet ``t[0]`` leaving the target implicit (its whole container): one
    element, so an assignment statement the team runs once, like a copy naming both elements."""
    sdfg = dace.SDFG("element_copy_implicit_target")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_scalar("s", dace.float64)
    sdfg.add_scalar("t", dace.float64, transient=True)
    body = mapped_state(loop_region(sdfg, "outer", "N"), "par", "a", "1.0", ["0:N"])
    body.add_nedge(body.add_access("t"), body.add_access("s"), dace.Memlet("t[0]"))
    # Intentional notice: the edge under test names an unwritten source; nothing executes it.
    with pytest.warns(UserWarning, match=r'Use of uninitialized transient "t" in state "par"'):
        sdfg.validate()
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    # Intentional notice: the assignment still reads the unwritten source; nothing executes it.
    with pytest.warns(UserWarning, match=r'Use of uninitialized transient "t" in state "par"'):
        sdfg.validate()
    assert not any(
        isinstance(e.src, nd.AccessNode) and isinstance(e.dst, nd.AccessNode) and not e.data.is_empty()
        for e, _ in sdfg.all_edges_recursive()
    ), "the copy must leave as an assignment tasklet, not as a copy every thread replicates"


def test_relinearizing_bulk_copy_in_the_loop_is_refused():
    """A copy that reshapes has no element-for-element map, so nothing shares it out."""
    sdfg = dace.SDFG("bulk_copy_reshape")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, 2], dace.float64)
    sdfg.add_array("b", [2 * N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    body = mapped_state(outer, "par", "b", "1.0", ["0:2*N"])
    body.add_nedge(body.add_access("b"), body.add_access("a"), dace.Memlet("b[0:2*N] -> [0:N, 0:2]"))
    sdfg.validate()
    assert_declined(sdfg, "a copy without an element-for-element map breaks (H)")


def test_loop_without_a_parallel_map_is_refused():
    """Nothing to distribute, so a team would only replicate work."""
    sdfg = dace.SDFG("all_sequential")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    mapped_state(loop_region(sdfg, "outer", "N"), "body", "a", "1.0", ["0:N"], schedule=dtypes.ScheduleType.Sequential)
    sdfg.validate()
    assert_declined(sdfg, "a loop with no CPU_Multicore map has nothing to hoist")


def test_break_in_the_loop_is_refused():
    """A team must encounter the same worksharing constructs on every thread; a break is not worth
    proving that about, so the pass declines the shape outright."""
    from dace.sdfg.state import BreakBlock

    sdfg = dace.SDFG("with_break")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    body = mapped_state(outer, "body", "a", "1.0", ["0:N"])
    stop = BreakBlock("stop")
    outer.add_node(stop)
    outer.add_edge(body, stop, dace.InterstateEdge(condition="it > 3"))
    sdfg.validate()
    assert_declined(sdfg, "a BreakBlock inside the loop is refused")


def tiled(sdfg):
    """Run the strip-mine pass the way ``finalize_for_target`` does, with the thread-count symbol declared."""
    SupplyNumThreads().apply_pass(sdfg, {})
    return StripMineInterchange().apply_pass(sdfg, {})


def sweep_state(container, label, target, code, ranges, inputs):
    """A state with one ``CPU_Multicore`` mapped tasklet; ``target``/``inputs`` are memlet strings."""
    state = container.add_state(label, is_start_block=len(container.nodes()) == 0)
    state.add_mapped_tasklet(
        label,
        ranges,
        {f"in{k}": dace.Memlet(m) for k, m in enumerate(inputs)},
        code,
        {"out": dace.Memlet(target)},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    return state


def chain(container, *states):
    """Connect ``states`` in order inside ``container``."""
    for first, second in zip(states, states[1:]):
        container.add_edge(first, second, dace.InterstateEdge())


#: Team sizes every tiled kernel is checked at. A tile is at most one thread's share of the axis, so an odd
#: extent puts tile edges mid-dependence at each of them; 24 tiles over the 37 columns below are one or two
#: wide.
THREAD_COUNTS = (1, 4, 24)


def matches_at_every_team_size(sdfg, reference, **arguments):
    """Run the compiled ``sdfg`` once per entry of :data:`THREAD_COUNTS` on fresh copies of the array
    ``arguments`` and compare every array to ``reference`` (name -> expected array)."""
    compiled = sdfg.compile()
    gomp = ctypes.CDLL(ctypes.util.find_library("gomp"))
    for threads in THREAD_COUNTS:
        gomp.omp_set_num_threads(threads)
        fresh = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in arguments.items()}
        compiled(**fresh)
        for name, expected in reference.items():
            assert np.allclose(fresh[name], expected), f"{sdfg.name}: {name} differs at {threads} threads"


def sweep_reference(a, step):
    """``a[it + 1, cols] = step(a[it, cols])`` for every ``it``, on a copy."""
    ref = a.copy()
    for it in range(a.shape[0] - 1):
        ref[it + 1] = step(ref[it], ref[it + 1])
    return ref


def test_strip_mine_reads_two_maps_by_their_offsets():
    """``t[i]`` over ``0:N-1`` and ``t[j - 1]`` over ``1:N`` are one position of one tile: the tile cuts each
    map's offsets from its begin, so the test compares offsets, not the parameters as spelled."""
    sdfg = dace.SDFG("tile_offsets")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_transient("t", [N - 1], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    first = sweep_state(outer, "first", "t[i]", "out = 2.0 * in0", {"i": "0:N-1"}, ["a[it, i + 1]"])
    second = sweep_state(outer, "second", "a[it + 1, j]", "out = in0 + 1.0", {"j": "1:N"}, ["t[j - 1]"])
    chain(outer, first, second)
    sdfg.validate()
    assert tiled(sdfg) == 1
    a = np.random.default_rng(7).random((37, 37))
    ref = sweep_reference(a, lambda prev, cur: np.concatenate([cur[:1], 2.0 * prev[1:] + 1.0]))
    # Intentional notice: the tiled nest trips the conservative check; the oracle proves defined.
    with pytest.warns(UserWarning, match=r'Use of uninitialized transient "t" in state "nested_sdfg_parent"'):
        matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def scratch_in_the_body_sdfg(name):
    """``a[it + 1, i] = 2 * a[it, i] + 1`` through two map-local scratch arrays of extent ``N``: ``t`` at the
    column, ``s`` at a fixed position. Neither crosses the map boundary."""
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    for scratch in ("t", "s"):
        sdfg.add_transient(scratch, [N], dace.float64, lifetime=dtypes.AllocationLifetime.Scope)
    outer = loop_region(sdfg, "outer", "N - 1")
    state = outer.add_state("sweep", is_start_block=True)
    entry, exit_ = state.add_map("sweep", {"i": "0:N"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    read, write = state.add_read("a"), state.add_write("a")
    double = state.add_tasklet("double", {"x"}, {"y"}, "y = 2.0 * x")
    keep = state.add_tasklet("keep", {"x"}, {"y"}, "y = x")
    add = state.add_tasklet("add", {"x"}, {"y"}, "y = x + 1.0")
    t, scratch = state.add_access("t"), state.add_access("s")
    state.add_memlet_path(read, entry, double, dst_conn="x", memlet=dace.Memlet("a[it, i]"))
    state.add_edge(double, "y", t, None, dace.Memlet("t[i]"))
    state.add_edge(t, None, keep, "x", dace.Memlet("t[i]"))
    state.add_edge(keep, "y", scratch, None, dace.Memlet("s[0]"))
    state.add_edge(scratch, None, add, "x", dace.Memlet("s[0]"))
    state.add_memlet_path(add, exit_, write, src_conn="y", memlet=dace.Memlet("a[it + 1, i]"))
    sdfg.validate()
    return sdfg


def test_strip_mine_keeps_a_column_scratch_outside_the_tiles():
    """A map-local array a tile touches only at its own columns is allocated once, outside the tile loop; one at
    a fixed position is each tile's own. Outlined, the column scratch was a WHOLE-extent copy per tile call
    (CLOUDSC at L: one (klon)-wide set per thread, past the memory cap)."""
    sdfg = scratch_in_the_body_sdfg("tile_column_scratch")
    assert tiled(sdfg) == 1
    (nest,) = [n for n, parent in sdfg.all_nodes_recursive() if isinstance(n, nd.NestedSDFG)]
    assert sdfg.arrays["t"].transient and "t" in nest.in_connectors | nest.out_connectors
    assert nest.sdfg.arrays["s"].transient, "a scratch at a fixed position stays private to the tile"
    a = np.random.default_rng(3).random((37, 37))
    ref = sweep_reference(a, lambda prev, row: 2.0 * prev + 1.0)
    # Intentional notice: the nest's validation pass trips the conservative uninitialized check the oracle proved
    # defined.
    with pytest.warns(UserWarning, match=r'Use of uninitialized transient "t" in state "nested_sdfg_parent"'):
        matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def nested_scratch_sdfg(name):
    """``a[it + 1, i] = 2 * a[it, i] + 1`` with the map's body a nested SDFG that passes the value through the
    loop-local column scratch ``t[i]`` -- CLOUDSC's shape, whose scratch the statements reach only through a nested
    SDFG's boundary, where the memlet is the whole column."""
    body = dace.SDFG(f"{name}_body")
    body.add_symbol("N", dace.int64)
    body.add_array("a", [N, N], dace.float64)
    body.add_array("t", [N], dace.float64)
    body.add_symbol("i", dace.int64)
    body.add_symbol("it", dace.int64)
    first = body.add_state("double", is_start_block=True)
    double = first.add_tasklet("double", {"x"}, {"y"}, "y = 2.0 * x")
    first.add_edge(first.add_read("a"), None, double, "x", dace.Memlet("a[it, i]"))
    first.add_edge(double, "y", first.add_write("t"), None, dace.Memlet("t[i]"))
    second = body.add_state_after(first, "add")
    add = second.add_tasklet("add", {"x"}, {"y"}, "y = x + 1.0")
    second.add_edge(second.add_read("t"), None, add, "x", dace.Memlet("t[i]"))
    second.add_edge(add, "y", second.add_write("a"), None, dace.Memlet("a[it + 1, i]"))

    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64, lifetime=dtypes.AllocationLifetime.Scope)
    outer = loop_region(sdfg, "outer", "N - 1")
    state = outer.add_state("sweep", is_start_block=True)
    entry, exit_ = state.add_map("sweep", {"i": "0:N"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    node = state.add_nested_sdfg(
        body, {"a": None, "t": None}, {"a": None, "t": None}, symbol_mapping={"i": "i", "it": "it", "N": "N"}
    )
    state.add_memlet_path(state.add_read("a"), entry, node, dst_conn="a", memlet=dace.Memlet("a[0:N, 0:N]"))
    state.add_memlet_path(state.add_read("t"), entry, node, dst_conn="t", memlet=dace.Memlet("t[0:N]"))
    state.add_memlet_path(node, exit_, state.add_write("a"), src_conn="a", memlet=dace.Memlet("a[0:N, 0:N]"))
    state.add_memlet_path(node, exit_, state.add_write("t"), src_conn="t", memlet=dace.Memlet("t[0:N]"))
    sdfg.validate()
    return sdfg


def test_strip_mine_keeps_a_scratch_a_nested_body_slices_outside_the_tiles():
    """The column scratch of a body the statement runs as a nested SDFG is allocated once too: its element
    accesses, read inside the nested SDFG, all name the tile's own column."""
    sdfg = nested_scratch_sdfg("tile_nested_scratch")
    assert tiled(sdfg) == 1
    assert sdfg.arrays["t"].transient, "the column scratch stays in the outer SDFG, one buffer for every tile"
    a = np.random.default_rng(4).random((37, 37))
    ref = sweep_reference(a, lambda prev, _: 2.0 * prev + 1.0)
    # Intentional notice: the tiled nest trips the conservative check; the oracle proves defined.
    with pytest.warns(UserWarning, match=r'Use of uninitialized transient "t" in state "nested_sdfg_parent"'):
        matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def doubly_nested_sweep_sdfg(name, offset):
    """``a[it + 1, i] = 2 * a[it, i + offset] + 1`` over ``i in 0:N-1``, the body two nested SDFGs deep -- the
    shape canonicalize leaves for a gather whose element load is a nested ``loop_body`` inside the map's own
    nested body (velocity_tendencies' ``p_diag_vt`` accumulation). Each level renames the array and the column
    symbol (``a``/``b``/``c``, ``i``/``j``/``k``) and passes the whole array, so the boundary memlets are unions
    and only the innermost tasklet's memlets name the column."""
    leaf = dace.SDFG(f"{name}_leaf")
    leaf.add_symbol("N", dace.int64)
    leaf.add_array("c", [N, N], dace.float64)
    for symbol in ("k", "row"):
        leaf.add_symbol(symbol, dace.int64)
    state = leaf.add_state("double", is_start_block=True)
    double = state.add_tasklet("double", {"x"}, {"y"}, "y = 2.0 * x + 1.0")
    state.add_edge(state.add_read("c"), None, double, "x", dace.Memlet(f"c[row, k + {offset}]"))
    state.add_edge(double, "y", state.add_write("c"), None, dace.Memlet("c[row + 1, k]"))

    middle = dace.SDFG(f"{name}_middle")
    middle.add_symbol("N", dace.int64)
    middle.add_array("b", [N, N], dace.float64)
    for symbol in ("j", "it"):
        middle.add_symbol(symbol, dace.int64)
    state = middle.add_state("call", is_start_block=True)
    node = state.add_nested_sdfg(leaf, {"c"}, {"c"}, symbol_mapping={"k": "j", "row": "it", "N": "N"})
    state.add_edge(state.add_read("b"), None, node, "c", dace.Memlet("b[0:N, 0:N]"))
    state.add_edge(node, "c", state.add_write("b"), None, dace.Memlet("b[0:N, 0:N]"))

    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    state = outer.add_state("sweep", is_start_block=True)
    entry, exit_ = state.add_map("sweep", {"i": "0:N-1"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    node = state.add_nested_sdfg(middle, {"b"}, {"b"}, symbol_mapping={"j": "i", "it": "it", "N": "N"})
    state.add_memlet_path(state.add_read("a"), entry, node, dst_conn="b", memlet=dace.Memlet("a[0:N, 0:N]"))
    state.add_memlet_path(node, exit_, state.add_write("a"), src_conn="b", memlet=dace.Memlet("a[0:N, 0:N]"))
    sdfg.validate()
    return sdfg


def doubly_nested_reference(a, offset):
    """:func:`doubly_nested_sweep_sdfg`'s result on a copy of ``a``."""
    cols = a.shape[1] - 1
    return sweep_reference(a, lambda prev, cur: np.concatenate([2.0 * prev[offset : offset + cols] + 1.0, cur[cols:]]))


def test_strip_mine_reads_through_two_nested_sdfg_levels():
    """A body two nested SDFGs deep is read element by element through both boundaries, translating the array
    and symbol names level by level: the column the innermost tasklet touches is the tile's own, so the loop
    tiles (one barrier instead of one per trip) and stays correct."""
    sdfg = doubly_nested_sweep_sdfg("tile_two_levels", 0)
    assert tiled(sdfg) == 1
    a = np.random.default_rng(14).random((37, 37))
    matches_at_every_team_size(sdfg, {"a": doubly_nested_reference(a, 0)}, a=a, N=37)


def test_strip_mine_refuses_a_neighbour_read_two_nested_sdfg_levels_down():
    """The same body reading ``c[row, k + 1]`` reaches into the neighbouring tile's column, which the per-trip
    barrier orders; only the translated innermost access says so. The team hoist takes the loop."""
    sdfg = doubly_nested_sweep_sdfg("tile_two_levels_neighbour", 1)
    assert tiled(sdfg) is None
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    a = np.random.default_rng(15).random((37, 37))
    matches_at_every_team_size(sdfg, {"a": doubly_nested_reference(a, 1)}, a=a, N=37)


def test_strip_mine_refuses_a_column_shifted_by_a_symbol_the_nested_body_assigns():
    """``s = 1; x = a[it, i + s]; s = 0; a[it + 1, i + s] = 2 * x + 1`` reads the NEIGHBOURING column although
    read and write spell the same index: ``s`` is assigned inside the nested body, so the spelling says nothing
    about its value at either access. A symbol defined inside a nested SDFG is read as an axis of its own, never
    as the cut position, and the loop is refused."""
    body = dace.SDFG("tile_inner_symbol_body")
    body.add_symbol("N", dace.int64)
    body.add_array("a", [N, N], dace.float64)
    body.add_transient("x", [1], dace.float64)
    for symbol in ("i", "it", "s"):
        body.add_symbol(symbol, dace.int64)
    start = body.add_state("start", is_start_block=True)
    load = body.add_state("load")
    tasklet = load.add_tasklet("load", {"v"}, {"w"}, "w = v")
    load.add_edge(load.add_read("a"), None, tasklet, "v", dace.Memlet("a[it, i + s]"))
    load.add_edge(tasklet, "w", load.add_write("x"), None, dace.Memlet("x[0]"))
    store = body.add_state("store")
    tasklet = store.add_tasklet("store", {"v"}, {"w"}, "w = 2.0 * v + 1.0")
    store.add_edge(store.add_read("x"), None, tasklet, "v", dace.Memlet("x[0]"))
    store.add_edge(tasklet, "w", store.add_write("a"), None, dace.Memlet("a[it + 1, i + s]"))
    body.add_edge(start, load, dace.InterstateEdge(assignments={"s": "1"}))
    body.add_edge(load, store, dace.InterstateEdge(assignments={"s": "0"}))

    sdfg = dace.SDFG("tile_inner_symbol")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    state = outer.add_state("sweep", is_start_block=True)
    entry, exit_ = state.add_map("sweep", {"i": "0:N-1"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    node = state.add_nested_sdfg(body, {"a"}, {"a"}, symbol_mapping={"i": "i", "it": "it", "N": "N"})
    state.add_memlet_path(state.add_read("a"), entry, node, dst_conn="a", memlet=dace.Memlet("a[0:N, 0:N]"))
    state.add_memlet_path(node, exit_, state.add_write("a"), src_conn="a", memlet=dace.Memlet("a[0:N, 0:N]"))
    sdfg.validate()
    assert tiled(sdfg) is None
    a = np.random.default_rng(16).random((37, 37))
    matches_at_every_team_size(sdfg, {"a": doubly_nested_reference(a, 1)}, a=a, N=37)


def test_strip_mine_runs_a_scalar_statement_in_every_tile():
    """A tasklet beside the maps writing a loop-local scalar is run by every tile on its own copy."""
    sdfg = dace.SDFG("tile_scalar_statement")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_array("c", [1], dace.float64)
    sdfg.add_transient("s", [1], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    prologue = outer.add_state("prologue", is_start_block=True)
    tasklet = prologue.add_tasklet("double", {"x"}, {"y"}, "y = 2.0 * x")
    prologue.add_edge(prologue.add_read("c"), None, tasklet, "x", dace.Memlet("c[0]"))
    prologue.add_edge(tasklet, "y", prologue.add_write("s"), None, dace.Memlet("s[0]"))
    sweep = sweep_state(outer, "sweep", "a[it + 1, i]", "out = in0 + in1", {"i": "0:N"}, ["a[it, i]", "s[0]"])
    chain(outer, prologue, sweep)
    sdfg.validate()
    assert tiled(sdfg) == 1
    a, c = np.random.default_rng(8).random((37, 37)), np.array([0.25])
    ref = sweep_reference(a, lambda prev, cur: prev + 0.5)
    matches_at_every_team_size(sdfg, {"a": ref}, a=a, c=c, N=37)


def test_strip_mine_refuses_a_scalar_statement_reading_what_another_tile_writes():
    """``s = a[it, 0]`` reads the column tile 0 wrote on the previous trip -- ``s115``'s shape. The tile
    refuses, and the team hoist, which keeps the barrier, takes the loop."""
    sdfg = dace.SDFG("tile_cross_scalar")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_transient("s", [1], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    prologue = outer.add_state("prologue", is_start_block=True)
    tasklet = prologue.add_tasklet("pick", {"x"}, {"y"}, "y = x")
    prologue.add_edge(prologue.add_read("a"), None, tasklet, "x", dace.Memlet("a[it, 0]"))
    prologue.add_edge(tasklet, "y", prologue.add_write("s"), None, dace.Memlet("s[0]"))
    sweep = sweep_state(outer, "sweep", "a[it + 1, i]", "out = in0 + in1", {"i": "0:N"}, ["a[it, i]", "s[0]"])
    chain(outer, prologue, sweep)
    sdfg.validate()
    assert tiled(sdfg) is None
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    a = np.random.default_rng(9).random((37, 37))
    ref = sweep_reference(a, lambda prev, cur: prev + prev[0])
    # Every thread reads ``s`` itself: the read stays in the nest, whose check then finds it defined
    matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def test_strip_mine_narrows_a_whole_fill_to_what_is_read():
    """``t[:] = 0`` beside maps over ``1:N`` has a different extent, so it could not be cut the same
    way; nothing reads ``t[0]``, so the fill shrinks to ``t[1:N]`` and the loop tiles."""
    from dace.libraries.standard.nodes.fill import FillLibraryNode

    sdfg = dace.SDFG("tile_fill_hull")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    clear = outer.add_state("clear", is_start_block=True)
    fill = FillLibraryNode("clear_t", value=0.0)
    clear.add_node(fill)
    clear.add_edge(fill, FillLibraryNode.OUTPUT_CONNECTOR_NAME, clear.add_write("t"), None, dace.Memlet("t[0:N]"))
    gather = sweep_state(outer, "gather", "t[i]", "out = in0 + in1", {"i": "1:N"}, ["t[i]", "a[it, i]"])
    store = sweep_state(outer, "store", "a[it + 1, i]", "out = in0", {"i": "1:N"}, ["t[i]"])
    chain(outer, clear, gather, store)
    sdfg.validate()
    assert tiled(sdfg) == 1
    a = np.random.default_rng(10).random((37, 37))
    ref = sweep_reference(a, lambda prev, cur: np.concatenate([cur[:1], prev[1:]]))
    # Intentional notice: the tiled nest trips the conservative check; the oracle proves defined.
    with pytest.warns(UserWarning, match=r'Use of uninitialized transient "t" in state "nested_sdfg_parent"'):
        matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def test_strip_mine_takes_a_row_fill_loop_as_one_map():
    """A loop zeroing one row per trip lifts to ONE fill over every row, not a row loop around a row fill, so its
    column axis is cut like every other map's."""
    from dace.transformation.passes.assignment_and_copy_kernel_to_memset_and_memcpy import (
        AssignmentAndCopyKernelToMemsetAndMemcpy,
    )

    sdfg = dace.SDFG("tile_row_fill")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_transient("z", [3, N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    rows = loop_region(outer, "rows", "3", var="r")
    rows.add_state("clear", is_start_block=True).add_mapped_tasklet(
        "clear_row", {"j": "0:N"}, {}, "out = 0.0", {"out": dace.Memlet("z[r, j]")}, external_edges=True
    )
    sweep = sweep_state(outer, "sweep", "a[it + 1, i]", "out = in0 + in1", {"i": "0:N"}, ["a[it, i]", "z[1, i]"])
    chain(outer, rows, sweep)
    sdfg.validate()
    assert AssignmentAndCopyKernelToMemsetAndMemcpy().apply_pass(sdfg, {}) == 2
    assert tiled(sdfg) == 1
    assert not any(isinstance(n, nd.LibraryNode) for n, _ in sdfg.all_nodes_recursive())
    a = np.random.default_rng(11).random((37, 37))
    ref = sweep_reference(a, lambda prev, cur: prev.copy())
    # Intentional notice: the tiled nest trips the conservative check; the oracle proves defined.
    with pytest.warns(UserWarning, match=r'Use of uninitialized transient "z" in state "nested_sdfg_parent"'):
        matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def test_strip_mine_refuses_a_neighbour_read_between_two_maps():
    """``t[i]`` written by one map and ``t[i + 1]`` read by the next: the read crosses a tile edge within
    one trip, which only the barrier between the two ``omp for`` orders. The team hoist takes it."""
    sdfg = dace.SDFG("tile_neighbour_read")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    first = sweep_state(outer, "first", "t[i]", "out = in0", {"i": "0:N"}, ["a[it, i]"])
    second = sweep_state(outer, "second", "a[it + 1, i]", "out = in0", {"i": "0:N-1"}, ["t[i + 1]"])
    chain(outer, first, second)
    sdfg.validate()
    assert tiled(sdfg) is None
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    a = np.random.default_rng(12).random((37, 37))
    ref = sweep_reference(a, lambda prev, cur: np.concatenate([prev[1:], cur[-1:]]))
    # Intentional notice: the tiled nest trips the conservative check; the oracle proves defined.
    with pytest.warns(UserWarning, match=r'Use of uninitialized transient "t" in state "nested_sdfg_parent"'):
        matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def test_strip_mine_refuses_maps_of_different_extents():
    """A map over ``0:N`` and one over ``0:N-1`` are cut at different offsets, so the same position lands in
    different tiles even where both index it alike."""
    sdfg = dace.SDFG("tile_extents")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_transient("t", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    first = sweep_state(outer, "first", "t[i]", "out = in0 + 1.0", {"i": "0:N"}, ["a[it, i]"])
    second = sweep_state(outer, "second", "a[it + 1, i]", "out = in0", {"i": "0:N-1"}, ["t[i]"])
    chain(outer, first, second)
    sdfg.validate()
    assert tiled(sdfg) is None


def test_strip_mine_refuses_an_accumulation_into_one_location():
    """``s += a[it, i]`` over the map writes one location from every tile. Refused."""
    sdfg = dace.SDFG("tile_accumulation")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_array("s", [1], dace.float64)
    outer = loop_region(sdfg, "outer", "N")
    body = outer.add_state("body", is_start_block=True)
    body.add_mapped_tasklet(
        "acc",
        {"i": "0:N"},
        {"v": dace.Memlet("a[it, i]")},
        "w = v",
        {"w": dace.Memlet("s[0]", wcr="lambda x, y: x + y")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
    )
    sdfg.validate()
    assert tiled(sdfg) is None


def scatter_fold_sdfg():
    """``for it: map i: out[x[i], it] += v[i, it]``, the row ``x[i]`` read into a symbol of the map's nested body:
    cp2k_trs4's ``sink[x0[i0], t0, t1] += v`` after its block-row loop is demoted around the scatter map."""
    sdfg = dace.SDFG("tile_scatter_fold")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("R", dace.int64)
    sdfg.add_array("x", [N], dace.int64)
    sdfg.add_array("v", [N, 8], dace.float64)
    sdfg.add_array("out", ["R", 8], dace.float64)
    body = dace.SDFG("fold_body")
    body.add_symbol("N", dace.int64)
    body.add_symbol("R", dace.int64)
    body.add_symbol("i", dace.int64)
    body.add_symbol("it", dace.int64)
    body.add_array("xi", [N], dace.int64)
    body.add_array("vi", [N, 8], dace.float64)
    body.add_array("oi", ["R", 8], dace.float64)
    read = body.add_state("read", is_start_block=True)
    add = body.add_state("add")
    body.add_edge(read, add, dace.InterstateEdge(assignments={"r": "xi[i]"}))
    tasklet = add.add_tasklet("fold", {"a"}, {"b"}, "b = a")
    add.add_edge(add.add_read("vi"), None, tasklet, "a", dace.Memlet("vi[i, it]"))
    add.add_edge(tasklet, "b", add.add_write("oi"), None, dace.Memlet("oi[r, it]", wcr="lambda p, q: p + q"))
    outer = loop_region(sdfg, "outer", "8")
    state = outer.add_state("scatter", is_start_block=True)
    entry, exit_ = state.add_map("rows", {"i": "0:N"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    node = state.add_nested_sdfg(
        body, {"xi": None, "vi": None}, {"oi": None}, symbol_mapping={"i": "i", "it": "it", "N": "N", "R": "R"}
    )
    state.add_memlet_path(state.add_read("x"), entry, node, dst_conn="xi", memlet=dace.Memlet("x[0:N]"))
    state.add_memlet_path(state.add_read("v"), entry, node, dst_conn="vi", memlet=dace.Memlet("v[0:N, 0:8]"))
    state.add_memlet_path(
        node,
        exit_,
        state.add_write("out"),
        src_conn="oi",
        memlet=dace.Memlet("out[0:R, 0:8]", wcr="lambda p, q: p + q", dynamic=True),
    )
    sdfg.validate()
    return sdfg


def test_strip_mine_cuts_a_scatter_fold_along_its_rows():
    """A loop that only folds into rows read at run time carries no dependence across tiles: the tiles take the
    scatter map's rows (one worksharing construct, the loop inside each tile), and the tile loop folds into copies per
    thread. Cut along the loop's own short axis instead, cp2k_trs4 ran one tile on one thread."""
    # Reproducer: cp2k_density_matrix_trs4's sink scatter tiled along t1 (ceil(6/16) = 1 tile) with atomics
    sdfg = scatter_fold_sdfg()
    assert tiled(sdfg) is not None
    teams = [
        (n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry) and n.map.params == ["__dace_tile"]
    ]
    assert len(teams) == 1
    team, state = teams[0]
    assert team.map.schedule == WORKSHARED
    # Tiles of the rows ``0:N``, not of the loop's eight positions
    assert "N" in {str(symbol) for symbol in team.map.range.free_symbols}
    assert [e.data.wcr is not None for e in state.out_edges(state.exit_node(team))] == [True]
    assert privatize_cpu_scatters(sdfg) == 1
    assert any("out_" in name and "_private" in name for g in sdfg.all_sdfgs_recursive() for name in g.arrays)
    rng = np.random.default_rng(7)
    x = rng.integers(0, 5, 37).astype(np.int64)
    v = rng.random((37, 8))
    out = rng.random((5, 8))
    ref = out.copy()
    np.add.at(ref, x, v)
    matches_at_every_team_size(sdfg, {"out": ref}, x=x, v=v, out=out, N=37, R=5)


def test_strip_mine_takes_a_map_inside_a_conditional():
    """A trip that runs its map only on even ``it`` still keeps every column in its tile."""
    sdfg = dace.SDFG("tile_conditional")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    branch = ConditionalBlock("even")
    outer.add_node(branch, is_start_block=True)
    region = ControlFlowRegion("even_body")
    branch.add_branch(CodeBlock("it % 2 == 0"), region)
    sweep_state(region, "sweep", "a[it + 1, i]", "out = in0 * 2.0", {"i": "0:N"}, ["a[it, i]"])
    sdfg.validate()
    assert tiled(sdfg) == 1
    a = np.random.default_rng(13).random((37, 37))
    ref = a.copy()
    for it in range(36):
        if it % 2 == 0:
            ref[it + 1] = 2.0 * ref[it]
    matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def test_strip_mine_refuses_a_branch_on_what_a_tile_writes():
    """Every tile tests ``a[it, 0] > 0.5`` itself, and only tile 0 wrote it on the previous trip. The team
    hoist, whose barrier orders that write before every thread's test, takes the loop."""
    sdfg = dace.SDFG("tile_data_branch")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    branch = ConditionalBlock("big")
    outer.add_node(branch, is_start_block=True)
    region = ControlFlowRegion("big_body")
    branch.add_branch(CodeBlock("a[it, 0] > 0.5"), region)
    sweep_state(region, "sweep", "a[it + 1, i]", "out = in0 * 2.0", {"i": "0:N"}, ["a[it, i]"])
    sdfg.validate()
    assert tiled(sdfg) is None
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    a = np.random.default_rng(18).random((37, 37))
    ref = a.copy()
    for it in range(36):
        if ref[it, 0] > 0.5:
            ref[it + 1] = 2.0 * ref[it]
    matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


@pytest.mark.parametrize("offset", [0, 1])
def test_strip_mine_reads_through_a_view_as_the_array_it_views(offset):
    """``v = a[it, :]; a[it + 1, i] = 2 * v[i + offset]``: the read is of ``a``, at the position the view
    binds. In place it stays in its tile; one to the right it is the neighbouring tile's column."""
    sdfg = dace.SDFG(f"tile_view_{offset}")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N], dace.float64)
    sdfg.add_view("v", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    state = outer.add_state("body", is_start_block=True)
    view = state.add_access("v")
    state.add_edge(state.add_read("a"), None, view, None, dace.Memlet("a[it, 0:N]"))
    state.add_mapped_tasklet(
        "scale",
        {"i": f"0:N-{offset}"},
        {"x": dace.Memlet(f"v[i + {offset}]")},
        "y = 2.0 * x",
        {"y": dace.Memlet("a[it + 1, i]")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
        input_nodes={"v": view},
    )
    sdfg.validate()
    if offset:
        assert tiled(sdfg) is None
        assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    else:
        assert tiled(sdfg) == 1
    a = np.random.default_rng(19).random((37, 37))
    ref = sweep_reference(a, lambda prev, cur: np.concatenate([2.0 * prev[offset:], cur[37 - offset :]]))
    matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def test_strip_mine_interchanges_an_outer_axis_whole():
    """``a[it + 1, b, i]`` over ``b`` then ``i``: ``b`` is not innermost, so the tile loop takes it whole, one
    position per tile, and the contiguous ``i`` map stays as it was inside the carry."""
    sdfg = dace.SDFG("tile_outer_axis")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, 5, N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    sweep_state(outer, "sweep", "a[it + 1, b, i]", "out = in0 * 2.0", {"b": "0:5", "i": "0:N"}, ["a[it, b, i]"])
    sdfg.validate()
    assert tiled(sdfg) == 1
    entries = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry)]
    team = next(n for n in entries if n.map.params == ["__dace_tile"])
    assert str(team.map.range) == "0:5", team.map.range
    inner = next(n for n in entries if n.map.params == ["b", "i"])
    assert str(inner.map.range.ranges[1][1]) == "N - 1", "the innermost axis is not cut"
    a = np.random.default_rng(20).random((37, 5, 37))
    ref = a.copy()
    for it in range(36):
        ref[it + 1] = 2.0 * ref[it]
    matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


# Reproducer: StripMineInterchange: a SMALL axis is never the cut and does not hide the axis above it fr... (7e1d793014)
def test_strip_mine_cuts_the_columns_above_an_inner_small_axis():
    """``a[it + 1, b, i]`` as ``DecideCpuParallelAxes`` leaves it: a parallel map over the columns ``i`` around a
    sequential one over the ``SMALL`` blocks ``b``. The columns are the contiguous axis, so they are strip-mined
    into tiles; reading the inner ``b`` as the innermost axis moved them outside the carry whole, one column per
    tile and every trip of it at stride ``N`` (velocity_tendencies at one block: 13 teams over ``0:nproma``)."""
    sdfg = dace.SDFG("tile_columns_over_small_blocks")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("nblks", dace.int64, scale=dace.symbolic.Scale.SMALL)
    sdfg.add_array("a", [N, "nblks", N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    state = outer.add_state("sweep", is_start_block=True)
    columns_entry, columns_exit = state.add_map("columns", {"i": "0:N"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    blocks_entry, blocks_exit = state.add_map("blocks", {"b": "0:nblks"}, schedule=dtypes.ScheduleType.Sequential)
    tasklet = state.add_tasklet("step", {"x"}, {"y"}, "y = x * 2.0")
    state.add_memlet_path(
        state.add_read("a"), columns_entry, blocks_entry, tasklet, dst_conn="x", memlet=dace.Memlet("a[it, b, i]")
    )
    state.add_memlet_path(
        tasklet, blocks_exit, columns_exit, state.add_write("a"), src_conn="y", memlet=dace.Memlet("a[it + 1, b, i]")
    )
    sdfg.validate()
    assert tiled(sdfg) == 1
    entries = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.MapEntry)]
    team = next(n for n in entries if n.map.params == ["__dace_tile"])
    assert str(team.map.range) != "0:N", "one column per tile: the columns were moved outside the carry whole"
    columns = next(n for n in entries if n.map.params == ["i"])
    assert "Min" in str(columns.map.range), f"the column map is not cut into tiles: {columns.map.range}"
    blocks = next(n for n in entries if n.map.params == ["b"])
    assert str(blocks.map.range) == "0:nblks", "the SMALL axis inside the tile is narrowed"
    a = np.random.default_rng(21).random((37, 2, 37))
    ref = a.copy()
    for it in range(36):
        ref[it + 1] = 2.0 * ref[it]
    matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37, nblks=2)


@pytest.mark.parametrize(
    "size, threads, expected",
    [
        (768, 12, 64),  # one round of cache tiles is too few: one thread's share
        (4096, 12, 176),  # two rounds: an even share of 24 tiles, rounded up to a vector boundary
        (37, 24, 2),  # a share of two positions: the share itself, so every thread gets a tile (0f255abf7e)
        (100000, 24, 256),  # many rounds: the cache tile
    ],
)
def test_tile_size_is_the_cache_tile_evened_out_over_the_threads(monkeypatch, size, threads, expected):
    """With a 1 MB L2 and 16 bytes per position the cache tile is 256; it shrinks to an even, vector-aligned
    share of the threads when the axis is too short to give every thread the same number of tiles."""
    from dace.transformation.passes.cpu_specialization import machine, strip_mine_interchange

    host = machine.CpuTopology(24, 24, 32 * 1024, 1024 * 1024, 16 * 1024**2, 1)
    monkeypatch.setattr(strip_mine_interchange, "topology", lambda: host)
    n = dace.symbol("N")
    cut = strip_mine_interchange.Cut([], n, True, 16)
    tile = strip_mine_interchange.tile_size(cut)
    value = dace.symbolic.evaluate(tile, {"N": size, dace.symbolic.NUM_THREADS_SYMBOL: threads})
    assert int(value) == expected, tile
    assert strip_mine_interchange.tile_size(strip_mine_interchange.Cut([], n, False, 16)) == 1


def species_sdfg(name, offset=0, guard=None, scalar_read=False):
    """``for it: map s in 0:3: a[it + 1, s, :] = 2 * a[it, s, offset:] (+ u)`` with the map body a nested
    SDFG holding a column map into a scratch plane and a bulk copy of that plane out -- CLOUDSC's monolith
    runs its species loops so. ``guard`` is a condition on ``ain`` the body's control flow tests;
    ``scalar_read`` adds ``u = ain[0]`` outside every map of the body."""
    extent = f"N - {offset}" if offset else "N"
    sdfg = dace.SDFG(name)
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, 3, N], dace.float64)
    outer = loop_region(sdfg, "outer", "N - 1")
    state = outer.add_state("species", is_start_block=True)

    inner = dace.SDFG(f"{name}_body")
    inner.add_symbol("N", dace.int64)
    inner.add_array("ain", [N], dace.float64)
    inner.add_array("aout", [N], dace.float64)
    inner.add_transient("t", [N], dace.float64)
    body = inner.add_state("body", is_start_block=not (guard or scalar_read))
    inputs = {"x": dace.Memlet(f"ain[b + {offset}]")}
    code = "y = 2.0 * x"
    if scalar_read:
        inner.add_transient("u", [1], dace.float64)
        inputs["v"] = dace.Memlet("u[0]")
        code = "y = 2.0 * x + v"
        pick = inner.add_state("pick", is_start_block=True)
        tasklet = pick.add_tasklet("pick", {"z"}, {"w"}, "w = z")
        pick.add_edge(pick.add_read("ain"), None, tasklet, "z", dace.Memlet("ain[0]"))
        pick.add_edge(tasklet, "w", pick.add_write("u"), None, dace.Memlet("u[0]"))
        inner.add_edge(pick, body, dace.InterstateEdge())
    if guard:
        start = inner.add_state("start", is_start_block=True)
        inner.add_edge(start, body, dace.InterstateEdge(guard))
        inner.add_edge(start, inner.add_state("skip"), dace.InterstateEdge(f"not ({guard})"))
    plane = body.add_access("t")
    body.add_mapped_tasklet(
        "column",
        {"b": f"0:{extent}"},
        inputs,
        code,
        {"y": dace.Memlet("t[b]")},
        external_edges=True,
        output_nodes={"t": plane},
    )
    body.add_edge(plane, None, body.add_write("aout"), None, dace.Memlet(f"t[0:{extent}] -> [0:{extent}]"))

    nsdfg = state.add_nested_sdfg(inner, {"ain"}, {"aout"}, symbol_mapping={"N": N})
    entry, exit_node = state.add_map("species", {"s": "0:3"}, schedule=dtypes.ScheduleType.CPU_Multicore)
    state.add_memlet_path(state.add_read("a"), entry, nsdfg, dst_conn="ain", memlet=dace.Memlet("a[it, s, 0:N]"))
    state.add_memlet_path(
        nsdfg, exit_node, state.add_write("a"), src_conn="aout", memlet=dace.Memlet(f"a[it + 1, s, 0:{extent}]")
    )
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def species_reference(a, offset=0, scalar_read=False):
    """What :func:`species_sdfg` computes, on a copy of ``a``."""
    ref = a.copy()
    n = a.shape[0]
    for it in range(n - 1):
        for s in range(3):
            shift = ref[it, s, 0] if scalar_read else 0.0
            ref[it + 1, s, : n - offset] = 2.0 * ref[it, s, offset:] + shift
    return ref


def test_strip_mine_cuts_the_column_maps_inside_a_species_body():
    """The species map has no column axis of its own, so the tiles narrow the column maps inside its nested
    body -- the bulk copy there among them, once it is a map."""
    sdfg = species_sdfg("tile_species")
    assert tiled(sdfg) == 1
    narrowed = [
        n
        for n, _ in sdfg.all_nodes_recursive()
        if isinstance(n, nd.MapEntry) and "__dace_tile" in {str(s) for s in n.map.range.free_symbols}
    ]
    assert len(narrowed) == 2, "the column map and the copy's map are both cut"
    a = np.random.default_rng(14).random((37, 3, 37))
    ref = species_reference(a)
    matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def test_strip_mine_refuses_a_neighbour_read_inside_a_species_body():
    """``ain[b + 1]`` inside the body reads the column a neighbouring tile wrote on the previous trip."""
    sdfg = species_sdfg("tile_species_neighbour", offset=1)
    assert tiled(sdfg) is None
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    a = np.random.default_rng(15).random((37, 3, 37))
    ref = species_reference(a, offset=1)
    matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def test_strip_mine_refuses_control_flow_reading_data_inside_a_species_body():
    """A branch on ``ain[0]`` is taken alike by every tile only if no other tile writes ``ain[0]``. The
    species axis is no cut either: three positions are one tile, which would run the nest on one thread."""
    sdfg = species_sdfg("tile_species_guard", guard="ain[0] > 0.5")
    assert tiled(sdfg) is None
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    a = np.random.default_rng(17).random((37, 3, 37))
    ref = a.copy()
    for it in range(36):
        for s in range(3):
            if ref[it, s, 0] > 0.5:
                ref[it + 1, s] = 2.0 * ref[it, s]
    matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


def test_strip_mine_refuses_a_scalar_statement_reading_a_column_inside_a_species_body():
    """``u = ain[0]`` beside the maps of the body runs in every tile and reads tile 0's column."""
    sdfg = species_sdfg("tile_species_scalar", scalar_read=True)
    assert tiled(sdfg) is None
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    a = np.random.default_rng(16).random((37, 3, 37))
    ref = species_reference(a, scalar_read=True)
    matches_at_every_team_size(sdfg, {"a": ref}, a=a, N=37)


@pytest.mark.parametrize("name", TSVC_KERNELS)
def test_the_canonical_form_keeps_every_barrier(name):
    """No ``omp for`` may carry ``nowait``, and this is policy rather than an unfinished feature.

    Dropping the exit barrier is legal only when every thread's reads at trip ``k+1`` fall inside
    the tile it wrote at trip ``k`` -- formally, for a partition ``B_1..B_P`` of the map's index
    space, ``R_p(k+1) & (U_q W_q(k)) subset W_p(k)``. ``s233``, ``s231`` and ``s235`` satisfy it;
    ``s119`` and ``wf_diff_skew`` miss it by ONE element at the tile boundary, and ``s115`` reads a
    scalar that only one tile writes. Measured out of tree by patching the pragma into the emitted
    source: ``nowait`` leaves ``s233`` bit-identical and 2.4x faster, and turns ``s119`` into a
    wrong answer (max relative error 4.8e7). A verdict that sharp is a specialization decision --
    it belongs to a stage that can afford the dependence analysis, not to the canonical starting
    point, which has to be right for every shape it is handed.
    """
    _kernel, sdfg = finalized(name, "barrier_" + name)
    assert not re.search(r"#pragma omp for[^\n]*nowait", sdfg.generate_code()[0].clean_code), (
        "canonicalization must not remove a barrier: that verdict belongs to a later stage"
    )


def test_a_loop_nested_inside_another_region_is_hoisted_in_its_own_graph():
    """The team is outlined from the graph that holds the loop, not from the SDFG (warpx_boris_push's shape)."""
    sdfg = dace.SDFG("nested_hoistable")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [N], dace.float64)
    outer = loop_region(sdfg, "outer", "N")

    # A top-level nested SDFG in the outer body: the outer loop is refused here.
    prologue = outer.add_state("prologue", is_start_block=True)
    stamp = dace.SDFG("nested_hoistable_prologue")
    stamp.add_symbol("N", dace.int64)
    stamp.add_array("o", [N], dace.float64)
    stamp_state = stamp.add_state("set", is_start_block=True)
    tasklet = stamp_state.add_tasklet("set", {}, {"out"}, "out = 2.0")
    stamp_state.add_edge(tasklet, "out", stamp_state.add_access("o"), None, dace.Memlet("o[0]"))
    stamp_node = prologue.add_nested_sdfg(stamp, {}, {"o"})
    prologue.add_edge(stamp_node, "o", prologue.add_access("b"), None, dace.Memlet("b[0:N]"))

    inner = LoopRegion(
        "inner", initialize_expr="jt = 0", condition_expr="jt < N", update_expr="jt = jt + 1", loop_var="jt"
    )
    outer.add_node(inner)
    outer.add_edge(prologue, inner, dace.InterstateEdge())
    mapped_state(inner, "inner_body", "a", "1.0", ["0:N"])
    sdfg.validate()

    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1, "the inner worksharing loop must be hoisted"
    sdfg.validate()
    assert teams(sdfg) == 1, "exactly one persistent team, around the inner loop"
    assert not any(isinstance(b, LoopRegion) and b.label == "inner" for b in sdfg.nodes()), (
        "the inner loop must stay inside the outer region, not be lifted to the SDFG"
    )


def test_the_outlined_loop_maps_only_the_symbols_it_reads():
    """The nest is built with every symbol of the SDFG declared, so its ``free_symbols`` hold them all and kept
    every mapping. A symbol assigned only AFTER the loop -- or on another branch, warpx's per-geometry
    ``dil_index_3`` -- was then mapped into the loop that runs first, a read with no reaching definition: it
    became free in the parent and codegen sized the arrays it shapes before it had a value. Only what the nest
    reads crosses."""
    sdfg = loop_over_map_sdfg("outline_reads_only")
    sdfg.add_array("idx", [1], dace.int64)
    sdfg.add_array("b", [1], dace.int64)
    sdfg.add_symbol("m", dace.int64)
    after = sdfg.add_state("after")
    sdfg.add_edge(next(iter(sdfg.nodes())), after, dace.InterstateEdge(assignments={"m": "idx[0]"}))
    tasklet = after.add_tasklet("use", {}, {"out"}, "out = m")
    after.add_edge(tasklet, "out", after.add_write("b"), None, dace.Memlet("b[0]"))
    sdfg.validate()
    assert "m" not in sdfg.free_symbols
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    nested = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nd.NestedSDFG)]
    assert nested and all("m" not in n.symbol_mapping for n in nested), [n.symbol_mapping for n in nested]
    assert "m" not in sdfg.free_symbols, sdfg.free_symbols
    sdfg.validate()


def test_strip_mine_declines_an_extent_the_loop_assigns():
    """A CSR row loop: the map's extent ``lo:hi`` is read from ``rp`` on every trip. The tile count is the team
    map's range, evaluated before the loop runs, where ``lo`` and ``hi`` have no value -- tiling it left them
    free in the parent (minife's ``row_offsets_index_2``). The cut is declined and the loop stays correct."""
    sdfg = dace.SDFG("tile_row_extent")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("rp", [N + 1], dace.int64)
    sdfg.add_array("a", [N * N], dace.float64)
    sdfg.add_symbol("lo", dace.int64)
    sdfg.add_symbol("hi", dace.int64)
    outer = loop_region(sdfg, "outer", "N")
    bounds = outer.add_state("bounds", is_start_block=True)
    body = sweep_state(outer, "row", "a[j]", "out = 2.0 * in0", {"j": "lo:hi"}, ["a[j]"])
    outer.add_edge(bounds, body, dace.InterstateEdge(assignments={"lo": "rp[it]", "hi": "rp[it + 1]"}))
    sdfg.validate()
    assert not tiled(sdfg)
    assert not {"lo", "hi"} & {str(s) for s in sdfg.free_symbols}, sdfg.free_symbols
    sdfg.validate()
    rp = np.array([0, 2, 5, 5, 9], dtype=np.int64)
    a = np.random.default_rng(3).random(16)
    ref = a.copy()
    ref[: rp[-1]] *= 2.0
    matches_at_every_team_size(sdfg, {"a": ref}, rp=rp, a=a, N=4)


if __name__ == "__main__":
    test_a_map_the_team_shares_out_drops_its_no_thread_pragma_note()
    for kernel_name in HOISTED_KERNELS:
        test_one_team_replaces_the_per_trip_region(kernel_name)
    for kernel_name in TSVC_KERNELS:
        test_finalized_kernel_matches_the_numpy_reference(kernel_name)
    test_s115_keeps_every_store_inside_a_worksharing_map()
    test_wavefront_reaching_into_the_neighbouring_tile_is_still_correct()
    test_minimal_loop_over_map_hoists()
    test_the_team_is_sized_to_the_work_one_trip_shares_out()
    test_the_team_counts_the_iterations_of_a_sequential_map_inside_the_shared_one()
    test_the_team_counts_the_elements_a_body_tasklet_reads_per_iteration()
    test_a_slice_whose_length_moves_with_the_loop_leaves_the_team_at_its_default_size()
    test_a_row_whose_length_moves_with_the_loop_leaves_the_team_at_its_default_size()
    test_second_run_adds_no_second_team()
    test_nested_sdfg_inside_the_map_keeps_its_parent_pointers(pytest.MonkeyPatch())
    test_top_level_sequential_map_in_the_loop_is_shared_out()
    test_a_sequential_map_staging_through_a_persistent_scratch_gets_a_copy_per_thread()
    test_a_private_scratch_inside_a_loop_of_the_map_body_is_allocated_once_per_iteration()
    test_a_sequential_map_reducing_into_its_output_is_not_shared_out()
    test_a_sequential_map_staging_through_a_global_scratch_is_refused()
    test_sequential_map_around_a_parallel_map_is_refused()
    test_a_read_inside_a_map_narrows_a_whole_fill_over_the_map_range()
    test_a_fill_read_by_an_interstate_edge_keeps_the_cell_it_reads()
    test_a_narrowed_fill_alone_reports_the_pass_applied()
    test_a_loop_whose_condition_reads_what_it_writes_gets_no_team()
    test_top_level_fill_in_the_loop_is_expanded_and_shared_out()
    test_a_fill_expanding_to_a_map_nest_shares_out_only_its_outer_map()
    test_a_loop_over_small_maps_only_gets_no_team()
    test_top_level_nested_sdfg_in_the_loop_is_refused()
    test_a_one_element_reduction_in_the_team_reduces_into_the_shared_section()
    test_scalar_recurrence_in_an_inner_loop_is_not_worth_a_team()
    test_loop_local_transient_crossing_two_map_scopes_stays_outside_the_nest()
    test_bulk_copy_between_access_nodes_in_the_loop_is_shared_out_as_a_worksharing_map()
    test_relinearizing_bulk_copy_in_the_loop_is_refused()
    test_loop_without_a_parallel_map_is_refused()
    test_break_in_the_loop_is_refused()
    test_strip_mine_reads_two_maps_by_their_offsets()
    test_strip_mine_keeps_a_column_scratch_outside_the_tiles()
    test_strip_mine_keeps_a_scratch_a_nested_body_slices_outside_the_tiles()
    test_strip_mine_reads_through_two_nested_sdfg_levels()
    test_strip_mine_refuses_a_neighbour_read_two_nested_sdfg_levels_down()
    test_strip_mine_refuses_a_column_shifted_by_a_symbol_the_nested_body_assigns()
    test_strip_mine_runs_a_scalar_statement_in_every_tile()
    test_strip_mine_refuses_a_scalar_statement_reading_what_another_tile_writes()
    test_strip_mine_narrows_a_whole_fill_to_what_is_read()
    test_strip_mine_takes_a_row_fill_loop_as_one_map()
    test_strip_mine_refuses_a_neighbour_read_between_two_maps()
    test_strip_mine_refuses_maps_of_different_extents()
    test_strip_mine_refuses_an_accumulation_into_one_location()
    test_strip_mine_takes_a_map_inside_a_conditional()
    test_strip_mine_refuses_a_branch_on_what_a_tile_writes()
    test_strip_mine_interchanges_an_outer_axis_whole()
    test_strip_mine_cuts_the_columns_above_an_inner_small_axis()
    for case in [(768, 12, 64), (4096, 12, 176), (37, 24, 2), (100000, 24, 256)]:
        test_tile_size_is_the_cache_tile_evened_out_over_the_threads(pytest.MonkeyPatch(), *case)
    test_strip_mine_reads_through_a_view_as_the_array_it_views(0)
    test_strip_mine_reads_through_a_view_as_the_array_it_views(1)
    test_strip_mine_cuts_the_column_maps_inside_a_species_body()
    test_strip_mine_refuses_a_neighbour_read_inside_a_species_body()
    test_strip_mine_refuses_control_flow_reading_data_inside_a_species_body()
    test_strip_mine_refuses_a_scalar_statement_reading_a_column_inside_a_species_body()
    for kernel_name in TSVC_KERNELS:
        test_the_canonical_form_keeps_every_barrier(kernel_name)
    test_a_loop_nested_inside_another_region_is_hoisted_in_its_own_graph()
    test_strip_mine_declines_an_extent_the_loop_assigns()
    test_the_outlined_loop_maps_only_the_symbols_it_reads()


def test_a_row_sized_by_a_name_that_is_no_symbol_of_the_region_leaves_the_team_at_its_default_size():
    """The team size is written where the region opens, so every name in it must be a symbol there. A row sized by a
    name that is a container at that level (qe_cegterg's ``nvecx``, a one-element array whose value a nested body
    reads as a symbol) would hand ``num_threads`` a pointer: the team keeps its default size instead."""
    sdfg = loop_over_map_sdfg("sized_by_a_container")
    sdfg.add_array("nlen", [1], dace.int64)
    body = next(s for s in sdfg.states() if s.label == "body")
    entry = next(n for n in body.nodes() if isinstance(n, nd.MapEntry))
    entry.map.range = dace.subsets.Range.from_string("0:nlen")
    assert HoistParallelRegion().apply_pass(sdfg, {}) == 1
    (team,) = [
        n
        for n, unused_parent in sdfg.all_nodes_recursive()
        if isinstance(n, nd.MapEntry) and n.map.schedule == dtypes.ScheduleType.CPU_Persistent
    ]
    assert team.map.omp_team_work == 0
    test_a_loop_inside_the_shared_map_that_the_count_misses_leaves_the_team_at_its_default_size("K", False)
    test_a_loop_inside_the_shared_map_that_the_count_misses_leaves_the_team_at_its_default_size("3", True)
